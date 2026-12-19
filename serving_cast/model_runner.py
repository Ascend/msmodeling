# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2025-2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

import math
import multiprocessing as mp
import queue
import random
import threading
import time
from dataclasses import dataclass
from multiprocessing import Event, Manager
from typing import List, Optional, Tuple

import numpy as np
import torch
from scipy.interpolate import LinearNDInterpolator
from serving_cast.config import Config
from serving_cast.request import Request, RequestState

from tensor_cast.core.input_generator import RequestInfo
from tensor_cast.core.model_runner import (
    ModelRunner as TensorCastModelRunner,
    ModelRunnerMetrics,
)
from tensor_cast.core.user_config import UserInputConfig
import serving_cast.stime as stime

logger = stime.get_logger(__name__)

# Safety-net timeout (seconds) for the multi-process init barrier. The
# deterministic fix is barrier.abort() in a failing worker, which releases all
# parties immediately on init-exception. This timeout only guards the rarer
# silent-worker-death case (e.g. OOM-kill / segfault) where abort() cannot run.
# Generous to avoid false positives on legitimate slow model init.
_BARRIER_INIT_TIMEOUT_S = 600

# Safety-net timeout (seconds) for runtime completion-event waits. The
# deterministic fix is the worker error marker put on the completion queue when
# a task raises (see ``_run_async_task_worker``), which wakes the waiter
# immediately. This bounded wait plus worker-liveness check only guards the
# rarer silent-worker-death case (e.g. OOM-kill / segfault) where no marker
# can be sent; without it the main process blocked forever with no error.
_TASK_WAIT_TIMEOUT_S = 600

# Worker -> main marker signalling that a task failed in the worker. The
# completion queue normally carries plain task hashes, so a tuple with this
# sentinel tag is unambiguous.
_WORKER_ERROR_MARKER = "__worker_task_error__"

# torch.compile recompile guard. ServingCast compiles one module across the
# interpolate/benchmark batches whose shapes vary (DCP decode lengths, chunked
# prefill), so torch's default limit of 8 aborts a normal run with
# ``FailOnRecompileLimitHit``. The throughput optimizer already raises the same
# limits before compiling its candidates (serving_cast/parallel_runner.py);
# keep both entry points on the same cap.
_DYNAMO_RECOMPILE_LIMIT = 10**8


def _relax_dynamo_recompile_limits(common_config) -> None:
    """Lift torch dynamo's recompile guard when this run compiles.

    Must run in every process that builds a TensorCast runner: the main
    process normally, and the spawn workers of ``--enable_multi_process``
    separately (they do not inherit parent-process dynamo config).
    """
    if not getattr(common_config.model_config, "do_compile", False):
        return
    torch._dynamo.config.recompile_limit = _DYNAMO_RECOMPILE_LIMIT
    torch._dynamo.config.accumulated_recompile_limit = _DYNAMO_RECOMPILE_LIMIT


@dataclass
class InterpolationPoint:
    total_seq_len: int
    total_query_len: int


class ModelRunner:
    def __init__(self, parallel_config, device_type, dp_rank: int):
        """
        Each model runner works on a data-parallel partition ('dp_rank') given a list of devices
        to compute the model given the model configuration 'model_config'. The computation is
        further sharded among the 'devices' via other parallel algorithms like tensor parallel etc.
        It instantiates a list of 'Workers' with each working on a device.
        """
        self.common_config = Config.get_instance().common_config
        self.parallel_config = parallel_config
        self.tensor_cast_model_runner = self.init_tensor_cast_model_runner(
            self.common_config, self.parallel_config, device_type
        )
        self.enable_multi_process = self.common_config.model_config.enable_multi_process
        self.num_processes = self.common_config.model_config.num_processes
        self.predict_steps = self.common_config.model_config.predict_steps
        self.enable_interpolate = self.common_config.model_config.enable_interpolate
        if self.enable_multi_process and self.enable_interpolate:
            raise ValueError("Interpolate is not supported with multi-process.")  # TOBEDONE
        if self.enable_multi_process:
            if not (isinstance(self.predict_steps, int) and self.predict_steps > 1):
                raise ValueError("check common_config.model_config.predict_steps, need to be int and > 1")
            if isinstance(self.num_processes, int) and self.num_processes > 1:
                self.async_task_manager = AsyncTaskManager(device_type, parallel_config, self.num_processes)
            else:
                raise ValueError("check common_config.model_config.num_processes, need be int and greater than 1")
        self._interpolation_model = None
        self._interpolation_ready = False
        self.interpolation_seed = self.common_config.model_config.interpolation_seed

        if self.enable_interpolate:
            if not isinstance(self.interpolation_seed, int):
                raise ValueError("check common_config.model_config.interpolation_seed, need be int")
            random.seed(self.interpolation_seed)
            np.random.seed(self.interpolation_seed)
            self.init_interpolate_mode()

    @staticmethod
    def init_tensor_cast_model_runner(common_config, parallel_config, device_type):
        # Runs in both the main process and spawn workers (both build through
        # this static method), so each process learns the raised compile limit.
        _relax_dynamo_recompile_limits(common_config)
        # Load fusion plugin(s) into the global tables before the TensorCast
        # ModelRunner is built, so Phase 3 picks them up at compile time. Same
        # additive load_plugin() hook as the CLI / Python API (RFC §7.2);
        # effective only when do_compile=True.
        fusion_plugins = common_config.model_config.fusion_plugins
        if fusion_plugins:
            do_compile = getattr(common_config.model_config, "do_compile", False)
            if not do_compile:
                logger.warning(
                    "fusion_plugins is set but do_compile=False — "
                    "patterns will never fire because torch.compile is not enabled; "
                    "plugins are skipped; estimate equals no-plugin baseline. "
                    "Set do_compile=True to enable fusion evaluation."
                )
            else:
                from tensor_cast.plugins.loader import load_plugin
                from tensor_cast.plugins.validator import validate_plugin

                for plugin_path in fusion_plugins:
                    if not load_plugin(plugin_path):
                        logger.error(
                            "fusion_plugins: failed to load plugin %s — "
                            "plugin will not fire; check path and register_all_patterns()",
                            plugin_path,
                        )
                        continue
                    result = validate_plugin(plugin_path)
                    if not result:
                        logger.error(
                            "fusion_plugins: plugin %s failed validation at %s: %s — plugin will not fire",
                            plugin_path,
                            result.layer,
                            result.detail,
                        )

        tensor_cast_model_runner = TensorCastModelRunner(
            UserInputConfig(
                device=device_type,
                model_id=common_config.model_config.name,
                do_compile=common_config.model_config.do_compile,
                allow_graph_break=common_config.model_config.allow_graph_break,
                dump_input_shapes=common_config.model_config.dump_input_shapes,
                chrome_trace=common_config.model_config.chrome_trace,
                quantize_linear_action=common_config.model_config.quantize_linear_action,
                quantize_lmhead=common_config.model_config.quantize_lmhead,
                mxfp4_group_size=common_config.model_config.mxfp4_group_size,
                quantize_attention_action=common_config.model_config.quantize_attention_action,
                num_mtp_tokens=common_config.model_config.num_mtp_tokens,
                num_hidden_layers_override=0,
                world_size=parallel_config.world_size,
                tp_size=parallel_config.tp_size,
                dp_size=parallel_config.dp_size,
                shared_expert_tp_size=parallel_config.shared_expert_tp_size,
                qkv_iproj_tp_size=parallel_config.qkv_iproj_tp_size,
                gproj_tp_size=parallel_config.gproj_tp_size,
                mlp_tp_size=parallel_config.mlp_tp_size,
                mlp_dp_size=parallel_config.mlp_dp_size,
                lmhead_tp_size=parallel_config.lmhead_tp_size,
                lmhead_dp_size=parallel_config.lmhead_dp_size,
                ep_size=parallel_config.ep_size,
                moe_tp_size=parallel_config.moe_tp_size,
                moe_dp_size=parallel_config.moe_dp_size,
                dcp_size=parallel_config.dcp_size,
                reserved_memory_gb=0.0,
                block_size=common_config.serving_config.block_size,
            )
        )
        return tensor_cast_model_runner

    @staticmethod
    def request2info(batch: List[Request]) -> List[RequestInfo]:
        transferred_batch = []
        for req in batch:
            query_len = req.query_len
            num_input_tokens = req.num_input_tokens
            num_output_tokens = req.num_output_tokens
            seq_len = req.seq_len
            if not query_len <= seq_len:
                raise ValueError(f"req_id: {req.id}, query_len {query_len} > seq_len {seq_len}")
            if req.state not in [
                RequestState.PREFILLING,
                RequestState.DECODING,
                RequestState.RECOMPUTATION,
            ]:
                raise ValueError(f"req_id: {req.id}, state {req.state} is not PREFILLING, DECODING or RECOMPUTATION")
            is_decode = req.state == RequestState.DECODING
            request_info = RequestInfo(
                query_len=query_len,
                num_input_tokens=num_input_tokens,
                num_output_tokens=num_output_tokens,
                seq_len=seq_len,
                is_decode=is_decode,
                # P1-42: keep the multimodal payload on the DES path so the
                # generators can build pixel_values and the H2D accounting sees
                # them. Decode steps carry no images (the vision tower runs with
                # prefill) but keep the token accounting from the lengths.
                images=(tuple(req.images) if (getattr(req, "images", ()) and not is_decode) else None),
            )
            transferred_batch.append(request_info)

        return transferred_batch

    @staticmethod
    def predict_next_batch(current_batch: List[RequestInfo], max_query_len: Optional[int] = None) -> List[RequestInfo]:
        """Predict the next batch the scheduler will run, one step ahead.

        ``request2info`` observes requests AFTER ``BatchScheduler._schedule`` has
        already applied ``seq_len += num_computed_tokens`` for the current chunk,
        so the remaining prefill work is ``num_input_tokens - seq_len`` and the
        next chunk's sequence length is ``seq_len + future_query_len``. Chunks are
        also clamped by ``max_query_len`` (the per-batch token budget) so 3+ chunk
        prefills match what ``_schedule`` will actually compute.
        """
        future_batch = []
        for current_req_info in current_batch:
            if current_req_info.seq_len < current_req_info.num_input_tokens:
                future_query_len = current_req_info.num_input_tokens - current_req_info.seq_len
                if max_query_len is not None:
                    future_query_len = min(future_query_len, max_query_len)
                future_seq_len = current_req_info.seq_len + future_query_len
                future_is_decode = False
            elif current_req_info.seq_len < current_req_info.num_input_tokens + current_req_info.num_output_tokens - 1:
                future_query_len = 1  # TOBEDONE consider mtp here
                future_seq_len = current_req_info.seq_len + future_query_len
                future_is_decode = True
            elif current_req_info.seq_len == current_req_info.num_input_tokens + current_req_info.num_output_tokens - 1:
                continue
            else:
                raise ValueError(
                    "predict_next_batch: seq_len should not greater than num_input_tokens + num_output_tokens"
                )

            future_req_info = RequestInfo(
                query_len=future_query_len,
                num_input_tokens=current_req_info.num_input_tokens,
                num_output_tokens=current_req_info.num_output_tokens,
                seq_len=future_seq_len,
                is_decode=future_is_decode,
            )
            future_batch.append(future_req_info)
        return future_batch

    @staticmethod
    def get_interpolation_point(batch: List[RequestInfo]) -> InterpolationPoint:
        total_seq_len = sum([r.seq_len for r in batch])
        total_query_len = sum([r.query_len for r in batch])
        interpolation_point = InterpolationPoint(
            total_seq_len=total_seq_len,
            total_query_len=total_query_len,
        )
        return interpolation_point

    @staticmethod
    def get_interpolation_model(x, y):
        """
        Build a linear interpolation model for scattered data (z = f(x,y))

        Parameters:
            x: np.ndarray, shape (n, 2), each row represents the (x, y) coordinates of a data point
            y: np.ndarray, shape (n,), corresponding z values (dependent variable) for each (x,y)

        Returns:
            predict_func: Prediction function that takes new (x1,y1) coordinates and returns estimated z values
                - Input format 1: Single point -> (x1, y1) (tuple/list/1D array of length 2)
                - Input format 2: Multiple points -> (m, 2) array (m points to predict)
        """
        # Validate input data format
        if not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[1] != 2:
            raise ValueError("x must be a numpy array of shape (n, 2) (each row is (x,y))")
        if not isinstance(y, np.ndarray) or y.ndim != 1 or len(y) != len(x):
            raise ValueError("y must be a numpy array of shape (n,) (consistent with number of rows in x)")

        interpolator = LinearNDInterpolator(points=x, values=y, fill_value=np.nan)

        # Define prediction function (only call pre-built interpolator, no repeated preprocessing)
        def predict_func(points):
            # Process input format (preserve original logic)
            points_arr = np.asarray(points)
            if points_arr.ndim == 1:
                if len(points_arr) != 2:
                    raise ValueError("Single point input must be a sequence of length 2 (x1, y1)")
                points_arr = points_arr.reshape(1, 2)
            elif points_arr.ndim != 2 or points_arr.shape[1] != 2:
                raise ValueError("Multiple points input must be a numpy array of shape (m, 2)")

            z_estimated = interpolator(points_arr)
            return z_estimated[0] if len(z_estimated) == 1 else z_estimated

        return predict_func

    def generate_random_batches(self):
        batches = []

        serving_config = Config.get_instance().common_config.serving_config
        load_gen_config = Config.get_instance().common_config.load_gen
        max_concurrency = serving_config.max_concurrency
        max_seq_len = load_gen_config.num_input_tokens + load_gen_config.num_output_tokens
        max_query_len = load_gen_config.num_input_tokens
        max_tokens_budget = serving_config.max_tokens_budget

        num_blocks, block_size = self.warmup()

        upper_batch_size = min(
            num_blocks // ((max_query_len + block_size - 1) // block_size),
            max_concurrency,
        )
        if upper_batch_size < 1:
            logger.warning(
                "Interpolation warmup found no available KV-cache blocks; "
                "using one-request samples instead of generating invalid negative shapes."
            )
            upper_batch_size = 1

        max_nums_prefill_req = min(upper_batch_size, (max_tokens_budget + max_query_len - 1) // max_query_len)
        for num_prefill_req in range(1, max_nums_prefill_req + 1):
            prefill_reqs = [
                RequestInfo(query_len=max_query_len, seq_len=max_query_len, is_decode=False)
                for _ in range(num_prefill_req)
            ]
            # decode capacity shrinks as the current prefill count grows; using
            # the constant max_nums_prefill_req here under-sampled near-cap
            # mixed batches for smaller prefill counts.
            max_num_decode_req = upper_batch_size - num_prefill_req
            for num_decode_req in range(1, max_num_decode_req + 1, 2):
                decode_reqs = [
                    RequestInfo(query_len=1, seq_len=max_seq_len, is_decode=True) for _ in range(num_decode_req)
                ]
                batches.append(prefill_reqs + decode_reqs)

        # edging cases
        batches.append([RequestInfo(query_len=1, seq_len=1, is_decode=False)])
        batches.append([RequestInfo(query_len=1, seq_len=max_seq_len * upper_batch_size, is_decode=True)])
        max_tok = min(serving_config.max_tokens_budget, max_query_len * upper_batch_size)
        batches.append([RequestInfo(query_len=max_tok, seq_len=max_tok, is_decode=False)])
        return batches

    def init_interpolate_mode(self):
        """
        sampling random batches with certain pattern,
        get a set of (total_seq_len, total_query_len, estimated_time)
        use them to do interpolation
        """
        batches = self.generate_random_batches()

        x, y = [], []
        for batch in batches:
            interpolation_point = self.get_interpolation_point(batch)
            # TODO: We need to support other performance models in the future
            dt = self.tensor_cast_model_runner.run_inference(batch, with_sampler=True).execution_time_s.get(
                "analytic", 0
            )
            if dt <= 0:
                raise ValueError(f"run_inference get negative execution time: {dt}")
            x.append([interpolation_point.total_seq_len, interpolation_point.total_query_len])
            y.append(dt)

        x, y = np.array(x), np.array(y)
        self._interpolation_model = self.get_interpolation_model(x, y)
        self._interpolation_ready = True

    def apply_interpolation_model(self, batch: List[RequestInfo]) -> float:
        if not self._interpolation_ready:
            raise ValueError("interpolation model not ready")

        interpolation_point = self.get_interpolation_point(batch)
        x = np.array([interpolation_point.total_seq_len, interpolation_point.total_query_len])
        dt = float(self._interpolation_model(x))
        if math.isnan(dt):
            raise ValueError("_interpolation_model return nan")
        return dt

    def process_batch(self, batch: List[Request]):
        batches = [batch]
        if self.common_config.model_config.num_mtp_tokens > 0:
            prefill_batch = [request for request in batch if request.state != RequestState.DECODING]
            decode_batch = [request for request in batch if request.state == RequestState.DECODING]
            if prefill_batch and decode_batch:
                batches = [prefill_batch, decode_batch]

        duration = 0
        batch_size = 0
        for request_batch in batches:
            request_info_batch = self.request2info(request_batch)
            batch_size += len(request_info_batch)
            if self.enable_multi_process:
                future_batch_list = []
                current_batch = request_info_batch
                for _ in range(self.predict_steps):
                    future_batch = self.predict_next_batch(
                        current_batch, max_query_len=self.common_config.serving_config.max_tokens_budget
                    )
                    if not future_batch:
                        break
                    future_batch_list.append(future_batch)
                    current_batch = future_batch
                result = self.async_task_manager.find_result(request_info_batch)
                if result is not None:
                    duration += result.execution_time_s.get("analytic")
                else:
                    duration += self._get_estimated_time(request_info_batch)
                for future_batch in future_batch_list:
                    self.async_task_manager.add_task(future_batch)
            else:
                duration += self._get_estimated_time(request_info_batch)

        with stime.Duration(duration):
            logger.debug(
                "%s process batch, batch length: %d, consume %s seconds",
                self.common_config.model_config.name,
                batch_size,
                duration,
            )

    def warmup(self) -> Tuple[int, int]:
        """
        use max length to try warmup get num_blocks
        """
        serving_config = Config.get_instance().common_config.serving_config
        batch = [
            RequestInfo(
                seq_len=serving_config.max_tokens_budget,
                query_len=serving_config.max_tokens_budget,
                is_decode=False,
                num_input_tokens=serving_config.max_tokens_budget,
                num_output_tokens=2 * serving_config.max_tokens_budget,
            )
        ]
        inference_metrics = self.tensor_cast_model_runner.run_inference(batch, with_sampler=True)
        block_size = self.common_config.serving_config.block_size
        # Only the token-dependent part can be reclaimed for KV blocks.
        variable_kv_cache_gb = inference_metrics.kv_cache_size_gb - inference_metrics.fixed_cache_size_gb
        all_mem_for_kv_cache = inference_metrics.device_memory_available_gb + variable_kv_cache_gb
        capacity_cost = getattr(inference_metrics, "kv_capacity_per_global_token_gb", None)
        explicit_capacity = isinstance(capacity_cost, (int, float)) and capacity_cost > 0
        token_cost = capacity_cost if explicit_capacity else inference_metrics.kv_cache_per_token_gb
        num_blocks = int(all_mem_for_kv_cache / token_cost // block_size)
        # Decode Context Parallel shards the KV cache along the token dimension, so
        # the same per-card byte budget can hold more tokens. The factor is 1 when DCP
        # is off, and also whenever the shard buys no real per-card saving (GQA with
        # h_kv >= tp, where the KV-head growth cancels the sequence shrink) or is not
        # modeled (V4/SFA caches); see ``dcp_kv_token_capacity_factor``.
        if not explicit_capacity:
            num_blocks *= inference_metrics.kv_cache_token_capacity_factor
        # The multimodal Encoder/Prefix cache is a static startup reservation
        # out of the KV pool, so the scheduler never sees blocks it
        # cannot use. The deduction is validated rather than clamped.
        from serving_cast.service.multimodal_cache import reserve_kv_blocks

        reservation = getattr(self.common_config.model_config, "image_cache_capacity_mib", 0)
        # A mocked/absent config reports a non-numeric attribute; treat that as
        # "no reservation" instead of comparing a Mock with an int.
        reservation_mib = reservation if isinstance(reservation, (int, float)) else 0
        num_blocks = reserve_kv_blocks(
            num_blocks,
            block_size,
            inference_metrics.kv_cache_per_token_gb,
            reservation_mib,
        )
        logger.debug("warmup result: %d blocks", num_blocks)
        return num_blocks, block_size

    def get_kv_cache_num_bytes(self, num_tokens) -> int:
        result = self.tensor_cast_model_runner.get_kv_cache_num_bytes(num_tokens)
        if isinstance(result, tuple):
            # TensorCast reports the per-token KV footprint as a float, so round it up:
            # a transfer never moves a fraction of a byte, and CommunicationManager
            # only accepts positive integers.
            result = result[1] * num_tokens
        return math.ceil(result)

    def get_inputs_num_bytes(self, batch: List[Request]) -> int:
        batch = self.request2info(batch)
        return self.tensor_cast_model_runner.get_inputs_num_bytes(batch)

    def shutdown(self):
        if hasattr(self, "async_task_manager") and self.enable_multi_process:
            self.async_task_manager.shutdown()

    def _get_estimated_time(self, batch: List[RequestInfo]):
        if self.enable_interpolate:
            estimated_time = self.apply_interpolation_model(batch)
        else:
            estimated_time = self.tensor_cast_model_runner.run_inference(batch, with_sampler=True).execution_time_s.get(
                "analytic"
            )
        return estimated_time


class AsyncTask:
    def __init__(self, batch: List[RequestInfo]):
        self.batch = batch
        self.hash_value = self.get_hash()

    def get_hash(self) -> str:
        return hash(tuple(tuple(vars(req_info).items()) for req_info in self.batch))


class ModelRunnerMetricCacheManager:
    def __init__(self, multiprocessing_manager):
        self.cache = multiprocessing_manager.dict()

    def init_cache_slot(self, cache_id: str) -> None:
        """main process call this func: init cache slot for new cache"""
        if cache_id in self.cache:
            raise ValueError(f"init_task_slot failed, cache with cache_id {cache_id} already exists")

        self.cache[cache_id] = None

    def get_cache(self, cache_id: str) -> Optional[ModelRunnerMetrics]:
        """main process call this func: get cache by cache_id"""
        if cache_id not in self.cache:
            raise KeyError(f"get_cache failed, cache with cache_id {cache_id} not found")

        return self.cache[cache_id]

    def record_cache(self, cache_id: str, result: ModelRunnerMetrics) -> None:
        """child process call this func: record cache"""
        if cache_id not in self.cache:
            raise KeyError(f"record_cache failed, cache with cache_id {cache_id} not found")

        self.cache[cache_id] = result


class CompletionEventManager:
    # Poll interval for the bounded completion wait; exposed as class attribute
    # so tests can shorten it instead of sleeping through a full poll cycle.
    _WAIT_POLL_INTERVAL_S = 5.0

    def __init__(self, multiprocessing_manager):
        self.event_dict = {}
        self.completion_queue = multiprocessing_manager.Queue()
        # task_hash -> root-cause string reported by a failed worker; read by
        # ``AsyncTaskManager.find_result`` after the (woken) wait completes.
        self.worker_errors: dict = {}
        # Live worker handles (shared list reference owned by AsyncTaskManager)
        # for the silent-death fallback check in ``wait_completion_event``.
        self.workers: list = []

        self._thread_running = True

        self._event_thread = threading.Thread(target=self._process_completion_queue, daemon=True)
        self._event_thread.start()

    def init_event_slot(self, event_id):
        """main process call this func: init event slot for new task"""
        if event_id in self.event_dict:
            raise ValueError(f"init_event_slot failed, event with event_id {event_id} already exists")

        event = Event()
        event.clear()
        self.event_dict[event_id] = event

    def wait_completion_event(self, event_id):
        """main process call this func: wait event by event_id

        Bounded wait: a worker task failure is reported via the completion queue
        (which sets the event), so the normal path returns promptly. The poll
        loop additionally guards against silent worker death (OOM-kill /
        segfault): if every worker is dead while the event is still unset, or
        the overall timeout expires, raise a clear RuntimeError instead of
        blocking forever.
        """
        event = self.event_dict[event_id]
        deadline = time.monotonic() + _TASK_WAIT_TIMEOUT_S
        while not event.wait(timeout=self._WAIT_POLL_INTERVAL_S):
            if self.workers and all(not worker.is_alive() for worker in self.workers):
                raise RuntimeError(
                    f"wait_completion_event {event_id}: all AsyncTaskManager workers died "
                    "before completing the task; see worker logs for the root cause."
                )
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"wait_completion_event {event_id} timed out after {_TASK_WAIT_TIMEOUT_S}s "
                    "without completion; see worker logs for the root cause."
                )

    def set_completion_event(self, event_id):
        """child process call this func: put completion message into queue and wait thread in main process to deal"""
        self.completion_queue.put(event_id)

    def shutdown(self) -> None:
        """
        Safely shut down the event manager, ensuring background thread exits and resources are cleaned up.
        """
        # Stop the thread's running loop
        self._thread_running = False
        logger.info("CompletionEventManager: Notifying background thread to stop")

        # Wait for the background thread to exit
        if self._event_thread.is_alive():
            logger.info("CompletionEventManager: Waiting for background thread to exit")
            # Put a dummy value to wake up the thread if it's blocked on get()
            self.completion_queue.put(None)
            self._event_thread.join(timeout=5)  # Wait at most 5 seconds
            if self._event_thread.is_alive():
                logger.warning("CompletionEventManager: Warning - Background thread did not exit in time")

        # Clean up remaining items in the completion queue
        logger.info("CompletionEventManager: Clearing remaining items in completion queue")
        try:
            while not self.completion_queue.empty():
                # Remove all remaining elements (including the dummy None if present)
                self.completion_queue.get_nowait()
                self.completion_queue.task_done()
        except Exception:
            logger.exception("CompletionEventManager: Error while clearing queue")

        # Clear event dictionary to release resources
        self.event_dict.clear()
        self.worker_errors.clear()
        logger.info("CompletionEventManager: All resources cleaned up")

    def _process_completion_queue(self) -> None:
        """main process start this thread: get completion message and do event.set()"""
        while self._thread_running:
            try:
                event_id = self.completion_queue.get(timeout=1)
            except queue.Empty:
                continue

            if event_id is None:
                continue

            if isinstance(event_id, tuple) and len(event_id) == 3 and event_id[0] == _WORKER_ERROR_MARKER:
                # A worker task failed: record the root cause and set the event
                # so the blocked waiter wakes up and surfaces the error.
                _, task_hash, error_str = event_id
                self.worker_errors[task_hash] = error_str
                event = self.event_dict.get(task_hash)
                if event is not None:
                    event.set()
                self.completion_queue.task_done()
                continue

            if event_id in self.event_dict:
                event = self.event_dict[event_id]
                event.set()
            else:
                raise ValueError
            self.completion_queue.task_done()


def _run_async_task_worker(
    barrier,
    stop_event,
    task_queue,
    metrics_cache,
    completion_queue,
    device_type,
    parallel_config,
    common_config,
) -> None:
    """Module-level worker target so Process can pickle under forkserver/spawn.

    Pass Manager proxies only — not CompletionEventManager (holds a Thread).
    """
    try:
        tensor_cast_model_runner = ModelRunner.init_tensor_cast_model_runner(
            common_config, parallel_config, device_type
        )
        barrier.wait()  # ensure all processes have built the model
    except threading.BrokenBarrierError:
        # Another worker aborted the init barrier (its init failed). Exit
        # cleanly instead of entering the task loop on a half-initialized group.
        logger.error("Worker exiting: init barrier broken by another worker's failure")
        return
    except Exception:
        logger.exception("Worker initialization failed")
        # Abort the barrier so healthy workers and the main process are released;
        # otherwise they wait forever for a party that has already left. Signal
        # stop_event so any worker that already passed the barrier exits its
        # task loop instead of running on a half-initialized process group.
        stop_event.set()
        try:
            barrier.abort()
        except Exception:
            logger.exception("Worker barrier abort failed")
        return

    while not stop_event.is_set():
        try:
            task = task_queue.get(timeout=1)
            task_hash = task.hash_value
        except queue.Empty:
            continue
        except Exception as e:
            if stop_event.is_set():
                logger.debug("Worker exiting, stop event set")
                break
            raise RuntimeError("AsyncTaskManager get task failed") from e

        try:
            result = tensor_cast_model_runner.run_inference(task.batch, with_sampler=True)
        except Exception as e:
            # Report the failure to the main process via the completion queue so
            # the waiter wakes up and surfaces a clear error. The old behaviour
            # (bare re-raise) killed this worker silently while the main process
            # blocked forever on wait_completion_event with no diagnostics.
            logger.exception("Worker failed executing task %s", task_hash)
            completion_queue.put((_WORKER_ERROR_MARKER, task_hash, f"{type(e).__name__}: {e}"))
            return

        if task_hash not in metrics_cache:
            raise KeyError(f"record_cache failed, cache with cache_id {task_hash} not found")
        metrics_cache[task_hash] = result
        completion_queue.put(task_hash)


class AsyncTaskManager:
    def __init__(self, device_type, parallel_config, num_workers: int = 2):
        self.manager = Manager()

        self.task_queue = self.manager.Queue()
        self.model_runner_metrics_cache_manager = ModelRunnerMetricCacheManager(self.manager)
        self.event_manager = CompletionEventManager(self.manager)

        self.stop_event = mp.Event()

        self.task_record = set()

        # Share the workers list (same object, populated by _init_multi_process)
        # so wait_completion_event can detect silent worker death.
        self.workers = []
        self.event_manager.workers = self.workers

        # init multi processes
        self.num_workers = num_workers
        self._init_multi_process(device_type, parallel_config)

    def add_task(self, batch: List[RequestInfo]) -> None:
        task = AsyncTask(batch)
        task_hash = task.hash_value
        if task_hash not in self.task_record:
            self.model_runner_metrics_cache_manager.init_cache_slot(task_hash)
            self.event_manager.init_event_slot(task_hash)
            self.task_record.add(task_hash)
            self.task_queue.put(task)

    def find_result(self, batch: List[RequestInfo]):
        task = AsyncTask(batch)
        task_hash = task.hash_value
        if task_hash in self.task_record:
            self.event_manager.wait_completion_event(task_hash)
            worker_error = self.event_manager.worker_errors.get(task_hash)
            if worker_error is not None:
                raise RuntimeError(f"Async task {task_hash} failed in worker: {worker_error}") from None
            result = self.model_runner_metrics_cache_manager.get_cache(task_hash)
        else:
            result = None

        return result

    def shutdown(self) -> None:
        self.stop_event.set()
        logger.debug("Shutdown: stop event set, workers will exit loop")

        for idx, p in enumerate(self.workers):
            p.join(timeout=15)
            if p.is_alive():
                logger.warning("Worker %d not exit in time, terminating", idx)
                p.terminate()
                p.join(timeout=5)
            logger.debug("Worker %d exited", idx)
        self.workers.clear()

        self.event_manager.shutdown()

        self.manager.shutdown()
        logger.debug("Shutdown: Manager closed")

    def _init_multi_process(self, device_type, parallel_config) -> None:
        # Resolve config in the parent: forkserver/spawn children do not inherit Config.
        common_config = Config.get_instance().common_config
        barrier = mp.Barrier(self.num_workers + 1)
        for _ in range(self.num_workers):
            p = mp.Process(
                target=_run_async_task_worker,
                args=(
                    barrier,
                    self.stop_event,
                    self.task_queue,
                    self.model_runner_metrics_cache_manager.cache,
                    self.event_manager.completion_queue,
                    device_type,
                    parallel_config,
                    common_config,
                ),
                daemon=True,
            )
            p.start()
            self.workers.append(p)
        try:
            barrier.wait(timeout=_BARRIER_INIT_TIMEOUT_S)
        except threading.BrokenBarrierError as exc:
            # A worker failed to reach the barrier: it either raised during init
            # and aborted the barrier, or it died silently / exceeded the init
            # timeout. Tear everything down and surface a clear error instead of
            # hanging forever (the original bug: bare barrier.wait() deadlocked
            # the whole process group with no error surfaced and no recovery).
            self.stop_event.set()
            try:
                barrier.abort()
            except Exception:
                logger.debug("barrier.abort() raised during init cleanup", exc_info=True)
            try:
                self.shutdown()
            except Exception:
                logger.exception("AsyncTaskManager: cleanup after init failure raised")
            raise RuntimeError(
                f"AsyncTaskManager init failed: multi-process init barrier did not "
                f"complete within {_BARRIER_INIT_TIMEOUT_S}s — a worker crashed or "
                f"failed to initialize. See worker logs for the root cause."
            ) from exc
