# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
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

import pytest
import torch

from cli.inference.text_generate import arg_parse
from tensor_cast.core.input_generator import RequestInfo, generate_inputs, generate_inputs_varlen
from tensor_cast.core.model_runner import ModelRunner
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.device import ATLAS_800
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.calibration.signature import build_calibration_signature
from tensor_cast.performance_model.op_invoke_info import get_named_args
from tensor_cast.performance_model.profiling_database.profiling_data_source import ProfilingDataSource


@pytest.mark.parametrize(
    "action,model,layers,page_size,head_dim,query_len,generate,mode_args",
    [
        ("mxfp8", "qwen3_5_27b", 4, 512, 256, 2049, generate_inputs, ["--prefill"]),
        ("mxfp4", "qwen3_dense_0_6b", 1, 128, 128, 129, generate_inputs, ["--prefill"]),
        ("mxfp4", "qwen3_dense_0_6b", 1, 128, 128, 1, generate_inputs_varlen, ["--decode", "--compile"]),
    ],
)
def test_mxfp_attention_cache_and_traffic(action, model, layers, page_size, head_dim, query_len, generate, mode_args):
    seq_len = 512 + query_len
    args = arg_parse(
        [
            f"tests/assets/model_config/{model}",
            "--num-hidden-layers-override",
            str(layers),
            "--device",
            "ATLAS_950_486T_128G",
            "--num-queries",
            "2",
            "--query-length",
            str(query_len),
            "--context-length",
            "512",
            "--quantize-attention-action",
            action,
            *mode_args,
        ]
    )
    runner = ModelRunner(UserInputConfig.from_args(args))
    all_ops = {}

    def observe(runtime):
        for event in runtime.event_list:
            all_ops.setdefault(str(event.op_invoke_info.func), []).append(event)

    requests = [RequestInfo(1, 513, context_length=512)] * 2 if generate is generate_inputs_varlen else None
    metrics = runner.run_inference(requests, generate_inputs_func=generate, runtime_observer=observe)
    assert len(all_ops[f"tensor_cast.dynamic_quantize_{action}.default"]) == 2
    (qfa_event,) = all_ops["tensor_cast.attention_quant.default"]
    (scatter_event,) = all_ops["tensor_cast.reshape_and_cache.default"]
    qfa, scatter = qfa_event.op_invoke_info, scatter_event.op_invoke_info
    qfa_args = get_named_args(qfa)
    key, value = qfa_args["key"], qfa_args["value"]
    k_scale, v_scale = qfa_args["kv_scale"], qfa_args["value_scale"]
    heads = key.shape[1]
    packed = action == "mxfp4"
    num_pages = 2 * ((seq_len + page_size - 1) // page_size)
    payload_bytes = heads * (head_dim // 2 if packed else head_dim)
    scale_bytes = heads * head_dim // 32
    row_bytes = 2 * (payload_bytes + scale_bytes)
    assert key.shape == value.shape == (num_pages, heads, head_dim // (64 if packed else 32), page_size, 32)
    assert k_scale.shape == (num_pages, heads, page_size // 16, head_dim // 64, 16, 2)
    assert v_scale.shape == (num_pages, heads, head_dim // 16, page_size // 64, 16, 2)
    assert key.stride(0) == row_bytes * page_size
    assert tuple(t.storage_offset() for t in (key, k_scale, value, v_scale)) == (
        0,
        page_size * payload_bytes,
        page_size * (payload_bytes + scale_bytes),
        page_size * (2 * payload_bytes + scale_bytes),
    )
    assert qfa_args["block_table"].shape == (2, num_pages // 2)
    assert qfa_args["block_table"].dtype == torch.int32
    query = qfa_args["query"]
    query_tokens, query_heads, _ = query.shape
    mask = qfa_args["attention_mask"]
    if packed:
        assert qfa_args["query_scale"].shape[:3] == (heads, query_tokens, query_heads // heads)
    else:
        assert qfa_args["query_scale"].shape[:2] == (query_tokens, query_heads)
    if query_len == 1:
        assert mask is None
    else:
        assert mask.shape == (2048, 2048) and mask.dtype == torch.int8
    assert qfa.out.dtype == torch.bfloat16
    scatter_args = get_named_args(scatter)
    assert scatter_args["key"].shape == scatter_args["value"].shape == (query_tokens, heads, head_dim)
    assert scatter.get_perf_properties().memory_write_bytes == query_tokens * (2 * payload_bytes + scale_bytes)
    props = qfa.get_perf_properties()
    schedule = qfa_args["schedule"]
    assert schedule.shape == (2, ((16 * (1 + 96 * 2 * query_heads) + 4095) // 4096) * 4096)
    assert props.memory_write_bytes == qfa.out.numel() * 2 + schedule.numel() * 2
    assert props.extra_static_cost_count == 1
    query_bytes = query.numel() * (0.5 if packed else 1)
    assert props.memory_read_bytes == (
        query_bytes
        + qfa_args["query_scale"].numel()
        + 2 * 5 * 4
        + num_pages * 4
        + schedule.numel() * 2
        + 2 * (seq_len * (2 * payload_bytes + scale_bytes) + ((seq_len + 31) // 32) * heads * head_dim)
        + (0 if mask is None else 2 * query_len * min(query_len, 2048))
    )
    score_pairs = 2 * (query_len * seq_len - query_len * (query_len - 1) // 2)
    assert props.compute_ops[query.dtype].mma_ops == 4 * score_pairs * query_heads * head_dim
    assert metrics.kv_cache_per_token_gb * 1024**3 == row_bytes
    assert runner.get_kv_cache_num_bytes(seq_len) == row_bytes * seq_len

    # The hybrid model also owns fixed recurrent state, so count the paged KV
    # allocation from the actual cache rather than from the total device cache.
    cache = scatter_args["kv_cache"]
    assert cache.numel() == num_pages * page_size * row_bytes

    with pytest.raises(ValueError, match="MXFP attention requires a positive"):
        AnalyticPerformanceModel(ATLAS_800.A2_376T_64G).process_op(qfa)

    signature = build_calibration_signature(qfa, qfa_event.perf_results["analytic"], device_name=args.device)
    assert signature.dtype == action and signature.features["kv_layout"] == "PA_NZ"
    source = ProfilingDataSource.__new__(ProfilingDataSource)
    source._op_mapping = {"operator_mappings": {str(op.func): {"zero_cost": True} for op in (qfa, scatter)}}
    for op in (qfa, scatter):
        assert source.lookup(op) is None
        assert source.last_miss_reason == "mxfp_requires_verified_profile"
