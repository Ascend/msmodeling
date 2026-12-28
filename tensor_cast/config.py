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

from typing import Optional

import torch


# TODO(jgong5): add meaning for each configuration item
class performance_model:
    class empirical:
        runtime_device_override: Optional[torch.device] = None
        warmup_runs = 1
        benchmark_runs = 10

    class sparse_mla:
        """Packed sparse MLA calibration. None uses the fitted KV read efficiency."""

        decode_kv_read_efficiency: Optional[float] = 1.0
        prefill_kv_read_efficiency: Optional[float] = 1.0
        compute_utilization = 0.70

    # vLLM's MTP draft pass processes one new token per request, while the
    # target pass owns the whole spec window. True keeps TensorCast aligned.
    # Restricted to model families whose layers take attention metadata from
    # the call kwargs; other MTP wrappers keep the legacy whole-window replay.
    # Include both the model profile key and the text-config model type.
    mtp_draft_single_token = True
    mtp_draft_single_token_models = ("glm5_next", "glm5_next_text")

    @classmethod
    def is_mtp_draft_single_token(cls, model_type: Optional[str]) -> bool:
        """Return whether ``model_type`` uses one-token-per-request draft replay.

        ``mtp_draft_single_token`` is the master switch and
        ``mtp_draft_single_token_models`` is the allowlist. An empty allowlist
        disables the optimization instead of enabling it for every model.
        """
        return bool(
            cls.mtp_draft_single_token
            and cls.mtp_draft_single_token_models
            and model_type in cls.mtp_draft_single_token_models
        )


class compilation:
    enable_freezing = True

    class multistream:
        enable = False
        # Backward-compatible aliases; scheduling logic should read role_to_stream_ids.
        compute_stream_id = 0
        comm_stream_id = 1
        # Role-based stream assignment. Keep defaults to 2 lanes while allowing future expansion.
        role_to_stream_ids = {
            "compute": (compute_stream_id,),
            "comm": (comm_stream_id,),
        }
        cross_stream_sync_overhead_s = 0.0
        # Enable analytic estimator for schedulable FX nodes when metadata is available.
        enable_analytic_cost_model = True

    class multistream_overlap_shared_expert:
        """Shared-expert multistream overlap (RFC: Ascend/msmodeling#584).

        Independent of ``compilation.multistream.enable``: this feature owns a
        dedicated lane for the shared-expert branch and never engages the
        global multistream scheduler.
        """

        enable = False
        # Lane role emitted by _internal_mark_lane_begin/end and shown in the
        # chrome trace lane name.
        role = "shared_expert"
        stream_id = 2
        # None = staged overlap when supported, otherwise whole-region overlap.
        # "whole" skips stage planning; both modes require safe stream boundaries.
        force_mode = None
        # False (default) = yield to dispatch_ffn_combine fusion: when a fused
        # routing op is present this feature stays off. True keeps the feature
        # on in "staged" mode (stage 3 falls back to A_tail).
        allow_with_dfc = False

    class passes:
        enable_life_combine_quant = True
        enable_merge_linear = True
        enable_sink_split = True
        enable_sequence_parallel = False

    class fusion_patterns:
        enable_rms_norm = True
        enable_rms_norm_quant = enable_rms_norm
        enable_add_rms_norm = enable_rms_norm
        enable_layer_norm = True
        enable_modulated_layer_norm = True
        enable_rope = True
        enable_swiglu = True
        enable_gelu = True
        enable_silu = True
        # Disabled by default until trace evidence provides a narrower residual-specific graph form.
        enable_gated_residual_add = False
        enable_matmul_allreduce = False
        enable_grouped_matmul_swiglu = True
        enable_dispatch_ffn_combine = False
        enable_mlapo = False
        # SiTU activation pattern.  Enabled by default; only models whose
        # graphs contain the SiTU decomposition (e.g. Kimi K3) will match.
        # Other models are unaffected — the pattern simply never fires.
        enable_situ = True

    class debug:
        graph_log_url = None


class moe_comm:
    """MoE dispatch/combine communication modeling switches.

    Mirrors the vLLM-Ascend runtime knobs so deployments can be replayed in
    simulation without inventing a second parameter vocabulary.
    """

    # vLLM-Ascend ``moe_allgather_token_threshold``: when the number of input
    # tokens on a rank is at or below this threshold, the MoE dispatch/combine
    # communication switches from all_to_all (per-pair small messages, latency
    # dominated) to the AllGather fast path (a single aggregated collective per
    # direction). Measured on Ling-3.0 (TP8/EP8, decode): CC1 TPOT -2.131 ms,
    # the largest single low-concurrency decode optimization. 0 disables the
    # switch and keeps the plain all_to_all modeling (default).
    allgather_token_threshold = 0
    critical_rank_load = 0
