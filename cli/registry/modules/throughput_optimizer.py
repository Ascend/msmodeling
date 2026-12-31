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

"""throughput_optimizer module specification for CLI/WebUI parameter registry.

Defines all throughput_optimizer CLI parameters including shared params (from shared.py)
and module-specific params.
"""

from dataclasses import replace

from cli.registry import shared as S
from cli.registry import validators as V
from cli.registry.datatypes import ModuleSpec, Param, ValidatorRef
from cli.registry.modules.text_generate import (
    EXPORT_OP_EFFICIENCY,
    LMHEAD_TP_SIZE,
    MLP_TP_SIZE,
    O_PROJ_TP_SIZE,
    OP_EFFICIENCY_MATCH,
    OP_EFFICIENCY_PROFILE,
)
from serving_cast.service.utils import check_positive_integer_and_string

# ── throughput_optimizer-specific parameters ─────────────────────────

# General Options (device with nargs="+")
DEVICES = Param(
    name="device",
    data_type="string[]",
    nargs="+",
    default=None,
    group="Optional arguments",
    cli_extra_flags=("devices",),
    cli_metavar="<NAME>",
    cli_help="Device profile(s) to evaluate. Multiple values enable cross-hardware summaries.",
)

HTML_FILE = Param(
    name="html-file",
    nargs="?",
    data_type="string",
    default=None,
    group="Debug",
    cli_metavar="FILE",
    cli_help=(
        "Compare throughput across devices. Incompatible with --target-qps. "
        "Use --html-file alone to save MODEL-device-throughput-YYYYMMDD-HHMMSS.html "
        "in the current directory and show its path, or provide a relative or absolute .html path."
    ),
)

# Request (2 params)
INPUT_LENGTH = Param(
    name="input-length",
    data_type="string",  # Can be int or YAML file path
    required=True,
    group="Request",
    cli_metavar="<N>",
    cli_type=check_positive_integer_and_string,
    cli_help="Prompt length in tokens, or a YAML file describing a variable-length input distribution.",
)

OUTPUT_LENGTH = Param(
    name="output-length",
    data_type="integer",
    required=True,
    min=1,
    group="Request",
    cli_metavar="<N>",
    cli_help="Expected output length in tokens.",
)

# Model & Quantization Options
NUM_MTP_TOKENS = Param(
    name="num-mtp-tokens",
    data_type="integer[]",
    nargs="+",
    default=None,
    min=0,
    max=9,
    group="Model & Quantization Options",
    cli_metavar="<N>",
    cli_help=(
        "MTP token count candidate(s) in 0-9. Pass one value for a fixed configuration, "
        "or multiple values to sweep during throughput optimization. "
        "0 means disabled and only models with MTP support will benefit from non-zero values. "
        "When combined with TP/EP/MOE-DP search, total combinations grow as TP x EP x MOE-DP x MTP."
    ),
)

MTP_ACCEPTANCE_RATES = Param(
    name="mtp-acceptance-rates",
    data_type="number[]",
    nargs="+",
    default=[0.9, 0.6, 0.4, 0.2],
    group="Model & Quantization Options",
    cli_metavar="<FLOAT>",
    cli_aliases=("mtp-acceptance-rate",),
    cli_dest="mtp_acceptance_rate",
    cli_help="Acceptance rates for MTP. [default: [0.9, 0.6, 0.4, 0.2]]",
)

DSPARK_ADAPTIVE_VERIFICATION = Param(
    name="dspark-adaptive-verification",
    data_type="boolean",
    default=False,
    cli_action="store_true",
    group="Model & Quantization Options",
    cli_help="Enable offline DSpark adaptive target verification (PP=1, text only).",
)

DSPARK_ACCEPTANCE_RATES = Param(
    name="dspark-acceptance-rates",
    data_type="number[]",
    nargs="+",
    min=0.0,
    max=1.0,
    default=None,
    group="Model & Quantization Options",
    cli_metavar="<FLOAT>",
    cli_help=(
        "Position-level conditional acceptance probabilities in [0, 1] (length N); "
        "requires --dspark-adaptive-verification."
    ),
)

DSPARK_ADAPTIVE_MAX_EVALUATIONS = Param(
    name="dspark-adaptive-max-evaluations",
    data_type="integer",
    default=32,
    min=4,
    group="Model & Quantization Options",
    cli_metavar="<N>",
    cli_help="Maximum distinct verification candidates per decision (including cache hits).",
)

# throughput_optimizer supports multi-N search for speculative tokens,
# so we need a local definition (integer[], nargs="+") instead of the shared version.
NUM_SPECULATIVE_TOKENS = Param(
    name="num-speculative-tokens",
    data_type="integer[]",
    nargs="+",
    default=None,
    min=0,
    group="Model & Quantization Options",
    cli_metavar="<N>",
    cli_help="Requires --speculative-method. Speculative depth (excluding anchor). "
    "Pass multiple values to sweep during throughput optimization. "
    "Omitting keeps builtin block_size for dflash/dspark. "
    "mtp always requires an explicit value; any 0 candidate is rejected.",
)

TENSOR_PARALLEL_SIZES = Param(
    name="tp-sizes",
    data_type="integer[]",
    nargs="*",
    default=None,
    group="Model & Quantization Options",
    cli_metavar="<N>",
    cli_help="Enable TP search. Optional explicit sizes; default is powers of 2 up to world size.",
)

EXPERT_PARALLEL_SIZES = Param(
    name="ep-sizes",
    data_type="integer[]",
    nargs="*",
    default=None,
    group="Model & Quantization Options",
    cli_metavar="<N>",
    cli_help="Enable EP search. Optional explicit sizes; default is powers of 2 up to world size.",
)

MOE_DATA_PARALLEL_SIZES = Param(
    name="moe-dp-sizes",
    data_type="integer[]",
    nargs="*",
    default=None,
    group="Model & Quantization Options",
    cli_metavar="<N>",
    cli_help="Enable MOE-DP search. Optional explicit sizes; default is powers of 2 up to world size.",
)

PIPELINE_PARALLEL_SIZES = Param(
    name="pp-sizes",
    data_type="integer[]",
    nargs="*",
    default=None,
    group="Model & Quantization Options",
    cli_metavar="<N>",
    cli_help="Enable pipeline-parallel (PP) size search. Optional explicit PP sizes. "
    "If no value is provided, defaults to powers of 2 up to num_devices. "
    "When absent, only PP=1 is searched (legacy behavior).",
)

PIPELINE_LAYER_PARTITIONS = Param(
    name="pp-layer-partitions",
    data_type="string",
    default=None,
    group="Model & Quantization Options",
    cli_metavar="<JSON>",
    cli_help="Explicit PP layer partitions as a JSON list of lists. "
    "Example: --pp-layer-partitions '[[31,30],[16,15,15,15]]' "
    "Each inner list's length must equal its pp_size and sum to num_hidden_layers. "
    "When absent, the default balanced partition is used for each PP size.",
)

DECODE_CONTEXT_PARALLEL_SIZES = Param(
    name="dcp-sizes",
    data_type="integer[]",
    nargs="*",
    default=None,
    group="Model & Quantization Options",
    cli_metavar="<N>",
    cli_help="Enable DCP search. Optional explicit sizes; default is powers of 2 up to world size.",
)

PREFILL_CONTEXT_PARALLEL_SIZES = Param(
    name="pcp-sizes",
    data_type="integer[]",
    nargs="*",
    default=None,
    group="Model & Quantization Options",
    cli_metavar="<N>",
    cli_help="Enable PCP search. Optional explicit sizes; default is powers of 2 up to world size. "
    "PCP expands world_size (world = PCP × TP × DP × PP) and splits the token dimension during prefill. "
    "Not included in the default search space; must be explicitly specified.",
)

WORD_EMBEDDING_TP = Param(
    name="word-embedding-tp",
    data_type="string",
    default=None,
    choices=["col", "row"],
    group="Model & Quantization Options",
    cli_metavar="{col,row}",
    cli_help="Word embedding tensor parallel mode. Omitted disables embedding TP.",
)

# Performance Model Options (1 param)
PERFORMANCE_MODEL = Param(
    name="performance-model",
    data_type="string",
    default=None,
    choices=["analytic", "calibrated", "profiling"],
    cli_action="append",
    group="Performance Model Options",
    cli_metavar="{analytic,calibrated,profiling}",
    cli_help="Performance model type.",
)

# Debug Options (chrome_trace is already in shared.py)
DUMP_INPUT_SHAPES = Param(
    name="dump-input-shapes",
    data_type="boolean",
    default=False,
    cli_action="store_true",
    group="Debug",
    cli_help="Group operator result tables by input shapes. [default: off]",
)

# Service Options
TTFT_LIMIT = Param(
    name="ttft-limit",
    data_type="number",
    default=None,
    group="Service Options",
    cli_metavar="<FLOAT>",
    cli_aliases=("ttft-limits",),
    cli_dest="ttft_limits",
    cli_help="TTFT constraint under which to search for the best throughput.",
)

TPOT_LIMIT = Param(
    name="tpot-limit",
    data_type="number",
    default=None,
    group="Service Options",
    cli_metavar="<FLOAT>",
    cli_aliases=("tpot-limits",),
    cli_dest="tpot_limits",
    cli_help="TPOT constraint under which to search for the best throughput.",
)

MAX_BATCHED_TOKENS = Param(
    name="max-batched-tokens",
    data_type="integer",
    default=None,
    min=1,
    group="Service Options",
    cli_metavar="<N>",
    cli_help="Max batched tokens for one prefill or mixed prefill/decode step.",
)

MAX_CONCURRENCY = Param(
    name="max-concurrency",
    data_type="integer",
    default=None,
    min=1,
    group="Service Options",
    cli_metavar="<N>",
    cli_help="Maximum simultaneous requests per optimizer instance.",
)

BATCH_RANGE = Param(
    name="batch-range",
    data_type="integer[]",
    nargs="+",
    default=None,
    group="Service Options",
    cli_metavar="<N>",
    cli_help="Batch size range: min max, or a single max (min defaults to 1).",
    # Legacy behavior: argparse-level BatchRangeAction validates [min max]/[max]
    # ordering and positivity AND stores the int list. The adapter registers the
    # custom action class directly (see argparse_adapter cli_action handling).
    cli_action="batch_range",
)

SERVING_COST = Param(
    name="serving-cost",
    data_type="number",
    default=0,
    group="Service Options",
    cli_metavar="<FLOAT>",
    cli_help="Serving cost of service delivery.",
)

DISAGGREGATION = Param(
    name="disagg",
    data_type="boolean",
    default=False,
    cli_action="store_true",
    group="Service Options",
    cli_help="Run disaggregation mode.",
)

JOBS = Param(
    name="jobs",
    data_type="integer",
    default=8,
    min=1,
    group="Service Options",
    cli_short="j",
    cli_metavar="<N>",
    cli_help="Number of parallel jobs. Must be a positive integer.",
)

MAX_SEARCH_COMBINATIONS = Param(
    name="max-search-combinations",
    data_type="integer",
    default=100,  # DEFAULT_MAX_SEARCH_COMBINATIONS
    min=0,
    group="Service Options",
    cli_metavar="<N>",
    cli_help="Warn when TP/EP/MOE-DP/MTP search combinations exceed this value. Set 0 to disable the warning.",
)

CONCURRENCY_SEARCH_STRATEGY = Param(
    name="concurrency-search-strategy",
    data_type="string",
    default="exponential",
    choices=["exponential", "linear_exponential"],
    group="Service Options",
    cli_metavar="{exponential,linear_exponential}",
    cli_help="Concurrency search strategy.",
)

TARGET_QPS = Param(
    name="target-qps",
    data_type="number",
    default=None,
    min=0,
    # Numeric threshold: 0 means "strictly positive". Passing True here compares
    # against 1.0 and rejects every target at or below 1 req/s, which
    # low-throughput decode instances legitimately need.
    exclusive_min=0,
    group="Service Options",
    cli_metavar="<FLOAT>",
    cli_help=(
        "Target request QPS (req/s). When set, triggers capacity planning mode: "
        "the tool searches for the minimum device count that meets this QPS under "
        "the given SLO. If --num-devices is also set, it controls the TP search width; "
        "otherwise the device count is auto-derived: every power-of-2 budget from the "
        "device profile's comm_grid seed up to its capacity is searched and the results "
        "are merged, so the reported minimum is global across those budgets."
    ),
)

DUMP_ORIGINAL_RESULTS = Param(
    name="dump-original-results",
    data_type="boolean",
    default=False,
    cli_action="store_true",
    group="Debug Options",
    cli_help="If set, dump the original results for analysis.",
)

# MultiModal Options
IMAGE_BATCH_SIZE = Param(
    name="image-batch-size",
    data_type="integer",
    default=None,
    min=1,
    group="Multimodal Options",
    cli_metavar="<N>",
    cli_help="Number of images per request. If omitted, reuse batch_size for backward compatibility.",
)

IMAGE_HEIGHT = Param(
    name="image-height",
    data_type="integer",
    default=None,
    min=1,
    group="Multimodal Options",
    cli_metavar="<N>",
    cli_help="Height of the input images.",
)

IMAGE_WIDTH = Param(
    name="image-width",
    data_type="integer",
    default=None,
    min=1,
    group="Multimodal Options",
    cli_metavar="<N>",
    cli_help="Width of the input images.",
)

ENCODER_BUDGET = Param(
    name="encoder-budget",
    data_type="integer",
    default=None,
    min=1,
    group="Multimodal Options",
    cli_metavar="<N>",
    cli_help=(
        "Maximum image patch tokens the vision encoder can process in one wave. "
        "When a batch's total patches exceed it, the encoder runs in several "
        "serial waves and the vision time is charged once per wave."
    ),
)

IMAGE_CACHE_CAPACITY = Param(
    name="image-cache-capacity",
    data_type="integer",
    default=None,
    min=0,
    group="Multimodal Options",
    cli_metavar="<MIB>",
    cli_help=(
        "Static startup reservation (MiB) shared by the multimodal Encoder and Prefix "
        "caches; 0 or omitted disables both."
    ),
)

VISION_TP_SIZES = Param(
    name="vision-tp-sizes",
    data_type="integer[]",
    nargs="*",
    default=None,
    group="Multimodal Options",
    cli_metavar="<N>",
    cli_help=(
        "Search the vision tower's tensor-parallel degree. It is independent of --tp-size: "
        "the tower has its own shard degree, constrained only by the device world size and "
        "the vision head count. Each value is one candidate and must divide the world size; "
        "invalid values are skipped and counted. Omit to keep vision TP=1. Aggregation only: "
        "rejected on the --disagg / PD ratio paths."
    ),
)

ENCODER_BUDGETS = Param(
    name="encoder-budgets",
    data_type="integer[]",
    nargs="*",
    default=None,
    group="Multimodal Options",
    cli_metavar="<N>",
    cli_help=(
        "Search the vision-encoder wave budget (patch tokens per wave). Each value is one "
        "candidate; omit to keep the single --encoder-budget value. Undeployable values are "
        "skipped and counted. Aggregation only: rejected on the --disagg / PD ratio paths."
    ),
)

IMAGE_CACHE_CAPACITIES = Param(
    name="image-cache-capacities",
    data_type="integer[]",
    nargs="*",
    default=None,
    group="Multimodal Options",
    cli_metavar="<MIB>",
    cli_help=(
        "Search the multimodal Encoder/Prefix cache reservation (MiB). Each value is one "
        "candidate; omit to keep the single --image-cache-capacity value. Aggregation only: "
        "rejected on the --disagg / PD ratio paths."
    ),
)

# PD Ratio Optimization Options
PREFILL_DEVICES_PER_INSTANCE = Param(
    name="prefill-devices-per-instance",
    data_type="integer",
    default=None,
    min=1,
    group="PD Ratio Optimization Options",
    cli_metavar="<N>",
    cli_help="Number of devices per Prefill instance for PD ratio optimization.",
)

DECODE_DEVICES_PER_INSTANCE = Param(
    name="decode-devices-per-instance",
    data_type="integer",
    default=None,
    min=1,
    group="PD Ratio Optimization Options",
    cli_metavar="<N>",
    cli_help="Number of devices per Decode instance for PD ratio optimization.",
)

ENABLE_OPTIMIZE_PREFILL_DECODE_RATIO = Param(
    name="enable-optimize-prefill-decode-ratio",
    data_type="boolean",
    default=False,
    cli_action="store_true",
    group="PD Ratio Optimization Options",
    cli_help="Enable PD ratio optimization mode",
)

# KV Cache Offload Options (Wiki RFC ``rfc_kv_cache_offloading_en.md``)
ENABLE_DECODE_KV_OFFLOAD = Param(
    name="enable-decode-kv-offload",
    data_type="boolean",
    default=False,
    cli_action="store_true",
    group="KV Cache Offload Options",
    cli_help="Enable Decode sparse KV cache offload: move the device main KV to host, "
    "keep only indexer + a top-k hot buffer on device (Wiki RFC rfc_kv_cache_offloading_en.md).",
)

DECODE_OFFLOAD_BUFFER_MULTIPLIER = Param(
    name="decode-offload-buffer-multiplier",
    data_type="number",
    default=2.0,
    min=1.0,
    group="KV Cache Offload Options",
    cli_metavar="<FLOAT>",
    cli_help="Hot buffer size as a multiple of topk (>= 1: the buffer must hold at "
    "least one full top-k window for a positive hit rate to be deployable; upstream "
    "measures 80-90 percent hit rate at 2.0).",
)

DECODE_OFFLOAD_HIT_RATE = Param(
    name="decode-offload-hit-rate",
    data_type="number",
    default=0.85,
    min=0.0,
    max=1.0,
    group="KV Cache Offload Options",
    cli_metavar="<FLOAT>",
    cli_help="Top-k hot buffer hit rate for decode KV offload (conservative default 0.85).",
)

HOST_MEMORY_AVAILABLE_GB = Param(
    name="host-memory-available-gb",
    data_type="number",
    default=0.0,
    min=0.0,
    group="KV Cache Offload Options",
    cli_metavar="<FLOAT>",
    cli_help="Host memory budget for the offload KV pool in GB. 0 disables the host "
    "capacity check; when set, candidates whose offloaded KV pool exceeds the "
    "budget fail fast instead of returning undeployable results.",
)

ENABLE_PREFILL_KV_OFFLOAD = Param(
    name="enable-prefill-kv-offload",
    data_type="boolean",
    default=False,
    cli_action="store_true",
    group="KV Cache Offload Options",
    cli_help="Enable Prefill layerwise KV cache offload: N layers share B physical NPU "
    "buffers, the rest of the main KV lives on host (Wiki RFC rfc_kv_cache_offloading_en.md).",
)


# ── ModuleSpec definition ───────────────────────────────────────────


SPEC = ModuleSpec(
    module_id="throughput_optimizer",
    title="Throughput Optimizer",
    cli_prog="msmodeling inference throughput-optimizer",
    cli_description=(
        "Get best throughput for given input/output sequence length and SLO limits "
        "in aggregation mode or disaggregation mode."
    ),
    cli_examples=(
        "# Search TP on 8 devices\n"
        "msmodeling inference throughput-optimizer Qwen/Qwen3-32B "
        "--device TEST_DEVICE --num-devices 8 --input-length 1024 --output-length 512\n"
        "# Disaggregated prefill/decode search\n"
        "msmodeling inference throughput-optimizer Qwen/Qwen3-32B "
        "--num-devices 16 --input-length 1024 --output-length 512 --disagg"
    ),
    cli_output_help="Best-strategy tables on stdout. Optional chrome trace via --chrome-trace-file.",
    log_options=True,
    log_options_after_group="General Options",
    requires_model_id=True,
    validators=[
        # Declared first: clears --num-devices in capacity-planning auto mode so
        # the parallel-combination bound check below is deferred to CapacityPlanner.
        ValidatorRef(
            name="targetQpsNumDevicesSemantics",
            fn=V.target_qps_num_devices_semantics,
            wants_provided=True,
        ),
        ValidatorRef(name="ppLayerPartitions", fn=V.validate_pp_layer_partitions),
        ValidatorRef(name="profilingDatabaseRequired", fn=V.validate_profiling_database),
        ValidatorRef(name="validParallelCombo", fn=V.valid_parallel_combo),
        ValidatorRef(name="linearQuantMma", fn=V.linear_quant_mma),
        ValidatorRef(name="effectiveLenGe1", fn=V.effective_len_ge1_to),
        ValidatorRef(name="pdRatioMutexDisagg", fn=V.pd_ratio_mutex_disagg),
        ValidatorRef(name="mtpTokensVsAcceptanceRate", fn=V.mtp_tokens_vs_acceptance_rate),
        ValidatorRef(
            name="dsparkAdaptiveVerification",
            fn=V.dspark_adaptive_verification,
            wants_provided=True,
        ),
        ValidatorRef(
            name="draftDependentsRequireMethod",
            fn=V.draft_dependents_require_method,
            wants_provided=True,
        ),
        ValidatorRef(name="draftMtpMutex", fn=V.draft_mtp_mutex, wants_provided=True),
        ValidatorRef(name="draftLegacyMtpMutex", fn=V.draft_legacy_mtp_mutex, wants_provided=True),
        ValidatorRef(
            name="mtpRequiresNumSpeculativeTokens",
            fn=V.mtp_requires_num_speculative_tokens,
            wants_provided=True,
        ),
        ValidatorRef(name="mtpNoDraftLayers", fn=V.mtp_no_draft_layers),
        ValidatorRef(
            name="speculativeTokensPositive",
            fn=V.speculative_tokens_positive,
            wants_provided=True,
        ),
        ValidatorRef(
            name="mtpNoLegacyAcceptanceRate",
            fn=V.mtp_no_legacy_acceptance_rate,
            wants_provided=True,
        ),
        ValidatorRef(
            name="legacyMtpNoAcceptanceLength",
            fn=V.legacy_mtp_no_acceptance_length,
            wants_provided=True,
        ),
    ],
    fields=[
        # General Options
        S.MODEL_ID,
        S.NUM_DEVICES,
        S.RESERVED_MEMORY_GB.override(default=10.0),
        DEVICES,
        # Request
        INPUT_LENGTH,
        OUTPUT_LENGTH,
        # Model & Quantization Options
        S.COMPILE,
        S.COMPILE_ALLOW_GRAPH_BREAK.override(
            cli_help="If set, invoke torch.compile() on the model before inference. [default: off]",
        ),
        NUM_MTP_TOKENS,
        MTP_ACCEPTANCE_RATES,
        # Unified speculative decoding (multi-value NUM_SPECULATIVE_TOKENS; G2/G3 in validators.py)
        S.SPECULATIVE_METHOD,
        NUM_SPECULATIVE_TOKENS,
        S.ACCEPTANCE_LENGTH.override(group="Model & Quantization Options"),
        S.NUM_DRAFT_LAYERS,
        S.DRAFT_MODEL_CONFIG_PATH,
        S.DSPARK_MARKOV_RANK,
        S.DSPARK_MARKOV_HEAD,
        DSPARK_ADAPTIVE_VERIFICATION,
        DSPARK_ACCEPTANCE_RATES,
        DSPARK_ADAPTIVE_MAX_EVALUATIONS,
        S.PREFIX_CACHE_HIT_RATE.override(
            cli_help="Prefix cache hit rate for prefill token reuse. This is a token-level approximation in [0, 1). [default: 0.0]",
        ),
        S.QUANTIZE_LINEAR_ACTION,
        S.QUANTIZE_NON_EXPERT_LINEAR_ACTION.override(
            cli_help="Separate quantization type for non-expert linear layers.",
        ),
        S.MXFP4_GROUP_SIZE,
        S.QUANTIZE_ATTENTION_ACTION,
        TENSOR_PARALLEL_SIZES,
        EXPERT_PARALLEL_SIZES,
        MOE_DATA_PARALLEL_SIZES,
        PIPELINE_PARALLEL_SIZES,
        PIPELINE_LAYER_PARTITIONS,
        DECODE_CONTEXT_PARALLEL_SIZES,
        PREFILL_CONTEXT_PARALLEL_SIZES,
        S.SHARED_EXPERT_TP_SIZE.override(group="Model & Quantization Options"),
        S.QKV_IPROJ_TP_SIZE.override(group="Model & Quantization Options"),
        S.GPROJ_TP_SIZE.override(group="Model & Quantization Options"),
        O_PROJ_TP_SIZE.override(group="Model & Quantization Options", min=1),
        MLP_TP_SIZE.override(group="Model & Quantization Options", min=1),
        LMHEAD_TP_SIZE.override(group="Model & Quantization Options", min=1),
        S.MOE_ALLGATHER_TOKEN_THRESHOLD,
        S.COMPILATION_CONFIG,
        WORD_EMBEDDING_TP,
        # Performance Model Options
        PERFORMANCE_MODEL,
        S.PROFILING_DATABASE.override(cli_help="Profiling CSV database directory for 'profiling' mode."),
        S.ANALYTIC_CALIBRATION_PROFILE,
        S.ANALYTIC_CALIBRATION_STACK,
        # Debug Options
        HTML_FILE,
        DUMP_INPUT_SHAPES,
        S.CHROME_TRACE,
        S.TEMPLATE_GRAPH_OPTIMIZATION,
        # Service Options
        TTFT_LIMIT,
        TPOT_LIMIT,
        MAX_BATCHED_TOKENS,
        MAX_CONCURRENCY,
        BATCH_RANGE,
        SERVING_COST,
        DISAGGREGATION,
        JOBS,
        MAX_SEARCH_COMBINATIONS,
        CONCURRENCY_SEARCH_STRATEGY,
        TARGET_QPS,
        DUMP_ORIGINAL_RESULTS,
        # MultiModal Options
        IMAGE_BATCH_SIZE,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        ENCODER_BUDGET,
        IMAGE_CACHE_CAPACITY,
        VISION_TP_SIZES,
        ENCODER_BUDGETS,
        IMAGE_CACHE_CAPACITIES,
        # PD Ratio Optimization Options
        PREFILL_DEVICES_PER_INSTANCE,
        DECODE_DEVICES_PER_INSTANCE,
        ENABLE_OPTIMIZE_PREFILL_DECODE_RATIO,
        # KV Cache Offload Options
        ENABLE_DECODE_KV_OFFLOAD,
        DECODE_OFFLOAD_BUFFER_MULTIPLIER,
        DECODE_OFFLOAD_HIT_RATE,
        HOST_MEMORY_AVAILABLE_GB,
        ENABLE_PREFILL_KV_OFFLOAD,
    ],
)

# Workbook paths are local CLI inputs.
CLI_SPEC = replace(
    SPEC,
    fields=[*SPEC.fields, OP_EFFICIENCY_PROFILE, EXPORT_OP_EFFICIENCY, OP_EFFICIENCY_MATCH],
    validators=[*SPEC.validators, ValidatorRef(name="opEfficiencyOptions", fn=V.validate_op_efficiency_options)],
)
