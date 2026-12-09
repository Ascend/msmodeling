# Text Generate Parameter Guidance

This reference summarizes high-value parameters for `python -m cli.inference.text_generate`.

## Required Or Core Parameters

- `model_id`: prefer a reviewed absolute local model path for safe local mode. Hugging Face or ModelScope
  model ids are still accepted, but they may execute remote Python code through `trust_remote_code=True` and
  are not security-guaranteed by msmodeling.
- `--device`: target device profile; default is `TEST_DEVICE`, but real planning should specify a concrete profile.
- `--num-devices`: total device/process count; default is `1`.
- `--reserved-memory-gb`: device memory in GB reserved for system usage; must be non-negative; default is `0.0`.
- `--num-queries`: number of parallel inference queries in one batch; required.
- `--query-length`: new input sequence length in tokens; required.
- `--context-length`: existing context length in tokens; default is `0`.
- `--decode`: enables autoregressive decoding mode; omit for prefill-only simulation.

## Optimization And Quantization

- `--compile`: enables compiled path simulation; the skill adds it by default for realistic compiled-path validation, shows the assumption, and lets the user disable it before execution.
- `--fusion-plugin`: path to a fusion plugin `.py` file; requires `--compile` and may be repeated; default is `None`.
- `--compile-allow-graph-break`: allows graph breaks during compile for dynamic models.
- `--compilation-config`: enables specific compilation features dynamically. Options: `enable_multistream`, `enable_sequence_parallel`, `enable_matmul_allreduce`, `enable_dispatch_ffn_combine`. Multiple values can be passed, e.g. `--compilation-config enable_sequence_parallel enable_dispatch_ffn_combine`. When omitted, all compilation features remain disabled.
- `--quantize-linear-action`: default is `W8A8_DYNAMIC`.
- `--quantize-non-expert-linear-action`: overrides matching non-expert and shared-expert linear layers; routed experts keep `--quantize-linear-action`; default is `DISABLED` (no override).
- `--quantize-attention-action`: default is `DISABLED`.
- `--quantize-lmhead`: off by default because LM head quantization can affect accuracy. Takes effect only when
  `--quantize-linear-action` is not `DISABLED`; uses the same action and removes the default LM head exclusion,
  while preserving other model exclusions.
- `--mxfp4-group-size`: default is `32`; relevant when linear quantization is `W4A4_MXFP`.

## Parallelism

- `--tp-size`: tensor parallel size for the whole model; default is `1`.
- `--pp-size`: pipeline parallel size; `tp-size * dp-size * pp-size` must equal `num-devices`; default is `1`.
- `--dcp-size`: decode context parallel size; reuses TP devices and must divide `--tp-size`; GQA with DCP > 1 requires `num_key_value_heads >= tp-size / dcp-size`; default is `1`.
- `--dp-size`: data parallel size for the whole model; optional.
- `--ep-size`: expert parallel size; default is `1`.
- `--o-proj-tp-size`, `--o-proj-dp-size`: attention output projection overrides.
- `--mlp-tp-size`, `--mlp-dp-size`: MLP layer overrides.
- `--lmhead-tp-size`, `--lmhead-dp-size`: LM head overrides.
- `--moe-tp-size`, `--moe-dp-size`: expert-layer overrides.
- `--word-embedding-tp`: enables word embedding TP with `col` or `row`.
- `--enable-redundant-experts`: enables redundant experts for relevant MoE layouts.
- `--shared-expert-tp-size`: sets shared expert DP-axis local TP. Default 1 uses global TP.
- `--enable-external-shared-experts`: uses external shared experts.
- `--host-external-shared-experts`: hosts external shared experts on the current device.

## Prefix Cache And MTP

- `--prefix-cache-hit-rate`: token-level prefix cache hit-rate approximation in `[0, 1)`.
- `--num-mtp-tokens`: number of MTP tokens; use only for models with MTP capability.
- `--disable-repetition`: preserves original transformer behavior instead of exploiting repetition patterns.

## Multimodal

- `--vision-tp-size`: vision tensor parallel size; `vision-tp-size * pp-size` must divide `num-devices`; default is `1`.
- `--image-batch-size`: batch size for image processing.
- `--image-height`: input image height.
- `--image-width`: input image width.

If any image option is needed, collect all three values.

## Performance Model And Debug

After the candidate command is generated, always present `--chrome-trace`, `--graph-log-url`, and `--dump-input-shapes` as optional Debug/Trace choices before final execution confirmation.

- `--performance-model analytic`: default roofline-style model.
- `--performance-model profiling`: empirical model backed by profiling CSV data.
- `--performance-model`: may be repeated (argparse `append`) to compare `analytic`, `calibrated`, and `profiling` models, e.g. `--performance-model analytic --performance-model profiling`; `calibrated` requires `--analytic-calibration-profile`; default is `analytic`.
- `--profiling-database`: required for profiling mode.
- `--disable-profiling-interpolation`: disables the extra interpolation wrapper in profiling mode; base interpolation remains enabled; default is `False`.
- `--export-empirical-metrics`: developer export path; requires profiling mode.
- `--chrome-trace`: writes a Chrome trace file.
- `--graph-log-url`: dumps compiled graphs when compile is enabled.
- `--dump-input-shapes`: groups table averages by input shapes.
- `--dump-op-bound-results`: dumps per-operator memory, communication, MMA, and GP bound ratios; default is `False`.
- `--num-hidden-layers-override`: debug-only hidden layer override.
- `--remote-source`: `huggingface` by default; use `modelscope` when requested.
- `--log-level`: defaults to `error`; use `info` or `debug` for troubleshooting.

## Common Templates

Prefill-only analytic validation:

```powershell
python -m cli.inference.text_generate MODEL_ID --device DEVICE --num-devices N --num-queries B --query-length INPUT_TOKENS --context-length 0 --tp-size TP --compile
```

Decode validation:

```powershell
python -m cli.inference.text_generate MODEL_ID --device DEVICE --num-devices N --num-queries B --query-length INPUT_TOKENS --context-length CONTEXT_TOKENS --decode --tp-size TP --compile
```

Profiling validation:

```powershell
python -m cli.inference.text_generate MODEL_ID --device DEVICE --num-devices N --num-queries B --query-length INPUT_TOKENS --performance-model profiling --profiling-database PATH
```
