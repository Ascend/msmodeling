# Throughput Optimizer Progressive Scenario Examples

This document uses the same DeepSeek-V3.1 model to run the PD co-deployment, quantization, parallel strategy search, MTP, PD disaggregation, and PD ratio cases in sequence. Each section describes the service purpose, parameter meanings, complete commands, and a brief interpretation of the results.

## 1. Preparation and Scenario Index

First complete the environment configuration in the [msModeling Installation Guide](../install_guide/msmodeling_install_guide.md). All cases use the following model, device profile, and request lengths:

| Parameter | Value in This Document | Meaning |
| --- | --- | --- |
| Model positional argument | `deepseek-ai/DeepSeek-V3.1` | Model ID. A local model configuration directory is also supported. |
| `--device` | `ATLAS_800_A3_752T_128G_DIE` | Device profile used in the simulation |
| `--num-devices` | `64` for regular cases | Number of devices per instance for regular co-deployment and PD disaggregation. It is the search upper bound when the PD ratio case automatically searches the instance scale, and the total budget is determined by the sum of the two values when the number of devices per P/D instance is fixed. |
| `--input-length` | `512` | Number of input tokens per request |
| `--output-length` | `128` | Number of output tokens per request |

If the model configuration has been downloaded locally through ModelScope, replace the model ID in each command with that directory. The cases use the default `analytic` performance model, which computes service metrics from the model structure, device profile, and scheduling simulation. The number of simulated devices is independent of the number of NPUs installed on the machine that runs the commands.

| Step | Service Goal | Configuration Added to the Preceding Cases | Main Output |
| --- | --- | --- | --- |
| [Basic PD Co-Deployment](#2-basic-pd-co-deployment) | Evaluate the throughput of P/D in the same instance | Model, number of devices, request lengths, and TPOT constraint | Throughput, TTFT, TPOT |
| [Quantization](#3-w8a8c8-quantization) | Evaluate throughput and memory after quantization | W8A8 dynamic linear layers, INT8 Attention | Throughput, weight/KV Cache memory |
| [Parallel Strategy Search](#4-tpepmoe-dp-parallel-strategy-search) | Select the parallel strategy for MoE models | TP, EP, and MoE-DP candidate lists | Optimal parallel configuration, candidate ranking |
| [MTP](#5-mtp-speculative-decoding) | Evaluate the effect of predicting multiple tokens in one forward pass | Speculative method, number of tokens, acceptance length | Throughput, TPOT, TTFT |
| [PD Disaggregation](#6-pd-disaggregation) | Evaluate the capability of the P and D phases separately | `--disagg` and the SLO of both phases | Prefill TTFT, Decode TPOT, phase throughput |
| [PD Ratio](#7-pd-ratio) | Plan the scale and number of P/D instances | Ratio switch, devices per instance, target QPS | P/D QPS, PD Ratio, instance count |

TTFT is the first token latency, and TPOT is the average output token interval after the first token. Throughput for co-deployment and Decode is expressed in output token/s. Throughput for Prefill is expressed in processed input token/s. The following values are simulation results.

## 2. Basic PD Co-Deployment

Use this case when Prefill and Decode share one service instance to estimate throughput under the specified request lengths and TPOT. An instance can use multiple devices. This first step searches only TP and keeps the default EP and MoE-DP configuration.

- `--tpot-limit 50`: Filters candidates by a per-token latency limit of `50 ms`.
- `--tp-sizes 8 16 32 64`: Searches four tensor parallelism degrees. DP is derived from the number of devices per instance and TP.
- `--quantize-linear-action DISABLED` and `--quantize-attention-action DISABLED`: Explicitly disables both quantization types in this section.

```bash
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V3.1 \
  --device ATLAS_800_A3_752T_128G_DIE --num-devices 64 \
  --input-length 512 --output-length 128 \
  --tp-sizes 8 16 32 64 \
  --quantize-linear-action DISABLED \
  --quantize-attention-action DISABLED \
  --tpot-limit 50 --log-level info
```

**Run summary**: The unquantized baseline outputs `Throughput=460.80 token/s`, `TTFT=300.36 ms`, and `TPOT=49.87 ms`. The optimal configuration is `TP=16`, `DP=4`, `EP=64`, and `MoE-DP=1`, with `batch_size=6` and a concurrency of `24`. This candidate has `weight_GB=28.94` and `kv_cache_GB=0.30`.

**Output and interpretation**: `Overall Best Configuration` reports the optimal throughput that satisfies `TPOT <= 50 ms`, and `Top ... PD Aggregated Configurations` lists the corresponding TP/DP, batch, and concurrency. The preceding results serve as the baseline for the quantization comparison in the next section. This case constrains only TPOT and reports TTFT as an observation metric.

**Parameter relationships**: Request lengths and the number of devices are positive integers. TP candidates must satisfy the model and device partition constraints. `concurrency` is the total concurrency of the instance, and `batch_size` is the local batch size. In the cases in this document, where PP=1, the total concurrency is calculated as `batch_size × DP`.

## 3. W8A8C8 Quantization

Use this case to evaluate the impact of quantization on throughput and memory under the same number of devices and request lengths. This section keeps the TP search range of section 2 and changes only the two quantization settings.

- `--quantize-linear-action W8A8_DYNAMIC`: Linear layers use W8A8 dynamic quantization.
- `--quantize-attention-action INT8`: Attention/KV Cache uses INT8 quantization.
- `W8A8C8` is the short name for this combination. The CLI uses two separate parameters and their enumeration values.

```bash
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V3.1 \
  --device ATLAS_800_A3_752T_128G_DIE --num-devices 64 \
  --input-length 512 --output-length 128 \
  --tp-sizes 8 16 32 64 \
  --quantize-linear-action W8A8_DYNAMIC \
  --quantize-attention-action INT8 \
  --tpot-limit 50 --log-level info
```

**Run summary**: The executed quantization case outputs `Throughput=2195.50 token/s`, `TTFT=662.63 ms`, and `TPOT=49.34 ms`. The optimal configuration is `TP=8`, `DP=8`, `EP=64`, and `MoE-DP=1`, with a concurrency of `120`.

**Result interpretation**: This configuration satisfies the TPOT limit of `50 ms`. When you compare it with section 2, also observe `Throughput`, `weight_GB`, `kv_cache_GB`, and the feasible concurrency to determine the impact of quantization under the current workload.

## 4. TP/EP/MoE-DP Parallel Strategy Search

Use this case to further select the MoE parallel strategy for DeepSeek-V3.1. It expands three search dimensions on top of the quantization case:

| Parameter | Service Meaning | Candidates in This Section |
| --- | --- | --- |
| `--tp-sizes` | Tensor parallelism degree of Attention and non-expert parts | `8 16 32 64` |
| `--ep-sizes` | Number of devices across which experts are distributed | `8 16 32 64` |
| `--moe-dp-sizes` | Number of MoE data parallel replicas | `1 2 4 8` |

```bash
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V3.1 \
  --device ATLAS_800_A3_752T_128G_DIE --num-devices 64 \
  --input-length 512 --output-length 128 \
  --tp-sizes 8 16 32 64 --ep-sizes 8 16 32 64 \
  --moe-dp-sizes 1 2 4 8 \
  --quantize-linear-action W8A8_DYNAMIC \
  --quantize-attention-action INT8 \
  --tpot-limit 50 --log-level info
```

**Parameter relationships**: The three candidate lists form `4 × 4 × 4 = 64` combinations to validate, and valid device partitions and model configurations enter the simulation. In this document, PP=1. Therefore, `DP = 64 / TP`. MoE divides EP, MoE-TP, and MoE-DP within the same device set. More candidates increase the search workload.

**Run summary and interpretation**: The optimal result remains `TP=8`, `DP=8`, `EP=64`, and `MoE-DP=1`, with a throughput of `2195.50 token/s` and a TPOT of `49.34 ms`. Among the candidates covered in this section, expanding the EP/MoE-DP search range does not change the recommended configuration of section 3. You can compare other candidates in the ranking table.

## 5. MTP Speculative Decoding

Use this case when the model supports MTP and you want to evaluate the impact of multi-token prediction on service throughput. The current mainline configures MTP through the unified speculative interface:

| Parameter | Type and Meaning | Value in This Example |
| --- | --- | --- |
| `--speculative-method` | Speculative method. `mtp` enables MTP modeling. | `mtp` |
| `--num-speculative-tokens` | List of positive integer candidates that excludes anchor and bonus tokens. Provide it explicitly when you use MTP. | `3` |
| `--acceptance-length` | Floating-point number that indicates the average number of accepted speculative tokens and participates in the Decode latency conversion | `2` |

The default acceptance length is `5.0`, and the calculation limits it to [0, `n`], where `n` is the number of speculative tokens. This example sets it explicitly to `2`.

```bash
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V3.1 \
  --device ATLAS_800_A3_752T_128G_DIE --num-devices 64 \
  --input-length 512 --output-length 128 \
  --quantize-linear-action W8A8_DYNAMIC \
  --quantize-attention-action INT8 \
  --speculative-method mtp --num-speculative-tokens 3 \
  --acceptance-length 2 --tpot-limit 50 --log-level info
```

**Modeling method**: First calculate the time of the forward pass in the current round after MTP is enabled, then convert it by the average number of output tokens:

```text
A = min(max(acceptance_length, 0), n)
Decode time per output token = MTP forward time in the current round / (1 + A)
```

In this example, `n=3` and `A=2`. Therefore, each round outputs `1 + 2 = 3` tokens on average. `--num-speculative-tokens` accepts multiple candidates and expands the search space together with TP, EP, and MoE-DP. This section fixes it at `3` and uses the default TP search range.

**Run summary**: `Throughput=17837.34 token/s`, `TTFT=3138.08 ms`, and `TPOT=49.55 ms`.

**Result interpretation**: This configuration satisfies the TPOT limit of `50 ms`. MTP increases the prediction workload of each forward pass while increasing the average number of output tokens. On this basis, the optimizer searches for the concurrency again and calculates throughput. TTFT is still reported as the first token metric of the co-deployment service.

## 6. PD Disaggregation

Use this case when Prefill and Decode are deployed independently to find the parallelism and concurrency of both phases separately. It keeps W8A8C8, disables MTP, adds `--disagg`, and sets the TTFT and TPOT limits separately.

```bash
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V3.1 \
  --device ATLAS_800_A3_752T_128G_DIE --num-devices 64 \
  --input-length 512 --output-length 128 \
  --quantize-linear-action W8A8_DYNAMIC \
  --quantize-attention-action INT8 \
  --disagg --ttft-limit 2000 --tpot-limit 50 --log-level info
```

**Parameters and output**: This command outputs a candidate table for Prefill and another for Decode. `--ttft-limit 2000` filters Prefill and `--tpot-limit 50` filters Decode. When you provide only one SLO, only the corresponding phase runs.

| Phase | Optimal Configuration | Throughput | Phase Latency |
| --- | --- | ---: | ---: |
| Prefill | TP=1, DP=64, EP=64, concurrency=512 | 143366.21 input token/s | TTFT=1828.49 ms |
| Decode | TP=4, DP=16, EP=64, concurrency=320 | 6425.59 output token/s | TPOT=49.80 ms |

**Result interpretation**: The two phases satisfy `TTFT <= 2000 ms` and `TPOT <= 50 ms` respectively. Prefill and Decode recommend different TP and concurrency values. Therefore, they suit different instance configurations. Prefill throughput counts input tokens, and Decode throughput counts output tokens. The phase QPS of both is used to plan the P/D capability ratio in the next step.

## 7. PD Ratio

Use this case to plan the number of instances that meet the target request QPS after the scale of a single P/D instance is determined. This section sets the scale of a single P instance and a single D instance to `32` devices each and continues to use the same model, quantization configuration, and request lengths.

- `--enable-optimize-prefill-decode-ratio`: Optimizes P and D separately and summarizes the ratio.
- `--prefill-devices-per-instance 32` and `--decode-devices-per-instance 32`: Specifies the number of devices per instance for each phase. Configures the two parameters as a pair.
- `--target-qps 1`: Sets the target to `1 req/s` and enables capacity planning.
- When the number of devices per P/D instance is fixed, the total device budget is determined by the sum of the P and D values. In this example, `32 + 32 = 64`, and the final instance count is read from the capacity planning candidate table.

```bash
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V3.1 \
  --device ATLAS_800_A3_752T_128G_DIE \
  --input-length 512 --output-length 128 \
  --quantize-linear-action W8A8_DYNAMIC \
  --quantize-attention-action INT8 \
  --target-qps 1 --enable-optimize-prefill-decode-ratio \
  --prefill-devices-per-instance 32 \
  --decode-devices-per-instance 32 --log-level info
```

**Run summary**: `P QPS=144.21 req/s`, `D QPS=456.82 req/s`, and `PD Ratio=3.17`.

**Result interpretation**: The theoretical P:D instance ratio is `D QPS / P QPS = 456.82 / 144.21 ≈ 3.17`, which means that about `3.17` Prefill instances correspond to one Decode instance. Read the actual integer instance count and total device count from the capacity planning candidate table, and use the smaller processing capability of the two sides as the balanced QPS. The command in this section sets no TTFT or TPOT limit. Therefore, the results reflect the phase processing capability under this command.

**Mode relationship**: PD ratio mode already runs P and D optimization internally. Therefore, it and `--disagg` are two independent entry points. When you calculate only the ratio under a fixed device budget, omit `--target-qps`. If the number of devices per P/D instance is fixed, the total budget is still determined by the sum of the two values. `--num-devices` limits the search range only when you omit both per-instance device counts and use automatic instance scale search.
