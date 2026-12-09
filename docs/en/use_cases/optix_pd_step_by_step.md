# Use Case: Searching for PD Disaggregation Serving Parameters and Instance Ratios with PSO

New to this feature? See the [Quick Start Guide](../quick_start/optix_pso_pd_disaggregation.md) first to copy the configuration, run the commands, and check the results of a concrete example. This document provides the complete parameter descriptions and advanced configurations.

When you deploy a Prefill-Decode (PD) disaggregation service, you need to determine two things: which parameters each Prefill (P) and Decode (D) instance uses, and how many instances of each to deploy. This document describes how to use OptiX to measure the processing capability of P and D separately, obtain the serving parameters and the instance ratio, and then adjust the concurrency and the request rate for the complete deployed service.

The whole procedure consists of three steps:

1. Run `pd_disagg`. OptiX starts vLLM in sequence, searches for the serving parameters of a single P instance and a single D instance, and calculates the ratio.
2. Based on the search results, use your existing deployment tool to start the P and D instances and the Proxy, and configure request forwarding and KV cache transmission.
3. Run the `standard` fine-tuning mode to benchmark the complete PD service through the Proxy and adjust the load parameters.

If the complete PD service is already deployed and you only need to adjust the benchmark concurrency and request rate, you can start directly from [Step 5](#step-3-fine-tuning-the-complete-pd-service).

<a id="running-the-complete-process-with-a-single-command"></a>

## 1 Running the Complete Process with a Single Command

The `pd_disagg.full_service.enabled` switch controls whether OptiX runs the complete pipeline. The default value is `false`. When you set it to `true`, the same command performs the P search, the D search, the ratio recommendation, the deployment of the complete PD service, and the load fine-tuning in sequence, with no manual deployment or second OptiX start in between. When you set it to `false`, OptiX runs only the P/D search and the ratio recommendation, and skips the pre-check, the deployment, and the benchmark of the complete service. You can retain the other complete service settings. Existing configurations that omit this switch are now treated as disabled. To run the complete process, add `enabled = true` explicitly.

```toml
[pd_disagg.full_service]
enabled = true  # false: search P/D only and recommend the ratio. true: continue to deploy the complete PD service and fine-tune the load
```

When you enable the switch, you still need to fill in the load search ranges and the deployment information in the following complete process template.

When you prepare the environment for the first time, install the existing PD plugin. You need to reinstall it after you run `uv sync` again:

```bash
uv pip install --python .venv/bin/python -e contrib/optix/vllm_pd_simulator
```

Copy the [complete process configuration template](examples/optix_pd_disaggregation/full_pipeline.toml), and fill in the search parameters, the model, the AISBench short names, and the devices, communication NICs, and Proxy addresses that are allowed in `cluster.hosts` and `vllm_pd.nodes` for your environment. The template shows 24 devices with 8 devices per P/D instance. The paths are resolved relative to the repository root.

```bash
uv run --no-sync msmodeling optix --mode pd_disagg -c ./pd_full.toml
```

- When the device pool uses `role="auto"`, OptiX splits it into P and D automatically according to the recommended instance counts. `prefill` and `decode` can restrict the device roles, and you must reserve enough devices for the corresponding role. You can leave devices unused, which is controlled by `use_full_device`. This process requires a flat `vllm_pd.nodes` list and does not accept the old manual group layout.
- The serving parameters of P and D and their respective fixed startup parameters are passed to the deployment plugin automatically. The TP×DP of each side must match the number of devices per instance on that side. The current plugin requires PP=1. DP>1 applies to MoE models.
- `full_service.target_field` configures only `CONCURRENCY`, `REQUESTRATE`, and the optional `NUM_PROMPTS`, and the first two must be present. The final phase fixes the ratio and the serving parameters, and reuses the same load settings for service fine-tuning. It does not run PSO again.
- vLLM parameters that apply only to real PD nodes can be placed in `full_service.prefill_additional_config`/`decode_additional_config`, and they are merged into the `--additional-config` of the corresponding role, for example, `decode_additional_config = { recompute_scheduler_enable = true }`. Single-side searches do not enable them, and the searched parameters still take precedence.
- The final phase configures the end-to-end TTFT/TPOT targets and the benchmark load separately, and uses the full output length. `vllm_benchmark`, `ais_bench`, and `aisbench_auto` are supported, and the tool binds the Proxy address automatically. AISBench can reuse the D model configuration, which requires a single explicit model and a literal address, and the configuration file is restored after the run.
- SSH access, the model, vLLM, CANN, the KV Connector, and the Proxy scripts must be ready before execution. The deployment plugin starts and stops the services and performs health checks. All resources must be dedicated to this test. Single-side searches still run in sequence on the devices configured on the current controller.

When you set `enabled = true`, view **`output/pd_disagg/<run_id>/final_result.md`** directly after the run finishes. The command prints the path of this file at the end. The report presents the following in a single file:

- The complete process status, and the throughput, TTFT, TPOT, success rate, and per-item SLO results of the complete service.
- The final concurrency, request rate, and benchmark command overrides.
- The final P/D serving parameters, the single-side load and metrics, the theoretical ratio, and the actual instance counts.
- The actual machines, containers, physical devices, Proxy addresses, and the complete deployment configuration, which is embedded as JSON for direct checking and extraction.

If the process fails midway, the same report records the failed phase, the error, and the phase results that are already saved. It does not mark missing metrics as meeting the target. `status="completed"` indicates that the process is complete, and `full_service.slo_met` separately indicates whether all performance targets are met.

The existing `pd_disagg_summary.json`, `full_service/deployment.json`, the `phase_result.json` of each phase, and the CSV files are retained for traceability. For daily checks of the final result, you do not need to open them one by one. When `enabled = false` or the complete service is not configured, this report is not generated, and the status, files, and viewing method of step-by-step mode remain unchanged. The complete service stops automatically after it finishes.


<a id="choosing-the-full-service-fine-tuning-algorithm"></a>

### 1.1 Choosing the Full-Service Fine-Tuning Algorithm

Set `fine_tune_mode` in `[pd_disagg.full_service]`. This setting is independent of the top-level and single-side modes.

- `pd_mixed` is the default. It adjusts concurrency and request rate in proportion to latency deviations and supports a fixed request rate.
- `pd_disaggregation` probes the Proxy at an unlimited request rate (`0`) to measure QPS. It uses that QPS to initialize the finite request rate, adjusts concurrency based on TPOT, and then adjusts request rate toward the TTFT range `[0.8 * ttft_slo, ttft_slo]` when concurrency cannot change further. Configure an adjustable `REQUESTRATE` with no `constant`, `min < max`, and `max > 0`. The range must cover the measured QPS.

Both algorithms reuse the running deployment, skip PSO, and disable separate request-rate calibration. The top-level `max_fine_tune` limits refinement iterations. Final selection prefers the highest request throughput among candidates meeting the TTFT, TPOT, and success-rate SLOs. The report records the selected algorithm.

<a id="reusing-search-results-to-retry-the-full-service"></a>

### 1.2 Reusing Search Results to Retry the Full Service

When both single-side searches succeeded, set the path to the previous run directory or to its `pd_disagg_summary.json`:

```toml
[pd_disagg.full_service]
enabled = true
search_result_path = "./output/pd_disagg/previous_run_id"
```

Keep `prefill/phase_result.json` and `decode/phase_result.json` beside the summary. Both phases must report success and include the selected serving parameters and valid request throughput. The previous overall run can have failed, and the original benchmark logs and CSV files are optional. The import uses one selected P/D pair. A fresh search uses `top_k` to include additional candidates.

Rerun the same `--mode pd_disagg` command above. OptiX imports the selected parameters and QPS, recalculates the ratio for the current device budget, and deploys and refines the service. It records the source in the new run. With the path omitted, OptiX performs both searches. With the full service disabled, it ignores the path.

New artifacts record the model, devices per instance, and a fingerprint of the single-side serving configuration. If the single-side serving configuration changes, run the search again. For older artifacts without a fingerprint, verify the original model, TP/DP, devices per instance, workload, and hardware before reuse.

<a id="preparing-the-environment-and-configuration-files"></a>

<a id="1-preparing-the-environment-and-configuration-files"></a>

## 2 Preparing the Environment and Configuration Files

First install OptiX as described in [Environment Preparation and Installation](../user_guide/msmodeling_optix_user_guide.md#4-environment-preparation-and-installation), and confirm that `vllm` and the benchmark tool you choose are available in the runtime environment.

This document uses `vllm_benchmark` as an example, with 16 devices, 4 devices per P instance, and 2 devices per D instance, an input of 1024 tokens, an output of 256 tokens, and 500 requests per benchmark run. These values are used only to explain the configuration method. When you use the tool in practice, replace them with your own hardware, load, and latency targets. For the configuration template and other common fields, see [optix/config.toml](../../../optix/config.toml) and [Configuration File Description](../user_guide/optix/configuration.md#7-configuration-file-description).

<a id="step-1-searching-for-pd-serving-parameters"></a>

<a id="2-searching-for-pd-serving-parameters"></a>

## 3 Searching for P/D Serving Parameters

<a id="1-setting-common-serving-information-and-the-run-mode"></a>

<a id="21-setting-common-serving-information-and-the-run-mode"></a>

### 3.1 Setting Common Serving Information and the Run Mode

Edit `pd_disagg_config.toml`:

```toml
optimizer_strategy = "pso"
output = "./result"
skip_pso = false
manage_simulator_lifecycle = true
use_request_rate_calibration = false

[vllm.command]
host = "127.0.0.1"
port = "8000"
model = "/path/to/model"
served_model_name = "pd-model"
others = ""

[vllm_benchmark.command]
dataset_name = "random"
```

Replace `/path/to/model` with the weight directory. This example assumes that OptiX and the vLLM used for the search run on the same machine. Ensure that the port is not in use.

| Parameter | Meaning of the Setting in This Example |
|---|---|
| skip_pso = false | Run the PSO serving parameter search. In `pd_disagg` mode, this value must be `false`. |
| manage_simulator_lifecycle = true | OptiX starts and stops the vLLM service used for the search. In `pd_disagg` mode, this value must be `true`. |
| use_request_rate_calibration = false | Do not add request rate calibration rounds. During the search, the concurrency can vary and the request rate uses the maximum value: if the range contains 0, use 0 (no rate limit). Otherwise, use `max`. This setting is also used to enable the Decode warm-up benchmark runs described later. |

<a id="2-setting-the-number-of-devices-and-the-benchmark-parameters-for-both-phases"></a>

<a id="22-setting-the-number-of-devices-and-the-benchmark-parameters-for-both-phases"></a>

### 3.2 Setting the Number of Devices and the Benchmark Parameters for Both Phases

In the same file, add or modify:

```toml
[pd_disagg]
total_devices = 16
prefill_devices_per_instance = 4
decode_devices_per_instance = 2
top_k = 3
use_full_device = true
phase_output_dir = "pd_disagg"

[pd_disagg.prefill]
engine = "vllm"
benchmark_policy = "vllm_benchmark"
n_particles = 8
iters = 4
benchmark_run_count = 1
ttft_slo = 2.0
ttft_penalty = 1
tpot_penalty = 0
fine_tune_mode = "pd_mixed"

[pd_disagg.prefill.simulator_command_overrides]
others = "--tensor-parallel-size 4 --no-enable-prefix-caching"

[pd_disagg.prefill.benchmark_command_overrides]
others = "--seed 1024 --num-prompts 500 --random-input-len 1024 --random-output-len 1"

[pd_disagg.decode]
engine = "vllm"
benchmark_policy = "vllm_benchmark"
n_particles = 12
iters = 6
benchmark_run_count = 2
tpot_slo = 0.05
ttft_penalty = 0
tpot_penalty = 1
fine_tune_mode = "pd_disaggregation"

[pd_disagg.decode.simulator_command_overrides]
others = "--tensor-parallel-size 2 --enable-prefix-caching"

[pd_disagg.decode.benchmark_command_overrides]
others = "--seed 1024 --num-prompts 500 --random-input-len 1024 --random-output-len 256"
```

The P phase sets the output length to 1 so that requests end after the first token, which mainly measures the processing capability of Prefill. The D phase enables prefix caching and runs two consecutive benchmark runs on the same group of candidates: the first run fills the cache, and the second run records the metrics. The two runs share one vLLM instance, and the warm-up result of the first round is not counted toward the search score or the ratio.

The two Decode rounds must issue identical requests. Therefore, the example sets `--seed 1024` in the **benchmark command**. The input and output lengths, the number of requests, the concurrency, and the request rate must also remain consistent. Setting the seed only in `vllm serve` cannot make the benchmark requests identical. Cache warm-up can reduce the effect of Prefill on the standalone D benchmark, but the performance of the complete PD pipeline still needs to be verified in Step 5.

If the current model or engine does not support prefix caching for this scenario, set `--no-enable-prefix-caching` explicitly in the standalone D benchmark and in the corresponding role of the complete PD service. In this case, the repeated benchmark runs can still warm up the runtime environment, but the standalone D requests include the Prefill cost. Therefore, their throughput cannot be regarded as pure Decode capacity.

| Parameter | Meaning and How to Modify It |
|---|---|
| total_devices | The total device budget of the final deployment pool (it must fit at least one prefill instance plus one decode instance). It is used to calculate the instance ratio and does not allocate specific device IDs. |
| prefill_devices_per_instance/decode_devices_per_instance | The number of devices used by each P/D instance. In this example, they correspond to `--tensor-parallel-size 4/2`. Set the total number of devices and these two parameters together. When all three are 0, only the theoretical ratio is calculated. |
| use_full_device | When set to `true`, only combinations that use up exactly the total number of devices are recommended. When set to `false`, remaining devices are allowed. |
| top_k | Controls the number of candidates retained in the phases and the number of fine-tuning rounds. The default value is 3. Setting it to 0 skips the fine-tuning in the P/D phases, but the optimal PSO result is still verified and the ratio is still calculated. When the device count constraint allows, an integer instance recommendation is still provided. |
| n_particles/iters | The number of PSO particles and iterations. Increasing them usually produces more candidate benchmark runs. In addition, the baseline, verification, and fine-tuning steps also add overhead. You can set these parameters separately for P and D. Items that are omitted inherit the top-level values with the same names. |
| benchmark_run_count | The number of benchmark runs for each group of candidates on the same service instance. The default value is 1. When it is greater than 1, the first N−1 runs are warm-up runs and the last run is scored. `use_request_rate_calibration=false` is also required. |
| ttft_slo/tpot_slo | The latency target of the current phase. In this example, P focuses on TTFT and D focuses on TPOT. 0.05 seconds is 50 milliseconds. |
| ttft_penalty/tpot_penalty | How latency affects the score. When set to 0, this item does not affect which candidate is better. In the example, P is not scored by TPOT and D is not scored by TTFT. |
| simulator_command_overrides | Modifies the vLLM startup configuration of the current phase, such as `port`, `model`, and `others`, without affecting the other phase. |
| benchmark_command_overrides | Modifies the benchmark command configuration of the current phase, such as the input and output lengths in the example. |
| phase_output_dir | The name of the P/D result directory, which is located in `output`. The default value is `pd_disagg`. |
| machines / chips_per_node | Per-phase machine binding: embed the machine list directly in the phase as `[[pd_disagg.<phase>.machines]]` (the first machine acts as the master node, the rest are workers) together with the per-node device count `chips_per_node`; the optional `env` injects environment variables for that fleet. When `machines` is set, the phase must also use `engine = "multihost_infer"` — configuring one without the other fails at load time. Without `machines`, the phase stays in single-machine mode. Each phase independently decides whether to bind and which machines to bind; a bound phase runs its single-side search on its own machines. Binding both phases is recommended so the ratio conclusion reflects the full cross-machine deployment. |

The topology flags (`--tensor-parallel-size` / `--data-parallel-size`) for a bound phase are resolved in the same order the launcher uses: a phase-level `simulator_command_overrides.others` wins when present (an empty string clears the shared value wholesale); next, the `TP` / `DP` environment variables in the phase `env`; when neither is set, the launcher defaults (tp=1, dp=machine count) would only start a half-empty fleet, so the preflight rejects the config and asks for explicit values. Both spellings (`--flag value` and `--flag=value`) are parsed exactly as the launcher passes them through.

A bound machine fleet must satisfy all of the following topology constraints:

- `tp × dp == machine count × chips_per_node`: the search unit occupies the entire bound fleet (`chips_per_node` is the NPU count per machine and binds whole machines — 8 for a full A2 node, 16 for a full A3 node);
- `prefill_devices_per_instance` / `decode_devices_per_instance` for the current phase equals that product;
- `dp` is divisible by the machine count, so every machine runs the same number of DP replicas.

The cluster file is written to the run directory when each phase dispatches for the first time and represents the machine facts of that phase; it is not re-checked within the same run, and a changed `machines` list is rejected as a content mismatch on the next run (use a fresh run id instead).

The following is a standalone, complete binding example. Do not merge it with the single-machine 16-device example above. P and D share the same two machines with 8 devices per node, `tp=4`, and `dp=4`; each instance therefore occupies 16 devices — for this homogeneous case, copy the `machines` list into the decode section; for heterogeneous searches, embed each phase's own machines and point the hosts at them. Note that `total_devices` is the budget of the final deployment pool — the example deploys one prefill instance plus one decode instance, 32 devices in total, which is not the 16-device capacity of a single bound fleet:

```toml
[pd_disagg]
total_devices = 32
prefill_devices_per_instance = 16
decode_devices_per_instance = 16

[pd_disagg.prefill]
engine = "multihost_infer"
chips_per_node = 8

[[pd_disagg.prefill.machines]]
host = "192.0.2.10"
ssh_user = "optix"
nic_name = "enp194s0f0"

[[pd_disagg.prefill.machines]]
host = "192.0.2.11"
ssh_user = "optix"

[pd_disagg.prefill.simulator_command_overrides]
port = "8001"
others = "--tensor-parallel-size 4 --data-parallel-size 4"
# After the cluster is bound, the benchmark automatically targets this phase's
# service (the fleet's first node and port), so no benchmark address is needed.
# To set it explicitly, uncomment the following (explicit values win):
# [pd_disagg.prefill.benchmark_command_overrides]
# host = "192.0.2.10"
# port = "8001"

[pd_disagg.decode]
engine = "multihost_infer"
chips_per_node = 8

[[pd_disagg.decode.machines]]
host = "192.0.2.10"
ssh_user = "optix"
nic_name = "enp194s0f0"

[[pd_disagg.decode.machines]]
host = "192.0.2.11"
ssh_user = "optix"

[pd_disagg.decode.simulator_command_overrides]
port = "8002"
others = "--tensor-parallel-size 4 --data-parallel-size 4"
# The benchmark follows this phase's service automatically; the explicit form
# is the same as the prefill one above:
# [pd_disagg.decode.benchmark_command_overrides]
# host = "192.0.2.10"
# port = "8002"
```

Replace the addresses and the non-root SSH user with your actual values. This single configuration file is all you maintain: before each bound phase is dispatched, the tool renders the machines bound by that phase into the launcher configuration inside the current run directory (`cluster_prefill.toml` / `cluster_decode.toml`), so no hand-written cluster files are needed and the run directory archives exactly the machines the search used. The benchmark target is aligned automatically too: a cluster-bound phase benchmarks against its own service endpoint (the fleet's first node and the port after phase overrides), while an explicit `host` / `port` in `benchmark_command_overrides` wins. The first machine in `machines` acts as the master node and the rest are workers. `nic_name` is optional; when unset, the launcher detects it automatically before optimization starts. `ssh_port` defaults to `22`, and containerized nodes may set `docker_container_id`. The bound machines are used for the single-side searches only: the complete-service stage still deploys from the hand-written node pool in the `[vllm_pd]` configuration (`[[vllm_pd.nodes]]`), exactly as in single-machine mode.

A phase-level override of `others` replaces the entire string. If the common configuration still contains necessary startup parameters such as quantization, keep them in the `others` of both phases as well.

<a id="3-configuring-the-search-space-for-serving-parameters-and-loads"></a>

<a id="23-configuring-the-search-space-for-serving-parameters-and-loads"></a>

### 3.3 Configuring the Search Space for Serving Parameters and Loads

Continue to add the following search fields to `pd_disagg_config.toml`. P and D each have their own complete `target_field` list. After you configure a non-empty list for a phase, that phase uses this list and no longer merges the search fields of the common plugin. Therefore, you need to list the serving parameters, the concurrency, and the request rate.

```toml
[[pd_disagg.prefill.target_field]]
name = "MAX_NUM_BATCHED_TOKENS"
config_position = "run"
min = 8192
max = 65536
dtype = "int"
value = 8192

[[pd_disagg.prefill.target_field]]
name = "MAX_NUM_SEQS"
config_position = "run"
min = 8
max = 128
dtype = "int"
value = 32

[[pd_disagg.prefill.target_field]]
name = "CONCURRENCY"
config_position = "env"
min = 1
max = 256
dtype = "int"
value = 32

[[pd_disagg.prefill.target_field]]
name = "REQUESTRATE"
config_position = "env"
min = 0
max = 0
dtype = "float"
value = 0

[[pd_disagg.decode.target_field]]
name = "MAX_NUM_BATCHED_TOKENS"
config_position = "run"
min = 128
max = 4096
dtype = "int"
value = 512

[[pd_disagg.decode.target_field]]
name = "MAX_NUM_SEQS"
config_position = "run"
min = 32
max = 512
dtype = "int"
value = 64

[[pd_disagg.decode.target_field]]
name = "CONCURRENCY"
config_position = "env"
min = 1
max = 1000
dtype = "int"
value = 100

[[pd_disagg.decode.target_field]]
name = "REQUESTRATE"
config_position = "env"
min = 1
max = 1000
dtype = "float"
value = 100
```

The `value` of each field is the initial value used by the baseline. `min` and `max` define the adjustable range, and `dtype` defines the numeric type. `config_position="run"` writes the serving parameters into the vLLM startup command. `config_position="env"` is used here for the concurrency and the request rate, which the benchmark consumes. If you also use placeholders such as `$MAX_MODEL_LEN` in `others`, declare that field in the `target_field` of the corresponding phase as well.

In this example, the request rate of P is fixed and no rate limit is applied. The request rate of D keeps an adjustable range because when `top_k>0`, the fine-tuning in the D phase first measures the QPS without a rate limit and then adjusts the concurrency using that QPS as the request rate. The `REQUESTRATE` range of D must cover the expected QPS. If the measured value exceeds 1000, increase the upper limit. When `top_k=0`, this fine-tuning step is not performed and this range is not checked.

The `pd_disaggregation` fine-tuning of Decode adjusts the concurrency by TPOT first. After the concurrency can no longer change, if `ttft_penalty>0` is set, the request rate is adjusted by binary search to make the measured TTFT fall within [0.8 × `ttft_slo`, `ttft_slo`]. For example, if the TTFT exceeds the target at a request rate of 2.4 req/s, the rate is lowered to 1.2 first. If the TTFT is then below 0.8 times the target, 1.8 is tried next. When neither rate boundary has been found, the rate is halved or doubled first. After both boundaries are found, the midpoint is taken. After the next candidate rate is constrained by the configuration range and the data type, if the difference between it and the current rate does not exceed 3% of the larger of the two values, the process stops immediately and the benchmark of that candidate is not run. This tolerance is defined by `REQUEST_RATE_CONVERGENCE_TOLERANCE`. The process also ends when the rate range, the data type precision limit, or the maximum number of fine-tuning rounds is reached. Request rate convergence does not mean that the TTFT target is met. Therefore, the final metrics still need to be checked when the target interval is unreachable. This branch is not controlled by `step_size` or `slo_coefficient`. In this example, `ttft_penalty=0` for Decode. Therefore, request rate continuation is not enabled. This TTFT interval is the stop condition for request rate adjustment. The final recommendation is still selected from the candidates that meet the TPOT target by highest request throughput. Therefore, the recommended result is not guaranteed to fall within this TTFT interval.

<a id="how-to-modify-the-configuration-when-using-aisbench"></a>

<a id="24-how-to-modify-the-configuration-when-using-aisbench"></a>

### 3.4 How to Modify the Configuration When Using AISBench

For the optional `aisbench_auto` plugin, set the corresponding phase’s `benchmark_policy` to `"aisbench_auto"` and configure its workload in `benchmark_command_overrides.others`. Single-side searches use the endpoint in the tool’s `config.py`. For automated full-service refinement, OptiX temporarily sets the Proxy endpoint in the configuration beside the tool script and restores the file on cleanup. See the [plugin guide and configuration example](../../../contrib/optix/aisbench_auto/README.md).

Change the `benchmark_policy` of both phases to `"ais_bench"`, and then change the preceding `benchmark_command_overrides` to the AISBench configuration. For example, for the P phase:

```toml
[pd_disagg.prefill.benchmark_command_overrides]
models = "your_prefill_model_config"
mode = "perf"
others = "--datasets your_prefill_dataset_config"
```

For the D phase, specify the corresponding configuration in `[pd_disagg.decode.benchmark_command_overrides]` in the same way. For `models` and `datasets`, enter the short names of the configurations that AISBench can resolve. `datasets` is passed through `others`. The Python model configuration of AISBench also needs the correct service address, port, and served model name. If you use `ais_bench` and need to enable steady-state testing, you can append `--summarizer stable_stage` to `others` in `[ais_bench.command]`, for example, `others = "--datasets your_dataset_config --summarizer stable_stage"`.

When you use `stable_stage`, the number of requests must be greater than the concurrency, and enough requests must remain to be injected later. If the number of requests equals the concurrency, no valid steady-state interval can be formed. For short-budget verification, restrict the concurrency range accordingly and check the number of samples that actually participate in the steady-state statistics.

Set the output length of P to 1 token. The model and dataset configurations of D should ensure that the warm-up and the formal benchmark runs generate identical requests. The configuration method of AISBench differs from that of `vllm_benchmark`. Do not reuse parameters such as `--random-input-len` directly. The OptiX command fields that you can override are `models`, `mode`, `work_dir`, and `others`.

Check whether the short names can be resolved in the environment where AISBench runs, and then start the search. Replace the following short names with your own configurations and check once for P and D respectively:

```bash
ais_bench --models your_prefill_model_config --datasets your_prefill_dataset_config --search
```

<a id="4-starting-the-search-and-viewing-the-results"></a>

<a id="25-starting-the-search-and-viewing-the-results"></a>

### 3.5 Starting the Search and Viewing the Results

After you save the configuration, run:

```bash
msmodeling optix --mode pd_disagg -c ./pd_disagg_config.toml
```

OptiX first completes the Prefill search, then the Decode search, and finally calculates the instance ratio. It reads the request throughput reported by the benchmarks of the two phases directly as the QPS, in req/s. If a phase does not return a valid throughput greater than 0, troubleshoot the benchmark results of that phase first.

In this example, the results are saved in `result/pd_disagg/<run_id>/`, where `<run_id>` is the identifier of this run. Focus on the following files:

| File | Content to View |
|---|---|
| pd_disagg_summary.json | The run status, the P/D QPS, the theoretical ratio `pd_ratio`, the recommended number of instances `instances`, and the artifact paths. On success, `status` is `service_search_completed`. |
| prefill/phase_result.json, decode/phase_result.json | The benchmark metrics of the two phases, as well as `service_params` used for deployment and `benchmark_params` used for the benchmark. |
| pd_ratio_candidates.csv | The QPS, the ratio, and the feasible instance allocation of different P/D candidate combinations, which helps you compare other combinations. |
| P/D phase CSV | The parameters and performance data of each candidate. You can read the specific path from the `artifacts` field of the summary. |

You can also format and view the summary directly:

```bash
python -m json.tool result/pd_disagg/<run_id>/pd_disagg_summary.json
```

`pd_ratio` indicates **the number of P instances/the number of D instances** and is calculated as follows:

```text
pd_ratio = QPS of a single D instance / QPS of a single P instance
```

For example, if a single P instance processes 20 requests per second and a single D instance processes 10 requests per second, then `pd_ratio=0.5`, that is, in theory each P instance is paired with two D instances. In this example, each P instance uses 4 devices and each D instance uses 2 devices. Therefore, with 16 devices you can deploy `2P:4D`, and the processing capability of both sides is 40 req/s. The numbers here are only used to demonstrate the calculation.

For the actual deployment, look at `instances.prefill` and `instances.decode`. The recommended combination first satisfies the device count constraint and then gets as close as possible to the theoretical ratio. `ratio_error` is the absolute value of the difference between the actual P/D ratio and the theoretical value. If a total device count is configured but `instances` is empty, check `allocation_warning` to see whether the device count per instance can be combined into the total device count, or whether you can disable `use_full_device`.

<a id="step-2-deploying-p-and-d-instances-and-the-proxy"></a>

<a id="3-deploying-p-and-d-instances-and-the-proxy"></a>

## 4 Deploying P and D Instances and the Proxy

After you obtain the search results, deploy in the following order:

1. Read `service_params` from the two `phase_result.json` files, apply the serving parameters to the corresponding P and D startup commands, and keep the fixed parameters in the phase configuration, such as TP and quantization.
2. Start the P and D instances in the numbers given in `instances`, and use your existing deployment tool to configure the Proxy, request routing, and KV cache transmission.
3. From the machine that runs OptiX, access the Proxy and confirm that requests complete normally before you proceed to the next benchmark step.

For example, if the Proxy exposes an OpenAI-compatible API, you can first view the served model name (replace the address and port, and include the corresponding request header when authentication is enabled):

```bash
curl http://<proxy-host>:<proxy-port>/v1/models
```

`benchmark_params` in the results of Step 3 records the load used in the single-phase tests. After the complete service goes through the Proxy and KV cache transmission, its capacity may be different. Therefore, you need to re-measure the concurrency and the request rate next.

<a id="step-3-fine-tuning-the-complete-pd-service"></a>

<a id="4-fine-tuning-the-complete-pd-service"></a>

## 5 Fine-Tuning the Complete PD Service

<a id="1-specifying-the-proxy-address-and-the-fine-tuning-range"></a>

<a id="41-specifying-the-proxy-address-and-the-fine-tuning-range"></a>

### 5.1 Specifying the Proxy Address and the Fine-Tuning Range

Edit `pd_fine_tune.toml`. Set the following top-level fields, and replace the corresponding vLLM and benchmark configurations:

```toml
optimizer_strategy = "pso"
output = "./result/pd_fine_tune"
skip_pso = true
manage_simulator_lifecycle = false
use_request_rate_calibration = false
fine_tune_mode = "pd_mixed"
max_fine_tune = 10
ttft_slo = 2.0
tpot_slo = 0.05

[vllm]
target_field = []

[vllm.command]
host = "pd-service-host"
port = "8000"
model = "/path/to/model"
served_model_name = "pd-model"
others = ""

[vllm_benchmark.command]
dataset_name = "random"
others = "--seed 1024 --num-prompts 500 --random-input-len 1024 --random-output-len 256"

[[vllm_benchmark.target_field]]
name = "CONCURRENCY"
config_position = "env"
min = 1
max = 1000
dtype = "int"
value = 100

[[vllm_benchmark.target_field]]
name = "REQUESTRATE"
config_position = "env"
min = 1
max = 1000
dtype = "float"
value = 100
```

Delete the existing `[[vllm.target_field]]` block from the template, keep the preceding `target_field=[]`, and define the load parameters only under benchmark. Replace `pd-service-host:8000` with the Proxy address that OptiX can access, and make `served_model_name` consistent with the model name that the Proxy provides externally.

When you use `vllm_benchmark`, fill in the address, port, model path, and served model name in `[vllm.command]`. When the configuration is loaded, these four items are copied to `[vllm_benchmark.command]`. Therefore, if you modify only the fields with the same names under benchmark, they are overwritten.

| Parameter | Role in This Step |
|---|---|
| skip_pso = true | Skip PSO and go directly to fine-tuning after the baseline benchmark. Keep `optimizer_strategy` as `"pso"`. |
| manage_simulator_lifecycle = false | Use the PD service that is already running. OptiX only runs the benchmark and does not start, monitor, or stop the service. |
| fine_tune_mode = "pd_mixed" | Adjust the concurrency of the complete service by TPOT and the request rate by TTFT. When the request rate is fixed and TTFT exceeds the target, the tool tries to lower the concurrency. |
| max_fine_tune | The maximum number of fine-tuning attempts. In this example, it is 10. When you check the benchmark process for the first time, you can reduce it. The algorithm may also end early. |
| ttft_slo/tpot_slo | The latency targets of the complete service, which you should fill in according to your service requirements. |
| CONCURRENCY.value/REQUESTRATE.value | In this example, the benchmark starts from a concurrency of 100 and a request rate of 100 req/s, and then adjusts within the respective `min` to `max` ranges. |

If you want to adjust only the concurrency, you can set the `min`, `max`, and `value` of `REQUESTRATE` to the same value. When they are all set to 0, the request rate is fixed and no rate limit is applied.

<a id="2-running-fine-tuning"></a>

<a id="42-running-fine-tuning"></a>

### 5.2 Running Fine-Tuning

Confirm that the Proxy is ready, and run:

```bash
msmodeling optix --mode standard -e vllm -b vllm_benchmark -c ./pd_fine_tune.toml
```

This phase first measures the initial load and then tries to adjust the concurrency and the request rate. The results are written separately to `result/pd_fine_tune/`. When you view the result CSV, judge whether your service targets are met based on TTFT, TPOT, the success rate, and the throughput. For the meaning of the fields, see [Output File Description](../user_guide/optix/commands_and_results.md#9-output-file-description). This process does not require you to install `contrib/optix/vllm_pd_simulator`.

<a id="faq"></a>

<a id="5-faq"></a>

## 6 FAQ

| Symptom | Check Method |
|---|---|
| `pd_disagg` reports a lifecycle or PSO configuration error at startup | In the first phase, set `skip_pso=false` and `manage_simulator_lifecycle=true`. These settings are the opposite of those in Step 5. |
| The Decode configuration fails validation after two benchmark runs | Check whether the top-level `use_request_rate_calibration` is `false`. |
| The search ends but no integer instance is recommended | Check the three device count fields and `allocation_warning`. The total number of devices cannot necessarily be obtained by combining the device counts of a single P and a single D instance. |
| After you change the benchmark address, the tool still connects to the old port | When you use `vllm_benchmark`, change `[vllm.command]`. When you use AISBench, check its Python model configuration. |
| AISBench cannot find the model or dataset configuration | First run `ais_bench --models ... --datasets ... --search` with the corresponding short names to confirm that they can be resolved uniquely. |

For more log descriptions and troubleshooting methods, see the [appendix of the main guide](../user_guide/optix/troubleshooting.md#10-appendix).
