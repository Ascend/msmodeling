# CLI Approach: One-Command PD Disaggregation Search

This document uses four Atlas 800I A3 machines, DeepSeek-V4-Flash, vLLM Ascend, and AISBench as an example. Prepare the configurations in the `optix-pd` container on node A, run the command once to complete the P/D parameter search, the ratio recommendation, the complete service deployment, and the load fine-tuning in sequence, and then view the report.

<a id="1-preparing-the-environment-and-connections"></a>
<a id="1-preparing-the-environment-and-connections"></a>

## 1. Preparing the Environment and Connections

First complete [PD Disaggregation Search Environment Preparation](optix_pd_environment.md), including installing AISBench and verifying the deployment commands. The four machines use the same model version, and the model path in the container is `/mnt/share/weights/DeepSeek-V4-Flash-w8a8-mtp`. If you use another path, also update the paths in the following configurations accordingly.

If you re-enter the container or open a terminal, reset `PATH` and `OPTIX_DEPLOY_PATH` as described in section 4.3 of the environment preparation.

Install the PD plugin and prepare the Proxy scripts:

```bash
cd /workspace/msmodeling
uv pip install --python .venv/bin/python -e contrib/optix/vllm_pd_simulator
bash contrib/optix/vllm_pd_simulator/vllm_pd_simulator/scripts/pd/download_proxy_scripts.sh
```

After you run `uv sync` again, install the plugin again. The Proxy scripts must be downloadable, or prepared in advance as prompted by the script. The multi-node communication environment and the KV Connector must match the vLLM Ascend version.

<a id="2-preparing-the-aisbench-benchmark-configurations"></a>

## 2. Preparing the AISBench Benchmark Configurations

If an available AISBench model configuration already exists, for example when the model, the service address, the P/D output lengths, and the load all meet the requirements, you can directly reuse the corresponding short name and fill it in section 3. Otherwise, prepare the configurations as follows.

Find the model configuration provided by AISBench in the container on node A:

```bash
ais_bench --models vllm_api_stream_chat \
  --datasets gsm8k_gen_0_shot_cot_str_perf --search
```

Enter the directory that contains `vllm_api_stream_chat.py` in the output. When you install in the Python 3.10 environment described in the environment preparation, this directory is usually `/opt/aisbench-venv/lib/python3.10/site-packages/ais_bench/benchmark/configs/models/vllm_api/`. Make two copies:

```bash
cp vllm_api_stream_chat.py optix_dsv4_prefill.py
cp vllm_api_stream_chat.py optix_dsv4_decode.py
```

Change `optix_dsv4_prefill.py` to the following example, and modify the model path and the served model name according to your environment:

```python
from ais_bench.benchmark.models import VLLMCustomAPIChat

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr="optix-dsv4-prefill",
        path="/mnt/share/weights/DeepSeek-V4-Flash-w8a8-mtp",  # Model directory
        model="dsv4",  # Served model name
        stream=True,
        host_ip="127.0.0.1",
        host_port=8900,
        url="",
        max_out_len=1,
        batch_size=24,
        request_rate=0,
        trust_remote_code=False,
    )
]
```

`optix_dsv4_decode.py` uses the same content. Change `abbr` to `optix-dsv4-decode` and change `max_out_len` to 256 or the actual output length. The `path` and `model` of the two files must be consistent with the configurations in section 3. The complete service benchmark reuses the D configuration, and the tool binds the actual Proxy address.

Confirm that the GSM8K dataset configuration points to data available in the benchmark environment. For details, see the [AISBench GSM8K configuration](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/gsm8k/gsm8k_gen_0_shot_cot_str_perf.py). The warm-up and the benchmark of D must use the same inputs and order.

```bash
ais_bench --models optix_dsv4_prefill --datasets gsm8k_gen_0_shot_cot_str_perf --search
ais_bench --models optix_dsv4_decode --datasets gsm8k_gen_0_shot_cot_str_perf --search
```

Continue after both commands can find the corresponding configurations.

<a id="3-filling-in-the-complete-process-configuration-for-four-machines"></a>
<a id="running-the-complete-process-with-one-command"></a>

## 3. Filling In the Complete Process Configuration for Four Machines

Return to the root directory of the msModeling repository in the container on node A, and create `pd_full.toml`:

```bash
cd /workspace/msmodeling
nano pd_full.toml
```

Copy the following complete example into the file, and fill in the following items:

- **Machines and network**: The SSH addresses, accounts, and ports of the four machines, and the communication IP addresses, NICs, container names, and device IDs.
- **Model and benchmark**: The three model paths, the served model name, and the AISBench configuration short names of P and D. Keep them consistent with section 2.
- **Targets and budget**: Fill in the latency targets, the load ranges, and the search scale of P, D, and the complete service according to your service requirements.

Search for `[Must Change]`, `[Change as Needed]`, `[Change per Target]`, and `[Change per Budget]` to locate these positions. The quantization, multi-token prediction (MTP), parallel strategy, and startup parameters in the example must be adapted to the actual model and deployment stack.

In this example, each P/D instance uses 8 devices, and all devices of the four machines total 64. `role = "auto"` lets the tool allocate P/D resources according to the measured processing capability. `enabled = true` enables the complete process.

<details>
<summary>Configuration Constraints and Advanced Options</summary>

`pd_disagg.full_service.enabled` defaults to `false`, which searches only the P/D parameters and recommends the ratio. When you set it to `true`, the process continues to deploy the complete service and fine-tune the load. For details, see the [complete process configuration template](../use_cases/examples/optix_pd_disaggregation/full_pipeline.toml). The template uses 24 devices as an example. Adjust it according to the actual resources.

- When the device pool uses `role="auto"`, it is automatically divided into P and D according to the recommended instance count. You can use `prefill` and `decode` to restrict the device roles, and you must reserve enough devices for each. Leaving devices unused is supported and controlled by `use_full_device`. This process requires a flat `vllm_pd.nodes` and does not accept the old manual group layout.
- The P/D serving parameters and their respective fixed startup parameters are automatically passed to the deployment plugin. The TP×DP of both sides must match the respective device count per instance. The current plugin requires PP=1, and DP>1 applies to MoE models.
- `full_service.target_field` configures only `CONCURRENCY`, `REQUESTRATE`, and the optional `NUM_PROMPTS`, and the first two must be present. The final phase fixes the ratio and the serving parameters, reuses the same set of service fine-tuning load, and does not run PSO again.
- vLLM parameters that apply only to real PD nodes can be placed in `full_service.prefill_additional_config`/`decode_additional_config` and are merged into the `--additional-config` of the corresponding role, for example `decode_additional_config = { recompute_scheduler_enable = true }`. The single-side search does not enable them, and the searched parameters still take priority.
- The final phase configures the end-to-end TTFT/TPOT targets and the benchmark load separately and uses the complete output length. It supports `vllm_benchmark` and `ais_bench`, and the tool automatically binds the Proxy address. AISBench can reuse the D model configuration, which requires a single explicit model and a literal address, and restores that configuration file when it finishes.
- SSH, the model, vLLM, CANN, the KV Connector, and the Proxy scripts must be ready before execution, and the deployment plugin handles service startup and shutdown and health checks. All resources should be dedicated to this test. The single-side search still runs in sequence on the devices configured on the control host.

</details>

```toml
# DSv4 + vLLM + AISBench: one-command complete PD disaggregation search template
# Companion guide: ../../../quick_start/optix_pso_pd_disaggregation.md
n_particles = 10 # [Change per Budget] Number of seeds
iters = 4 # [Change per Budget] Number of iterations
optimizer_strategy = "pso"
output = "./result/pd_dsv4"
skip_pso = false
manage_simulator_lifecycle = true
use_request_rate_calibration = false

# Plugin initialization configuration. The actual P/D benchmark configurations are written in the following phases respectively.
[ais_bench.command]
models = "optix_dsv4_prefill"
mode = "perf"

# Service information required for plugin initialization. The actual P/D startup configurations are written in the following phases respectively.
[vllm.command]
host = "127.0.0.1"
port = "8900"
model = "/mnt/share/weights/DeepSeek-V4-Flash-w8a8-mtp" # [Change as Needed] Keep the three model paths consistent
served_model_name = "dsv4" # [Change as Needed] Consistent with the model in AISBench

[pd_disagg]
total_devices = 64 # [Change as Needed] All devices of the four A3 machines, 64 device nodes in total
prefill_devices_per_instance = 8
decode_devices_per_instance = 8
top_k = 0 # No candidate fine-tuning. The optimal result is still verified and the instance ratio is still calculated
use_full_device = true

# Prefill: Disable prefix caching, output 1 token in the benchmark, and focus on TTFT
[pd_disagg.prefill]
benchmark_policy = "ais_bench"
ttft_slo = 3 # [Change per Target] Single-side TTFT of P in seconds
ttft_penalty = 1
tpot_penalty = 0
benchmark_run_count = 1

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
dtype = "enum"
value = 32
dtype_param = [24, 32]

[[pd_disagg.prefill.target_field]]
name = "CONCURRENCY"
config_position = "env"
min = 20
max = 32
dtype = "enum"
dtype_param = [20, 24, 28, 32]
value = 24

[[pd_disagg.prefill.target_field]]
name = "NUM_PROMPTS"
config_position = "env"
dtype = "times"
dtype_param = {target_name = "CONCURRENCY", product = 4, dtype = "int"}
value = 96

[[pd_disagg.prefill.target_field]]
name = "REQUESTRATE"
config_position = "env"
min = 0
max = 0
dtype = "float"
value = 0

[pd_disagg.prefill.simulator_command_overrides]
host = "127.0.0.1"
port = "8900"
model = "/mnt/share/weights/DeepSeek-V4-Flash-w8a8-mtp" # [Change as Needed] Keep the three model paths consistent
served_model_name = "dsv4" # [Change as Needed] Consistent with the model in AISBench
others = "--data-parallel-size 1 --tensor-parallel-size 8 --quantization ascend --seed 1024 --enable-expert-parallel --max-model-len 196608 --async-scheduling --trust-remote-code --no-enable-prefix-caching --speculative-config '{\"num_speculative_tokens\":3,\"method\":\"mtp\",\"enforce_eager\":true}' --gpu-memory-utilization 0.9 --compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}' --block-size 128 --additional-config '{\"ascend_compilation_config\":{\"enable_npugraph_ex\":true, \"enable_static_kernel\":false},\"enable_dsa_cp\":true,\"multistream_overlap_shared_expert\":true}'"

[pd_disagg.prefill.benchmark_command_overrides]
models = "optix_dsv4_prefill"
mode = "perf"
others = "--datasets gsm8k_gen_0_shot_cot_str_perf --num-prompts $NUM_PROMPTS"

# Decode: Enable prefix caching, run two consecutive benchmark rounds, and focus on TPOT
[pd_disagg.decode]
benchmark_policy = "ais_bench"
benchmark_run_count = 2
tpot_slo = 0.05 # [Change per Target] TPOT in seconds
ttft_penalty = 0
tpot_penalty = 1

[[pd_disagg.decode.target_field]]
name = "MAX_NUM_BATCHED_TOKENS"
config_position = "run"
dtype = "enum"
dtype_param = [4096, 8192]
value = 8192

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
min = 20
max = 32
dtype = "enum"
dtype_param = [20, 24, 28, 32]
value = 24

[[pd_disagg.decode.target_field]]
name = "NUM_PROMPTS"
config_position = "env"
dtype = "times"
dtype_param = {target_name = "CONCURRENCY", product = 4, dtype = "int"}
value = 96

[[pd_disagg.decode.target_field]]
name = "REQUESTRATE"
config_position = "env"
min = 0
max = 0
dtype = "float"
value = 0

[pd_disagg.decode.simulator_command_overrides]
host = "127.0.0.1"
port = "8900"
model = "/mnt/share/weights/DeepSeek-V4-Flash-w8a8-mtp" # [Change as Needed] Keep the three model paths consistent
served_model_name = "dsv4" # [Change as Needed] Consistent with the model in AISBench
others = "--data-parallel-size 1 --tensor-parallel-size 8 --quantization ascend --seed 1024 --enable-expert-parallel --max-model-len 196608 --async-scheduling --trust-remote-code --enable-prefix-caching --speculative-config '{\"num_speculative_tokens\":3,\"method\":\"mtp\",\"enforce_eager\":true}' --gpu-memory-utilization 0.9 --compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}' --block-size 128 --additional-config '{\"ascend_compilation_config\":{\"enable_npugraph_ex\":true, \"enable_static_kernel\":false},\"enable_dsa_cp\":true,\"multistream_overlap_shared_expert\":true}'"

[pd_disagg.decode.benchmark_command_overrides]
models = "optix_dsv4_decode"
mode = "perf"
others = "--datasets gsm8k_gen_0_shot_cot_str_perf --num-prompts $NUM_PROMPTS --summarizer stable_stage"

# Automatic complete pipeline: Deploy the cluster in the same run and fine-tune the benchmark load through the Proxy
# Modify the following hosts, device IDs, and communication NICs according to your environment. The auto role allows automatic allocation according to the recommended ratio
[pd_disagg.full_service]
benchmark_policy = "ais_bench"
ttft_slo = 3.0 # [Change per Target] Complete service TTFT in seconds
tpot_slo = 0.05 # [Change per Target] TPOT in seconds
enabled = true
decode_others = "--data-parallel-size 1 --tensor-parallel-size 8 --quantization ascend --seed 1024 --enable-expert-parallel --max-model-len 196608 --async-scheduling --trust-remote-code --enable-prefix-caching --speculative-config '{\"num_speculative_tokens\":3,\"method\":\"mtp\",\"enforce_eager\":true}' --gpu-memory-utilization 0.9 --compilation-config '{\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}' --block-size 128 --additional-config '{\"ascend_compilation_config\":{\"enable_npugraph_ex\":true, \"enable_static_kernel\":false},\"enable_dsa_cp\":true,\"multistream_overlap_shared_expert\":true}'"

[pd_disagg.full_service.benchmark_command_overrides]
models = "optix_dsv4_decode"
mode = "perf"
others = "--datasets gsm8k_gen_0_shot_cot_str_perf --num-prompts $NUM_PROMPTS"

[[pd_disagg.full_service.target_field]]
name = "CONCURRENCY"
config_position = "env"
dtype = "int"
min = 4
max = 128
value = 24

[[pd_disagg.full_service.target_field]]
name = "NUM_PROMPTS"
config_position = "env"
dtype = "times"
dtype_param = { target_name = "CONCURRENCY", product = 4, dtype = "int" }
min = 16
max = 512
value = 96

[[pd_disagg.full_service.target_field]]
name = "REQUESTRATE"
config_position = "env"
dtype = "float"
min = 0
max = 1000
value = 0

[vllm_pd]
# The control host must be able to SSH to each host without a password. In container scenarios, fill in the docker_container_id of each host

[vllm_pd.proxy]
hosts = "pd-a"
service_port = 8000

[[cluster.hosts]]
id = "pd-a"  # Node identifier, which corresponds to hosts in the following node configurations
ssh_ip = "192.0.2.10"  # [Must Change] SSH address of the host
ssh_port = 22  # [Change as Needed] SSH port
ssh_user = "worker"  # [Must Change] SSH account
docker_container_id = "optix-pd"  # [Change as Needed] Container name on the host
service_ip = "192.0.2.10"  # [Must Change] Communication IP address of this node
network_interface = "eth0"  # [Must Change] Communication NIC of this node

[[cluster.hosts]]
id = "pd-b"  # Node identifier, which corresponds to hosts in the following node configurations
ssh_ip = "192.0.2.11"  # [Must Change] SSH address of the host
ssh_port = 22  # [Change as Needed] SSH port
ssh_user = "worker"  # [Must Change] SSH account
docker_container_id = "optix-pd"  # [Change as Needed] Container name on the host
service_ip = "192.0.2.11"  # [Must Change] Communication IP address of this node
network_interface = "eth0"  # [Must Change] Communication NIC of this node

[[cluster.hosts]]
id = "pd-c"  # Node identifier, which corresponds to hosts in the following node configurations
ssh_ip = "192.0.2.12"  # [Must Change] SSH address of the host
ssh_port = 22  # [Change as Needed] SSH port
ssh_user = "worker"  # [Must Change] SSH account
docker_container_id = "optix-pd"  # [Change as Needed] Container name on the host
service_ip = "192.0.2.12"  # [Must Change] Communication IP address of this node
network_interface = "eth0"  # [Must Change] Communication NIC of this node

[[cluster.hosts]]
id = "pd-d"  # Node identifier, which corresponds to hosts in the following node configurations
ssh_ip = "192.0.2.13"  # [Must Change] SSH address of the host
ssh_port = 22  # [Change as Needed] SSH port
ssh_user = "worker"  # [Must Change] SSH account
docker_container_id = "optix-pd"  # [Change as Needed] Container name on the host
service_ip = "192.0.2.13"  # [Must Change] Communication IP address of this node
network_interface = "eth0"  # [Must Change] Communication NIC of this node

[[vllm_pd.nodes]]
hosts = "pd-a"
role = "auto"  # Automatically allocate P/D according to the recommended ratio
gpu_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] # [Change as Needed] Available device IDs

[[vllm_pd.nodes]]
hosts = "pd-b"
role = "auto"  # Automatically allocate P/D according to the recommended ratio
gpu_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] # [Change as Needed] Available device IDs

[[vllm_pd.nodes]]
hosts = "pd-c"
role = "auto"  # Automatically allocate P/D according to the recommended ratio
gpu_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] # [Change as Needed] Available device IDs

[[vllm_pd.nodes]]
hosts = "pd-d"
role = "auto"  # Automatically allocate P/D according to the recommended ratio
gpu_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] # [Change as Needed] Available device IDs

```

Ensure that the three `model` paths and the `path` in the two AISBench configurations are consistent. Keep `served_model_name` consistent with the `model` in AISBench. Fill in the P and D single-side latency targets and the complete service targets separately, and all of them are in seconds.

## 4. Running the Complete Process

Run the following in the root directory of the msModeling repository in the container on node A:

```bash
uv run --no-sync msmodeling optix --mode pd_disagg -e vllm -b ais_bench -c ./pd_full.toml
```

The tool searches the P and D parameters, recommends the instance ratio, deploys the complete PD service, and fine-tunes the load through the Proxy in sequence. The search and the benchmark may take a long time.

## 5. Viewing the Results

When the run finishes, open the `final_result.md` that the terminal outputs. With the `output` setting in this example, the directory is `result/pd_dsv4/pd_disagg/<run_id>/`.

| What You Want to View | Location |
|---|---|
| Final report, P/D ratio, and service parameters | `final_result.md` |
| Deployment configuration of the complete service | `full_service/deployment.json` |
| P and D single-side results | `prefill/phase_result.json`, `decode/phase_result.json` |
| Measured record of each candidate | `data_storage_*.csv` in the output directory of each phase |

In the report, `status` indicates whether the process is complete, and `full_service.slo_met` indicates whether the metrics of the complete service meet the targets. If a failure occurs, check the failed phase, the cause, and the corresponding logs in the report. The tool stops the service after the complete service phase ends. If you need to deploy again, reproduce the deployment with reference to the configuration in `full_service/deployment.json` and the actual deployment environment. The report also summarizes the final concurrency, the request rate, the measured metrics, the machine and device allocation, and the deployment configuration. This complete process report is not generated when the complete service is not enabled.

<a id="6-step-by-step-search-and-faq"></a>

## 6. Step-by-Step Search and FAQ

When you need to run the P and D searches separately, deploy the service manually, or adjust the benchmark load independently, see the [PD Disaggregation Step-by-Step Search Detailed Example](../use_cases/optix_pd_step_by_step.md).

<a id="step-5-running-the-complete-pd-service-benchmark-through-the-proxy"></a>

When you need to adjust the load through the Proxy after the service is deployed, see [Complete Service Fine-Tuning in the Step-by-Step Example](../use_cases/optix_pd_step_by_step.md#4-fine-tuning-the-complete-pd-service).

When you search the P/D parameters separately on heterogeneous devices, or use the multi-node PD aggregation plugin to measure service units and manually calculate the ratio, see [Searching P/D Parameters Separately and Calculating the Deployment Ratio](optix_pso_pd_ratio_separate_search.md).

| Symptom | Check First |
|---|---|
| SSH or container access fails | Whether the container on node A can connect to each host without a password, whether the account has Docker permissions, and whether the container name is correct |
| The deployment command cannot be found | Verify the paths of vLLM and AISBench as described in the environment preparation. Restore the environment variables after you re-enter the container. |
| AISBench cannot find the model configuration | Check the configuration file directory and the short name, and run `ais_bench --search` again. |
| Configuration validation or resource allocation fails | Check the IP addresses, containers, NICs, device IDs, `total_devices`, and the device count per instance. |
| The Proxy or P/D fails to start | Check the Proxy scripts, ports, KV Connector, and communication environment, and view the report and deployment logs. |
