# Single-Node Standard Optimization

This document uses one Ascend device, vLLM Ascend, and AISBench as an example. After you prepare the environment, you can choose the Agent method or the CLI method. A PD cluster and multi-node SSH are not required.

## 1. Preparing the Environment

On the device host machine or in a container where vLLM Ascend is installed, prepare the model files, vLLM, AISBench, and msmodeling. For installation and environment isolation, see [Environment Preparation and Installation](../user_guide/optix/plugin_and_modes.md#2-environment-preparation-and-installation). Fill in the model path and service name according to your actual environment.

Install msmodeling in the runtime environment (if you already have the repository, go to its actual directory):

```bash
git clone https://gitcode.com/Ascend/msmodeling.git /workspace/msmodeling
cd /workspace/msmodeling
uv sync
```

First, install uv as described in the [official uv documentation](https://docs.astral.sh/uv/getting-started/installation/). The vLLM, drivers, and models in the image must be compatible with the device. The following examples assume that the current environment can access the models.

Verify the setup in the environment where you run the optimization:

```bash
npu-smi info
vllm --help
cd /workspace/msmodeling
uv run msmodeling optix --help
```

Replace the repository path with the actual one. The CLI method also requires AISBench. You can install it in a separate environment and add only the evaluation command to PATH:

```bash
uv venv --python 3.10 /opt/aisbench-venv
uv pip install --python /opt/aisbench-venv/bin/python 'setuptools<81' ais_bench_benchmark==3.1.20260630
mkdir -p /opt/optix-deploy/bin
ln -sfn /opt/aisbench-venv/bin/ais_bench /opt/optix-deploy/bin/ais_bench
export OPTIX_DEPLOY_PATH=/opt/optix-deploy
export PATH="/opt/optix-deploy/bin:$PATH"
ais_bench --help
```

After you reopen the terminal, set the two environment variables again. With the Agent method, you can have the Agent check and prepare AISBench. For the deployment stack and tool environment isolation, see [Environment and Deployment Stack](../install_guide/msmodeling_optix_env_and_deployment_stack.md).

## 2. Choosing an Optimization Method

### 2.1 Agent Method

Choose an Agent tool that supports reading files, running commands, and running tasks continuously, and configure an accessible model service, for example [msAgent](https://gitcode.com/Ascend/msagent) or [OpenCode](https://opencode.ai/docs/). The following example uses OpenCode. Run it in the environment where OptiX is installed:

```bash
cd /workspace/msmodeling
source .venv/bin/activate
opencode
```

Replace the repository path with the actual one. If the knowledge base is missing, prepare it as prompted by the Skill.

Fill in the following task description and send it:

```text
Read .agents/skills/optix-assistant/SKILL.md in this repository, use Agent mode to optimize the parameters of the single-node vLLM service, and use AISBench for evaluation.
Devices: [available device IDs and number of devices].
Model: [model path and served model name].
Workload: [dataset or input length, output length, number of requests, and fixed concurrency or concurrency range].
Targets: [throughput target, TTFT and TPOT requirements].
Budget: [maximum number of test runs and total duration, including the baseline and re-tests].
Check the environment, prepare any missing evaluation configurations, show the plan, and provide the results and the path to the best configuration when finished.
```

Choose fully automatic or interactive mode as prompted by the Agent, and confirm the devices, workload, and budget. When the optimization finishes, the Agent usually provides a report and the path to the best configuration. If you cannot find them, ask the Agent directly. Results are usually stored in `.agent_optimizer/runs/<run_id>/` in the repository: `results.round-N.json` records the candidates and performance of each round, `progress.round-N.json` records the progress, and `best_result.json` saves the best parameters. The actual artifacts are determined by the task status and the paths provided by the Agent. Do not send passwords or private keys in the conversation.

### 2.2 CLI Method

First, prepare the AISBench model configuration. The following commands locate the configuration directory for the preceding Python 3.10 environment, copy the template, and open it for editing:

```bash
cd /opt/aisbench-venv/lib/python3.10/site-packages/ais_bench/benchmark/configs/models/vllm_api
cp vllm_api_stream_chat.py optix_single.py
nano optix_single.py
```

Replace the file content with the following example. **Change the model path, served model name, and port according to your actual environment**:

```python
from ais_bench.benchmark.models import VLLMCustomAPIChat

models = [dict(
    attr="service", type=VLLMCustomAPIChat, abbr="optix-single",
    path="/mnt/share/weights/model-name",  # Change to the model path in the container
    model="single-model",  # Model name exposed by the service
    stream=True, host_ip="127.0.0.1", host_port=8900,
    url="", max_out_len=256, batch_size=4, request_rate=0,
    trust_remote_code=False,
)]
```

The example uses the built-in `gsm8k_gen_0_shot_cot_str_perf` dataset configuration of AISBench. Prepare available data as described in [Dataset Configuration](https://github.com/AISBench/benchmark). Check that both short names can be found:

```bash
ais_bench --models optix_single --datasets gsm8k_gen_0_shot_cot_str_perf --search
```

Return to the msmodeling repository and create a `single_node.toml` file:

```bash
cd /workspace/msmodeling
nano single_node.toml
```

Copy the following complete example. The three annotated places must be consistent with the preceding AISBench configuration. The device count, startup parameters, workload, search range, and latency targets must suit the actual model and devices.

```toml
optimizer_strategy = "pso"
n_particles = 4
iters = 2
skip_pso = false
manage_simulator_lifecycle = true
use_request_rate_calibration = false
ttft_slo = 3
tpot_slo = 0.05
ttft_penalty = 1
tpot_penalty = 1
success_rate_penalty = 5

[data_storage]
pso_top_k = 0

[vllm.command]
host = "127.0.0.1"
port = "8900"  # Same as host_port in AISBench
model = "/mnt/share/weights/model-name"  # Change to the actual model path
served_model_name = "single-model"  # Same as model in AISBench
others = "--tensor-parallel-size 1 --trust-remote-code"  # Adjust based on the model and devices

[ais_bench.command]
models = "optix_single"
mode = "perf"
others = "--datasets gsm8k_gen_0_shot_cot_str_perf --num-prompts 32"

[[vllm.target_field]]
name = "MAX_NUM_SEQS"
config_position = "run"
min = 4
max = 16
dtype = "int"
value = 4

[[vllm.target_field]]
name = "CONCURRENCY"
config_position = "env"
min = 1
max = 4
dtype = "int"
value = 4

[[vllm.target_field]]
name = "REQUESTRATE"
config_position = "env"
min = 0
max = 0
dtype = "float"
value = 0
```

The `MAX_NUM_SEQS` range and the concurrency in the example are for illustration only and do not apply to all models. After you confirm the data, model, device count, and startup parameters, run the following command:

```bash
uv run msmodeling optix --mode standard -e vllm -b ais_bench -c ./single_node.toml
```

The tool starts the service and runs multiple rounds of evaluation. When it finishes, check the directories specified by `output` and `[data_storage].store_dir` in the configuration. The default results CSV is usually stored in `result/store/` in the current working directory. You can filter the results by throughput, TTFT, TPOT, and success rate. For the meaning of the fields, see [Commands and Results Reference](../user_guide/optix/commands_and_results.md#2-output-file-description). If the run fails, check the terminal logs and [Troubleshooting](../user_guide/optix/troubleshooting.md#13-troubleshooting).
