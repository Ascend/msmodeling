# msModeling Quick Start

<br>

## 1. Overview

msModeling provides model inference performance simulation and service-level performance simulation capabilities. This guide is for users who are new to model inference performance simulation and service-level performance simulation. It starts with an environment check and then walks you through LLM text-generation simulation and service-level performance simulation in sequence, helping you quickly understand the core inputs, outputs, and applicable scenarios of the tools.

### 1.1 Before You Start

**Experience Map (core operations take about 10 minutes)**

> **Recommended order**: Step 1 is the basic environment check. Step 2 lets you try out model inference performance simulation. Step 3 lets you try out service-level performance simulation.

| Step | Stage | Core Module | Reference Operation Time | Suggested Concept Study |
| :---: | :---: | :--- | :---: | :---: |
| **1** | **Environment setup** | msModeling | 2 minutes | 5 minutes |
| **2** | **Model inference performance simulation** | TensorCast | 1 minute | 10 minutes |
| **3** | **Service-level performance simulation** | Throughput Optimizer | 2 minutes | 15 minutes |

### 1.2 Environment Preparation

👉 **Important: Complete the environment installation and configuration in the [msModeling Installation Guide](../install_guide/msmodeling_install_guide.md) first.**

> [!CAUTION]
> This guide assumes commands are run from the msModeling repository root. If you run them from other directories, set `PYTHONPATH` first. Otherwise, module import errors such as `No module named cli` or `No module named tensor_cast` may occur.

## 2. Steps

> [!NOTE]
> The following commands can be copied and run directly. You are advised to complete the process with `TEST_DEVICE` first and confirm that the output meets expectations. Then replace `TEST_DEVICE` with the actual target hardware device and service model.

### 2.1 Environment: Confirming Runtime Setup

Before you start, complete the environment setup in the [msModeling Installation Guide](../install_guide/msmodeling_install_guide.md), which includes cloning the repository, creating a virtual environment, installing dependencies, and configuring `PYTHONPATH`.

The following commands assume you are in the msModeling repository root. If you are not, set:

```bash
export PYTHONPATH=/path/to/msmodeling:$PYTHONPATH
```

TensorCast reads the model configuration when it runs a Hugging Face model. If the current environment cannot access Hugging Face directly, set a mirror:

```bash
export HF_ENDPOINT="https://hf-mirror.com"
```

Use the following commands to quickly confirm that the CLI entry points are available:

```bash
python -m cli.inference.text_generate --help
python -m cli.inference.throughput_optimizer --help
```

If the commands do not print help information, first check that the virtual environment is activated, that dependencies are installed, and that `PYTHONPATH` points to the msModeling repository root.

### 2.2 Running TensorCast Text Generation

TensorCast performs performance modeling for PyTorch programs. It does not execute the model on a real accelerator. Instead, it intercepts the computation graph and estimates operator latency, memory usage, and overall inference performance based on the target device profile.

> [!NOTE]
> TensorCast prints operator-level performance summaries, total execution time, TPS/Device, and memory usage by default. If you specify `--chrome-trace-file`, it can also generate a Chrome Trace file for visual analysis.

#### 2.2.1 Running LLM Text-Generation Simulation

```bash
python -m cli.inference.text_generate Qwen/Qwen3-32B \
    --num-queries 2 \
    --query-length 3500 \
    --device TEST_DEVICE
```

#### 2.2.2 Checking Simulation Results

If the command succeeds, the terminal prints output similar to the following:

```text
Model compilation and execution time: 0.192 s
----------------------------------------------  --------------  ------------  ----------
                     Name                       analytic total  analytic avg  # of Calls
----------------------------------------------  --------------  ------------  ----------
tensor_cast.static_quant_linear.default              884.004ms       1.973ms         448
tensor_cast.attention.default                        259.855ms       4.060ms          64
...
Total time for analytic: 1.744s
[analytic] TPS/Device: 4013 token/s
Total device memory: 64.000 GB
```

Key metrics:

- `analytic total`: estimated total operator latency
- `analytic avg`: estimated average latency for each operator call
- `# of Calls`: number of operator calls
- `TPS/Device`: number of tokens per second per device
- `Total device memory`: estimated memory usage, including weights, KV cache, and activations

Success criteria:

- The terminal prints an operator-level performance table.
- The output includes `Total time for analytic` or `[analytic] TPS/Device`.
- The output includes a memory estimation result, such as `Total device memory`.

#### 2.2.3 Generating Chrome Trace (Optional)

To view a more fine-grained timeline, add the `--chrome-trace-file` parameter:

```bash
python -m cli.inference.text_generate Qwen/Qwen3-32B \
    --num-queries 2 \
    --query-length 3500 \
    --device TEST_DEVICE \
    --chrome-trace-file ./tensorcast_trace.json
```

After generation, you can open the trace file with `chrome://tracing` or MindStudio Insight.

### 2.3 Running Throughput Optimizer

Throughput Optimizer (service-level performance simulation) automatically searches for the optimal parallel strategy and batch configuration under SLO constraints such as TTFT and TPOT. It helps you evaluate the maximum serving throughput of a given model on target hardware.

> [!NOTE]
> PD (Prefill-Decode) co-located means Prefill and Decode run in the same instance, which is suitable for quickly evaluating overall service throughput. If you need to evaluate Prefill and Decode separately, see the [Serving Performance Simulation User Guide](../user_guide/msmodeling_throughput_optimizer_user_guide.md).

#### 2.3.1 Running Service-Level Performance Simulation

The following command lets you quickly try the PD co-located scenario. If you do not specify additional search dimensions on the first run, the tool uses the default TP search range. If the run takes a long time, reduce `--num-devices` or, in advanced usage, explicitly specify `--tp-sizes` to narrow the search range.

```bash
python -m cli.inference.throughput_optimizer Qwen/Qwen3-32B \
    --device TEST_DEVICE \
    --num-devices 8 \
    --input-length 3500 \
    --output-length 1500 \
    --quantize-linear-action W8A8_DYNAMIC \
    --quantize-attention-action disabled \
    --tpot-limit 50
```

#### 2.3.2 Checking Optimization Results

If the command succeeds, the terminal first prints the input configuration and the best configuration summary, and then displays the candidate parallel configuration table. For example:

```text
Input Configuration:
  Model: Qwen/Qwen3-32B
  Devices: 8 TEST_DEVICE
  TPOT Limits: 50.0 ms

Overall Best Configuration:
  Best Throughput: 2161.56 tokens/s
  TTFT: 13848.08 ms
  TPOT: 49.98 ms

Top 4 PD Aggregated Configurations:
| Top | Throughput (token/s) | TTFT (ms) | TPOT (ms) | concurrency | num_devices | parallel           | batch_size |
|  1  | 2161.56              | 13848.08  | 49.98     | 128         | 8           | TP=4 | PP=1 | DP=2 | 64         |
```

Focus on the following fields:

- `TP`/`DP`: recommended parallel strategy
- `concurrency`: number of concurrent requests supported by the current candidate configuration
- `batch size`: batch size that meets the SLO constraints
- `TTFT`/`TPOT`: time to first token and time per output token
- `Throughput (token/s)`: system-level output token throughput. A larger value indicates higher throughput.

Success criteria:

- The terminal prints `Overall Best Configuration` or the candidate configuration table.
- The output includes metrics such as `Throughput`, `TTFT`, and `TPOT`.
- No model configuration loading failure or parameter conflict error is reported.

## 3. Validate Results and Next Steps

If the commands above succeed, you have completed the core process of model inference performance simulation and service-level performance simulation:

- Model inference performance simulation: You have completed the TensorCast simulation process and obtained operator-level latency, TPS/Device, and memory estimates.
- Service-level performance simulation: You have completed the Throughput Optimizer simulation process and obtained the recommended parallel strategy and throughput metrics.

Common issues:

- If a message indicates that the model configuration cannot be downloaded, confirm that the network can access Hugging Face, or set the `HF_ENDPOINT` mirror.
- If a message indicates that the `cli` or `tensor_cast` module cannot be found, confirm that the current directory is the repository root or that `PYTHONPATH` is set correctly.
- If service-level performance simulation takes a long time, you can first narrow the search range, for example, by reducing `--num-devices` or explicitly specifying `--tp-sizes`.

Continue reading for more usage:

- [Model Inference Performance Simulation User Guide](../user_guide/msmodeling_tensor_cast_user_guide.md)
- [Serving Performance Simulation User Guide](../user_guide/msmodeling_throughput_optimizer_user_guide.md)

## 4. [Optional] Web UI Experience

If you prefer a visual approach, after you complete the CLI steps above, use Web UI to configure model inference performance simulation, service-level performance simulation, and other settings on the page, and view the results as curves and tables.

Start Web UI from the repository root:

```bash
python web_ui/main.py
```

Open `http://127.0.0.1:5173` in your browser to configure model, chip, parallelism, quantization, and workload parameters on the page, and view simulation curves, detail tables, and exported results.

For more page descriptions, parameter configuration, and result interpretation, see the [Web UI User Guide](../user_guide/msmodeling_web_ui_user_guide.md).
