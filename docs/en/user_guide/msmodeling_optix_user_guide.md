# Measurement-Based Serving Optimization User Guide

## 1. Introduction

OptiX is the measurement-based serving optimization tool of msmodeling. Based on the model, device, service load, and performance objectives, it starts the service in a real deployment environment, runs benchmarks, and iteratively adjusts the configuration to help you find a deployment solution that meets latency requirements with high throughput.

The main capabilities of OptiX include:

- **Cover multiple deployment scenarios**: Supports a variety of serving parameter optimization scenarios, including vLLM multi-node mixed deployment and PD disaggregation optimization implemented through extension plug-ins. The PD disaggregation scenario can evaluate P/D parameters and the instance ratio and generate deployment-related artifacts.
- **Adapt to multiple models**: The range of models that OptiX covers depends on the target serving framework and deployment environment, and you can optimize any model that the framework can deploy. The model format, quantization method, parallelism strategy, and PD communication capability must match the selected framework and version.
- **Support multiple tools**: You can connect to the vLLM and MindIE serving frameworks and the AISBench and vllm_benchmark benchmark tools, or extend OptiX through plug-ins. Before use, install the selected framework and benchmark tool in the deployment environment.
- **Provide two optimization modes**: In agent mode, an LLM combines the tuning knowledge base, environment constraints, and measured results of each round to analyze bottlenecks and generate the candidate solution for the next round. In CLI mode, the Particle Swarm Optimization (PSO) algorithm iteratively searches the configured parameter ranges based on measured results. Both modes rely on real service benchmarks and can optimize for objectives such as service load and throughput, time to first token (TTFT), and time per output token (TPOT).
- **View and reuse results**: The optimization process records the configuration and measured metrics of each round. When the process completes, you can view the recommended solution, reports, and deployment files. The artifacts actually generated depend on the selected process and the task execution result.

This document uses vLLM PD disaggregation as the main scenario, and you are advised to use agent mode. For the conditions for using other capabilities and plug-ins, see [Configuration and Reference](optix/plugin_and_modes.md) and [Support Matrix](support_matrix/support_matrix_user_guide.md).

## 2. Preparing the Common Environment

Before PD disaggregation optimization, complete [Common environment preparation for PD disaggregation optimization](../quick_start/optix_pd_environment.md). If an environment already exists, skip the steps that are already complete.

For single-node scenarios or non-PD scenarios such as MindIE, start from the [Single-node standard optimization guide](../quick_start/optix_single_node.md) and prepare the selected serving framework and benchmark tool. A four-node PD environment is not required.

## 3. Selecting an Optimization Mode

This guide uses vLLM and AISBench as examples. Both modes require you to prepare OptiX, a vLLM deployment environment, and an AISBench benchmark environment.

<a id="4-reference-documents"></a>
<a id="4-reference-documents"></a>

| Optimization Mode | How Optimization Works | Suitable Scenarios |
|---|---|---|
| [Agent mode](../quick_start/optix_agent_pd_disaggregation.md) (recommended) | You provide requirements through a conversation. The LLM combines the tuning knowledge base and environment constraints to generate candidates, and OptiX runs the benchmarks. The agent then analyzes bottlenecks based on the results and decides the solution for the next round. | Scenarios where you want to optimize through a conversation, adjust the direction based on measured analysis, and understand the basis of a solution. You need to prepare an agent tool that can run commands and an accessible model service. |
| [CLI mode](../quick_start/optix_pso_pd_disaggregation.md) | You manually configure the search parameters and ranges, then run a command. OptiX generates candidates with the Particle Swarm Optimization (PSO) algorithm and iteratively searches based on measured results. | Scenarios where you want to control the search process with a configuration file and commands, or cannot access the agent model service and use an intranet or offline environment. |

## 4. Reference Documents

- [Plug-ins, installation, and optimization modes](optix/plugin_and_modes.md)
- [Configuration parameter reference](optix/configuration.md)
- [Command and result reference](optix/commands_and_results.md)
- [Environment and troubleshooting](optix/troubleshooting.md)

<details open>
<summary>Reference Chapter Index</summary>

Find specific chapters by topic.

<a id="2-intended-audience-and-reading-path"></a>
[Intended audience and reading path](#3-selecting-an-optimization-mode)

**OptiX Plug-ins, Installation, and Optimization Modes**

- <a id="1-plugin-support"></a>[1. Plugin Support](optix/plugin_and_modes.md#1-plugin-support)
- <a id="2-environment-preparation-and-installation"></a>[2. Environment Preparation and Installation](optix/plugin_and_modes.md#2-environment-preparation-and-installation)
- <a id="21-environment-isolation-principles"></a>[2.1 Environment Isolation Principles](optix/plugin_and_modes.md#21-environment-isolation-principles)
- <a id="22-installation-steps"></a>[2.2 Installation Steps](optix/plugin_and_modes.md#22-installation-steps)
- <a id="23-verifying-the-installation"></a>[2.3 Verifying the Installation](optix/plugin_and_modes.md#23-installation-verification)
- <a id="24-uninstallation"></a>[2.4 Uninstallation](optix/plugin_and_modes.md#24-uninstallation)
- <a id="3-quick-start"></a>[3. Quick Start](optix/plugin_and_modes.md#3-quick-start)
- <a id="4-optimization-modes-pso-and-agent"></a>[4. Optimization Modes: PSO and Agent](optix/plugin_and_modes.md#4-optimization-modes-pso-and-agent)
- <a id="41-how-agent-mode-works"></a>[4.1 How Agent Mode Works](optix/plugin_and_modes.md#41-how-agent-mode-works)

**OptiX Configuration Parameter Reference**

- <a id="1-configuration-file-description"></a>[1. Configuration File Description](optix/configuration.md#1-configuration-file-description)
- <a id="2-optimization-parameters"></a>[2. Optimization Parameters](optix/configuration.md#2-optimization-parameters)
- <a id="3-benchmark-tool-parameters"></a>[3. Benchmark Tool Parameters](optix/configuration.md#3-benchmark-tool-parameters)
- <a id="31-aisbench-tool-parameters"></a>[3.1 AISBench Tool Parameters](optix/configuration.md#31-aisbench-tool-parameters)
- <a id="32-vllmbenchmark-tool-parameters"></a>[3.2 vllm_benchmark Tool Parameters](optix/configuration.md#32-vllm_benchmark-tool-parameters)
- <a id="4-serving-parameters"></a>[4. Serving Parameters](optix/configuration.md#4-serving-parameters)
- <a id="41-vllm-serving-parameters"></a>[4.1 vLLM Serving Parameters](optix/configuration.md#41-vllm-serving-parameters)
- <a id="42-vllm-custom-parameter-optimization"></a>[4.2 vLLM Custom Parameter Optimization](optix/configuration.md#42-vllm-custom-parameter-optimization)
- <a id="421-example-1-vllm-environment-variable-optimization"></a>[4.2.1 Example 1: vLLM Environment Variable Optimization](optix/configuration.md#421-example-1-vllm-environment-variable-optimization)
- <a id="422-example-2-cli-parameter-optimization"></a>[4.2.2 Example 2: CLI Parameter Optimization](optix/configuration.md#422-example-2-cli-parameter-optimization)
- <a id="43-common-vllm-optimization-fields"></a>[4.3 Common vLLM Optimization Fields](optix/configuration.md#43-common-vllm-optimization-fields)
- <a id="44-mindie-serving-parameters"></a>[4.4 MindIE Serving Parameters](optix/configuration.md#44-mindie-serving-parameters)
- <a id="45-common-mindie-optimization-fields"></a>[4.5 Common MindIE Optimization Fields](optix/configuration.md#45-common-mindie-optimization-fields)
- <a id="451-targetfield-configuration-file-description"></a>[4.5.1 target_field Configuration File Description](optix/configuration.md#451-target_field-configuration-file-description)
- <a id="452-dtype-types-supported-by-targetfield"></a>[4.5.2 dtype Types Supported by target_field](optix/configuration.md#452-dtype-types-supported-by-target_field)
- [5. Advanced Configuration](optix/configuration.md#5-advanced-configuration)
- <a id="51-deployment-environment"></a>[5.1 Deployment Environment](optix/configuration.md#51-deployment-environment)
- <a id="52-result-storage-and-fine-tuning"></a>[5.2 Result Storage and Fine-Tuning](optix/configuration.md#52-result-storage-and-fine-tuning)
- <a id="53-benchmark-early-stopping"></a>[5.3 Benchmark Early Stopping](optix/configuration.md#53-benchmark-early-exit)
- <a id="54-log-detection"></a>[5.4 Log Detection](optix/configuration.md#54-log-detection)
- <a id="6-ternary-derived-type-usage-example"></a>[6. Ternary Derived Type Usage Example](optix/configuration.md#6-ternary-derived-type-examples)
- <a id="61-scenario-1-dp-derived-automatically-from-the-total-number-of-devices"></a>[6.1 Scenario 1: DP Derived Automatically from the Total Number of Devices](optix/configuration.md#61-scenario-1-dp-automatically-derived-from-the-total-number-of-devices)

**OptiX Command and Result Reference**

- <a id="1-command-parameters"></a>[1. Command Parameters](optix/commands_and_results.md#1-command-parameters)
- <a id="11-command-format"></a>[1.1 Command Format](optix/commands_and_results.md#11-command-format)
- <a id="12-precautions"></a>[1.2 Precautions](optix/commands_and_results.md#12-precautions)
- <a id="13-parameters"></a>[1.3 Parameters](optix/commands_and_results.md#13-parameters)
- <a id="14-usage-example"></a>[1.4 Usage Example](optix/commands_and_results.md#14-examples)
- <a id="15-built-in-two-step-pd-disaggregation-optimization"></a>[1.5 Built-in Two-Step PD Disaggregation Optimization](optix/commands_and_results.md#15-built-in-two-step-pd-disaggregation-optimization)
- <a id="2-result-file-description"></a>[2. Result File Description](optix/commands_and_results.md#2-output-file-description)

**OptiX Environment and Troubleshooting**

- <a id="1-appendix"></a>[1. Appendix](optix/troubleshooting.md#1-appendix)
- <a id="11-environment-variables-and-troubleshooting"></a>[1.1 Environment Variables and Troubleshooting](optix/troubleshooting.md#11-environment-variables-and-troubleshooting)
- <a id="12-log-levels-and-log-viewing"></a>[1.2 Log Levels and Log Viewing](optix/troubleshooting.md#12-log-levels-and-log-viewing)
- <a id="13-troubleshooting"></a>[1.3 Troubleshooting](optix/troubleshooting.md#13-troubleshooting)
- <a id="14-cli-exit-codes"></a>[1.4 CLI Exit Codes](optix/troubleshooting.md#14-cli-exit-codes)

</details>
