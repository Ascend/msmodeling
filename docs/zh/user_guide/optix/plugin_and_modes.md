# OptiX 插件、安装与寻优模式

本文档介绍服务化实测寻优的内置插件与扩展插件接入、环境准备与安装步骤、快速入门操作流程以及PSO与Agent两种寻优模式，适用于需要在vLLM/MindIE服务化环境中完成参数寻优的用户。

[使用指南](../msmodeling_optix_user_guide.md) | [插件与模式](plugin_and_modes.md) | [配置参数](configuration.md) | [命令与结果](commands_and_results.md) | [环境与排障](troubleshooting.md)

<a id="3-插件支持"></a>

## 1. 插件支持

服务化实测寻优支持用户自定义搜索参数配置以及测评工具，只需适配插件模式注册对应插件即可。内置插件随 `optix` 包发布，通过 `-e`/`-b` 直接选用；也可通过插件模式接入自定义插件。

**内置插件**：

|插件名称|类型|插件描述|
|---|---|---|
|`vllm`|服务框架（`-e`）|vLLM 服务化框架适配|
|`mindie`|服务框架（`-e`）|MindIE 服务化框架适配|
|`ais_bench`|测评工具（`-b`）|AISBench 测评工具适配|
|`vllm_benchmark`|测评工具（`-b`）|vllm_benchmark 测评工具适配|

**扩展插件**（位于 `contrib/optix/`，按需安装）：

|插件名称|类型|提供者|插件描述|插件目录|
|---|---|---|---|---|
|`custom_vllm`|服务框架（`-e`）|contrib 示例|通过 Docker + SSH 拉起本地与远端 vLLM 容器，演示自定义服务框架接入|[vllm_msserviceprofiler](../../../../contrib/optix/vllm_msserviceprofiler/)|
|`multihost_infer`|服务框架（`-e`）|小巧灵突击队|vLLM 多机混合部署插件，基于多节点 DP（Data Parallelism）和 headless 方案，由主节点对外提供 API|[multihost_infer](../../../../contrib/optix/multihost_infer/)|
|`vllm_pd`|服务框架（`-e`）|小巧灵突击队|vLLM PD（Prefill-Decode）分离部署集群插件，通过 SSH 远程管理多节点启停与健康检查|[vllm_pd_simulator](../../../../contrib/optix/vllm_pd_simulator/)|
|`evalscopeperf`|测评工具（`-b`）|小巧灵突击队|封装 `evalscope perf` 命令作为测评工具，演示自定义测评工具接入|[evalscopeplugin](../../../../contrib/optix/evalscopeplugin/)|
|`aisbench_auto`|测评工具（`-b`）|—|调用外部 AISBench 自动化工具，支持前缀预热（`--prefix_test`）和多轮重复压测（`--repeat N`），取最后一次正式压测结果。可用于标准寻优、PD 单侧搜索和完整服务负载微调|[aisbench_auto](../../../../contrib/optix/aisbench_auto/)|

扩展插件需安装到运行 OptiX 的同一 Python 环境。以 `aisbench_auto` 为例，在仓库根目录完成 `uv sync` 后，执行 `uv pip install --no-deps -e contrib/optix/aisbench_auto` 安装插件，再用 `uv run --no-sync msmodeling optix --help` 确认 `-b` 的可选值中有 `aisbench_auto`。

使用 `-b aisbench_auto` 前，需准备外部工具的 `aisbench_test.py` 及其依赖，并在 `[aisbench_auto]` 中配置工具路径和专用输出目录。插件每轮压测前会清理该输出目录。配置方法见[标准寻优示例](../../../../contrib/optix/aisbench_auto/config.example.toml)和 [PD 分离寻优示例](../../../../contrib/optix/aisbench_auto/config.pd.example.toml)。

> 插件通过 Python entry points 注册，自定义插件开发与使用请参见[插件开发操作步骤](../msmodeling_optix_plugin_user_guide.md)。

<a id="4-环境准备与安装"></a>

## 2. 环境准备与安装

<a id="环境隔离原则"></a>

### 2.1 环境隔离原则

确认系统已部署 vLLM/MindIE：例如一个vLLM服务容器，容器内安装服务化实测寻优 OptiX 工具，推荐装在虚拟环境里。在仓库根目录执行 `uv sync` 即可自动创建 `.venv` 并完成安装。

安装 msModeling 会同时装上 `torch`、`transformers` 等包，如果在系统Python里安装 msModeling，可能会与系统里原有的 `torch`、`transformers` 版本冲突，导致：

- vLLM、MindIE 起不来或推理报错
- 和 Ascend 推理栈上已验证的版本对不上

<a id="安装步骤"></a>

### 2.2 安装步骤

```bash
git clone https://gitcode.com/Ascend/msmodeling.git   # 如已拉取，则不用重复拉取
cd msmodeling
uv sync
```

> [!WARNING]
> 不要在 msModeling 虚拟环境里 `pip install vllm`、`mindie_llm` 等部署包，也不要在未建 venv 的系统 Python 里安装 msModeling，若有疑问，可参考[推荐实践：服务化实测寻优环境与部署栈](../../install_guide/msmodeling_optix_env_and_deployment_stack.md)。

<a id="验证安装"></a>

### 2.3 验证安装

```bash
uv run msmodeling optix --help
```

能正常打印 `msmodeling optix` 帮助信息即表示工具安装成功；部署栈检查与正式寻优见[快速入门](#5-快速入门)。

<a id="卸载"></a>

### 2.4 卸载

```bash
uv pip uninstall msmodeling
```

<a id="5-快速入门"></a>

## 3. 快速入门

单机标准寻优的完整操作请参见[单机标准寻优指南](../../quick_start/optix_single_node.md)。

1. **修改配置文件**：完成[环境准备与安装](#4-环境准备与安装)，按实际情况修改配置文件 `config.toml`，包括寻优参数、测评工具参数、服务化参数。请参见 [配置文件说明](configuration.md#7-配置文件说明)。

   > **说明：** 若不确定该调哪些参数及参数范围，可使用 **`optix-assistant` 寻优 skill**（统一入口，AGENTS.md 中已路由）的 PSO 模式，输入硬件、模型、负载和优化目标后即可获得推荐参数与搜索范围，再按实际部署环境（显存、卡数、时延要求等）核对并由其写入 `config.toml`。

2. **启动寻优**：默认执行的是基于 `AISBench` 的 `vLLM` 服务化参数寻优（PSO 模式），其他用法请参见 [命令参数说明](commands_and_results.md#8-命令参数说明)；如需改用 Agent 模式，见[寻优模式：PSO 与 Agent](#6-寻优模式pso-与-agent)。

    ```bash
    msmodeling optix
    ```

3. **查看结果**：寻优时间由模型大小、数据集大小和寻优次数等决定，结束后会生成 `data_storage_*.csv` 文件并保存在**当前工作目录下的 `result/store`** 子目录中（可用 `[data_storage].store_dir` 修改），请参见 [结果文件说明](commands_and_results.md#9-结果文件说明)。

<a id="6-寻优模式pso-与-agent"></a>

## 4. 寻优模式：PSO 与 Agent

服务化实测寻优提供两种寻优模式，通过配置文件顶层 `optimizer_strategy` 字段选择，默认为 `pso`：

|寻优模式|配置取值|寻优方式|特点|适用场景|
|---|---|---|---|---|
|PSO 模式（默认）|`optimizer_strategy = "pso"`|由工具内置的 PSO 粒子寻优算法自动生成参数组合并迭代寻优|全自动运行，无需人工介入，搜索规模由 `n_particles` 与 `iters` 直接控制|常规自动寻优，以及无人值守的长时间寻优|
|Agent 模式|`optimizer_strategy = "agent"`|由 AI agent 逐轮生成候选参数，工具负责候选校验、执行实测与结果写回，agent 依据每轮结果决策下一轮方向|每个候选带有可解释的选择依据，可吸收历史经验与失败信息，支持人工确认或修改候选|需要结合调优经验进行方向决策，或希望人工参与候选评审的场景|

两种模式共用[配置文件说明](configuration.md#7-配置文件说明)中的寻优参数、测评工具参数和服务化参数，差异主要体现在搜索控制方式上：

- PSO 模式由 `n_particles` 与 `iters` 控制搜索规模；Agent 模式由 `[agent_optimizer]` 配置节控制轮数、单轮 trial 数量与时间预算。
- Agent 模式要求 `use_request_rate_calibration = false`，此时 `CONCURRENCY` 参与搜索、`REQUESTRATE` 固定为最大施压速率，以便逐 trial 观测并发与时延的关系；若保持默认 `true`，候选中的 `CONCURRENCY` 会被固定为 `max`，并发搜索维度失效。

<a id="agent-模式工作方式"></a>

### 4.1 Agent 模式工作方式

[测量 PD 配比](../../quick_start/optix_agent_pd_disaggregation.md#measure-pd-ratio)可通过 `optix-assistant` 独立完成。Agent 可按已有容量计算配比，或按实测请求部署 1P1D 和 Proxy。P、D 默认统计正式轮全部请求，排除独立预热轮。此功能无需设置 `optimizer_strategy`。

PD 分离 Agent 模式的安装与使用步骤见[从环境准备到 Agent 驱动的 PD 分离寻优](../../quick_start/optix_agent_pd_disaggregation.md)。

Agent 模式从 `[agent_optimizer].run_dir` 对应的运行目录读取 AI agent 生成的候选文件 `candidates.round-N.json`，校验通过后逐个执行实测，并写回 `results.round-N.json` 与 `progress.round-N.json`。多轮执行时，缺少下一轮候选文件就会在本轮结束后退出。收敛退出需同时满足趋势条件（连续 `convergence_rounds` 轮改善幅度低于 1%）与覆盖条件（已完成轮次不少于 `min_rounds`、已完成 trial 不少于 `min_trials`），并受 `max_rounds` 轮数上限约束，每轮 trial 执行受 `time_limit_minutes` 时长限制。

将 `ttft_penalty` 或 `tpot_penalty` 设为 `0` 可关闭对应的时延 SLO 检查，包括并发扫描的提前停止检查。两个时延 SLO 均关闭时，结果中的 `slo_violated` 为 `null`。

PD Agent 每个 OptiX 进程执行一个指定轮次。搜索轮成功后，结束日志汇总本轮与历史搜索轮的最低 fitness。此外，基线与胜出配置的独立复测分别记录轮次结果。

首次 PD 搜索前，可通过 `OPTIX_PD_TOTAL_MAX_TRIALS` 和 `OPTIX_PD_TOTAL_TIME_SECONDS` 配置累计搜索尝试数和秒数。两者默认分别为 `max_rounds`（最小为 1）和 86400 秒。失败启动也计入尝试数。搜索累计用时达到上限时，停止当前搜索并进入清理。启用五步流程时，以先到期的时间预算为准。重启后沿用 `pd_budget.json` 中的冻结上限。

`[agent_optimizer]` 配置节字段说明（均可选）：

|参数|默认值|说明|
|---|---|---|
|`run_id`|`"default"`|寻优运行标识，候选与结果文件按该标识组织于运行目录中。|
|`run_dir`|空|运行目录，留空时自动解析为 `.agent_optimizer/runs/{run_id}`。|
|`max_rounds`|`32`|最大寻优轮数，达到后自然终止。|
|`max_trials`|`12`|单轮执行的 trial 数量上限，超出部分不执行。|
|`time_limit_minutes`|`1440`|单轮执行 trial 的时长上限（分钟）。|
|`convergence_rounds`|`6`|触发收敛检测所需的连续无显著改善轮数。|
|`min_rounds`|`4`|收敛前至少完成的寻优轮数。|
|`min_trials`|`4`|收敛前至少完成的 trial 数。Agent 模式每轮 1 个 trial，与 `min_rounds` 等价，取较大者生效。|

推荐通过 **`optix-assistant` 寻优 skill** 使用 Agent 模式。该 skill 提供配置预检（config_preflight）、上下文采集（collect_context）、配置参数检查（check_search_space）与最优配置导出（export_best_config）等配套脚本，并对候选生成、失败分析与判优规则遵循统一的行为契约。典型使用流程：

1. 按[环境准备与安装](#4-环境准备与安装)完成安装，并确认部署栈可用；
2. 安装并启动 AI Agent 工具，推荐使用 [msAgent](https://gitcode.com/Ascend/msagent)，或按 [OpenCode官方文档](https://dev.opencode.ai/v2/docs)安装 OpenCode 并配置模型服务。进入 msModeling 仓库目录后，在 Agent 对话中输入“请读取本仓库的 `.agents/skills/optix-assistant/SKILL.md`，使用 optix-assistant 进行 Agent 模式寻优”，然后按提示选择全自动或交互式执行方式；
3. 完成配置预检与上下文采集后，agent 按目标路由读取方法卡；基础配置通过 `config_writer` 登记到 TOML，每轮更新 `context.search_space`，候选 `params` 只写取值。校验后执行实测；每轮进程退出后，将 context.json 复制为 context.round-N.json，再准备下一轮。收敛后按最佳结果所属轮次的 context 归档导出配置，归档缺失或损坏时拒绝导出。

<a id="external-deployment"></a>

### 使用已有启动脚本或部署平台

如果服务由现场脚本、容器或平台管理，可让 Agent 沿用现有方式启停服务，无需为每种启动方式编写服务插件。下面是一条示例指令。

> 请用现有 start.sh 启动服务，只调整 conf/server.json 中的 batch_tokens，范围为 4096 到 8192。先测基线，再按相同负载验证候选。只允许停止本次创建的实例。

Agent 将允许修改的文件和参数范围写入试验配置，保留原件。每次部署前登记资源归属、句柄和停止方式，压测前后核对真实实例和生效参数。Agent 在现场确认停止或交还后提交证据，才可进入下一次部署。仅提供已有服务地址时可核验和测量基线。

详见[外部部署操作示例](../../../../.agents/skills/optix-assistant/workflows/external-deployment.md)。该流程独立保存 `external-agent-v1` 结果，仅按本次试验指定的目标和约束选出候选。原有插件模式仍使用上文的 `config.toml` 和结果格式。
