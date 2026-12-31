---
name: vllm-serve-import
description: |
  vLLM/vLLM-Ascend 服务化部署导入。解析 vllm serve 命令/部署脚本/recipes YAML/教程命令块，
  按目标模块路由到对应命令生成器，生成等价的 msmodeling 仿真命令。
  已落地 throughput_optimizer 与 text_generate。
metadata:
  version: 0.9.1
  source: local-session-analysis
  status: stable
  last-updated: 2026-12-30
---

# vLLM Serve 导入 → msmodeling 命令

将 vLLM-Ascend 服务化部署解析为中性事实，按目标模块生成等价的 msmodeling 仿真命令；不可映射的事实挂警告，需要用户补给的取值经交互收集。

---

## 一、概述

### 职责

本 skill 是**总入口与路由层**：

1. 解析四种形态的 vLLM 部署输入，提取中性部署事实
2. 确认目标模块，路由到对应字段映射规则
3. 按规则收集用户导入字段
4. 输出 msmodeling CLI 命令 + 警告清单

### 非职责

- 字段映射决策的审计（规则文件已固化审计结果）
- 执行生成的命令 → 转交各模块执行器
- msmodeling registry 维护

---

## 二、架构

### 分层设计

```
SKILL.md（路由 + 工作流 + 输出契约）
  ├── references/common-rules.md         模块无关公共规则（含处置图例、跨模块差异速查）
  ├── references/dialog-flow.md          交互契约与字段收集分组
  ├── references/<module>-rules.md       模块专属字段映射决策表
  └── references/quantization-options.md 跨模块量化选项
```

**单一信息源原则**：规则定义在 references/ 文件中，SKILL.md 只做引用，不重复定义。

### 目标模块路由

| 目标模块 | 规则文件 | 状态 | 执行器 |
|---|---|---|---|
| `throughput_optimizer` | [throughput-optimizer-rules.md](references/throughput-optimizer-rules.md) | 已落地 | `throughput-optimizer-executor` |
| `text_generate` | [text-generate-rules.md](references/text-generate-rules.md) | 已落地 | `text-generate-executor` |

**路由判定**：用户未指明时在步骤 1 确认——PD 拓扑 / 搜索诉求 → throughput；单请求 shape → text。

---

## 三、工作流

### 步骤 1：确认目标模块

用户已指明时直接采用；否则优先使用结构化提问工具（如 AskUserQuestion）选择，客户端没有该工具时对话确认（交互契约见 [dialog-flow.md §一](references/dialog-flow.md)）：

| 调用 | 问题 | 选项 |
|---|---|---|
| **1** | 请选择目标模块 | `throughput_optimizer`：端对端吞吐评估；适合评估 DP+TP+EP 拓扑下的整体吞吐性能、PD 分离场景<br>`text_generate`：单次请求分析；适合分析单请求的算子性能、延迟拆解 |

**路由提示**（用于辅助用户选择）：
- 端对端吞吐评估 → `throughput_optimizer`
- 单次请求 / 算子性能分析 → `text_generate`

### 步骤 2：解析部署输入

支持四种形态输入（详见 [common-rules.md §一](references/common-rules.md)）：

1. **Recipes YAML** — 最优先，先确定选中的 variant，variant 的 precision 优先于伞值
2. **Shell / launcher 脚本** — `vllm serve …` 命令行（多节点多命令先归组，common-rules §1.1）
3. **Markdown 代码块** — 教程内嵌命令
4. **Benchmark JSON** — snake_case `server_parameters`

解析后展示提取事实：模型、并行拓扑（含**源端 EP 生效值**）、卡数推导（每个部署实例的实机卡数；PD 分离时按相位分列）、关键配置、量化事实（precision / 量化格式 / KV dtype）、**有效 dtype**（源端 `--dtype` 与 checkpoint 配置核对，不一致或无法确认时挂警告，common-rules §三）、执行模式（eager / 编译）、env。
模型 token 仅作事实记录——positional 可能是权重路径/非标准 id，`<model-id>` 须经确认（[dialog-flow.md §二](references/dialog-flow.md)；用户已明确给出时直接采用）。

### 步骤 3：按目标模块规则映射

应用对应模块规则文件的处置表（[自动] / [默认] / [导入] / [跳过]），详见 `references/<module>-rules.md`。

### 步骤 4：收集用户导入字段

按 [dialog-flow.md §一](references/dialog-flow.md) 的客户端中立交互契约执行：

- **已有明确值直接采用，只收集缺失或有歧义的字段**
- 按模块规则文件的字段分组与依赖顺序收集，优先使用结构化提问工具（如 AskUserQuestion），单次问数按客户端容量分批，没有该工具时对话收集
- 条件收集项紧跟触发它的分组（判断 → 是/否 → 收集或跳过）
- 完成标准：规则文件标注的所有用户导入字段均已收集，且无自动猜测值

### 步骤 5：输出命令

按「输出契约」生成结果。

### 步骤 6：转交执行

按需转交对应模块执行器。

---

## 四、输出契约

每次生成结果**必须**包含以下两部分：

### 4.1 CLI 命令

```
python -m cli.inference.<module> <model-id> [options...]
```

包含：

- [自动] 值搬运 / 确定性换算的参数（含条件自动项，如 EP>1 才产出的 `--enable-redundant-experts`）
- [默认] 固定默认值的参数
- [导入] 经确认的用户导入项

PD 分离部署且 P/D 的拓扑或标量不同时，输出**两条分相命令**并各自标注相位（common-rules §2.4）。

### 4.2 警告清单

每个检测到的警告类信号一行，写明影响与失真方向。部署层丢弃项汇总一行即可。

### 输出模板

```
## CLI 命令

<生成的命令>（PD 分离且 P/D 的拓扑或标量不同时为两条分相命令，各自标注相位）

## 警告清单

- [警告类型] <影响与失真方向>
- [部署丢弃] <被丢弃的参数列表>（汇总一行）
```

---

## 五、约束与边界

### 硬规则（摘要）

以下规则在所有目标模块中**强制生效**，完整定义见 [common-rules.md](references/common-rules.md)：

| 规则 | 摘要 | 详见 |
|---|---|---|
| 禁止映射 | `enable_shared_expert_dp` ↛ `--shared-expert-tp-size` > 1（语义颠倒）等 4 条 | common-rules §四 |
| 编译选项 | `--compilation-config` 只收选项名列表；`enable_fused_mc2=1` 与 `multistream_overlap_shared_expert` 同时出现时只产出 `enable_dispatch_ffn_combine`（上游同样自动关闭 overlap）；mc2=2/3 按上游生效值处理 | common-rules §四 |
| 卡数与 PCP | `--num-devices` = DP×PP×PCP×TP；PCP 直接映射（`--pcp-size` / `--pcp-sizes`），与 `enable_sequence_parallel` 互斥 | common-rules §2.2 |
| EP 与 MoE 切分 | 先解析源端 EP 生效值：开启 → ep=DP×PCP×TP；关闭 → ep=1 且 moe-dp=DP。throughput_optimizer 禁止省略 `--ep-sizes` | common-rules §2.3 |
| PD 分离 | 按相位保存拓扑，复现时按相位生成命令——throughput_optimizer 两条 `--disagg`；text_generate 按双侧输入产出 `--prefill` / `--decode` 各一条；PD 配比寻优与 `--disagg` 互斥，其共享搜索列表（TP/EP/MoE-DP/PP/PCP）须按合并规则覆盖两相、输出前确认两相各有合法候选 | common-rules §2.4 |
| 多命令归组 | 同一部署组的全局并行度只读一次，不按节点累加 | common-rules §1.1 |
| 量化事实驱动 | 推荐值来自已确认的源端事实；未量化已确认时显式 `DISABLED`（省略即 W8A8）；非专家 `DISABLED` 是沿用全局，不是排除 | quantization-options |
| 执行模式 | `--compile` 恒产出（导入工具决策；store_true 旗标，写 `False` 关不掉）；源端 `--enforce-eager` 不映射、不挂警告（列入静默丢弃汇总） | common-rules §五 |
| 设备名约束 | `--device` 必须是 26 个 DeviceProfile 精确注册名之一 | common-rules §六 |
| model-id 确认 | positional 可能是权重路径/非标准 id → 一律经确认/填写后使用；用户已明确给出时直接采用 | dialog-flow §二 |
| 警告信号 | 检测到警告类信号 → 逐条进入警告清单，禁止静默（EPLB 冗余数、KV dtype、KV page 等） | common-rules §三 |
| 交互契约 | 优先结构化提问工具（如 AskUserQuestion）；已有明确值直接采用，只收集缺失/歧义字段，按客户端容量分批 | dialog-flow §一 |
| 不复用历史参数 | 不沿用历史会话参数，除非用户明确要求 | — |

### 完成标准

- [ ] 命令通过目标模块 registry 校验（必填齐全、枚举合法）
- [ ] `--num-devices` 与所有并行度字段同源于一套拓扑：text_generate 须满足 `tp×dp×pp×pcp == num_devices`
- [ ] 源端 EP 生效值已解析，ep 与 moe-dp 按 common-rules §2.3 成对产出
- [ ] PD 分离部署按相位生成命令（throughput_optimizer 两条 disagg / text_generate `--prefill` + `--decode` 各一条）；拓扑或标量不同的相位没有压进单条命令（单命令近似须经用户确认）
- [ ] PD 配比寻优命令的共享搜索列表已按 common-rules §2.4 合并（TP/EP/MoE-DP/PP/PCP 覆盖两相），且已确认每一相至少存在一个合法候选组合
- [ ] 源端 speculative method 在白名单（mtp / dflash / dspark）外时已按规则处置：跳过整组并警告，或用户明确选择的近似替换已标注
- [ ] 量化推荐值来自已确认的源端事实，未确认的不猜测、不盲用默认
- [ ] 源端显式指定外部 draft 模型时已在警告清单注明（`--draft-model-config-path` 暂不映射；实际草稿结构与层数取决于目标模型、推测方法及显式 `--num-draft-layers`）
- [ ] `<model-id>` 经确认/填写（禁止盲搬权重路径/非标准 id；用户已明确给出时视为已确认）
- [ ] disagg=True 时 ttft-limit / tpot-limit 至少填一个（throughput_optimizer）
- [ ] 所有警告类信号出现在警告清单
- [ ] 用户导入字段无自动猜测值
- [ ] 非显然映射引用规则文件条目

---

## 六、新增模块路径

新增目标模块需完成以下步骤：

1. **创建规则文件** — `references/<module>-rules.md`，按四类处置结构（[自动] / [默认] / [导入] / [跳过]，图例见 common-rules §七）定义字段映射，并在 `references/dialog-flow.md` 登记该模块的字段收集分组
2. **登记路由** — 在 §二「目标模块路由」表添加条目
3. **定义执行器** — 补充执行转交目标
4. **复用公共规则** — 模块专属规则不重复定义公共事实（引用 `common-rules.md`）

---

## 七、参考资料

| 文件 | 说明 |
|---|---|
| [common-rules.md](references/common-rules.md) | 公共规则：输入解析（含多命令归组）、卡数推导与 PCP 原生映射、EP 与 MoE 切分、PD 分相拓扑、警告信号、禁映与冲突归一化、静默丢弃、设备名约束、处置图例、跨模块差异速查 |
| [dialog-flow.md](references/dialog-flow.md) | 交互契约（客户端中立、结构化提问工具优选）、model-id 确认流程、两模块字段收集分组 |
| [throughput-optimizer-rules.md](references/throughput-optimizer-rules.md) | throughput_optimizer 字段映射决策表（18 用户导入字段） |
| [text-generate-rules.md](references/text-generate-rules.md) | text_generate 字段映射决策表（17 用户导入字段） |
| [quantization-options.md](references/quantization-options.md) | 量化选项、DISABLED 语义与源端事实到推荐值的推导（跨模块复用） |
