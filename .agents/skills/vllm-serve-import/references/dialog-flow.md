---
title: 交互流程与字段收集
description: 客户端中立交互契约（结构化提问工具优选）、model-id 确认流程、text_generate 与 throughput_optimizer 的字段收集分组与依赖顺序
status: stable
last-updated: 2026-12-30
depends-on:
  - common-rules.md
  - quantization-options.md
  - text-generate-rules.md
  - throughput-optimizer-rules.md
---

# 交互流程与字段收集

各目标模块共用的交互规则与字段收集分组。字段编号 `#n` 指各模块规则文件（`<module>-rules.md`）中的本地编号；量化选项与推荐值表见 `quantization-options.md`。

---

## 一、交互契约（客户端中立）

本 skill 面向多种 agent 客户端（Claude Code / Codex / Cursor / OpenCode 等），各客户端的交互工具与单次提问上限并不一致。收集用户导入字段时遵循：

1. **已有值直接采用**：解析事实或用户对话中已明确、无歧义的值（含 §二 已确认场景的 model-id）直接采用，不重复收集
2. **只收集缺失或有歧义的字段**：按 §三/§四 的字段分组与依赖顺序进行；未确认字段**优先使用结构化提问工具（如 AskUserQuestion）**，客户端没有该工具时才以对话形式收集
3. **按客户端容量分批**：单次提问上限以客户端实际能力为准，超限就拆成多次
4. **不自动猜测**：任何导入字段不得以默认值或推断值代替用户输入；条件收集项（MXFP4 group size、speculative 草稿配置等）紧跟其触发依赖，不得跳过或前置

§三/§四 中的「调用 / 问数」表是**字段分组与依赖顺序的规范描述**，不是对客户端交互 API 的强制调用次数或问题合并方式的要求。

---

## 二、model-id 确认（必填，禁止静默搬运）

`vllm serve` positional `<model>` / recipes `model_id` 在部署侧有三种形态，**均不可直接搬运**为生成命令的 `<model-id>`：

| 形态 | 示例 | 风险 |
|---|---|---|
| 标准 repo id | `deepseek-ai/DeepSeek-V3` | 可能非仿真目标变体（微调/量化版挂标准名） |
| 本地权重路径 | `/data/weights/DeepSeek-V3-w8a8/` | 部署机路径，仿真机不存在 → 被误判为远程 id，解析失败 |
| 非标准别名 | `ds-v3-prod`、内部自定义名 | 非 HF/ModelScope id 也非本机路径，无法解析 |

**规则**：`<model-id>` 为用户导入字段，无论源 token 何种形态，一律经确认/填写后使用（§三/§四 收集分组 1 的首项），禁止静默搬运。

**候选构造**（有结构化提问工具时给出 2-4 个候选，用户可自由填写任意模型源——HF/ModelScope id 或仿真机可访问的本地权重路径）：

1. 源 token 为标准 repo id → 作为推荐选项
2. 权重路径 / 非标准别名 → 从路径 basename、家族特征推断标准 repo id 候选（剥离量化/部署后缀，如 `DeepSeek-V3-w8a8` → `deepseek-ai/DeepSeek-V3`）
3. 无法推断 → 给同家族常见模型 id 候选，并提示填写准确模型源

**禁止**：

- 权重路径或不可解析别名未经确认直接进入生成命令
- 自动剥离路径 basename / 猜测标准 id 后不经确认直接产出
- 确认值与源 token 不同时，事实展示中必须注明替换关系

**已确认场景**：用户在对话中已明确给出目标模型源（HF/ModelScope id 或仿真机可访问路径）时视为已确认，直接采用、不重复收集；替换关系仍须记录在事实展示中。

---

## 三、text_generate 字段收集分组

收集 text_generate 全部 17 个 [导入] 字段（字段定义见 [text-generate-rules.md §三](text-generate-rules.md)）。条件收集项紧跟触发它的分组。

| 调用 | 字段 | 问题数 | 选项 / 交互方式 |
|---|---|---|---|
| **1** | #1 model-id<br>#17 device<br>#19 query-length<br>#20 num-queries | 4 | model-id：源 token 为标准 id → 推荐项；权重路径/非标准 id → 推断候选，由用户填写（§二）<br>device：`ATLAS_800_A3_752T_128G_DIE` / `ATLAS_800_A3_560T_128G_DIE` / `ATLAS_850_486T_128G`，完整列表见 tensor_cast/device.py<br>query-length：`1024` / `2048` / `3840`，查询长度<br>num-queries：`1` / `4` / `16` / `64`，查询数量 |
| **2** | #25 quantize-linear-action<br>#26 quantize-non-expert-linear-action<br>#28 quantize-attention-action | 3 | 先展示 quantization-options 的选项表与推荐值表<br>#25：候选 `W8A8_DYNAMIC` / `W4A4_MXFP` / `DISABLED`，推荐项按源端量化事实标注（未量化已确认 → `DISABLED`）<br>#26：候选 `DISABLED` / `W8A8_DYNAMIC` / `W4A4_MXFP`（`DISABLED` = 沿用全局）<br>#28：候选 `DISABLED` / `INT8` / `FP8` / `HIF8`，源端带 KV dtype 时按对照表给出推荐项 |
| **2a** | ↳ 条件收集 | 0-1 | **判断**：调用 2 中 #25 或 #26 是否选了 `W4A4_MXFP`？<br>**是** → 收集 #27 mxfp4-group-size，选项 `32(默认)` / `64` / `128`（#25 或 #26 用了 `W8A8_MXFP` / `W4A8_MXFP` 时只能取 `32`）<br>**否** → 跳过，直接进入调用 3 |
| **3** | #16 reserved-memory-gb<br>#24 prefix-cache-hit-rate<br>#29 chrome-trace-file | 3 | reserved：`6.4` / `8.0` / `4.0`，OS+HCCL 等先占显存<br>cache：`0(无缓存)` / `0.5` / `0.8`，前缀缓存命中率<br>trace：`None(不输出)` / 用户指定路径，Chrome trace 调试文件 |
| **4** | #18 vision-tp-size<br>#21 context-length<br>#30 dump-input-shapes | 3 | vision-tp：`1(不切分)` / `2` / `4`，视觉编码器张量并行度<br>context：`0(无上下文)` / `1024` / `2048`，上下文长度<br>dump：`False(默认)` / `True`，转储输入形状 |
| **5** | #31 enable-external-shared-experts<br>#32 相位开关（条件收集） | 1-2 | external-se：`False(默认)` / `True`，启用外部共享专家<br>phase：**仅当单侧输入且无法判断相位时收集**（`prefill(默认)` / `decode`）；PD 双侧输入 → 按 common-rules §2.4 生成 `--prefill` / `--decode` 两条分相命令，相位由输入确定，不询问 |
| **5a** | ↳ 条件收集 | 0-1 | **判断**：源脚本含 speculative decoding 配置且 method ∈ {dflash, dspark}？（mtp 不允许 num-draft-layers；**method 为其他值（eagle / ngram / suffix / draft_model 等）→ 禁止搬运，跳过整组 speculative 配置并警告**，见 text-generate-rules #36 与 common-rules §三，本调用直接结束）<br>**是** → 收集 #23 num-draft-layers（草稿层数，典型值 `1` / `2` / `4`；须先有 #36）。源 `speculative-config` 显式指定外部 draft 模型时 → `--draft-model-config-path` 暂不映射（#33 已跳过），在警告清单注明「外部草稿配置未映射：实际草稿结构与层数取决于目标模型、推测方法及显式 `--num-draft-layers`，显存与时延估算可能偏差」<br>**否** → 跳过，流程结束 |

---

## 四、throughput_optimizer 字段收集分组

收集 throughput_optimizer 全部 18 个 [导入] 字段（字段定义见 [throughput-optimizer-rules.md §三](throughput-optimizer-rules.md)）。条件收集项紧跟触发它的分组。

| 调用 | 字段 | 问题数 | 选项 / 交互方式 |
|---|---|---|---|
| **1** | #1 model-id<br>#19 device<br>#20 input-length<br>#21 output-length | 4 | model-id：源 token 为标准 id → 推荐项；权重路径/非标准 id → 推断候选，由用户填写（§二）<br>device：`ATLAS_800_A3_752T_128G_DIE` / `ATLAS_800_A3_560T_128G_DIE` / `ATLAS_850_486T_128G`，完整列表见 tensor_cast/device.py<br>input：`1024` / `2048` / `3840`，输入序列长度<br>output：`128` / `256` / `512`，输出序列长度<br>约束：input+output ≤ max-model-len |
| **2** | #30 ttft-limit<br>#31 tpot-limit<br>#32 disagg | 3 | ttft：`500` / `1000` / `2000`（ms），首 token 时延上限<br>tpot：`20` / `50` / `100`（ms），相邻 token 时延上限<br>disagg：`False(聚合)` / `True(分离)`<br>disagg=True → ttft/tpot 至少填一个；P/D 的拓扑或标量不同 → 按 common-rules §2.4 生成两条分相命令（各自带本相的 SLO、num-devices、并行参数；`--max-batched-tokens` 只在 Prefill 命令产出，Decode 命令不产出并警告「源 Decode 侧值无目标落点」）<br>disagg=False → 均可不填 |
| **3** | #25 quantize-linear-action<br>#26 quantize-non-expert-linear-action<br>#28 quantize-attention-action | 3 | 先展示 quantization-options 的选项表与推荐值表<br>#25：候选 `W8A8_DYNAMIC` / `W4A4_MXFP` / `DISABLED`，推荐项按源端量化事实标注（未量化已确认 → `DISABLED`）<br>#26：候选 `DISABLED` / `W8A8_DYNAMIC` / `W4A4_MXFP`（`DISABLED` = 沿用全局）<br>#28：候选 `DISABLED` / `INT8` / `FP8` / `HIF8`，源端带 KV dtype 时按对照表给出推荐项 |
| **3a** | ↳ 条件收集 | 0-1 | **判断**：调用 3 中 #25 或 #26 是否选了 `W4A4_MXFP`？<br>**是** → 收集 #27 mxfp4-group-size，选项 `32(默认)` / `64` / `128`（#25 或 #26 用了 `W8A8_MXFP` / `W4A8_MXFP` 时只能取 `32`）<br>**否** → 跳过，直接进入调用 4 |
| **4** | #18 reserved-memory-gb<br>#24 prefix-cache-hit-rate<br>#29 chrome-trace-file | 3 | reserved：`6.4(导入推荐)` / `8.0` / `4.0`，OS+HCCL 等先占显存（本模块 registry 默认 10.0）<br>cache：`0(无缓存)` / `0.5` / `0.8`，前缀缓存命中率<br>trace：`None(不输出)` / 用户指定路径，Chrome trace 调试文件 |
| **5** | #35 shared-expert-tp-size<br>#36 dump-input-shapes | 2 | shared-expert-tp-size：`1(默认，沿用全局 TP 布局)` / `2` / `4`，共享专家的 TP 度数（>1 时须 TP=PP=PCP=DCP=1 且整除 DP）<br>dump-input-shapes：`False(默认)` / `True`，转储输入形状 |
| **5a** | ↳ 条件收集 | 0-2 | **判断**：源脚本是否含 speculative decoding 配置？**method 为白名单外值（eagle / ngram / suffix / draft_model 等）→ 禁止搬运，跳过整组 speculative 配置（#22 / #23 / #13 / #14 均不产出）并警告**，见 throughput-optimizer-rules #13 与 common-rules §三，本调用直接结束。<br>**是** → 收集 #22 acceptance-length（decode fold 标量，典型值 `2` / `4`；须先有 #13）；**且 method ∈ {dflash, dspark}** → 再收集 #23 num-draft-layers（草稿层数，典型值 `1` / `2` / `4`；mtp 禁止）。源 `speculative-config` 显式指定外部 draft 模型时 → `--draft-model-config-path` 暂不映射（#33 已跳过），在警告清单注明「外部草稿配置未映射：实际草稿结构与层数取决于目标模型、推测方法及显式 `--num-draft-layers`，显存与时延估算可能偏差」<br>**否** → 跳过，流程结束 |
