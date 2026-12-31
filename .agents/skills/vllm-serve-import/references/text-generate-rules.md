---
title: text_generate 字段映射决策表
description: |
  按目标 CLI（含 PCP 原生建模）核验后的生成器落地版。字段编号 #n 为本地连续编号。
status: stable
last-updated: 2026-12-30
depends-on:
  - common-rules.md
  - quantization-options.md
user-import-count: 17
---

# text_generate 字段映射决策表

公共规则见 `common-rules.md`；处置图例与字段编号约定见其 §七。字段编号 `#n` 为本文件内的本地连续编号。

## 字段分布总览

| 处置 | 字段数 | 章节 |
|---|---|---|
| [自动] | 16 | §一 |
| [默认] | 2 | §二 |
| [导入] | 17 | §三 |
| [跳过] | 2 字段 + image 族 | §四 |

---

## 一、自动产出（[自动]，16 字段）

| # | msmodeling 参数 | vllm 来源 | 规则 |
|---|---|---|---|
| #2 | `--num-devices` | 卡数推导 | DP×PP×PCP×TP（= 实机卡数）；须满足 `tp×dp×pp×pcp == num_devices`（common-rules §2.2） |
| #39 | `--pcp-size P` | `--prefill-context-parallel-size` / `kv_connector_extra_config.prefill.pcp_size` / launcher `--pcp-size` | P→P，P=1 时省略。与 `enable_sequence_parallel` 互斥，约束见 common-rules §2.2 |
| #3 | `--tp-size M` | `--tensor-parallel-size` / `TP_SIZE` / recipes `tp:` | M→M（单值版，非搜索列表） |
| #4 | `--pp-size K` | `--pipeline-parallel-size` / `PP_SIZE` | K→K（单值版） |
| #5 | `--dcp-size N` | `--decode-context-parallel-size` | N→N，校验 tp%N==0 |
| #6 | `--dp-size D` | `--data-parallel-size` / `DP_SIZE` | D→D（显式字段；多命令先归组，全局值只读一次，common-rules §1.1） |
| #7 | `--ep-size` | `--enable-expert-parallel` | 开启 → DP×PCP×TP；关闭 → `1`（common-rules §2.3）。源输入没有该 flag 时按上游默认（关闭）处理 |
| #40 | `--moe-dp-size` | 由 #7 推导 | 源端 EP 关闭 → `DP`（使 `moe_tp = TP×PCP`，对应上游「专家按张量切分、按 DP 复制」）；源端 EP 开启 → 省略（common-rules §2.3） |
| #8 | `--o-proj-tp-size` | `finegrained_tp_config.oproj_tensor_parallel_size` | 值搬运，1=不切分 |
| #9 | `--mlp-tp-size` | `finegrained_tp_config.mlp_tensor_parallel_size` | 值搬运 |
| #10 | `--lmhead-tp-size` | `finegrained_tp_config.lmhead_tensor_parallel_size` | 值搬运 |
| #11 | `--language-model-only` | `--language-model-only`（MiniMax-M3 1M 变体） | 同名 flag→True |
| #12 | `--compilation-config` | additional-config / env 子键 | 展开为**选项名列表**；搬运与冲突归一化规则见 common-rules §四：`enable_mlapo`、`multistream_overlap_shared_expert`（无 `enable_` 前缀）、`enable_fused_mc2=1`→`enable_dispatch_ffn_combine`、`enable_flashcomm1`→`enable_sequence_parallel`。源端 PCP>1 时丢弃 `enable_sequence_parallel` |
| #13 | `--enable-redundant-experts` | `--enable-eplb` + `eplb-config.num_redundant_experts > 0` | 条件：源端冗余专家生效数 > 0 **且 #7 > 1** 才产出。EP=1 时目标直接拒绝该开关（`redundantExpertsRequireEp`）。目标按 EP 组大小建模冗余数，警告见 common-rules §三 |
| #36 | `--speculative-method` | `speculative-config.method` | **精确白名单** `mtp` / `dflash` / `dspark` 搬运；其他值（eagle / eagle3 / ngram / suffix / draft_model 等）**禁止搬运**——目标枚举校验直接拒绝：默认跳过整组 speculative 配置（#36 / #37 / #23 均不产出）并警告；用户明确选择白名单方法时按「近似替换」产出，依赖参数按所选方法约束收集（common-rules §三；与 throughput #13 对齐） |
| #37 | `--num-speculative-tokens n` | `speculative-config.num_speculative_tokens` | n→n；mtp 必须显式 n；须先有 #36 `--speculative-method`（与 throughput #14 对齐） |

---

## 二、固定默认值（[默认]，2 字段）

| # | msmodeling 参数 | 值 | 备注 |
|---|---|---|---|
| #15 | `--performance-model` | `analytic` | 导入工具决策（registry 默认 None） |
| #14 | `--compile` | True（恒开） | 导入工具决策（registry 默认 False；store_true 旗标，命令中列出 `--compile` 即可，不带值）；源端 `--enforce-eager` 不影响本参数（common-rules §五） |

---

## 三、用户导入（[导入]，17 字段）

| # | msmodeling 参数 | 说明 |
|---|---|---|
| #1 | `<model-id>` | 模型源（HF/ModelScope id 或仿真机可访问本地路径）；源 positional 可能是权重路径/非标准 id，**确认/填写**（dialog-flow §二） |
| #16 | `--reserved-memory-gb` | OS+HCCL buffer 等先占显存 |
| #17 | `--device` | 26 个 DeviceProfile 精确名之一 |
| #18 | `--vision-tp-size` | Vision encoder TP 度数（vllm 只给模式信号，无度数） |
| #19 | `--query-length` | 查询长度（部署脚本无 workload 信息） |
| #20 | `--num-queries` | 单批并行查询数 |
| #21 | `--context-length` | 已有上下文长度（续写场景） |
| #23 | `--num-draft-layers` | speculative decoding 草稿层数（仅 dflash/dspark，mtp 禁止；须先有 #36 `--speculative-method`） |
| #24 | `--prefix-cache-hit-rate` | 负开关→0 省略；正开关需用户给值 |
| #25 | `--quantize-linear-action` | 全局线性层量化（routed experts 取本值）；推荐值按 quantization-options「源端量化事实 → #25 / #26 推荐值」表从已确认事实推导。未量化已确认时**显式产出 `DISABLED`**，不得省略 |
| #26 | `--quantize-non-expert-linear-action` | 非专家线性层的覆盖（`DISABLED` = 不注册覆盖、沿用全局，见 quantization-options） |
| #27 | `--mxfp4-group-size` | MXFP4 权重的 group size（msmodeling 专属） |
| #28 | `--quantize-attention-action` | KV cache 量化；源端带 KV dtype 时按 quantization-options「源端 KV dtype → #28」表推导，并写明计算路径差异 |
| #29 | `--chrome-trace-file` | 调试输出路径（msmodeling 专属） |
| #30 | `--dump-input-shapes` | 是否开启 |
| #31 | `--enable-external-shared-experts` | 是否开启外置 shared experts（vllm 是 DP 复制 vs msmodeling 是独立承载，机制不同需确认）。目标要求 EP>1（`externalSharedExpertsRequireEp`），#7 为 1 时不得产出 |
| #32 | `--prefill` / `--decode` | 相位开关：二选一，互斥（`prefillDecodeMutex`），默认 prefill（两 flag 均不指定）。**PD 分离双侧输入时相位由输入确定**：生成两条分相命令、各带本相拓扑与标量（common-rules §2.4），不收集；仅单侧输入且无法判断相位时收集（D 侧部署脚本→`--decode`） |

### 字段收集顺序

字段收集分组、依赖顺序与交互方式见 [dialog-flow.md §三](dialog-flow.md)。

---

## 四、跳过（[跳过]，2 字段 + image 族）

| # | msmodeling 参数 | 备注 |
|---|---|---|
| #38 | `--num-mtp-tokens` | legacy MTP 入口，与 `--speculative-method` 互斥；vllm mtp 配置走 #36/#37，本参数留默认 0 |
| #33 | `--draft-model-config-path` | 暂不映射：目标会把草稿的 hidden_size / vocab_size 对齐主模型，草稿结构由目标内置/原生配置决定——dflash generic 内置为 Qwen3 骨架（默认 6 层）、dspark 在 DeepSeek V4.1 用原生草稿层数、MiniMax M3.1 有专属配置，且显式 `--num-draft-layers`（#23）会覆盖层数，外部草稿映射收益有限；与 mtp 互斥。源显式指定外部 draft 模型时**不得静默**——在警告清单注明「外部草稿配置未映射：实际草稿结构与层数取决于目标模型、推测方法及显式 `--num-draft-layers`，显存与时延估算可能偏差」 |
| #34-#35 | image 族字段 | image-batch-size / image-height / image-width，text_generate 为纯文本模块时不涉及 |

**除名参数（与 throughput 一致）**：`dspark-markov-rank` / `dspark-markov-head` —— 仅 method=dspark 时可用，registry 中存在但留默认（None：取草稿配置里的值，否则 256 / vanilla），不作为独立字段跟踪。

**说明**：本章节只列出 **text_generate registry 中存在** 但选择暂不映射的参数。registry 中不存在的参数不属于 text_generate、不出现在本规则文件，如 `--acceptance-length`（仅 throughput_optimizer 注册，原 #22 已除名）、`--batch-range`、`--max-concurrency`、`--serving-cost`、`--jobs`、`--max-search-combinations`、`--concurrency-search-strategy`、`--target-qps`、`--dump-original-results`、`--enable-optimize-prefill-decode-ratio`、`--host-memory-available-gb`、KV offload 族等。

---

跨模块差异速查见 common-rules §八。
