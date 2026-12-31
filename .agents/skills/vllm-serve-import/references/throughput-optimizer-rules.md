---
title: throughput_optimizer 字段映射决策表
description: |
  按目标 CLI（含 PCP 原生建模）核验后的生成器落地版。字段编号 #n 为本地连续编号。
status: stable
last-updated: 2026-12-30
depends-on:
  - common-rules.md
  - quantization-options.md
user-import-count: 18
---

# throughput_optimizer 字段映射决策表

公共规则见 `common-rules.md`；处置图例与字段编号约定见其 §七。字段编号 `#n` 为本文件内的本地连续编号。

## 字段分布总览

| 处置 | 字段数 | 章节 |
|---|---|---|
| [自动] | 12 | §一 |
| [默认] | 3 | §二 |
| [导入] | 18 | §三 |
| [跳过] | 6 字段 + 9 除名参数 | §四 |

---

## 一、自动产出（[自动]，12 字段）

| # | msmodeling 参数 | vllm 来源 | 规则 |
|---|---|---|---|
| #2 | `--num-devices` | 卡数推导 | DP×PP×PCP×TP（= 实机卡数）；PD 分离时按相位各算，拓扑或标量不同就生成两条命令（common-rules §2.4）。本模块无显式 dp 字段，DP 由 `num_devices // tp // pp // pcp` 反推，并行字段必须与 `--num-devices` 同源于一套拓扑，否则 DP 被静默放大、吞吐高估且不报错 |
| #39 | `--pcp-sizes [P]` | `--prefill-context-parallel-size` / `kv_connector_extra_config.prefill.pcp_size` / launcher `--pcp-size` | P→`[P]`，P=1 时省略。**禁止不带值**（不带值表示搜索）。约束见 common-rules §2.2 |
| #3 | `--tp-sizes M` | `--tensor-parallel-size` / `TP_SIZE` / recipes `tp:` | M→`[M]`（复现用单值列表）；PD 分离时按相位取值；PD 配比寻优时两相共用一份，取两相 TP 的并集 |
| #4 | `--ep-sizes` | `--enable-expert-parallel` | 开启 → `[DP×PCP×TP]`；关闭 → `[1]`。**禁止省略**：省略时 EP 固定为全部设备，不带值时变成搜索（common-rules §2.3）。PD 配比寻优时按 common-rules §2.4 共享候选合并规则取**两相 EP 域的并集**——P/D 卡数不同时单值会清空一相候选，输出前须确认两相各有合法候选 |
| #40 | `--moe-dp-sizes` | 由 #4 推导 | 源端 EP 关闭 → `[DP]`（使 `moe_tp = TP×PCP`，对应上游「专家按张量切分、按 DP 复制」）；源端 EP 开启 → 省略（common-rules §2.3）。PD 配比寻优时按 common-rules §2.4 合并规则取覆盖两相的值 |
| #5 | `--pp-sizes K` | `--pipeline-parallel-size` / `PP_SIZE` | K→`[K]`；PD 分离时按相位取值 |
| #6 | `--pp-layer-partitions` | env `VLLM_PP_LAYER_PARTITION` / kv_connector | 逗号串→`'[[32,29]]'`，校验和=num_hidden_layers |
| #7 | `--dcp-sizes N` | `--decode-context-parallel-size` | N→`[N]`，校验 tp%N==0 |
| #8 | `--compilation-config` | additional-config / env 子键 | 展开为**选项名列表**；搬运与冲突归一化规则见 common-rules §四：`enable_mlapo`、`multistream_overlap_shared_expert`（无 `enable_` 前缀）、`enable_fused_mc2=1`→`enable_dispatch_ffn_combine`、`enable_flashcomm1`→`enable_sequence_parallel`。源端 PCP>1 时丢弃 `enable_sequence_parallel` |
| #9 | `--max-batched-tokens X` | `--max-num-batched-tokens` | X→X。单值标量，一条命令只能出现一次（重复给出时只有最后一个生效）。**只有 Prefill 相消费该值**：P/D 取值不同时分相命令中仅 Prefill 命令（`--ttft-limit`）产出；**Decode 相命令（`--tpot-limit`）不产出**——目标 Decode 相仿真不消费 token 预算，该值仅记入结果元数据、不参与调度或 PP 预算建模，警告清单记「源 Decode 侧值无目标落点」（common-rules §2.4）。只有一条 disagg 命令时取 Prefill 侧的值，并同样提示 Decode 侧的值在目标无落点 |
| #13 | `--speculative-method` | `speculative-config.method` | **精确白名单** `mtp` / `dflash` / `dspark` 搬运；其他值（eagle / eagle3 / ngram / suffix / draft_model 等）**禁止搬运**——目标枚举校验直接拒绝：默认跳过整组 speculative 配置（#13 / #14 / #23 / #22 均不产出）并警告；用户明确选择白名单方法时按「近似替换」产出，依赖参数按所选方法约束收集（common-rules §三；与 text #36 对齐） |
| #14 | `--num-speculative-tokens n` | `speculative-config.num_speculative_tokens` | n→n；mtp 必须显式 n |

---

## 二、固定默认值（[默认]，3 字段）

| # | msmodeling 参数 | 值 | 备注 |
|---|---|---|---|
| #16 | `--performance-model` | `analytic` | 导入工具决策（registry 默认 None） |
| #17 | `--word-embedding-tp` | `row` | 导入工具决策（registry 默认 None，省略即不启用 embedding TP） |
| #15 | `--compile` | True（恒开） | 导入工具决策（registry 默认 False；store_true 旗标，命令中列出 `--compile` 即可，不带值）；源端 `--enforce-eager` 不影响本参数（common-rules §五） |

---

## 三、用户导入（[导入]，18 字段）

| # | msmodeling 参数 | 说明 |
|---|---|---|
| #1 | `<model-id>` | 模型源（HF/ModelScope id 或仿真机可访问本地路径）；源 positional 可能是权重路径/非标准 id，**确认/填写**（dialog-flow §二） |
| #18 | `--reserved-memory-gb` | OS+HCCL buffer 等先占显存 |
| #19 | `--device` | 26 个 DeviceProfile 精确名之一 |
| #20 | `--input-length` | 输入序列长度 |
| #21 | `--output-length` | 输出序列长度 |
| #22 | `--acceptance-length` | decode fold 标量（须先有 #13 `--speculative-method`；钳制到 num-speculative-tokens） |
| #23 | `--num-draft-layers` | speculative decoding 草稿层数（仅 dflash/dspark，mtp 禁止；须先有 #13） |
| #24 | `--prefix-cache-hit-rate` | 负开关→0 省略；正开关需用户给值 |
| #25 | `--quantize-linear-action` | 全局线性层量化（routed experts 取本值）；推荐值按 quantization-options「源端量化事实 → #25 / #26 推荐值」表从已确认事实推导。未量化已确认时**显式产出 `DISABLED`**，不得省略 |
| #26 | `--quantize-non-expert-linear-action` | 非专家线性层的覆盖（`DISABLED` = 不注册覆盖、沿用全局，见 quantization-options） |
| #27 | `--mxfp4-group-size` | MXFP4 权重的 group size（msmodeling 专属） |
| #28 | `--quantize-attention-action` | KV cache 量化；源端带 KV dtype 时按 quantization-options「源端 KV dtype → #28」表推导，并写明计算路径差异 |
| #29 | `--chrome-trace-file` | 调试输出路径（msmodeling 专属） |
| #30 | `--ttft-limit` | Prefill 相位 SLO（disagg=True 时至少填一个；分相命令中随 Prefill 命令给出） |
| #31 | `--tpot-limit` | Decode 相位 SLO（disagg=True 时至少填一个；分相命令中随 Decode 命令给出） |
| #32 | `--disagg` | PD 分离部署标志，始终由用户决定 |
| #35 | `--shared-expert-tp-size N` | 共享专家的 TP 度数：`1`（默认）沿用全局 TP 布局；`>1` 是沿 DP 轴的本地 TP，要求全局 TP=PP=PCP=DCP=1 且 N 整除 DP。`enable_shared_expert_dp` 禁止映射到它（common-rules §四） |
| #36 | `--dump-input-shapes` | 是否开启 |

### 字段收集顺序

字段收集分组、依赖顺序与交互方式见 [dialog-flow.md §四](dialog-flow.md)。

---

## 四、跳过（[跳过]，6 字段 + 9 除名参数）

下表 5 行共 6 个参数（#12 一行含两个参数）：

| # | msmodeling 参数 | 备注 |
|---|---|---|
| #10 | `--batch-range` | 不参与映射 |
| #11 | `--image-batch-size` | 不参与映射 |
| #12 | `--prefill-devices-per-instance`<br>`--decode-devices-per-instance` | 一行两参数；部署复现时不映射，**仅当用户选择 PD 配比寻优时**才产出（连同 `--enable-optimize-prefill-decode-ratio`，与 `--disagg` 互斥；`--num-devices` 须不小于 max(P, D)），见 common-rules §2.4 |
| #34 | `--max-concurrency` | 暂不映射 |
| #33 | `--draft-model-config-path` | 暂不映射：目标会把草稿的 hidden_size / vocab_size 对齐主模型，草稿结构由目标内置/原生配置决定——dflash generic 内置为 Qwen3 骨架（默认 6 层）、dspark 在 DeepSeek V4.1 用原生草稿层数、MiniMax M3.1 有专属配置，且显式 `--num-draft-layers`（#23）会覆盖层数，外部草稿映射收益有限；与 mtp 互斥。源显式指定外部 draft 模型时**不得静默**——在警告清单注明「外部草稿配置未映射：实际草稿结构与层数取决于目标模型、推测方法及显式 `--num-draft-layers`，显存与时延估算可能偏差」 |

### 除名参数（9 个）

用户审阅后从决策表删除编号行，不再作为独立字段跟踪，均留 registry 默认：

1. `compile-allow-graph-break`
2. `num-mtp-tokens`
3. `mtp-acceptance-rates`
4. `dspark-markov-rank`
5. `dspark-markov-head`
6. `profiling-database-path`
7. `analytic-calibration-profile`
8. `analytic-calibration-stack`
9. `template-graph-optimization`

**其他未映射参数**：搜索控制族（jobs / max-search-combinations / concurrency-search-strategy / target-qps / serving-cost / dump-original-results）、KV offload 族、image/encoder 族（image-height / image-width / image-cache-capacity(s) / encoder-budget(s)）、vision-tp-sizes、host-memory-available-gb 等在模块 SPEC 中存在但均留默认，不作独立字段跟踪（vision-tp-sizes 在 text_generate 有对应导入字段，是否对齐待评审）；`--enable-optimize-prefill-decode-ratio` 见 #12 与 common-rules §2.4，不作为导入字段跟踪。`--log-level`/`-v`/`-q` 为全局基础设施选项，`--no-template-graph` 是除名参数 template-graph-optimization 的关闭旗标，均不属于模块映射范围。

---

跨模块差异速查见 common-rules §八。
