---
title: 公共规则（模块无关）
description: 输入解析（含多命令归组）、卡数推导与 PCP 原生映射、EP 与 MoE 切分口径、PD 分相拓扑、警告信号、禁映与冲突归一化、静默丢弃、设备名约束、处置图例与跨模块差异速查
status: stable
last-updated: 2026-12-30
depends-on: []
---

# 公共规则（模块无关）

供各目标模块规则文件共用的模块无关规则。规则以含 `227bda9d`（PCP 建模）及之后的 msmodeling CLI 为准。

---

## 一、输入解析（四形态）

按结构化程度从高到低：

1. **Recipes YAML**（最优先）：vLLM-Ascend 的 `recipes/overlays/<hf_org>/<hf_repo>.yaml` 与 `recipes/models/`。先确定**实际选中的 variant**（选中的 variant 在当前硬件跑不了时渲染器会自动换一个），再读它的 `precision` / `model_id` / `label` / `tp` / `extra_args` / `extra_env` / `supported_hardware`。`precision` 是 checkpoint 的**权重格式类别**（`bf16` / `fp16` / `int8` / `int4` / `mxfp8` / `mxfp4` / `fp8` 等），粒度较粗（`int8` 同时覆盖 W8A8 与 W8A8C8），精确格式看 `label` / `model_id` / `description`。variant 名与 precision 优先于 `--quantization ascend` 伞值
2. **Shell / launcher**：`vllm serve …`；卡分配来自 `ASCEND_RT_VISIBLE_DEVICES`、`--device-ids`、`--nnodes N`×每节点卡数、PD 双进程卡数
3. **Markdown code block**：tutorials 内嵌命令
4. **Benchmark JSON**：snake_case `server_parameters`

**归一化**：flag `_`→`-`；点式 `--limit-mm-per-prompt.image n` 与 JSON 式并收；JSON 容器（`--speculative-config`/`--additional-config`/`--compilation-config`/`--kv-transfer-config`）拆包；`export VAR=` 与 shell 变量（`TP_SIZE`/`DP_SIZE`/`PP_SIZE`/`PCP_SIZE`/`DRAFT_MODEL_PATH` 等）同遍收集。

### 1.1 多命令归组与全局 DP 去重（多节点 / PD 部署）

一个部署组常由多条启动命令组成（多节点每节点一条、PD 双进程各一条）。**先归组再取值，禁止逐条独立推导后汇总**：

- **归组键**：P/D 相位 + 部署组。同一组的多条命令共用 DP 协调地址（`--data-parallel-master-addr` / `--master-addr` / `--master-port` 等）或同属一个 ray session，属于同一实例拓扑
- **全局值只读一次**：`--data-parallel-size`、`--tensor-parallel-size`、`--pipeline-parallel-size` 等是部署组的全局语义，同组多条命令重复出现时取一次，**不得按节点累加**
- **用 local 值核对**：上游 `--data-parallel-size-local` 是本节点份额，`全局 DP // local` 等于每个 DP 组的节点数；`--node-rank` / `--nnodes` 只用于核对分片，不产生新副本
- **只拿到局部脚本**（单节点命令、无组信息）：标注「节点信息不完整」，全局 DP 与总卡数列为待确认事实向用户收集，不猜测

示例（上游两节点四副本）：两条命令都写 `--data-parallel-size 4 --data-parallel-size-local 2 --nnodes 2` → 全局 DP=4（不是 4+4=8），每节点 2 个副本。

---

## 二、卡数推导与并行拓扑

### 2.1 实机卡数（解析事实）

```
worker 数 = DP × PP × PCP × TP
```

- 每个部署实例一条；PD 分离时 P、D 各算一条，`PD = P + D` 只用于展示与对账
- `--prefill-context-parallel-size`（PCP）占卡；`kv_connector_extra_config.prefill.pcp_size` / launcher `--pcp-size` 同为 PCP 信号
- headless 节点计卡不建实例
- `RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES` 存在时数卡不可信 → 向用户收集
- **源端 EP 生效值单独记录为事实**：`--enable-expert-parallel` 开启时源端 EP = TP×DP×PCP（上游 MoE 并行把 TP/DP/PCP 展平进专家组）；未开启时源端无 EP，见 §2.3。输入里没有该 flag 时按上游默认（关闭）处理，并在事实展示中注明

### 2.2 `--num-devices` 与 PCP（直接映射）

目标已原生支持 PCP，**`--num-devices` 等于实机卡数，PCP 直接映射，不做降阶**：

| 项 | text_generate | throughput_optimizer |
|---|---|---|
| `--num-devices` | DP×PP×PCP×TP | DP×PP×PCP×TP |
| PCP | `--pcp-size P`（P=1 时省略） | `--pcp-sizes [P]`（P>1 时显式给单值列表；不带值表示搜索，禁止使用） |
| 自洽校验 | `tp × dp × pp × pcp == num_devices`（`productEqNumDevices`）；`--dp-size` 省略时按该式反推 | 无乘积校验（`validParallelCombo` 只查整除），DP = `num_devices // tp // pp // pcp` 反推 |

**PCP 在目标里的约束（P0 建模）**：

- 与 `enable_sequence_parallel` 互斥，在构造用户配置时报错（解析期不拦）→ 源端 PCP>1 且带 `enable_flashcomm1` 时丢弃 `enable_sequence_parallel` 并挂警告
- `pcp_size` 须整除且不超过设备数
- 每个 PCP rank 持有完整的 TP/EP 权重分片；KV cache 在 PCP rank 间复制（不切分）；token 维按 head-tail 切分，只作用于 prefill

### 2.3 EP 与 MoE 切分口径

目标的 MoE 并行满足 `moe_tp × moe_dp × ep = num_devices / pp`；`moe_tp` 未显式给出时等于 `(num_devices / pp) / moe_dp / ep`，`moe_dp` 默认 1（`tensor_cast/model_config.py`）。因此 EP 的取值和 `moe_dp` 必须一起决定：

| 源端 EP | 目标 `ep` | 目标 `moe-dp` | 推导出的 `moe_tp` | 每卡专家权重 |
|---|---|---|---|---|
| 开启 | TP×DP×PCP | 省略（默认 1） | 1 | W / (TP×DP×PCP) |
| 关闭 | 1 | DP（**必须显式**） | TP×PCP | W / (TP×PCP) |
| 关闭却只写 ep=1 | 1 | 1（默认） | TP×DP×PCP | W / (TP×DP×PCP)，与开启 EP 相同 |

- 源端关闭 EP 时，上游是「专家在 TP×PCP 内按张量切分、按 DP 复制」；目标只有 `ep=1` 加 `moe-dp=DP` 才与之对应
- throughput_optimizer 禁止省略 `--ep-sizes`：省略时 EP 固定为全部设备（`serving_cast/service/utils.py::resolve_parallel_search_candidates`），不带值时变成搜索，两者都不代表源端事实
- text_generate 的 `--ep-size` 默认 1，但 `--moe-dp-size` 默认也是 1，同样必须显式给出
- EP>1 时目标要求 `EP × MOE-DP == TP × DP × PCP`：throughput_optimizer 的候选生成直接按它过滤（`serving_cast/service/utils.py::is_valid_ep_domain`），建模型时启用 `enable_sequence_parallel` 或 `enable_dispatch_ffn_combine` 也查同一条（`tensor_cast/core/config_resolver.py`）；按上表取值自然满足

### 2.4 PD 分离部署的分相拓扑与命令生成

P、D 两相位是**两套拓扑事实**，不是一套「总卡数」。**复现** = 按源端事实对齐仿真配置、评估该部署本身的性能，参数逐项取自解析事实；与末尾「PD 配比寻优」相对——后者只把源部署当初始参考，搜索更优的 P/D 配比：

- **分相保存**：`num_devices` / `tp` / `dp` / `pp` / `pcp` / `ep` 与 `max-num-batched-tokens` 等标量按相位各自记录
- **复现（throughput_optimizer）**：P/D 的拓扑或标量不同时生成**两条命令**——`--disagg --ttft-limit <SLO> --num-devices <P> …`（Prefill 相）与 `--disagg --tpot-limit <SLO> --num-devices <D> …`（Decode 相），其余参数各按本相事实取值。目标的 `--disagg` 路径按 ttft / tpot 是否给出分别跑对应相位，两相共用同一个 `--num-devices` 与同一组并行参数（`serving_cast/parallel_runner.py::run_disagg`），一条命令表达不了两套拓扑
- **`--max-batched-tokens` 只在 Prefill 相被消费**：Decode 相命令（只带 tpot-limit）**不产出**该参数——目标的 Decode 相仿真不消费 token 预算（含 PP>1 路径），该值仅记入结果元数据、不参与调度或建模；警告清单记「源 Decode 侧 `max-num-batched-tokens=<值>` 在目标无落点」
- **复现（text_generate）**：`--disagg` 是 throughput_optimizer 专用路径，不覆盖 text_generate。P/D 双侧输入时生成**两条命令**——`--prefill` 带 P 相拓扑与标量、`--decode` 带 D 相（两 flag 互斥 `prefillDecodeMutex`，均不传默认 prefill）；相位由双侧输入确定，不再向用户询问。仅单侧输入或无法判断相位时，按单侧事实取值或向用户收集
- P/D 的拓扑与标量完全一致时才可合成单条 `--disagg` 命令（ttft、tpot 都给）
- **PD 配比寻优（另一个目标，不是复现）**：`--enable-optimize-prefill-decode-ratio --prefill-devices-per-instance <P> --decode-devices-per-instance <D>`。与 `--disagg` 互斥（`pdRatioMutexDisagg`）；`--num-devices` 默认 1，须给到不小于 max(P, D)，否则候选被 `validParallelCombo` 拒绝。源部署只作初始参考
  - **共享候选合并规则**：搜索列表两相共用一份，各相按**本相卡数**过滤。`--tp-sizes` 取两相 TP 的并集；EP 开启时各相 EP 域 = 该相 DP×PCP×TP（§2.3），P/D 卡数不同则两相 EP 值不同，`--ep-sizes` 必须给**两相 EP 域的并集**——单值会让另一相候选清零（EP 域一致性校验按 `EP × MOE-DP == TP × DP × PCP` 过滤，§2.3；EP 超过小侧卡数时连整除都不过）。`--moe-dp-sizes` / `--pp-sizes` / `--pcp-sizes` 同理取覆盖两相的值
  - **输出前校验**：生成配比寻优命令前，确认**每一相**在共享列表下都至少存在一个合法候选组合（各相按本相卡数做整除与 §2.3 约束过滤，可手算或轻量探针实测）；任一侧为空时调整候选列表再生成，禁止静默输出会清空一相候选的命令

---

## 三、警告信号（逐条挂警告，禁止静默）

| vllm 信号 | 警告内容 |
|---|---|
| `--enable-eplb` / `--eplb-config` | EP 吞吐估算基于静态均衡放置，EPLB 动态重排下结果可能偏差。`num_redundant_experts > 0` 时目标按 EP 组大小建模冗余专家（无外置共享专家时 `num_redundant_experts = ep_group.world_size`，`tensor_cast/transformers/transformations.py::shard_model_by_ep`）→ 源冗余数 ≠ 目标 EP 时写明「冗余专家数 s → t」及对专家显存与布局的影响，并把命令标为近似；目标无显式冗余数量参数 |
| `--kv-cache-dtype <值>` | 按 quantization-options「源端 KV dtype → #28」取值；有对应的也写明计算路径差异，无对应的保留事实并注明 KV 显存与带宽的估计偏差（不映射时 KV 按模型工作 dtype 建模） |
| `--block-size N`（N ≠ 128） | 目标 KV 页大小固定 128、无 CLI 参数 → 页粒度差异影响并发容量估算（throughput_optimizer 逐请求整块分配），逐条提示「源 KV page=N，目标=128」 |
| `--prefill-context-parallel-size P`（PCP） | 目标已原生支持，直接映射（§2.2）；写明 P0 约束：只作用于 prefill、KV 在 PCP rank 间复制；因互斥丢弃 `enable_sequence_parallel` 时在此说明 |
| `--enable-expert-parallel` 未出现 | 按上游默认（关闭）处理并显式产出 ep=1（§2.3）；事实展示中注明「源输入未出现该 flag」 |
| 源端显式 `--dtype` | vLLM 的 `--dtype` 会覆盖模型计算/权重精度；目标两模块均无 dtype 参数，按 checkpoint 配置建模（HF config 的 `torch_dtype`，缺省回退 FP16）。把「源端有效 dtype」列为解析事实并与 checkpoint 配置核对：不一致或拿不到 checkpoint 无法确认时警告「目标采用 checkpoint dtype，源端覆盖不生效」，写明精度、显存与性能偏差方向（如源 fp16、checkpoint bf16 → 目标按 bf16 估算） |
| `speculative-config.method` ∉ {mtp, dflash, dspark} | 目标枚举只收这三个（argparse choices），eagle / eagle3 / ngram / suffix / draft_model 等值搬运会被直接拒绝：默认**跳过整组 speculative 配置**（method、num-speculative-tokens、num-draft-layers、acceptance-length 均不产出）并警告「源 method=<X> 目标不支持，投机解码收益未建模，decode 时延偏悲观、吞吐偏低」；仅当用户明确选择白名单方法时按近似替换产出（标注「近似替换」），依赖参数按所选方法的约束继续收集 |
| `--mamba-cache-mode` / `--mamba-ssm-cache-dtype` | hybrid 架构 SSM 未建模——**生成前确认模型支持度** |
| `--offload-params` 族（权重卸载） | 仿真假设权重全驻卡 → 显存偏高估、时延偏乐观 |
| `VLLM_USE_V2_MODEL_RUNNER` / `VLLM_USE_V1` | 记入结果元数据，实测对账校验版本 |

---

## 四、禁止映射（硬规则）

| vllm 源 | 错误目标 | 原因 |
|---|---|---|
| `enable_shared_expert_dp` | `--shared-expert-tp-size` > 1 | DP 复制 vs DP 轴本地 TP 切分，语义颠倒；`=1`（默认）才是沿用全局 TP 布局 |
| `use_layerwise`（kv_connector 内） | `--enable-prefill-kv-offload` | KV 传输模式 vs 层级卸载 |
| `enable_fused_mc2`（值 2 / 3 = MegaMoE） | （任何） | CANN MegaMoe 只在 K3 族模型上有对应，见下 |
| `enable_fused_mc2` | `enable_matmul_allreduce` | 正确目标是 `enable_dispatch_ffn_combine` |

**`--compilation-config` 的形态与冲突归一化**：

- 目标只接收**选项名列表**（`nargs='*'`，合法名共 6 个：`enable_multistream` / `enable_sequence_parallel` / `enable_matmul_allreduce` / `enable_dispatch_ffn_combine` / `enable_mlapo` / `multistream_overlap_shared_expert`），传 JSON 对象会被拒绝；一律展开成名字列表
- `enable_fused_mc2` 按上游**生效值**映射（`vllm_ascend/ascend_config.py`）：0 关闭；1 → `enable_dispatch_ffn_combine`；2 / 3 是 MegaMoE——`cann_ops_transformer` 未安装时上游内部改写成 1（按 1 映射），已安装但模型配置不满足 MegaMoE 条件时回退成 0（不映射）；确认生效时，目标模型是 K3 族就同样产出 `enable_dispatch_ffn_combine`（该选项在 K3 族上选的就是 MegaMoE 单内核），其他模型无对应、丢弃并警告。模型带逐层 SwiGLU 上限时 mc2 回退成 0 且保留 overlap
- `enable_fused_mc2=1` 与 `multistream_overlap_shared_expert` 同时出现（上游 GLM-5.2 的 SIT 用例即如此）：上游运行时自动关闭 overlap，目标编译 pass 里 overlap 同样让位 dispatch_ffn_combine → **只产出 `enable_dispatch_ffn_combine`**，丢弃 overlap，并在警告清单注明「上游同样自动关闭 overlap」
- `enable_flashcomm1` → `enable_sequence_parallel`；源端 PCP>1 时因互斥丢弃并警告（§2.2）
- 上游 `enable_mlapo` 默认为 True（decode 实例或不受限硬件上生效），源端 additional-config 未写该键不代表关闭；无法确认源端是否实际启用时记为事实并挂警告，不猜测

---

## 五、静默丢弃（汇总一行提示即可）

部署/网络/加载/功能层 flag（host/port/served-model-name/seed/trust-remote-code/tokenizer-mode/各类 parser/safetensors-load-strategy/async-scheduling/api-server-count/headless/master-addr/node-rank 等）、执行模式 flag（`--enforce-eager`——生成命令恒产出 `--compile`，不随源端执行模式变化，也不挂警告）、运行时 env（HCCL_*/OMP_*/TASK_QUEUE/PYTORCH_NPU_ALLOC_CONF/VLLM_USE_MODELSCOPE 等）、JSON 子键族（kv_connector 细节/hf-overrides/scheduler/ascend_compilation_config.* 等）。`--block-size` 不在本清单，见 §三。

---

## 六、设备名约束

- `--device` 必须输出 26 个 DeviceProfile **精确注册名**之一（choices 精确匹配，家族概括名非法）
- 26 个注册名里含测试档 `TEST_DEVICE`，导入时不作为候选输出
- 310p → 报不支持
- RoCE env（`ASCEND_GLOBAL_RESOURCE_CONFIG` protocol_desc roce / `HCCL_INTRA_ROCE_ENABLE`）→ 优选 `_ROCE` 变体
- A3「128G_DIE」profile 的 `memory_size_bytes` 实为 64GB/die（基数陷阱）

---

## 七、处置图例与字段编号约定（模块规则文件共用）

| 标记 | 含义 | 产出行为 |
|---|---|---|
| **[自动]** | 值搬运 / 确定性换算 | 直接产出；标注「条件」的须满足条件才产出 |
| **[默认]** | 固定默认值 | 无条件产出 |
| **[导入]** | 用户导入 | 不产出，列入待补清单 |
| **[跳过]** | 暂不映射 | 来源存在也不产出 |

- 字段编号 `#n` 是各模块规则文件内的本地连续编号，跨模块独立、互不关联
- 模块规则文件的「字段分布总览」须与其决策表行数及 frontmatter `user-import-count` 一致
- [导入] 字段的收集分组与交互方式统一登记在 `dialog-flow.md`，模块规则文件不重复定义

---

## 八、跨模块差异速查

| 维度 | text_generate | throughput_optimizer |
|---|---|---|
| 并行参数形态 | 单值：`--tp-size` / `--dp-size` / `--pp-size` / `--pcp-size` / `--ep-size` / `--moe-dp-size` / `--dcp-size` | 搜索列表：`--tp-sizes` / `--pp-sizes` / `--pcp-sizes` / `--ep-sizes` / `--moe-dp-sizes` / `--dcp-sizes`；部署复现用单值列表 |
| DP 来源 | `--data-parallel-size` → `--dp-size` 直映（显式字段） | 无显式 dp 字段，由 `num_devices // tp // pp // pcp` 反推 |
| PD 分离表达 | 相位开关：`--prefill` / `--decode` 互斥，默认 prefill；P/D 双侧输入时按相位生成两条分相命令（§2.4） | 按相位生成两条 `--disagg` 命令（§2.4）；PD 配比寻优是另一模式 |
| `finegrained_tp_config.*` | 全部有落点（`--o-proj-tp-size` / `--mlp-tp-size` / `--lmhead-tp-size` 直映） | 无落点 |
| `--language-model-only` | 同名直映 | 无对应 |
| `--acceptance-length` | 未注册（原编号已除名） | 注册（decode fold 标量） |
| speculative 单值参数 | `--num-speculative-tokens` 单值；`--num-draft-layers` 仅 dflash/dspark（mtp 禁止） | 同左 |

- **video/image_generate**（DiT 扩散）：仅 `--dtype` 一项有 vllm 来源
- 量化参数的模块差异见 `quantization-options.md`「模块复用说明」
