# 服务化性能仿真使用指南

## 1 简介

吞吐优化器（throughput optimizer）是一款在 SLO（Service Level Objective，服务级别目标）约束下优化吞吐量的工具。它会在指定的 SLO 约束（例如对 TTFT、TPOT 的上限）下自动搜索最优模型配置（并行策略、批大小），以最大化 token 吞吐量。
本文适用于需要评估大模型服务部署方案、模型服务吞吐、并行策略和 SLO 约束配置的开发者、性能工程师和容量规划人员。开始前请先完成《[msModeling 安装指南](../install_guide/msmodeling_install_guide.md)》中的环境搭建，并确认目标模型配置可被加载。

本文使用 Python 模块入口 `python -m cli.inference.throughput_optimizer`；安装后也可使用 `msmodeling inference throughput-optimizer`，二者调用同一实现并接受相同参数。

完整场景命令和结果解读见[Throughput Optimizer 渐进式场景案例](throughput_optimizer_scenarios.md)。

## 2 主要场景

吞吐优化器可用于硬件规划、SLO 约束下的吞吐寻优、PD 分离部署设计，以及反推「满足目标 QPS 所需最少卡数」的容量规划。按部署形态划分，主要支持以下五类场景：

| 模式 | 适用场景 | 关键参数 |
| --- | --- | --- |
| PD 混部 | Prefill 与 Decode 运行在同一实例中，适合快速评估整体吞吐 | --tpot-limit、--ttft-limit|
| PD 分离 | Prefill 与 Decode 分开部署，需要分别评估阶段能力 | --disagg、--ttft-limit 或 --tpot-limit |
| PD 配比 | 需要规划 Prefill 与 Decode 实例数量比例 | --enable-optimize-prefill-decode-ratio、--prefill-devices-per-instance、--decode-devices-per-instance |
| KV Cache Offload | 需要评估 KV Cache 卸载（Decode 稀疏 / Prefill 层级）后的 TTFT、TPOT 与并发上限变化 | --enable-decode-kv-offload、--enable-prefill-kv-offload |
| 容量规划 | 已知目标 QPS 与 SLO，需要反推最少卡数 | --target-qps（可叠加以上任一模式的参数） |

按评估目标选择模式：评估 P/D 同实例部署的整体吞吐，使用 PD 混部；分别评估两个阶段的处理能力，使用 PD 分离；进一步规划 P/D 实例数量比例，使用 PD 配比。同一实例可使用多个设备，并不限定为单台物理机器。

上述任一场景均可叠加 `--speculative-method {dflash,dspark}` 启用投机解码（MTP 建议使用统一接口 `--speculative-method mtp`），详见 [2.2 叠加投机解码](#叠加投机解码dflash--dspark)。

`--max-concurrency` 限制每个优化器实例的并发请求总数，取值为大于等于 1 的整数，默认值 `None` 表示此选项不限制并发数。不设置该选项时，沿用原有搜索策略。

- 该限制分别作用于混部、分离和 PD 配比模式中的各实例，不是集群总限制。
- Attention DP 为 `D` 时，局部 batch 上限为 `floor(max_concurrency / D)`。例如，`--max-concurrency 10` 且 Attention DP 为 4 时，局部 batch 上限为 2，总并发数最多为 8。
- 该上限与 `--batch-range` 取交集。没有可行 batch 的候选会被跳过，不执行推理。
- 该限制与 `--max-batched-tokens` 的 token 预算相互独立。

### 2.1 PD 混部场景

PD 混部针对 Prefill-Decode 合一的服务架构优化吞吐量，两个阶段运行在同一实例上。优化器会在所有可行的 TP（Tensor Parallelism，张量并行）与 DP（Data Parallelism，数据并行）配置中搜索，在 SLO 约束下找到最佳吞吐量。

PD 混部按有限批次时间线计算以下指标。设 `C` 为并发请求数，每个请求输出 `O` 个 token；请求 `i` 的到达、首 token 和完成时刻分别为 `arrival_i`、`first_i`、`finish_i`，单位均为 ms。批次排空时间 `M = max(finish_i) - min(arrival_i)`；当前模型中所有请求同时到达，`arrival_i = 0`。

| 指标 | 计算公式 | 单位 |
| --- | --- | --- |
| TTFT | `mean(first_i - arrival_i)` | ms |
| TPOT | `mean(finish_i - first_i) / (O - 1)`；`O = 1` 时为 `0` | ms/token |
| QPS | `1000 × C / M` | req/s |
| 输出吞吐 | `1000 × C × O / M = QPS × O` | token/s |

`--ttft-limit` 和 `--tpot-limit` 分别检查 TTFT、TPOT。TPOT 只衡量首 token 之后的平均生成间隔，不包含 TTFT；QPS 和输出吞吐使用整个批次的排空时间，不能由 `TTFT + TPOT × O` 直接换算。PP=1、PP>1、分块 Prefill 和变长输入沿用这些定义，各自的调度时间线决定 `first_i`、`finish_i` 和 `M`。PD 分离的 Decode TPOT 是单独的阶段指标，不使用此处的逐请求混部时间线。

#### 示例

```bash
python -m cli.inference.throughput_optimizer Qwen/Qwen3-32B \
    --device TEST_DEVICE \
    --num-devices 8 \
    --input-length 3500 \
    --output-length 1500 \
    --compile \
    --quantize-linear-action W8A8_DYNAMIC \
    --quantize-attention-action disabled \
    --tpot-limit 50 \
    --max-concurrency 128
```

本例将每个实例的并发请求数限制为最多 128。实际结果还受 SLO 和显存约束影响。

#### 使用 Prefix Cache

若要在启用 prefix cache 的情况下估算 PD 混部吞吐量，请添加 `--prefix-cache-hit-rate`：

```bash
python -m cli.inference.throughput_optimizer Qwen/Qwen3-32B \
    --device TEST_DEVICE \
    --num-devices 8 \
    --input-length 3500 \
    --output-length 1500 \
    --compile \
    --quantize-linear-action W8A8_DYNAMIC \
    --quantize-attention-action disabled \
    --tpot-limit 50 \
    --prefix-cache-hit-rate 0.5
```

#### 约束

- `--max-batched-tokens` 设置单个数据并行（DP）副本在一次 Prefill 或混合 Prefill/Decode 步骤中的 token 预算。多个 DP 副本时，优化器会让每个副本独立使用该预算。仅 PD 混部模式未传入时，优化器先使用 `4 * input_length`，如果 Prefill 阶段 OOM，则依次降级为 `2 * input_length` 和 `1 * input_length`。固定长度的 PD 分离和 PD 配比 Prefill 未传入时不设置调度预算，而是按结果行的完整并发建模，以便直接映射到 `text_generate`；为这些服务模拟指定 budget 时，请显式传入该参数。设置预算后，如果 `effective_input_length` 大于当前生效的 `max_batched_tokens`，优化器会自动将 Prefill 拆分为多个分块（chunk）。

### 2.2 PD 分离场景

PD 分离将 Prefill 与 Decode 阶段拆分为独立的优化运行，适用于需要分别刻画各阶段性能，或规划 PD 分离服务部署的场景。

PD 分离 Prefill 未设置 `--max-batched-tokens` 时，不设置组 batch 的 token 上限，并继续按 TTFT、显存等约束搜索并发。显式设置时，该值限制每个 DP 副本中单个 Prefill microbatch 的 token 数；请求按有效 query length 分组后进入 PP 调度，候选的总并发可以大于单组容量。超长输入先拆成 chunk，各 chunk 分别按预算分组。`--max-batched-tokens` 本身不是并发上限。

#### 前置条件

启用 PD 分离需提供：

- `--disagg`：启用 PD 分离

#### Prefill 模式

在 TTFT（Time-to-First-Token，首 token 延迟）约束下优化 Prefill 阶段吞吐量。此模式下应设置 `--disagg` 与 `--ttft-limit`。

```bash
python -m cli.inference.throughput_optimizer Qwen/Qwen3-32B \
    --device TEST_DEVICE \
    --num-devices 8 \
    --input-length 3500 \
    --output-length 1500 \
    --compile \
    --quantize-linear-action W8A8_DYNAMIC \
    --quantize-attention-action disabled \
    --disagg \
    --ttft-limit 2000
```

#### Decode 模式

在 TPOT（Time-per-Output-Token，每输出 token 时间）约束下优化 Decode 阶段吞吐量。此模式下应设置 `--disagg` 与 `--tpot-limit`。

```bash
python -m cli.inference.throughput_optimizer Qwen/Qwen3-32B \
    --device TEST_DEVICE \
    --num-devices 8 \
    --input-length 3500 \
    --output-length 1500 \
    --compile \
    --quantize-linear-action W8A8_DYNAMIC \
    --quantize-attention-action disabled \
    --disagg \
    --tpot-limit 50
```

#### 叠加投机解码（Dflash / DSpark）

在 PD 混部、PD 分离或 PD 配比场景下，可通过 `--speculative-method {dflash,dspark}` 叠加草稿投机解码建模，评估其对 Decode 吞吐与 TPOT 的影响。与 MTP（`--num-mtp-tokens` 非 0）互斥；`--num-speculative-tokens`、`--acceptance-length`、`--num-draft-layers`、`--draft-model-config-path` 需先设置 `--speculative-method`；DSpark 可选用 `--dspark-markov-rank` / `--dspark-markov-head`（默认 `256` / `vanilla`）。

> 补充：MTP 建议优先使用统一接口 `--speculative-method mtp --num-speculative-tokens N [--acceptance-length A]`。旧入口 `--num-mtp-tokens` / `--mtp-acceptance-rates` 与新入口 `--speculative-method` / `--num-speculative-tokens` / `--acceptance-length` 不可混用；选用 `mtp` 时必须同时配置 `--num-speculative-tokens`。原有 `--num-mtp-tokens`（及 `--mtp-acceptance-rates`）目前仍可单独兼容使用，后续版本将逐步弃用。`--num-speculative-tokens` 支持多值搜索；`--acceptance-length` 对所有方法统一 clamp 到 `n`（`= block_size - 1`）。

以下在 PD 分离 Decode 示例基础上追加投机解码参数：

```bash
python -m cli.inference.throughput_optimizer Qwen/Qwen3-32B \
    --device TEST_DEVICE \
    --num-devices 8 \
    --input-length 3500 \
    --output-length 1500 \
    --compile \
    --quantize-linear-action W8A8_DYNAMIC \
    --quantize-attention-action DISABLED \
    --disagg \
    --tpot-limit 50 \
    --speculative-method dflash \
    --num-speculative-tokens 7 \
    --acceptance-length 5 \
    --num-draft-layers 6
```

说明：

- 已设置 `--speculative-method` 时，`--num-speculative-tokens` 任一候选为 `0` 都会解析失败；关闭请省略 `--speculative-method`。省略该参数时，dflash/dspark 仍使用 builtin `block_size`。`--num-speculative-tokens` 也可传入多个候选值（如 `2 4`）参与搜索。
- `--num-draft-layers` / `--draft-model-config-path` 仅适用于 `dflash` / `dspark`，不可与 `--speculative-method mtp` 同用。
- 选用 `dspark` 时将 `--speculative-method` 改为 `dspark`；Markov 参数默认 `--dspark-markov-rank 256`、`--dspark-markov-head vanilla`（可选 `gated`、`rnn`；rank 设为 `0` 时禁用 MarkovHead）。
- 默认 draft 配置见 `tensor_cast/runtime_configs/draft_configs/dflash_draft_builtin.json`；字段说明与自定义方法见 [`tensor_cast/runtime_configs/draft_configs/README.md`](../../../tensor_cast/runtime_configs/draft_configs/README.md)。

**DSpark 自适应验证（可选）**

自适应验证默认关闭。开启后，Decode 根据位置级条件接受概率列表和整步执行成本，为每个请求从已评估的候选中选择长度为 `k`（`0 ≤ k ≤ N`）的验证前缀：Target 处理 `k+1` 个 token（始终保留基础 token），Draft 仍计入完整生成成本。以下示例运行 PD 分离；省略 `--disagg` 并设置 `--ttft-limit` 可运行 PD 混部。

```bash
python -m cli.inference.throughput_optimizer tests/assets/model_config/qwen3_dense_0_6b \
  --device TEST_DEVICE --num-devices 1 --tp-sizes 1 --disagg \
  --input-length 128 --output-length 32 --tpot-limit 100 \
  --batch-range 1 4 --num-draft-layers 1 \
  --speculative-method dspark --num-speculative-tokens 4 \
  --dspark-adaptive-verification \
  --dspark-acceptance-rates 0.9 0.8 0.1 0.1 \
  --dump-original-results
```

说明与结果口径：

- `--dspark-acceptance-rates` 接收 `N` 个 `[0, 1]` 内的有限浮点数（空格分隔），每个值表示前面所有 token 均被接受时当前位置的条件接受概率；同一组概率应用于批内各请求，前缀存活概率为条件概率连乘。
- PD 分离的 Decode 吞吐为 `1000 × DP × sum(E) / T_step`（token/s），其中 `E` 为各请求的期望输出 token 数、`DP` 为数据并行度、`T_step` 为单步耗时（ms）；`tpot` 为批次等效值，Prefill 沿用标准路径。PD 混部按各请求期望输出推进，`tpot` 为请求均值。两种模式均使用 `max_request_tpot_ms` 检查 TPOT 约束。
- `--dump-original-results` 导出验证前缀的最小值、均值和最大值，以及裁剪比 `draft_verification_pruned_ratio`、整窗和所选前缀的平均步延迟、候选数和仿真耗时；`forward_cache_hits` 和 `additional_performance_evaluations` 分别记录 Decode 候选的缓存命中与新增性能求值，缓存按执行配置和各请求实际形状区分。
- 约束：须指定 `--batch-range` 或 `--max-concurrency`，且 `--num-speculative-tokens` 仅支持单值；与显式 `--acceptance-length` 互斥；仅支持纯文本、标量输入/输出长度、`PP=1`，不支持 KV Cache 卸载；调度按完整验证窗口准入并保守预留驻留 KV Cache。结果为离线性能模型预测。

以下示例在 PD 分离基础上启用流水线并行（PP）搜索，评估不同 PP 配置的 TTFT/TPOT/吞吐：

```bash
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V3.1 \
    --device ATLAS_800_A3_560T_128G_DIE \
    --num-devices 32 \
    --input-length 2048 \
    --output-length 512 \
    --quantize-linear-action W8A8_DYNAMIC \
    --disagg \
    --tpot-limit 50 --ttft-limit 10000 \
    --tp-sizes 8 \
    --pp-sizes 1 2 4 \
    --ep-sizes 8 \
    --moe-dp-sizes 1
```

说明：

- 未指定 `--pp-sizes` 时 PP 固定为 1，走原有 TP/EP/DCP 搜索路径，行为与结果完全兼容；指定后进入 PP-aware 搜索路径。
- PP>1 按 stage-local 算术推导 `dp = num_devices // (tp * pp)`、`moe_tp = (num_devices // pp) // (ep * moe_dp)`，并用前向阻塞式调度器计算 makespan / bubble ratio / bottleneck stage，结果表追加 `pp_size` / `pp_bubble_ratio` / `pp_bottleneck_stage` / `pp_makespan_ms` 等列。
- 可用 `--pp-layer-partitions '[[31,30],[16,15,15,15]]'` 显式指定层划分（每个内层 list 长度等于对应 pp_size，元素之和等于 num_hidden_layers）；不指定时使用均匀切分。
- PP 与 DCP 可联合搜索（显式 `--dcp-sizes` 不会被丢弃）。
- 暂不支持 PP>1 的场景：VL/多模态模型、变长输入分布（`length_distribution`），命中时跳过候选并记录 warning。PP 与投机解码（`--speculative-method mtp/dflash/dspark`）可联合搜索，投机解码的 proposal/draft 计算在流水线最后一个 stage 上执行。
- 前向阻塞式（no-overlap）调度给出的是 PP>1 吞吐的保守下界（系统性高估 bubble），不应据此断定 PP 一定更差；后续 1F1B / interleaved 演进会改善。

### 2.3 PD 配比场景

PD 配比模式分别优化 Prefill 与 Decode 阶段，再根据单实例处理能力计算理论实例配比。当总设备预算可容纳两个阶段时，工具分配整数实例数，并按分配后的 Balanced QPS 对候选方案排序。该模式适用于 Prefill 与 Decode 实例可独立扩缩的 PD 分离服务架构；推荐结果限定于所配置的单实例规模和搜索范围。

#### 前置条件

未设置 `--target-qps` 时，启用 PD 配比需提供以下参数；设置 `--target-qps` 时可同时省略两个单实例设备数参数，自动搜索实例规模（见 2.5）：

- `--enable-optimize-prefill-decode-ratio`：启用 PD 配比模式
- `--prefill-devices-per-instance`：每个 Prefill 实例的设备数
- `--decode-devices-per-instance`：每个 Decode 实例的设备数

#### 示例

```bash
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V3.1 \
    --device TEST_DEVICE \
    --input-length 3500 \
    --output-length 1500 \
    --compile \
    --quantize-linear-action W8A8_DYNAMIC \
    --quantize-attention-action disabled \
    --enable-optimize-prefill-decode-ratio \
    --prefill-devices-per-instance 16 \
    --decode-devices-per-instance 16 \
    --log-level info
```

#### 约束

- `--enable-optimize-prefill-decode-ratio` 不能与 `--disagg` 同时使用。
- `--prefill-devices-per-instance` 与 `--decode-devices-per-instance` 必须成对指定；仅在设置 `--target-qps` 时允许同时省略，不能只指定其中一个。

#### 实践案例与结果分析

##### DeepSeek-V4-Flash PD 配比优化

###### 案例目标

本案例使用 Hugging Face 模型 ID `deepseek-ai/DeepSeek-V4-Flash`，为单个 Prefill 实例和单个 Decode 实例分别配置 16 个 A3 die，并针对输入长度 `2048`、输出长度 `512` 的请求计算 P/D 实例配比。`2000 ms` 和 `50 ms` 分别是本次仿真搜索的 TTFT 和 TPOT 筛选上限。

使用远端模型 ID 时，可能需要访问远端配置；Transformers 回退到 `trust_remote_code=True` 时，还可能执行远端 Python 代码。生产环境建议使用指向已审查本地模型仓库的绝对路径。以下结果均为 TensorCast 仿真估算，Prefill TTFT 包含候选批次内部的波次等待，但不包含外部请求排队、分词、网关、Prefill/Decode 阶段间的 KV 传输、网络抖动和尾时延，不能作为生产环境端到端 SLO 的验收结果。

| 配置项 | 取值 |
| --- | --- |
| 目标设备 | `ATLAS_800_A3_752T_128G_DIE` |
| Prefill / Decode 实例规模 | 16 die / 16 die |
| 输入 / 输出长度 | 2048 / 512 token |
| TTFT / TPOT 仿真筛选上限 | 2000 ms / 50 ms |
| 线性层 / KV cache 量化 | `W8A8_DYNAMIC` / `DISABLED` |
| 负载假设 | 固定长度生成；prefix cache 命中率为 `0`；MTP 关闭；每个 DP 副本的 Prefill token 预算显式设置为 `8192` |
| 每个 die 的预留显存 | 10 GB |

`W8A8_DYNAMIC` 表示本例假设模型已按目标 A3 部署方案完成 W8A8 转换，不表示远端原始权重的原生精度。实际评估时应使用与部署一致的量化配置；`--quantize-attention-action DISABLED` 表示不量化 KV cache。

`--max-batched-tokens 8192` 将每个 DP 副本的 serving token 预算固定为 `8192`。输入长度为 `2048` 时，每个副本在一个 Prefill 调度步骤中最多处理 4 个完整请求，其余请求在后续步骤中处理。实际评估时应使用与 serving engine 一致的预算。

当前 CLI 使用 `--num-devices` 校验候选范围并计算实例数。本例设置为 `32`，对应一个 16-die Prefill 实例和一个 16-die Decode 实例；两个阶段仍以 `--prefill-devices-per-instance 16` 和 `--decode-devices-per-instance 16` 指定的单实例规模独立搜索。实际评估时，应将该值替换为目标集群的设备预算。

`--jobs 8` 将每个 Prefill/Decode 阶段的并行搜索任务数限制为 8；两个阶段同时执行，因此整体最多并行运行 16 个搜索任务。该参数不改变目标实例的设备数。完整优化命令一次搜索 `TP={2,4}`、`EP={8,16}`、`MOE-DP={1,2}` 和 `Batch=1–128`，由工具直接比较候选配置，无需用户预先判断并固定并行策略。

###### 首次运行验证（可选）

完整优化命令涉及多维候选搜索，会在宿主机上启动多个仿真进程；CPU 和内存开销随并发任务数、模型和编译过程变化，运行时间还受模型缓存和下载影响。表中的设备显存及 `--reserved-memory-gb` 均描述目标设备，不是宿主机内存要求。

首次运行可先执行以下命令：保持模型、负载、实例规模、量化和 `--jobs 8` 不变，仅将候选限定为 `TP=2`、`EP=16`、`MOE-DP=1`、`Batch=1`，验证模型加载、编译和 P/D 仿真路径。该配置仅用于环境验证，不是推荐部署策略，也不是完整搜索的前置筛选步骤；环境已验证时可直接执行后续完整命令。

```bash
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V4-Flash \
    --device ATLAS_800_A3_752T_128G_DIE \
    --num-devices 32 \
    --input-length 2048 \
    --output-length 512 \
    --enable-optimize-prefill-decode-ratio \
    --prefill-devices-per-instance 16 \
    --decode-devices-per-instance 16 \
    --ttft-limit 2000 \
    --tpot-limit 50 \
    --tp-sizes 2 \
    --ep-sizes 16 \
    --moe-dp-sizes 1 \
    --batch-range 1 1 \
    --max-batched-tokens 8192 \
    --reserved-memory-gb 10 \
    --quantize-linear-action W8A8_DYNAMIC \
    --quantize-attention-action DISABLED \
    --compile \
    --jobs 8 \
    --log-level info
```

检查输出是否包含 Prefill、Decode 结果及 `Overall Best Configuration`。本次验证只覆盖上述固定候选，不能替代完整搜索；下文的性能数据来自完整命令，不适用于本命令。

###### 完整优化命令

```bash
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V4-Flash \
    --device ATLAS_800_A3_752T_128G_DIE \
    --num-devices 32 \
    --input-length 2048 \
    --output-length 512 \
    --enable-optimize-prefill-decode-ratio \
    --prefill-devices-per-instance 16 \
    --decode-devices-per-instance 16 \
    --ttft-limit 2000 \
    --tpot-limit 50 \
    --tp-sizes 2 4 \
    --ep-sizes 8 16 \
    --moe-dp-sizes 1 2 \
    --batch-range 1 128 \
    --max-batched-tokens 8192 \
    --reserved-memory-gb 10 \
    --quantize-linear-action W8A8_DYNAMIC \
    --quantize-attention-action DISABLED \
    --compile \
    --jobs 8 \
    --log-level info
```

搜索器会过滤不满足实例规模约束的组合。例如，每个实例有 16 个 die 时，`EP=16, MOE-DP=2` 不满足 `16 % (EP × MOE-DP) == 0`，不会进入执行阶段。

###### 关键输出（已截断）

```text
Input Configuration:
  Model: deepseek-ai/DeepSeek-V4-Flash
  Devices: 32 ATLAS_800_A3_752T_128G_DIE
  Prefill Devices Per Instance: 16
  Decode Devices Per Instance: 16
  TTFT Limits: 2000.0 ms
  TPOT Limits: None ms
  ...

Overall Best Configuration:
  PD Ratio: 1.04 (P Instance:D Instance)
  Prefill QPS: 34.55 req/s  (TTFT: 1852.45 ms, Parallel: TP=2 | PP=1 | DP=8 | EP=16 | MOE-TP=1 | MOE-DP=1, Batch: 12, Concurrency: 96)
  Decode QPS:  35.99 req/s  (TPOT: 41.76 ms, Parallel: TP=2 | PP=1 | DP=8 | EP=16 | MOE-TP=1 | MOE-DP=1, Batch: 96, Concurrency: 768)
  P Instances: 1 (16 devices)
  D Instances: 1 (16 devices)
  Allocated Prefill QPS: 34.55 req/s
  Allocated Decode QPS:  35.99 req/s
  Balanced QPS: 34.55 req/s
  Devices Used: 32/32
  ...
```

###### 结果分析

1. Prefill 的 `TTFT=1852.45 ms` 小于 `2000 ms`，Decode 的 `TPOT=41.76 ms` 小于 `50 ms`，两个阶段的指标均未超过本例设置的仿真筛选上限。当前版本在 PD 配比最终汇总的 `Input Configuration` 中显示 `TPOT Limits: None ms`；Decode 阶段仍按命令中的 `--tpot-limit 50` 筛选候选。判断约束是否满足时，应同时核对命令参数、Decode 阶段日志和最终 TPOT。该 TTFT 是包含批内波次等待的请求加权平均值，不代表每个请求或尾时延均满足 `2000 ms` 的端到端约束。
2. 推荐分配为 `1P + 1D`，共使用 `32/32` 个 die。分配后的 Prefill 和 Decode 处理能力分别为 `34.55 req/s` 和 `35.99 req/s`，因此集群均衡吞吐 `Balanced QPS` 为 `34.55 req/s`，受 Prefill 限制。单独增加 Decode 并发不会提高该值。本次返回的并发不代表达到相同吞吐所需的最小并发。
3. Prefill TTFT 比 `2000 ms` 上限低 `147.55 ms`（约 `7.38%`）；Decode TPOT 比 `50 ms` 上限低 `8.24 ms`（约 `16.48%`）。这些仿真余量不能证明生产时延余量充分。部署前应使用实际服务负载重新检查 TTFT、TPOT、尾时延与显存余量。

###### 结果深入解读

1. `Batch` 与 `Concurrency` 不是同一概念。PD 配比模式按 `Concurrency = Batch × DP` 计算总并发，Prefill 并发为 `12 × 8 = 96`，Decode 并发为 `96 × 8 = 768`。
2. 每个实例使用的设备数由 `TP × DP × PP` 决定：Prefill 和 Decode 均为 `2 × 8 × 1 = 16` die，且均使用 `EP=16, MOE-TP=1, MOE-DP=1`。MoE 并行复用实例内的设备，不会在设备数上再乘以 EP。
3. 本例将候选批次的请求视为同时到达，TTFT 按各波次的累计完成时间及请求数加权平均；Prefill QPS 则按全部请求完成的阶段总时长计算。每个 DP 副本分 `3` 轮处理 `12` 个请求，每轮 `4` 个。由该候选日志中的 Prefill token 吞吐（`Output Throughput: 70755.84 token/s`）和总输入量 `96 × 2048 token` 可反推阶段时长约为 `2778.68 ms`。三轮请求数相同，其累计完成时间的平均值为 TTFT，不能将平均 TTFT 作为 QPS 的分母。以下按舍入值计算：

   ```text
   P TTFT ≈ (926.23 + 1852.45 + 2778.68) / 3 = 1852.45 ms
   P QPS ≈ 96 / 2778.68 × 1000 = 34.55 req/s
   D QPS ≈ 768 / (41.76 × 511) × 1000 = 35.99 req/s
   PD Ratio = D QPS / P QPS ≈ 1.04
   Allocated P QPS = 1 × P QPS = 34.55 req/s
   Allocated D QPS = 1 × D QPS = 35.99 req/s
   Balanced QPS = min(Allocated P QPS, Allocated D QPS) = 34.55 req/s
   ```

   生成 `512` 个输出 token 时，首 token 之后有 `511` 个 Decode 间隔。理论 PD 配比按 `P Instance:D Instance` 表示，因此 `1.04` 表示理想情况下约需 `1.04` 个 Prefill 实例对应 `1` 个 Decode 实例。在 32 个设备、单实例 16 die 的条件下，`1P + 1D` 是唯一可行的正整数分配，并非对理论配比直接取整所得。推荐配置由分配后的均衡吞吐及配比匹配共同决定，不应以最大可行批大小替代搜索结果。实际部署应使用真实设备预算重新计算。
4. 日志中所选 Prefill 和 Decode 候选的模拟 `Memory Left` 分别约为 `30.63 GB` 和 `29.75 GB`，均为正值，表明其在当前设备画像和估算方法下通过显存初筛。日志同时提示部分算子没有专用的属性函数，因而按显存带宽受限进行估算；负的 `activation memory` 估算被截断为 `0`。因此性能和显存结果只能作为方案筛选参考，当前摘要也不足以判断具体算子、Cube、Vector、通信或显存带宽瓶颈。模型 revision、软件版本或设备画像变化时，具体数值也可能变化。

##### 无可行配置

以下配置保持 `--num-devices 32` 和显式的单 DP 副本 Prefill token 预算与正常案例一致，将 Prefill 和 Decode 单实例从 `16` die 缩小至 `8` die，并关闭线性层量化。为缩短复现时间，搜索范围收窄为 `TP=2`、`EP=8`、`MOE-DP=1` 和 `Batch=1–8`；该范围调整不是本例判定显存不足的依据。

```bash
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V4-Flash \
    --device ATLAS_800_A3_752T_128G_DIE \
    --num-devices 32 \
    --input-length 2048 \
    --output-length 512 \
    --enable-optimize-prefill-decode-ratio \
    --prefill-devices-per-instance 8 \
    --decode-devices-per-instance 8 \
    --ttft-limit 2000 \
    --tpot-limit 50 \
    --tp-sizes 2 \
    --ep-sizes 8 \
    --moe-dp-sizes 1 \
    --batch-range 1 8 \
    --max-batched-tokens 8192 \
    --reserved-memory-gb 10 \
    --quantize-linear-action DISABLED \
    --quantize-attention-action DISABLED \
    --compile \
    --jobs 8 \
    --log-level info
```

```text
Memory Left: -19.19 GB
No result found with TP 2 and num_mtp_tokens 0 for ttft None ms, tpot 50.0 ms
Memory Left: -19.55 GB
No result found with TP 2 and num_mtp_tokens 0 for ttft 2000.0 ms, tpot None ms
No PD ratio results found.
```

本例的退出码为 `0`，但 Decode 和 Prefill 候选的 `Memory Left` 分别为 `-19.19 GB` 和 `-19.55 GB`，两个阶段均无有效候选，因此没有可组合的 P/D 结果。`No PD ratio results found` 也可能由模型加载失败或无有效并行配置触发，排查时应先检查前序警告和错误日志。若确认是显存不足，应优先增加每个实例的设备数、启用与实际部署一致的量化配置，或选择显存更大的设备画像；若显存超限主要来自 `KV cache` 或 `activation memory`，再考虑减小批大小或上下文长度。

##### 参数冲突

PD 配比模式内部已经分别执行 Prefill 与 Decode 优化，不能在上述命令中再添加 `--disagg`，否则会输出：

```output
msmodeling inference throughput-optimizer: error: PD-ratio optimization cannot be used together with disagg
```

删除 `--disagg` 后重新运行 PD 配比命令。该冲突会触发参数校验，命令将以非零状态退出。

### 2.4 KV Cache Offload 场景

将 KV Cache 卸载（Decode 稀疏 / Prefill 层级）的显存与传输代价建模进寻优，评估开启 offload 后 TTFT、TPOT 与并发上限的变化。当前面向 GLM-5.2 等 DSA indexer 型模型（稀疏窗口自动读取模型 config 的 `index_topk`；indexer 缓存常驻设备、不参与卸载；dense/GQA 模型不支持 Decode offload；PP>1 与 offload 互斥）。

#### 示例

```bash
# offload 开/关配对（固定并发，对比 ΔTPOT；长上下文 offload 走 PD 分离的 Decode 相位）
msmodeling inference throughput-optimizer zai-org/GLM-5.2 \
  --device ATLAS_800_A3_752T_128G_DIE --num-devices 32 --tp-sizes 4 \
  --input-length 80000 --output-length 2048 --batch-range 10 10 \
  --disagg --tpot-limit 200 \
  --enable-decode-kv-offload --decode-offload-buffer-multiplier 2.0 --decode-offload-hit-rate 0.85
```

#### 说明与约束

- 稀疏窗口 top-k 从模型 checkpoint config 解析（GLM-5.2 `index_topk=2048`），不是 CLI 参数；config 未声明时开启 Decode offload 会被拒绝。
- 长上下文（如 80K）Decode offload 场景请使用 `--disagg` 并指定 `--tpot-limit`（示例中 200 为演示值，batch 10 / 80K 的仿真 TPOT 约 151 ms，按实际 SLO 调整）。聚合模式的 Prefill wave 要求单次 forward 覆盖 wave 内全部 token，A3 上 80K 级输入的激活内存即超出设备余量，所有候选 OOM 导致无结果（与是否开启 offload 无关）；聚合模式下也不支持把 `--max-batched-tokens` 压到小于单请求输入长度来规避（开启 offload 时会被显式拒绝）。
- host 链路带宽取 DeviceProfile（A3 = 70 GB/s/die/方向理论峰值）；带宽档位敏感性需 profile 变体。
- Prefill 层级 offload 的 B/I 使用代码默认（`B=2`、`I=0`）。

### 2.5 容量规划场景

容量规划模式用于估算满足目标 QPS 和 SLO 约束所需的最少设备数。工具针对指定或自动枚举的实例规模执行仿真与并行配置搜索，并基于单实例吞吐量线性推算所需实例数及总设备数。

通过 `--target-qps` 启用容量规划，支持与 PD 混部、PD 分离和 PD 配比模式组合使用。

#### 聚合模式

```bash
python -m cli.inference.throughput_optimizer Qwen/Qwen3-32B \
    --device ATLAS_800_A3_752T_128G_DIE \
    --input-length 1024 \
    --output-length 512 \
    --ttft-limit 500 \
    --tpot-limit 50 \
    --target-qps 1000
```

#### PD 分离模式

`--disagg` 与容量规划组合使用时，必须恰好指定一个阶段的 SLO，容量推算以该阶段的仿真结果为依据：

```bash
# Prefill 阶段
python -m cli.inference.throughput_optimizer Qwen/Qwen3-32B \
    --device ATLAS_800_A3_752T_128G_DIE \
    --input-length 2048 \
    --output-length 512 \
    --disagg \
    --ttft-limit 500 \
    --target-qps 500

# Decode 阶段
python -m cli.inference.throughput_optimizer Qwen/Qwen3-32B \
    --device ATLAS_800_A3_752T_128G_DIE \
    --input-length 2048 \
    --output-length 512 \
    --disagg \
    --tpot-limit 50 \
    --target-qps 500
```

#### PD 配比模式

```bash
# 固定每实例卡数
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V3.1 \
    --device ATLAS_800_A3_752T_128G_DIE \
    --input-length 3500 \
    --output-length 1500 \
    --enable-optimize-prefill-decode-ratio \
    --prefill-devices-per-instance 4 \
    --decode-devices-per-instance 2 \
    --ttft-limit 500 \
    --tpot-limit 50 \
    --target-qps 500

# 自动搜索每实例卡数：不传 --prefill-devices-per-instance / --decode-devices-per-instance
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V3.1 \
    --device ATLAS_800_A3_752T_128G_DIE \
    --input-length 3500 \
    --output-length 1500 \
    --enable-optimize-prefill-decode-ratio \
    --ttft-limit 500 \
    --tpot-limit 50 \
    --target-qps 500
```

#### 实践案例：DeepSeek-V4-Flash 目标 QPS 容量规划

本例估算 DeepSeek-V4-Flash 在 A3 设备上达到 `100 req/s` 所需的设备数，TTFT 和 TPOT 上限分别为 `2000 ms` 和 `50 ms`。

省略 P/D 单实例设备数参数后，工具按 `--num-devices 32` 为两个阶段分别搜索 `8、16、32` die 的单实例规模。实例内搜索 `TP={2,4,8}`、`EP={8,16,32}`、`MOE-DP={1,2,4}` 和 `Batch=1–128`。

##### 优化命令

```bash
python -m cli.inference.throughput_optimizer deepseek-ai/DeepSeek-V4-Flash \
    --device ATLAS_800_A3_752T_128G_DIE \
    --num-devices 32 \
    --input-length 2048 \
    --output-length 512 \
    --enable-optimize-prefill-decode-ratio \
    --target-qps 100 \
    --ttft-limit 2000 \
    --tpot-limit 50 \
    --tp-sizes 2 4 8 \
    --ep-sizes 8 16 32 \
    --moe-dp-sizes 1 2 4 \
    --batch-range 1 128 \
    --max-batched-tokens 8192 \
    --reserved-memory-gb 10 \
    --quantize-linear-action W8A8_DYNAMIC \
    --quantize-attention-action DISABLED \
    --compile \
    --jobs 8 \
    --log-level info
```

##### 容量推算结果

下表比较 7 组 P/D 单实例规模，容量结果根据阶段日志按 5.3 的公式离线推算。

| P / D 单实例规模（die） | P / D 实例数 | 总设备数（die） | Achieved QPS（req/s） | Per-die QPS（req/s） |
| --- | --- | --- | --- | --- |
| 8 / 8 | 6 / 16 | 176 | 100.37 | 0.57 |
| 8 / 16 | 6 / 3 | 96 | 105.14 | 1.10 |
| 8 / 32 | 6 / 1 | 80 | 102.74 | 1.28 |
| 16 / 8 | 3 / 16 | 176 | 100.37 | 0.57 |
| 16 / 16 | 3 / 3 | 96 | 103.65 | 1.08 |
| 16 / 32 | 3 / 1 | 80 | 102.74 | 1.28 |
| 32 / 8 | 2 / 16 | 192 | 100.37 | 0.52 |

每行取对应实例规模组合中按当前容量规则排序的首行。所有行使用本轮相同的模型、负载、量化、SLO 和扩展后的并行搜索范围；`16 / 16` 行不是直接复用 2.3 的推荐配置。

在这 7 组已覆盖的候选中，当前排序的首行配置如下：

| 配置项 | Prefill | Decode |
| --- | --- | --- |
| 单实例设备数 | 8 die | 32 die |
| TP / DP / PP | 2 / 4 / 1 | 2 / 16 / 1 |
| EP / MOE-TP / MOE-DP | 8 / 1 / 1 | 32 / 1 / 1 |
| Batch / Concurrency | 12 / 48 | 128 / 2048 |
| 单实例请求 QPS | 17.52 req/s | 102.74 req/s |
| 阶段时延 | TTFT 1826.075 ms | TPOT 39.011 ms |
| 日志中的模拟 Memory Left | 14.51 GB | 37.12 GB |

##### 容量结果解读

1. 两侧单实例指标均满足本例的仿真筛选条件。按目标 QPS 独立计算实例数，再取两侧扩容能力的较小值。以下使用显示值演示；实际取整使用未提前舍入的 QPS：

   ```text
   P instances = ceil(100 / 17.52) = 6
   D instances = ceil(100 / 102.74) = 1
   Total dies = 6 × 8 + 1 × 32 = 80
   Achieved QPS ≈ min(6 × 17.52, 1 × 102.74) = 102.74 req/s
   Per-die QPS ≈ 102.74 / 80 = 1.28 req/s
   ```

2. 理论 PD 配比为 `D QPS / P QPS ≈ 5.86`，表示 P:D 实例数量关系；整数容量方案为 `6P + 1D`，不是 P/D 设备数之比，也不是吞吐提升倍数。当前容量规则按总设备数升序、设备数相同时按 `Per-die QPS` 降序排列；共有 6 条候选在这两个排序指标上并列，包括 `3` 个 16-die P 实例配 `1` 个 32-die D 实例，不能将首行解释为唯一最优布局。
3. 同一轮的 `16 / 16` 子空间需要 `3P + 3D`、共 `96` die；表中 `8 / 32` 与 `16 / 32` 方案均需 `80` die，在满足同一目标 QPS 时少 `16` die（约 `16.7%`）。这是已覆盖候选中的仿真容量比较，不是实际吞吐提升或任意部署范围内的全局最优结论。
4. 模拟显存余量为正，表示所选配置通过显存筛选。部署前应使用实际负载验证集群调度、P/D 间 KV 传输和尾时延。

#### 约束

- `--target-qps` 必须为正数；只要传入即触发容量规划模式。
- `--num-devices` 变为可选：
  - 指定时，聚合或单阶段分离模式只在该设备数上运行一次 optimizer；PD 配比自动搜索将该值作为 P/D 各自单实例规模的上限，检查容量边界后对可运行的组合执行 optimizer。显式指定 P/D 单实例规模时，按两者之和运行一次。该值不限制容量推算的最终总设备数。
  - 不指定时，从设备画像的 `comm_grid` 推导预算序列，按起始预算逐次翻倍，并包含 `comm_grid` 容量上限。聚合或单阶段分离模式逐一运行各预算；PD 配比自动搜索则枚举 P/D 预算的全部组合。合并结果后选取所搜索候选中的最少设备数。单卡 QPS 随卡数非单调，因此不做提前退出；例如 A3 的 `comm_grid` 容量为 768、共 8 个预算。
  - 每次运行前检查 `comm_grid` 容量；PD 配比按该组 P/D 单实例设备数之和检查，超界组合会被跳过。PD 自动搜索中，`--num-devices` 超过 grid 容量不会使整个搜索无效，仍会搜索 grid 范围内的预算。
- `--disagg` 与容量规划组合时，`--ttft-limit` 与 `--tpot-limit` 必须恰有一个；同时给出或都不给出会显式报错，避免静默改用聚合仿真路径。
- PD 配比自动搜索会枚举 P、D 每实例卡数的全部组合（`p_budgets × d_budgets`），组合数随预算数量平方增长。每实例卡数预算来自设备 `comm_grid`，与 `--tp-sizes` 无关。实例设备数为 `TP × DP × PP`；MoE 并行复用实例内设备，不再额外乘以 EP。需要固定实例规模时请成对指定 `--prefill-devices-per-instance` / `--decode-devices-per-instance`。
- 在容量规划模式下，`--tp-sizes`、`--pp-sizes`、`--ep-sizes` 等参数仍用于搜索实例内的并行配置。
- 容量规划模式下 `--device` 只取第一个设备；传入多个设备时会在日志中给出告警。

### 2.6 使用 Excel 调整 Roofline 算子利用率

以下命令在仓库根目录运行，使用默认的 `analytic` 和单一设备型号。支持 PD 混部和 PD 单阶段。这里用单阶段 Prefill（`--disagg --ttft-limit`）演示，单阶段 Decode 使用 `--disagg --tpot-limit`。

**1. 导出基线。** 可直接搜索并导出最佳候选，终端会提示导出的并行配置和每副本批量。

```bash
python -m cli.inference.throughput_optimizer tests/assets/model_config/qwen3_dense_0_6b --device TEST_DEVICE --num-devices 2 --tp-sizes 1 2 --batch-range 1 2 --input-length 16 --output-length 4 --disagg --ttft-limit 1000 --export-op-efficiency search-baseline.xlsx
```

若计划按调用导入，先将导出命令中的候选固定下来。以下按实测最优配置举例，将搜索范围改为 `--tp-sizes 1 --batch-range 2 2`。也可用相同配置的 `text_generate` [导出基线](msmodeling_tensor_cast_user_guide.md#导出和覆盖-roofline-算子利用率)，按调用导入要求两次运行的调用结构一致。

**2. 回填新值。** 将基线另存为 `search-tuned.xlsx`，按 [TensorCast 填写规则](msmodeling_tensor_cast_user_guide.md#导出和覆盖-roofline-算子利用率)填写三种利用率的新值。按算子名导入时，每个完整算子名的同一利用率填一处即可。

**3. 导入重算并查看结果。** 按算子名导入可继续搜索并行和并发，输出重算后最佳候选的一份 Excel。

```bash
python -m cli.inference.throughput_optimizer tests/assets/model_config/qwen3_dense_0_6b --device TEST_DEVICE --num-devices 2 --tp-sizes 1 2 --batch-range 1 2 --input-length 16 --output-length 4 --disagg --ttft-limit 1000 --op-efficiency-profile search-tuned.xlsx --op-efficiency-match operator --export-op-efficiency search-result.xlsx
```

按调用导入时，使用与基线一致的固定配置，例如 `--tp-sizes 1 --batch-range 2 2`，并省略 `--op-efficiency-match operator`。只看终端时可省略 `--export-op-efficiency`。对照覆盖生效摘要及最优配置的吞吐量、时延和并发，结果工作簿保留默认值和覆盖值。多候选时，终端提示 `Exporting operator efficiency workbook for best configuration` 及对应配置，无可行候选时跳过导出。

## 3 结果说明

命令执行成功后，终端会先打印输入配置和最优配置摘要，随后展示候选并行配置表。输出指标包括吞吐量、TTFT、TPOT、并发度，以及模式相关字段（如 QPS 或 PD 配比）。例如 2.1 PD 混部场景输出：

```text
********************************************************************************
  ----------------------------------------------------------------------------
  Input Configuration:
    Model: Qwen/Qwen3-32B
    Quantize Linear action: W8A8_DYNAMIC
    Quantize Attention action: disabled
    Devices: 8 TEST_DEVICE
    TTFT Limits: None ms
    TPOT Limits: 50.0 ms
  ----------------------------------------------------------------------------
  Overall Best Configuration:
    Best Throughput: 2888.45 tokens/s
    TTFT: 16032.05 ms
    TPOT: 49.90 ms
  ----------------------------------------------------------------------------
Top 4 Aggregation Configurations:
+-----+----------------------+-----------+-----------+-------------+-------------+--------------------+------------+
| Top | Throughput (token/s) | TTFT (ms) | TPOT (ms) | concurrency | num_devices |      parallel      | batch_size |
+-----+----------------------+-----------+-----------+-------------+-------------+--------------------+------------+
|  1  |       2888.45        |  16032.05 |   49.90   |     175     |       8     | TP=8 | PP=1 | DP=1 |    175     |
|  2  |       2013.49        |  22512.86 |   49.56   |     130     |       8     | TP=4 | PP=1 | DP=2 |     65     |
|  3  |       1140.23        |  25817.73 |   49.44   |      76     |       8     | TP=2 | PP=1 | DP=4 |     19     |
|  4  |        549.89        |  14214.54 |   48.72   |      32     |       8     | TP=1 | PP=1 | DP=8 |     4      |
+-----+----------------------+-----------+-----------+-------------+-------------+--------------------+------------+
********************************************************************************
```

重点关注以下字段：

- `TP` / `DP`：推荐的并行策略。
- `concurrency`：当前候选配置支持的并发请求数。
- `batch size`：满足 SLO 约束下的批大小。
- `TTFT` / `TPOT`：首 token 延迟与每输出 token 时间。PD 分离 Prefill 行的 `TTFT` 为**请求加权排空平均**（整个候选批次同时到达、按波次依次排空时各请求完成时间的加权平均），随并发增长——并发越大排队越久，`--ttft-limit` 据此剪枝并发搜索。
- `Throughput (token/s)`：当前阶段的 token 速率；PD 分离 Prefill 统计输入 token/s，Decode 和聚合模式统计输出 token/s。

PD 分离 Prefill 在 PP=1 时按整段耗时计算输入吞吐，`token/s = total_input_tokens × 1000 / prefill_phase_makespan_ms`。分子包含前缀缓存命中的输入 token，分母包含全部波次及一次服务开销。平均 TTFT 仍用于 SLO 和 `QPS = concurrency × 1000 / TTFT`。多波次时不能直接用 `token/s ÷ input_length` 推算 QPS。PP>1 继续使用稳态吞吐口径。

与 [vLLM benchmark](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) 对账时，分子和分母必须对应同一批工作。在线压测按成功请求的完整输入、实际输出分别除以整场压测时间，两者相加得到总 token 吞吐。仿真各模式的时间范围如下。

| 模式 | 计入的 token | 计时范围 |
| --- | --- | --- |
| PD 混部 | 全批输出，含首 token | 从开始处理到最后一个请求完成 |
| PD 分离 Prefill | 完整输入，含命中前缀和图片占位 token | PP=1 用全部波次，PP>1 用一个稳态波次 |
| PD 分离 Decode | 每步预期输出，投机解码只计预期接受量和额外生成的 token | PP=1 用一步，PP>1 用一个稳态波次，服务开销每次计一次 |

单阶段吞吐不能直接当作端到端吞吐。Web UI 的混部输入吞吐使用实际采样的平均输入长度，PD 配对吞吐按两端可持续的较低请求速率估算上限。变长或含图片的结果可带 `mean_input_tokens`，PD 配比曲线使用引擎返回的 `token/s_d`。显存不足的无效候选吞吐记为 0。

成功标准：

- 终端输出 `Overall Best Configuration` 或候选配置表。
- 输出 `Throughput`、`TTFT`、`TPOT` 等指标。
- 没有出现模型配置加载失败或参数冲突报错。

### 3.1 多硬件配置对比

单次运行可传入一个或多个 `--device` 值，在相同模型、工作负载与 SLO 设置下对多个 `DeviceProfile` 目标进行基准测试并对比其最优配置。

```bash
python -m cli.inference.throughput_optimizer Qwen/Qwen3-32B \
    --device ATLAS_800_A2_280T_64G ATLAS_800_A3_560T_128G_DIE \
    --num-devices 8 \
    --input-length 3500 \
    --output-length 1500 \
    --compile \
    --quantize-linear-action W8A8_DYNAMIC \
    --quantize-attention-action disabled \
    --tpot-limit 50
```

行为说明：

- 各设备配置依次优化。每个设备完成后会打印该设备的表格（格式与单设备运行相同）。
- 指定两个及以上设备时，工具还会额外打印：
  1. **硬件配置对比**表，包含核心建模参数（算力、内存、通信带宽及相关字段）。
  2. **跨硬件汇总**表，列出各设备的最优配置并排序，便于对比。
- 跨硬件汇总因模式而异：
  - PD 混部：在 TTFT/TPOT 限制下各设备的最佳吞吐量。
  - PD 分离：在设置相应限制时，分别输出 Prefill 与 Decode 的跨硬件表。
  - PD 配比模式：在 TTFT/TPOT 限制下各设备的最佳均衡 QPS，包含 PD 配比；若设置 `--num-devices`，还可包含 P/D 实例数量。

#### 使用多个 --device 时的示例输出

指定两个及以上设备画像时，优化器会先为每个配置打印单设备结果，再输出两张跨硬件表：

**硬件配置对比表**

该表展示所有请求设备的核心建模参数（算力、内存带宽、通信带宽等）：

```text
************************************************************************************************************
  Cross-hardware - device profile summary (modeling abstraction vs performance merge tables)
  Device profile parameter comparison (effective compute / memory BW / comm BW)
  --------------------------------------------------------------------------------------------------------
+-----------------------+-----------------------+-------------------------+---------------+-------------+-----------+----------------+
|         Device        | Cube Compute (TFLOPS) | Vector Compute (TFLOPS) | HBM BW (TB/s) | Memory (GB) | Comm Grid | Comm BW (GB/s) |
+-----------------------+-----------------------+-------------------------+---------------+-------------+-----------+----------------+
|      TEST_DEVICE      |         247.73        |           7.70          |     0.960     |     64.0    |  256 x 8  |   35 | 137.2   |
| ATLAS_800_A2_376T_64G |         247.73        |          15.40          |     0.960     |     64.0    |  128 x 8  |  17.5 | 137.2  |
+-----------------------+-----------------------+-------------------------+---------------+-------------+-----------+----------------+
```

**跨硬件汇总表（因模式而异）**

在当前 SLO 约束下，按设备列出最优配置的排序表。PD 混部示例如下：

```text
****************************************************************************************************
  Cross-hardware - PD Aggregated (best throughput config per device under TTFT/TPOT limits)
  ------------------------------------------------------------------------------------------------
+-----+-----------------------+----------------------+-----------+-----------+-------------+--------------------+-------+-------------+
| Top |         Device        | Throughput (token/s) | TTFT (ms) | TPOT (ms) | Concurrency |      Parallel      | Batch | num_devices |
+-----+-----------------------+----------------------+-----------+-----------+-------------+--------------------+-------+-------------+
|  1  | ATLAS_800_A2_376T_64G |       18435.99       |  4986.05  |   54.48   |     1184    | TP=1 | PP=1 | DP=8 |  148  |      8      |
|  2  |      TEST_DEVICE      |       18128.74       |  4973.39  |   53.39   |     1144    | TP=1 | PP=1 | DP=8 |  143  |      8      |
+-----+-----------------------+----------------------+-----------+-----------+-------------+--------------------+-------+-------------+
```

对于 PD 分离与 PD 配比模式，跨硬件汇总表包含对应阶段或 QPS 相关列。

#### 多设备 HTML 散点图

在仓库根目录运行下例，在相同卡数和时延上限下搜索两种设备的并行配置。用 `--html-file` 自定义报告路径，打开 `multi-device.html` 即可离线比较，无需同名 JSON。`--html-file [FILE]` 中的 FILE 可填相对或绝对路径。只写 `--html-file` 时，当前目录会生成 `模型-device-throughput-时间戳.html`，默认在终端显示完整路径。时间戳格式为 `YYYYMMDD-HHMMSS`，自动命名遇到已有文件时追加 `-1`、`-2` 等序号。

```bash
msmodeling inference throughput-optimizer tests/assets/model_config/qwen3_dense_0_6b \
  --device ATLAS_800_A2_280T_64G ATLAS_950_486T_96G \
  --num-devices 2 \
  --tp-sizes 1 2 \
  --pp-sizes 1 \
  --input-length 1024 \
  --output-length 128 \
  --disagg \
  --ttft-limit 200 \
  --tpot-limit 12 \
  --batch-range 1 32 \
  --jobs 1 \
  --html-file multi-device.html
```

- **读图**。Prefill 对比首 Token 时延（TTFT）和输入吞吐，Decode 对比每 Token 时延（TPOT）和输出吞吐。颜色区分设备，点形区分策略。点击点或表格行查看读数。
- **连线**。同一设备和策略的有效点按当前横轴从小到大连接。取消“显示连线”即可只看散点。
- **缺少采样点**。图中只显示优化器实际返回且显存充足的点。搜索可能跳过候选或提前结束。`--target-qps` 容量规划模式不能与 `--html-file` 同用。

多设备对比使用上述优化器命令。单一设备上的指定策略对比见[多策略报告](msmodeling_tensor_cast_user_guide.md#对比指定的并行策略)。

#### 终端扫描曲线（单设备）

仅评估一个设备配置时，扫描结束后优化器可渲染**终端 ASCII 散点图**，用于查看吞吐量与并发度、延迟在各并行配置下的关系。

三种优化模式均会生成图表：

| 模式 | 图表 |
|------|-------|
| PD 混部 | 吞吐量 vs 并发度；吞吐量 vs TPOT |
| PD 分离（Prefill） | 吞吐量 vs 并发度；吞吐量 vs TTFT |
| PD 分离（Decode） | 吞吐量 vs 并发度；吞吐量 vs TPOT |
| PD 配比 | 吞吐量 vs 并发度；吞吐量 vs TPOT（Decode 侧 TPS） |

说明：

- 使用多个 `--device` 时**不会**打印终端曲线；可使用跨硬件汇总表或 HTML 散点图。
- 曲线数据点会排除 OOM / 内存不足的配置。曲线**不受** TTFT/TPOT SLO 限制过滤，因此展示完整有效扫描结果，而表格仍报告满足 SLO 约束的最优结果。
- 渲染依赖可选的 `plotext`。若未安装 `plotext` 或绘图失败，仍会打印优化结果并记录警告。

示例（单设备，PD 混部）：

```bash
python -m cli.inference.throughput_optimizer Qwen/Qwen3-32B \
    --device ATLAS_800_A2_280T_64G \
    --num-devices 8 \
    --input-length 3500 \
    --output-length 1500 \
    --tpot-limit 50 \
    --batch-range 1 256
```

### 3.2 容量规划结果

启用 `--target-qps` 时，命令会在标准寻优表格之前先输出容量规划摘要：

```text
****************************************************************************************************
  Capacity Planning Result
  --------------------------------------------------------------------------------------------------
  Target QPS:  1000.00 req/s
  SLO:         TTFT <= 500 ms, TPOT <= 50 ms
  --------------------------------------------------------------------------------------------------
  Minimum Devices: 64
  Achieved QPS:     1008.00 req/s
  Per-Die QPS:      15.75 req/s
  Replicas Needed:  8
  Per-Replica Dies: 8
  Parallel:         TP=8 | PP=1 | DP=1
  Batch Size:       64
  TTFT:             320.00 ms
  TPOT:             42.00 ms
  --------------------------------------------------------------------------------------------------
  推算对比表 (按总卡数升序, 同卡数取单卡QPS最高)
  ...
****************************************************************************************************
```

字段说明：

| 字段 | 含义 |
| --- | --- |
| Minimum Devices | 满足目标 QPS 与 SLO 的最少总卡数 |
| Achieved QPS | 按最少卡数方案推算实际达到的请求 QPS，不低于目标 QPS |
| Per-Die QPS | 单卡请求 QPS，用于同卡数方案之间比较 |
| Replicas Needed | 所需实例（副本）数 |
| Per-Replica Dies | 每个实例占用的卡数 |
| Parallel / Batch Size / TTFT / TPOT | 最优配置的并行策略与性能指标 |

PD 配比模式下，摘要改为输出 `Topology`（形如 `xPyD`）、`P QPS`、`D QPS`、`PD Ratio`，推算对比表列出各 (P, D) 组合的总卡数与单卡 QPS。

若没有任何可行配置，摘要输出 `No feasible configuration found under the given constraints.`，并在日志中给出原因（模型放不下、无 SLO 达标配置、或所有预算超出设备 `comm_grid` 容量）。

## 4 参数

```bash
Options:
  --input-length INPUT_LENGTH
                        The input length of the prompt. (default: None)
  --output-length OUTPUT_LENGTH
                        The expected output length. (default: None)
  --mtp-acceptance-rates MTP_ACCEPTANCE_RATE [MTP_ACCEPTANCE_RATE ...]
                        Acceptance rate list for MTP (default: [0.9, 0.6, 0.4, 0.2])
  --dump-original-results
                        If set, dump the original results for analysis. (default: False)

General Options:
  model_id              Model source. Recommended safe mode: a reviewed absolute local model path. Model id mode also accepts Hugging Face or
                        ModelScope ids, but may execute remote Python code through trust_remote_code=True and is not security-guaranteed.
  --device DEVICE [DEVICE ...]
                        Device profile(s) to evaluate. One or more registered DeviceProfile names.
                        Supported values: any registered DeviceProfile name; see the TensorCast user guide.
                        Multiple values enable cross-hardware comparison tables.
                        Duplicate names are removed; input order is preserved.
                        If omitted, defaults to TEST_DEVICE. (default: TEST_DEVICE)
  --num-devices NUM_DEVICES
                        Specifies the total number of devices/processes to use. Must be a positive integer. A value of 1 indicates single-device
                        execution. (default: 1)
  --reserved-memory-gb RESERVED_MEMORY_GB
                        Amount of device memory (in gigabytes) reserved for system usage and unavailable for application. Set to 0 to disable
                        memory reservation. (default: 10.0)
  --log-level {debug,info,warning,error,critical}
                        Specifies the verbosity level for log output. Available levels: 'debug' (most verbose), 'info', 'warning', 'error', 'critical' (least verbose). [default: error]

Model & Quantization Options:
  --compile             If set, invoke torch.compile() on the model before inference. (default: False)
  --compile-allow-graph-break
                        If set, allows graph breaks during torch.compile() to improve compilation speed or handle unsupported ops. (default: False)
  --num-mtp-tokens {0,1,2,3,4,5,6,7,8,9} [{0,1,2,3,4,5,6,7,8,9} ...]
                        MTP token count candidate(s). Pass one value for a fixed configuration, or multiple values to
                        sweep during throughput optimization. 0 means disabled and only models with MTP support will
                        benefit from non-zero values. When combined with TP/EP/MOE-DP search, total combinations grow as
                        TP x EP x MOE-DP x MTP. Legacy MTP entry; cannot be mixed with
                        --speculative-method / --num-speculative-tokens / --acceptance-length.
                        MTP can also use --speculative-method mtp --num-speculative-tokens. (default: None)
  --speculative-method {mtp,dflash,dspark}
                        Enable speculative decoding: mtp, dflash, or dspark. Mutually exclusive with
                        the legacy MTP entry (--num-mtp-tokens / --mtp-acceptance-rates).
                        --speculative-method mtp requires --num-speculative-tokens. (default: None)
  --num-speculative-tokens NUM_SPECULATIVE_TOKENS [NUM_SPECULATIVE_TOKENS ...]
                        Requires --speculative-method. Speculative depth excluding anchor; block_size = n + 1 when
                        n >= 1. Pass multiple values to sweep. Any 0 candidate is rejected; omit
                        --speculative-method to disable. Omitting keeps builtin block_size for dflash/dspark.
                        For mtp, n is the MTP token count. (default: None)
  --acceptance-length ACCEPTANCE_LENGTH
                        Requires --speculative-method. Decode fold scalar; clamped to n (= block_size - 1) for all
                        methods. (default: 5.0)
  --num-draft-layers NUM_DRAFT_LAYERS
                        Requires --speculative-method dflash or dspark. Override draft num_hidden_layers; 0 = config
                        default. (default: 0)
  --draft-model-config-path DRAFT_MODEL_CONFIG_PATH
                        Requires --speculative-method dflash or dspark. Optional path to override builtin draft
                        config.json. (default: None)
  --dspark-markov-rank DSPARK_MARKOV_RANK
                        Requires --speculative-method dspark. Markov embedding rank; 0 disables MarkovHead. (default: 256)
  --dspark-markov-head {vanilla,gated,rnn}
                        Requires --speculative-method dspark. Markov head type. (default: vanilla)
  --dspark-adaptive-verification
                        Enable offline DSpark adaptive target verification (PP=1, text only). (default: False)
  --dspark-acceptance-rates <FLOAT> [<FLOAT> ...]
                        Position-level conditional acceptance probabilities in [0, 1] (length N); requires --dspark-adaptive-verification. (default: None)
  --dspark-adaptive-max-evaluations <N>
                        Maximum distinct verification candidates per decision (including cache hits). (default: 32)
  --quantize-linear-action {DISABLED,W8A16_STATIC,W8A8_STATIC,W4A8_STATIC,W8A16_DYNAMIC,W8A8_DYNAMIC,W4A8_DYNAMIC,FP8,W4A4_MXFP,W4A8_MXFP,W8A8_MXFP,HIF8}
                        Quantize all linear layers in the model from choices (currently only support symmetric quant) (default: W8A8_DYNAMIC)
  --quantize-non-expert-linear-action {DISABLED,W8A16_STATIC,W8A8_STATIC,W4A8_STATIC,W8A16_DYNAMIC,W8A8_DYNAMIC,W4A8_DYNAMIC,FP8,W4A4_MXFP,W4A8_MXFP,W8A8_MXFP,HIF8}
                        Set a separate quantization type for non-expert linear layers, such as attention projections, dense MLP layers, and shared experts, while routed MoE experts keep --quantize-linear-action. This option is mainly intended for DeepSeek V4-style MoE models. (default: DISABLED)
  --mxfp4-group-size mxfp4_GROUP_SIZE
                        Group size for mxfp4 quantization (default: 32)
  --quantize-attention-action {DISABLED,INT8,FP8,HIF8,MXFP8,MXFP4}
                        Quantize the KV cache with the given action (default: DISABLED)
  --tp-sizes [TP_SIZES ...]
                        Enable TP search. Optional explicit TP sizes. If no value is provided, defaults to powers of 2 up to world_size. (default: None)
  --ep-sizes [EP_SIZES ...]
                        Enable EP search. Optional explicit EP sizes. If no value is provided, defaults to powers of 2 up to world_size. (default: None)
  --moe-dp-sizes [MOE_DP_SIZES ...]
                        Enable MOE-DP search. Optional explicit MOE-DP sizes. If no value is provided, defaults to powers of 2 up to world_size. (default: None)
  --shared-expert-tp-size N
  --qkv-iproj-tp-size N
  --gproj-tp-size N
  --compilation-config [{enable_multistream,enable_sequence_parallel,enable_matmul_allreduce,enable_dispatch_ffn_combine} ...]
                        按需启用指定的编译特性。多个特性以空格分隔，例如
                        `--compilation-config enable_sequence_parallel enable_dispatch_ffn_combine`。
                        不指定时所有编译特性保持关闭。(default: None)
  --word-embedding-tp {col,row}
                        Enable word embedding tensor parallel with mode {'col','row'}. If omitted, embedding TP is disabled. (default: None)

Debug Options:
  --chrome-trace-file CHROME_TRACE
                        Generate chrome trace file for visualization, for example trace.json. (default: None)

Performance Model Options:
  --performance-model {analytic,profiling}
                        Performance model type. 'analytic': Roofline model (default). 'profiling': empirical model backed by measured CSV data (requires --profiling-database-path). (default: analytic)
  --profiling-database-path PROFILING_DATABASE
                        Path to the profiling CSV database directory for 'profiling' mode. e.g. tensor_cast/performance_model/profiling_database/data/ATLAS_800_A3_752T_128G_DIE/vllm_ascend/vllm0.18.0_torch2.9.0_cann8.5/ (default: None)

Service Options:
  --ttft-limit TTFT_LIMITS
                        TTFT constraints under which to search for the best throughput. None means no constraint. (default: None)
  --tpot-limit TPOT_LIMITS
                        TPOT constraints under which to search for the best throughput. None means no constraint. (default: None)
  --target-qps TARGET_QPS
                        Target request QPS (req/s). When set, triggers capacity planning mode: the tool searches for the minimum device count that meets
                        this QPS under the given SLO. If --num-devices is also set, it controls the TP search width; otherwise the device count is
                        auto-derived: every power-of-2 budget from the device profile's comm_grid seed up to its capacity is searched and the results are
                        merged, so the reported minimum is global across those budgets.
  --max-batched-tokens MAX_BATCHED_TOKENS
                        Max batched tokens per data-parallel replica for one prefill or mixed prefill/decode step. If omitted, starts from 4 * input_length and falls back on Prefill OOM. (default: None)
  --max-concurrency <N>
                        Maximum simultaneous requests per optimizer instance. (default: None)
  --prefix-cache-hit-rate PREFIX_CACHE_HIT_RATE
                        Prefix cache hit rate for token-level prefill reuse approximation. Valid range: [0, 1). (default: 0.0)
  --batch-range BATCH_RANGE [BATCH_RANGE ...]
                        Batch size range: min max, or a single max (min defaults to 1). (default: None)
  --serving-cost SERVING_COST
                        Serving cost represents the cost of service delivery (default: 0)
  --disagg              If set, run disaggregation mode. disagg means disaggregation mode. (default: False)
  --jobs JOBS           Number of parallel jobs. (default: 8)
  --max-search-combinations MAX_SEARCH_COMBINATIONS
                        Warn when TP/EP/MOE-DP/MTP search combinations exceed this value. Set 0 to disable the warning. (default: 100)
  --concurrency-search-strategy {exponential,linear_exponential}
                        Concurrency search strategy. The default is exponential. (default: exponential)

MultiModal Options:
  --image-batch-size IMAGE_BATCH_SIZE
                        Number of images per request. If omitted, reuse batch_size for backward compatibility. (default: None)
  --image-height IMAGE_HEIGHT
                        Height of the input images (default: None)
  --image-width IMAGE_WIDTH
                        Width of the input images (default: None)

PD Ratio Optimization Options:
  --enable-optimize-prefill-decode-ratio
                        Enable PD (Prefill-Decode) ratio optimization mode. This mode independently
                        optimizes Prefill and Decode phases, then combines results to find the optimal
                        P/D instance ratio. Cannot be used together with --disagg. (default: False)
  --prefill-devices-per-instance PREFILL_DEVICES_PER_INSTANCE
                        Number of devices per Prefill instance. Required when --enable-optimize-prefill-decode-ratio
                        is set. Determines the parallelism configuration search space for Prefill phase.
  --decode-devices-per-instance DECODE_DEVICES_PER_INSTANCE
                        Number of devices per Decode instance. Required when --enable-optimize-prefill-decode-ratio
                        is set. Determines the parallelism configuration search space for Decode phase.

KV Cache Offload Options:
  --enable-decode-kv-offload
                        Enable Decode sparse KV cache offload: move the device main KV to host, keep only indexer + a
                        top-k hot buffer on device; miss rows are fetched per step by hit rate. (default: False)
  --decode-offload-buffer-multiplier <FLOAT>
                        Hot buffer size as a multiple of topk (>= 1: the buffer must hold at least one full top-k window for a positive hit rate to be deployable; upstream measures 80-90 percent hit rate at 2.0).
                        (default: 2.0)
  --decode-offload-hit-rate <FLOAT>
                        Top-k hot buffer hit rate for decode KV offload (conservative default 0.85). (default: 0.85)
  --host-memory-available-gb <FLOAT>
                        Host memory budget for the offload KV pool in GB. 0 disables the host capacity check; when set, candidates whose offloaded KV pool exceeds the budget fold into the OOM early-stop path instead of returning undeployable results.
                        (default: 0.0)
  --enable-prefill-kv-offload
                        Enable Prefill layerwise KV cache offload: N layers share B physical NPU buffers, the rest of the
                        main KV lives on host. B/I use code-level defaults (see ModelRunner._PREFILL_OFFLOAD_*).
                        (default: False)
```

主要参数说明如下：

| 参数名称 | 分类 | 可选/必选 | 参数说明 |
| --- | --- | --- | --- |
| --device | Options | 可选 | 指定一个或多个设备画像名称；传入多个设备时会输出跨硬件对比结果。<br>1. 类型：Str 或 List[Str]。<br>2. 参考值：任意已注册的 `DeviceProfile` 名称；内置值见 TensorCast 用户指南“设备类型”章节。<br>3. 默认值：未指定时使用 `TEST_DEVICE`。<br>4. 支持一次传入多个已注册 `DeviceProfile` 名称，重复名称会去重并保留输入顺序。 |
| --input-length | Options | 必选 | 输入 prompt 的 token 长度。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：无。 |
| --output-length | Options | 必选 | 期望生成的输出 token 长度。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：无。 |
| --mtp-acceptance-rates | Options | 可选 | 指定 MTP token 的接受率列表。<br>1. 类型：List[Float]。<br>2. 取值范围：浮点数列表。<br>3. 默认值：`[0.9, 0.6, 0.4, 0.2]`。<br>4. 与原有 `--num-mtp-tokens` 配套，不可与 `--speculative-method` / `--num-speculative-tokens` / `--acceptance-length` 混用。后续版本将随旧 MTP 接口逐步弃用；新接口请使用 `--acceptance-length`。 |
| --prefix-cache-hit-rate | Options | 可选 | 指定 prefix cache 命中率。<br>1. 类型：Float。<br>2. 取值范围：`[0, 1)`。<br>3. 默认值：`0.0`。 |
| --dump-original-results | Options | 可选 | 输出原始搜索结果，便于进一步分析。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| model_id | General Options | 必选 | 模型 ID 或已审核的本地模型绝对路径。<br>1. 类型：Str。<br>2. 参考值：Hugging Face ID、ModelScope ID 或本地绝对路径。<br>3. 默认值：无。<br>4. 使用远端模型 ID 时，可能通过 `trust_remote_code=True` 执行远端代码。 |
| --num-devices | General Options | 可选 | 指定参与仿真的设备总数。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`。 |
| --reserved-memory-gb | General Options | 可选 | 指定每台设备预留给系统使用的显存，单位为 GB。<br>1. 类型：Float。<br>2. 取值范围：非负数；设置为 `0` 表示不预留系统显存。<br>3. 默认值：`10.0`。 |
| --log-level | General Options | 可选 | 指定日志级别。<br>1. 类型：Str。<br>2. 参考值：`debug`、`info`、`warning`、`error`、`critical`。<br>3. 默认值：`error`。 |
| --compile | Model & Quantization Options | 可选 | 在推理前对模型调用 `torch.compile()`。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --compile-allow-graph-break | Model & Quantization Options | 可选 | 允许 `torch.compile()` 过程中出现 graph break。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --num-mtp-tokens | Model & Quantization Options | 可选 | 指定 MTP token 数量候选，支持传入一个或多个值进行搜索；`0` 表示不启用。<br>1. 类型：List[Int]（`nargs="+"`）。<br>2. 取值范围：每个候选为 `0` 到 `9`；可一次传入多个值，例如 `--num-mtp-tokens 0 1 2`。<br>3. 默认值：未指定时等价于 `0`（不启用 MTP）。<br>4. 传入单个值时固定该 MTP 配置；传入多个值时在吞吐寻优中对候选组合进行搜索，并与 TP / EP / MOE-DP 搜索组合相乘。<br>5. 仅支持具备 MTP 能力的模型；每个候选值不能超过 `len(--mtp-acceptance-rates) + 1`（默认接受率列表长度为 `4`，故上限为 `5`；超过时运行时提示 `exceed the supported mtp_acceptance_rate length`）。<br>6. 旧 MTP 入口，不可与 `--speculative-method` / `--num-speculative-tokens` / `--acceptance-length` 混用。<br>7. 建议优先使用统一接口 `--speculative-method mtp --num-speculative-tokens`（语义等价，同样支持多值搜索）。本参数目前仍可单独兼容使用，后续版本将逐步弃用。 |
| --speculative-method | Model & Quantization Options | 可选 | 指定投机解码方法。<br>1. 类型：Str。<br>2. 取值：`mtp`、`dflash` 或 `dspark`。<br>3. 默认值：未指定（关闭）。<br>4. 新投机入口，不可与旧 MTP 入口 `--num-mtp-tokens` / `--mtp-acceptance-rates` 混用。<br>5. 选用 `mtp` 时必须同时配置 `--num-speculative-tokens`。是 `--num-speculative-tokens` / `--acceptance-length` 等从属参数的前置开关。 |
| --num-speculative-tokens | Model & Quantization Options | 可选 | 投机 token 数 / 深度 `n`（不含 anchor/bonus）。<br>1. 类型：List[Int]（`nargs="+"`，可多值搜索）。<br>2. 语义：`>= 1` 时内部 `block_size = n + 1`；**省略**时 dflash/dspark 使用 builtin / 外部 config；已设置 `--speculative-method` 时，任一候选为**显式** `0` 会解析失败（关闭请省略 `--speculative-method`）；对 `mtp` 时 `n` 即 MTP token 数，且必须显式配置。<br>3. 默认值：未指定。<br>4. 需要 `--speculative-method`。传入多个值时与 TP / EP / MOE-DP 组合搜索。 |
| --acceptance-length | Model & Quantization Options | 可选 | Decode 吞吐折算用接受长度。<br>1. 类型：Float。<br>2. 取值范围：非负；对所有方法统一 clamp 到 `n`（`= block_size - 1`）。<br>3. 默认值：`5.0`。<br>4. 需要 `--speculative-method`；不参与构图，仅影响 Decode 延迟折算。 |
| --dspark-markov-rank | Model & Quantization Options | 可选 | Markov embedding 维度。<br>1. 类型：Int。<br>2. 取值范围：非负整数；`0` 禁用 MarkovHead。<br>3. 默认值：`256`。<br>4. 需要 `--speculative-method dspark`。 |
| --dspark-markov-head | Model & Quantization Options | 可选 | Markov head 类型。<br>1. 类型：Str。<br>2. 参考值：`vanilla`、`gated`、`rnn`。<br>3. 默认值：`vanilla`。<br>4. 需要 `--speculative-method dspark`。 |
| --num-draft-layers | Model & Quantization Options | 可选 | 覆盖 draft `num_hidden_layers`。<br>1. 类型：Int。<br>2. 取值范围：非负整数；`0` 表示使用 config 默认。<br>3. 默认值：`0`。<br>4. 需要 `--speculative-method dflash` 或 `dspark`（不可与 `mtp` 同用）。 |
| --draft-model-config-path | Model & Quantization Options | 可选 | 外部 draft `config.json` 路径（或含该文件的目录）。<br>1. 类型：Str。<br>2. 默认值：`None`（使用 `tensor_cast/runtime_configs/draft_configs/dflash_draft_builtin.json`）。<br>3. 需要 `--speculative-method dflash` 或 `dspark`（不可与 `mtp` 同用）。<br>4. 字段说明见 [`tensor_cast/runtime_configs/draft_configs/README.md`](../../../tensor_cast/runtime_configs/draft_configs/README.md)。 |
| --dspark-adaptive-verification | Model & Quantization Options | 可选 | 开启离线 DSpark 自适应验证。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 需要 `--speculative-method dspark` 和 `--dspark-acceptance-rates`。 |
| --dspark-acceptance-rates | Model & Quantization Options | 条件必选 | 位置级条件接受概率列表。<br>1. 类型：List[Float]（`nargs="+"`）。<br>2. 取值范围：`[0, 1]` 内有限浮点数，数量须等于 `N`（例如 `0.9 0.8 0.1 0.1`）。<br>3. 默认值：`None`。<br>4. 开启自适应验证时必填；与显式 `--acceptance-length` 互斥。 |
| --dspark-adaptive-max-evaluations | Model & Quantization Options | 可选 | 每次决策评估的不同候选数上限，包含缓存命中。<br>1. 类型：Int。<br>2. 取值范围：≥ 4。<br>3. 默认值：`32`。<br>4. 仅在开启自适应验证时可显式指定。 |
| --quantize-linear-action | Model & Quantization Options | 可选 | 指定线性层量化方式。<br>1. 类型：Str。<br>2. 参考值：`DISABLED`、`W8A16_STATIC`、`W8A8_STATIC`、`W4A8_STATIC`、`W8A16_DYNAMIC`、`W8A8_DYNAMIC`、`W4A8_DYNAMIC`、`FP8`、`W4A4_MXFP`、`W4A8_MXFP`、`W8A8_MXFP`、`HIF8`。<br>3. 默认值：`W8A8_DYNAMIC`。<br>4. draft 自有 Linear 不量化。<br>5. 取值大小写及下划线/连字符写法均可，例如 `W8A8_DYNAMIC` 与 `w8a8-dynamic`、`DISABLED` 与 `disabled`。 |
| --quantize-non-expert-linear-action | Model & Quantization Options | 可选 | 为 attention 投影、dense MLP、shared experts 等非 expert 线性层指定独立量化方式。<br>1. 类型：Str。<br>2. 参考值：`DISABLED`、`W8A16_STATIC`、`W8A8_STATIC`、`W4A8_STATIC`、`W8A16_DYNAMIC`、`W8A8_DYNAMIC`、`W4A8_DYNAMIC`、`FP8`、`W4A4_MXFP`、`W4A8_MXFP`、`W8A8_MXFP`、`HIF8`。<br>3. 默认值：`DISABLED`。<br>4. 主要用于 DeepSeek V4 风格 MoE 模型；路由 MoE experts 仍使用 `--quantize-linear-action`。<br>5. 取值大小写及下划线/连字符写法均可，例如 `DISABLED` 与 `disabled`。 |
| --mxfp4-group-size | Model & Quantization Options | 可选 | 指定 mxfp4 量化的 group size。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`32`。 |
| --quantize-attention-action | Model & Quantization Options | 可选 | 指定 KV cache 量化方式。<br>1. 类型：Str。<br>2. 参考值：`DISABLED`、`INT8`、`FP8`、`HIF8`、`MXFP8`、`MXFP4`。<br>3. 默认值：`DISABLED`。<br>4. 取值大小写及下划线/连字符写法均可，例如 `DISABLED` 与 `disabled`、`INT8` 与 `int8`。 |
| --tp-sizes | Model & Quantization Options | 可选 | 启用 TP 搜索，并可显式指定 TP 取值范围。<br>1. 类型：List[Int]。<br>2. 取值范围：正整数列表。<br>3. 默认值：`None`；仅传入参数但不指定取值时，默认搜索不超过 `world_size` 的 2 的幂。 |
| --ep-sizes | Model & Quantization Options | 可选 | 启用 EP 搜索，并可显式指定 EP 取值范围。<br>1. 类型：List[Int]。<br>2. 取值范围：正整数列表。<br>3. 默认值：`None`；仅传入参数但不指定取值时，默认搜索不超过 `world_size` 的 2 的幂。 |
| --moe-dp-sizes | Model & Quantization Options | 可选 | 启用 MOE-DP 搜索，并可显式指定 MOE-DP 取值范围。<br>1. 类型：List[Int]。<br>2. 取值范围：正整数列表。<br>3. 默认值：`None`；仅传入参数但不指定取值时，默认搜索不超过 `world_size` 的 2 的幂。 |
| --pp-sizes | Model & Quantization Options | 可选 | 启用流水线并行（Pipeline Parallel，PP）搜索，并可显式指定 PP 取值范围。<br>1. 类型：List[Int]（`nargs="*"`）。<br>2. 取值范围：正整数列表，每个值需为正整数且不超过 `num_devices`，且不超过模型 `num_hidden_layers`。<br>3. 默认值：`None`；未指定时 PP 固定为 1（向后兼容，走原有 TP/EP/DCP 搜索路径）。仅传入参数但不指定取值时，默认搜索不超过 `num_devices` 的 2 的幂（`1, 2, 4, ...`）。<br>4. 指定后进入 PP-aware 搜索路径：按 stage-local 算术推导 `dp = num_devices // (tp * pp)`、`moe_tp = (num_devices // pp) // (ep * moe_dp)`，并使用前向阻塞式流水线调度器计算 PP>1 候选的 makespan、bubble ratio 与 schedule-aware 吞吐量。PP 与 DCP 可联合搜索（显式 `--dcp-sizes` 不会被丢弃）。<br>5. 暂不支持 PP>1 的场景：VL/多模态模型、变长输入分布（`length_distribution`）——命中时跳过候选并记录 warning。PP 与投机解码（`--speculative-method mtp/dflash/dspark`）可联合搜索，投机解码的 proposal/draft 计算在流水线最后一个 stage 上执行。 |
| --pp-layer-partitions | Model & Quantization Options | 可选 | 显式指定 PP 各 stage 的层划分。<br>1. 类型：Str（JSON list of lists）。<br>2. 格式：如 `'[[31,30],[16,15,15,15]]'`；每个内层 list 长度必须等于对应的 `pp_size`，所有内层 list 元素之和必须等于模型 `num_hidden_layers`（DeepSeek-V3.1 有 61 层，31+30=61，16+15+15+15=61）。内层 list 按长度自动匹配对应的 `pp_size`。<br>3. 默认值：`None`；未指定时使用均匀切分（余数放在前面的 stage，避免最后 stage 同时背 norm + lm_head）。<br>4. 仅 PP>1 时生效。 |
| --shared-expert-tp-size | Model & Quantization Options | 可选 | 沿 DP 轴切分共享专家。默认 1 时，设备内共享专家使用全局 TP。 并行度大于 1 时须整除 DP，且要求全局 TP、PP、PCP和 DCP 均为 1。 |
| --qkv-iproj-tp-size | Model & Quantization Options | 可选 | 沿 DP 轴切分 Kimi K3.1 和 GLM-5.3-Flash 的 KDA Q/K/V 与 beta 投影。默认 1 沿用原 TP 布局。 并行度大于 1 时须整除 DP，且要求全局 TP、PP、PCP和 DCP 均为 1。 |
| --gproj-tp-size | Model & Quantization Options | 可选 | 沿 DP 轴切分 Kimi K3.1 的 KDA 和 DSA 输出门投影。默认 1 沿用原 TP 布局。 并行度大于 1 时须整除 DP，且要求全局 TP、PP、PCP和 DCP 均为 1。 |
| --compilation-config | Model & Quantization Options | 可选 | 按需启用指定的编译特性。<br>1. 类型：List[Str]。<br>2. 取值范围：`enable_multistream`、`enable_sequence_parallel`、`enable_matmul_allreduce`、`enable_dispatch_ffn_combine`，可同时传入多个，以空格分隔，例如 `--compilation-config enable_sequence_parallel enable_dispatch_ffn_combine`。<br>3. 默认值：`None`，未指定时所有编译特性保持关闭。<br>4. 该参数自 PR #573 起统一替代原 `--enable_sequence_parallel` / `--enable_dispatch_ffn_combine` 等分散开关。<br>5. 取值大小写及下划线/连字符写法均可，例如 `enable_multistream` 与 `enable-multistream`。 |
| --word-embedding-tp | Model & Quantization Options | 可选 | 启用 word embedding 张量并行并指定并行模式。<br>1. 类型：Str。<br>2. 参考值：`col`、`row`。<br>3. 默认值：`None`，表示不启用 embedding TP。 |
| --enable-decode-kv-offload | KV Cache Offload Options | 可选 | 开启 Decode 稀疏 KV Cache 卸载建模。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 稀疏窗口 top-k 从模型 checkpoint config（`index_topk`，或 `topk_limit` + `index_n_heads`）解析，config 未声明时开启即拒绝；dense/GQA 模型（无 indexer cache）同样拒绝。 |
| --decode-offload-buffer-multiplier | KV Cache Offload Options | 可选 | 热 buffer 容量 = multiplier × top-k。<br>1. 类型：Float。<br>2. 取值范围：≥ 1（buffer 须容纳至少一个完整 top-k 窗口，正命中率才可部署）。<br>3. 默认值：`2.0`（上游实测 2×top-k 命中率 80–90%）。 |
| --decode-offload-hit-rate | KV Cache Offload Options | 可选 | 热 buffer 命中率，决定每步 miss 行回载量。<br>1. 类型：Float。<br>2. 取值范围：`[0, 1]`。<br>3. 默认值：`0.85`（保守下界）。<br>4. `hit_rate = 1` 时每步仍有新 KV 回写代价，卸载不免费。 |
| --enable-prefill-kv-offload | KV Cache Offload Options | 可选 | 开启 Prefill 层级 KV Cache 卸载建模（N 层共享 B 个物理 buffer）。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. B/I 使用代码级默认（`B=2`、`I=0`，见 `ModelRunner._PREFILL_OFFLOAD_*`）；与 PP>1 互斥。 |
| --host-memory-available-gb | KV Cache Offload Options | 可选 | offload KV 池的 host 内存预算（GB）。<br>1. 类型：Float。<br>2. 取值范围：≥ 0。<br>3. 默认值：`0`（不做容量检查）。<br>4. >0 时，卸载池超预算的候选折入 OOM 提前停止路径（搜索收缩并保留可行解），不产出不可部署结果。 |
| --performance-model | Performance Model Options | 可选 | 指定性能模型类型。<br>1. 类型：Str。<br>2. 参考值：`analytic`、`profiling`。<br>3. 默认值：`analytic`。<br>4. `profiling` 模式需配合 `--profiling-database-path` 使用。 |
| --profiling-database-path | Performance Model Options | 条件必选 | 指定 profiling 模式使用的实测算子 CSV 数据库目录。<br>1. 类型：Str。<br>2. 取值范围：数据库目录路径，例如 `tensor_cast/performance_model/profiling_database/data/ATLAS_800_A3_752T_128G_DIE/vllm_ascend/vllm0.18.0_torch2.9.0_cann8.5/`。<br>3. 默认值：`None`；使用 `--performance-model profiling` 时必填。 |
| --chrome-trace-file | Debug Options | 可选 | 生成 Chrome Trace 文件，用于可视化分析算子级性能。<br>1. 类型：Str。<br>2. 参考值：Trace 文件路径，例如 `trace.json`。<br>3. 默认值：`None`，表示不生成 Chrome Trace 文件。 |
| --ttft-limit | Service Options | 可选 | 指定 TTFT 约束，用于在约束内搜索最优吞吐。<br>1. 类型：Float。<br>2. 取值范围：正数，单位 ms。<br>3. 默认值：`None`，表示不限制 TTFT。<br>4. 兼容别名：`--ttft-limits`。 |
| --tpot-limit | Service Options | 可选 | 指定 TPOT 约束，用于在约束内搜索最优吞吐。<br>1. 类型：Float。<br>2. 取值范围：正数，单位 ms。<br>3. 默认值：`None`，表示不限制 TPOT。<br>4. 兼容别名：`--tpot-limits`。 |
| --target-qps | Service Options | 可选 | 指定目标请求 QPS（req/s）；设置后触发容量规划模式，在给定 SLO 下反推满足该 QPS 的最少卡数。<br>1. 类型：Float。<br>2. 取值范围：正数。<br>3. 默认值：`None`。<br>4. 与 `--num-devices` 的配合方式、以及 `--disagg` 下需恰好指定一个阶段 SLO 的约束，见 [2.5 容量规划场景](#25-容量规划场景)。 |
| --max-batched-tokens | Service Options | 可选 | 指定单个数据并行（DP）副本在一次 prefill 或混合 prefill/decode step 的最大 batched tokens。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`；自动模式先使用 `4 * input_length`，并在 Prefill OOM 时依次降级为 `2 * input_length`、`1 * input_length`。 |
| --max-concurrency | Service Options | 可选 | 限制每个优化器实例的并发请求总数。<br>1. 类型：Int。<br>2. 取值范围：大于等于 1 的整数。<br>3. 默认值：`None`，表示此选项不限制并发数。 |
| --batch-range | Service Options | 可选 | 指定 batch size 搜索范围。<br>1. 类型：List[Int]。<br>2. 格式：`[min max]` 或 `[max]`。<br>3. 默认值：`None`；未指定 `min` 时默认从 `1` 开始搜索，未指定 `max` 时此选项不设置上限；设置 `--max-concurrency` 时仍受其限制。 |
| --serving-cost | Service Options | 可选 | 指定服务成本，用于成本相关指标计算。<br>1. 类型：Float。<br>2. 取值范围：非负数。<br>3. 默认值：`0`。 |
| --disagg | Service Options | 可选 | 启用 PD 分离模式。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --jobs | Service Options | 可选 | 指定并行搜索任务数。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`8`。 |
| --max-search-combinations | Service Options | 可选 | 当 TP / EP / MOE-DP / MTP 搜索组合数超过该值时输出警告。<br>1. 类型：Int。<br>2. 取值范围：非负整数；设置为 `0` 表示关闭该警告。<br>3. 默认值：`100`。 |
| --concurrency-search-strategy | Service Options | 可选 | 指定并发度搜索策略。<br>1. 类型：Str。<br>2. 参考值：`exponential`、`linear_exponential`。<br>3. 默认值：`exponential`。<br>4. 取值大小写及下划线/连字符写法均可，例如 `linear_exponential` 与 `linear-exponential`。 |
| --image-batch-size | MultiModal Options | 可选 | 指定每个请求的图像数量。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`；未设置时复用 batch size。 |
| --image-height | MultiModal Options | 可选 | 指定输入图像高度。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。 |
| --image-width | MultiModal Options | 可选 | 指定输入图像宽度。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。 |
| --prefill-devices-per-instance | PD Ratio Optimization Options | 条件必选 | 指定每个 Prefill 实例的设备数，与 Decode 参数成对提供；仅在设置 `--target-qps` 时可同时省略以自动搜索。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：无。<br>4. 用于确定 Prefill 阶段的并行配置搜索空间。 |
| --decode-devices-per-instance | PD Ratio Optimization Options | 条件必选 | 指定每个 Decode 实例的设备数，与 Prefill 参数成对提供；仅在设置 `--target-qps` 时可同时省略以自动搜索。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：无。<br>4. 用于确定 Decode 阶段的并行配置搜索空间。 |
| --enable-optimize-prefill-decode-ratio | PD Ratio Optimization Options | 可选 | 启用 Prefill/Decode 实例配比优化模式。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 不能与 `--disagg` 同时使用。 |

### 搜索维度与范围

`throughput_optimizer` 根据提供的搜索参数决定搜索维度：

- `--tp-sizes`：启用 TP 搜索
- `--ep-sizes`：启用 EP 搜索
- `--moe-dp-sizes`：启用 MOE-DP 搜索
- `--pp-sizes`：启用流水线并行（PP）搜索；未指定时 PP 固定为 1（向后兼容）。PP>1 时按 stage-local 算术推导 DP/MoE-TP，并用前向阻塞式调度器评估 makespan/bubble/吞吐。PP 可与 DCP 联合搜索（显式 `--dcp-sizes` 不被丢弃）。可用 `--pp-layer-partitions` 指定显式层划分。

规则：

- 若未提供任何搜索参数，默认仅进行 TP 搜索，使用默认范围。
- 对于未参与搜索的维度，使用固定默认值：
  - `tp = num_devices`
  - `ep = num_devices`
  - `moe-dp = 1`
  - `pp = 1`
- 若提供搜索参数，需要显式给出取值。常用范围为：
  `powers of 2 up to world_size`
  （例如当 `num_devices=8` 时，可设置为 `[1, 2, 4, 8]`）。

示例：

```bash
# 仅搜索 TP（显式范围）
python -m cli.inference.throughput_optimizer Qwen/Qwen3-30B-A3B --device TEST_DEVICE --num-devices 8 --input-length 3500 --output-length 1500 --tpot-limit 50 --tp-sizes 1 2 4 8

# 搜索 TP/EP（MOE-DP 固定为 1）
python -m cli.inference.throughput_optimizer Qwen/Qwen3-30B-A3B --device TEST_DEVICE --num-devices 8 --input-length 3500 --output-length 1500 --tpot-limit 50 --tp-sizes 1 2 4 8 --ep-sizes 1 2 4 8

# 搜索 TP/EP/MOE-DP
python -m cli.inference.throughput_optimizer Qwen/Qwen3-30B-A3B --device TEST_DEVICE --num-devices 8 --input-length 3500 --output-length 1500 --tpot-limit 50 --tp-sizes 1 2 4 8 --ep-sizes 1 2 4 8 --moe-dp-sizes 1 2 4 8

# 仅搜索 EP（显式范围）
python -m cli.inference.throughput_optimizer Qwen/Qwen3-30B-A3B --device TEST_DEVICE --num-devices 8 --input-length 3500 --output-length 1500 --tpot-limit 50 --ep-sizes 1 2 4 8
```

### 性能模型选择

`throughput_optimizer` 默认使用解析（Roofline）模型估算算子延迟。通过 `--performance-model` 可切换为基于实测算子 CSV 数据的 profiling 模型：

- `--performance-model analytic`（默认）：纯解析 Roofline 模型，无需额外数据。
- `--performance-model profiling`：使用实测算子数据建模，**必须同时指定 `--profiling-database-path <目录>`**，否则启动时报错。当某算子 shape 在 CSV 中缺失时，先尝试插值，仍无法命中时回退到解析模型。

示例：

```bash
python -m cli.inference.throughput_optimizer Qwen/Qwen3-30B-A3B --device ATLAS_800_A3_752T_128G_DIE --num-devices 8 --input-length 3500 --output-length 1500 --tpot-limit 50 \
    --performance-model profiling \
    --profiling-database-path tensor_cast/performance_model/profiling_database/data/ATLAS_800_A3_752T_128G_DIE/vllm_ascend/vllm0.18.0_torch2.9.0_cann8.5/
```

## 5 补充说明

### 5.1 PD 混部下性能指标的计算方法

- TTFT：

  当 `effective_input_length <= max_batched_tokens` 时，保留原有完整 Prefill 公式。
  平均值为 `ttft = sum_for_ttft / concurrency`。对于 sum_for_ttft，假设 Prefill
  阶段并发为所有 DP 副本的总 token 预算除以有效输入长度。
  因此 `prefill_concurrency = (max_batched_tokens * dp_size) // effective_input_length`。这里的
  `prefill_concurrency` 表示单个 Prefill 调度步骤可同时处理的请求数，而非整个工作负载的 batch
  大小。请求按该并发度分步处理，`calc_nums_for_ttft` 为所需的 Prefill 调度步骤数。总 ttft 时间计算如下：

  `sum_for_ttft = (prefill_latency * prefill_concurrency) * (1 + calc_nums_for_ttft) * calc_nums_for_ttft / 2`

  例如，若有 3 个 DP 副本和 36 个请求，max_batched_tokens 为 8192，input_length 为 2048，
  则 prefill_concurrency 为 12，36 个请求需要 3 个 Prefill 调度步骤完成。前 12 个请求的 TTFT
  为 1 个 prefill_latency，第二批为 2 个 prefill_latency，第三批为 3 个 prefill_latency。因此

  `sum_for_ttft = (prefill_latency * 12) * (1 + 3) * 3 / 2 = prefill_latency * 72`

  `ttft = sum_for_ttft / 36 = 2 * prefill_latency`

  当 `effective_input_length > max_batched_tokens` 时，优化器会自动将 Prefill
  拆分为多个分块（chunk）。当前版本使用固定的 decode-first 混合调度器，并保留 15% 的 token
  预算余量；暂不暴露调度器选择的 CLI 参数。

- TPOT：

  TPOT 计算不考虑 bubble 时间。

  `tpot = (ttft + decode_latency * output_length) / output_length`

  启用 `--speculative-method` 时，Decode 延迟按 `--acceptance-length`（已按方法 clamp 到 `n = block_size - 1`）折算后再参与 TPOT 计算；Prefill 延迟不受 acceptance 折算影响。

- 输出吞吐量：
  `output_throughput = 1000 * (output_length * concurrency) / (ttft + tpot * output_length)`

### 5.2 PD 配比模式下性能指标的计算方法

PD 配比模式使用 QPS（Queries Per Second，每秒查询数）作为匹配 Prefill 与 Decode 能力的主要指标：

- **Prefill QPS（P QPS）**：

  P QPS 表示单个 Prefill 实例的请求处理能力。

  PP=1：`P QPS = p_concurrency / ttft_p * 1000` (req/s)

  PP>1：`P QPS = token/s / input_length` （req/s，稳态完整 prompt 口径）

  其中：
  - `p_concurrency`：Prefill 阶段的总并发数；PD 配比模式按 `batch_size × DP` 计算
  - `prefill_phase_makespan_ms`：全部请求完成 Prefill 的总时长，用作 PP=1 的 token 吞吐分母和 PP>1 稳态吞吐不可用时的兜底
  - PP>1（流水线并行）行：吞吐列按稳态波次间隔计算，P QPS 相应取 `token/s / input_length`（完整 prompt token 口径，与吞吐分子一致；prefix cache 命中时吞吐分子仍计完整输入，分母不得用 cache-miss 长度 `effective_input_length`）

  PP=1 的 P QPS 使用各波次累计完成时间按请求数加权得到的平均 `ttft`。Prefill 输入吞吐使用全部波次完成所需的总时长。PP>1 的 P QPS 仍按稳态吞吐计算。

- **Decode QPS（D QPS）**：

  D QPS 表示单个 Decode 实例的请求处理能力。

  `D QPS = d_concurrency / (tpot * max(output_length - 1, 1)) * 1000` (req/s)

  其中：
  - `d_concurrency`：Decode 阶段的总并发数；PD 配比模式按 `batch_size × DP` 计算
  - `tpot`：每输出 token 时间，单位为毫秒
  - `max(output_length - 1, 1)`：首 token 之后的 Decode 步数，计算时至少取 `1`

- **PD 配比**：

  PD 配比表示当前搜索范围内用于平衡 Prefill 与 Decode 单实例处理能力的比例。

  `PD 配比 = D QPS / P QPS`

  含义：
  - PD 配比 = 1.0：一个 Prefill 实例可支撑一个 Decode 实例
  - PD 配比 = 2.0：每个 Decode 实例约需要两个 Prefill 实例
  - PD 配比 = 0.5：一个 Prefill 实例约可支撑两个 Decode 实例

- **实例分布**：

  当 `--num-devices` 至少可容纳一个 Prefill 实例和一个 Decode 实例时，工具在设备预算内分配整数实例数：

  1. 枚举设备预算可容纳的正整数 Decode 实例数。
  2. 对每个 Decode 实例数，将剩余设备分配给尽可能多的完整 Prefill 实例，保留两个阶段均至少有一个实例的组合。
  3. 选择分配后 `Balanced QPS` 最高的组合；吞吐相同时优先使用更多设备，再选择更接近理论 PD 配比的组合。

  分配后的集群吞吐量按以下公式计算：

  `Allocated P QPS = P 实例数 * P QPS`

  `Allocated D QPS = D 实例数 * D QPS`

  `Balanced QPS = min(Allocated P QPS, Allocated D QPS)`

  设备预算可部署时，候选方案按分配后的 `Balanced QPS` 排序；否则，汇总保留单实例处理能力和理论配比，按 `Balanced QPS = min(P QPS, D QPS)` 排序，不输出实例分配结果。

### 5.3 容量规划下最少卡数的计算方法

容量规划复用 optimizer 的寻优结果：先在候选卡数上运行 optimizer，得到每实例的请求 QPS，再线性推算满足目标 QPS 所需的最少卡数。

- **聚合 / PD 分离模式**：

  先求每实例请求 QPS，再按实例数放大：

  - 每实例请求 QPS：
    - 聚合：`per_replica_qps = token/s ÷ output_length ÷ dp_size`
    - PD 分离 Prefill：PP=1 使用 `per_replica_qps = concurrency ÷ ttft × 1000`；PP>1 使用稳态口径 `token/s ÷ input_length`（完整 prompt token 口径，与吞吐分子一致）
    - PD 分离 Decode：`per_replica_qps = concurrency ÷ (tpot × output_length) × 1000`
  - 所需实例数：`replicas_needed = ceil(target_qps ÷ per_replica_qps)`
  - 总卡数：`total_gpus = replicas_needed × per_replica_gpus`
  - 单卡 QPS：`per_die_qps = per_replica_qps ÷ per_replica_gpus`

  其中 `per_replica_gpus` 为每个实例占用的卡数（聚合/分离模式下通常为 `num_devices ÷ dp_size`）。当 EP 跨越多个 DP 副本（`num_devices ÷ dp_size < ep_size ≤ num_devices`）时，以整个实例作为复制单元，此时 `per_replica_gpus = num_devices`，且 `per_replica_qps` 不再除以 `dp_size`。

- **PD 配比模式**：P、D 两侧独立扩缩，实际达到的 QPS 取两侧较小值：

  - `p_inst = ceil(target_qps ÷ p_qps)`，`d_inst = ceil(target_qps ÷ d_qps)`
  - `total_gpus = p_inst × p_dev + d_inst × d_dev`
  - `achieved_qps = min(p_inst × p_qps, d_inst × d_qps)`

- **排序规则**：按 `total_gpus` 升序排序，同卡数时按 `per_die_qps` 降序，取第一条作为最少卡数方案；推算对比表按同样顺序展示全部候选。

> 推算过程保留完整精度，仅在输出渲染时格式化为两位小数。若在推算前就把每实例 QPS 舍入到两位小数，`achieved_qps` 的误差会随实例数放大（例如每实例 0.014 req/s、目标 1 req/s 时需要 72 个实例，正确结果为 1.008 req/s，舍入后会误报为 0.72 req/s）。
