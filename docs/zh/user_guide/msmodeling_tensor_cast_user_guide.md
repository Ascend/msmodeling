# 模型推理性能仿真使用指南

完整模型列表与特性明细请参见《[模型支持与特性支持矩阵](./support_matrix/support_matrix_user_guide.md)》。

## 阅读路径

| 目标 | 推荐章节 |
| --- | --- |
| 1. 快速跑通 LLM 文本生成仿真 | [2.1 快速入门：文本生成](#21-快速入门文本生成) |
| 2. 理解输出中的耗时、调用次数和显存指标 | [2.2 结果（文本生成）](#22-结果文本生成) |
| 3. 运行视频生成模型仿真 | [2.3 快速入门：视频生成](#23-快速入门视频生成) |
| 4. 运行图像生成模型仿真 | [2.5 快速入门：图像生成](#25-快速入门图像生成) |
| 5. 查看或自定义硬件设备画像 | [3 支持的设备与自定义设备](#3-支持的设备与自定义设备) |
| 6. 导出 Excel 并调整 Roofline 算子利用率 | [导出和覆盖 Roofline 算子利用率](#导出和覆盖-roofline-算子利用率) |

## 1 简介

TensorCast 是一个面向 PyTorch 程序的性能仿真与分析框架。它使开发者和研究人员能够在无需访问物理机器的情况下，预测其神经网络模型在特定硬件配置上的性能表现。

从本质上讲，TensorCast 充当“虚拟机”或运行时仿真器。它不会在实际加速器上执行计算，而是拦截 PyTorch 程序的计算图，并在用户定义的 MachineConfig 上仿真其执行过程。该配置指定了目标硬件的特性，例如理论算力（TFLOPS）、内存带宽、缓存层次结构以及互连速度。为了准确估算模型在给定硬件上的最优性能，TensorCast 提供了模型优化流水线，包括自动模型分片、量化以及 FX 图优化，在开展分析前将源程序转换为最优形式。

通过在“虚拟”硬件上运行模型，TensorCast 提供详细的性能洞察，包括：

- 开箱即用的 Hugging Face transformer 模型支持。
- 通过简单配置支持多种硬件加速器设备。
- 算子级执行时间：使用可扩展模型进行估算，例如解析 Roofline 模型、经验数据或基于机器学习的预测器。
- 内存占用：跟踪总内存分配量和峰值内存分配量。
- 计算特征：分析每个算子的 FLOPs（浮点运算次数）和内存访问量。
- 高级调度仿真：建模复杂执行模式，例如跨多个 stream 的并发计算。

最终输出包括全面的汇总表和详细的 Chrome Trace 文件，便于深入可视化并识别性能瓶颈。

首次使用前，请参见《[快速上手：环境搭建与第一次仿真](../install_guide/msmodeling_install_guide.md)》完成环境搭建并运行一次 LLM 推理仿真。

## 2 概览

### 2.1 快速入门：文本生成

**功能说明：** 仿真一批 query 的 LLM 推理性能。

#### Prefill 场景

要在 TEST_DEVICE 上对 Qwen3-32B 运行 prefill，两个请求各 3500 token 输入长度，可运行以下命令：

```bash
python -m cli.inference.text_generate Qwen/Qwen3-32B --num-queries 2 --query-length 3500 --context-length 3500 --device TEST_DEVICE --compile
```

也可显式添加 `--prefill` 标志（与上条命令等价，便于读者一眼识别 phase）：

```bash
python -m cli.inference.text_generate Qwen/Qwen3-32B --prefill --num-queries 2 --query-length 3500 --context-length 3500 --device TEST_DEVICE --compile
```

Prefill 模式下不添加 `--decode`（或显式指定 `--prefill`）；`--query-length` 表示新输入长度，`--context-length` 表示每个请求的 context 长度。`--prefill` 与 `--decode` 互斥，同时传入会报错；两者都未传入时默认按 prefill 处理（向后兼容）。

也可使用多种量化方案对线性层进行量化，例如 W8A8 动态量化，并以 4500 token 的 context 作为前缀：

```bash
python -m cli.inference.text_generate Qwen/Qwen3-32B --num-queries 2 --query-length 3500 --context-length 4500 --device TEST_DEVICE --quantize-linear-action W8A8_DYNAMIC --compile
```

#### Decode 场景

Decode 场景的运行方式类似，仅需调整输入长度 `--query-length` 和请求的 context 长度 `--context-length`。未启用 MTP 时，`--query-length` 通常为 `1`；启用 MTP 时，`--query-length` 应设置为 `1 + N`（`N` 为 MTP token 数）。推荐使用统一接口 `--speculative-method mtp --num-speculative-tokens N`；原有 `--num-mtp-tokens` 目前仍可兼容使用。此时 Decode 下 `--query-length` 同样应对齐为 `N + 1`（CLI 可自动对齐）。

```bash
python -m cli.inference.text_generate Qwen/Qwen3-32B --num-queries 10 --query-length 1 --context-length 4500 --decode --device TEST_DEVICE --quantize-linear-action W8A8_STATIC --compile
```

MoE 模型可使用 `--quantize-non-expert-linear-action` 为 attention 投影、dense MLP 和 shared experts 指定独立量化方式；routing experts 仍使用 `--quantize-linear-action`。

#### 生成离线 HTML 报告

从仓库根目录运行下列示例，分别生成整网时延和固定策略报告。报告内嵌数据，可直接用浏览器打开，不启动服务或另存同名 JSON。跨设备搜索参见[多设备吞吐对比](msmodeling_throughput_optimizer_user_guide.md#多设备-html-散点图)。

```bash
msmodeling inference text-generate tests/assets/model_config/qwen3_dense_0_6b --num-queries 1 2 4 8 --query-length 1 --context-length 4096 --decode --device TEST_DEVICE --dump-op-bound-results --html-file decode.html
msmodeling inference text-generate tests/assets/model_config/qwen3_dense_0_6b --num-queries 1 2 4 8 --query-length 1024 --strategy "tp=1;tp=2" --device TEST_DEVICE --html-file strategies.html
```

- `--html-file [FILE]` 支持相对或绝对路径。仅传选项时在当前目录生成 `模型-阶段-batch-latency-时间戳.html`（策略报告使用 `strategy-latency`），时间戳格式为 `YYYYMMDD-HHMMSS`。并发重名时自动追加 `-1`、`-2` 等序号，默认打印完整路径。显式指定的同名文件会被覆盖。
- `--num-queries 1 2 4 8` 表示分别模拟 1、2、4、8 个并发请求。传入多个值时必须指定 `--html-file`。普通单批次可省略该选项。多策略模式省略整个选项时写入 `latency-trend.html`。
- 同一轮扫描中，重复批次的 Trace、算子效率工作簿和实测指标按出现次数编号，例如 `ops.batch1.xlsx`、`ops.batch1-2.xlsx`。普通报告和固定策略报告的 `--quantize-linear-action` 均默认为 `W8A8_DYNAMIC`。
- 点击整网时延图查看瓶颈与剩余显存。取消“只看最优点”可显示全部有效点。关键算子按输入形状分组，跨流水级汇总调用次数并展示单次平均耗时。

##### 对比指定的并行策略

- 用英文分号分隔策略，逗号分隔同一策略的参数。请用引号包住整组策略，如 `--strategy "tp=1;tp=2,ep=2"`。也可以重复传入 `--strategy`，两种写法可混用。空策略、重名或非法并行配置会在仿真前报错。总卡数为 TP × PP × DP，EP 必须整除每个流水级的卡数（总卡数 ÷ PP）。例如 TP4、PP4、DP1 可用 EP4，不能用 EP16。全局批次不能被 DP 整除时，仅标记该采样点。策略中的 DCP 表示解码上下文并行，默认值 1 表示关闭。DCP 复用 TP 设备，其值必须能整除 TP。
- 每次选择一种设备型号和一个阶段。上例默认跑 Prefill，展示首 Token 时延（TTFT）。显式传 `--prefill` 效果相同。改为 `--decode --query-length 1 --context-length 1024` 可查看生成间隔（ITL），请另存为 `decode-strategies.html`。 `--query-length` 必填，表示本次新增 Token 数。`--context-length` 表示已有上下文，默认 0。两阶段均可同时指定这两个长度。`--prefill` 与 `--decode` 互斥。MTP 解码按推测 Token 数加 1 对齐单步长度。
- 点击策略筛选图表与明细。SLA 输入框用于标记超时区域，TTFT 用 ms，ITL 用 ms/token。清空或刷新可取消标注，不影响仿真。
- Decode 单卡输出吞吐为 `1000 × 全局批次 ÷ ITL（ms）÷ 卡数`。策略报告的 ITL 已考虑 MTP 平均产出。整网报告在多 Token 步缺少平均产出时只展示步速。
- Prefill 单卡输入吞吐为 `全局批次 × 输入长度 ÷ 执行秒数 ÷ 卡数`，策略报告使用模型侧 TTFT。吞吐估算不含服务排队开销。选择每美元 Token 数时，在页面输入每卡每小时的美元成本。

#### 使用 JSON 配置逐权重量化

将要单独配置的线性层权重写入 `quant.json`。键使用以 `.weight` 结尾的完整权重名，值使用大写量化名称。`FLOAT` 表示保留浮点精度，未列出的权重沿用命令行默认配置。以下是 DeepSeek 示例：

```json
{
  "layers.10.attn.wq_a.weight": "FP8",
  "layers.10.ffn.experts.99.w3.weight": "W4A8_DYNAMIC",
  "layers.30.ffn.experts.99.w2.weight": "FLOAT"
}
```

运行时通过 `--quantize-config` 指定文件路径：

```bash
python -m cli.inference.text_generate deepseek-ai/DeepSeek-V4.1-Flash --device TEST_DEVICE --num-queries 1 --query-length 128 --quantize-linear-action W8A8_DYNAMIC --quantize-config quant.json --compile
```

已有带 `model_quant_type` 的完整量化描述文件时，可直接传入该文件。文本权重名可以带 `model` 或 `language_model` 前缀。描述文件中的 `W4A4_MXFP4` 和 `W8A8_MXFP8` 分别按 `W4A4_MXFP` 和 `W8A8_MXFP` 处理。使用 JSON 覆盖时，设置 `--pp-size 1`（默认值）。如需应用 MTP 权重，在支持 MTP 的模型上添加 `--speculative-method mtp --num-speculative-tokens 1`。

**输出：** 性能汇总表；若设置了 `--chrome-trace-file`，还可选输出 Chrome trace 文件。

#### 投机解码（DFlash / DSpark）

TensorCast 支持通过 `--speculative-method {dflash,dspark}` 启用 DFlash 或 DSpark 草稿投机解码仿真，与 MTP（`--num-mtp-tokens`）互斥。启用后每次前向包含 target 完整前向与 draft block 前向；draft 线性层不参与 `--quantize-linear-action` 量化。

> 补充：MTP 建议优先使用统一接口 `--speculative-method mtp --num-speculative-tokens N`（与原有 `--num-mtp-tokens` 语义等价）。旧入口 `--num-mtp-tokens` 与新入口 `--speculative-method` / `--num-speculative-tokens` 不可混用；选用 `mtp` 时必须同时配置 `--num-speculative-tokens`。原有 `--num-mtp-tokens` 目前仍可单独兼容使用，后续版本将逐步弃用。新入口 `--speculative-method` 取值为 `{mtp,dflash,dspark}`。

**仅限 Python 的 `MtpConfig`：** `num_mtp_layers` 指物理层数。逻辑步数 N（`num_speculative_tokens`）默认等于物理层数。N 大于 0 时至少需要一层，步数超过层数时按顺序循环使用。显式设置 N 为 0 时，每个请求只返回一个目标 token，不生成草稿。这不改变 CLI 中 `--num-mtp-tokens 0` 关闭 MTP 的行为。

N 大于 0 时，完整验证窗口为每个 Decode 请求的最后 N+1 行。纯 Decode 批次中任一请求不足 N+1 行时，整批按普通方式采样。混合批次中每个 Prefill 请求取末行，每个 Decode 请求必须有完整窗口。

**示例（Decode、DFlash）：**

```bash
python -m cli.inference.text_generate Qwen/Qwen3-32B \
  --num-queries 8 \
  --query-length 8 \
  --context-length 4500 \
  --decode \
  --device TEST_DEVICE \
  --speculative-method dflash \
  --num-speculative-tokens 7 \
  --num-draft-layers 6 \
  --compile
```

说明：

- 必须显式传入 `--speculative-method`；仅设置 `--num-speculative-tokens` 等从属参数不会启用。
- `--query-length` 应不小于 draft block 长度（`block_size = --num-speculative-tokens + 1`；未指定时使用内置默认值）。已设置 `--speculative-method` 时，显式 `--num-speculative-tokens 0` 会解析失败；关闭投机请省略 `--speculative-method`。省略 `--num-speculative-tokens` 时 `dflash`/`dspark` 仍走 builtin `block_size`。
- `--num-draft-layers` / `--draft-model-config-path` 仅适用于 dflash / dspark，不可与 `--speculative-method mtp` 同用。
- 选用 `dspark` 时，`--dspark-markov-rank` / `--dspark-markov-head` 为可选（默认 `256` / `vanilla`）。
- `--acceptance-length` 仅用于 `throughput_optimizer` 的 Decode 吞吐折算，`text_generate` 不支持该参数。
- 默认 draft 配置见 `tensor_cast/runtime_configs/draft_configs/dflash_draft_builtin.json`；字段说明与自定义方法见 [`tensor_cast/runtime_configs/draft_configs/README.md`](../../../tensor_cast/runtime_configs/draft_configs/README.md)。

**输出：** 性能汇总表；若设置了 `--chrome-trace-file`，还可选输出 Chrome trace 文件。

### 2.2 结果（文本生成）

示例输出（已截断）：

```text
Model compilation and execution time: 0.192 s
----------------------------------------------  --------------  ------------  ----------
                     Name                       analytic total  analytic avg  # of Calls
----------------------------------------------  --------------  ------------  ----------
tensor_cast.static_quant_linear.default              884.004ms       1.973ms         448
tensor_cast.attention.default                        259.855ms       4.060ms          64
aten.mul.Tensor                                      198.215ms     237.668us         834
aten._to_copy.default                                100.528ms     195.580us         514
tensor_cast.dynamic_quantize_symmetric.default        76.519ms     170.802us         448
...
Total time for analytic: 1.744s
[analytic] Execution time: 1.744174 s
[analytic] TPS/Device: 4013 token/s
Total device memory: 64.000 GB
  Model weight size: 31.981 GB
  KV cache: 1.719 GB
  Model activation size: 0.601 GB
  Reserved memory: 0.000 GB
  Memory available: 29.699 GB
```

说明：`Model compilation and execution time` 是仿真器在宿主机上的运行时间，而非模型在硬件上的真实编译或执行时间。

指标说明：

- `analytic total`：算子估算总耗时。
- `analytic avg`：算子每次调用的平均耗时。
- `# of Calls`：算子被调用的次数。
- `Total time for analytic`：解析算子耗时的总和。
- `TPS/Device`：每设备每秒 token 数。
- `Total device memory` 及其细分项：权重、KV cache 和 activation 的估算显存占用。

### 2.3 快速入门：视频生成

**功能说明：** 仿真视频生成模型的 diffusion transformer 前向传播。以下示例使用 Wan2.2 Diffusers 远程模型 ID；首次运行时会按配置拉取所需模型配置文件。

**命令：**

```bash
python -m cli.inference.video_generate Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --device ATLAS_800_A2_280T_32G_PCIE \
  --batch-size 1 \
  --seq-len 128 \
  --height 720 \
  --width 1280 \
  --frame-num 81 \
  --sample-step 50 \
  --dtype float16 \
  --quantize-linear-action W8A8_DYNAMIC
```

如需使用block sparse attention（BSA）后端，可在上面的 dense 示例基础上增加 BSA 专用选项：

```bash
python -m cli.inference.video_generate Wan-AI/Wan2.2-T2V-A14B-Diffusers \
  --device ATLAS_800_A2_280T_32G_PCIE \
  --batch-size 1 \
  --seq-len 128 \
  --attention-backend block_sparse_attention \
  --attention-block-size 128 \
  --attention-sparsity 0.5
```

**关键参数：** model_id、--device、--batch-size、--seq-len、--height、--width、--frame-num、--sample-step、--dtype、--quantize-linear-action、--chrome-trace-file、--attention-backend、--attention-block-size、--attention-sparsity

**输出：** 性能汇总表；若设置了 `--chrome-trace-file`，还可选输出 Chrome trace 文件。

### 2.4 结果（视频生成）

示例输出（已截断，实际数值会随设备配置、模型配置和输入尺寸变化）：

```text
Model compilation and execution time: 96.06264850008301s
----------------------------------------------  --------------  ------------  ----------
                     Name                       analytic total  analytic avg  # of Calls
----------------------------------------------  --------------  ------------  ----------
tensor_cast.attention.default                        1363.587s     340.897ms        4000
tensor_cast.static_quant_linear.default               231.521s      11.576ms       20000
aten._to_copy.default                                 150.176s       3.398ms       44200
aten.mul.Tensor                                       138.593s       3.448ms       40200
aten.add.Tensor                                        76.611s       3.802ms       20150
tensor_cast.dynamic_quantize_symmetric.default         42.740s       2.137ms       20000
aten.native_layer_norm.default                         35.517s       5.871ms        6050
aten.pow.Tensor_Scalar                                 35.240s       4.405ms        8000
aten.mean.dim                                          17.631s       2.204ms        8000
aten.copy_.default                                     17.618s       2.202ms        8000
aten.gelu.default                                      15.846s       7.730ms        2050
...
Total time for analytic: 2145.882s
```

说明：`Model compilation and execution time` 是仿真器在宿主机上的运行时间，而非模型在硬件上的真实编译或执行时间。

指标说明：

- `analytic total`：算子估算总耗时。
- `analytic avg`：算子每次调用的平均耗时。
- `# of Calls`：算子被调用的次数。
- `Total time for analytic`：解析算子耗时的总和。

### 2.5 快速入门：图像生成

**功能说明：** 仿真图像生成模型的 diffusion transformer 去噪工作负载。首版只模拟 Transformer 去噪阶段的 workload，不执行 prompt 编码、VAE、scheduler 或真实图片生成。以下示例使用 FLUX.1-dev 远程模型 ID；首次运行时会按配置拉取所需模型配置文件。

**命令：**

```bash
python -m cli.inference.image_generate black-forest-labs/FLUX.1-dev \
  --device ATLAS_800_A2_280T_32G_PCIE \
  --batch-size 1 \
  --output-image-size 512 512 \
  --text-seq-len 512 \
  --sample-step 50 \
  --dtype float16 \
  --quantize-linear-action W8A8_DYNAMIC
```

**关键参数：** model_id / --model-id、--device、--batch-size、--output-image-size、--text-seq-len、--source-image-size、--sample-step、--use-cfg、--num-devices、--ulysses-size、--cfg-parallel、--dit-cache、--chrome-trace-file

**输出：** `Runtime execution time`，随后输出性能汇总表；若设置了 `--chrome-trace-file`，最后导出 Chrome trace 文件并打印其路径。

### 2.6 结果（图像生成）

`image_generate` 报告 Transformer 去噪阶段的 critical path 与逻辑测量工作量，依次输出 `Runtime execution time`、性能汇总表；若设置了 `--chrome-trace-file`，随后导出 Chrome trace 并打印其路径。

- `Runtime execution time`：仿真器在宿主机上的运行时间，而非模型在硬件上的真实编译或执行时间。
- `analytic total`：算子估算总耗时。
- `analytic avg`：算子每次调用的平均耗时。
- `# of Calls`：算子被调用的次数。
- `Total time for analytic`：解析算子耗时的总和。

具体数值会随设备配置、模型配置和输入尺寸变化。

## 3 支持的设备与自定义设备

我们为以下设备配置提供内置支持（定义于 `tensor_cast/device.py`）：

- `TEST_DEVICE`
- `ATLAS_800_A2_376T_64G`
- `ATLAS_800_A2_313T_64G`
- `ATLAS_800_A2_280T_64G`
- `ATLAS_800_A2_280T_64G_PCIE`
- `ATLAS_800_A2_280T_32G_PCIE`
- `ATLAS_800_A3_752T_128G_DIE`
- `ATLAS_800_A3_560T_128G_DIE`
- `ATLAS_800_A3_560T_128G_DIE_ROCE`
- `ATLAS_350_425T_112G`
- `ATLAS_350_425T_84G`
- `ATLAS_850_486T_112G`
- `ATLAS_850_486T_128G`
- `ATLAS_850E_486T_96G`
- `ATLAS_850E_425T_96G`
- `ATLAS_850_486T_112G_ROCE`
- `ATLAS_850_486T_128G_ROCE`
- `ATLAS_850E_486T_96G_ROCE`
- `ATLAS_850E_425T_96G_ROCE`
- `ATLAS_850_486T_112G_FM16`
- `ATLAS_850_486T_128G_FM16`
- `ATLAS_850E_486T_96G_FM16`
- `ATLAS_850E_425T_96G_FM16`
- `ATLAS_950_486T_128G`
- `ATLAS_950_486T_96G`
- `ATLAS_950_486T_144G`

### 3.1 自定义设备类型

对于其他硬件，可在 `tensor_cast/device_profiles` 下以 Python 文件形式定义自定义设备配置。TensorCast 会自动加载，之后即可在 CLI 中引用该配置名称。自定义设备指南：[device_profiles/README.md](../../../tensor_cast/device_profiles/README.md)

## 4 详细用法

推荐使用本地安全模式：先下载并审核模型仓库，然后将 `model_id` 填为完整本地绝对路径，例如`/data/models/Qwen3-32B`。本地路径加载会在运行前校验路径属主、软链接和权限；不建议使用软链接目录、共享可写目录或未审核来源中的模型文件。

工具仍支持直接传入 Hugging Face 或 ModelScope 的 model ID，例如 `Qwen/Qwen3-32B`，并可通过`--remote-source` 选择来源。该 model ID 模式可能在 `trust_remote_code=True` fallback 时执行远端Python 代码，msmodeling 不对远端代码安全性作保证；运行时会打印 `trust_remote_code` 风险提示。

### 4.1 文本生成

我们提供 `text_generate.py` 命令行接口来仿真文本生成，支持纯文本输入和 VL 图文输入。该脚本支持对一批具有相同输入长度、可选相同 context 长度的 query 进行仿真。默认提供算子性能分解的表格汇总。也可选择导出 Chrome trace。

其一般用法如下：

```text
usage: text_generate.py [-h]
                        [--device <NAME>]
                        [--num-devices NUM_DEVICES] [--reserved-memory-gb RESERVED_MEMORY_GB]
                        [--log-level {debug,info,warning,error,critical}] --num-queries NUM_QUERIES [NUM_QUERIES ...]
                        --query-length QUERY_LENGTH [--context-length CONTEXT_LENGTH] [--prefill] [--decode]
                        [--prefix-cache-hit-rate PREFIX_CACHE_HIT_RATE] [--num-mtp-tokens NUM_MTP_TOKENS]
                        [--no-repetition] [--compile] [--compile-allow-graph-break]
                        [--speculative-method {mtp,dflash,dspark}] [--num-speculative-tokens NUM_SPECULATIVE_TOKENS]
                        [--dspark-markov-rank DSPARK_MARKOV_RANK]
                        [--dspark-markov-head {vanilla,gated,rnn}]
                        [--num-draft-layers NUM_DRAFT_LAYERS]
                        [--draft-model-config-path DRAFT_MODEL_CONFIG_PATH]
                        [--compilation-config [{enable_multistream,enable_sequence_parallel,enable_matmul_allreduce,enable_dispatch_ffn_combine,enable_mlapo,multistream_overlap_shared_expert} ...]]
                        [--quantize-linear-action {DISABLED,W8A16_STATIC,W8A8_STATIC,W4A8_STATIC,W8A16_DYNAMIC,W8A8_DYNAMIC,W4A8_DYNAMIC,FP8,W4A4_MXFP,W4A8_MXFP,W8A8_MXFP,HIF8}]
                        [--quantize-non-expert-linear-action {DISABLED,W8A16_STATIC,W8A8_STATIC,W4A8_STATIC,W8A16_DYNAMIC,W8A8_DYNAMIC,W4A8_DYNAMIC,FP8,W4A4_MXFP,W4A8_MXFP,W8A8_MXFP,HIF8}]
                        [--quantize-lmhead] [--mxfp4-group-size mxfp4_GROUP_SIZE]
                        [--quantize-config PATH]
                        [--quantize-attention-action {DISABLED,INT8,FP8,HIF8,MXFP8,MXFP4}] [--graph-log-path GRAPH_LOG_DIR]
                        [--dump-input-shapes] [--dump-op-bound-results] [--chrome-trace-file CHROME_TRACE]
                        [--html-file FILE]
                        [--num-hidden-layers-override NUM_HIDDEN_LAYERS_OVERRIDE]
                        [--op-efficiency-profile <FILE>] [--export-op-efficiency <FILE>] [--op-efficiency-match {invocation,operator}] [--tp-size TP_SIZE]
                        [--dp-size DP_SIZE] [--ep-size EP_SIZE] [--o-proj-tp-size O_PROJ_TP_SIZE]
                        [--o-proj-dp-size O_PROJ_DP_SIZE] [--mlp-tp-size MLP_TP_SIZE] [--mlp-dp-size MLP_DP_SIZE]
                        [--lmhead-tp-size LMHEAD_TP_SIZE] [--lmhead-dp-size LMHEAD_DP_SIZE]
                        [--moe-tp-size MOE_TP_SIZE] [--moe-dp-size MOE_DP_SIZE] [--word-embedding-tp {col,row}]
                        [--enable-redundant-experts] [--shared-expert-tp-size N] [--qkv-iproj-tp-size N] [--gproj-tp-size N] [--enable-external-shared-experts]
                        [--host-external-shared-experts] [--vision-tp-size VISION_TP_SIZE]
                        [--image-batch-size IMAGE_BATCH_SIZE] [--image-height IMAGE_HEIGHT]
                        [--image-width IMAGE_WIDTH]
                        [--remote-source {huggingface,modelscope}] [--performance-model {analytic,calibrated,profiling}]
                        [--profiling-database-path PROFILING_DATABASE] [--disable-profiling-interpolation]
                        [--analytic-calibration-profile ANALYTIC_CALIBRATION_PROFILE]
                        [--analytic-calibration-stack ANALYTIC_CALIBRATION_STACK]
                        [--export-empirical-metrics EXPORT_EMPIRICAL_METRICS]
                        model_id

Run a simulated LLM inference pass and dump the perf result.
```

主要参数说明如下：

| 参数名称 | 分类 | 可选/必选 | 参数说明 |
| --- | --- | --- | --- |
| model_id | General Options | 必选 | 模型 ID 或本地模型路径。<br>1. 类型：Str。<br>2. 参考值：Hugging Face ID、ModelScope ID 或本地绝对路径，例如 `Qwen/Qwen3-32B` 或 `/data/models/Qwen3-32B`。<br>3. 默认值：无。<br>4. 使用远端模型 ID 时，可能通过 `trust_remote_code=True` 执行远端代码。 |
| --device | General Options | 可选 | 指定用于仿真的设备配置。<br>1. 类型：Str。<br>2. 参考值：任意已注册的 `DeviceProfile` 名称；内置值见第 3 节“设备类型”。<br>3. 默认值：`TEST_DEVICE`。 |
| --num-devices | General Options | 可选 | 指定参与仿真的设备数量。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`。 |
| --reserved-memory-gb | General Options | 可选 | 指定每台设备预留给系统使用的显存大小，单位为 GB。<br>1. 类型：Float。<br>2. 取值范围：非负数；设置为 `0` 表示不预留系统显存。<br>3. 默认值：`0.0`。 |
| --log-level | General Options | 可选 | 指定日志级别。<br>1. 类型：Str。<br>2. 参考值：`debug`、`info`、`warning`、`error`、`critical`。<br>3. 默认值：`error`。 |
| --num-queries | LLM Options | 必选 | 批次大小，取正整数。传入多个值时需同时指定 `--html-file`。 |
| --query-length | LLM Options | 必选 | 每个 query 的新输入 token 长度。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：无。 |
| --context-length | LLM Options | 可选 | 每个 query 的已有上下文 token 长度。<br>1. 类型：Int。<br>2. 取值范围：非负整数。<br>3. 默认值：`0`。 |
| --decode | LLM Options | 可选 | 启用自回归 decode 模式；不设置时按 prefill 模式运行。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 与 `--prefill` 互斥。 |
| --prefill | LLM Options | 可选 | 显式指定 prefill 阶段；便于读者一眼识别 phase。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 与 `--decode` 互斥；两者都未传入时默认按 prefill 处理（向后兼容）。 |
| --prefix-cache-hit-rate | LLM Options | 可选 | 指定 prefix cache 命中率，用于 prefill token 复用近似。<br>1. 类型：Float。<br>2. 取值范围：`[0, 1)`。<br>3. 默认值：`0.0`。 |
| --num-mtp-tokens | LLM Options | 可选 | 指定 Multi-Token Prediction（MTP）token 数量，`0` 表示不启用。<br>1. 类型：Int。<br>2. 取值范围：非负整数。<br>3. 默认值：`0`。<br>4. 仅支持具备 MTP 能力的模型，例如 DeepSeek。<br>5. 旧 MTP 入口，不可与 `--speculative-method` / `--num-speculative-tokens` 混用。<br>6. 建议优先使用统一接口 `--speculative-method mtp --num-speculative-tokens N`（语义等价）。本参数目前仍可单独兼容使用，后续版本将逐步弃用。|
| --no-repetition | LLM Options | 可选 | 禁用 transformer 重复模式优化，保留原始模型行为。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --speculative-method | LLM Options | 可选 | 指定投机解码方法。<br>1. 类型：Str。<br>2. 取值：`mtp`、`dflash` 或 `dspark`。<br>3. 默认值：未指定（关闭）。<br>4. 新投机入口，不可与旧 MTP 入口 `--num-mtp-tokens` 混用。<br>5. 选用 `mtp` 时必须同时配置 `--num-speculative-tokens`。是 `--num-speculative-tokens` 等从属参数的前置开关。 |
| --num-speculative-tokens | LLM Options | 可选 | 投机 token 数 / 深度 `n`（不含 anchor/bonus）。<br>1. 类型：Int（`text_generate` 仅单值）。<br>2. 语义：`>= 1` 时内部 `block_size = n + 1`；**省略**时 dflash/dspark 使用 builtin / `--draft-model-config-path` 的 `block_size`；已设置 `--speculative-method` 时**显式** `0` 会解析失败（关闭请省略 `--speculative-method`，启用请传入 `n >= 1`）；对 `mtp` 时 `n` 即 MTP token 数，且必须显式配置为 `>= 1`。<br>3. 默认值：未指定（dflash/dspark 使用 builtin / `--draft-model-config-path` 的 `block_size`）。<br>4. 需要先设置 `--speculative-method`。 |
| --dspark-markov-rank | LLM Options | 可选 | Markov embedding 维度。<br>1. 类型：Int。<br>2. 取值范围：非负整数；`0` 表示禁用 MarkovHead。<br>3. 默认值：`256`。<br>4. 需要 `--speculative-method dspark`。 |
| --dspark-markov-head | LLM Options | 可选 | Markov head 类型。<br>1. 类型：Str。<br>2. 参考值：`vanilla`、`gated`、`rnn`。<br>3. 默认值：`vanilla`。<br>4. 需要 `--speculative-method dspark`。 |
| --num-draft-layers | LLM Options | 可选 | 覆盖 draft 的 `num_hidden_layers`。<br>1. 类型：Int。<br>2. 取值范围：非负整数；`0` 表示使用 config 默认值。<br>3. 默认值：`0`。<br>4. 需要 `--speculative-method dflash` 或 `dspark`（不可与 `mtp` 同用）。 |
| --draft-model-config-path | LLM Options | 可选 | 指定外部 draft `config.json`（或包含该文件的目录），覆盖内置 draft profile。<br>1. 类型：Str。<br>2. 取值范围：文件路径或目录路径。<br>3. 默认值：`None`（使用 `tensor_cast/runtime_configs/draft_configs/dflash_draft_builtin.json`）。<br>4. 需要 `--speculative-method dflash` 或 `dspark`（不可与 `mtp` 同用）。默认配置与字段说明见 [`tensor_cast/runtime_configs/draft_configs/README.md`](../../../tensor_cast/runtime_configs/draft_configs/README.md)。 |
| --compile | Optimization Options | 可选 | 在推理前对模型调用 `torch.compile()`。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --compile-allow-graph-break | Optimization Options | 可选 | 允许 `torch.compile()` 过程中出现 graph break。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --compilation-config | Optimization Options | 可选 | 动态启用指定的编译特性，可一次指定多个选项。<br>1. 类型：List[Str]（`nargs="*"`）。<br>2. 可选值：`enable_multistream`（启用多 stream 调度）、`enable_sequence_parallel`（启用 sequence parallel 图改写 pass）、`enable_matmul_allreduce`（启用 matmul-allreduce 融合）、`enable_dispatch_ffn_combine`（启用融合 MoE FFN 路径——按模型族映射：DeepSeek 系为 `dispatch_ffn_combine` 融合，Kimi-K3 为 MegaMoe 融合单 kernel）、`enable_mlapo`（启用 MLA prolog 融合）、`multistream_overlap_shared_expert`（把共享专家分支绑定到独立 stream，与路由分支按阶段重叠）。<br>3. 默认值：不指定时所有编译特性均保持关闭（`False`）。<br>4. 示例：`--compilation-config enable_multistream enable_sequence_parallel`。<br>5. 取值大小写及下划线/连字符写法均可，例如 `enable_multistream` 与 `enable-multistream`。<br>6. `multistream_overlap_shared_expert` 与 `enable_multistream` 相互独立：前者只重排共享专家区间，后者重排全图；两者可同时开启。检测到 `dispatch_ffn_combine` 融合时前者默认让位（整体不生效）并打印 warning。 |
| --quantize-linear-action | Quantization Options | 可选 | 指定线性层量化方式。<br>1. 类型：Str。<br>2. 参考值：`DISABLED`、`W8A16_STATIC`、`W8A8_STATIC`、`W4A8_STATIC`、`W8A16_DYNAMIC`、`W8A8_DYNAMIC`、`W4A8_DYNAMIC`、`FP8`、`W4A4_MXFP`、`W4A8_MXFP`、`W8A8_MXFP`、`HIF8`。<br>3. 默认值：`W8A8_DYNAMIC`。<br>4. 取值大小写及下划线/连字符写法均可，例如 `W8A8_DYNAMIC` 与 `w8a8-dynamic`、`DISABLED` 与 `disabled`。 |
| --quantize-non-expert-linear-action | Quantization Options | 可选 | 为 attention 投影、dense MLP、shared experts 等非 expert 线性层指定独立量化方式。<br>1. 类型：Str。<br>2. 参考值：`DISABLED`、`W8A16_STATIC`、`W8A8_STATIC`、`W4A8_STATIC`、`W8A16_DYNAMIC`、`W8A8_DYNAMIC`、`W4A8_DYNAMIC`、`FP8`、`W4A4_MXFP`、`W4A8_MXFP`、`W8A8_MXFP`、`HIF8`。<br>3. 默认值：`DISABLED`。<br>4. 取值大小写及下划线/连字符写法均可，例如 `DISABLED` 与 `disabled`。 |
| --quantize-lmhead | Quantization Options | 可选 | 仅当 `--quantize-linear-action` 非 `DISABLED` 时，对 lm head 启用相同策略的量化并解除默认输出头排除；不影响其他模型排除规则。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --quantize-config | Quantization Options | 可选 | 逐算子量化 JSON 文件路径，覆盖原有 CLI 默认配置。要求 PP=1，投机解码仅支持 MTP。 |
| --mxfp4-group-size | Quantization Options | 可选 | 指定 MXFP4 量化的 group size。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`32`。 |
| --quantize-attention-action | Quantization Options | 可选 | 指定 KV cache 量化方式。<br>1. 类型：Str。<br>2. 参考值：`DISABLED`、`INT8`、`FP8`、`HIF8`、`MXFP8`、`MXFP4`。<br>3. 默认值：`DISABLED`。<br>4. 取值大小写及下划线/连字符写法均可，例如 `DISABLED` 与 `disabled`、`INT8` 与 `int8`。<br>5. MiMo V2 Flash 不支持 `HIF8` KV Cache，配置解析阶段会明确报错；不限制其独立的 Linear HIF8 量化。 |
| --graph-log-path | Debugging Options | 可选 | 指定编译图日志输出**目录**，仅在 compile 路径调试时使用。各 pass 会在该目录下写出多个 dump 文件。<br>1. 类型：Str。<br>2. 取值范围：目录路径。<br>3. 默认值：`None`。 |
| --dump-input-shapes | Debugging Options | 可选 | 输出输入 shape 信息，便于排查模型输入配置。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --dump-op-bound-results | Debugging Options | 可选 | 在结果表中输出算子级 memory、communication、MMA、GP bound 比例。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --html-file | Debugging Options | 可选 | 生成离线 HTML 报告。 |
| --chrome-trace-file | Debugging Options | 可选 | 指定 Chrome trace 输出路径，用于导出性能时间线。<br>1. 类型：Str。<br>2. 取值范围：文件路径。<br>3. 默认值：`None`。 |
| --num-hidden-layers-override | Debugging Options | 可选 | 覆盖模型 hidden layers 数量，仅用于调试。<br>1. 类型：Int。<br>2. 取值范围：非负整数。<br>3. 默认值：`0`。 |
| --op-efficiency-profile | Debugging Options | 可选 | 导入已有的 `.xlsx` 工作簿，应用其中的计算、HBM 和通信利用率覆盖值后重算。默认不导入。适用于 `analytic`，省略 `--performance-model` 时默认使用 `analytic`。 |
| --export-op-efficiency | Debugging Options | 可选 | 将本次 `analytic` 仿真涉及的算子、利用率和耗时导出为 `.xlsx`。默认不导出。 |
| --op-efficiency-match | Debugging Options | 可选 | 导入匹配方式。`invocation`（默认）按调用匹配，`operator` 按完整算子名匹配。 |
| --tp-size | Parallelism Options | 可选 | 指定全模型 tensor parallel 并行规模。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`。 |
| --dp-size | Parallelism Options | 可选 | 指定全模型 data parallel 并行规模。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。 |
| --ep-size | Parallelism Options | 可选 | 指定 experts 的 expert parallel 并行规模。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`。 |
| --o-proj-tp-size | Parallelism Options | 可选 | 指定 attention `o_proj` 层的 TP 并行规模。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。 |
| --o-proj-dp-size | Parallelism Options | 可选 | 指定 attention `o_proj` 层的 DP 并行规模。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。 |
| --mlp-tp-size | Parallelism Options | 可选 | 指定 MLP 层的 TP 并行规模，可覆盖 `--tp-size`。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。 |
| --mlp-dp-size | Parallelism Options | 可选 | 指定 MLP 层的 DP 并行规模，可覆盖 `--dp-size`。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。 |
| --lmhead-tp-size | Parallelism Options | 可选 | 指定 lm head 的 TP 并行规模，可覆盖 `--tp-size`。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。 |
| --lmhead-dp-size | Parallelism Options | 可选 | 指定 lm head 的 DP 并行规模，可覆盖 `--dp-size`。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。 |
| --moe-tp-size | Parallelism Options | 可选 | 指定 experts 的 TP 并行规模，可覆盖 `--tp-size`。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。<br>4. 注意：启用 sequence parallel 或 dispatch_ffn_combine 编译选项时，EP 并行要求该值为 `1`（即 EP × moe_dp == tp × dp），否则配置解析阶段报错。 |
| --moe-dp-size | Parallelism Options | 可选 | 指定 experts 的 DP 并行规模，可覆盖 `--dp-size`。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`。 |
| --word-embedding-tp | Parallelism Options | 可选 | 启用 word embedding 张量并行并指定并行模式。<br>1. 类型：Str。<br>2. 参考值：`col`、`row`。<br>3. 默认值：`None`，表示不启用 embedding TP。 |
| --enable-redundant-experts | Parallelism Options | 可选 | 启用冗余 expert 配置。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 单独启用时，每张设备会额外托管 1 个 redundant expert。<br>5. 与 --enable-external-shared-experts 同时启用时，分配逻辑与外置 shared experts 相同；若 routing experts 已在各设备间均匀分布、无需 redundant experts 填充，则每个托管 routing experts 的设备会额外托管 1 个 redundant expert。<br>6. 依赖 `--ep-size > 1`（按 EP rank 分配），EP=1 时会被参数校验拒绝。 |
| --shared-expert-tp-size | Parallelism Options | 可选 | 沿 DP 轴切分共享专家。默认 1 时，设备内共享专家使用全局 TP。 并行度大于 1 时须整除 DP，且要求全局 TP、PP、PCP和 DCP 均为 1。 |
| --qkv-iproj-tp-size | Parallelism Options | 可选 | 沿 DP 轴切分 Kimi K3.1 和 GLM-5.3-Flash 的 KDA Q/K/V 与 beta 投影。默认 1 沿用原 TP 布局。 并行度大于 1 时须整除 DP，且要求全局 TP、PP、PCP和 DCP 均为 1。 |
| --gproj-tp-size | Parallelism Options | 可选 | 沿 DP 轴切分 Kimi K3.1 的 KDA 和 DSA 输出门投影。默认 1 沿用原 TP 布局。 并行度大于 1 时须整除 DP，且要求全局 TP、PP、PCP和 DCP 均为 1。 |

Local TP collective 的形状按组内 rank 具有相同 token 数建模。当前不覆盖同一组内部分 rank 空闲、各 rank token 数不一致的场景。
| --enable-external-shared-experts | Parallelism Options | 可选 | 启用外置 shared experts。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 启用后，设备按 `1:top_k` 的比例分配给 external shared experts 与 routing experts；如有需要，会使用 redundant experts 对 routing experts 进行填充。<br>5. 例如 `world_size=64`、`top_k=8`、routing experts 数量为 256 时，8 个设备托管 external shared experts，其余 56 个设备分布 256 个 routing experts：32 个设备各托管 5 个 routing experts，24 个设备各托管 4 个 routing experts 和 1 个 redundant expert。<br>6. 依赖 `--ep-size > 1`，且模型需定义 shared experts；否则会被参数校验或模型构建拒绝。 |
| --host-external-shared-experts | Parallelism Options | 可选 | 指定当前设备承载外置 shared experts。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --vision-tp-size | Parallelism Options | 可选 | 指定 vision 模块的 tensor parallel 并行规模。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`，表示 vision 模块不切分。 |
| --image-batch-size | MultiModal Options | 可选 | 指定图像处理 batch size。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。 |
| --image-height | MultiModal Options | 可选 | 指定输入图像高度。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。 |
| --image-width | MultiModal Options | 可选 | 指定输入图像宽度。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`None`。 |
| --remote-source | Options | 可选 | 指定远端模型来源。<br>1. 类型：Str。<br>2. 参考值：`huggingface`、`modelscope`。<br>3. 默认值：`huggingface`。 |
| --performance-model | Options | 可选 | 指定性能模型，可重复指定一个或多个模型。<br>1. 类型：List[Str]。<br>2. 参考值：`analytic`、`calibrated`、`profiling`。<br>3. 默认值：未指定时使用 `analytic`。<br>4. `analytic` 为 Roofline 模型，无需 profiling 数据；`calibrated` 为由 --analytic-calibration-profile 校准的解析模型；`profiling` 为基于 profiling CSV 数据库的经验性能模型，需配合 --profiling-database-path 使用。 |
| --profiling-database-path | Options | 可选 | 使用 `profiling` 性能模型时指定 profiling 数据库路径。<br>1. 类型：Str。<br>2. 取值范围：包含 `op_mapping.yaml` 和各 kernel 类型 CSV 文件的目录路径。<br>3. 默认值：`None`。 |
| --disable-profiling-interpolation | Options | 可选 | 禁用 profiling 插值，仅使用精确和部分匹配。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 需配合 `--performance-model profiling` 使用。 |
| --analytic-calibration-profile | Options | 可选 | 指定用于校准解析模型的 SQLite profile。<br>1. 类型：Str。<br>2. 取值范围：SQLite 文件路径。<br>3. 默认值：`None`。<br>4. 校准 analytic 延迟，无需 profiling OP mapping。 |
| --analytic-calibration-stack | Options | 可选 | 指定多栈 analytic profile 的实际软件栈；单栈 profile 自动选择。<br>1. 类型：Str。<br>2. 取值范围：软件栈名称。<br>3. 默认值：`None`，自动选择。 |
| --export-empirical-metrics | Options | 可选 | 导出 M1-M5 metrics JSON，用于离线 M6 计算。<br>1. 类型：Str。<br>2. 取值范围：JSON 文件路径。<br>3. 默认值：`None`。<br>4. 仅开发调试使用，需配合 `--performance-model profiling` 使用。 |

迁移旧命令时，删除 `--enable-shared-expert-tp`。设备内共享专家默认使用全局 TP，单独设置的 dense MLP TP 只用于 dense FFN。

共享专家启用 Local TP 和 `--compile --compilation-config multistream_overlap_shared_expert` 时，共享专家流先执行 `all_gather` 收集 token，再执行 MLP 和 `reduce_scatter`，最后与路由分支合流。可同时指定 `--dump-input-shapes --chrome-trace-file trace.json`，查看各算子的输入形状和 `Stream 2 (shared_expert)` 的时间线。

编译器在插入跨流同步前检查共享专家区间的分段和依赖。如果找不到路由矩阵乘、算子顺序不受支持或阶段等待可能形成循环，日志会说明原因，并改用整段重叠：共享专家仍在独立流执行，保留输入就绪和输出合流等待，不再模拟各阶段的资源竞争。只有无法表达入口或出口同步时才跳过该区间的多流重叠。未开启本特性时不运行此检查。

FP8、MXFP4 和 MXFP8 线性层量化按 `DeviceProfile.mma_ops` 中的计算能力校验：FP8 和 MXFP8 需要有效且为正的 `DTYPE_FP8` 峰值，MXFP4 需要有效且为正的 `DTYPE_FP4` 峰值。内置 A5 profile 已配置对应峰值；自定义或派生 profile 只需配置相应计算能力。MXFP8 固定使用 32 元素分组。

`W4A4_MXFP` 表示权重、激活均为 MXFP4。正式参数值为 `W4A4_MXFP`；`MXFP4` 仍被接受并视为同一动作。

`W8A8_MXFP` 表示权重和激活均为 MXFP8 E4M3，每 32 个元素共享一个 E8M0 scale。`MXFP8` 仍被接受并视为同一动作。

A5 的 `W4A8_MXFP` 使用 MXFP4 权重、动态 MXFP8 E4M3 激活，两侧每 32 个元素使用一个 E8M0 scale。Linear 与专家分组矩阵乘按实际载荷和 scale 计访存，矩阵计算采用 FP8 MMA 峰值。该解析近似假设片上权重转换与计算重叠，未独立标定转换耗时。

指定目标设备画像时，如果 `op_mapping.yaml` 声明的设备与目标设备不匹配，初始化会报错。请选择在目标设备上采集的数据库，或改用 `analytic` 模型。如果设备声明缺失或为空，程序会向标准错误输出告警并继续加载数据库，跳过设备身份校验。不传入目标设备画像时，仍可离线检查数据库。

对于 VL 模型，可同时设置 `--image-batch-size`、`--image-height` 和 `--image-width` 来描述输入图像数量与分辨率；纯文本模型可省略这些参数。

**`--compile` 的常量折叠：** 即使输入为常量，常量折叠也不会把以下运行时通信替换为常量：`all_gather`、`all_reduce`、`all_to_all`、`reduce_scatter`、`pp_sp_all_gather`、`moe_allgather_comm`、`pipeline_send_recv` 和 `kv_offload_transfer`。未使用的输出仍可能被移除；该规则不保证端到端计费。

运行 `python -m cli.inference.text_generate --help` 查看详情。

#### 导出和覆盖 Roofline 算子利用率

**1. 导出基线**

在仓库根目录运行以下命令，生成 `forward-baseline.xlsx`。算子利用率工作簿使用 `analytic` 性能模型，此处沿用默认值。

```bash
python -m cli.inference.text_generate tests/assets/model_config/qwen3_dense_0_6b --device TEST_DEVICE --prefill --num-queries 2 --query-length 16 --export-op-efficiency forward-baseline.xlsx
```

**2. 回填新值**

将基线另存为 `forward-tuned.xlsx`。在代表层页或“层外算子”页选择算子，只编辑“新计算利用率”“新 HBM 利用率”或“新通信利用率”列。例如，在有默认 HBM 利用率的算子行填写 `40%`（Excel 数值 `0.4`）。可填范围为 `(0%, 100%]`，留空沿用默认值。回填的利用率应计入对应的静态开销。计算或 HBM 覆盖生效时，Roofline 省去设备算子静态开销；通信利用率使用 profiling 的完整通信耗时反推，覆盖生效时省去通信静态开销和拓扑时延，避免重复计入。“层外算子”页的层占位用于定位，“全量算子”页用于 profiling 对账，导入会跳过。

- **按调用（`invocation`，默认）**：按工作簿中的调用结构匹配。沿用导出时的模型、设备、阶段、输入规模和并行配置。移动算子时须整行移动，保留“层外算子”页的隐藏列 `Q:S`。
- **按算子名（`operator`）**：同一完整算子名的所有调用共用覆盖值。每个算子的同一利用率填一处即可，重复填写时须一致。

**3. 导入重算并查看结果**

以下命令按调用导入，保留默认值和本次覆盖值，并把重算结果写入 `forward-result.xlsx`。按算子名导入时，在同一命令上加 `--op-efficiency-match operator`。

```bash
python -m cli.inference.text_generate tests/assets/model_config/qwen3_dense_0_6b --device TEST_DEVICE --prefill --num-queries 2 --query-length 16 --op-efficiency-profile forward-tuned.xlsx --export-op-efficiency forward-result.xlsx
```

文件名可自定义，输入和输出路径须不同。去掉 `--export-op-efficiency` 即只导入重算。从终端的 `Operator efficiency overrides` 查看生效情况，比较重算前后的 `[analytic] Execution time`，并对照两份工作簿中的 `Duration(us)` 查看算子耗时变化。

可在工作簿旁放置同名 JSON，文件名为工作簿完整文件名加 `.json`，例如 `forward-tuned.xlsx.json`。覆盖值已包含静态成本时使用 `{"includes_static_cost": true}`，无 JSON 文件时也采用此口径。若覆盖值只包含动态耗时，则使用 `{"includes_static_cost": false}`，由解析模型补计设备调度和网络启动开销。对已校准的融合 Linear/AllReduce 或 Dispatch/FFN/Combine 算子，只计一次融合算子启动，并保留各通信阶段的网络启动开销。未命中适用覆盖值的算子仍按默认口径计费。`text_generate` 和 `throughput_optimizer` 导出时均会写出记录成本口径的 JSON；移动或重新导入工作簿时请保留该文件。

#### 实践案例与结果分析

以下两个案例使用 Hugging Face 模型 ID，演示如何从 `text_generate` 输出核验执行模式、代表算子、输入 shape、性能、显存和瓶颈。`text_generate` 仅构造模拟输入，不读取实际文本或图片文件，也不返回自然语言生成结果。示例关闭线性层量化；输出数值仅用于说明分析方法，不作为固定验收阈值。

`Stats breakdowns` 是解析性能模型将算子估算耗时按主导资源分类并归一化后的占比，不是硬件实测利用率。`memory_bound`、`communication_bound`、`compute_bound_mma` 和 `compute_bound_gp` 分别表示访存、通信、矩阵计算和通用计算受限分量。

`Model compilation and execution time` 是仿真器在宿主机上的运行时间；`Total time for analytic` 是算子表中 `analytic total` 的累计值；`[analytic] Execution time` 是解析模型预测的目标设备时延，`TPS/Device` 基于该时延计算。

##### 案例一：DeepSeek-V4-Flash 纯文本增量 Prefill

**案例目标：**

在 16 个 A3 die 上以 `TP=2`、`DP=8`、`EP=16` 仿真 8 个纯文本请求，分析增量或分块 Prefill 的执行模式、热点算子、显存和瓶颈。

**完整命令：**

```bash
python -m cli.inference.text_generate deepseek-ai/DeepSeek-V4-Flash \
  --device ATLAS_800_A3_752T_128G_DIE \
  --num-devices 16 \
  --tp-size 2 \
  --dp-size 8 \
  --ep-size 16 \
  --num-queries 8 \
  --query-length 128 \
  --context-length 2048 \
  --quantize-linear-action DISABLED \
  --compile \
  --compilation-config enable_dispatch_ffn_combine
```

**关键输出**（已截断）

```text
Number of Queries per DP rank: 1
Model compilation and execution time: 15.923 s
----------------------------------------------  --------------  ------------  ----------
                     Name                       analytic total  analytic avg  # of Calls
----------------------------------------------  --------------  ------------  ----------
tensor_cast.dispatch_ffn_combine.default              35.837ms     833.409us          43
aten.mm.default                                         9.640ms      22.418us         430
tensor_cast.sparse_attn_sharedkv.default               2.626ms      61.072us          43
tensor_cast.compressor.default                         1.836ms      29.609us          62
tensor_cast.quant_lightning_indexer.default          137.760us       6.560us          21
tensor_cast.v4_clamped_swiglu.default                118.037us       2.745us          43
...
Total time for analytic: 67.209ms
[analytic] Execution time: 0.067209 s
[analytic] TPS/Device: 952.3 token/s
Total device memory: 64.000 GB
  Model weight size: 42.669 GB
  KV cache: 0.024 GB
  Model activation size: 0.103 GB
  Memory available: 21.204 GB
Stats breakdowns:
  analytic_OpBound: memory_bound: 99.19, communication_bound: 0.81, compute_bound_mma: 0.00, compute_bound_gp: 0.00
```

**结果分析：**

1. 未指定 `--decode` 时 `decode=False`，CLI 进入 Prefill 路径；`--context-length 2048` 仅表示已有上下文，不改变执行模式。本次继续处理 `128` 个新 token，属于增量或分块 Prefill，sequence length 为 `2048 + 128 = 2176`。`DP=8` 将 8 个请求均分到 8 个 DP rank，与 `Number of Queries per DP rank: 1` 一致；`TP × DP × PP = 2 × 8 × 1 = 16`，`EP=16` 对 routed experts 进行分片。
2. `--compilation-config enable_dispatch_ffn_combine` 显式启用融合 MoE FFN 路径。定位热点时应比较 `analytic total`，而非单次调用的 `analytic avg`。`dispatch_ffn_combine` 单个融合算子约占解析总耗时的 `53.3%`，是本例首要分析对象；矩阵乘和稀疏 attention 为次要热点。
3. `memory_bound: 99.19` 是主导的建模瓶颈类别，表明解析模型估算本例主要受访存限制。`Memory available: 21.204 GB` 为正，说明设备显存在当前设备画像与仿真假设下可容纳该并行配置。

##### 案例二：Qwen3-VL 图文 Prefill 与 Decode

**案例目标：**

在 1 个 A3 die 上仿真 8 个首次图文 Prefill 请求，每个请求包含 `32` 个文本 token 和一张 `720 × 1080` 图片；再仿真 Prefill 后的单 token Decode，核验输入 shape、语言与视觉路径、显存和瓶颈。

**完整命令：**

```bash
python -m cli.inference.text_generate Qwen/Qwen3-VL-8B-Instruct \
  --device ATLAS_800_A3_752T_128G_DIE \
  --num-devices 1 \
  --num-queries 8 \
  --query-length 32 \
  --context-length 0 \
  --image-batch-size 1 \
  --image-height 720 \
  --image-width 1080 \
  --quantize-linear-action DISABLED \
  --compile \
  --dump-input-shapes
```

**关键输出**（已截断）

```text
Number of Queries per DP rank: 8
Model compilation and execution time: 6.411 s
-------------------------------------  ----------------------------------------------------------------------------  --------------  ------------  ----------
                 Name                                                  Input Shapes                                  analytic total  analytic avg  # of Calls
-------------------------------------  ----------------------------------------------------------------------------  --------------  ------------  ----------
aten.mm.default                        [6256, 4096], [4096, 24576]                                                        172.452ms       4.790ms          36
aten.mm.default                        [6256, 12288], [12288, 4096]                                                        86.316ms       2.398ms          36
tensor_cast.attention.default          [2992, 1152], [1, 2992, 16, 72], [1, 2992, 16, 72]                                  42.969ms     198.933us         216
aten.addmm.default                     [4304], [23936, 1152], [1152, 4304]                                                 24.484ms     906.821us          27
tensor_cast.attention.default          [6256, 4096], [49, 128, 8, 128], [49, 128, 8, 128], [8, 7], [9], [8], [8]            12.607ms     350.198us          36
aten.convolution.default               [23936, 3, 2, 16, 16], [1152, 3, 2, 16, 16], [1152]                                326.944us     326.944us           1
...
Total time for analytic: 619.789ms
[analytic] Execution time: 0.619789 s
[analytic] TPS/Device: 413 token/s
Total device memory: 64.000 GB
  Model weight size: 16.455 GB
  KV cache: 0.861 GB
  Model activation size: 0.862 GB
  Memory available: 45.821 GB
Stats breakdowns:
  analytic_OpBound: memory_bound: 24.06, communication_bound: 0.00, compute_bound_mma: 74.40, compute_bound_gp: 1.55
```

**结果分析：**

1. 未指定 `--decode` 且设置 `--context-length 0` 时，CLI 执行首次 Prefill。默认 `DP=1`，8 个请求均由同一 DP rank 处理，与 `Number of Queries per DP rank: 8` 一致。
2. 图片由 processor 从 `720 × 1080` 调整为 `704 × 1088`。根据当前 processor 的输入构造规则，每个请求的内部 `image_grid_thw` 为 `[1, 44, 68]`，对应 `2992` 个 patch；经过 `2 × 2` spatial merge 并加入两个边界 token 后，生成 `2992 / 4 + 2 = 750` 个图片 token。因此每个请求的模型侧 query 和 sequence length 均为 `32 + 750 = 782`，8 个请求的融合序列首维为 `8 × 782 = 6256`。
3. 工具根据图片参数构造的内部张量 shape 为 `pixel_values.shape=[23936, 1536]` 和 `image_grid_thw.shape=[8, 3]`，二者不是 CLI 图片输入参数。上方算子表中的首维 `2992`、`23936` 和 `6256` 分别对应视觉序列、展开后的图片 patch 和融合多模态序列，可用于核对上述推导；模型 revision 或 processor 配置变化时，以 `--dump-input-shapes` 展示的实际算子 shape 为准。
4. `convolution` patch embedding 与视觉 attention 说明图片已进入 vision tower。
5. `compute_bound_mma: 74.40` 是主导的建模瓶颈类别。`Memory available: 45.821 GB` 为正，说明设备显存在当前设备画像与仿真假设下可容纳该配置。`TPS/Device` 仅按每个请求配置的 `32` 个文本 query token 计算，不包含图片 token，因此不能与纯文本 TPS 直接比较。

**Decode 配置：**

以下命令用于单独仿真图文 Prefill 后的下一 token Decode。图片 token 已计入 `--context-length`，因此无需设置图片参数：

```bash
python -m cli.inference.text_generate Qwen/Qwen3-VL-8B-Instruct \
  --device ATLAS_800_A3_752T_128G_DIE \
  --num-devices 1 \
  --num-queries 8 \
  --query-length 1 \
  --context-length 782 \
  --decode \
  --quantize-linear-action DISABLED \
  --compile \
  --dump-input-shapes
```

`--context-length 782` 表示图文 Prefill 后 KV cache 中已有 `32 + 750 = 782` 个 token，分别对应文本 token 和图片 token。Decode 使用 `--query-length 1` 处理当前解码 token，因此 sequence length 为 `782 + 1 = 783`。

图片已在 Prefill 阶段编码为 token 并纳入 KV cache。Decode 仅执行 language 路径，不再构造 `pixel_values`、`image_grid_thw` 或执行 vision tower。使用 `--log-level info` 排障时出现无图片输入提示属于预期；不要同时设置图片参数，否则图片 token 会被重复计入。

**Decode 关键输出**（已截断）

```text
Number of Queries per DP rank: 8
Model compilation and execution time: 2.925 s
-------------------------------------  ----------------------------------------------------------------------  --------------  ------------  ----------
                 Name                                               Input Shapes                               analytic total  analytic avg  # of Calls
-------------------------------------  ----------------------------------------------------------------------  --------------  ------------  ----------
aten.mm.default                        [8, 4096], [4096, 24576]                                                        7.062ms     196.169us          36
tensor_cast.attention.default          [8, 4096], [49, 128, 8, 128], [49, 128, 8, 128], [8, 7], [9], [8], [8]         1.060ms      29.432us          36
...
Total time for analytic: 16.927ms
[analytic] Execution time: 0.016927 s
[analytic] TPS/Device: 472.6 token/s
Total device memory: 64.000 GB
  KV cache: 0.861 GB
  Memory available: 47.757 GB
Stats breakdowns:
  analytic_OpBound: memory_bound: 100.00, communication_bound: 0.00, compute_bound_mma: 0.00, compute_bound_gp: 0.00
```

算子输入首维为 `8`，对应 8 个请求各处理 1 个 token。该配置不构造图片张量，因此 Decode 仅执行 language 路径；复现时可在完整算子表中确认不再出现 Prefill 阶段的 `convolution` 和视觉 attention 等视觉算子。

##### 纯文本与 VL 输入配置差异

| 阶段或参数 | 纯文本输入 | VL 图文输入 |
| --- | --- | --- |
| Prefill `--query-length` | 表示当前 Prefill 的文本 token 数 | `--query-length` 仅表示文本 token 数；工具根据图片参数在内部推导图片 token，并将其加入模型侧 Prefill 序列长度 |
| Prefill 图片参数 | 省略 | 同时设置 `--image-batch-size`、`--image-height` 和 `--image-width` |
| Decode `--context-length` | 表示 KV cache 中已有的文本 token 数 | 表示 KV cache 中已有的文本 token 与图片 token 总数 |

#### 常见问题

##### 为什么设置图片参数后仍未进入视觉路径？

视觉路径仅在 VL 模型的 Prefill 阶段执行。请确认未设置 `--decode`，并同时提供 `--image-batch-size`、`--image-height` 和 `--image-width`；缺少任一参数时，VL 模型将按无图片输入处理，非 VL 模型则忽略这些参数。Decode 阶段仅执行 language 路径。可添加 `--log-level info` 查看相应提示。

##### 为什么输入图片尺寸与算子 shape 不一致？

图片会根据模型 processor 配置调整为满足 patch 和 spatial merge 要求的尺寸。例如本例的 `720 × 1080` 会调整为 `704 × 1088`。模型 revision 或 processor 配置变化时，以 `--dump-input-shapes` 展示的实际算子 shape 为准。

##### Prefill 与 Decode 中的长度参数分别表示什么？

Prefill 阶段不设置 `--decode`（或显式指定 `--prefill`）。首次 Prefill 通常设置 `--context-length 0`，并使用 `--query-length` 表示完整文本 prompt 的 token 数；分块或增量 Prefill 时，`--context-length` 表示 KV cache 中已有的模型侧 token 数，`--query-length` 表示当前块的新 token 数。

Decode 阶段设置 `--decode`（此时不能再设置 `--prefill`，二者互斥）。普通单 token Decode 通常设置 `--query-length 1`。启用投机解码时，CLI 会将 Decode 的 `--query-length` 对齐为 `N + 1`，其中 `N` 为投机 token 数；MTP 建议使用统一接口 `--speculative-method mtp --num-speculative-tokens N`，原有 `--num-mtp-tokens N` 仅保留用于向后兼容。`--context-length` 表示本轮 Decode 前 KV cache 中已有的模型侧 token 数；对于 VL 模型，该长度还应包含 Prefill 阶段产生的图片 token。

##### 命令执行成功但显存不足时如何处理？

`Memory available < 0` 表示目标设备显存无法容纳当前配置，需要调整模型、并行策略、`--num-queries`、`--image-batch-size` 或序列长度。

##### 为什么 PP trace 中后续 Stage 的轨道看起来是空的？

启用流水线并行（`--pp-size > 1`）导出 Chrome Trace 时，各 Stage 按单请求串行执行顺序排列在时间轴上：Stage 0 的事件位于时间轴起点，后续 Stage 依次排在其后。查看器初始视窗只覆盖时间轴前段时，后续 Stage 的轨道虽然存在，但其事件都在视窗右侧，看起来像空轨道。这是正常的展示现象，不代表 Stage 未执行或导出缺失，可通过以下方式确认：

- trace 中的 `PP Overview` 轨道提供覆盖完整流水线时间范围的 `PP Pipeline Total` 切片，并以嵌套切片展示各 Stage 与 Stage 间通信的实际时间范围；
- 各轨道名称带时间范围后缀，例如 `PP Stage 1 [22.221-42.063 ms]`；
- 导出完成时会在输出中打印各 Stage 的时间范围布局摘要；
- 在查看器中执行 Fit all / 缩小视图，使时间范围覆盖完整流水线。

### 4.2 视频生成

我们提供 `video_generate.py` 命令行接口来仿真 diffusion transformer 模型的前向传播与性能。该脚本支持仿真视频生成模型（例如类 Stable Video Diffusion 架构）的推理过程，可配置输入维度、采样步数及并行设置。默认提供详细的算子性能分解表格汇总。也可选择将性能时间线导出为 Chrome Trace 文件。

其一般用法如下：

```text
usage: video_generate.py [-h] [-V] [-v] [-q]
                         [--device {TEST_DEVICE,...}]
                         --batch-size BATCH_SIZE --seq-len SEQ_LEN [--chrome-trace-file CHROME_TRACE]
                         [--height HEIGHT] [--width WIDTH] [--frame-num FRAME_NUM] [--sample-step SAMPLE_STEP]
                         [--log-level {debug,info,warning,error,critical}] [--dtype {float16,float32,bfloat16}]
                         [--remote-source {huggingface,modelscope}]
                         [--quantize-linear-action {DISABLED,W8A16_STATIC,W8A8_STATIC,W4A8_STATIC,W8A16_DYNAMIC,W8A8_DYNAMIC,W4A8_DYNAMIC,FP8,W4A4_MXFP,W4A8_MXFP,W8A8_MXFP,HIF8}]
                         [--quantize-attention-action {DISABLED,INT8,FP8,HIF8}] [--use-cfg]
                         [--attention-backend {dense,block_sparse_attention}] [--attention-block-size ATTENTION_BLOCK_SIZE]
                         [--attention-sparsity ATTENTION_SPARSITY] [--num-devices WORLD_SIZE]
                         [--ulysses-size ULYSSES_SIZE] [--cfg-parallel] [--compile]
                         [--compile-allow-graph-break] [--dit-cache]
                         [--cache-step-range CACHE_STEP_RANGE] [--cache-step-interval CACHE_STEP_INTERVAL]
                         [--cache-block-range CACHE_BLOCK_RANGE]
                         model_id

Run a simulated diffusion transformer forward and dump perf stats.
```

完整 `--help` 还包含 `--version/-V`、`--verbose/-v`、`--quiet/-q`。默认 `--log-level error`。本工具不提供 `--debug` 或 `--log-file`。模型来源是位置参数 `model_id` 或 `--model-id`。

主要参数说明如下：

| 参数名称 | 分类 | 可选/必选 | 参数说明 |
| --- | --- | --- | --- |
| model_id | positional arguments | 必选 | 视频生成模型 ID 或本地模型路径。<br>1. 类型：Str。<br>2. 参考值：Diffusers 模型目录、远端 repo ID 或带子目录的 repo ID，需包含 `transformer/config.json` 或兼容的 transformer 配置。<br>3. 默认值：无。<br>4. 推荐使用已审核的本地绝对路径；远端模型 ID 不提供安全保证。 |
| --device | options | 可选 | 指定用于仿真的设备配置。<br>1. 类型：Str。<br>2. 参考值：任意已注册的 `DeviceProfile` 名称；内置值见第 3 节“设备类型”。<br>3. 默认值：`TEST_DEVICE`。 |
| --batch-size | options | 必选 | 指定输入 batch 大小。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：无。 |
| --seq-len | options | 必选 | 指定文本序列长度。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：无。 |
| --chrome-trace-file | options | 可选 | 指定 Chrome trace JSON 输出路径，用于导出性能时间线。<br>1. 类型：Str。<br>2. 取值范围：文件路径。<br>3. 默认值：`None`。 |
| --height | options | 可选 | 指定输入视频或图像帧高度。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`400`。<br>4. 不能小于模型 latent patch 对应的像素尺寸（Wan2.x 为 16），过小会被拒绝并提示最小值。 |
| --width | options | 可选 | 指定输入视频或图像帧宽度。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`832`。<br>4. 不能小于模型 latent patch 对应的像素尺寸（Wan2.x 为 16），过小会被拒绝并提示最小值。 |
| --frame-num | options | 可选 | 指定视频帧数。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`81`。 |
| --sample-step | options | 可选 | 指定 diffusion 采样步数。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`。 |
| --log-level | options | 可选 | 指定日志级别。<br>1. 类型：Str。<br>2. 参考值：`debug`、`info`、`warning`、`error`、`critical`。<br>3. 默认值：`error`。 |
| --dtype | options | 可选 | 指定模型计算数据类型。<br>1. 类型：Str。<br>2. 参考值：`float16`、`float32`、`bfloat16`。<br>3. 默认值：`float16`。 |
| --remote-source | options | 可选 | 指定非本地 Diffusers repo ID 的远端模型来源。<br>1. 类型：Str。<br>2. 参考值：`huggingface`、`modelscope`。<br>3. 默认值：`huggingface`。 |
| --quantize-linear-action | options | 可选 | 指定线性层量化方式。<br>1. 类型：Str。<br>2. 参考值：`DISABLED`、`W8A16_STATIC`、`W8A8_STATIC`、`W4A8_STATIC`、`W8A16_DYNAMIC`、`W8A8_DYNAMIC`、`W4A8_DYNAMIC`、`FP8`、`W4A4_MXFP`、`W4A8_MXFP`、`W8A8_MXFP`、`HIF8`。<br>3. 默认值：`W8A8_DYNAMIC`。<br>4. 取值大小写及下划线/连字符写法均可，例如 `W8A8_DYNAMIC` 与 `w8a8-dynamic`、`DISABLED` 与 `disabled`。 |
| --quantize-attention-action | options | 可选 | 指定 attention 计算量化方式。<br>1. 类型：Str。<br>2. 参考值：`DISABLED`、`INT8`、`FP8`、`HIF8`。<br>3. 默认值：`DISABLED`。<br>4. 取值大小写及下划线/连字符写法均可，例如 `DISABLED` 与 `disabled`、`INT8` 与 `int8`。 |
| --use-cfg | options | 可选 | 启用 classifier-free guidance 相关仿真路径。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --attention-backend | Attention Options | 可选 | 选择 attention 后端。<br>1. 类型：Str。<br>2. 参考值：`dense`、`block_sparse_attention`。<br>3. 默认值：`dense`。<br>4. 取值大小写及下划线/连字符写法均可，例如 `block_sparse_attention` 与 `block-sparse-attention`。 |
| --attention-block-size | Attention Options | 可选 | 设置 BSA block size。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`128`。 |
| --attention-sparsity | Attention Options | 可选 | 设置 BSA 跳过的 KV block 比例。<br>1. 类型：Float。<br>2. 取值范围：`[0.0, 1.0)`。<br>3. 默认值：`0.0`。 |
| --num-devices | Parallel Options | 可选 | 指定参与分布式仿真的总设备数。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`。<br>4. 必须等于 --ulysses-size；启用 --cfg-parallel 时必须等于 `2 * --ulysses-size`。 |
| --ulysses-size | Parallel Options | 可选 | 指定 Ulysses 并行规模。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`。 |
| --cfg-parallel | Parallel Options | 可选 | 启用 CFG 并行策略。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 需要同时启用 `--use-cfg`；此时 `--num-devices` 必须等于 `2 * --ulysses-size`。 |
| --compile | Optimization Options | 可选 | 在仿真前编译主 transformer。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 使用 `dynamic=False, fullgraph=True`；启用 DiT cache 时，cache transformer 使用相同策略。 |
| --compile-allow-graph-break | Optimization Options | 可选 | 允许编译期间发生 graph break。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 会将主 transformer 和 DiT cache transformer 的编译方式改为 `fullgraph=False`。 |
| --dit-cache | Cache Options | 可选 | 启用 DiT block cache。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --cache-step-range | Cache Options | 可选 | 指定启用 cache 的采样步范围。<br>1. 类型：Str。<br>2. 格式：`start,end`，闭区间。<br>3. 默认值：`None`。<br>4. 设置 `--dit-cache` 时必填。 |
| --cache-step-interval | Cache Options | 可选 | 指定 cache 更新步间隔。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`，表示不启用 cache 更新复用。 |
| --cache-block-range | Cache Options | 可选 | 指定启用 cache 的 block 范围。<br>1. 类型：Str。<br>2. 格式：`start,end`，左闭右开。<br>3. 默认值：`None`。 |

BSA 行为与限制：

- BSA route 仅接受 Q、K、V 均为 4D 且 shape 完全相同的输入；mask 必须为 `None`，或为 shape `(batch, 1, query_len, key_len)` 的 4D bool tensor。要求 dropout 为 `0`、非 causal、不提供 custom scale，并且不启用 GQA。
- 不支持的 call 会使用 dense fallback，以兼容混合 self-attention 和 cross-attention 的模型。每个 SDPA context 只输出一份聚合 warning 摘要。稳定的 fallback reason code 为 `non_4d_qkv`、`qkv_shape_mismatch`、`unsupported_attention_mask`、`dropout`、`causal`、`custom_scale` 和 `gqa`。
- BSA 不能与 attention quantization 同时使用。以下完整命令是非法命令，会在执行前报错：

  ```bash
  python -m cli.inference.video_generate example-model --batch-size 1 --seq-len 128 --attention-backend block_sparse_attention --quantize-attention-action int8
  ```

  linear quantization 不受此规则禁止，仍可独立使用。
- dense backend 只接受 BSA-only 参数的默认值（`--attention-block-size 128` 和 `--attention-sparsity 0.0`），非默认 BSA-only 值会明确拒绝，不会静默忽略。
- estimator 会按 `ceil` 向上取整 query 和 KV block 数。保留的 KV blocks 为 `max(1, ceil(KV_blocks * (1 - sparsity)))`。边界 block 按完整 `block_size x block_size` padded tile 计费，因此序列长度不能整除时，即使 sparsity 为 `0.0`，估算也可能高于 token-exact dense attention。route generation 会扫描完整 block-pair 空间。memory 使用 analytic approximation：Q、K、V 各完整读取一次，K/V bytes 不按 sparsity 缩放。

> **说明：** 如果需要仿真官方原始 Tencent HunyuanVideo-1.5 模型，Hugging Face 应使用 `tencent/HunyuanVideo-1.5/transformer/<t2v_variant>`，ModelScope 应使用 `Tencent-Hunyuan/HunyuanVideo-1.5/transformer/<t2v_variant>`。支持的 T2V variant 为 `480p_t2v`、`480p_t2v_distilled` 和 `720p_t2v`。

运行 `python -m cli.inference.video_generate --help` 查看详情。

### 4.3 图像生成

我们提供 `image_generate.py` 命令行接口来仿真图像生成模型的 diffusion transformer 去噪工作负载与性能。该脚本支持仿真图像生成模型（例如 FLUX、Qwen-Image-Edit 等）的 Transformer 去噪推理过程，可配置 batch、输出图像尺寸、文本条件长度及并行设置。默认提供详细的算子性能分解表格汇总。也可选择将性能时间线导出为 Chrome Trace 文件。

首版只模拟进入仿真设备的 Transformer 去噪阶段；prompt 编码、VAE、scheduler 和图片 I/O 均被排除，不产生真实图片。

其一般用法如下：

```text
msmodeling inference image-generate MODEL --batch-size <N> --output-image-size HEIGHT WIDTH --text-seq-len <N>
```

完整 `--help` 还包含 `--version/-V`、`--verbose/-v`、`--quiet/-q`。默认 `--log-level error`。本工具不提供 `--debug` 或 `--log-file`。模型来源是位置参数 `model_id` 或 `--model-id`。`--num-devices` 为正式并行规模；`--world-size` 与 `--chrome-trace` 为隐藏兼容别名。

主要参数说明如下：

| 参数名称 | 分类 | 可选/必选 | 参数说明 |
| --- | --- | --- | --- |
| model_id / --model-id | positional / options | 必选（二选一） | 图像生成模型 ID 或本地模型路径。可位置参数或 `--model-id`。<br>1. 类型：Str。<br>2. 参考值：Diffusers 模型目录或精确允许的远端 repo ID，例如 `black-forest-labs/FLUX.1-dev`、`Qwen/Qwen-Image-Edit`。<br>3. 默认值：无。<br>4. 推荐使用已审核的本地绝对路径；远端模型 ID 不提供安全保证。 |
| --device | options | 可选 | 指定用于仿真的设备配置。<br>1. 类型：Str。<br>2. 参考值：任意已注册的 `DeviceProfile` 名称；内置值见第 3 节“设备类型”。<br>3. 默认值：`TEST_DEVICE`。 |
| --batch-size | options | 必选 | 指定基础 workload 的 batch 大小，不是 prompt 数或源图数。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：无。 |
| --output-image-size | options | 必选 | 指定输出图像尺寸，恰好出现一次；只用于推导 shape，不输出图片。<br>1. 类型：Tuple[Int, Int]（`HEIGHT WIDTH`）。<br>2. 取值范围：两个正整数。<br>3. 默认值：无。 |
| --text-seq-len | options | 必选 | 实际进入 Transformer 的文本条件长度。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：无。<br>4. 不是字符数、tokenizer 输入长度或模板长度；本首版不执行文本编码。 |
| --source-image-size | options | 可选 | 指定源图尺寸，可按 source 重复传入；只接受尺寸，不接受路径或像素。仅 editing kind 可用。<br>1. 类型：Tuple[Int, Int]（`HEIGHT WIDTH`）。<br>2. 取值范围：两个正整数。<br>3. 默认值：无。 |
| --sample-step | options | 可选 | 指定执行 N 次相同 Transformer workload iteration 的数量。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`。 |
| --use-cfg | options | 可选 | 启用 video-style 的 classifier-free guidance workload 近似。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --dtype | options | 可选 | 指定模型计算数据类型。<br>1. 类型：Str。<br>2. 参考值：`float16`、`float32`、`bfloat16`。<br>3. 默认值：`float16`。 |
| --remote-source | options | 可选 | 指定远端模型来源；参与 exact pair 匹配。<br>1. 类型：Str。<br>2. 参考值：`huggingface`、`modelscope`。<br>3. 默认值：`huggingface`。 |
| --quantize-linear-action | Quantization Options | 可选 | 指定线性层量化方式。<br>1. 类型：Str。<br>2. 参考值：`DISABLED`、`W8A16_STATIC`、`W8A8_STATIC`、`W4A8_STATIC`、`W8A16_DYNAMIC`、`W8A8_DYNAMIC`、`W4A8_DYNAMIC`、`FP8`、`W4A4_MXFP`、`W4A8_MXFP`、`W8A8_MXFP`、`HIF8`。<br>3. 默认值：`DISABLED`。<br>4. 取值大小写及下划线/连字符写法均可，例如 `W8A8_DYNAMIC` 与 `w8a8-dynamic`、`DISABLED` 与 `disabled`。 |
| --mxfp4-group-size | Quantization Options | 可选 | 指定 MXFP4 量化的 group size。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`32`。 |
| --quantize-attention-action | Quantization Options | 可选 | 指定 attention 计算量化方式。<br>1. 类型：Str。<br>2. 参考值：`DISABLED`、`INT8`、`FP8`、`HIF8`。<br>3. 默认值：`DISABLED`。<br>4. 取值大小写及下划线/连字符写法均可，例如 `DISABLED` 与 `disabled`、`INT8` 与 `int8`。 |
| --compile | Optimization Options | 可选 | 在仿真前编译主 transformer。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 使用 `dynamic=False, fullgraph=True`；启用 DiT cache 时，cache transformer 使用相同策略。 |
| --compile-allow-graph-break | Optimization Options | 可选 | 允许编译期间发生 graph break。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 会将主 transformer 和 DiT cache transformer 的编译方式改为 `fullgraph=False`。 |
| --num-devices | Parallel Options | 可选 | 指定参与分布式仿真的总设备数。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`。<br>4. 必须等于 `--ulysses-size`（启用 `--cfg-parallel` 时为 `2 * --ulysses-size`）。旧名 `--world-size` 仍可解析。 |
| --ulysses-size | Parallel Options | 可选 | 指定 Ulysses 并行规模。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`。 |
| --cfg-parallel | Parallel Options | 可选 | 启用 CFG 并行策略。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。<br>4. 仅在 `--use-cfg` 下启用，此时 `--num-devices` 必须等于 `2 * --ulysses-size`。 |
| --dit-cache | Cache Options | 可选 | 启用 DiT block cache。<br>1. 类型：Bool。<br>2. 取值范围：开关参数。<br>3. 默认值：`False`。 |
| --cache-step-range | Cache Options | 可选 | 指定启用 cache 的采样步范围。<br>1. 类型：Str。<br>2. 格式：`start,end`，闭区间。<br>3. 默认值：`None`。<br>4. 设置 `--dit-cache` 且 `--cache-step-interval > 1` 时必填。 |
| --cache-step-interval | Cache Options | 可选 | 指定 cache 更新步间隔。<br>1. 类型：Int。<br>2. 取值范围：正整数。<br>3. 默认值：`1`，表示不启用 cache 更新复用。 |
| --cache-block-range | Cache Options | 可选 | 指定启用 cache 的 block 范围。<br>1. 类型：Str。<br>2. 格式：`start,end`，左闭右开。<br>3. 默认值：`None`。 |
| --chrome-trace-file | options | 可选 | 指定 Chrome trace JSON 输出路径，用于导出性能时间线。<br>1. 类型：Str。<br>2. 取值范围：文件路径。<br>3. 默认值：`None`。<br>4. 仅在 Runtime 成功后生成。旧名 `--chrome-trace` 仍可解析。 |

> **说明：** 当前已支持 FLUX.1-dev 与 Qwen-Image-Edit（`Qwen/Qwen-Image-Edit`、`Qwen/Qwen-Image-Edit-2509`、`Qwen/Qwen-Image-Edit-2511` 三个子版本）的去噪 workload 仿真。
> **限制：** Qwen-Image-Edit 当前不支持 Ulysses 序列并行（`--ulysses-size > 1`），对应输入 sharding 尚未实现；传入 `--ulysses-size` 大于 `1` 时仿真会在 Runtime 前以 Qwen-specific 错误失败，不会回退到非并行路径。

运行 `python -m cli.inference.image_generate --help` 查看详情。
