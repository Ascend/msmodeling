# Draft Runtime Configs 使用说明

## 1 简介

本目录存放 TensorCast 运行时配置中的通用 draft 配置 JSON。Dflash 与通用 DSpark 共用同一套 draft 骨架；默认配置文件为 [`dflash_draft_builtin.json`](./dflash_draft_builtin.json)。模型已适配原生 DSpark draft 时，默认使用原生结构，不加载这份通用配置。

| 项目 | 路径 / 参数 |
| --- | --- |
| 内置默认 | [`dflash_draft_builtin.json`](./dflash_draft_builtin.json) |
| 外部覆盖 | `--draft-model-config-path` → JSON 文件，或指向包含 `config.json` 的目录 |

## 2 快速用法

在 `text_generate` 或 `throughput_optimizer` 中启用投机解码时，需先设置 `--speculative-method`，再按需传入 draft 相关从属参数：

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
- `--query-length` 应不小于 draft block 长度（`block_size = --num-speculative-tokens + 1`；未指定时使用内置 config 默认值 `8`）。
- 自定义 draft 结构时，通过 `--draft-model-config-path` 指向外部 JSON；完整字段说明见下文。

## 3 覆盖优先级

DSpark 未指定 `--num-draft-layers` 和 `--draft-model-config-path` 时：

- 已适配原生 draft 的模型使用模型声明的层数、辅助隐藏状态来源和窗口大小。例如 DeepSeek V4.1-Flash 默认使用原生 3 层 draft，而非通用 Qwen3 draft 骨架。
- 没有原生 draft 适配的模型使用通用配置，默认 6 层。其他模型的 MTP 层数声明不会被当作原生 DSpark 配置。
- 显式指定的 CLI 参数或外部 draft 配置继续优先生效，并接受对应构建器的结构校验；DeepSeek V4.1 原生路径目前仍要求 draft 层数与原生声明一致。

以下配置文件规则适用于通用 draft 路径，以及用户显式提供的外部 draft 配置：

加载 draft 配置时，各字段的最终取值按下面顺序确定；**后一步会覆盖前一步**：

1. **基底**：先读取内置 [`dflash_draft_builtin.json`](./dflash_draft_builtin.json)，或由 `--draft-model-config-path` 指定的 JSON。
2. **CLI 覆盖**：若传入 `--num-speculative-tokens`（`n ≥ 1`）或 `--num-draft-layers`（`> 0`），对应地改写 `block_size`（`block_size = n + 1`）或 `num_hidden_layers`。
3. **主模型对齐（始终生效）**：`hidden_size`、`vocab_size`、`max_position_embeddings` 在运行时强制与 target 主模型一致，JSON 中的同名值会被忽略。

因此，自定义 JSON 通常只需关心 draft 结构字段；主模型维度不必写入，也不应依赖 profile 里的旧值。

## 4 常用字段

完整字段定义请参考 [`dflash_draft_builtin.json`](./dflash_draft_builtin.json)。下表列出自定义 profile 时最常修改的字段：

| 字段 | 内置默认 | 说明 | CLI 可覆盖 |
| --- | ---: | --- | --- |
| `block_size` | `8` | draft block 长度（含 anchor），与 `--query-length` 对齐 | 是，`--num-speculative-tokens`（`n ≥ 1` → `block_size = n + 1`） |
| `num_hidden_layers` | `6` | draft 层数 | 是，`--num-draft-layers`（`> 0`） |
| `layer_types` | 6× `sliding_attention` | 逐层注意力类型：`full_attention` / `sliding_attention`；长度需等于层数 | 否（层数被 CLI 改写时自动同步长度） |
| `dflash_config.target_layer_ids` | `[1,12,24,35,47,58]` | 从 target 抽取 aux hidden 的层号；须非空。`--num-draft-layers` 只改 draft 层数并同步 `layer_types`，**不会**拓充本列表。若 `max(id) >= target.num_hidden_layers`，运行时按主模型层数等间隔重采样；`--num-draft-layers` 超过主模型层数则报错 | 否 |
| `mask_token_id` | `163838` | draft noise 中的 MASK 占位 token；也可写在 `dflash_config.mask_token_id` | 否 |
| `model_type` | `"qwen3"` | draft 模型族；内置栈请保持 `"qwen3"` | 否 |
| `num_attention_heads` | `64` | draft 注意力头数 | 否 |
| `num_key_value_heads` | `8` | GQA 的 KV 头数 | 否 |
| `head_dim` | `128` | 每头维度 | 否 |
| `intermediate_size` | `18432` | draft MLP 中间层宽度 | 否 |
| `hidden_act` | `"silu"` | MLP 激活函数 | 否 |
| `attention_bias` | `false` | QKV / out-proj 是否带 bias | 否 |
| `rms_norm_eps` | `1e-5` | RMSNorm 的 epsilon | 否 |
| `rope_theta` | `50000.0` | RoPE 基频 | 否 |
| `rope_scaling` | yarn 字典 | RoPE 缩放配置 | 否 |
| `sliding_window` | *（可省略）* | sliding attention 层窗口大小；含 sliding 层且未设时默认 `2048` | 否（自动推导） |
| `hidden_size` | — | 隐层宽度 | 否（运行时由主模型对齐） |
| `vocab_size` | — | 词表大小 | 否（运行时由主模型对齐） |
| `max_position_embeddings` | — | 位置 / RoPE 长度预算 | 否（运行时由主模型对齐） |

自定义 JSON 不必包含 `hidden_size`、`vocab_size`、`max_position_embeddings`，也不应依赖 profile 中的旧值。

## 5 自定义 profile

1. 复制 [`dflash_draft_builtin.json`](./dflash_draft_builtin.json)（或按上表结构字段编写最小 JSON）。
2. 按目标模型调整 `block_size`、`num_hidden_layers`、`layer_types`、`dflash_config.target_layer_ids`。
3. 运行时传入 `--speculative-method dflash` 或 `dspark`，并通过 `--draft-model-config-path` 指定 JSON 路径。

```bash
python -m cli.inference.text_generate /data/models/Qwen3-32B \
  --num-queries 4 \
  --query-length 8 \
  --context-length 2048 \
  --decode \
  --device TEST_DEVICE \
  --speculative-method dflash \
  --draft-model-config-path /path/to/my_dflash_draft/config.json \
  --compile
```

## 6 约束与注意

- `--speculative-method` 与 MTP（`--num-mtp-tokens`）互斥；`dflash` / `dspark` 通过 `--speculative-method` 单选。
- 通用 DSpark 复用 draft JSON 骨架；Markov 参数可由 CLI 指定。已注册的 checkpoint 解析器也可声明读取文件中的 Markov/Confidence 参数；显式 CLI Markov 参数优先，无文件声明时仍默认 rank=256、vanilla。

### Kimi MLA DSpark preview

`--draft-model-config-path` 可指向 `Inferact/Kimi-K3.1-Pro-DSpark-preview` 的本地 `config.json`。
入口按 `architectures: ["K3DSparkModel"]` 注册到 `kimi_mla`，构建每层独立 latent cache 的 dense MLA 草稿，
不会根据 `num_key_value_heads` 将它误建为 Qwen3 GQA。配置解析仅消费仿真需要的结构与部署字段。

- 默认采用文件中的层数、特征抽取层、MLA维度、RoPE及Markov/Confidence参数；CLI可覆盖草稿层数、投机窗口和Markov参数。
- 当前支持 BF16、SiLU dense FFN、全上下文 causal attention、sample-from-anchor，以及与主模型同维度/词表的共享embedding和独立draft LM head。
- `sample_from_anchor=true` 时，n步投机使用n个草稿query位置；主模型验证仍为n+1。主模型产生的辅助特征/cache更新与草稿noise长度分开处理，吞吐按接受长度加anchor折算。
- 每层 cache 宽度为 `kv_lora_rank + qk_rope_head_dim`，TP不切latent宽度；MLA草稿接入DCP的按请求整页分配、Q收集和输出归并，使用现有interleave=1所有权口径。
- MLA使用现有非MLAPO投影、dense MLA核心与V恢复成本；主模型CLI线性/attention量化不覆盖草稿。
- 配置不支持的结构应在构建前报错；上游嵌套格式 `DSparkDraftModel` 不属于这一适配。
- 这是性能仿真适配，不加载checkpoint张量做数值推理；主模型辅助特征沿用现有wrapper的建模表达。
- `--num-draft-layers` 不得大于主模型 `num_hidden_layers`。内置 `target_layer_ids`（按 64 层 Qwen3 标定）在主模型更浅时会按层数等间隔重采样，而不是直接报错。
- draft 自有 Linear 不参与 `--quantize-linear-action` 量化。
- `--acceptance-length` 仅用于 `throughput_optimizer` 的 Decode 吞吐折算，不参与 `text_generate` 构图。

## 7 Draft 扩展注册

DSpark 的 MLA 实现位于 `dspark_mla.py`，配置规范化位于 `dspark_config.py`。
无专用解析器时，`attention_type=mla` 或 MLA latent 字段会触发完整的 MLA 字段校验和路由，
不依赖 Kimi 模型名；与 `attention_type=gqa` 冲突或缺少必要字段时明确报错。
`K3DSparkModel` 仅通过薄解析器提供 checkpoint 的后端默认值。
当前 MLA 草稿支持非融合投影后端，`disable_mlapo=false` 明确拒绝，避免将尚未验证的融合路径泛化。
Dense MLA 的 `multihead_latent_attention[_quant|_hif8_kv]_with_lse` 变体额外返回 FP32 LSE；
命名描述输出契约，DCP 的 pack、通信及 combine 仍在核心算子外。原双输出接口保持不变。
`latent_sparse_attention` 则表示 Prefill/Decode 均在 latent 空间执行的 packed-cache 稀疏核心，
不绑定模型名或 DCP；它返回 latent 输出与 softmax max/sum 统计。

`sample_from_anchor` 由公共 DSpark wrapper 消费：显式 true 使用 n 个草稿 query，
false 使用 n+1；未提供时保留原内置 GQA 的 query 数口径。主模型验证窗口始终不变。

`tensor_cast/layers/draft_registry.py` 提供配置解析器和 DSpark 类型注册接口：

- `register_draft_config_parser(architecture, parser)`：按 JSON 的 `architectures` 选择配置归一化函数。
- `register_dspark_family(family, draft_type, wrapper_type)`：按归一化后的 `tensor_cast_draft_family` 选择实现。
  类型路径使用受信任代码中登记的 `module:Class`，构建时才加载，不接受 JSON 指定任意导入路径。

配置加载器 `dflash.py` 只调用通用解析入口；`dspark.py` 只查询类型注册表。
没有家族字段时保留通用 Draft/Wrapper；显式但未注册的家族报错，避免静默套用错误结构。
重复冲突注册及多解析器匹配会报错。

MiniMax 的配置转换与注册位于轻量模块 `minimax_m31_draft_config.py`，由 layers 包初始化登记；
该模块不导入主模型、Draft 基类或 transformations。具体实现仍位于 `minimax_m31_dspark.py`。
新增家族应遵循相同分层，避免在配置加载或基础 Draft 层硬编码模型类型分支。

## 8 嵌套 GQA 草稿配置

Kimi K3.1 的 DSpark GQA 草稿配置随仓库提供。运行仿真时可传入

```text
--draft-model-config-path tensor_cast/runtime_configs/draft_configs/gqa-draft-config.json
```

支持 Speculators 格式的 GQA 草稿 JSON：`transformer_layer_config` 内的 Transformer
结构字段会在加载时展开到顶层，原文件不变。若同一字段在顶层也存在，保留顶层值，兼容原有平铺配置。
`transformer_layer_config` 必须是 JSON 对象。

辅助层列表的读取优先级为：`dflash_config.target_layer_ids`、顶层 `target_layer_ids`、
顶层 `aux_hidden_state_layer_ids`。已有配置及 CLI 覆盖规则保持不变。
`DSparkDraftModel` 嵌套配置中的 Markov 和 confidence head 参数同时用于 DSpark 头部建模；
显式 CLI 头部覆盖仍优先。该格式使用通用 GQA 草稿实现，不会因为 target 是 MLA 模型而改用 MLA 草稿。

`DSparkDraftModel` 的辅助层编号按全局 target 层号解释。当前 PP 构建尚未将这些全局层号
转换为最后一个 stage 的局部层号。`gqa-draft-config.json` 请用于 PP=1。若层号超出
构建时可见的目标模型深度，加载会报错，且不会自动重采样。
GQA 草稿 KV cache 使用模型工作 dtype，与主模型的 FP8 KV 量化隔离。

## 9 Optimizer 的 Decode 历史上下文

PD 分离的 DSpark Decode 搜索在构建模型前传入代表性历史长度：完整输入长度加输出长度的一半。
Prefix cache 命中率不减少 Decode 的可见历史；该设置作用于公共 DSpark 入口，不以 Kimi 模型名为条件。
仅更新当前任务的配置副本，Prefill 和非 DSpark 路径保持原有行为。

历史长度由具体草稿 attention 解释：通用 GQA 和全上下文 MLA 使用完整历史；
MiniMax 的 sliding attention 按每层窗口截断；DeepSeek 原生 DSpark 保留固定大小的环形窗口，
不会因传入长上下文而扩展为全历史 KV。当前目标特征的投影/写入长度与 attention 可见历史长度分开。
