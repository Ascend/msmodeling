---
title: 量化策略选项（模块共用）
description: 量化三参数的取值表、DISABLED 的准确语义、源端量化事实与 KV dtype 到推荐值的推导，供 throughput_optimizer / text_generate 复用
status: stable
last-updated: 2026-12-30
depends-on:
  - common-rules.md
---

# 量化策略选项（模块共用）

量化相关的 3 个参数独立确认。推荐值来自**已确认的源端事实**（下文两张对照表）；事实未确认时先解析或向用户收集，不猜测，也不盲用 registry 默认。

> **选项数超过客户端单次上限时**：先展示完整选项表，再用可用交互工具给出常用选项（其余值由用户填写）；交互形式遵循 dialog-flow.md §一。

---

## 参数清单

| 参数 | 含义（registry help） | 完整取值 | 常用候选 | registry 默认 |
|---|---|---|---|---|
| `--quantize-linear-action` | Quantize all linear layers | 12 个，见下 | `W8A8_DYNAMIC` / `W4A4_MXFP` / `DISABLED` | `W8A8_DYNAMIC` |
| `--quantize-non-expert-linear-action` | Separate quantization type for non-expert linear layers；routed MoE experts 取 `--quantize-linear-action` | 同上 | `DISABLED` / `W8A8_DYNAMIC` / `W4A4_MXFP` | `DISABLED` |
| `--quantize-attention-action` | Quantize the KV cache | 6 个，见下 | 按「源端 KV dtype → #28」表给出 | `DISABLED` |

---

## DISABLED 的准确语义（两个参数不同，禁止混用）

- `--quantize-linear-action DISABLED`：不注册任何线性层量化，两个线性参数都 DISABLED 时全部线性层保持原始精度。**源端确认为未量化时必须显式给出本值**——省略会命中 registry 默认 `W8A8_DYNAMIC`，把全部线性层切到 W8A8
- `--quantize-non-expert-linear-action DISABLED`：**不注册非专家覆盖**。非专家层（attention 投影、dense MLP、shared experts）落入 `--quantize-linear-action` 的全局模式，不是「非专家层排除在量化外」（`tensor_cast/core/quantization/config.py::create_quant_config`：全局模式 `layers.*` 覆盖所有线性层，非专家模式只有非 DISABLED 时才注册并优先命中）
- 两个模型级例外：`deepseek_v4` 在全局 `W8A8_DYNAMIC` 下非专家层按 W8A8 PER_SAMPLE 量化；`kimi_k3` 的模型级补丁让 DISABLED 表现为真排除
- `lm_head` 默认不量化（text_generate 可用 `--quantize-lmhead` 打开）
- 「只量化 routed experts」用两个 action 参数组合不出来（全局量化会连带非专家层）。text_generate 可用 `--quantize-config` 按权重名逐项覆盖（JSON，可对非专家层写 `DISABLED`；要求 PP=1、speculative 只支持 MTP）；throughput_optimizer 没有这个入口，标为不支持并警告

---

## 源端量化事实 → #25 / #26 推荐值

**哪些输入能判定「模型未量化」**（上游事实）：

| 输入信号 | 能否判定 | 说明 |
|---|---|---|
| recipes 选中 variant 的 `precision` 为 `bf16` / `fp16` | 能，未量化 | 量化 variant 用 `int8` / `int4` / `mxfp8` / `mxfp4` / `fp8` |
| checkpoint 无量化元数据（`config.json` 无 `quantization_config`，目录无 `quant_model_description.json`） | 能，未量化 | 唯一可靠判据；仅凭命令行通常拿不到 |
| `--dtype bfloat16` / `float16`，且无 `--quantization` | **不能** | dtype 与权重量化无关，W8A8 的 variant 也这么写。注意 `--dtype` 还承担计算/权重精度语义，目标无对应参数、按 checkpoint dtype 建模——核对与警告规则见 common-rules §三 |
| 无 `--quantization` | 不能推断未量化 | 量化由 checkpoint 元数据自动识别 |
| 有 `--quantization ascend` | 能判定已量化（ModelSlim），定不了格式 | 只是开关；格式在 checkpoint 的 `quant_model_description.json` |
| recipes `precision` 为 `int8` 等 | 能判定已量化，定不了唯一格式 | `int8` 同时覆盖 W8A8 与 W8A8C8，精确格式看 `label` / `model_id` |

推荐值：

| 源端确认事实 | #25 全局 | #26 非专家 | 说明 |
|---|---|---|---|
| 未量化（BF16 / FP16 权重） | `DISABLED`（**必须显式写出**） | `DISABLED` | 省略 #25 即 W8A8 |
| 全部线性层同一量化格式 | 对应枚举值 | `DISABLED` | 非专家层沿用全局 |
| 非专家层与专家层格式不同 | 专家层的格式 | 非专家层的格式 | 用 #26 覆盖 |
| 仅专家层量化、非专家层保持浮点（逐层描述里非专家为 `FLOAT`） | 待确认 | 待确认 | 两个 action 组合不出「非专家不量化」，见上文 |
| 只有 `--quantization ascend`，格式未知 | 待确认 | 待确认 | 结合 checkpoint 元数据确认，确认不了就向用户收集 |

**上游格式名与目标枚举的名称对应**（按名称与位宽对应，数值等价未逐一验证；标「待确认」的不得直接产出）：

| 上游（vLLM-Ascend 可识别） | 目标 `--quantize-*-action` |
|---|---|
| `W8A8` | `W8A8_STATIC` |
| `W8A8_DYNAMIC` | `W8A8_DYNAMIC` |
| `W8A16` | `W8A16_STATIC` |
| `W8A8_MXFP8` | `W8A8_MXFP`（CLI 别名 `MXFP8`） |
| `W4A8` | `W4A8_STATIC` |
| `W4A8_MXFP` | `W4A8_MXFP` |
| `W4A4` 的 MXFP4 | `W4A4_MXFP`（CLI 别名 `MXFP4`） |
| `W4A16`、`W4A16_MXFP4`、`W8A8PDMix`、`W8A8_FP8`、FlatQuant / Laos 的 `W4A4`、FP8 block | 待确认（目标无同名枚举） |

---

## 源端 KV dtype → #28 推荐值

`--quantize-attention-action` 在目标里同时决定 KV 存储 dtype 与 attention 计算路径：`INT8` / `FP8` 把 K/V 入缓存前量化、query 也量化并走量化 attention；`MXFP8` / `MXFP4` 把 query 与 K/V 按 32 元素块动态量化；`HIF8` 只改存储，query 用 BF16 计算。不映射时 KV 按模型工作 dtype（来自 HF config，缺省回退 FP16）建模。

| 源端 `--kv-cache-dtype` | #28 推荐 | 上游在 NPU 上的行为 | 与目标的差异 |
|---|---|---|---|
| `auto`（默认）或未出现 | `DISABLED` | 跟随模型 dtype | 无 |
| `fp8` | `FP8` | 1 字节存储；需要量化权重与 FP8 attention 硬件（A5 系列）。MLA 上 query 也量化，GQA 的 C8 路径 query 保持浮点 | 存储一致；计算路径因模型而异，标近似 |
| `int8` | `INT8` | A2 / A3 使用；QFA INT8 路径 K/V/Q 全量化，C8 路径 query 保持浮点 | 存储一致；计算路径视配方而定，标近似 |
| `mxfp8` | `MXFP8` | FP8 载荷 + 32 元素块 E8M0 scale，量化 attention | 路径接近，标近似 |
| `mxfp4` | `MXFP4` | 4-bit 块 scale | 路径接近，标近似 |
| `hif8` | `HIF8` | uint8 存储，query 也量化 | 目标只改存储，标近似 |
| `fp8_e4m3` / `fp8_e5m2` | 无 | 通用 NPU 后端不处理，只出现在模型专属代码 | 保留事实并警告 |
| `turboquant_*` / `octave_*` / `*_per_token_head` 等 | 无 | 4-bit 或其他平台的专用布局 | 保留事实并警告：KV 显存与带宽估计偏大 |

模型级限制（命令校验或运行期报错）：`deepseek_v41` 不接受任何非 `DISABLED` 值；`mimo_v2_flash` 与 `minimax_m3` 族不支持 `HIF8`；`attention-backend=block_sparse_attention` 要求 `DISABLED`。

---

## 完整选项说明

### quantize-linear-action / quantize-non-expert-linear-action（12 选项）

registry 默认分别为 `W8A8_DYNAMIC` 与 `DISABLED`；导入时的推荐值以上文的推荐值表为准。

| 选项 | 说明 |
|---|---|
| `DISABLED` | 不量化（全局参数上是原始精度；非专家参数上是不注册覆盖） |
| `W8A16_STATIC` / `W8A8_STATIC` / `W4A8_STATIC` | 静态量化 |
| `W8A16_DYNAMIC` / `W8A8_DYNAMIC` / `W4A8_DYNAMIC` | 动态量化（`W8A8_DYNAMIC` 是 vllm-ascend ModelSlim 的常见对应，也是 registry 默认） |
| `FP8` | FP8 量化 |
| `W4A4_MXFP` | 权重与激活都是 MXFP4（CLI 仍接受旧名 `MXFP4`）；触发 `--mxfp4-group-size` |
| `W4A8_MXFP` | MXFP4 权重 + MXFP8 E4M3 激活；组大小固定 32，不触发 `--mxfp4-group-size` |
| `W8A8_MXFP` | MX 块缩放 FP8（E8M0 block scale，group size 固定 32）；CLI 仍接受旧名 `MXFP8`，**不触发** `--mxfp4-group-size` |
| `HIF8` | HIF8 存储 + BF16 attention 计算 |

### quantize-attention-action（6 选项）

| 选项 | 说明 |
|---|---|
| `DISABLED` | 不量化 KV（registry 默认） |
| `INT8` | KV 以 INT8 存储，K/V/Q 量化后走量化 attention |
| `FP8` | KV 以 FP8（E4M3）存储，K/V/Q 量化后走量化 attention |
| `MXFP8` | FP8 载荷 + 32 元素块 E8M0 scale，query 与 K/V 动态块量化 |
| `MXFP4` | 4-bit 载荷 + 块 scale |
| `HIF8` | HIF8 存储 + BF16 attention 计算 |

`DISABLED（registry 默认）` 为缺省推荐；源端带 KV dtype 时按「源端 KV dtype → #28」表覆盖。

---

## 条件依赖：mxfp4-group-size

**仅当 `quantize-linear-action` 或 `quantize-non-expert-linear-action` 选了 `W4A4_MXFP` 时收集**。该参数是三个 MX 取值共用的：`W8A8_MXFP` 与 `W4A8_MXFP` 要求组大小固定为 32，所以这两个取值之一出现在任一线性参数里时，本参数只能取 `32`（选 64 / 128 会在运行期报错，`tensor_cast/model_config.py`）。

| 选项 | 说明 |
|---|---|
| `32` | registry 默认 group size |
| `64` | 中等 group size |
| `128` | 大 group size |

> `W8A8_MXFP` 的 group size 固定为 32，无对应 CLI 参数，不触发本参数。

---

## 设备能力门禁

`FP8` 与 MX 系列（`W4A4_MXFP` / `W4A8_MXFP` / `W8A8_MXFP`）需要所选 `--device` 具备对应的 MMA 能力，否则命令过不了 registry 校验（`linearQuantMma`）：A3、A2 系列不支持，850 / 850E / 950 / 350 系列支持。该门禁只查两个线性参数；`HIF8` 与 `--quantize-attention-action` 不在校验内，能通过命令校验但可能在仿真运行期报错。换设备后须重新确认。

设备与量化要联动确认：候选设备里的 `ATLAS_800_A3_752T_128G_DIE` 与 `ATLAS_800_A3_560T_128G_DIE` 属于 A3，不支持 FP8 与 MX，选了这些量化取值就要换成 `ATLAS_850_486T_128G` 等支持的设备。

---

## 模块复用说明

| 模块 | 使用参数 |
|---|---|
| throughput_optimizer | 完整使用 3+1 个参数 |
| text_generate | 复用 3 个量化参数；mxfp4-group-size 按需；`--quantize-config` 仅本模块有 |
| 其他模块 | 引用本文件，不重复定义 |
