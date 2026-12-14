# TrainCast 训练显存估算

`msmodeling training memory-estimate` 在 CPU 上用 Qwen3.5 Dense 的模型配置构建一个纯文本交叉熵参考步，捕获至反向传播完成。命令不加载权重，也无需 NPU 或分布式进程。

## 快速开始

按项目安装指南安装 msmodeling。模型驱动需要可选的 [TorchTurbo 源码版本](https://github.com/inclusionAI/TorchTurbo/tree/d3e214e170ca92dee5a0a694a811eed31053e525)。在相同的 CPU Python 环境中安装：

```bash
uv pip install setuptools
uv pip install --no-build-isolation "torchturbo @ git+https://github.com/inclusionAI/TorchTurbo.git@d3e214e170ca92dee5a0a694a811eed31053e525"
```

从仓库根目录运行示例。使用已安装的 wheel 时，可把下面的配置目录替换为任意包含公开 Qwen3.5 Dense `config.json` 的本地目录。

```bash
msmodeling training memory-estimate tests/assets/model_config/qwen3_5_6l   --world-size 16 --text-tokens 64 --capacity-budget 64 --output-json train-memory.json
```

## 输出

- `logical_live` 是同一时刻仍存活的请求字节数。
- `allocator_allocated` 和 `allocator_reserved` 分别表示模拟分配器在用和保留的字节数，后者含缓存段。
- JSON 中的 `device_view` 给出参考秩的峰值阶段、峰值构成和捕获结束时的活跃请求。
- 可选的 `--capacity-budget` 按 GiB 声明预算。`capacity_replay` 记录该预算下的请求回放和失败申请。

本参考步为单微批，在一个参考秩上建模 FSDP2。计算图沿用 CPU 参考算子；CANN、通信运行时、推理共存和真实训练输入可能改变设备水位。预算回放适用于当前仿真请求流，实际生产容量与最少卡数需现场配对验收。
