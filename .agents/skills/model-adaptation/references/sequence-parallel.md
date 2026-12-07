# Sequence Parallel 模型适配与排障经验

由于SP适配和模型结构强相关，agent改写经常犯错误，所以写了这份参考文档。本参考以当前仓库实现为事实源，并参考 2026-03 至 2026-07 的 SP 从零实现与排障会话记录，覆盖开启方式、pass 工作原理、常见坑、DFX 图日志调试法、回归测试写法和联动特性。历史结论与当前代码冲突时，以当前代码为准。

## 如何开启 SP

- `--compile --compilation-config enable_sequence_parallel`

## SP Pass 工作原理要点

以 `text_generate --compile` 的单 stage 前向为例，TensorCast 的调用栈如下。

```text
cli.inference.text_generate.main()
└─ ModelRunner.run_inference()
   └─ 编译后的模型 forward()
      └─ TorchDynamo 调用 TensorCast 后端
         └─ CompilerBackend.__call__()
            └─ CompilerBackend.compile()
               └─ AOT Autograd 前向编译回调 compile_inner()
                  └─ CompilerBackend.rewrite_before_freezing()
                     ├─ apply_pattern_match_passes()     先将 aten 子图融合为 TensorCast norm/op
                     └─ apply_sequence_parallel_pass()   仅在 enable_sequence_parallel 开启时调用下游
                        └─ GraphTransformObserver.apply_gm_pass()
                           └─ SequenceParallelPass.__call__()
```

后端入口在 [compile_backend.py](../../../../tensor_cast/compilation/compile_backend.py)，SP 改写实现在 [sequence_parallel_pass.py](../../../../tensor_cast/compilation/passes/sequence_parallel_pass.py)。关闭 SP 时，后端跳过 SP 改写。

SP的基本原理是实现`all_reduce -> reduce_scatter + all_gather`通信转换，根据不同的模型结构有不同的实现方式。

### 1. 普通 SP：分别支持 Dense 与 MoE 模型

- Dense 模型分3阶段改写
```text
  P1: all_reduce -> [region_begin?] -> rms_norm / add_rms_norm => reduce_scatter -> [...] -> norm -> all_gather
  P2: [region_begin?(residual) +] all_reduce -> add_rms_norm2 => reduce_scatter -> add_rms_norm2
  P3: getitem[1] + all_reduce[/view] -> add -> [region_end -> copy*] -> norm => reduce_scatter + residual -> add -> ... -> norm -> all_gather
```
- MoE 模型在 P1/P2/P3 基础上增加 `MoeLocalTokenRewriter`。
```text
  local hidden
  ├─ all_gather → view → TP slice ───────────────────→ expert 输入
  └─ local view → gate projection → all_gather
                                  → TP slice → top-k → 路由权重与索引

  expert 输入 + 路由结果 → routed/shared experts
                        → 原有 exit all_gather → 新增 reduce_scatter
                        → local MoE 输出
```
- MoE 的 gating 锚点 `_MOE_TOPK_OPS`，适配新模型时先核对 DFX 图中的实际 gating op，再决定扩展锚点或增加模型侧等价 op。
- MoE 外部 local-token 域和内部 EP dispatch/global routed-token 域必须分开理解。gate、shared expert、routed expert 以及 MoE enter/exit 的 gather、slice、reduce-scatter不能仅凭一个外部 shape 合并判断。
- MoE 输出回到下一层 attention 时存在两类边界：完整展开图通常是 `add_rms_norm2 → getitem(0)`，repetition 图可能是 `region_end → copy_region_v2 → region_begin → rms_norm`。两类 normalized output 都必须恢复 full token；对单输出 norm 插入 all-gather 后，还要把 attention 分支中已被 local 传播改写的 metadata 与静态 view/reshape 恢复为 full token，直到下一个通信边界。

### 2. DSA CP：支持 Sparse MoE 模型

- DSA CP 路径面向带 DSA/MLA sparse attention 模型。`_keep_dsa_attention_local()` 让 attention activation 保持 local-token，`_shard_mla_metadata()` 同步切分 RoPE cache、slot mapping、cache 写回索引等外部 metadata。
- mixed prefill/decode phase 或缺少必要 shape metadata 时，DSA attention 显式回退到 full-token `all_gather`，不能把单份 profile 的 local/full shape 推广到全部阶段。
- DSA attention 后的 `add_rms_norm2` 对 normalized output 与 residual 分别处理：normalized output 按 consumer 恢复 full-token，residual 保持 local，供后续 o-proj、P2 和 Sparse MoE 链继续使用。
- DSA CP、普通 MoE SP 和 repetition replay 共享部分 helper，但 token-domain 语义不同；不能把 DSA CP 简化成普通 Dense/MoE pattern 的别名。

### 3. 仿真器特有的重复图优化

- TensorCast 区别于推理引擎的一项关键特征是重复图优化：相同 decoder layer 不一定在 FX 图中完整展开，而是通过 `_internal_mark_region_begin`、`_internal_mark_region_end`、`_internal_copy_region` / `_internal_copy_region_v2` 保存代表 Region 并重放。
- SP 改写既要修改代表 Region，也要保证 replay boundary 的输入、输出和 template 保持正确的 token-domain。`_internal_copy_region_v2(current_input, output_template, ...)` 的 current input 与 output template 可以具有不同 shape，匹配时必须区分数据边与模板边。
- repetition 开启和 `--disable-repetition` 完整展开图必须具有相同的通信语义与 local/full token 结果。不能为了让某个展开图跑通而绕过 Region 路径，也不能把推理引擎逐层执行的假设直接套到仿真器图上。

### 4. Local token 通过 meta 属性驱动全局改写

- SP 不只在单个算子上替换 all-reduce。它通过 FX `Node.meta["tensor_cast_sp_local"]` 记录 local-token 事实，并结合 `meta["val"]` 中的 shape、`_is_sp_local_value()` / `_is_moe_sp_local_value()` 和 `_mark_local_descendants()` 将 local 状态传播到全图。
- local-token meta 是跨 P1/P2/P3、MoE、DSA/MLA 和 repetition boundary 的全局数据流证据。view/reshape 静态 shape、attention metadata、norm 两个输出以及通信边界必须随该证据一致改写。
- snapshot 中的 meta 可能仍是 full-token；遇到这种情况应使用结构依赖、代表通信输出推导的目标 local shape或专用 replay helper 补充证明，不能重复执行 rewriter 来等待 meta 收敛。

### 5. PP+SP 跨边界修改

- SP pass不感知跨stage token-domain，仿真器的方法是通过增加专用all_gather算子感知这个场景。没有使用meta属性传递token-domain，因为meta属性属于Node类，模型侧all_gather还是torch.Tensor类。

```text
模型侧PP边界加专用all_gather
PP recv(local) → AllGather → full hidden ┬→ full input norm → attention → o_proj → ReduceScatter ┐
                                         └→ full residual ────────────────────────────────────────┴→ add_rms_norm2
                                                                                                    local / full 混用

SP pass调整all_gather位置
PP recv(local) → local hidden ┬→ local input norm → AllGather → attention → o_proj → ReduceScatter ┐
                              └→ local residual ────────────────────────────────────────────────────┴→ add_rms_norm2
                                                                                                       两路均 local
```

- DFX 验证应核对 PP payload 和接收端 hidden-state placeholder 都保持 local，最终图中专用算子已消除，普通 gather 在首层 input norm 后恢复 full token。

## Rewriter 强约束
Agent改代码时需要满足如下强约束。

- **强约束：不得修改 `SequenceParallelPass` 中 rewriter 的执行顺序。**顺序必须严格保持为 `P1 → P2 → P3 → MoeLocalTokenRewriter`。不得为了传递 local metadata 将 MoE 提前到 P2/P3 之前，也不得在 P2 处理中穿插执行 MoE；依赖问题必须在对应 rewriter 内通过结构匹配、snapshot 信息或等价的局部判断解决。
- **强约束：一次 `SequenceParallelPass` 执行中，每个 rewriter 只能调用一次。**禁止用重复调用同一个 rewriter 的方式形成 fixed-point，禁止在循环、callback 或收尾阶段再次调用 `_p1_rewriter`、`_p2_rewriter`、`_p3_rewriter` 或 `_moe_rewriter`。修改后必须检查入口保持一行一次调用，并用回归测试证明单次改写覆盖目标图。

## 常见坑清单

1. **FX 插入点顺序**：`all_gather` 引用 norm 节点时必须单独 `inserting_after(norm_node)`，不能和 `reduce_scatter` 共用 `inserting_after(comm_node)` 块，否则报 "used before it has been defined"；`getitem` 要与消费它的节点放同一 with 块。
2. **共享 comm_node 被删两次**：一个 `all_reduce → marker` 同时喂 `rms_norm` 和 `add_rms_norm2` 两个 pattern 时，第一个 pattern 删掉 all_reduce 后第二个的参数变 None。轻量防护：插入 `reduce_scatter` 前先检查 `marker_node.args[0]` 是否已是 reduce_scatter，是则跳过插入、只做 all_gather。
3. **`add_rms_norm2` 返回 tuple** `(output, residual)`：all_gather 不能直接吃 tuple，必须 `operator.getitem(norm_node, 0)`；原图已有的 `getitem(norm, 1)`（residual）**不能**替换成 all_gather（否则 `getitem(all_gather, 1)` 越界）；替换 users 的循环要排除刚创建的 getitem，避免自引用循环依赖；residual 下游与 full-shape all_reduce 相加会触发 `Eq((s0//2), 2*((s0//2)))` 形状不匹配，output 和 residual 要分别处理。
4. **性能模型联动**：`tensor_cast.reduce_scatter` 和 `tensor_cast.all_gather` 已注册到 `tensor_cast/performance_model/comm_analytic.py` 的 `process_op`。Profiling database 未命中时，默认回退到解析性能模型，由解析通信模型估算这两个算子。
5. **MoE P2 不直接校验 residual local 性**：当前 `_p2_moe_match` 只结构化匹配通信侧，这是 snapshot 批量匹配的实现约束，不代表任意 residual 都安全。`_rewrite_moe` 会在 reduce-scattered value 位于 residual slot 时交换 `add_rms_norm2` 前两个输入，并通过 `_is_moe_p3_tail`、`_is_p2_chain_tail`、`_is_moe_residual_add` 选择哪些 residual 保持 local。修改此处时不能简单照搬 dense 的即时 metadata 校验；应增加结构链证明或在批量改写后验证两输入 token shape，并包含 full-token residual 负向测试。
6. **CI gate 坑**：CI 用 `-m 'not npu and not nightly and not network'` 过滤，若测试文件全是 `@pytest.mark.nightly` 会导致 0 用例被选中、pytest 返回 exit code 5（no tests ran）→ gate 判失败。新增 SP 用例时必须有一个非 nightly 的 TestCase。
7. **view/reshape 只能改 sequence 轴**：不能用 `[local_tokens if dim == full_tokens else dim for dim in shape]` 按维度值批量替换；hidden size、专家数等维度可能与 `full_tokens` 数值相同。复用 `_shard_dim(node)`：二维 `[tokens, hidden]` 改轴 0，三维 `[batch, tokens, hidden]` 改轴 1；值为 `-1` 的推导轴保持不变。测试至少覆盖 `[1, full_tokens, hidden]` 和“非 sequence 轴恰好等于 `full_tokens`”两种情况。
8. **纯 `all_gather` 子图可能被静默跳过**：`SequenceParallelPass._get_world_size()` 当前只从 `all_reduce.args[2]` 推断 world size。完整模型通常含 `all_reduce`，但只包含 DSA `all_gather` 的孤立 MLA 子图会得到 `ws=0` 并提前返回。调试孤立子图时先检查入口 world-size 证据；若要支持此类图，应让 `all_gather` 的 rank group 也参与推断并补单元测试。
9. **恢复 full token 不能只插通信算子**：local-token 传播会同时修改 `meta["val"]` 和静态 view/reshape 参数。若只在 replay 后的 norm 插入 all-gather，后续仍可能把 `[1, full_tokens, hidden]` reshape 成 `[local_tokens, -1]`，使 attention 或 o-proj 报 reduction/numel 不匹配。恢复逻辑必须沿 attention 分支同步回写 full-token metadata 和 sequence 轴，并在 all-reduce/all-gather/reduce-scatter 处停止。

## DFX 图日志调试法

验证 SP 改写正确性的标准流程：

1. `grep -n "Graph after sequence parallel pass" tc_run_*.log` 定位 dump 区间，`sed -n 'a,bp'` 截取。`tc_run_*.log`是tensorcast的debug日志。
2. `grep -c` 统计 `add_rms_norm2` / `reduce_scatter` / `all_reduce` / `all_gather` 出现次数，和层数对账。
3. 沿 `getitem` / `view` / `mark_region_begin` 追数据流，确认 norm 两输入都来自 reduce_scatter 链路。
4. **metadata 只在已覆盖路径上更新**：当前 pass 使用 `_set_local_token_meta()` 更新已识别的 local descendants、replay value、MLA metadata 等节点，但未触达节点仍可能保留改写前 shape。判断 local/full 一致性时同时检查 runtime 数据流、通信边界和 meta；不能假设所有 meta 都 stale，也不能只相信单个节点的 meta。
5. 分析 MoE SP 时优先查看 `dispatch_ffn_combine_pass` **之前**的展开图。融合后的 `DispatchFFNCombine` 只暴露 fused op 的外部 local-token shape，隐藏了 EP dispatch/combine 和中间通信，不能据此反推 `sequence_parallel_pass` 应如何改写。
6. 对 MoE wrapper逐段核对：gate projection 的输入、router-logits gather/slice、hidden-state gather/slice、exit gather和新增 reduce-scatter必须形成闭环；不能以“删除 wrapper”为验收标准。

## 回归测试写法

- 位置：`tests/regression/tensor_cast/test_sequence_parallel_pass.py`（入口级）和 `tests/regression/tensor_cast/test_sp_pass_unit.py`（单元级）。
- 文件分两个 TestCase：nightly 的原始用例 + 非 nightly 的 regression 用例，保证 CI gate 能选中。
- device 用 `ATLAS_800_A3_752T_128G_DIE`，其 profiling database 在仓库内（`tensor_cast/performance_model/profiling_database/data/`），CI 可直接用，不要改成 TEST_DEVICE。
- 本地模型路径临时替换测完必须恢复为 HF id。
- 修改 MoE/DSA 专用批量匹配后，还要运行既有 dense SP 回归。验证 dense 图的 P1/P2/P3 命中数和通信算子计数保持不变，并确认 MoE/DSA rewriter 均为 0 命中；这比仅增加一份人工构造的“逐字节相同”测试更能覆盖真实编译链路。
- repetition 开启与 `--disable-repetition` 的图必须保持相同的 token-domain 和通信语义。关闭 repetition 后要按完整 decoder 层数核对匹配次数，并检查 residual 没有重复 `all_gather`；历史故障会把 4096 tokens 再扩成 65536。

## 联动特性

已验证的特性：
- **dispatch_ffn_combine**：关闭该特性调试SP，再打开。DFC包含的算子类型变化，SP pass需要自己识别锚点算子，不依赖DFC pass适配。
- **DSA CP**：通过模型结构使能`enable_dsa_cp`,进而变更部分tensor shard行为，主体SP在`sequence_parallel_pass.py`实现。
- **shared_expert_tp / word-embedding-tp row**：开启SP后显存峰值发生变化，有些场景的非法显存值可能和这两个特性相关，可以关闭这两个特性调试SP。
- **PP**：需要开PP时，调通PP后调SP，应按模型 token-domain 决定是否在下一 stage 的模型入口恢复 full-token，而不是在 PP 传输层无条件 all_gather，也不是在 SP pass 感知不同 stage 加 all_gather。

未验证的特性（仿真器验证或者支持后更新文档）：
- **shared_expert_dp**：仿真器和推理引擎没有对等开关，可以比较仿真器未配置这个开关和推理引擎配置这个开关的DFX图确认。
- **PCP**：未实现，比较 PCP 实测时，需单独核对每 rank 的 query 与 KV 域，以及 PCP 通信是否已建模。
- **hybrid attention**：按 attention 类型核对输入输出 token 域与 metadata，仅在发现边界不匹配时做专项修改。Kimi-K3 混用 KDA 和 MLA。最初适配时，所依据的推理引擎发布版本未走原生 SP 模型路径，因此 TensorCast 沿用 FX pass 适配。后续 vLLM-Ascend 实现可在模型 forward 中显式处理 SP，这属于下述 native SP modeling。TensorCast 做 DFX 对账时，应分别检查 KDA 代表层的递归状态和 MLA 代表层的 RoPE、slot mapping 与 KV cache，并验证重复层重放的 token 域。
- **native SP modeling**：若引入推理引擎的原生 SP 模型代码，应先列出 forward 已包含的 chunk、gather、reduce-scatter 及输入输出 token 域，将其映射到 TensorCast 的通信算子和性能属性，再验证 FX pass 是否仍会命中同一边界。验收时对账每处通信的次数与 payload，并检查repetition replay 和 attention metadata 是否沿用正确的 token 域。原理上支持共用一份带并行配置的模型文件。

## 完成标准

- SP 开启后先验证 Prefill 仿真跑通，并按候选通信节点的 sequence/token 轴与 rank group 大小核对整除条件。若目标覆盖 Decode 或混合 batch，再分别验收对应场景。
- DFX 图日志确认预期命中的 norm 链使用 local token，其余边界按消费者要求保持或恢复 full token。
- 新增通信算子已在性能模型 dispatch，profiling database 有数据或有明确兜底说明。
- 回归测试含正向 + 负向用例，且至少一个非 nightly TestCase，`uv run pytest tests/regression/tensor_cast/test_sequence_parallel_pass.py` 通过。
