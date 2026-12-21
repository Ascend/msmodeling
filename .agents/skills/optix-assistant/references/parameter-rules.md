# 参数推荐规则

本文档记录第一版启发式规则。规则面向首次使用用户，优先保守、稳定、可解释。

## 通用规则

- 默认 benchmark：`ais_bench`（昇腾生态最常用；**仍须询问用户确认**，选择准则见 `benchmark.md`）。
- 核心约束：`DP * TP * PP == world_size`。
- 首次寻优优先推荐 `DP * TP * PP == world_size`，即尽量用满卡。
- TP 从 `world_size` 的因子中选择，同时要求能整除 `num_attention_heads`。
- 单机场景首次寻优默认 PP 为 1；多机场景或模型很大时再考虑 PP。
- 根据模型 config、单卡显存、TP、dtype 和业务 token 长度估算 KV cache 容量。

## MindIE 字段

首次寻优推荐字段：

- `max_batch_size`：根据 KV cache 容量估算。
- `max_prefill_batch_size`：`max_batch_size` 的比例；TTFT 优先时更低，吞吐优先时更高。
- `max_prefill_token`：覆盖首次寻优业务负载的 prefill token 压力。
- `max_queue_delay_microseconds`：TTFT 优先时更低，吞吐优先时更高。
- `support_select_batch`：TTFT 优先时关闭，吞吐或均衡场景开启。
- `prefill_time_ms_per_req`、`decode_time_ms_per_req`：作为可搜索调度参数。
- `max_preempt_count`：按 `max_batch_size` 的比例生成，首次寻优保持较低范围。
- `prefill_policy_type`、`decode_policy_type`：使用 optimizer 已支持的枚举候选 `[0, 1, 3]`。
- `tp`、`dp`：作为并行参数；`dp` 默认由 `world_size / tp` 派生。
- `moe_ep`、`moe_tp`：仅在模型为 MoE 或 config 中存在专家数信息时推荐，`moe_tp` 由 `moe_ep` 派生。
- `CONCURRENCY`、`REQUESTRATE`：`ais_bench` 压测负载参数。

MindIE 第一版默认 PP 为 1，除非用户确认自己的配置里有 PP 字段。因此脚本输出的约束说明统一写作 `DP * TP * PP == world_size`；在未显式配置 PP 的场景下，TOML 约束默认等价为 `$dp * $tp == $NPU_COUNT`。

## vLLM 字段

首次寻优推荐字段：

- `MAX_MODEL_LEN`：固定为 `input_len_max + output_len_max`，并受模型最大上下文限制。
- `MAX_NUM_SEQS`：根据 KV cache 容量估算。
- `MAX_NUM_BATCHED_TOKENS`：与输入长度和 `MAX_NUM_SEQS` 联动。
- `TENSOR_PARALLEL_SIZE`：选择能整除 attention heads 的 world_size 因子。
- `PIPELINE_PARALLEL_SIZE`：首次单机场景固定为 1；多机或大模型再考虑增加。
- `DATA_PARALLEL_SIZE`：派生固定值；只有用户当前 vLLM 启动模式支持时才接入命令。
- `GPU_MEMORY_UTILIZATION`：保守范围 `0.85-0.92`，降低首次启动 OOM 风险。
- `BLOCK_SIZE`：KV cache block size 候选，建议用本机 `vllm serve --help` 确认可用枚举。
- `ENABLE_PREFIX_CACHING`：presence flag，首次推荐使用 vLLM 默认值，不纳入搜索，也不显式传参。
- `ENABLE_CHUNKED_PREFILL`：presence flag，首次推荐使用 vLLM 默认值，不纳入搜索，也不显式传参。
- `COMPILATION_CONFIG`：字符串枚举，默认空值；确认环境支持后可加入 cudagraph 编译配置候选。
- `CONCURRENCY`、`REQUESTRATE`：`ais_bench` 压测负载参数。

presence flag 字段需要谨慎处理。vLLM 已有模型感知默认值的 flag 默认不写入 `vllm.command.others`；需要强制启用的 discovery flag 直接写字面量；需要搜索的字符串枚举才使用 `$COMPILATION_CONFIG` 这类占位符。

## vLLM Help Discovery 字段

当 `discovery.enabled = true` 且提供 `vllm_help_text` 或 `vllm_help_text_path` 时，脚本会额外扫描 help 输出。当前支持的可选追加规则：

- help 包含 `--max-num-partial-prefills` 且业务有长 prefill 时，追加 `MAX_NUM_PARTIAL_PREFILLS`。
- help 包含 `--long-prefill-token-threshold` 且业务有长 prefill 时，追加 `LONG_PREFILL_TOKEN_THRESHOLD`。
- help 包含 `--disable-chunked-mm-input` 且 `model.is_multimodal = true` 时，追加固定 flag `DISABLE_CHUNKED_MM_INPUT`。
- help 包含 `--enable-expert-parallel` 且模型为 MoE 时，追加固定 flag `ENABLE_EXPERT_PARALLEL`。

追加字段会标记 `source = "vllm --help"` 和 `optional = true`，并在 `result.discovery.added_parameters` 中列出。

## Benchmark 影响

benchmark 类型会影响 benchmark 侧 target field 和性能指标解释，但不应该覆盖基于硬件和模型推导出的服务侧参数范围。

用户未指定 benchmark 时输出 `ais_bench` 字段（默认值；**流程上仍须询问确认**，见 `benchmark.md`）。

## 启动命令发现

用户提供的启动命令是可运行骨架，不是完整搜索空间。对 vLLM，help 输出可能发现模型相关的可选参数。除核心首次寻优字段外，发现到的额外参数默认保持固定或作为可选候选。

## 输出交接规则

脚本输出同时服务三类消费方：

- 用户阅读：看 `recommendations` 和 `toml_snippet`。
- agent 总结：看 `assumptions`、`constraints`、`discovery`。
- 配置写入应用（optix-assistant）：看 `config_skill_handoff`。

`config_skill_handoff.apply_commands` 只生成当前 `config_writer.py`（optix-assistant `scripts/`）CLI 能表达的命令：每条写命令为
`python <SKILL_ROOT>/scripts/config_writer.py --config <path> --target-field engine=<engine> name=<NAME> config_position=<Z> dtype=<D> [value=<V>] [min=<MIN>] [max=<MAX>] [dtype_param=<json>]`，
且只对**引擎段**（mindie/vllm）生成（`--target-field` 的 `engine` 只接受引擎段）。vLLM 服务参数自 `#825` 起是 `run` 字段，由字段模型渲染成 `--kebab-case`（`Scheduler.update_data_field`），**不再需要** `--flag $NAME` 两步接线，写命令也不再带 `--cli-arg`，避免双写。`ais_bench` 相关字段（含 CONCURRENCY/REQUESTRATE 等 scheduler env）保留在 `target_fields` 和 `notes` 中，不写入 `toml_snippet` 的 target-field 块、也不生成写命令，因为当前 Settings loader 对 `ais_bench` target field 的处理存在兼容风险。

**dtype 变更必须先删后建**：`--target-field` 对已有字段只做同类型更新；跨类型重定义（如 int → enum）会被拒绝（exit 2），须先用 `--remove-target-field engine=<engine> name=<NAME>` 删除旧定义，再以完整新定义（`dtype` 及其配套键 `min`/`max` 或 `dtype_param`，加 `value`/`config_position`）重新 upsert。merge 语义不会清理未显式传入的旧键，直接换 dtype 会残留 `min`/`max`/`dtype_param` 并写出矛盾定义。同一条命令里同名同时传 `--remove-target-field` 与 `--target-field` 会做**原位整体替换**（保留声明顺序，新定义独占全部键），可一条命令完成重建。

**target_field 引用与声明顺序**：依赖型 dtype（`dtype_param` 引用的 target 须存在于同引擎 `target_field`）——`ratio`/`share` 的 `dtype_param` 是 target name；`factories`/`times`/`le_enum` 是 `dtype_param.target_name`；`ternary_factories`/`ternary_times` 是 `dtype_param.target_names`。缺失 target 时运行时会静默算错或报错（ratio 保留原比例、factories/times 索引失败、le_enum 回退最小值），因此写盘会拒绝**本次编辑新增**的悬空引用（exit 2）；同命令重建 target（或用 `--remove-target-field` 一并移除依赖方）后最终态自洽即放行。`le_enum` 额外要求 target 声明在其之前（运行时按已处理前缀查找），因此不支持顺序的跨命令先删后加，须用上面的同命令原位替换；其他依赖型 dtype 不要求顺序。`--check`/`--check-only` 会全量报告既有配置中的悬空引用与顺序违规（含手工改坏的历史配置）。

## 运行中新增字段（agent 模式）

`config.toml` 自 Round 0 装配完成后冻结，运行期间不得修改；`--target-field` 仅用于 Round 0 装配与 config 模式。`context.search_space` 是运行期参数定义的唯一事实源，执行器按它装配引擎参数与环境变量。

- 新增字段（**env 类与 run 类一致**）：写回 `context.search_space.parameters`，定义必须完整（`name`/`config_position`/`dtype`/`default`，enum 附 `choices`，int/float 附 `min`/`max`）；run 类的 `name` 必须是引擎真实参数名（与 `--flag` 对应），校验器对照引擎 `--help` 核验。回填后先执行 `validate_candidates.py` 且退出 0，再生成候选。
- 已有字段调整搜索范围：更新该条目的 `min`/`max`/`choices`/`default`，在 `candidates_analysis` 记录依据，校验退出 0 后生效；TOML 登记的初始范围不构成运行期边界。
- TOML 中标记 `constant` 的参数保持钉死：context 条目必须维持 `constant`/`default`/`min`/`max`（enum 为 `choices`）等于该值，校验器拒绝任何解冻。
- 终止当前 run 重新装配仅适用于 R0 级事实变更（benchmark 工具、负载形态、引擎或模型更换）；参数增删与范围调整一律走本节流程。

完整维护规则见 `../workflows/data-analysis.md`「每轮搜索空间」。
