# Agent 使用现场启动脚本寻优

适用场景为已有启动脚本、自定义部署命令、容器或平台管理的服务。Agent 负责读现场、生成输入、执行启动和停止，`scripts/external_trial.py` 负责快照、测量、判优和恢复。控制端使用 Python 3.10+ 标准库，测量端需能执行选定的压测客户端。先按 [Agent 模式选择](agent.md#启动模式选择) 确认交互方式，已有明确选择直接沿用。

## 1. 从现场建立基线

读取用户指定脚本、引用的配置、启动参数和实际进程，找出模型、端口、角色、卡号、资源归属和停止方法。只集中询问无法从现场或用户指令确定的必要信息。把命令形式的部署保存为可复现脚本。用户仅给出 endpoint 时，先确认有可读取的服务身份，再使用 `"files": [], "bindings": {}` 测量基线，仍需提供 `verify`。测量成功后 `status` 返回 `endpoint_only` 并停止，无须占位文件。要调服务参数还需要可执行的变更方式。

在控制节点建立私有工作目录。Agent 将必要的脚本和配置复制到输入目录，保留子目录结构、相对引用和执行权限。检查绝对路径、脚本内部的二次启动和后台进程。命令、快照和日志不得含明文凭据，认证由现场环境注入。探测从 `OPENAI_API_KEY` 读取 Bearer 凭据。Prometheus 采样单独使用 `OPTIX_METRICS_API_KEY`，仅为受信任的指标地址设置。未设置时不发送认证头，重定向时不转发凭据。部署前确认用户允许的机器、设备、维护窗口和清理范围。仅操作本次创建并能按 PID 加启动时间、容器 ID 或平台 UID 核实的实例。

用户只需告知启动方式和可调范围。Agent 读懂脚本调用链、环境变量覆盖顺序及配置引用后，生成运行所需的 `spec.json` 和只读核验命令。优先直接编辑草稿，无需用户提供参数模板或枚举值。下例假设 `start.sh` 从相对路径 `conf/server.json` 加载调度配置，当前每步 token 上限为 8192，张量并行度固定为 1。目标、负载、可调范围和文件路径以现场为准。

```json
{
  "model": "Qwen3-8B",
  "model_path": "/mnt/weight/Qwen3-8B",
  "files": ["start.sh", "conf/server.json"],
  "editable_files": ["conf/server.json"],
  "baseline_params": {"batch_tokens": 8192, "tensor_parallel_size": 1},
  "param_limits": {"batch_tokens": {"min": 4096, "max": 8192}},
  "forbidden": ["tensor_parallel_size"],
  "invalid_combinations": [],
  "verify": ["python3", "/work/input/read_live_config.py", "{endpoint}"],
  "workload": {
    "client": "vllm", "input_len": 1024, "output_len": 256,
    "num_requests": 128, "concurrency": 32, "seed": 42,
    "warmup": true, "passes": 2, "probe_seconds": 90,
    "timeout_seconds": 3600
  },
  "goal": {
    "primary_objective": {"metric": "output_throughput", "direction": "max"},
    "hard_constraints": [
      {"metric": "tpot_avg", "op": "<=", "value": 0.05},
      {"metric": "success_rate", "op": ">=", "value": 1}
    ]
  },
  "budget": {"max_rounds": 8, "max_seconds": 43200}
}
```

- `files` 仅列部署所需的相对文件路径。`editable_files` 是允许直接编辑的最小文件集合。若参数由启动脚本和多份配置共同控制，将所需文件一并列入。不能增删文件、引入链接或改变执行权限。
- `baseline_params` 记录可调项和需核验的冻结项，值可以是整数、浮点数、布尔值或字符串。把冻结项列入 `forbidden`。核验命令必须能观测所有这些字段。不能修改未知参数、改变值类型或命中 `invalid_combinations` 中的完整组合。将用户确认的范围写入 `param_limits`，支持闭区间 `min`、`max` 或同类型枚举 `choices`，基线和候选均检查。Agent 仍需按方法卡核对适用性，把确定的互斥组合写入 `invalid_combinations`。新增维度或更换负载需重新建立基线。
- Agent 根据现场提供只读 `verify` 命令。通过部署 API、监听进程的实际 argv 或当前实例启动日志读取，标准输出仅写下列 JSON。命令独立于候选脚本，运行在控制端，以实际服务为依据。禁止将准备文件中的期望值直接回填。PD 的实例标识应包含各角色身份和配置版本。无法核实的字段不能进入排名。
- 例如可使用平台已有的配置查询命令，或由 Agent 将服务的只读配置 API 返回值转换为以下格式。核验命令和 AISBench 命令均按 argv 调用，每个占位符独占一个参数。

```json
{
  "instance_id": "container-uid/process-start-time/config-revision",
  "endpoint": "http://127.0.0.1:18120",
  "model": "Qwen3-8B",
  "effective_params": {"batch_tokens": 8192, "tensor_parallel_size": 1}
}
```

`init` 在 `run.json` 中记录核验及压测程序的实际路径和 SHA-256，包括命令行上独立传入的 Python、Shell 等脚本。对间接调用的脚本、固定配置、依赖版本清单等，在 `spec.json` 中添加 `"harness_files": ["/work/input/ais.yaml"]`，使用绝对路径。不要列入实时查询结果。登记时、测量和复测前后都会复核。输入变更须新建运行目录。模型权重、远端镜像和未声明的依赖由 Agent 另行记录版本。旧版运行目录保留查询、重放已有结果及导出能力，新增测量需重新建基线。

## 2. 执行与候选生成

有部署文件时，Agent 在启动前先准备 `receipt.json`。例如平台支持按作业名查询和停止时，可使用以下记录。

```json
{"ownership":"owned","handle":"qwen-01-r0-a1","resources":"node-a/NPU0","stop_method":"按作业名查 UID 后取消该作业"}
```

每次部署使用可独立查询的唯一句柄，如容器名或平台标签。`register` 成功后才可按该句柄启动。随后从平台回执或进程记录取得 `INSTANCE_ID`（如容器 ID、PID 加启动时间），与 `verify` 独立读取的身份交叉核对。`owned` 仅用于本次创建且可停止的实例。`borrowed` 和 `reused` 分别表示借用与复用，`stop_method` 填交还方式，禁止擅自停服。仅测已有地址且 `files=[]` 时，省略登记、句柄、实例参数和交还步骤。

```bash
T=.agents/skills/optix-assistant/scripts/external_trial.py
R=/work/runs/qwen-01
python "$T" --run-dir "$R" init --spec /work/input/spec.json
python "$T" --run-dir "$R" status
python "$T" --run-dir "$R" register --trial r0-a1 --receipt /work/input/receipt.json
# Agent 从 $R/trials/r0-a1/scripts/ 启动基线，按句柄查到本次实例并设置 INSTANCE_ID
python "$T" --run-dir "$R" measure --trial r0-a1 --endpoint http://127.0.0.1:18120 \
  --handle qwen-01-r0-a1 --instance-id "${INSTANCE_ID:?}"
# Agent 完成停止或交还，核实资源状态，将真实查询证据或日志位置填入 EVIDENCE
python "$T" --run-dir "$R" release --trial r0-a1 --handle qwen-01-r0-a1 \
  --confirm-cleanup --evidence "${EVIDENCE:?}"
python "$T" --run-dir "$R" status
```

用基线的各次 `samples` 核对噪声、成功率和瓶颈。按 [数据分析流程](data-analysis.md) 的诊断和知识库路由，读取相关方法正文、适用条件与组合约束，记录实际引用。按仓库的 `init_knowledge.py` 初始化知识库。每次选择一个待检验机制。仅当 `status` 指示 prepare 且已有最佳结果时，按返回的试验 ID 在运行目录之外生成新草稿。

```bash
D=/work/drafts/qwen-01-r1-a1
python "$T" --run-dir "$R" draft --out "$D"
```

直接编辑 `$D/scripts/` 里的 UTF-8 文件。保留 `base.json`、用户原件和已发布快照。比如将 `conf/server.json` 的 `scheduler.max_num_batched_tokens` 从 8192 改为 6144。若脚本内使用变量或计算表达式，修改真实生效的位置。不要把脚本改成读取原目录配置。将变更后的期望值写入独立的 `changes.json`，未列字段继承最佳快照。原样复测时使用未改动的草稿和空的 `params`。`knowledge_refs` 使用知识库内真实的 Markdown 文件路径，可带 `knowledge/` 前缀。默认根目录为本技能的 `knowledge/`，也可用 `knowledge_root` 指定已核实的绝对路径。`prepare` 拒绝缺失或越界的引用，将引用内容摘要写入 `trial.json`，部署和测量时复核。

```json
{
  "trial_type": "optimization",
  "params": {"batch_tokens": 6144},
  "reason": "基线在预填充高峰出现排队，验证单步 token 上限的影响",
  "knowledge_refs": ["modeling-knowledge/methods/scheduling/request-scheduling.md"],
  "expected_effect": "减少单步预填充阻塞",
  "risk": "总吞吐可能下降"
}
```

```bash
python "$T" --run-dir "$R" prepare --trial r1-a1 --draft "$D" --changes /work/input/changes.json
# Agent 检查 diff.patch，使用新的句柄按基线步骤登记、部署、测量、释放 r1-a1
python "$T" --run-dir "$R" status
# 对基线和当前最佳依次执行以下步骤。示例为基线复测，使用新的登记文件
python "$T" --run-dir "$R" register --recheck --trial r0-a1 --receipt /work/input/recheck-r0.json
# 按登记句柄部署基线快照，重新获取 HANDLE、INSTANCE_ID 和 ENDPOINT
python "$T" --run-dir "$R" recheck --trial r0-a1 --endpoint "$ENDPOINT" --handle "$HANDLE" --instance-id "$INSTANCE_ID"
# 现场核实本次复测资源已释放后，再登记下一次复测
python "$T" --run-dir "$R" release --recheck --trial r0-a1 --handle "$HANDLE" --confirm-cleanup --evidence "$EVIDENCE"
# 使用新的导出目录
python "$T" --run-dir "$R" export --out /work/reports/qwen-01
```

`prepare` 核对草稿来源、文件清单、允许修改的文件、期望值和差异，保留脚本权限。POSIX 上检查 Shell 语法，可编辑 JSON 文件检查解析。工具不会自动执行候选脚本，也无法判定任意脚本的全部副作用。Agent 必须逐项复核 `diff.patch`，确认每处改动都对应授权参数。若涉及额外命令、外部路径、设备或服务归属变化，停止部署并检查。按现场工具校验其他格式。部署时只使用已发布的候选快照。

**兼容旧任务**。原有 `bindings` 继续按 `file`、`template`、`default`、`choices` 做唯一匹配替换，不能与 `baseline_params` 或 `editable_files` 混用。沿用原命令 `prepare --trial r1-a1 --changes /work/input/changes.json`，省略草稿步骤。续跑时从运行目录的 `run.json` 判断采用哪种方式。

每轮一个候选，从当前最佳快照继承参数。交互模式部署前展示差异并等待用户决定。按角色判断重启范围，端口、拓扑、KV 传输配置变化时核对全部依赖方。单独保留每次部署的日志和句柄。只在明确同实例且参数已核实时复用服务。循环读取 `status`，达到预算、收敛或暂停条件时结束。交付 `report.md`、`history.json`、`best_result.json` 和 `scripts/`，说明是否达标、实测波动和复测范围，核实自有服务与压测进程已释放。

## 3. 测量和判优

- `measure` 在压测前后分别核验实例、模型、地址和全部声明参数。用实际入口发出一次非流式 OpenAI Chat 请求，检查模型名和完成信号。可选的 `metrics` 为角色名到 Prometheus URL 的映射，例 `{"prefill":"http://p:8000/metrics","decode":"http://d:8000/metrics"}`。每 5 秒采集诊断证据，保存在各批的 `metrics.jsonl`。
- vLLM 使用固定随机负载及 `--ignore-eos`，需支持 `--base-url` 和所需分位数。AISBench 选 `client=ais_bench`，在 spec 顶层提供 `"ais_command":["python3","/work/input/run_ais.py","{endpoint}","{model}","{workload}","{output}"]`。Agent 复用或编写现场调用脚本，将实际地址、模型和本批 workload.json 绑定到独立配置，向输出目录写唯一原生 `*/performances/*/*.csv` 及同名 JSON。CSV 使用 Performance Parameters、Stage、Average 或 P99 等列。延迟值必须带显式单位，例如 `400 ms`，接受 s、ms、us。负载含混长数据时由该脚本校验数据集、种子与前缀条件，保留数据集指纹。每批都要核对实际命令和请求数。
- 默认无预热，`warmup=true` 多跑一批同负载，每次正式测量单独保存。默认 `passes=1`，多次取各指标中位数，逐批要求目标指标完整。延迟 `ttft_avg/tpot_avg/ttft_p99` 等使用秒，`qps` 使用请求/秒，`output_throughput` 使用 token/秒，`success_rate` 为 0 到 1。计数完整但全部失败时成功率为 0，保留吞吐数据，延迟无有效样本。目标需要缺失指标时仍判无效。硬约束阈值为正数。先选达标候选，全部违约时按最小最大相对违约度、主目标顺序输出并标注违约。`trial_type=diagnosis` 仅作诊断。
- 启动和清理由 Agent 执行并遵守全局截止时间。探测默认 90 秒，单批硬超时默认 3600 秒。客户端输出 `0/128 [` 一类进度或 `OPTIX_GENERATED_TOKENS=123` 累计计数时，连续 900 秒没有增加会中止压测。长生成应按基线延长停滞窗口，或输出本批 token 计数。未采集到计数时依靠单批和全局超时。共享服务的其他请求不会刷新当前进度。

### 独立复测与收益声明

搜索结束后，如最佳快照有别于基线，在总预算内对两者分别执行 `recheck`。沿用原负载、目标和实例核验，每组至少 3 批正式样本，预热不计入。结果保存在 `rechecks/<搜索末轮>/<复测轮次>/result.json`，不影响搜索排名。继续搜索后须重新复测。

复测执行失败或数据无效时，`recheck` 记录 `failed` 或 `invalid` 及错误原因，退出码为 3。重复提交相同地址会返回已保存的结果。若复测中断且没有结果文件，先检查 `started.json` 和登记记录。确认控制进程已退出、现场已清理后，执行 `python "$T" --run-dir "$R" abandon-recheck --trial r0-a1 --handle "$HANDLE" --confirm-cleanup --evidence "$EVIDENCE"`。尚未生成登记文件时省略句柄。工具将现场移至 `abandoned/`，再重新登记复测。已有结果（包括失败和无效）不可归档重跑。基线或候选缺少有效复测结果时，导出标记为 `unverified`。

`export` 标注 `result_format=external-agent-v1`。`best` 仅表示本次外部试验按 `goal` 选出的候选，不能作为核心 OptiX 的 `PerformanceIndex` 或 Scheduler 输入。`export` 在报告和 `best_result.json` 中分开记录搜索值及复测结论。复测按主目标方向比较两组中位数，取两组样本标准差较大者为 σ。只有候选复测达标且改善超过 2σ 才标记 `real_gain`。预算不足或复测不完整时标记 `unverified`，仅有基线标记 `baseline_only`。噪声范围内、无改善或复测违约时均不得声明收益。

## 4. 故障和续跑

`status` 返回下一动作、尝试 ID、剩余秒数和当前最佳。退出码 0 表示操作成功，2 表示参数或状态冲突，3 表示本次尝试失败或指标无效。已提交尝试重复测量同一地址会返回原结果。以 `trials/<id>/result.json` 为准，不导入其他候选的测量文件。

| 动作 | 操作 |
|---|---|
| deploy | 核对快照，先登记再启动。 |
| measure / recheck | 核对已登记的句柄，避免重复启动。启动失败按下文处理。 |
| release | 核实自有资源已停止或共享服务已交还，提交证据。复测加 `--recheck`。 |
| inspect | 检查正在运行的控制进程、client.log 和服务句柄。活跃时继续监控。中断时用 `fail` 封存搜索尝试，或按上文归档未完成的复测。 |
| prepare | 采用返回的 ID。首轮失败先按知识库诊断并修复，使用同轮 a2。基线重试省略 --changes 和 --draft。候选重试仍从最佳快照生成新草稿。 |
| pause / stop | 两次失败暂停，预算耗尽停止。保留所有证据并导出已有有效结果。 |

```bash
python "$T" --run-dir "$R" fail --trial r1-a1 --reason "deployment failed, see deployment.log"
# 已登记时，即使 fail 也须确认清理。工具只记录外部确认，不执行 stop_method
python "$T" --run-dir "$R" release --trial r1-a1 --handle "$HANDLE" --confirm-cleanup --evidence "$EVIDENCE"
D=/work/drafts/qwen-01-r1-a2
python "$T" --run-dir "$R" draft --out "$D"
# Agent 将修复后的候选改动写入草稿，核对 repaired.json
python "$T" --run-dir "$R" prepare --trial r1-a2 --draft "$D" --changes /work/input/repaired.json
```

部署失败时，核对脚本差异、实际参数和服务日志。只有定位到具体配置且在授权范围内才修复。部署错误单独归因，不能据此排除整个参数方向。
