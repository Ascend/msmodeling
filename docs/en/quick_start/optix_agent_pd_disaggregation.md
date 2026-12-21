# Agent Mode: PD Disaggregation Optimization

First complete [PD Disaggregation Optimization Environment Preparation](optix_pd_environment.md). This document uses four machines as an example, and node A is the control node. Prepare an agent tool that can read files, run commands, and continuously monitor tasks, and a reachable model service.

## 1. Installing and Starting the Agent

Install and start the agent in the `optix-pd` container on node A. You do not need to install it on nodes B, C, and D.

Select an agent tool that can read files, run commands, and continuously run tasks, and configure a reachable model service, for example, [msAgent](https://gitcode.com/Ascend/msagent) or [OpenCode](https://opencode.ai/docs/). The following uses OpenCode as an example and runs it in the environment where OptiX is installed:

```bash
cd /workspace/msmodeling
source .venv/bin/activate
opencode
```

Replace the repository path as required. If the knowledge base is missing, prepare it as prompted by the Skill.

## 2. Telling the Agent What to Do

After you start the agent, copy the following task description and replace **`[to be filled in: ...]`** with the actual information. You can leave unclear content blank and ask the agent to help confirm it.

```text
Read .agents/skills/optix-assistant/SKILL.md in this repository, run Agent mode optimization for vLLM PD disaggregation, and use AISBench for the benchmark.

Machines: [to be filled in: IP addresses, SSH accounts, and ports of the four host machines].
Containers and devices: [to be filled in: container name and available device IDs on each machine].
Model: [to be filled in: model path in the container and served model name].
Load: [to be filled in: data set or input length, output length, number of requests, and concurrency].
Target: [to be filled in: throughput, TTFT, and TPOT requirements].
Budget: [to be filled in: maximum number of measurement runs and total duration, including the baseline and the retest].

Check the SSH connection, prepare the missing PD plugin and AISBench, and show the configuration and plan for my confirmation.
Report the progress during execution, and provide the optimal ratio, the parameters, the comparison with the baseline, and the deployment reproduction files when you finish.
```

**Example**: The following addresses and load are for reference only. Replace them with your actual information before use.

```text
Read .agents/skills/optix-assistant/SKILL.md in this repository, run Agent mode optimization for vLLM PD disaggregation, and use AISBench for the benchmark.

Machines: A is 192.0.2.10, B is 192.0.2.11, C is 192.0.2.12, and D is 192.0.2.13. The SSH account is worker, and the port is 22.
Containers and devices: The container on all four machines is optix-pd, and devices 0 to 15 are available on each machine.
Model: The model path in the container is /mnt/share/weights/DeepSeek-V4-Flash-w8a8-mtp, and the served model name is dsv4.
Load: Use the GSM8K data set with an output length of 256 tokens, 96 requests, and a concurrency of 24.
Target: Keep TTFT at or below 3000 ms and TPOT at or below 50 ms, and improve throughput while the latency targets are met.
Budget: At most 24 measurement runs and 4 hours in total, including the baseline and the retest.

Check the SSH connection, prepare the missing PD plugin and AISBench, and show the configuration and plan for my confirmation.
Report the progress during execution, and provide the optimal ratio, the parameters, the comparison with the baseline, and the deployment reproduction files when you finish.
```

You can customize the served model name, and the agent ensures that the service side and the benchmark use the same name. If you are not familiar with the latency target, you can change the target to "Measure the baseline first, and confirm the target with me after you explain the results."

The agent completes the remaining preparation and execution, and it asks for all the missing information at once if the information is insufficient. Select interactive mode as prompted to confirm the plan round by round. If you want the agent to proceed automatically within the budget, add "use fully automatic mode" to the task description.

## 3. Confirming the Task and Waiting for the Agent to Optimize

After the agent checks the environment, it shows the configuration and the execution plan. Verify the following items and confirm them in the conversation:

- Whether the machines, the available devices, and the model are correct.
- Whether the request length, the number of requests, and the concurrency meet the requirements of this service.
- Whether the performance target and the time and run budget meet your expectations.

After you confirm, **the agent performs the service startup, the baseline measurement, the ratio and parameter adjustment, the benchmark, the retest, and the result export**. You do not need to open another terminal to start services, modify configurations, or run benchmark commands. In interactive mode, the agent prompts you when it needs you to confirm the next group of plans.

This case uses AISBench to measure the performance of the complete PD deployment and selects a plan based on the end-to-end throughput, latency, and success rate. You do not need to prepare a separate environment for measuring the P and D sides individually.

During execution, you can talk to the agent directly:

| What You Want to Do | What You Can Say |
|---|---|
| Check the progress. | "Report the current progress, the best result, and the remaining budget." |
| Pause. | "Clean up the current task, pause, and keep the results." |
| Resume. | "Continue the previous optimization. Check the environment and the remaining budget first." |
| Handle an exception. | "Analyze this failure and tell me the cause and whether administrator assistance is needed." |

The agent keeps the task records. If you switch to another session, give the previous task directory to the new session to continue. You do not need to edit the records or clean up the service processes yourself.

## 4. Viewing the Results and the Reproduction Plan

When the optimization finishes, the agent usually provides the report and the deployment file paths. If you cannot find them, ask:

```text
Tell me the run directory of this optimization, the final report, the results of each round, and the paths of the deployment files for the optimal plan.
```

The results are usually located in `.agent_optimizer/runs/<run_id>/` in the repository. For a custom directory, use the path that the agent provides.

| What You Want to See | File or Directory |
|---|---|
| Final report | `final_report.md`, with the exact path provided by the agent |
| Throughput and latency of each round | `results.round-N.json`. In `trials`, check the `performance` of each candidate. `generate_speed` is the output token throughput, and `throughput` is the request throughput. |
| Progress of each round | `progress.round-N.json` |
| Optimal plan and deployment files | `best_result.json` and `best_deployment/` |

The files are generated after the corresponding step succeeds. If you cannot find them, ask the agent to check the task and export status.

When the optimization is complete, the agent provides a summary and the report path. Open `final_report.md` and focus on the following:

| Item | What to Check |
|---|---|
| Optimal plan | The P/D ratio, the device allocation, and the service parameters |
| Performance | Throughput, first token latency (TTFT), time per output token (TPOT), and request success rate |
| Comparison with the baseline | Whether the performance improves under the same service load and whether it meets the target |
| Retest conclusion | Whether the optimal plan has been independently retested and whether the results are stable |
| Completion scope | The actual elapsed time, the number of measurements, and any unfinished items and their causes |

The criteria for completion are as follows: a successful complete PD measurement, independent retest conclusions for the baseline and the winning plan, a report, and reproducible deployment files. Whether the performance meets the target is stated separately, and no improvement percentage is assumed.

The report should list the recommended P/D ratio, the throughput/TTFT/TPOT of the baseline and the recommended plan, the retest conclusion, and any unfinished items one by one. This document does not provide example performance values, and the actual data depends on this measurement.

The deployment files are saved in `best_deployment/`, and the agent provides the exact path. If the retest is not complete, the report must state this clearly. Do not treat the best result of a single run as a stable gain.

When you need to reproduce the result, tell the agent: "Reproduce the optimal plan in the original environment based on the exported results. Confirm that the resources are available before you start." The agent prepares the specific plan, and after you confirm it, performs the deployment and verification. You do not need to copy scripts manually or start services machine by machine.

If you encounter a problem that cannot be resolved automatically, ask the agent to organize an error summary, the environment information, and the related logs, and then contact your administrator or support personnel. Do not send SSH private keys or access tokens in the conversation.
