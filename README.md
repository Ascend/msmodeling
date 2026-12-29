<h1 align="center">MindStudio Modeling</h1>

<div align="center">
<p><b><span style="font-size:24px;">昇腾 AI 模型性能建模与仿真工具</span></b></p>

 [![快速入门](https://badgen.net/badge/快速入门/QuickStart/blue)](./docs/zh/quick_start/tensorcast_throughput_optimizer_quick_start.md)
 [![AI问答(DeepWiki)](https://badgen.net/badge/AI问答/DeepWiki/blue)](https://deepwiki.com/Ascend/msmodeling)
 [![AI问答(ZRead)](https://badgen.net/badge/AI问答/ZRead/blue)](https://zread.ai/mindstudio-docs/master)
 [![精确搜索](https://badgen.net/badge/精确搜索/ReadTheDocs/blue)](https://mindstudio-docs-master.readthedocs.io)
 [![昇腾社区](https://badgen.net/badge/昇腾社区/Community/blue)](https://www.hiascend.com/cn/developer/software/mindstudio)
 [![报告问题](https://badgen.net/badge/报告问题/Issues/blue)](https://gitcode.com/Ascend/msmodeling/issues)

</div>

简体中文 | [English](./README_EN.md)

## ✨ 最新消息

| 正式版本 | GitCode 发布日期 | 版本说明 |
| --- | --- | --- |
| MindStudio Modeling 26.3.0 | 2026-12-19 | [查看发布说明](https://gitcode.com/Ascend/msmodeling/releases/tag_MindStudio_26.3.0.B090_001) |
| MindStudio Modeling 26.2.0 | 2026-10-16 | [查看发布说明](https://gitcode.com/Ascend/msmodeling/releases/tag_MindStudio_26.2.0.B110_001) |
| MindStudio Modeling 26.1.0 | 2026-07-27 | [查看发布说明](https://gitcode.com/Ascend/msmodeling/releases/tag_MindStudio_26.1.0.B100_002) |

<span style="font-size:14px;">

持续支持 DeepSeek、Kimi、Qwen、GLM、MiniMax、Step 等国内主流大模型，点击系列名称展开查看新增支持记录。<br>

<details>
<summary><b>DeepSeek 系列</b></summary>

🔹 [2026.10.20] msModeling 新增 **DeepSeek-V4.1-Flash** 模型支持（文本与图像输入）<br>
🔹 [2026.06.04] msModeling 新增 **DeepSeek-V4** 模型支持<br>
🔹 [2026.04.20] msModeling 新增 **DeepSeek V3.2** 模型支持<br>
🔹 [2025.09.06] msModeling 新增 **DeepSeek V3** 模型支持<br>

</details>

<details>
<summary><b>Kimi 系列</b></summary>

🔹 [2026.12.03] msModeling 新增 **Kimi-K3.1-Pro** 模型支持（文本输入）<br>
🔹 Kimi-K3/K3.1 的 MXFP 融合专家路径复用通用 MegaMoE 解析建模<br>
🔹 [2026.08.27] msModeling 新增 **Kimi-K3** 模型支持<br>
🔹 [2026.06.11] msModeling 新增 **Kimi-K2.6** 模型支持<br>
🔹 [2026.05.27] msModeling 新增 **Kimi-K2.5** 模型支持<br>
🔹 [2025.09.06] msModeling 新增 **Kimi-K2** 模型支持<br>

</details>

<details>
<summary><b>Qwen 系列</b></summary>

🔹 [2026.10.29] msModeling 新增 **Qwen3.8-Flash-Next** 模型支持（需安装 `transformers>=5.16.0,<5.17.0`）<br>
🔹 [2026.08.27] msModeling 新增 **Qwen3.8 系列**模型支持<br>
🔹 [2026.07.14] msModeling 新增 **Qwen3.6** 图片输入支持<br>
🔹 [2026.07.14] msModeling 新增 **Qwen3.6 Dense / MoE** 文本输入支持<br>
🔹 [2026.04.20] msModeling 新增 **Qwen3.5** 图片输入支持<br>
🔹 [2026.03.31] msModeling 新增 **Qwen3.5 Dense / MoE** 文本输入支持<br>
🔹 [2025.12.25] msModeling 新增 **Qwen3 MoE** 模型支持<br>
🔹 [2025.09.18] msModeling 新增 **Qwen3-Next** 模型支持<br>
🔹 [2025.08.18] msModeling 新增 **Qwen3 Dense** 模型支持<br>

</details>

<details>
<summary><b>GLM 系列</b></summary>

🔹 [2026.10.14] msModeling 支持 **GLM-5.3-Flash** 的 MTP 投机解码仿真<br>
🔹 [2026.09.16] msModeling 新增 **GLM-5.3-Flash** 模型支持<br>
🔹 [2026.07.07] msModeling 新增 **GLM5.2** 模型支持<br>
🔹 [2026.06.04] msModeling 新增 **GLM5.1** 模型支持<br>
🔹 [2026.04.30] msModeling 新增 **GLM5** 模型支持<br>
🔹 [2026.03.31] msModeling 新增 **GLM-4 MoE** 模型支持<br>

</details>

<details>
<summary><b>MiniMax 系列</b></summary>

🔹 [2026.11.12] msModeling 新增 **MiniMax-M3.1-Flash** 模型支持<br>
🔹 [2026.07.31] msModeling 新增 **MiniMax M3** 模型支持<br>
🔹 [2026.06.25] msModeling 新增 **MiniMax M2.7** 模型支持<br>
🔹 [2026.05.29] msModeling 新增 **MiniMax M2.5** 模型支持<br>
🔹 [2025.12.18] msModeling 新增 **MiniMax M2** 模型支持<br>

</details>

<details>
<summary><b>Step 系列</b></summary>

🔹 [2026.10.26] msModeling 新增 **Step 5 Preview** 模型支持（文本与图像输入）<br>

</details>

</span>

<span style="font-size:14px; display:block; margin-top:24px;">

点击模块名称展开查看**已支持特性**。<br>

<details>
<summary><b>模型推理性能仿真</b></summary>

🔹 多硬件仿真（Atlas 800 A2/A3、Atlas 350/850/850E/950（A5）等昇腾设备），支持自定义设备画像<br>
🔹 LLM Prefill / Decode 分阶段仿真<br>
🔹 Prefix Cache 仿真<br>
🔹 MTP、DFlash、DSpark 投机解码仿真<br>
🔹 编译与图优化、多流通算掩盖<br>
🔹 量化仿真（W8A8 / W4A8 / FP8 / W4A4_MXFP / W4A8_MXFP / W8A8_MXFP / HIF8 等）<br>
🔹 Atlas A5 系列支持 W4A8_MXFP 混合精度仿真和专家 GMM 与 SwiGLU 融合<br>
🔹 并行与 MoE 扩展（TP / DP / EP / PP），支持 Embedding TP 和 Vision TP，可分阶段查看 PP 时延与显存占用<br>
🔹 预填充上下文并行（PCP）与解码上下文并行（DCP）仿真，可估算显存占用和执行时间<br>
🔹 可切换 Roofline、校准解析模型和 Profiling 性能模型，支持使用校准画像修正 Roofline 时延估算<br>
🔹 Roofline 支持全量算子报表导出和利用率 Excel 导入，可按算子名称调整利用率并用于吞吐寻优<br>
🔹 Profiling 数据工具支持查询驱动的 Shape 网格生成与独立 MicroBench 回放<br>
🔹 Theory↔Runtime 模型诊断，可核对模型结构与算子调用次数<br>
🔹 导出 Chrome Trace 分析算子执行时间线，导出编译后的计算图辅助调试<br>
🔹 基于 Diffusers 的视频生成 DiT 仿真，支持 Ulysses、CFG 并行和 DiT Cache<br>

</details>

<details>
<summary><b>服务化性能仿真</b></summary>

🔹 LLM / VLM 约束下吞吐优化（TTFT / TPOT / 服务成本）<br>
🔹 PD 模式（混部 / 分离 / 配比）<br>
🔹 并行策略搜索（TP / EP / MOE-DP / PP / DCP），支持显式指定流水线各阶段的层划分<br>
🔹 MTP / DFlash / DSpark 投机解码配置搜索，支持与 PP 联合搜索<br>
🔹 DSpark 自适应验证仿真（仅限纯文本请求，PP=1）<br>
🔹 Chunked Prefill 仿真<br>
🔹 容量规划与单实例并发上限设置，可根据目标 QPS 和时延约束估算最少用卡数<br>
🔹 前缀缓存与多模态编码器缓存仿真，支持在混部模式下搜索缓存配置<br>
🔹 KV Cache 卸载仿真，可评估显存节省量与数据传输开销<br>
🔹 变长输入仿真，支持 PD 混部、分离模式下的 Prefill 和 Chunked Prefill<br>
🔹 多流通算掩盖<br>
🔹 跨硬件对比<br>

</details>

<details>
<summary><b>Web UI</b></summary>

🔹 LLM / VL 前向仿真与视频生成仿真<br>
🔹 吞吐寻优实验（PD 混部 / 分离 / 配比）<br>
🔹 命令预览与任务缓存<br>
🔹 吞吐寻优可切换 Benchmark 与全量模式，通过 Benchmark 精简表单快速对比多组配置<br>
🔹 结果展示与导出（曲线、表格、显存/算子明细、Excel）<br>

</details>

<details>
<summary><b>服务化实测寻优</b></summary>

🔹 服务框架实测寻优（PSO + Early Rejection）与 AI Agent 闭环寻优<br>
🔹 AI Agent 支持多机混部和 PD 分离实测寻优，支持在异构多机集群中搜索 Prefill 与 Decode 的实例配比<br>
🔹 Agent 可[沿用现场启动脚本](./docs/zh/user_guide/optix/plugin_and_modes.md#external-deployment)调整服务参数，核验实际实例并独立复测<br>
🔹 [PD 配比测量与计算](./docs/zh/quick_start/optix_agent_pd_disaggregation.md#measure-pd-ratio)支持通过 `optix-assistant` 实测 1P1D 单组容量，也可按已有容量计算 P:D 实例数<br>
🔹 OptiX 在 vLLM 多机混部和完整 PD 分离集群的 PSO 与 FineTune 寻优中支持评测早停<br>
🔹 多引擎支持（vLLM、MindIE）与评测策略<br>
🔹 自定义寻优配置与断点续跑<br>

</details>

</span>

## ℹ️ 简介

MindStudio Modeling（msModeling）是专为昇腾 AI 处理器打造的神经网络推理性能仿真与分析框架，提供模型推理性能仿真、服务化性能仿真、服务化参数自动寻优与可视化分析能力，帮助开发者在无物理硬件或部署前期预测模型性能、识别瓶颈并优化配置。

## ⚙️ 功能介绍

msModeling 提供模型推理性能仿真、服务化性能仿真和服务化实测寻优等功能模块，覆盖相应性能仿真与寻优场景。模型与特性覆盖范围请参见《[模型支持与特性支持矩阵](./docs/zh/user_guide/support_matrix/support_matrix_user_guide.md)》。

| 功能名称 | 功能描述 |
|---------|--------|
| [**模型推理性能仿真**](./docs/zh/user_guide/msmodeling_tensor_cast_user_guide.md) | 模型仿真模块，拦截 PyTorch 计算图，在指定设备画像上模拟推理过程，输出算子级性能分解、内存占用、算子 shape 及 Chrome Trace。 |
| [**服务化性能仿真**](./docs/zh/user_guide/msmodeling_throughput_optimizer_user_guide.md) | 吞吐优化仿真模块，在 SLO 约束下自动搜索最优并行策略与 batch 配置，支持 PD 混部、PD 分离、PD 配比三种模式。 |
| [**模型模板图**](./template_engine/README.md) | 通过 Skill 或 CLI 采集样本、构建模板，供吞吐寻优和 `text_generate` 自动使用。在模板覆盖范围内直接生成计算图，减少 forward 和 compile 取图开销；未覆盖配置回退原生仿真。支持路由日志及关闭模板对照。 |
| [**服务化实测寻优**](./docs/zh/user_guide/msmodeling_optix_user_guide.md) | 服务化实测寻优，基于 PSO 粒子寻优算法在 vLLM、MindIE 等真实服务框架上自动搜索满足时延约束的最优部署参数。msModeling / OptiX 应安装在 uv 虚拟环境中，vLLM、MindIE 和测评工具默认使用系统部署环境。 |

## 🚀 快速入门

以模型推理性能仿真与服务化性能仿真为例，快速跑通核心流程，请参见《[msModeling快速入门](./docs/zh/quick_start/tensorcast_throughput_optimizer_quick_start.md)》；也可通过《[Web UI 使用指南](./docs/zh/user_guide/msmodeling_web_ui_user_guide.md)》进行可视化交互配置与结果查看。

## 📦 安装指南

介绍工具的环境依赖与安装方法，请参见《[msModeling 安装指南](./docs/zh/install_guide/msmodeling_install_guide.md)》。

## 📘 使用指南

各工具的详细使用说明请参阅其源码仓库中的 README 文件，也可通过上方功能介绍表格中的链接直接跳转。

### 离线 HTML 报告

在仓库根目录运行以下命令。用浏览器打开生成的 HTML 即可交互查看结果，同名 JSON 文件保留原始报告数据。

**多设备吞吐对比**  在散点和连线之间切换，比较不同设备和并行策略的有效采样点。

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

## 🌐 在线体验

msModeling 在 GitCode 上提供 Web UI 在线体验环境，可直接在浏览器中进行可视化仿真与吞吐寻优，无需本地安装，点击 [在线体验](https://gitcode.com/ascend-model-ecosystem/msModeling) 即可开始体验。

## 💡 典型案例

通过典型问题场景帮助用户理解并掌握工具使用，请参见《[模型推理性能仿真](./docs/zh/user_guide/msmodeling_tensor_cast_user_guide.md)》与《[服务化性能仿真](./docs/zh/user_guide/msmodeling_throughput_optimizer_user_guide.md)》中的示例。

## ❓ FAQ

常见问题及解决方案，请提交 [Issues](https://gitcode.com/Ascend/msmodeling/issues) 或参见各模块使用指南。

## 🌌 智能检索

为提升文档查阅效率，我们提供多种高效检索方式：<br>
🔹 [AI 问答（DeepWiki）](https://deepwiki.com/Ascend/msmodeling)：自然语言问答，快速把握项目架构与模块关系。<br>
🔹 [AI 问答（ZRead）](https://zread.ai/mindstudio-docs/master)：中文问答体验更优，精准定位功能用法与细节。<br>
🔹 [精确搜索（ReadTheDocs）](https://mindstudio-docs-master.readthedocs.io)：关键词全文检索，直达接口、参数与报错等信息。

## 🛠️ 贡献指南

欢迎参与项目贡献！详细的贡献流程、代码规范、Commit 规范、测试要求等，请参见《[msModeling 贡献指南](CONTRIBUTING.md)》。如有疑问，请提交 [Issues](https://gitcode.com/Ascend/msmodeling/issues)。

### Dev Container 开发环境

仓库提供基于 Python 3.11 的 VS Code Dev Container。启动方式、自动初始化内容和统一构建/UT 入口见 [Dev Container指南](.devcontainer/README.md)。

### AI Native 开发

本仓支持由 AI 辅助完成 Issue 草拟与评审、Issue 到 PR/CI 的端到端交付、PR 多角色与行内检视，以及
openLiBing CI 故障闭环。AI 的统一入口是 [AGENTS.md](AGENTS.md)，工作流说明与业务示例见
[AI Native开发指南](docs/ai-native/README.md)。

- GitCode 远端操作统一使用 `gitcode` CLI；
- 默认逐阶段确认，也可对限定范围显式授权自动推进；
- 关键决策和验证证据记录在 Issue/PR 评论中；
- 人工可随时暂停、修改计划、接管或恢复；
- AI 不自动审批、合并、强推或绕过门禁。

示例：`实现 Issue 123，先给出需求分析和方案，每个关键阶段让我确认，并在 Issue/PR 留下审计记录。`

## ⚖️ 相关说明

🔹 《[版本说明](https://gitcode.com/Ascend/msmodeling/releases)》<br>
🔹 《[许可证声明](./docs/zh/legal/LICENSE)》<br>
🔹 《[安全声明](./docs/zh/legal/SECURITY.md)》<br>
🔹 免责声明：本工具仿真与优化结果仅供性能评估参考，最终性能表现请以真实环境实测为准

## 🤝 建议与交流

欢迎大家为社区做贡献。如果有任何疑问或建议，请提交 [Issues](https://gitcode.com/Ascend/msmodeling/issues)，我们会尽快回复。感谢您的支持。

**SIG 例会**：MindStudio Modeling Weekly Meeting 每周三 10:00-12:00（UTC+8）举行，会议纪要与议题请参见 [sig-msit-modeling](https://etherpad.ascend.osinfra.cn/p/sig-msit-modeling)，也可使用 [时区转换](https://dateful.com/convert/gmt8?t=15) 查看本地时间。

| 即时互动（微信群） | 官方资讯（公众号） | 深度支持（助手/论坛） |
|:--:|:--:|:--|
| <img src="https://raw.gitcode.com/Ascend/docs/files/master/common/Writing_Template/figures/qr_code_wechat_work.png" width="120" alt="MindStudio技术交流微信群二维码，扫码加入即时互动交流"><br><sub>*扫码加入技术交流群*</sub> | <img src="https://raw.gitcode.com/Ascend/docs/files/master/common/Writing_Template/figures/qr_code_wechat_official_account.png" width="120" alt="MindStudio官方公众号二维码，扫码关注获取版本发布与功能更新资讯"><br><sub>*扫码关注官方公众号*</sub> | 扫码入群并关注公众号，直达 MindStudio 用户与开发者最快捷的交流平台：<br>**快速提问：** 与社区小伙伴即时探讨技术问题<br>**掌握动态：** 第一时间获取版本发布与功能更新通知<br>**经验共享：** 与广大开发者交流最佳实践与实战心得<br><br>**更多支持渠道**：👉 昇腾助手：[![WeChat](https://img.shields.io/badge/WeChat-07C160?style=flat-square&logo=wechat&logoColor=white)](https://gitcode.com/Ascend/msit/blob/master/docs/zh/figures/readme/xiaozhushou.png) 👉 昇腾论坛：[![Website](https://img.shields.io/badge/Website-%231e37ff?style=flat-square&logo=RSS&logoColor=white)](https://www.hiascend.com/forum/) |

## 🙏 致谢

本工具由华为技术有限公司与开发者联合贡献。<br>
感谢来自社区的每一个PR，欢迎贡献。
