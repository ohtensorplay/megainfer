# MegaInfer 文档

MegaInfer 是 TensorPlay Mega 生态的极简 **`TokenRuntime`**（有状态序列推理与服务层）。运行环境：Linux、Python ≥ 3.12、TensorPlay Layer 0 加速后端（CUDA / MetaX / NPU / MUSA / DCU / MLU / GCU）。

按目标选文档：

| 目标 | 文档 |
| --- | --- |
| 安装并运行离线 / 在线推理 | [快速开始](getting_started/quickstart.md) |
| MegaHub / Hugging Face / ModelScope 仓库加载 | [模型来源](getting_started/model-sources.md) |
| 用 Docker 构建 / 运行服务 | [Docker 部署](deployment/docker.md) |
| PD 分离部署 | [PD 分离部署](deployment/pd-disaggregation.md) |
| 四层无环架构、进程边界、控制面与架构门禁 | [架构](design/architecture.md) · [同事上手指南](design/nextgen-onboarding.md) |
| Rust 前端、共享 `rust/control-plane/` 与挂载路由 | [Rust 前端与控制面](design/rust-frontend.md) |
| Manifest、冷启动状态机、`ExecutionPlan` 与证据锁 | [ExecutionPlan 与冷启动](design/execution-plan.md) |
| 请求生命周期、连续批处理、抢占 | [调度器](design/scheduler.md) |
| 分页 KV、Rust Radix、分层卸载、混合状态 | [KV Cache](design/kv-cache.md) |
| FP8 / INT4 / NVFP4 KV | [KV Cache 量化](design/kv-cache-quantization.md) |
| `response_format` 的合法输出保证 | [结构化输出](design/structured-output.md) |
| 多 LoRA | [Multi-LoRA](design/lora.md) |
| 动态 Stax Megakernel 预填充与视觉 MLP 下沉 | [编译后端](design/compile-backend.md) |
| 远程媒体抓取与 SSRF | [媒体数据面](design/media-plane.md) |
| Prometheus / Grafana / OTLP | [可观测性](design/observability.md) |
| 嵌入模型与特定模型说明 | [Embedding](models/embedding.md) · [Gemma4](models/gemma4.md) · [Nanbeige4.2-3B](models/nanbeige.md) |
| 基准结果与方法 | [基准](benchmarks/README.md) · [serving benchmark](benchmarks/serving.md) |

## 生态边界（3 个 Mega 产品仓）

- **Layer 2 模型与契约**（`mega_spec` + `mega_models`）：位于 `megaTrain/packages/mega-model/`（独立 `mega-model` 包，零运行时依赖）。
- **Layer 3 领域配方**：推理/导出配方（Diffusion / Avatar / Embodied VLA / Physics / CUA）位于本仓 `recipes/`（`megainfer-recipes`）；RL 算法与环境位于 `megaRL/recipes/`（`megarl-recipes`）。
- **Plane 0.5 控制面与可观测**：共享 Rust 控制面位于本仓 `rust/control-plane/`，可观测性与证据锁见 [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability)。

性能声明需要同时记录仓库 commit、源码摘要、驱动 / 运行时版本、模型 artifact、dtype / 量化、请求集、并发、输出长度、特性开关与硬件。详见 [基准方法](benchmarks/README.md)。
