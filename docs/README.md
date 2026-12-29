# MegaInfer 文档

MegaInfer 是 TensorPlay Mega 生态的极简 **`TokenRuntime`**（有状态序列推理与服务层）。运行环境：Linux、Python ≥ 3.12、TensorPlay Layer 0 全部 **12 个加速后端**（仓内 `cpu` / `cuda` / `rocm` / `metax` / `corex` / `dcu` / `vulkan` / `mps` + 仓外插件 `mlu` / `npu` / `musa` / `gcu`）。

按目标选文档：

| 目标 | 文档 |
| --- | --- |
| 安装并运行离线 / 在线推理 | [快速开始](getting_started/quickstart.md) |
| MegaHub / Hugging Face / ModelScope 仓库加载 | [模型来源](getting_started/model-sources.md) |
| 用 Docker 构建 / 运行服务 | [Docker 部署](deployment/docker.md) |
| PD 分离部署 | [PD 分离部署](deployment/pd-disaggregation.md) |
| 嵌入模型与特定模型说明 | [Embedding](models/embedding.md) · [Gemma4](models/gemma4.md) · [Nanbeige4.2-3B](models/nanbeige.md) |
| 基准结果与方法 | [基准](benchmarks/README.md) · [serving benchmark](benchmarks/serving.md) |

## 生态边界（3 个 Mega 产品仓）

- **Layer 2 模型与契约**（`mega_spec` + `mega_models`）：位于 `megaTrain/packages/mega-model/`（独立 `mega-model` 包，零运行时依赖）。
- **Layer 3 领域配方**：推理/导出配方（Diffusion / Avatar / Embodied VLA / Physics / CUA）位于本仓 `recipes/`（`megainfer-recipes`）；RL 算法与环境位于 `megaRL/recipes/`（`megarl-recipes`）。
- **Plane 0.5 控制面与可观测**：共享 Rust 控制面位于本仓 `rust/control-plane/`，可观测性与证据锁见 [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability)。

性能声明需要同时记录仓库 commit、源码摘要、驱动 / 运行时版本、模型 artifact、dtype / 量化、请求集、并发、输出长度、特性开关与硬件。详见 [基准方法](benchmarks/README.md)。
