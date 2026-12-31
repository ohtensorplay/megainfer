<div align="center">
  <img src="brand/assets/github-banner-1280x320.png" alt="MegaInfer — Inference in motion. 基于 TensorPlay 的推理引擎" width="1000">

  <p><strong><a href="https://www.tensorplay.cn/zh-CN/">TensorPlay Mega</a> 生态的极简 <code>TokenRuntime</code> 推理与服务引擎。</strong><br><sub>轻装上阵，直抵前沿。</sub></p>

  <p>
    <a href="https://www.tensorplay.cn/zh-CN/projects/megainfer">官网</a> ·
    <a href="https://www.tensorplay.cn/docs/">文档</a> ·
    <a href="https://mega.tensorplay.cn/">MegaHub</a> ·
    <a href="#关于-megainfer">关于</a> ·
    <a href="#-四层无环架构">架构</a> ·
    <a href="#-核心能力">核心能力</a> ·
    <a href="#-快速开始">快速开始</a> ·
    <a href="#-api-端点">API 端点</a> ·
    <a href="#-性能表现">性能表现</a> ·
    <a href="#-文档">文档</a> ·
    <a href="./CONTRIBUTING.md">参与贡献</a>
  </p>
  <p>
    <a href="./README.md"><strong>EN</strong></a> ·
    <a href="./README.zh.md"><strong>中文</strong></a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/python-%E2%89%A53.12-23347A?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
    <img src="https://img.shields.io/badge/platform-Linux-23347A?style=flat-square&logo=linux&logoColor=white" alt="Linux">
    <img src="https://img.shields.io/badge/accelerators-CUDA%20%7C%20MetaX%20%7C%20NPU%20%7C%20MUSA%20%7C%20DCU-76B900?style=flat-square" alt="多芯片加速">
    <a href="https://github.com/ohtensorplay/megainfer/stargazers"><img src="https://img.shields.io/github/stars/ohtensorplay/megainfer?style=flat-square&label=stars" alt="stars"></a>
    <a href="https://github.com/ohtensorplay/megainfer/actions/workflows/lint.yml"><img src="https://img.shields.io/github/actions/workflow/status/ohtensorplay/megainfer/lint.yml?label=Lint&style=flat-square" alt="Lint"></a>
    <a href="https://github.com/ohtensorplay/megainfer/actions/workflows/test.yml"><img src="https://img.shields.io/github/actions/workflow/status/ohtensorplay/megainfer/test.yml?label=Tests&style=flat-square" alt="Tests"></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-23347A?style=flat-square" alt="License: Apache-2.0"></a>
  </p>
</div>

---

## 关于 MegaInfer

MegaInfer 是 **[TensorPlay](https://github.com/bluemoon-o2/TensorPlay) Mega 生态**中专注于有状态序列生成的 **`TokenRuntime`**（LLM / MoE / 混合 GDN / VLM / Embeddings 推理与服务引擎）。以 Manifest-First Day-0 架构与共享 Rust 控制面为核心，面向多芯片低延迟、高吞吐线上服务，不背负旧框架包袱。

- ⚡ **快**：连续批处理、Paged KV + Rust Radix 前缀缓存、统一 `tp.accelerator.Graph()` 解码图回放、以及动态 Stax Megakernel 预填充下沉。
- 🪶 **极简无环**：在 3 个 Mega 产品仓（`megaInfer`、`megaTrain`、`megaRL`）内严格聚焦有状态 Token 推理与嵌入——纯模型定义与 Schema 位于独立子包 `megaTrain/packages/mega-model`（`mega-model`），可选扩散 / 具身 VLA / 物理算子 / CUA 领域运行时位于 `megaInfer/recipes/`（`megainfer-recipes`，核心 `src/megainfer/` 严禁反向导入），共享 Rust HTTP / IPC / Radix 控制面位于 `megaInfer/rust/control-plane/`。
- 🌐 **天生跨芯**：核心原语通过 Layer 0 `tensorplay.ops.mega` 统一分派，覆盖全部 **12 个 TensorPlay 规范后端**（8 个仓内：`cpu` / `cuda` / `rocm` / `metax` / `corex` / `dcu` / `vulkan` / `mps`；4 个仓外插件：`mlu` / `npu` / `musa` / `gcu`），无强绑定 Triton 锁死（`[cuda]` 为可选 extra）。
- 🔌 **协议完整**：一套 Rust Axum 网关统一提供 OpenAI Chat / Completions / Responses / Embeddings、Anthropic Messages、决策模型接口，以及挂载的 `/v1/vision/infer` 与 `/v1/graph/*`。

> 运行环境：Linux · Python ≥ 3.12 · TensorPlay Layer 0 加速后端（NVIDIA Ampere+、沐曦 C550、昇腾 NPU、MUSA、DCU 或 CPU 离线测试）。

---

## 🧱 四层无环架构

MegaInfer 位于 Mega 生态的 **Layer 1（`TokenRuntime`）**：

| 层次 | 落点（3 个 Mega 产品仓） | 职责 |
| --- | --- | --- |
| **Layer 3 — 领域配方** | `megaInfer/recipes/`（`megainfer-recipes`）· `megaRL/recipes/`（`megarl-recipes`） | 可选独立领域包：扩散/Avatar、具身 VLA、物理神经算子、CUA、dLLM RL 与领域环境 |
| **Layer 2 — 模型资产** | `megaTrain/packages/mega-model/`（`mega-model`） | 纯标准库 `mega_spec` 数据契约 + 纯 TensorPlay `mega_models` 模块库（零运行时依赖） |
| **Layer 1 — TokenRuntime** | **MegaInfer**（`src/megainfer/`） | `ManifestModel`、连续批处理、KV 缓存与卸载、多 LoRA、动态 Stax 下沉、内嵌 `GraphRuntime` 视觉/音频塔 |
| **Plane 0.5 — 控制与可观测** | `megaInfer/rust/control-plane/` · [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability) | 共享 Rust Axum 网关、MGLM/MGRL 帧协议、`mega-cp-radix`、`/v1/vision/infer` 与 `/v1/graph/*`、Prometheus 指标、`tp_observability.search` 证据锁 |
| **Layer 0 — 统一底座** | [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) | `p10`/`tpx`、`tensorplay.ops.mega`（13 个核心原语）、`tp.accelerator.Graph()`、`SlabPagedCache`/VMM、`tensorplay.serve.GraphRuntime`、Stax 编译器、Hub v2 `tensorplay.vision` |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/architecture/megainfer-arch-zh-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/architecture/megainfer-arch-zh-light.png">
    <img src="./docs/assets/architecture/megainfer-arch-zh-light.png" alt="MegaInfer 推理与服务架构" width="100%">
  </picture>
</p>

架构边界由 `tests/test_architecture_gates.py` 自动化门禁守护（零循环导入、零 `contracts/` 模型仓库、零 Layer 1 顶层 `triton` 锁死、零硬编码 `CUDAGraph`）。

---

## ✨ 核心能力

### 高性能有状态序列推理
- **连续批处理**：Decode 优先、Chunked Prefill 与 Prefill/Decode 混合批处理，支持抢占与公平调度。
- **Paged KV、统一 VMM 物理块回收与权威 Rust Radix 前缀缓存**：GPU 分页 KV 配合 `mega-cp-radix`（`megainfer_rs.PyRadixPrefixCache`），零拷贝复用共享前缀并按 LRU 回收冷页；`PagedKVCache.unmap_vmm(recycle=True)` 将活跃 VMM 物理块直接交接回 TensorPlay 统一的 `VMMPhysicalChunkPool`，实现 Sleep/Wake 与共置训推切换时的零拷贝跨池拼接。
- **异构 PD 分离（`HeteroKVConnector` 与异构感知 Radix 路由）**：基于 Layer 0 `kv_register_buffer` 与 `kv_put_batch`/`kv_recv_batch`（支持自适应 off/INT8/FP8 线缆压缩及 Apple Silicon 统一内存零拷贝接收）实现跨芯片 KV 批量传输，并联动 `mega-cp-router`（`DistributedRadixRouter`）的硬件亲和 PD 评分、广域网前缀局部性加权与 `KvTransferRecommendation`。
- **分层 KV 卸载**：基于 Layer 0 `pinned_host_alloc` 的主机锁页与文件系统卸载层，内容寻址页与异步 DMA 提升。
- **量化 KV 与 W4A16 权重**：支持 FP8 / INT4 / NVFP4 KV 及 AWQ / compressed-tensors INT4、原生 FP8 128×128 块量化 MoE。
- **统一加速器图（Accelerator Graph）**：Decode 桶捕获与回放统一走 `tensorplay.accelerator.Graph()`，自动适配 `CUDAGraph`、`ACLGraph`、`MUSAGraph` 与 `GCUGraph`。
- **离线批式静态 KV/GDN Rollout 引擎**（`megainfer.runtime.batch_rollout`）：原生 Layer-1 `BatchRolloutConfig` / `BatchRolloutStats` / `run_batched_rollout(...)`，支持一次性 `tp.accelerator.Graph()` 全阶段捕获、每槽位 `kv_pos_vec` 融合解码算子（`F.kv_cache_update` / `F.gdn_conv1d_silu_step` / `F.gdn_decode_step`）、零图重捕获的运行中连续换槽、单/双阶段双微批乒乓重叠、设备端采样与跨步 EOS 同步、OOM 批大小自动降阶与原子 `fsync` 断点续传 JSONL。
- **动态 Stax Megakernel 下沉**：`--compile-backend stax` 通过 `dynamic=True` + `stax.megakernel=True` 下沉稠密 SwiGLU MLP、带偏置视觉 MLP 与 `ManifestModel` 预填充 `linear -> silu_mul -> linear` 子图，跨层复用同一块 `SharedScratchArena`（5.8–9.4 MB）。RTX 3090 实测稠密 MLP **1.11–1.22×**、带偏置视觉 MLP **1.09×**，真实通过默认 1.05× 准入门禁。
- **多 LoRA**：按请求 PEFT adapter、批式 GEMV 内核、运行时注册与固定 slot 预算。

### Day-0 Manifest-First 模型与多模态 VLM
- **checkpoint 驱动的 Day-0 编译器**：由 Hugging Face / ModelScope 的 `config.json` 与 safetensors 头直接编译校验 `manifest.json`，无需手写 `model_type` 白名单。
- **下一代架构原语**：Hyper-Connections 多流残差、PLE / Engram 逐层 N-gram 嵌入（支持 CPU 侧 FP8 分片卸载）、QSA 块池化稀疏注意力、GatedDeltaNet 及 TP/EP 分片 MoE。
- **内嵌 `GraphRuntime` 多模态视觉/音频塔**：在进程内经 `tensorplay.serve.GraphRuntime` 承载 `mega_models.vision.UniversalVisionTower`（原生支持 5-D `Conv3d` ViT 与动态位置编码适配）与 `UniversalAudioTower`，并与 `Engine.sleep()` / `Engine.wake()` 权重卸载联动。
- **投机解码**：支持 MTP / EAGLE 草案预测器与块扩散草案（DSpark、DFlash / DFlash-2）。
- **冷路径验证优先**：manifest、算子绑定与 `tp_observability.search` 证据锁在冷启动完成校验，请求热路径零在线搜索。

### 统一 Rust 控制面与服务协议
- **单一 Rust Axum 网关**（`megainfer-server`，基于 `rust/control-plane/`）：独占 HTTP、常量时间 SHA-256 Bearer 鉴权、分词、Jinja 模板渲染、SSE 流式输出、工具调用解析、微批合并与 Prometheus `/metrics`，彻底移除 Python HTTP/GIL 开销。
- **完整协议与挂载路由**：OpenAI Chat / Completions / Responses / Embeddings、Anthropic Messages、决策模型端点（`/v1/systemone`、`/v1/decisions`）、LoRA 运行时管理，以及通过 `--graph-runtime-url` 挂载的 `/v1/vision/infer` 与 `/v1/graph/*`。
- **生产就绪**：引擎级 JSON 约束解码、带 SSRF 防护的 sealed `memfd` + `SCM_RIGHTS` 媒体传输、PD 分离路由与 `tensorplay-observability` 指标追踪。

---

## 🚀 快速开始

### 1. 安装

```bash
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install tensorplay mega-model tensorplay-observability
python -m pip install -e .
# 按需安装 CUDA/Triton 快速路径或 Hub SDK：
python -m pip install -e '.[cuda,hub]'
```

> **Docker 方式：** 详见 [Docker 部署](docs/deployment/docker.md)。

### 2. 离线推理

```bash
python -m megainfer \
  --model <your-model> \
  --prompt "你好，请用一句话介绍你自己。" \
  --max-new-tokens 16

python -m megainfer --model Qwen/Qwen3-8B --source hf --prompt "你好"
```

详见 [模型来源](docs/getting_started/model-sources.md)。

### 3. 启动 Rust API 服务

```bash
megainfer-server --model <your-model> \
  --served-model-name <model-name> \
  --host 127.0.0.1 \
  --port 8000
```

启用动态 Stax 预填充下沉：

```bash
megainfer-server --model <your-model> \
  --compile-backend stax \
  --compile-regions dense_mlp,vision_mlp
```

### 4. 验证并发送请求

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model-name>",
    "messages": [{"role": "user", "content": "你好，请用一句话介绍你自己。"}],
    "max_tokens": 128,
    "stream": false
  }'
```

---

## 🔌 API 端点

| 端点 | 说明 |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI 风格 Chat，支持流式、工具调用、多模态与结构化输出 |
| `POST /v1/completions` | OpenAI 风格文本补全 |
| `POST /v1/embeddings` | OpenAI 风格稠密嵌入（见 [`docs/models/embedding.md`](docs/models/embedding.md)） |
| `POST /v1/messages` | Anthropic Messages API（含 `/v1/messages/count_tokens`） |
| `POST /v1/responses` | OpenAI Responses API，内置 response store |
| `POST /v1/systemone` · `/v1/decisions` | 结构化决策模型打分端点 |
| `POST /v1/vision/infer` · `/v1/graph/*` | 挂载的 `GraphRuntime` 无状态视觉/张量图端点（`--graph-runtime-url`） |
| `POST /v1/load_lora_adapter` · `/v1/unload_lora_adapter` | 运行时 PEFT LoRA adapter 管理 |
| `GET /v1/models` · `/health` · `/metrics` | 模型信息、健康检查与 Prometheus 指标 |

---

## 📊 性能表现

### Qwen4-35B-A3B 内核实测（2× RTX 5090）

2026-12-24 实测于 2× NVIDIA RTX 5090（Blackwell，32 GiB，PCIe），Qwen4-35B-A3B 精确配置：40 层（30× GatedDeltaNet 16K/32V + 10× QSA GQA 16Q/2KV，head_dim 256）、256 专家 top-8、hidden 2048、BF16，对比同硬件参考基线。

| 批量 token 数（T） | MegaInfer MoE（ms） | 参考基线（ms） | 提速 |
| ---: | ---: | ---: | ---: |
| 1 | 0.1209 | 0.6837 | 5.66× |
| 16 | 0.4517 | 4.2914 | 9.50× |
| 128 | 1.0377 | 10.0358 | **9.67×** |
| 1024 | 1.5638 | 10.2262 | 6.54× |

### 沐曦 MetaX C550 端到端推理实测（Qwen3-0.6B / Qwen3-8B 对比 vLLM-Mars）

2026-12-25 实测于 **单卡沐曦 C550（Mars X203，64 GB HBM2e，1,500 GB/s，270 TF BF16，HPCC 3.8.2.5）**，启用原生 `libhcFlashAttn` 分页预填充、`mha_fwd_kvcache` 解码与 Accelerator Graph 自循环（`decode_chunk_steps=8`，9/9 桶覆盖至 `B=256`），对比 `vllm 0.28.0 + vllm-mars`。

| 模型与指标（BF16，`prompt=256`） | MegaInfer | vLLM-Mars（`0.28.0`） | 提升 / 硬件遥测 |
| --- | ---: | ---: | --- |
| **Qwen3-0.6B 冷启动耗时** | **11.50 s** | 158.21 s | **快 13.76×** |
| **Qwen3-0.6B Prefill `B=4×2048` / `8×2048`** | **85,580 / 85,003 tok/s** | 67,622 / 78,406 tok/s | **+26.6% / +8.4%** |
| **Qwen3-0.6B Decode `B=1` / `16` / `128` / `256`（E2E）** | **394 / 4,180 / 10,283 / 11,144 tok/s** | 266 / 2,848 / 7,968 / 9,631 tok/s | **+48.0% / +46.8% / +29.1% / +15.7%** |
| **Qwen3-8B 冷启动耗时** | **20.05 s** | 166.99 s | **快 8.33×** |
| **Qwen3-8B Decode `B=1` / `4` / `16`（纯解码）** | **86.1 / 324.5 / 1,144.9 tok/s** | 76.7 / 291.0 / 1,091.6 tok/s | **1,413.7 GB/s（94.2% HBM2e 峰值，+12.3%）** |
| **Qwen3-8B Prefill `B=8×2048`** | **13,670 tok/s（215.2 TF）** | 14,583 tok/s | **79.7% BF16 峰值 · 97% GPU 利用率** |

### Stax 动态预填充与视觉 MLP 下沉实测（RTX 3090，BF16）

| 区域 / 形状 | Token 桶 | 编译 / Eager | 共享 Arena | 默认门禁（1.05×） |
| --- | ---: | ---: | ---: | --- |
| `dense_mlp`（`1024→2×2816→1024`，含 `ManifestModel`） | `1024`（+ 动态） | **1.11×** | **5.8 MB** | **已接纳** |
| `dense_mlp`（`2048→2×5632→2048`） | `512`（+ 动态） | **1.22×** | **5.8 MB** | **已接纳** |
| `vision_mlp`（`3584→2×4608→3584`，带偏置） | `1024`（+ 动态） | **1.09×** | **9.4 MB** | **已接纳** |

---

## 📚 文档

- [文档索引](docs/README.md)：快速开始、部署指南、模型说明、基准。
- [快速开始](docs/getting_started/quickstart.md) · [模型来源](docs/getting_started/model-sources.md) · [Docker 部署](docs/deployment/docker.md) · [PD 分离部署](docs/deployment/pd-disaggregation.md)
- [Embedding 模型](docs/models/embedding.md) · [基准方法](docs/benchmarks/README.md)
- 生态仓库：[TensorPlay](https://github.com/bluemoon-o2/TensorPlay) · [megaInfer](https://github.com/ohtensorplay/megainfer) · [megaTrain](https://github.com/ohtensorplay/megatrain) · [megaRL](https://github.com/ohtensorplay/megarl) · [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability)

---

## 参与贡献与许可

- [贡献指南](CONTRIBUTING.md) · [行为准则](CODE_OF_CONDUCT.md) · [安全策略](SECURITY.md) · [变更记录](CHANGELOG.md)
- MegaInfer 采用 [Apache License 2.0](LICENSE) 发布。
