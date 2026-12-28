<div align="center">
  <img src="brand/assets/github-banner-1280x320.png" alt="MegaInfer — Inference in motion. 基于 TensorPlay 的推理引擎" width="1000">

  <p><strong><a href="https://www.tensorplay.cn/zh-CN/">TensorPlay Mega</a> 生态的大模型推理与服务引擎。</strong><br><sub>轻装上阵，直抵前沿。</sub></p>

  <p>
    <a href="https://www.tensorplay.cn/zh-CN/projects/megainfer">官网</a> ·
    <a href="https://www.tensorplay.cn/docs/">文档</a> ·
    <a href="https://mega.tensorplay.cn/">MegaHub</a> ·
    <a href="#关于-megainfer">关于</a> ·
    <a href="#-基于-tensorplay">技术基石</a> ·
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
    <img src="https://img.shields.io/badge/platform-Linux-23347A?style=flat-square" alt="Linux">
    <img src="https://img.shields.io/badge/CUDA-Ampere%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="NVIDIA Ampere+">
    <img src="https://img.shields.io/badge/MetaX-C550%20HPCC-23347A?style=flat-square&labelColor=11B5D1" alt="MetaX C550 HPCC">
    <a href="https://github.com/ohtensorplay/megainfer/stargazers"><img src="https://img.shields.io/github/stars/ohtensorplay/megainfer?style=flat-square&label=stars" alt="stars"></a>
    <a href="https://github.com/ohtensorplay/megainfer/actions/workflows/lint.yml"><img src="https://github.com/ohtensorplay/megainfer/actions/workflows/lint.yml/badge.svg" alt="Lint"></a>
    <a href="https://github.com/ohtensorplay/megainfer/actions/workflows/test.yml"><img src="https://github.com/ohtensorplay/megainfer/actions/workflows/test.yml/badge.svg" alt="Tests"></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-23347A?style=flat-square" alt="License: Apache-2.0"></a>
  </p>
</div>

---

## 关于 MegaInfer

MegaInfer 是 **TensorPlay 生态**中的大模型推理与服务引擎，以 Manifest-First 与 Day-0 架构为核心，面向 Qwen4 等新一代架构与主流开源模型，专为低延迟、高吞吐的线上服务场景设计。

如果说 [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) 提供了张量、算子与内核的底层基石，那么 MegaInfer 就是建立在这块基石之上的**推理与服务层**：将 TensorPlay 的张量运行时与内核体系用于大模型推理，提供完整的模型能力、调度策略与服务协议。

- ⚡ **快**：自研融合算子与连续批处理，单请求与高并发场景均具备竞争力。
- 🪶 **轻**：热路径不依赖 Transformers，权重流式装载，启动更轻。
- 🧩 **全**：覆盖主流开源模型、多模态输入、工具调用、结构化输出与可观测性。
- 🔌 **兼容**：OpenAI-compatible API，可直接接入现有生态与客户端。

> 运行环境：Linux · Python ≥ 3.10（推荐 3.12+）· NVIDIA Ampere+ 或沐曦 MetaX C550（HPCC 3.8.2）。

---

## 🧱 基于 TensorPlay

MegaInfer 与 TensorPlay 是一套自上而下的技术栈：

| 层次 | 项目 | 职责 |
| --- | --- | --- |
| **推理与服务层** | **MegaInfer** | 模型执行、连续批处理、KV 缓存、采样、服务网关与协议 |
| **张量与内核基石** | [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) | 张量运行时、算子分发、内核体系、序列化与设备抽象 |
| **编译后端**（可选） | [tensorplay-tensorrt](https://github.com/ohtensorplay/tensorplay-tensorrt) 等 | 为 TensorPlay 提供编译与后端加速能力 |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/architecture/megainfer-arch-zh-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/architecture/megainfer-arch-zh-light.png">
    <img src="./docs/assets/architecture/megainfer-arch-zh-light.png" alt="MegaInfer 推理与服务架构" width="100%">
  </picture>
</p>

MegaInfer 的计算内核与权重装载均基于 TensorPlay 构建——从张量运算、算子分发到 checkpoint 的序列化读取，整个执行栈共享同一套底层语义。这意味着：

- **一套基石，多种用途**：同一份 TensorPlay 能力既服务于框架学习，也服务于生产推理。
- **端到端可控**：从底层内核到上层服务协议由同一生态贯通，减少异构依赖。
- **可扩展**：TensorPlay 的后端与硬件生态可持续为 MegaInfer 带来新的加速可能。

---

## ✨ 核心能力

### 高性能推理
- **连续批处理**：Decode 优先、Chunked Prefill、Prefill/Decode 混合批处理，兼顾首 token 延迟与整体吞吐。
- **智能缓存**：真实 GPU paged KV 与页对齐 Radix 前缀缓存，共享前缀零拷贝复用，显存压力下自动回收冷前缀。
- **分层 KV**：可选的 pinned host 与文件系统层，内容寻址页、异步 DMA、分阶段提升与调度器安全复用。
- **量化 KV 缓存**：对标 vLLM 的 FP8（per-tensor / per-head / 动态 per-token-head）、INT4 与 NVFP4 方案，内嵌 scale、TensorPlay 原生算子、反量化 attention kernel，以及可选的 SM89+ 原生 FP8 attention（见 [`docs/design/kv-cache-quantization.md`](docs/design/kv-cache-quantization.md)）。
- **Weight-only INT4（AWQ / compressed-tensors）**：`pack-quantized` W4A16 checkpoint 直接以 int4 code 与 checkpoint scale 常驻显存，经 TensorPlay 融合反量化 GEMM 执行；`Qwen3-VL-8B-Instruct-AWQ-4bit` 无需 bf16 权重副本即可端到端运行。
- **自研算子**：fused RMSNorm、paged attention、grouped tensor-core MoE、持久化路由等关键路径基于 TensorPlay 手写优化。
- **CUDA Graph**：Decode 阶段 bucket capture/replay，消除内核 launch 开销。
- **多 LoRA**：在 dense generic causal LM 上支持 vLLM 风格的按请求 adapter，BGMV 批式 GEMV 内核、运行时注册与固定 slot 预算（见 [`docs/design/lora.md`](docs/design/lora.md)）。
- **Stax 预填充下沉（可选）**：`--compile-backend stax` 按精确 token bucket 探测 SwiGLU dense-MLP 预填充区域，同形状层共享一份产物，原生 lowering、数值、shape、测速与 CUDA Graph 可捕获全部通过且在启动/显存预算内才启用；attention 投影与视觉塔 MLP 需用 `--compile-regions` 显式开启。当前 TensorPlay 版本上 Stax 与手写融合 kernel 基本持平，默认阈值会拒绝所有区域，decode 保持手写 kernel（见 [`docs/design/compile-backend.md`](docs/design/compile-backend.md)）。

### Day-0 模型支持（Manifest-First）
- **checkpoint 驱动的 Day-0 编译器**：把 Hugging Face / ModelScope 的 `config.json` 与 safetensors 权重头信息直接编译成经过校验的 `manifest.json`；覆盖 80%+ 主流开源 LLM 与 VLM 文本主干，不依赖手写的 `model_type` 白名单。
- **配置驱动的下一代原语**：Hyper-Connections 多流残差、PLE / Engram 逐层 N-gram 嵌入（支持 CPU 侧分片与 FP8 卸载）、QSA 块池化稀疏注意力（indexer、partial RoPE、QK-Norm、交错 Q-gate）、GatedDeltaNet（支持 sigmoid 输出门）以及原生 FP8 128×128 块量化 MoE（EP/TP 分片）；在一个从未注册过的 `model_type` 上也能保持 TP=1 与 TP=2 数值一致。
- **不止文本**：Day-0 多模态处理器支持图像 / 视频 / 音频与 Omni 输入；扩散与 Avatar 运行时、块扩散投机采样草案（DSpark、DFlash / DFlash-2）、MTP / EAGLE 草案预测器，以及 W4A16 INT4（AWQ / compressed-tensors）与 Marlin 稠密、SwiGLU / GeGLU MoE 内核均可直接加载。
- **具身智能与 CUA 2.0**：双系统具身运行时覆盖 VLA、世界模型与运动策略契约；CUA 会话运行时提供视觉上下文窗口、多方言动作解析、fail-closed 安全策略与部署一致性校验。
- **验证优先**：冷启动阶段完成模型清单与摘要校验；不支持的硬件、数据类型或形状在执行前回退，请求热路径不做任何在线搜索。

### 完整服务协议
- **OpenAI Chat Completions**：开箱即用的流式推理接口。
- **Anthropic Messages** 与 **OpenAI Responses**：原生协议端点，含 response store 与工具调用事件。
- **Function Calling**：多模型族的增量工具调用解析，流式参数输出。
- **决策模型端点**：`/v1/systemone` 与 `/v1/decisions`，无需专用权重即可将 chat 模型用作决策模型。

### 生产就绪
- **结构化输出**：`json_object` / `json_schema` 引擎级约束解码，保证输出合法 JSON。
- **logprobs**：支持 `logprobs` 与 `top_logprobs`，采样 token 的 top-k 概率由引擎按实际采样分布计算并随 SSE / 非流式响应返回。
- **OpenAI 错误协议**：所有 HTTP 失败统一返回 `{"error": {...}}` 信封，与 OpenAI/vLLM 客户端兼容。
- **PD 分离路由**：可配置 prefill/decode 双上游，透明转发 KV transfer handle，详见 [PD 分离部署](docs/deployment/pd-disaggregation.md)。
- **多模态媒体**：图片、视频、音频输入，远程 URL 抓取具备 SSRF 防护。
- **可观测性**：Prometheus 指标端点、结构化日志、分布式追踪。
- **上下文管理**：自动历史裁剪，保障长对话稳定服务。

---

## 🚀 快速开始

> **平台要求**：Linux + NVIDIA Ampere+ 或沐曦 MetaX C550（HPCC 3.8.2），Python ≥ 3.10（推荐 3.12+）。

### 1. 准备环境

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 2. 安装

```bash
python -m pip install tensorplay
python -m pip install -e .
# 要从 MegaHub / Hugging Face / ModelScope 直接加载仓库 ID，再装 Hub SDK：
python -m pip install -e '.[hub]'
```

> **Docker 方式：** 构建时通过
> `docker build --build-arg PIP_EXTRA_INDEX_URL=https://download.tensorplay.cn/simple -t megainfer:local .`
> 指定 TensorPlay 软件源，运行时用
> `docker run --gpus all -p 8000:8000 -v /path/to/models:/models:ro megainfer:local /models/<model> --host 0.0.0.0`。
> 详见 [Docker 部署](docs/deployment/docker.md)。

### 3. 离线推理

```bash
python -m megainfer \
  --model <your-model> \
  --prompt "你好，请用一句话介绍你自己。" \
  --max-new-tokens 16

# 也可以直接给 Hub 仓库 ID（官方 SDK 下载，结果落到本地 checkpoint 目录）
python -m megainfer --model Qwen/Qwen3-8B --source hf --prompt "你好"
# mega://models/<ns>/<repo>、hf:<ns>/<repo>、ms:<ns>/<repo> 同样可用
```

详见 [模型来源：MegaHub / Hugging Face / ModelScope](docs/getting_started/model-sources.md)。

### 4. 启动 API 服务

```bash
megainfer-server --model <your-model> \
  --served-model-name <model-name> \
  --host 127.0.0.1 \
  --port 8000
```

### 5. 验证并发送请求

确认服务就绪：

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

发送 Chat Completions 请求（`model` 需与 `--served-model-name` 一致）：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model-name>",
    "messages": [{"role": "user", "content": "你好，请用一句话介绍你自己。"}],
    "max_tokens": 128,
    "stream": false
  }'
```

设置 `"stream": true` 即以 Server-Sent Events 流式返回。模型与运行时信息见 `/v1/models`、`/api/inference/status`，Prometheus 指标见 `/metrics`。

---

## 🔌 API 端点

| 端点 | 说明 |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI 风格 Chat，支持流式、工具调用与结构化输出 |
| `POST /v1/completions` | OpenAI 风格文本补全 |
| `POST /v1/embeddings` | OpenAI 风格嵌入（BGE / BERT 编码器，见 [`docs/models/embedding.md`](docs/models/embedding.md)） |
| `POST /v1/messages` | Anthropic Messages API（另含 `/v1/messages/count_tokens`） |
| `POST /v1/responses` | OpenAI Responses API，内置 response store |
| `POST /v1/systemone` | TypeSafe 决策问题 |
| `POST /v1/decisions` | SGLang 风格决策问题 |
| `POST /v1/load_lora_adapter` | 运行时注册 PEFT LoRA adapter |
| `POST /v1/unload_lora_adapter` | 卸载 LoRA adapter |
| `GET /v1/models` | 可用模型信息 |
| `GET /health` | 服务健康检查 |
| `GET /metrics` | Prometheus 指标 |

---

## 📊 性能表现

### Qwen4-35B-A3B 内核实测（2× RTX 5090）

2026-12-24 实测，硬件为 2× NVIDIA RTX 5090（Blackwell，32 GiB，PCIe），使用 Qwen4-35B-A3B 精确配置：40 层（30× GatedDeltaNet 16K/32V + 10× QSA GQA 16Q/2KV，head_dim 256）、256 专家 top-8、hidden 2048、BF16。参考基线为同硬件 PyTorch 2.6。

**256 专家 top-8 MoE 延迟（ms）**

| 批量 token 数（T） | MegaInfer | PyTorch | 提速 |
| ---: | ---: | ---: | ---: |
| 1 | 0.1209 | 0.6837 | 5.66× |
| 16 | 0.4517 | 4.2914 | 9.50× |
| 128 | 1.0377 | 10.0358 | **9.67×** |
| 1024 | 1.5638 | 10.2262 | 6.54× |

**其他 Qwen4 内核与解码投影**

| 内核 / 指标 | 结果 |
| --- | --- |
| GatedDeltaNet decode（16K/32V） | B=1 0.0762 ms · B=16 0.0753 ms · B=64 0.2253 ms |
| GatedDeltaNet prefill（16K/32V） | S=512 0.7747 ms · S=2048 2.9966 ms |
| QSA GQA SDPA（16Q/2KV，hd=256），MegaInfer / PyTorch | S=512 0.0457 / 0.0430 ms · S=2048 0.2514 / 0.2480 ms · S=8192 2.7743 / 2.7713 ms |
| 40 层核心解码路径投影 | B=1 7.62 ms · 131.2 tok/s；B=16 21.53 ms · 743.3 tok/s |

MoE 与 QSA 行为同硬件上 MegaInfer 对比 PyTorch 2.6 的实测；40 层解码为按核心解码路径计算的投影，并非端到端服务基准。原始记录与复现脚本保存在 Mega Qwen4 基准集（2× RTX 5090，2026-12-24）中。

### 沐曦 MetaX C550 端到端推理实测（Qwen3-0.6B / Qwen3-8B 对比 vLLM-Mars）

2026-12-25 实测于 **单卡沐曦 C550（Mars X203，64 GB HBM2e，1,500 GB/s，270 TF BF16，HPCC 3.8.2.5）**，启用原生 `libhcFlashAttn` 分页预填充与 `mha_fwd_kvcache` split-KV 解码、CUDA Graph 自循环（`decode_chunk_steps=8`，9/9 桶覆盖至 `B=256`）及零拷贝输出返回。对比基线为同卡官方 `vllm 0.28.0 + vllm-mars`。

| 模型与指标（BF16，`prompt=256`） | MegaInfer | vLLM-Mars（`0.28.0`） | 提升 / 硬件遥测 |
| --- | ---: | ---: | --- |
| **Qwen3-0.6B 冷启动耗时** | **11.50 s** | 158.21 s | **快 13.76×**（3/3 贪心比特级一致） |
| **Qwen3-0.6B Prefill `B=4×2048` / `8×2048`** | **85,580 / 85,003 tok/s** | 67,622 / 78,406 tok/s | **+26.6% / +8.4%** |
| **Qwen3-0.6B Decode `B=1` / `16` / `128` / `256`（E2E）** | **394 / 4,180 / 10,283 / 11,144 tok/s** | 266 / 2,848 / 7,968 / 9,631 tok/s | **+48.0% / +46.8% / +29.1% / +15.7%**（纯解码峰值 **15,869 tok/s**） |
| **Qwen3-8B 冷启动耗时** | **20.05 s** | 166.99 s | **快 8.33×** |
| **Qwen3-8B Decode `B=1` / `4` / `16`（纯解码）** | **86.1 / 324.5 / 1,144.9 tok/s** | 76.7 / 291.0 / 1,091.6 tok/s | **1,413.7 GB/s（94.2% HBM2e 峰值，+12.3%）**· 420W |
| **Qwen3-8B Prefill `B=8×2048`** | **13,670 tok/s（215.2 TF）** | 14,583 tok/s | **79.7% BF16 峰值 · 97% GPU 利用率 · 423W / 450W TDP** |

完整 C550 可视化图表与全栈（`megaTrain` + `megaRL`）实测见 [TensorPlay 沐曦后端文档](https://github.com/bluemoon-o2/TensorPlay/blob/main/docs/metax.zh.md)。

---

## 📚 文档

- [文档索引](docs/README.md)：快速开始、设计文档、模型适配、基准。
- [架构](docs/design/architecture.md) · [调度器](docs/design/scheduler.md) · [KV Cache](docs/design/kv-cache.md) · [ExecutionPlan](docs/design/execution-plan.md)
- [多 LoRA](docs/design/lora.md) · [结构化输出](docs/design/structured-output.md) · [可观测性](docs/design/observability.md)
- [基准](docs/benchmarks/README.md)：[统一 serving 基准工具](docs/benchmarks/serving.md) · [对比 vLLM](docs/benchmarks/oxr-vllm.md) · [对比 llama.cpp](docs/benchmarks/llamacpp.md)
- [TensorPlay 官网](https://www.tensorplay.cn/zh-CN/) · [MegaInfer 项目页](https://www.tensorplay.cn/zh-CN/projects/megainfer) · [TensorPlay 源码](https://github.com/bluemoon-o2/TensorPlay) · [社区论坛](https://forum.tensorplay.cn)
- [MegaHub](https://mega.tensorplay.cn/) · [megaTrain](https://github.com/ohtensorplay/megatrain) · [megaRL](https://github.com/ohtensorplay/megarl) · [ohtensorplay 组织](https://github.com/ohtensorplay)

---

## 参与贡献与许可

- [贡献指南](CONTRIBUTING.md)：开发环境、检查项与 PR 流程。
- [行为准则](CODE_OF_CONDUCT.md) · [安全策略](SECURITY.md) · [变更记录](CHANGELOG.md)
- MegaInfer 采用 [Apache License 2.0](LICENSE) 发布。

---

<div align="center">
  <p>MegaInfer 是 <strong>TensorPlay Mega</strong> 生态的一部分——轻装上阵，直抵前沿。</p>
</div>
