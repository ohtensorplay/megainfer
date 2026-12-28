<div align="center">
  <img src="brand/assets/github-banner-1280x320.png" alt="MegaInfer — Inference in motion. An inference engine by TensorPlay" width="1000">

  <p><strong>Inference &amp; serving engine of the <a href="https://www.tensorplay.cn/">TensorPlay Mega</a> ecosystem.</strong><br><sub>Travel light. Reach the frontier.</sub></p>

  <p>
    <a href="https://www.tensorplay.cn/projects/megainfer">Website</a> ·
    <a href="https://www.tensorplay.cn/docs/">Docs</a> ·
    <a href="https://mega.tensorplay.cn/">MegaHub</a> ·
    <a href="#about-megainfer">About</a> ·
    <a href="#-built-on-tensorplay">Built on TensorPlay</a> ·
    <a href="#-key-features">Key Features</a> ·
    <a href="#-quick-start">Quick Start</a> ·
    <a href="#-api-endpoints">API</a> ·
    <a href="#-performance">Performance</a> ·
    <a href="#-documentation">Documentation</a> ·
    <a href="./CONTRIBUTING.md">Contributing</a>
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

## About MegaInfer

MegaInfer is the LLM inference and serving engine of the **[TensorPlay](https://github.com/bluemoon-o2/TensorPlay) ecosystem**, built around a Manifest-First, Day-0 architecture for Qwen4-style next-gen models and mainstream open checkpoints, with low-latency, high-throughput online serving.

If [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) provides the low-level foundation for tensors, operators, and kernels, then MegaInfer is the **inference and serving layer** built on top of it — applying TensorPlay's tensor runtime and kernel system to LLM inference, with a complete set of model capabilities, scheduling strategies, and serving protocols.

- ⚡ **Fast**: Custom fused operators and continuous batching, competitive for both single-request and high-concurrency workloads.
- 🪶 **Light**: Hot paths do not depend on Transformers; streaming weight loading for faster startup.
- 🧩 **Complete**: Broad open-model coverage, multimodal inputs, tool calling, structured output, and observability.
- 🔌 **Compatible**: OpenAI-compatible API that plugs into existing ecosystems and clients.

> Requirements: Linux · Python ≥ 3.10 (3.12+ recommended) · NVIDIA Ampere+ GPU or MetaX C550 (HPCC 3.8.2).

---

## 🧱 Built on TensorPlay

MegaInfer and TensorPlay form a top-to-bottom technology stack:

| Layer | Project | Responsibility |
| --- | --- | --- |
| **Inference & serving** | **MegaInfer** | Model execution, continuous batching, KV cache, sampling, serving gateway, and protocols |
| **Tensor & kernel foundation** | [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) | Tensor runtime, operator dispatch, kernel system, serialization, and device abstraction |
| **Compiler backends** (optional) | [tensorplay-tensorrt](https://github.com/ohtensorplay/tensorplay-tensorrt) and others | Compilation and backend acceleration for TensorPlay |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/architecture/megainfer-arch-en-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/architecture/megainfer-arch-en-light.png">
    <img src="./docs/assets/architecture/megainfer-arch-en-light.png" alt="MegaInfer Inference & Serving Architecture" width="100%">
  </picture>
</p>

MegaInfer's compute kernels and weight loading are all built on TensorPlay — from tensor operations and operator dispatch to checkpoint serialization, the entire execution stack shares one set of underlying semantics. This means:

- **One foundation, many uses**: the same TensorPlay capabilities serve both framework learning and production inference.
- **End-to-end control**: from low-level kernels to serving protocols, everything is connected within one ecosystem, reducing heterogeneous dependencies.
- **Extensible**: TensorPlay's backend and hardware ecosystem can continuously bring new acceleration possibilities to MegaInfer.

---

## ✨ Key Features

### High-Performance Inference
- **Continuous batching**: decode-first, chunked prefill, and mixed prefill/decode batches, balancing time-to-first-token and overall throughput.
- **Smart caching**: real GPU paged KV and page-aligned Radix prefix cache, zero-copy reuse of shared prefixes, and automatic eviction of cold prefixes under memory pressure.
- **Hierarchical KV**: optional pinned host and filesystem tiers with content-addressed pages, async DMA, staged promotions, and scheduler-safe reuse.
- **Quantized KV cache**: FP8 (per-tensor/per-head/dynamic per-token-head), INT4 and NVFP4 schemes aligned with vLLM, with inline scales, native TensorPlay ops, dequantizing attention kernels and optional SM89+ native FP8 attention (see [`docs/design/kv-cache-quantization.md`](docs/design/kv-cache-quantization.md)).
- **Weight-only int4 (AWQ / compressed-tensors)**: `pack-quantized` W4A16 checkpoints keep their int4 codes and checkpoint scales resident and execute through TensorPlay's fused dequantizing GEMM; `Qwen3-VL-8B-Instruct-AWQ-4bit` runs end to end without a bf16 weight copy.
- **Custom operators**: fused RMSNorm, paged attention, grouped tensor-core MoE, and persistent routing, hand-optimized on TensorPlay.
- **CUDA Graph**: bucket capture/replay during decode to eliminate kernel launch overhead.
- **Multi-LoRA**: vLLM-style per-request adapters on dense generic causal LMs, with a BGMV batched-GEMV kernel, dynamic registration, and a fixed slot budget ([docs/design/lora.md](docs/design/lora.md)).
- **Optional Stax prefill lowering**: `--compile-backend stax` probes SwiGLU dense-MLP prefill regions at exact token buckets, sharing one artifact across equal-shaped layers and admitting a bucket only when native lowering, numerics, shape, speed and CUDA Graph capture all pass under startup and device-memory budgets; attention projections and vision-tower MLPs are opt-in via `--compile-regions`. On the current TensorPlay build Stax is break-even against the fused hand-written kernels, so the default gate rejects every region and decode keeps the hand-written kernels (see [`docs/design/compile-backend.md`](docs/design/compile-backend.md)).

### Day-0 Model Support (Manifest-First)
- **Checkpoint-driven Day-0 compiler**: compiles Hugging Face / ModelScope `config.json` plus safetensors weight headers into a verified `manifest.json`. The path covers 80%+ mainstream open-source LLM and VLM text backbones without a hardcoded `model_type` whitelist.
- **Config-driven next-generation primitives**: Hyper-Connections multi-stream residuals, PLE / Engram per-layer n-gram embeddings with CPU-offloaded FP8 shards, QSA block-pooled sparse attention (indexer, partial RoPE, QK-Norm, interleaved Q-gate), GatedDeltaNet with sigmoid output gate, and native FP8 128×128 block-quantized MoE with EP/TP sharding — including TP=1 vs TP=2 numerical parity on a never-registered `model_type`.
- **Beyond text**: Day-0 multimodal processors for image / video / audio / Omni inputs, diffusion and Avatar runtimes, block-diffusion speculative drafts (DSpark, DFlash / DFlash-2), MTP / EAGLE draft predictors, and W4A16 INT4 (AWQ / compressed-tensors) plus Marlin dense and SwiGLU / GeGLU MoE kernels.
- **Embodied AI & CUA 2.0**: dual-system embodied runtime with VLA, world-model and locomotion policy contracts; CUA session runtime with visual context window, multi-dialect action parsing, fail-closed safety policy, and deployment parity checks.
- **Verification first**: manifests and digests are verified at cold start; unsupported hardware, dtypes or shapes fall back before execution, and the request hot path performs zero online search.

### Complete Serving Protocols
- **OpenAI Chat Completions**: ready-to-use streaming inference endpoint.
- **Anthropic Messages** and **OpenAI Responses**: native protocol endpoints with response store and tool-call events.
- **Function Calling**: incremental tool-call parsing across model families with streaming argument output.
- **Decision model endpoints**: `/v1/systemone` and `/v1/decisions` — use any chat model as a decision model without dedicated weights.

### Production Ready
- **Structured output**: engine-level constrained decoding for `json_object` / `json_schema`, guaranteeing valid JSON.
- **Multimodal media**: image, video, and audio inputs with SSRF-protected remote URL fetching.
- **Observability**: Prometheus metrics endpoint, structured logs, and distributed tracing.
- **Context management**: automatic history trimming for stable long conversations.

---

## 🚀 Quick Start

> **Platform**: Linux with an NVIDIA Ampere+ GPU or MetaX C550 (HPCC 3.8.2), Python ≥ 3.10 (3.12+ recommended).

### 1. Environment Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 2. Installation

```bash
python -m pip install tensorplay
python -m pip install -e .
# For repo-id loading from MegaHub / Hugging Face / ModelScope:
python -m pip install -e '.[hub]'
```

> **Docker alternative:** build with
> `docker build --build-arg PIP_EXTRA_INDEX_URL=https://download.tensorplay.cn/simple -t megainfer:local .`
> and run with `docker run --gpus all -p 8000:8000 -v /path/to/models:/models:ro megainfer:local /models/<model> --host 0.0.0.0`.
> See [Docker deployment](docs/deployment/docker.md).

### 3. Offline Inference

```bash
python -m megainfer \
  --model <your-model> \
  --prompt "Introduce yourself in one sentence." \
  --max-new-tokens 16

# Hub repo ids are downloaded through the official SDKs before startup
python -m megainfer --model Qwen/Qwen3-8B --source hf --prompt "Hello"
# mega://models/<ns>/<repo>, hf:<ns>/<repo>, ms:<ns>/<repo> also work
```

See [Model sources: MegaHub / Hugging Face / ModelScope](docs/getting_started/model-sources.md).

### 4. Launch the API Server

```bash
megainfer-server --model <your-model> \
  --served-model-name <model-name> \
  --host 127.0.0.1 \
  --port 8000
```

### 5. Verify and Send a Request

Check that the server is ready:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

Send a chat completion request (use the same name as `--served-model-name`):

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model-name>",
    "messages": [{"role": "user", "content": "Introduce yourself in one sentence."}],
    "max_tokens": 128,
    "stream": false
  }'
```

Set `"stream": true` to receive Server-Sent Events. Model and runtime information is available at `/v1/models` and `/api/inference/status`; Prometheus metrics at `/metrics`.

---

## 🔌 API Endpoints

| Endpoint | Description |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI-style chat with streaming, tools, and structured output |
| `POST /v1/completions` | OpenAI-style text completions |
| `POST /v1/embeddings` | OpenAI-style dense embeddings (BGE / BERT; see [`docs/models/embedding.md`](docs/models/embedding.md)) |
| `POST /v1/messages` | Anthropic Messages API (plus `/v1/messages/count_tokens`) |
| `POST /v1/responses` | OpenAI Responses API with a built-in response store |
| `POST /v1/systemone` | TypeSafe decision questions |
| `POST /v1/decisions` | SGLang-style decision questions |
| `POST /v1/load_lora_adapter` | Register a PEFT LoRA adapter at runtime |
| `POST /v1/unload_lora_adapter` | Unregister a LoRA adapter |
| `GET /v1/models` | Available model information |
| `GET /health` | Service health check |
| `GET /metrics` | Prometheus metrics |

---

## 📊 Performance

### Qwen4-35B-A3B kernels on 2× RTX 5090

Measured on 2026-12-24 on 2× NVIDIA RTX 5090 (Blackwell, 32 GiB each, PCIe) using the exact Qwen4-35B-A3B config: 40 layers (30× GatedDeltaNet 16K/32V + 10× QSA GQA 16Q/2KV, head_dim 256), 256 experts top-8, hidden 2048, BF16. Baseline: PyTorch 2.6 on the same hardware.

**256-expert top-8 MoE latency (ms)**

| Batch tokens (T) | MegaInfer | PyTorch | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.1209 | 0.6837 | 5.66× |
| 16 | 0.4517 | 4.2914 | 9.50× |
| 128 | 1.0377 | 10.0358 | **9.67×** |
| 1024 | 1.5638 | 10.2262 | 6.54× |

**Other Qwen4 kernels and projected decode**

| Kernel / metric | Result |
| --- | --- |
| GatedDeltaNet decode (16K/32V) | B=1 0.0762 ms · B=16 0.0753 ms · B=64 0.2253 ms |
| GatedDeltaNet prefill (16K/32V) | S=512 0.7747 ms · S=2048 2.9966 ms |
| QSA GQA SDPA (16Q/2KV, hd=256), MegaInfer / PyTorch | S=512 0.0457 / 0.0430 ms · S=2048 0.2514 / 0.2480 ms · S=8192 2.7743 / 2.7713 ms |
| Projected 40-layer core decode | B=1 7.62 ms · 131.2 tok/s; B=16 21.53 ms · 743.3 tok/s |

The MoE and QSA rows compare MegaInfer against PyTorch 2.6 on the same GPUs; the 40-layer decode row is a projection for the core decode path, not an end-to-end server benchmark. Raw records and reproduction scripts are kept in the Mega Qwen4 benchmark set (2× RTX 5090, 2026-12-24).

### Qwen3-0.6B & Qwen3-8B End-to-End Serving on MetaX C550 (vs vLLM-Mars)

Measured on 2026-12-25 on **1× MetaX C550 (`Mars X203`, 64 GB HBM2e, 1,500 GB/s, 270 TF BF16, HPCC 3.8.2.5)** with native `libhcFlashAttn` paged prefill & `mha_fwd_kvcache` decode, CUDA Graph self-loop (`decode_chunk_steps=8`, 9/9 buckets up to `B=256`), and zero-copy output returns. Baseline: official `vllm 0.28.0 + vllm-mars` on the same card.

| Model & Metric (BF16, `prompt=256`) | MegaInfer | vLLM-Mars (`0.28.0`) | Delta / Telemetry |
| --- | ---: | ---: | --- |
| **Qwen3-0.6B Cold Start** | **11.50 s** | 158.21 s | **13.76× faster** (3/3 bit-exact greedy) |
| **Qwen3-0.6B Prefill `B=4×2048` / `8×2048`** | **85,580 / 85,003 tok/s** | 67,622 / 78,406 tok/s | **+26.6% / +8.4%** |
| **Qwen3-0.6B Decode `B=1` / `16` / `128` / `256` (E2E)** | **394 / 4,180 / 10,283 / 11,144 tok/s** | 266 / 2,848 / 7,968 / 9,631 tok/s | **+48.0% / +46.8% / +29.1% / +15.7%** (Pure peak **15,869 tok/s**) |
| **Qwen3-8B Cold Start** | **20.05 s** | 166.99 s | **8.33× faster** |
| **Qwen3-8B Decode `B=1` / `4` / `16` (Pure)** | **86.1 / 324.5 / 1,144.9 tok/s** | 76.7 / 291.0 / 1,091.6 tok/s | **1,413.7 GB/s (94.2% HBM2e peak, +12.3%)** · 420W |
| **Qwen3-8B Prefill `B=8×2048`** | **13,670 tok/s (215.2 TF)** | 14,583 tok/s | **79.7% BF16 peak · 97% GPU util · 423W / 450W TDP** |

Full C550 charts and full-stack (`megaTrain` + `megaRL`) results: [TensorPlay MetaX Guide](https://github.com/bluemoon-o2/TensorPlay/blob/main/docs/metax.md).

---

## 📚 Documentation

- [Documentation index](docs/README.md) — quickstart, design documents, model notes, benchmarks.
- [Architecture](docs/design/architecture.md) · [Scheduler](docs/design/scheduler.md) · [KV Cache](docs/design/kv-cache.md) · [ExecutionPlan](docs/design/execution-plan.md)
- [Multi-LoRA](docs/design/lora.md) · [Structured output](docs/design/structured-output.md) · [Observability](docs/design/observability.md)
- [Benchmarks](docs/benchmarks/README.md) — [serving benchmark tool](docs/benchmarks/serving.md) · [vs vLLM](docs/benchmarks/oxr-vllm.md) · [vs llama.cpp](docs/benchmarks/llamacpp.md)
- [TensorPlay website](https://www.tensorplay.cn/) · [MegaInfer project page](https://www.tensorplay.cn/projects/megainfer) · [TensorPlay source](https://github.com/bluemoon-o2/TensorPlay) · [Community forum](https://forum.tensorplay.cn)
- [MegaHub](https://mega.tensorplay.cn/) · [megaTrain](https://github.com/ohtensorplay/megatrain) · [megaRL](https://github.com/ohtensorplay/megarl) · [ohtensorplay organization](https://github.com/ohtensorplay)

---

## Contributing & License

- [Contributing guide](CONTRIBUTING.md) — development setup, checks, and pull-request process.
- [Code of Conduct](CODE_OF_CONDUCT.md) · [Security policy](SECURITY.md) · [Changelog](CHANGELOG.md)
- MegaInfer is released under the [Apache License 2.0](LICENSE).

---

<div align="center">
  <p>MegaInfer is part of the <strong>TensorPlay Mega</strong> ecosystem — Travel light. Reach the frontier.</p>
</div>
