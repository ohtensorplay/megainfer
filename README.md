<div align="center">
  <img src="brand/assets/github-banner-1280x320.png" alt="MegaInfer — Inference in motion. An inference engine by TensorPlay" width="1000">

  <p><strong>Lean <code>TokenRuntime</code> inference &amp; serving engine of the <a href="https://www.tensorplay.cn/">TensorPlay Mega</a> ecosystem.</strong><br><sub>Travel light. Reach the frontier.</sub></p>

  <p>
    <a href="https://www.tensorplay.cn/projects/megainfer">Website</a> ·
    <a href="https://www.tensorplay.cn/docs/">Docs</a> ·
    <a href="https://mega.tensorplay.cn/">MegaHub</a> ·
    <a href="#about-megainfer">About</a> ·
    <a href="#-layered-architecture">Architecture</a> ·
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
    <img src="https://img.shields.io/badge/platform-Linux-23347A?style=flat-square&logo=linux&logoColor=white" alt="Linux">
    <img src="https://img.shields.io/badge/accelerators-CUDA%20%7C%20MetaX%20%7C%20NPU%20%7C%20MUSA%20%7C%20DCU-76B900?style=flat-square" alt="Multi-Accelerator">
    <a href="https://github.com/ohtensorplay/megainfer/stargazers"><img src="https://img.shields.io/github/stars/ohtensorplay/megainfer?style=flat-square&label=stars" alt="stars"></a>
    <a href="https://github.com/ohtensorplay/megainfer/actions/workflows/lint.yml"><img src="https://github.com/ohtensorplay/megainfer/actions/workflows/lint.yml/badge.svg" alt="Lint"></a>
    <a href="https://github.com/ohtensorplay/megainfer/actions/workflows/test.yml"><img src="https://github.com/ohtensorplay/megainfer/actions/workflows/test.yml/badge.svg" alt="Tests"></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-23347A?style=flat-square&logoColor=white" alt="License: Apache-2.0"></a>
  </p>
</div>

---

## About MegaInfer

MegaInfer is the stateful **`TokenRuntime`** (LLM / MoE / Hybrid-GDN / VLM / Embeddings inference & serving engine) of the **[TensorPlay](https://github.com/bluemoon-o2/TensorPlay) Mega ecosystem**. Built around a Manifest-First, Day-0 execution model and a shared Rust control plane, it targets low-latency, high-throughput online serving across heterogeneous accelerators without carrying legacy framework baggage.

- ⚡ **Fast**: Continuous batching, paged KV + Rust Radix prefix cache, unified `tp.accelerator.Graph()` decode replay, and dynamic Stax megakernel prefill lowering.
- 🪶 **Lean & Acyclic**: Strictly scoped to stateful token serving and embeddings inside the 3-product-repo Mega topology (`megaInfer`, `megaTrain`, `megaRL`) — stateless model definitions live in the isolated sub-package `megaTrain/packages/mega-model` (`mega-model`), optional inference domain packs (Diffusion, Embodied VLA, Physics, CUA) live in `megaInfer/recipes/` (`megainfer-recipes`, never imported by core `src/megainfer/`), and the shared Rust HTTP/IPC/Radix control plane lives in `megaInfer/rust/control-plane/`.
- 🌐 **Multi-Accelerator by Construction**: Dispatches core kernels through Layer 0 `tensorplay.ops.mega` across all **12 canonical TensorPlay backends** (8 in-tree: CPU, CUDA, ROCm, MetaX C550, Iluvatar CoreX, Hygon DCU, Vulkan, Apple MPS; 4 out-of-tree plugins: Cambricon MLU, Ascend NPU, Moore Threads MUSA, Enflame GCU) with zero mandatory Triton lock-in (`[cuda]` extra is optional).
- 🔌 **Compatible**: OpenAI Chat/Completions/Responses/Embeddings, Anthropic Messages, Decisions, and mounted `/v1/vision/infer` & `/v1/graph/*` routes on one Rust Axum gateway.

> Requirements: Linux · Python ≥ 3.12 · TensorPlay Layer 0 accelerator (NVIDIA Ampere+, MetaX C550, Ascend NPU, MUSA, DCU, or CPU for offline tests).

---

## 🧱 Layered Architecture

MegaInfer sits at **Layer 1 (`TokenRuntime`)** inside the 4-layer acyclic Mega ecosystem:

| Layer | Location (3 Mega Product Repos) | Responsibility |
| --- | --- | --- |
| **Layer 3 — Recipes** | `megaInfer/recipes/` (`megainfer-recipes`) · `megaRL/recipes/` (`megarl-recipes`) | Optional isolated domain packs: Diffusion/Avatar, Embodied VLA, Physics NO, CUA, dLLM RL, RL envs |
| **Layer 2 — Models** | `megaTrain/packages/mega-model/` (`mega-model`) | Pure-stdlib `mega_spec` schemas + pure-TensorPlay `mega_models` modules (zero runtime deps) |
| **Layer 1 — TokenRuntime** | **MegaInfer** (`src/megainfer/`) | `ManifestModel`, continuous batching, KV cache/offload, multi-LoRA, dynamic Stax lowering, embedded `GraphRuntime` for VLM towers |
| **Plane 0.5 — Control & Telemetry** | `megaInfer/rust/control-plane/` · [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability) | Shared Rust Axum gateway, MGLM/MGRL framing, `mega-cp-radix`, `/v1/vision/infer` & `/v1/graph/*`, Prometheus metrics, `tp_observability.search` evidence locks |
| **Layer 0 — Substrate** | [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) | `p10`/`tpx`, `tensorplay.ops.mega` (13 ops), `tp.accelerator.Graph()`, `SlabPagedCache`/VMM, `tensorplay.serve.GraphRuntime`, Stax compiler, Hub v2 `tensorplay.vision` |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/architecture/megainfer-arch-en-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/assets/architecture/megainfer-arch-en-light.png">
    <img src="./docs/assets/architecture/megainfer-arch-en-light.png" alt="MegaInfer Inference & Serving Architecture" width="100%">
  </picture>
</p>

Architectural boundaries are enforced automatically by `tests/test_architecture_gates.py` (zero circular imports, zero `contracts/` model zoo, zero Layer 1 top-level `triton` lock-in, zero hardcoded `CUDAGraph`).

---

## ✨ Key Features

### High-Performance Stateful Token Serving
- **Continuous batching**: decode-first, chunked prefill, and mixed prefill/decode batches with preemption and fair scheduling.
- **Paged KV, Unified VMM Recycle & Rust Radix prefix cache**: GPU paged KV backed by the authoritative Rust `mega-cp-radix` (`megainfer_rs.PyRadixPrefixCache`) for zero-copy prefix sharing and LRU eviction; `PagedKVCache.unmap_vmm(recycle=True)` hands off live VMM physical chunks directly into TensorPlay's unified `VMMPhysicalChunkPool` for zero-copy cross-pool stitching during Sleep/Wake and co-located RL/training handoffs.
- **Heterogeneous PD Disaggregation (`HeteroKVConnector` & Hetero-Aware Radix Routing)**: transfers KV blocks across homogeneous or heterogeneous accelerator pools via Layer 0 `kv_register_buffer` and `kv_put_batch`/`kv_recv_batch` (adaptive off/INT8/FP8 wire codecs, zero-copy Apple Silicon UMA receive), paired with hardware-affinity PD scoring, WAN prefix-cache locality boost, and `KvTransferRecommendation` in `mega-cp-router` (`DistributedRadixRouter`).
- **Hierarchical KV offload**: optional pinned host (Layer 0 `pinned_host_alloc`) and filesystem tiers with content-addressed pages, async DMA, and staged promotion.
- **Quantized KV & Weight-Only INT4**: FP8, INT4, and NVFP4 KV cache schemes; W4A16 INT4 (AWQ / compressed-tensors) and FP8 block-quantized GEMM/MoE paths.
- **Unified Accelerator Graphs**: decode bucket capture/replay via `tensorplay.accelerator.Graph()` (auto-selecting `CUDAGraph`, `ACLGraph`, `MUSAGraph`, or `GCUGraph`).
- **Offline Batched Static-KV/GDN Rollout Engine** (`megainfer.runtime.batch_rollout`): native Layer-1 `BatchRolloutConfig` / `BatchRolloutStats` / `run_batched_rollout(...)` with one-shot `tp.accelerator.Graph()` capture, per-slot `kv_pos_vec` fused decode (`F.kv_cache_update`, `F.gdn_conv1d_silu_step`, `F.gdn_decode_step`), mid-flight continuous slot refill with zero graph re-capture, 1-stage and 2-stage dual-microbatch ping-pong overlap, strided on-device EOS sync, OOM batch-size ladder, and atomic `fsync` resumable JSONL flushing.
- **Dynamic Stax Megakernel Lowering**: `--compile-backend stax` lowers hot SwiGLU dense MLPs, biased vision MLPs, and `ManifestModel` prefill `linear -> silu_mul -> linear` triples via `dynamic=True` + `stax.megakernel=True` with a single `SharedScratchArena` (~5.8–9.4 MB across all layers). Measured **1.11–1.22×** on dense MLPs and **1.09×** on biased vision MLPs on RTX 3090, passing the 1.05× admission gate.
- **Multi-LoRA**: per-request PEFT adapters with batched GEMV kernels, dynamic registration, and fixed slot budgets.

### Day-0 Manifest-First Models & Multimodal VLM
- **Checkpoint-driven Day-0 compiler**: compiles Hugging Face / ModelScope `config.json` and safetensors headers into a verified `manifest.json` without a hardcoded `model_type` whitelist.
- **Next-generation primitives**: Hyper-Connections multi-stream residuals, PLE / Engram per-layer n-gram tables with CPU-offloaded FP8 shards, QSA block-pooled sparse attention, GatedDeltaNet, and native FP8 128×128 block-quantized MoE with TP/EP sharding.
- **Embedded `GraphRuntime` for VLM Vision & Audio Towers**: attaches `mega_models.vision.UniversalVisionTower` (including native 5-D `Conv3d` ViT and dynamic positional-embedding adaptation) and `UniversalAudioTower` inside `tensorplay.serve.GraphRuntime`, wired cleanly into `Engine.sleep()` / `Engine.wake()` weight offload.
- **Speculative decoding**: MTP / EAGLE draft predictors and block-diffusion drafts (DSpark, DFlash / DFlash-2).
- **Zero-search hot path**: manifests, kernel bindings, and `tp_observability.search` evidence locks are verified at cold start; the serving hot path performs zero online search.

### Unified Rust Control Plane & Serving Protocols
- **Single Rust Axum Gateway** (`megainfer-server`, built on `rust/control-plane/`): owns HTTP, constant-time SHA-256 Bearer auth, tokenization, Jinja chat rendering, SSE streaming, tool-call parsing, admission microbatching, and Prometheus `/metrics` with zero Python HTTP/GIL overhead.
- **Complete protocols**: OpenAI Chat Completions, Completions, Responses, Embeddings (`/v1/embeddings`), Anthropic Messages (`/v1/messages`), Decisions (`/v1/systemone`, `/v1/decisions`), LoRA lifecycle, and mounted `GraphRuntime` endpoints (`/v1/vision/infer`, `/v1/graph/*` via `--graph-runtime-url`).
- **Production ready**: engine-level structured JSON decoding, SSRF-protected remote media fetching via sealed `memfd` + `SCM_RIGHTS`, P/D disaggregation routing, and `tensorplay-observability` metrics/tracing.

---

## 🚀 Quick Start

### 1. Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install tensorplay mega-model tensorplay-observability
python -m pip install -e .
# Optional CUDA/Triton fast-path extra or Hub SDK extra:
python -m pip install -e '.[cuda,hub]'
```

> **Docker alternative:** build with
> `docker build --build-arg PIP_EXTRA_INDEX_URL=https://download.tensorplay.cn/simple -t megainfer:local .`
> and run with `docker run --gpus all -p 8000:8000 -v /path/to/models:/models:ro megainfer:local /models/<model> --host 0.0.0.0`.
> See [Docker deployment](docs/deployment/docker.md).

### 2. Offline Inference

```bash
python -m megainfer \
  --model <your-model> \
  --prompt "Introduce yourself in one sentence." \
  --max-new-tokens 16

# Hub repo ids (MegaHub / Hugging Face / ModelScope)
python -m megainfer --model Qwen/Qwen3-8B --source hf --prompt "Hello"
```

See [Model sources](docs/getting_started/model-sources.md).

### 3. Launch the Rust API Server

```bash
megainfer-server --model <your-model> \
  --served-model-name <model-name> \
  --host 127.0.0.1 \
  --port 8000
```

Enable dynamic Stax prefill compilation:

```bash
megainfer-server --model <your-model> \
  --compile-backend stax \
  --compile-regions dense_mlp,vision_mlp
```

### 4. Verify and Send a Request

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<model-name>",
    "messages": [{"role": "user", "content": "Introduce yourself in one sentence."}],
    "max_tokens": 128,
    "stream": false
  }'
```

---

## 🔌 API Endpoints

| Endpoint | Description |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI-style chat with streaming, tools, multimodal media, and structured output |
| `POST /v1/completions` | OpenAI-style text completions |
| `POST /v1/embeddings` | OpenAI-style dense embeddings (see [`docs/models/embedding.md`](docs/models/embedding.md)) |
| `POST /v1/messages` | Anthropic Messages API (plus `/v1/messages/count_tokens`) |
| `POST /v1/responses` | OpenAI Responses API with response store |
| `POST /v1/systemone` · `/v1/decisions` | Structured decision-model scoring endpoints |
| `POST /v1/vision/infer` · `/v1/graph/*` | Mounted `GraphRuntime` stateless vision/tensor-graph routes (`--graph-runtime-url`) |
| `POST /v1/load_lora_adapter` · `/v1/unload_lora_adapter` | Runtime PEFT LoRA adapter management |
| `GET /v1/models` · `/health` · `/metrics` | Model discovery, health check, and Prometheus metrics |

---

## 📊 Performance

### Qwen4-35B-A3B Kernels on 2× RTX 5090

Measured on 2026-12-24 on 2× NVIDIA RTX 5090 (Blackwell, 32 GiB each, PCIe) using the Qwen4-35B-A3B config: 40 layers (30× GatedDeltaNet 16K/32V + 10× QSA GQA 16Q/2KV, head_dim 256), 256 experts top-8, hidden 2048, BF16, compared against a reference baseline on the same hardware.

| Batch tokens (T) | MegaInfer MoE (ms) | Reference Baseline (ms) | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.1209 | 0.6837 | 5.66× |
| 16 | 0.4517 | 4.2914 | 9.50× |
| 128 | 1.0377 | 10.0358 | **9.67×** |
| 1024 | 1.5638 | 10.2262 | 6.54× |

### Qwen3-0.6B & Qwen3-8B End-to-End Serving on MetaX C550 (vs vLLM-Mars)

Measured on 2026-12-25 on **1× MetaX C550 (`Mars X203`, 64 GB HBM2e, 1,500 GB/s, 270 TF BF16, HPCC 3.8.2.5)** with native `libhcFlashAttn` paged prefill & `mha_fwd_kvcache` decode, Accelerator Graph self-loop (`decode_chunk_steps=8`, 9/9 buckets up to `B=256`), and zero-copy output returns vs `vllm 0.28.0 + vllm-mars`.

| Model & Metric (BF16, `prompt=256`) | MegaInfer | vLLM-Mars (`0.28.0`) | Delta / Telemetry |
| --- | ---: | ---: | --- |
| **Qwen3-0.6B Cold Start** | **11.50 s** | 158.21 s | **13.76× faster** |
| **Qwen3-0.6B Prefill `B=4×2048` / `8×2048`** | **85,580 / 85,003 tok/s** | 67,622 / 78,406 tok/s | **+26.6% / +8.4%** |
| **Qwen3-0.6B Decode `B=1` / `16` / `128` / `256` (E2E)** | **394 / 4,180 / 10,283 / 11,144 tok/s** | 266 / 2,848 / 7,968 / 9,631 tok/s | **+48.0% / +46.8% / +29.1% / +15.7%** |
| **Qwen3-8B Cold Start** | **20.05 s** | 166.99 s | **8.33× faster** |
| **Qwen3-8B Decode `B=1` / `4` / `16` (Pure)** | **86.1 / 324.5 / 1,144.9 tok/s** | 76.7 / 291.0 / 1,091.6 tok/s | **1,413.7 GB/s (94.2% HBM2e peak, +12.3%)** |
| **Qwen3-8B Prefill `B=8×2048`** | **13,670 tok/s (215.2 TF)** | 14,583 tok/s | **79.7% BF16 peak · 97% GPU util** |

### Stax Dynamic Prefill & Vision MLP Lowering (RTX 3090, BF16)

| Region / Shape | Token Bucket | Compiled / Eager | Shared Arena | Gate (1.05×) |
| --- | ---: | ---: | ---: | --- |
| `dense_mlp` (`1024→2×2816→1024`, incl. `ManifestModel`) | `1024` (+ dynamic) | **1.11×** | **5.8 MB** | **Accepted** |
| `dense_mlp` (`2048→2×5632→2048`) | `512` (+ dynamic) | **1.22×** | **5.8 MB** | **Accepted** |
| `vision_mlp` (`3584→2×4608→3584`, with bias) | `1024` (+ dynamic) | **1.09×** | **9.4 MB** | **Accepted** |

---

## 📚 Documentation

- [Documentation index](docs/README.md) — quickstart, deployment, model guides, and benchmarks.
- [Quick Start](docs/getting_started/quickstart.md) · [Model Sources](docs/getting_started/model-sources.md) · [Docker Deployment](docs/deployment/docker.md) · [PD Disaggregation](docs/deployment/pd-disaggregation.md)
- [Embeddings](docs/models/embedding.md) · [Benchmarks](docs/benchmarks/README.md)
- Ecosystem repos: [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) · [megaInfer](https://github.com/ohtensorplay/megainfer) · [megaTrain](https://github.com/ohtensorplay/megatrain) · [megaRL](https://github.com/ohtensorplay/megarl) · [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability)

---

## Contributing & License

- [Contributing guide](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security policy](SECURITY.md) · [Changelog](CHANGELOG.md)
- MegaInfer is released under the [Apache License 2.0](LICENSE).
