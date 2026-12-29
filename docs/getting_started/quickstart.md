# 快速开始

环境：Linux、Python ≥ 3.12、TensorPlay Layer 0 加速设备（NVIDIA Ampere+、MetaX C550、Ascend NPU、MUSA、DCU 等）。

## 安装

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install tensorplay mega-model tensorplay-observability
python -m pip install -e .
python -m pip install -e '.[cuda,hub]'   # 可选：CUDA/Triton 加速路径与 Hub 仓库 ID 加载
```

## 离线推理

```bash
python -m megainfer --model <model> --prompt "Introduce yourself in one sentence." --max-new-tokens 16
```

## 在线服务（Rust `megainfer-server`）

```bash
megainfer-server --model <model> --served-model-name <name> --host 127.0.0.1 --port 8000
```

如需启用动态 Stax 预填充下沉或挂载外部 `GraphRuntime` 视觉/张量图路由：

```bash
megainfer-server --model <model> \
  --compile-backend stax \
  --compile-regions dense_mlp,vision_mlp \
  --graph-runtime-url http://127.0.0.1:8081
```

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"<name>","messages":[{"role":"user","content":"Hello"}],"max_tokens":128,"stream":false}'
```

`stream: true` 返回 SSE。模型与运行时状态在 `/v1/models` 和 `/api/inference/status`，Prometheus 指标在 `/metrics`。

## 端点

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/v1/chat/completions` | OpenAI Chat；流式、工具、多模态与结构化输出 |
| POST | `/v1/completions` | OpenAI 文本补全 |
| POST | `/v1/embeddings` | OpenAI 嵌入（见 [`docs/models/embedding.md`](../models/embedding.md)） |
| POST | `/v1/messages` | Anthropic Messages（含 `/v1/messages/count_tokens`） |
| POST | `/v1/responses` | OpenAI Responses（内置 response store） |
| POST | `/v1/systemone` · `/v1/decisions` | 决策模型打分端点 |
| POST / GET | `/v1/vision/infer` · `/v1/graph/*` | 挂载的 `GraphRuntime` 视觉/张量图推理与 `sleep`/`wake` 控制 |
| POST | `/v1/load_lora_adapter` · `/v1/unload_lora_adapter` | 运行时 LoRA 注册与卸载 |
| GET | `/v1/models` · `/health` · `/metrics` | 模型、健康、指标 |
