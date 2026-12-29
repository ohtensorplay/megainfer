# Mega Shared Rust Control Plane (`megaInfer/rust/control-plane`)

Shared Plane 0.5 Rust control-plane crates housed in `megaInfer/rust/control-plane/` and consumed by both **MegaInfer** (`TokenRuntime`) and **megaRL** (`OrchestrationRuntime`), plus optional mounted **`GraphRuntime`** (`tensorplay.serve`) HTTP endpoints (`/v1/vision/infer`, `/v1/graph/*`) on the same Axum gateway.

## Crates

| Crate | Path | Responsibility |
| --- | --- | --- |
| `mega-cp-protocol` | `crates/protocol` | MGLM v6 framing (`mglm`, incl. `SubmitGraphInfer = 18` / `GraphInferResult = 19`), MGRL v1 framing + async length-prefixed TCP helpers (`mgrl`), and tensor-graph/vision HTTP contracts (`graph`) |
| `mega-cp-observability` | `crates/observability` | Shared wrapper over `tensorplay-observability/rust` (Prometheus 0.0.4 exposition, JSON/TTY structured logs, SHA-256 `EvidenceLedger` verification) |
| `mega-cp-radix` | `crates/radix` | Authoritative page-aligned compressed `RadixPrefixCache` + BLAKE2b-8 `fingerprint_token_ids` |
| `mega-cp-router` | `crates/router` | `admission` (`StalenessBudget`, `TokenBucketRateLimiter`, `AsyncPacer`, `TokenSlotSemaphore`, `VersionLedger`), monotonic `ModelRegistry`, `LeaseTable`/`RdmaProvider`/`TensorShard`, `WorkerPool`/`RoutingPolicy`/`AdminGate` |
| `mega-cp-gateway` | `crates/gateway` | Constant-time SHA-256 Bearer `AuthState` + `authenticate_api_key` middleware, `filter_hop_by_hop_headers`/`prometheus_response`/`json_error`, and mountable `GraphRuntimeBackend` / `HttpGraphBackend` / `graph_routes()` (`/v1/vision/infer`, `/v1/graph/infer`, `/v1/graph/models`, `/v1/graph/sleep`, `/v1/graph/wake`) |

## Verification

```bash
# Tests all 5 shared control-plane crates + MegaInfer Rust crates:
cargo test --manifest-path ../Cargo.toml --workspace --exclude megainfer-rs -j 4
# Tests megaRL Rust workspace wired to ../../megaInfer/rust/control-plane/crates/*:
cargo test --manifest-path ../../../megaRL/rust/Cargo.toml --workspace --exclude megarl-rs -j 4
```
