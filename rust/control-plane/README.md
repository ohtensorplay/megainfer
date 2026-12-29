# Mega Shared Rust Control Plane (`megaInfer/rust/control-plane`)

Shared Plane 0.5 Rust control-plane crates housed in `megaInfer/rust/control-plane/` and consumed by both **MegaInfer** (`TokenRuntime`) and **megaRL** (`OrchestrationRuntime`), plus optional mounted **`GraphRuntime`** (`tensorplay.serve`) HTTP endpoints (`/v1/vision/infer`, `/v1/graph/*`) on the same Axum gateway.

## Local-Verified Scope vs Hardware/Cluster-Deferred Roadmap

- **Verified locally (1× RTX 3090 host, single-node multi-process TCP/UDS)**:
  - **Distributed Radix / KV-Aware Multi-Replica Router (`mega-cp-router::radix_router`)**: replica roles (`Encoder | Prefill | Decode | Unified`), per-replica prefix-hash affinity index, KV occupancy + queue-depth scoring, dynamic `register`/`heartbeat`/`drain`/`activate`/`deregister` + stale-heartbeat reaping, and EPD/PD route planner (`/router/radix/*` on `megainfer-server`).
  - **Out-of-Band Binary Transport Plane (`mega-cp-protocol::transfer` + `mega-cp-router::transport`)**: SHA-256-verified `MGXF` v1 binary tensor-transfer frames, live async **`TcpTransportBackend`** and **`UdsTransportBackend`**, pluggable **`MooncakeFfiDriver` / `MooncakeTransport`** and **`NixlFfiDriver` / `NixlTransport`** FFI boundary traits, and concurrent out-of-band weight-refit streaming (`POST /rollout/weights/stream`) in `megarl-gateway`.
  - **Unified HTTP Gateway (`mega-cp-gateway`)**: constant-time SHA-256 Bearer `AuthState`, Prometheus 0.0.4 rendering, hop-by-hop header filtering, and mounted `/v1/vision/infer` + `/v1/graph/*` routes.
- **Explicitly deferred (requires multi-node IB/RoCE cluster & K8s infrastructure)**:
  - Physical InfiniBand/RoCE GPUDirect RDMA bindings behind `MooncakeFfiDriver` / `NixlFfiDriver` and multi-node 1T-parameter weight-refit benchmarks.
  - Multi-node Kubernetes autoscaling, external service discovery (etcd/EndpointSlice), and cross-node failover benchmarks.

## Crates

| Crate | Path | Responsibility |
| --- | --- | --- |
| `mega-cp-protocol` | `crates/protocol` | MGLM v6 framing (`mglm`, incl. `SubmitGraphInfer = 18` / `GraphInferResult = 19`), MGRL v1 framing + async length-prefixed TCP helpers (`mgrl`), tensor-graph/vision HTTP contracts (`graph`), and `MGXF` v1 out-of-band binary tensor-transfer frames (`transfer`) |
| `mega-cp-observability` | `crates/observability` | Shared wrapper over `tensorplay-observability/rust` (Prometheus 0.0.4 exposition, JSON/TTY structured logs, SHA-256 `EvidenceLedger` verification) |
| `mega-cp-radix` | `crates/radix` | Authoritative page-aligned compressed `RadixPrefixCache` + BLAKE2b-8 `fingerprint_token_ids` |
| `mega-cp-router` | `crates/router` | `admission`, monotonic `ModelRegistry`, `lease`, `pool` (`WorkerPool`/`AdminGate`), **`radix_router`** (`DistributedRadixRouter`, `ReplicaRole`, `RoutePlan`), and **`transport`** (`TransportBackend`, `TcpTransportBackend`, `UdsTransportBackend`, `MooncakeTransport`, `NixlTransport`) |
| `mega-cp-gateway` | `crates/gateway` | Constant-time SHA-256 Bearer `AuthState` + `authenticate_api_key` middleware, `filter_hop_by_hop_headers`/`prometheus_response`/`json_error`, and mountable `GraphRuntimeBackend` / `HttpGraphBackend` / `graph_routes()` (`/v1/vision/infer`, `/v1/graph/infer`, `/v1/graph/models`, `/v1/graph/sleep`, `/v1/graph/wake`) |

## Verification

```bash
# Tests all 5 shared control-plane crates + MegaInfer Rust crates:
cargo test --manifest-path ../Cargo.toml --workspace --exclude megainfer-rs -j 4
# Tests megaRL Rust workspace wired to ../../megaInfer/rust/control-plane/crates/*:
cargo test --manifest-path ../../../megaRL/rust/Cargo.toml --workspace --exclude megarl-rs -j 4
```
