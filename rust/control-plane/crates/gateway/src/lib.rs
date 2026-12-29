//! Shared HTTP/Axum gateway primitives for the Mega control plane.
//!
//! * [`auth`]: Constant-time SHA-256 Bearer authentication state and Axum middleware.
//! * [`http`]: Hop-by-hop header filtering, JSON error responses, and Prometheus 0.0.4 responses.
//! * [`graph`]: Mountable `/v1/vision/infer` and `/v1/graph/infer` routes so
//!   optional `GraphRuntime` HTTP serving mounts onto the same Rust gateway.

pub mod auth;
pub mod graph;
pub mod http;

pub use auth::{
    authenticate_api_key, constant_time_eq, hash_api_key, requires_auth, verify_token, ApiKeyHash,
    AuthState,
};
pub use graph::{
    graph_routes, BoxFuture, GraphBackendError, GraphRuntimeBackend, HttpGraphBackend,
};
pub use http::{filter_hop_by_hop_headers, json_error, prometheus_response};
