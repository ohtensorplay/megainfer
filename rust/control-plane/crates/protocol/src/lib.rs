//! Shared IPC framing and tensor-graph HTTP protocol contracts for the Mega
//! control plane.
//!
//! * [`mglm`]: MGLM v6 big-endian 10-byte header framing used between gateways
//!   and inference workers.
//! * [`mgrl`]: MGRL v1 little-endian 12-byte header framing and async
//!   length-prefixed TCP helpers used between rollout gateways and RL workers.
//! * [`graph`]: Canonical HTTP/IPC request and response contracts for stateless
//!   spatial/vision and generic tensor-graph inference (`/v1/vision/infer`,
//!   `/v1/graph/infer`).

pub mod graph;
pub mod mglm;
pub mod mgrl;
pub mod transfer;
