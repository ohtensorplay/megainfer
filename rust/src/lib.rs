//! MegaInfer gateway host-path accelerators.
//!
//! The crate is split by concern: [`parser`] owns the streaming output state
//! machines, [`sse`] assembles OpenAI-compatible chunks, [`cache`] holds the
//! radix prefix cache, [`logging`] mirrors the shared JSON log envelope, and
//! [`bindings`] is the thin PyO3 facade. No parsing logic lives in this crate
//! root.

mod bindings;
pub mod cache;
pub mod frames;
pub mod logging;
pub mod metrics;
pub mod parser;
pub mod sse;

use pyo3::prelude::*;

/// Gateway host-path accelerators.
#[pymodule]
fn megainfer_rs(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bindings::register(module)
}
