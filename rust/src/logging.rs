//! Structured log envelope shared with the Python workers.
//!
//! The gateway does not maintain its own copy of the log schema: the
//! `tensorplay-observability` crate is the single implementation used by both
//! Rust and Python services. Terminal output uses a vLLM-style human format;
//! redirected stderr keeps the byte-identical JSON envelope for log shippers.

pub use tensorplay_observability::humanlog::{emit_event_at, render_human_log};
pub use tensorplay_observability::jsonlog::{emit_event, render_json_log, write_json_log};

/// Emit a structured event with the caller's `file:line`, like vLLM's log
/// prefix, so human-readable output is actionable without losing JSON fields.
#[macro_export]
macro_rules! emit_event {
    ($logger:expr, $level:expr, $event:expr, $fields:expr $(,)?) => {
        $crate::logging::emit_event_at($logger, $level, $event, file!(), line!(), $fields)
    };
}
