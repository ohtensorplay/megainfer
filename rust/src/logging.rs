//! Structured log envelope shared with the Python workers via
//! `mega-cp-observability` (wrapping `tensorplay-observability`).

pub use mega_cp_observability::humanlog::{emit_event_at, render_human_log};
pub use mega_cp_observability::jsonlog::{emit_event, render_json_log, write_json_log};

/// Emit a structured event tagged with the caller's `file:line`.
#[macro_export]
macro_rules! emit_event {
    ($logger:expr, $level:expr, $event:expr, $fields:expr $(,)?) => {
        $crate::logging::emit_event_at($logger, $level, $event, file!(), line!(), $fields)
    };
}
