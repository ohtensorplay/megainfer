//! Shared observability and evidence-ledger surface for the Mega control plane.
//!
//! Wraps `tensorplay-observability` so `megaInfer`, `megaRL`, and any mounted
//! `GraphRuntime` HTTP endpoints expose byte-identical Prometheus 0.0.4
//! expositions, structured JSON/TTY logs, and SHA-256 evidence verification.

use serde_json::Value;

pub use tensorplay_observability::{
    canonical_digest, canonical_json, emit_event, emit_event_at, evidence, humanlog, jsonlog,
    metrics, render_human_log, render_json_log, render_prometheus_metrics, render_service_metrics,
    sha256_bytes, sha256_file, summarize_ledger_for_agent, verify_evidence_lock_file,
    verify_evidence_lock_json, verify_trial_ledger_jsonl, EvidenceError, EvidenceLockSummary,
    LedgerSummary, EVIDENCE_LOCK_DOMAIN, EVIDENCE_SCHEMA_VERSION, TRIAL_LEDGER_DOMAIN,
};

/// Standard Prometheus text exposition 0.0.4 media type.
pub const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Render a JSON metrics snapshot string with the given metric prefix.
pub fn render_prefixed_prometheus(
    payload_json: &str,
    prefix: &str,
) -> Result<String, serde_json::Error> {
    tensorplay_observability::render_prometheus_metrics(payload_json, prefix)
}

/// Render a `serde_json::Value` metrics snapshot with the given metric prefix.
pub fn render_value_prometheus(
    snapshot: &Value,
    prefix: &str,
) -> Result<String, serde_json::Error> {
    let serialized = serde_json::to_string(snapshot)?;
    render_prefixed_prometheus(&serialized, prefix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn renders_prefixed_metrics_from_value() {
        let text = render_value_prometheus(
            &json!({"gateway": {"requests": 4, "latency_ms": 1.5}}),
            "megacp",
        )
        .unwrap();
        assert!(text.contains("megacp_gateway_requests 4\n"));
        assert!(text.contains("megacp_gateway_latency_ms 1.5\n"));
    }

    #[test]
    fn reexports_canonical_digest_helpers() {
        let digest = canonical_digest(&json!({"b": 2, "a": 1}), EVIDENCE_LOCK_DOMAIN).unwrap();
        assert_eq!(digest.len(), 64);
        assert_eq!(
            digest,
            canonical_digest(&json!({"a": 1, "b": 2}), EVIDENCE_LOCK_DOMAIN).unwrap()
        );
    }
}
