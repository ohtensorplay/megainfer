//! Common HTTP response and header helpers shared by Mega Axum gateways.

use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use mega_cp_observability::{render_prefixed_prometheus, PROMETHEUS_CONTENT_TYPE};
use mega_cp_router::pool::HOP_BY_HOP_HEADERS;
use serde_json::json;

/// Strip HTTP hop-by-hop headers before relaying an upstream response.
pub fn filter_hop_by_hop_headers(source: &HeaderMap) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in source {
        if HOP_BY_HOP_HEADERS.contains(&name.as_str()) {
            continue;
        }
        headers.insert(name.clone(), value.clone());
    }
    headers
}

/// Build an OpenAI-style structured JSON error response.
pub fn json_error(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    (
        status,
        Json(json!({"error": {"message": message.into(), "type": kind}})),
    )
        .into_response()
}

/// Render a JSON metrics payload as a Prometheus 0.0.4 Axum response.
pub fn prometheus_response(payload_json: &str, prefix: &str) -> Response {
    let text = render_prefixed_prometheus(payload_json, prefix).unwrap_or_default();
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, PROMETHEUS_CONTENT_TYPE)],
        text,
    )
        .into_response()
}
