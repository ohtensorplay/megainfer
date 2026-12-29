//! Constant-time SHA-256 Bearer-token authentication for guarded HTTP routes.
//!
//! Keys are stored as 32-byte SHA-256 digests so comparisons are fixed-length
//! and execute in constant time. When no keys are configured, authentication
//! is disabled and adds no hot-path overhead.

use axum::extract::{Request, State};
use axum::http::header::AUTHORIZATION;
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

pub type ApiKeyHash = [u8; 32];

/// Compute the SHA-256 digest of a raw API key.
pub fn hash_api_key(api_key: &str) -> ApiKeyHash {
    Sha256::digest(api_key.as_bytes()).into()
}

/// Constant-time equality over two 32-byte SHA-256 digests.
pub fn constant_time_eq(left: &ApiKeyHash, right: &ApiKeyHash) -> bool {
    bool::from(left.ct_eq(right))
}

/// Route prefixes that expose models or mutate server state.
pub const GUARDED_PREFIXES: &[&str] = &["/v1", "/v2", "/inference", "/api"];

/// Helper endpoints that remain reachable without credentials (liveness probes,
/// Prometheus scraping, and server introspection).
pub const UNGUARDED_PATHS: &[&str] = &["/health", "/api/health", "/metrics", "/server_info"];

/// Bearer-token credentials shared across gateway routes and middleware.
#[derive(Clone, Debug, Default)]
pub struct AuthState {
    api_key_hashes: Vec<ApiKeyHash>,
}

impl AuthState {
    pub fn new(api_keys: Vec<String>) -> Self {
        Self {
            api_key_hashes: api_keys
                .into_iter()
                .filter(|key| !key.is_empty())
                .map(|key| hash_api_key(&key))
                .collect(),
        }
    }

    pub fn from_optional_token(token: Option<&str>) -> Self {
        match token {
            Some(tok) if !tok.is_empty() => Self::new(vec![tok.to_string()]),
            _ => Self::default(),
        }
    }

    pub fn is_enabled(&self) -> bool {
        !self.api_key_hashes.is_empty()
    }

    pub fn api_key_hashes(&self) -> &[ApiKeyHash] {
        &self.api_key_hashes
    }

    /// Strict Bearer header verification: requires `Authorization: Bearer <key>`.
    /// Returns true when auth is disabled.
    pub fn verify_bearer_headers(&self, headers: &HeaderMap) -> bool {
        if !self.is_enabled() {
            return true;
        }
        verify_token(headers.get(AUTHORIZATION), &self.api_key_hashes)
    }

    /// Lenient header verification accepting either `Authorization: Bearer <key>`
    /// or `Authorization: <key>` in constant time. Returns true when auth is disabled.
    pub fn verify_headers_lenient(&self, headers: &HeaderMap) -> bool {
        if !self.is_enabled() {
            return true;
        }
        let Some(raw) = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
            return false;
        };
        let token = if let Some((scheme, rest)) = raw.split_once(' ') {
            if scheme.eq_ignore_ascii_case("bearer") {
                rest
            } else {
                return false;
            }
        } else {
            raw
        };
        if token.is_empty() {
            return false;
        }
        let token_hash = hash_api_key(token);
        let mut matched = false;
        for api_key_hash in &self.api_key_hashes {
            matched |= constant_time_eq(&token_hash, api_key_hash);
        }
        matched
    }
}

/// Returns true if `path` falls under a guarded prefix and is not explicitly unguarded.
pub fn requires_auth(path: &str) -> bool {
    if UNGUARDED_PATHS.contains(&path) {
        return false;
    }
    GUARDED_PREFIXES.iter().any(|prefix| path.starts_with(prefix))
}

/// Constant-time verification of an `Authorization: Bearer <token>` header against
/// a slice of SHA-256 key hashes.
pub fn verify_token(authorization: Option<&HeaderValue>, api_key_hashes: &[ApiKeyHash]) -> bool {
    let Some(authorization) = authorization else {
        return false;
    };
    let Ok(authorization) = authorization.to_str() else {
        return false;
    };
    let Some((scheme, token)) = authorization.split_once(' ') else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() {
        return false;
    }

    let token_hash = hash_api_key(token);
    let mut matched = false;
    for api_key_hash in api_key_hashes {
        matched |= constant_time_eq(&token_hash, api_key_hash);
    }
    matched
}

/// Axum middleware that rejects unauthenticated requests to guarded routes.
pub async fn authenticate_api_key(
    State(auth): State<AuthState>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS || !requires_auth(req.uri().path()) {
        return next.run(req).await;
    }
    if verify_token(req.headers().get(AUTHORIZATION), auth.api_key_hashes()) {
        return next.run(req).await;
    }

    (
        StatusCode::UNAUTHORIZED,
        Json(json!({ "error": "Unauthorized" })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::Request;
    use axum::middleware::from_fn_with_state;
    use axum::routing::get;
    use axum::Router;
    use serde_json::Value;
    use tower::ServiceExt;

    fn test_router(auth: AuthState) -> Router {
        Router::new()
            .route("/v1/models", get(|| async { Json(json!({"object": "list"})) }))
            .route("/v1/vision/infer", get(|| async { Json(json!({"ok": true})) }))
            .route("/health", get(|| async { "ok" }))
            .layer(from_fn_with_state(auth, authenticate_api_key))
    }

    #[tokio::test]
    async fn middleware_guards_v1_routes_including_vision_infer() {
        let app = test_router(AuthState::new(vec!["secret-a".into()]));

        let denied = app
            .clone()
            .oneshot(Request::builder().uri("/v1/vision/infer").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);

        let allowed = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/vision/infer")
                    .header("authorization", "Bearer secret-a")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(allowed.status(), StatusCode::OK);
        let bytes = to_bytes(allowed.into_body(), usize::MAX).await.unwrap();
        let val: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(val["ok"], true);
    }

    #[test]
    fn lenient_header_check_accepts_bearer_and_raw_tokens() {
        let auth = AuthState::from_optional_token(Some("secret"));
        let mut h_bearer = HeaderMap::new();
        h_bearer.insert(AUTHORIZATION, HeaderValue::from_static("Bearer secret"));
        assert!(auth.verify_headers_lenient(&h_bearer));

        let mut h_raw = HeaderMap::new();
        h_raw.insert(AUTHORIZATION, HeaderValue::from_static("secret"));
        assert!(auth.verify_headers_lenient(&h_raw));

        let mut h_basic = HeaderMap::new();
        h_basic.insert(AUTHORIZATION, HeaderValue::from_static("Basic secret"));
        assert!(!auth.verify_headers_lenient(&h_basic));
    }
}
