//! Bearer-token authentication for guarded HTTP routes, delegating to the
//! shared `mega-cp-gateway::auth` middleware.

pub use mega_cp_gateway::auth::authenticate_api_key;
#[cfg(test)]
use mega_cp_gateway::auth::{constant_time_eq, requires_auth, verify_token};

#[cfg(test)]
mod tests {
    use axum::body::{to_bytes, Body};
    use axum::http::{HeaderValue, Request};
    use axum::middleware::from_fn_with_state;
    use axum::routing::get;
    use axum::{Json, Router};
    use serde_json::{json, Value};
    use tower::ServiceExt;

    use super::{authenticate_api_key, constant_time_eq, requires_auth, verify_token};
    use crate::state::{hash_api_key, AuthState};

    fn test_router(auth: AuthState) -> Router {
        Router::new()
            .route("/v1/models", get(|| async { Json(json!({"object": "list"})) }))
            .route("/health", get(|| async { "ok" }))
            .route("/api/health", get(|| async { "ok" }))
            .layer(from_fn_with_state(auth, authenticate_api_key))
    }

    async fn call(
        app: &Router,
        method: &str,
        uri: &str,
        authorization: Option<&str>,
    ) -> (axum::http::StatusCode, Value) {
        let mut builder = Request::builder().method(method).uri(uri);
        if let Some(authorization) = authorization {
            builder = builder.header("authorization", authorization);
        }
        let response = app
            .clone()
            .oneshot(builder.body(Body::empty()).expect("build request"))
            .await
            .expect("call router");
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read body");
        let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, body)
    }

    #[test]
    fn hash_is_stable_and_distinguishes_keys() {
        assert_eq!(hash_api_key("secret"), hash_api_key("secret"));
        assert_ne!(hash_api_key("secret"), hash_api_key("secrex"));
    }

    #[test]
    fn constant_time_eq_checks_sha256_digests() {
        assert!(constant_time_eq(&hash_api_key("secret"), &hash_api_key("secret")));
        assert!(!constant_time_eq(&hash_api_key("secret"), &hash_api_key("secrex")));
        assert!(!constant_time_eq(
            &hash_api_key("secret"),
            &hash_api_key("secret-more")
        ));
    }

    #[test]
    fn verify_token_accepts_any_configured_bearer_key() {
        let hashes = vec![hash_api_key("secret-a"), hash_api_key("secret-b")];
        assert!(verify_token(
            Some(&HeaderValue::from_static("Bearer secret-a")),
            &hashes
        ));
        assert!(verify_token(
            Some(&HeaderValue::from_static("bearer secret-b")),
            &hashes
        ));
    }

    #[test]
    fn verify_token_rejects_missing_malformed_and_wrong_tokens() {
        let hashes = vec![hash_api_key("secret")];
        assert!(!verify_token(None, &hashes));
        assert!(!verify_token(
            Some(&HeaderValue::from_static("Basic secret")),
            &hashes
        ));
        assert!(!verify_token(
            Some(&HeaderValue::from_static("Bearer")),
            &hashes
        ));
        assert!(!verify_token(
            Some(&HeaderValue::from_static("Bearer wrong")),
            &hashes
        ));
        assert!(!verify_token(Some(&HeaderValue::from_static("Bearer secret")), &[]));
    }

    #[test]
    fn requires_auth_covers_model_and_admin_routes_only() {
        for path in [
            "/v1/models",
            "/v1/chat/completions",
            "/v1/vision/infer",
            "/v1/graph/infer",
            "/api/inference/load",
            "/api/models/loras",
        ] {
            assert!(requires_auth(path), "{path} should be guarded");
        }
        for path in ["/health", "/api/health", "/metrics", "/server_info"] {
            assert!(!requires_auth(path), "{path} should stay open");
        }
    }

    #[tokio::test]
    async fn guarded_route_rejects_missing_or_wrong_token() {
        let app = test_router(AuthState::new(vec!["secret".into()]));
        for authorization in [None, Some("Bearer wrong"), Some("Basic secret")] {
            let (status, body) = call(&app, "GET", "/v1/models", authorization).await;
            assert_eq!(status, axum::http::StatusCode::UNAUTHORIZED);
            assert_eq!(body, json!({"error": "Unauthorized"}));
        }
    }

    #[tokio::test]
    async fn guarded_route_accepts_any_configured_key() {
        let app = test_router(AuthState::new(vec!["secret-a".into(), "secret-b".into()]));
        for token in ["secret-a", "secret-b"] {
            let (status, _) = call(&app, "GET", "/v1/models", Some(&format!("Bearer {token}"))).await;
            assert_eq!(status, axum::http::StatusCode::OK);
        }
    }

    #[tokio::test]
    async fn health_and_options_bypass_auth() {
        let app = test_router(AuthState::new(vec!["secret".into()]));
        for path in ["/health", "/api/health"] {
            let (status, _) = call(&app, "GET", path, None).await;
            assert_eq!(status, axum::http::StatusCode::OK, "{path} should stay open");
        }
        let (status, _) = call(&app, "OPTIONS", "/v1/models", None).await;
        assert_ne!(status, axum::http::StatusCode::UNAUTHORIZED);
    }
}
