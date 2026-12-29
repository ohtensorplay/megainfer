//! Mountable `GraphRuntime` HTTP endpoint hook (`/v1/vision/infer`,
//! `/v1/graph/infer`, `/v1/graph/models`, `/v1/graph/sleep`, `/v1/graph/wake`).
//!
//! Stateless spatial/vision graphs (CNN, ConvNeXt, Swin, ViT, VLM vision
//! towers, DiT/UNet/VAE steps, `.play v2` executables) mount directly onto the
//! shared Rust gateway rather than spawning a separate HTTP server.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use mega_cp_protocol::graph::{
    GraphInferRequest, GraphInferResponse, GraphModelInfo, VisionInferRequest, VisionInferResponse,
};
use mega_cp_router::pool::AdminGate;
use reqwest::Client;
use serde_json::{json, Value};

use crate::http::json_error;

/// Object-safe boxed future type used by [`GraphRuntimeBackend`].
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Error returned by a [`GraphRuntimeBackend`] implementation.
#[derive(Debug, Clone)]
pub struct GraphBackendError {
    pub status: StatusCode,
    pub message: String,
}

impl GraphBackendError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    pub fn unavailable(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: message.into(),
        }
    }

    pub fn bad_gateway(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_GATEWAY,
            message: message.into(),
        }
    }

    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_IMPLEMENTED,
            message: message.into(),
        }
    }
}

/// Pluggable backend trait for serving stateless tensor graphs on the shared
/// Rust gateway. Implementations may forward to a local/remote `GraphRuntime`
/// worker over HTTP/IPC or execute in-process.
pub trait GraphRuntimeBackend: Send + Sync {
    fn infer_vision(
        &self,
        request: VisionInferRequest,
    ) -> BoxFuture<'_, Result<VisionInferResponse, GraphBackendError>>;

    fn infer_graph(
        &self,
        request: GraphInferRequest,
    ) -> BoxFuture<'_, Result<GraphInferResponse, GraphBackendError>>;

    fn list_models(&self) -> BoxFuture<'_, Result<Vec<GraphModelInfo>, GraphBackendError>>;

    fn sleep(&self) -> BoxFuture<'_, Result<Value, GraphBackendError>> {
        Box::pin(async {
            Err(GraphBackendError::not_implemented(
                "graph runtime backend does not implement sleep",
            ))
        })
    }

    fn wake(&self) -> BoxFuture<'_, Result<Value, GraphBackendError>> {
        Box::pin(async {
            Err(GraphBackendError::not_implemented(
                "graph runtime backend does not implement wake",
            ))
        })
    }
}

/// HTTP-forwarding [`GraphRuntimeBackend`] targeting a `GraphRuntime` worker.
pub struct HttpGraphBackend {
    base_url: String,
    client: Client,
}

impl HttpGraphBackend {
    pub fn new(base_url: impl Into<String>, timeout: Duration) -> Result<Self, String> {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let parsed = reqwest::Url::parse(&base_url)
            .map_err(|_| "graph runtime URL must be an absolute http(s) URL".to_string())?;
        if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
            return Err("graph runtime URL must be an absolute http(s) URL".into());
        }
        let client = Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|err| format!("failed to build graph runtime HTTP client: {err}"))?;
        Ok(Self { base_url, client })
    }

    pub fn from_env() -> Result<Option<Arc<dyn GraphRuntimeBackend>>, String> {
        let Ok(url) = std::env::var("MEGA_GRAPH_RUNTIME_URL") else {
            return Ok(None);
        };
        let url = url.trim();
        if url.is_empty() {
            return Ok(None);
        }
        let timeout_s = std::env::var("MEGA_GRAPH_RUNTIME_TIMEOUT_S")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(60.0);
        let backend = Self::new(url, Duration::from_secs_f64(timeout_s))?;
        Ok(Some(Arc::new(backend)))
    }

    async fn post_json<Req: serde::Serialize, Resp: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        body: &Req,
    ) -> Result<Resp, GraphBackendError> {
        let url = format!("{}{}", self.base_url, path);
        let response = self
            .client
            .post(&url)
            .json(body)
            .send()
            .await
            .map_err(|err| GraphBackendError::unavailable(format!("graph runtime unavailable: {err}")))?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(GraphBackendError {
                status: StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
                message: if text.is_empty() {
                    format!("graph runtime returned HTTP {}", status.as_u16())
                } else {
                    text
                },
            });
        }
        response
            .json::<Resp>()
            .await
            .map_err(|err| GraphBackendError::bad_gateway(format!("invalid graph runtime reply: {err}")))
    }
}

impl GraphRuntimeBackend for HttpGraphBackend {
    fn infer_vision(
        &self,
        request: VisionInferRequest,
    ) -> BoxFuture<'_, Result<VisionInferResponse, GraphBackendError>> {
        Box::pin(async move { self.post_json("/v1/vision/infer", &request).await })
    }

    fn infer_graph(
        &self,
        request: GraphInferRequest,
    ) -> BoxFuture<'_, Result<GraphInferResponse, GraphBackendError>> {
        Box::pin(async move { self.post_json("/v1/graph/infer", &request).await })
    }

    fn list_models(&self) -> BoxFuture<'_, Result<Vec<GraphModelInfo>, GraphBackendError>> {
        Box::pin(async move {
            let url = format!("{}/v1/graph/models", self.base_url);
            let response = self.client.get(&url).send().await.map_err(|err| {
                GraphBackendError::unavailable(format!("graph runtime unavailable: {err}"))
            })?;
            if !response.status().is_success() {
                return Err(GraphBackendError::bad_gateway(format!(
                    "graph runtime returned HTTP {}",
                    response.status().as_u16()
                )));
            }
            let value: Value = response.json().await.map_err(|err| {
                GraphBackendError::bad_gateway(format!("invalid graph models reply: {err}"))
            })?;
            let list = value
                .get("data")
                .cloned()
                .unwrap_or(value);
            serde_json::from_value(list).map_err(|err| {
                GraphBackendError::bad_gateway(format!("invalid graph model descriptor: {err}"))
            })
        })
    }

    fn sleep(&self) -> BoxFuture<'_, Result<Value, GraphBackendError>> {
        Box::pin(async move { self.post_json("/v1/graph/sleep", &json!({})).await })
    }

    fn wake(&self) -> BoxFuture<'_, Result<Value, GraphBackendError>> {
        Box::pin(async move { self.post_json("/v1/graph/wake", &json!({})).await })
    }
}

#[derive(Clone)]
struct GraphHookState {
    backend: Option<Arc<dyn GraphRuntimeBackend>>,
    admin_gate: Option<AdminGate>,
}

impl GraphHookState {
    fn check_paused(&self) -> Option<Response> {
        let paused = self.admin_gate.as_ref().is_some_and(AdminGate::is_paused);
        if paused {
            Some(json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Gateway paused by admin control plane",
            ))
        } else {
            None
        }
    }
}

async fn handle_vision_infer(
    State(state): State<GraphHookState>,
    Json(req): Json<VisionInferRequest>,
) -> Response {
    if let Some(resp) = state.check_paused() {
        return resp;
    }
    if let Err(msg) = req.validate() {
        return json_error(StatusCode::BAD_REQUEST, msg);
    }
    let Some(backend) = &state.backend else {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "GraphRuntime backend is not attached for /v1/vision/infer; \
             configure --graph-runtime-url or MEGA_GRAPH_RUNTIME_URL",
        );
    };
    match backend.infer_vision(req).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => json_error(err.status, err.message),
    }
}

async fn handle_graph_infer(
    State(state): State<GraphHookState>,
    Json(req): Json<GraphInferRequest>,
) -> Response {
    if let Some(resp) = state.check_paused() {
        return resp;
    }
    if let Err(msg) = req.validate() {
        return json_error(StatusCode::BAD_REQUEST, msg);
    }
    let Some(backend) = &state.backend else {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "GraphRuntime backend is not attached for /v1/graph/infer; \
             configure --graph-runtime-url or MEGA_GRAPH_RUNTIME_URL",
        );
    };
    match backend.infer_graph(req).await {
        Ok(resp) => Json(resp).into_response(),
        Err(err) => json_error(err.status, err.message),
    }
}

async fn handle_graph_models(State(state): State<GraphHookState>) -> Response {
    let Some(backend) = &state.backend else {
        return Json(json!({
            "object": "list",
            "enabled": false,
            "data": [],
        }))
        .into_response();
    };
    match backend.list_models().await {
        Ok(models) => Json(json!({
            "object": "list",
            "enabled": true,
            "data": models,
        }))
        .into_response(),
        Err(err) => json_error(err.status, err.message),
    }
}

async fn handle_graph_sleep(State(state): State<GraphHookState>) -> Response {
    let Some(backend) = &state.backend else {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "GraphRuntime backend is not attached for /v1/graph/sleep",
        );
    };
    match backend.sleep().await {
        Ok(val) => Json(val).into_response(),
        Err(err) => json_error(err.status, err.message),
    }
}

async fn handle_graph_wake(State(state): State<GraphHookState>) -> Response {
    let Some(backend) = &state.backend else {
        return json_error(
            StatusCode::NOT_IMPLEMENTED,
            "GraphRuntime backend is not attached for /v1/graph/wake",
        );
    };
    match backend.wake().await {
        Ok(val) => Json(val).into_response(),
        Err(err) => json_error(err.status, err.message),
    }
}

/// Build an Axum [`Router`] exposing `/v1/vision/infer`, `/v1/graph/infer`,
/// `/v1/graph/models`, `/v1/graph/sleep`, and `/v1/graph/wake`.
///
/// Merge this router into any Mega Rust gateway so stateless vision and tensor
/// graph serving reuses the same HTTP listener, Bearer auth middleware, and
/// admin pause fence.
pub fn graph_routes(
    backend: Option<Arc<dyn GraphRuntimeBackend>>,
    admin_gate: Option<AdminGate>,
) -> Router {
    let state = GraphHookState {
        backend,
        admin_gate,
    };
    Router::new()
        .route("/v1/vision/infer", post(handle_vision_infer))
        .route("/v1/graph/infer", post(handle_graph_infer))
        .route("/v1/graph/models", get(handle_graph_models))
        .route("/v1/graph/sleep", post(handle_graph_sleep))
        .route("/v1/graph/wake", post(handle_graph_wake))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, Ordering};

    use axum::body::{to_bytes, Body};
    use axum::http::Request;
    use axum::middleware::from_fn_with_state;
    use mega_cp_protocol::graph::TensorSpecPayload;
    use tower::ServiceExt;

    use crate::auth::{authenticate_api_key, AuthState};

    struct StubGraphBackend {
        sleeping: AtomicBool,
    }

    impl GraphRuntimeBackend for StubGraphBackend {
        fn infer_vision(
            &self,
            request: VisionInferRequest,
        ) -> BoxFuture<'_, Result<VisionInferResponse, GraphBackendError>> {
            Box::pin(async move {
                let mut outputs = BTreeMap::new();
                outputs.insert(
                    "logits".into(),
                    TensorSpecPayload {
                        shape: vec![1, 2],
                        dtype: "float32".into(),
                        data_b64: None,
                        values: Some(json!([[0.1, 0.9]])),
                        shm_handle: None,
                    },
                );
                Ok(VisionInferResponse {
                    id: request.request_id.unwrap_or_else(|| "vis-1".into()),
                    object: "vision.inference".into(),
                    model: request.model,
                    task: request.task,
                    backend: request.backend.unwrap_or_else(|| "stax".into()),
                    outputs,
                    predictions: Some(json!([{"class_id": 1, "score": 0.9}])),
                    latency_ms: 1.25,
                    metadata: BTreeMap::new(),
                })
            })
        }

        fn infer_graph(
            &self,
            request: GraphInferRequest,
        ) -> BoxFuture<'_, Result<GraphInferResponse, GraphBackendError>> {
            Box::pin(async move {
                Ok(GraphInferResponse {
                    id: request.request_id.unwrap_or_else(|| "grp-1".into()),
                    object: "graph.inference".into(),
                    model: request.model,
                    backend: request.backend.unwrap_or_else(|| "tensorrt".into()),
                    outputs: request.inputs,
                    latency_ms: 0.75,
                    metadata: BTreeMap::new(),
                })
            })
        }

        fn list_models(&self) -> BoxFuture<'_, Result<Vec<GraphModelInfo>, GraphBackendError>> {
            let sleeping = self.sleeping.load(Ordering::Relaxed);
            Box::pin(async move {
                Ok(vec![GraphModelInfo {
                    id: "swin_t".into(),
                    family: "vision".into(),
                    backend: "stax".into(),
                    tasks: vec!["classify".into(), "encode".into()],
                    sleeping,
                }])
            })
        }

        fn sleep(&self) -> BoxFuture<'_, Result<Value, GraphBackendError>> {
            self.sleeping.store(true, Ordering::Relaxed);
            Box::pin(async { Ok(json!({"status": "sleeping"})) })
        }

        fn wake(&self) -> BoxFuture<'_, Result<Value, GraphBackendError>> {
            self.sleeping.store(false, Ordering::Relaxed);
            Box::pin(async { Ok(json!({"status": "awake"})) })
        }
    }

    async fn post_json(app: &Router, uri: &str, body: Value, auth: Option<&str>) -> (StatusCode, Value) {
        let mut req = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json");
        if let Some(auth) = auth {
            req = req.header("authorization", auth);
        }
        let resp = app
            .clone()
            .oneshot(req.body(Body::from(body.to_string())).unwrap())
            .await
            .unwrap();
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    #[tokio::test]
    async fn unconfigured_hook_returns_501_and_empty_model_list() {
        let app = graph_routes(None, None);
        let (status, body) = post_json(
            &app,
            "/v1/vision/infer",
            json!({"model": "resnet50", "images": ["AAAA"]}),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert!(body["error"]["message"].as_str().unwrap().contains("MEGA_GRAPH_RUNTIME_URL"));

        let resp = app
            .oneshot(Request::builder().uri("/v1/graph/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        let val: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(val["enabled"], false);
    }

    #[tokio::test]
    async fn mounted_graph_routes_serve_vision_graph_sleep_wake_and_respect_auth_and_pause() {
        let gate = AdminGate::new();
        let backend: Arc<dyn GraphRuntimeBackend> = Arc::new(StubGraphBackend {
            sleeping: AtomicBool::new(false),
        });
        let auth = AuthState::new(vec!["top-secret".into()]);
        let app = graph_routes(Some(backend), Some(gate.clone()))
            .layer(from_fn_with_state(auth, authenticate_api_key));

        // Guarded by the shared Bearer middleware.
        let (status, _) = post_json(
            &app,
            "/v1/vision/infer",
            json!({"model": "swin_t", "images": ["AAAA"]}),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        // Authorized vision inference succeeds.
        let (status, body) = post_json(
            &app,
            "/v1/vision/infer",
            json!({"model": "swin_t", "task": "classify", "images": ["AAAA"], "top_k": 1}),
            Some("Bearer top-secret"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["object"], "vision.inference");
        assert_eq!(body["model"], "swin_t");
        assert_eq!(body["predictions"][0]["class_id"], 1);

        // Generic tensor-graph inference succeeds.
        let (status, body) = post_json(
            &app,
            "/v1/graph/infer",
            json!({
                "model": "swin_t",
                "inputs": {
                    "pixel_values": {"shape": [1, 3, 224, 224], "dtype": "float16", "values": [0.0]}
                }
            }),
            Some("Bearer top-secret"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["object"], "graph.inference");
        assert_eq!(body["backend"], "tensorrt");

        // Sleep / wake hooks work.
        let (status, body) = post_json(&app, "/v1/graph/sleep", json!({}), Some("Bearer top-secret")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "sleeping");
        let (status, body) = post_json(&app, "/v1/graph/wake", json!({}), Some("Bearer top-secret")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "awake");

        // Admin pause fences vision and graph inference with 503.
        gate.pause("weight_sync");
        let (status, _) = post_json(
            &app,
            "/v1/vision/infer",
            json!({"model": "swin_t", "images": ["AAAA"]}),
            Some("Bearer top-secret"),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn http_graph_backend_forwards_to_upstream_worker() {
        let backend_stub: Arc<dyn GraphRuntimeBackend> = Arc::new(StubGraphBackend {
            sleeping: AtomicBool::new(false),
        });
        let upstream = graph_routes(Some(backend_stub), None);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, upstream).await.unwrap();
        });

        let proxy_backend = Arc::new(
            HttpGraphBackend::new(format!("http://{addr}"), Duration::from_secs(5)).unwrap(),
        );
        let proxy = graph_routes(Some(proxy_backend), None);

        let (status, body) = post_json(
            &proxy,
            "/v1/vision/infer",
            json!({"model": "convnext_tiny", "images": ["AAAA"]}),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["model"], "convnext_tiny");

        server.abort();
    }
}
