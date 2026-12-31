//! Opt-in stateless replica router for horizontal gateway scaling, backed by
//! `mega-cp-router::pool::WorkerPool` and `mega-cp-gateway::filter_hop_by_hop_headers`.
//!
//! Each request is forwarded to one worker; 4xx replies are relayed verbatim
//! and only transport / 5xx failures count towards worker cooldown disabling.

use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use mega_cp_gateway::filter_hop_by_hop_headers;
pub use mega_cp_router::pool::{
    RoutingPolicy as Policy, WorkerEndpoint as WorkerSpec, WorkerPool,
};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::profiling::{milestone, Profiler};

fn validate_worker(worker: &WorkerSpec) -> Result<(), String> {
    let parsed = reqwest::Url::parse(&worker.url)
        .map_err(|_| "worker url must be an absolute http(s) URL".to_string())?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err("worker url must be an absolute http(s) URL".into());
    }
    if worker.name.trim().is_empty() {
        return Err("worker name must not be empty".into());
    }
    Ok(())
}

#[derive(Debug, Clone, Deserialize)]
pub struct RouterConfig {
    pub workers: Vec<WorkerSpec>,
    #[serde(default)]
    pub policy: Policy,
    #[serde(default = "default_timeout")]
    pub timeout_s: f64,
    #[serde(default = "default_connections")]
    pub max_connections: usize,
    #[serde(default = "default_threshold")]
    pub failure_threshold: i64,
    #[serde(default = "default_cooldown")]
    pub cooldown_s: f64,
    #[serde(default = "default_health_path")]
    pub health_path: String,
}

fn default_timeout() -> f64 {
    300.0
}
fn default_connections() -> usize {
    100
}
fn default_threshold() -> i64 {
    3
}
fn default_cooldown() -> f64 {
    30.0
}
fn default_health_path() -> String {
    "/health".into()
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            workers: Vec::new(),
            policy: Policy::RoundRobin,
            timeout_s: 300.0,
            max_connections: 100,
            failure_threshold: 3,
            cooldown_s: 30.0,
            health_path: "/health".into(),
        }
    }
}

impl RouterConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.workers.is_empty() {
            return Err("router requires at least one worker".into());
        }
        let mut urls = std::collections::HashSet::new();
        let mut names = std::collections::HashSet::new();
        for worker in &self.workers {
            validate_worker(worker)?;
            if !names.insert(worker.name.clone()) {
                return Err("router worker names must be unique".into());
            }
            if !urls.insert(worker.url.clone()) {
                return Err("router worker urls must be unique".into());
            }
        }
        if self.policy != Policy::RoundRobin && self.workers.len() < 2 {
            return Err(format!(
                "{} policy requires two or more workers",
                self.policy.as_str()
            ));
        }
        if !self.timeout_s.is_finite() || self.timeout_s <= 0.0 || self.timeout_s > 3600.0 {
            return Err("timeout_s must be in (0, 3600]".into());
        }
        if self.max_connections == 0 {
            return Err("max_connections must be positive".into());
        }
        if self.failure_threshold <= 0 {
            return Err("failure_threshold must be positive".into());
        }
        if self.cooldown_s <= 0.0 {
            return Err("cooldown_s must be positive".into());
        }
        if !self.health_path.starts_with('/') {
            return Err("health_path must start with '/'".into());
        }
        Ok(())
    }
}

pub struct ReplicaRouter {
    config: Arc<RouterConfig>,
    pool: WorkerPool,
    client: Client,
}

impl ReplicaRouter {
    pub fn new(config: RouterConfig) -> Result<Self, String> {
        config.validate()?;
        let pool = WorkerPool::new(
            config.workers.clone(),
            config.policy,
            config.failure_threshold,
            config.cooldown_s,
        );
        let client = Client::builder()
            .timeout(Duration::from_secs_f64(config.timeout_s))
            .pool_max_idle_per_host(config.max_connections)
            .build()
            .map_err(|err| format!("cannot build router HTTP client: {err}"))?;
        Ok(Self {
            config: Arc::new(config),
            pool,
            client,
        })
    }

    #[cfg(test)]
    fn enabled_workers(&self) -> Vec<usize> {
        self.pool.enabled_indices()
    }

    #[cfg(test)]
    fn mark_failure(&self, index: usize) {
        self.pool.mark_failure(index);
    }

    fn select(&self) -> Result<usize, String> {
        self.pool.select()
    }

    /// Forward one request to a single worker and relay the reply.
    pub async fn route(
        &self,
        payload: Value,
        path: &str,
        profiler: &Profiler,
    ) -> Result<Response, String> {
        let index = self.select()?;
        let worker = &self.config.workers[index];
        self.pool.mark_start(index);
        let url = format!("{}{}", worker.url.trim_end_matches('/'), path);
        let hop_id = payload
            .get("request_id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| uuid::Uuid::new_v4().simple().to_string());
        tracing::info!(event = "hop_sent", stage = "router", src = "gateway", dst = %worker.url, request_id = %hop_id);
        profiler.record_hop(milestone::HOP_SENT, &hop_id, "gateway", &worker.url, "request");
        let response = self
            .client
            .post(&url)
            .json(&payload)
            .send()
            .await
            .map_err(|err| {
                self.pool.mark_failure(index);
                format!("replica {} is unavailable: {err}", worker.name)
            })?;
        let status = response.status().as_u16();
        let headers = filter_hop_by_hop_headers(response.headers());
        if (400..500).contains(&status) {
            self.pool.mark_success(index);
        } else if status >= 500 {
            self.pool.mark_failure(index);
        } else {
            self.pool.mark_success(index);
        }
        let bytes = response.bytes().await.unwrap_or_default();
        profiler.record_hop(milestone::HOP_RECEIVED, &hop_id, "gateway", &worker.url, "request");
        let mut out = (
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
            bytes.to_vec(),
        )
            .into_response();
        if !headers.is_empty() {
            *out.headers_mut() = headers;
        }
        Ok(out)
    }

    pub async fn ready(&self) -> Value {
        let mut healthy = 0usize;
        let total = self.config.workers.len();
        for worker in &self.config.workers {
            let url = format!("{}{}", worker.url.trim_end_matches('/'), self.config.health_path);
            if let Ok(response) = self.client.get(&url).send().await {
                if response.status().is_success() {
                    healthy += 1;
                }
            }
        }
        json!({"ready": healthy == total, "healthy": healthy, "total": total})
    }

    pub fn snapshot(&self) -> Value {
        self.pool.snapshot()
    }
}

pub async fn router_ready(State(state): State<crate::app::SharedState>) -> Response {
    match &state.replica_router {
        Some(router) => Json(router.ready().await).into_response(),
        None => (StatusCode::NOT_FOUND, "router is disabled").into_response(),
    }
}

pub async fn router_status(State(state): State<crate::app::SharedState>) -> Response {
    match &state.replica_router {
        Some(router) => Json(router.snapshot()).into_response(),
        None => (StatusCode::NOT_FOUND, "router is disabled").into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct RadixReplicaIdRequest {
    pub replica_id: String,
}

#[derive(Debug, Deserialize)]
pub struct RadixPlanRequest {
    #[serde(default)]
    pub prefix_hashes: Vec<String>,
    #[serde(default)]
    pub has_multimodal: bool,
}

pub async fn radix_register(
    State(state): State<crate::app::SharedState>,
    Json(spec): Json<mega_cp_router::radix_router::RadixReplicaSpec>,
) -> Response {
    match state.radix_router.register(spec) {
        Ok(()) => Json(json!({"ok": true, "status": state.radix_router.snapshot()})).into_response(),
        Err(err) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": err}))).into_response(),
    }
}

pub async fn radix_heartbeat(
    State(state): State<crate::app::SharedState>,
    Json(hb): Json<mega_cp_router::radix_router::ReplicaHeartbeat>,
) -> Response {
    if state.radix_router.heartbeat(hb) {
        Json(json!({"ok": true})).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({"ok": false, "error": "unknown replica_id"})),
        )
            .into_response()
    }
}

pub async fn radix_drain(
    State(state): State<crate::app::SharedState>,
    Json(req): Json<RadixReplicaIdRequest>,
) -> Response {
    if state.radix_router.drain(&req.replica_id) {
        Json(json!({"ok": true, "replica_id": req.replica_id, "draining": true})).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({"ok": false, "error": "unknown replica_id"})),
        )
            .into_response()
    }
}

pub async fn radix_activate(
    State(state): State<crate::app::SharedState>,
    Json(req): Json<RadixReplicaIdRequest>,
) -> Response {
    if state.radix_router.activate(&req.replica_id) {
        Json(json!({"ok": true, "replica_id": req.replica_id, "draining": false})).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({"ok": false, "error": "unknown replica_id"})),
        )
            .into_response()
    }
}

pub async fn radix_deregister(
    State(state): State<crate::app::SharedState>,
    Json(req): Json<RadixReplicaIdRequest>,
) -> Response {
    if state.radix_router.deregister(&req.replica_id) {
        Json(json!({"ok": true, "replica_id": req.replica_id})).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({"ok": false, "error": "unknown replica_id"})),
        )
            .into_response()
    }
}

pub async fn radix_plan(
    State(state): State<crate::app::SharedState>,
    Json(req): Json<RadixPlanRequest>,
) -> Response {
    match state
        .radix_router
        .plan_route(&req.prefix_hashes, req.has_multimodal)
    {
        Ok(plan) => Json(json!({"ok": true, "plan": plan})).into_response(),
        Err(err) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"ok": false, "error": err})),
        )
            .into_response(),
    }
}

pub async fn radix_status(State(state): State<crate::app::SharedState>) -> Response {
    Json(state.radix_router.snapshot()).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> RouterConfig {
        RouterConfig {
            workers: vec![
                WorkerSpec { url: "http://a.example".into(), name: "a".into() },
                WorkerSpec { url: "http://b.example".into(), name: "b".into() },
            ],
            ..RouterConfig::default()
        }
    }

    #[test]
    fn config_validation_enforces_worker_constraints() {
        assert!(ReplicaRouter::new(config()).is_ok());
        let mut bad = config();
        bad.workers.clear();
        assert_eq!(ReplicaRouter::new(bad).err().unwrap(), "router requires at least one worker");
        let mut bad = config();
        bad.workers[1].name = "a".into();
        assert_eq!(ReplicaRouter::new(bad).err().unwrap(), "router worker names must be unique");
        let mut bad = config();
        bad.policy = Policy::Random;
        bad.workers.pop();
        assert!(ReplicaRouter::new(bad).err().unwrap().contains("requires two or more workers"));
        let mut bad = config();
        bad.health_path = "health".into();
        assert_eq!(ReplicaRouter::new(bad).err().unwrap(), "health_path must start with '/'");
    }

    #[test]
    fn round_robin_selects_all_workers() {
        let router = ReplicaRouter::new(config()).unwrap();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..8 {
            seen.insert(router.select().unwrap());
        }
        assert_eq!(seen.len(), 2);
    }

    #[test]
    fn failures_disable_worker_then_expire() {
        let router = ReplicaRouter::new(RouterConfig {
            cooldown_s: 0.001,
            ..config()
        })
        .unwrap();
        for _ in 0..3 {
            router.mark_failure(0);
        }
        assert!(!router.enabled_workers().contains(&0));
        std::thread::sleep(Duration::from_millis(5));
        assert!(router.enabled_workers().contains(&0));
    }

    #[tokio::test]
    async fn route_records_hop_pair_in_profiling_view() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mock = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buffer = vec![0u8; 8192];
            let _ = socket.read(&mut buffer).await.unwrap_or_default();
            let body = "{\"ok\":true}";
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });

        let path = std::env::temp_dir().join(format!(
            "megainfer-router-hop-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let profiler = Profiler::for_test(path.clone());
        let router = ReplicaRouter::new(RouterConfig {
            workers: vec![WorkerSpec {
                url: format!("http://{addr}"),
                name: "mock".into(),
            }],
            ..RouterConfig::default()
        })
        .unwrap();
        let response = router
            .route(json!({"request_id": "hop-req"}), "/v1/chat/completions", &profiler)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        mock.await.unwrap();
        drop(profiler);

        let view = crate::profiling::view_files(std::slice::from_ref(&path), Some("hop-req"));
        let hops = view["hops"].as_array().unwrap();
        assert_eq!(hops.len(), 1, "a router request must emit one hop pair");
        assert_eq!(hops[0]["request_id"], "hop-req");
        assert_eq!(hops[0]["src"], "gateway");
        assert_eq!(hops[0]["chunk_id"], "request");
        assert_eq!(hops[0]["matched"], true);
        let _ = std::fs::remove_file(path);
    }

    #[tokio::test]
    async fn transport_error_releases_inflight_slot() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let router = ReplicaRouter::new(RouterConfig {
            workers: vec![WorkerSpec {
                url: format!("http://{addr}"),
                name: "dead".into(),
            }],
            ..RouterConfig::default()
        })
        .unwrap();
        let profiler = crate::profiling::Profiler::disabled();
        assert!(router.route(json!({}), "/v1/chat/completions", &profiler).await.is_err());
        let snapshot = router.snapshot();
        let worker = &snapshot["workers"][0];
        assert_eq!(worker["inflight"], 0, "failed relay must not leak capacity");
        assert_eq!(worker["failures"], 1);
    }

    #[test]
    fn distributed_radix_router_plans_epd_and_respects_drain() {
        use mega_cp_router::radix_router::{
            DistributedRadixRouter, RadixReplicaSpec, ReplicaHeartbeat, ReplicaRole,
        };

        let router = DistributedRadixRouter::default();
        router
            .register(RadixReplicaSpec {
                replica_id: "enc-0".into(),
                url: "http://127.0.0.1:9100".into(),
                role: ReplicaRole::Encoder,
                capacity: 16,
                kv_total_blocks: 64,
                prefixes: vec![],
                ..Default::default()
            })
            .unwrap();
        router
            .register(RadixReplicaSpec {
                replica_id: "pf-warm".into(),
                url: "http://127.0.0.1:9101".into(),
                role: ReplicaRole::Prefill,
                capacity: 32,
                kv_total_blocks: 1024,
                prefixes: vec!["h0".into(), "h1".into()],
                ..Default::default()
            })
            .unwrap();
        router
            .register(RadixReplicaSpec {
                replica_id: "pf-cold".into(),
                url: "http://127.0.0.1:9102".into(),
                role: ReplicaRole::Prefill,
                capacity: 32,
                kv_total_blocks: 1024,
                prefixes: vec![],
                ..Default::default()
            })
            .unwrap();
        router
            .register(RadixReplicaSpec {
                replica_id: "dec-0".into(),
                url: "http://127.0.0.1:9103".into(),
                role: ReplicaRole::Decode,
                capacity: 64,
                kv_total_blocks: 2048,
                prefixes: vec![],
                ..Default::default()
            })
            .unwrap();

        assert!(router.heartbeat(ReplicaHeartbeat {
            replica_id: "dec-0".into(),
            inflight: 2,
            queue_depth: 1,
            kv_used_blocks: 256,
            kv_total_blocks: None,
            prefixes: None,
            healthy: Some(true),
            ..Default::default()
        }));

        let epd = router
            .plan_route(&["h0".into(), "h1".into()], true)
            .unwrap();
        assert_eq!(epd.mode, "epd");
        assert_eq!(epd.encoder.as_ref().unwrap().replica_id, "enc-0");
        assert_eq!(epd.prefill.as_ref().unwrap().replica_id, "pf-warm");
        assert_eq!(epd.decode.replica_id, "dec-0");

        // Draining pf-warm forces failover to pf-cold.
        assert!(router.drain("pf-warm"));
        let pd = router
            .plan_route(&["h0".into(), "h1".into()], false)
            .unwrap();
        assert_eq!(pd.mode, "pd");
        assert!(pd.encoder.is_none());
        assert_eq!(pd.prefill.as_ref().unwrap().replica_id, "pf-cold");

        assert!(router.activate("pf-warm"));
        assert!(router.deregister("pf-cold"));
        let snap = router.snapshot();
        assert_eq!(snap["replica_count"], 3);
        assert_eq!(snap["indexed_prefixes"], 2);
    }
}
