//! Shared gateway state.

use std::collections::HashMap;
use std::sync::Arc;

pub use mega_cp_gateway::auth::AuthState;
#[cfg(test)]
pub use mega_cp_gateway::auth::hash_api_key;
use mega_cp_gateway::GraphRuntimeBackend;
use megainfer_engine_client::WorkerSupervisor;
use megainfer_tokenizer::ModelTokenizer;
use serde_json::Value;
use tokio::sync::RwLock;

pub struct AppState {
    pub client: Arc<WorkerSupervisor>,
    pub tokenizer: &'static ModelTokenizer,
    pub served_model_name: String,
    pub grammar: String,
    pub tool_parser: String,
    pub preserve_special_tokens: bool,
    pub max_model_len: usize,
    pub enable_lora: bool,
    /// OpenAI Responses store. Frontend-local, never persisted.
    pub responses: RwLock<HashMap<String, Value>>,
    pub auth: AuthState,
    pub profiler: Arc<crate::profiling::Profiler>,
    /// Process-level `megainfer_proxy_*` / `megainfer_replica_*` counters. Always on
    /// (a handful of atomics) so the metric series exist without opt-in flags.
    pub metrics: Arc<crate::replica_metrics::ReplicaMetrics>,
    pub tokenizer_batcher: crate::tokenizer_batcher::TokenizerBatcher,
    pub fetch_config: crate::remote_media::FetchConfig,
    /// Optional prefill/decode disaggregation router. None keeps all requests
    /// on the local worker (the default single-node path).
    pub pd: Option<Arc<crate::pd_router::PDRouter>>,
    /// Opt-in control plane plugins, all process-local.
    pub admin: Option<Arc<crate::control_plane::AdminController>>,
    pub controller: Arc<crate::control_plane::Controller>,
    pub lease_tracker: crate::control_plane::LeaseTracker,
    pub weight_update: Option<Arc<crate::control_plane::WeightUpdateCoordinator>>,
    pub replica_router: Option<Arc<crate::replica_router::ReplicaRouter>>,
    /// Distributed Radix / KV-aware multi-replica router and EPD/PD route planner.
    pub radix_router: Arc<mega_cp_router::radix_router::DistributedRadixRouter>,
    pub stage_graph: Option<Arc<crate::stage_graph::StageGraphRuntime>>,
    /// Optional stateless tensor-graph / vision runtime mounted onto `/v1/vision/infer`
    /// and `/v1/graph/infer` on this same gateway.
    pub graph_backend: Option<Arc<dyn GraphRuntimeBackend>>,
}

impl AppState {
    pub fn new(
        client: Arc<WorkerSupervisor>,
        tokenizer: ModelTokenizer,
        served_model_name: String,
        descriptor: Value,
        enable_lora: bool,
        tokenizer_coalesce_wait: std::time::Duration,
        tokenizer_max_batch: usize,
    ) -> Self {
        let grammar = tokenizer.output_grammar().to_string();
        let (tool_parser, tool_preserve) = {
            let (name, preserve) = tokenizer.tool_call_parser();
            (name.to_string(), preserve)
        };
        let preserve_special_tokens =
            grammar == "inkling" || grammar == "gemma4" || tool_preserve;
        // Install the IPC frame observer only when profiling is enabled. The
        // supervisor re-installs it on rebuilt worker clients as well.
        let profiler = Arc::new(crate::profiling::Profiler::from_env());
        if profiler.enabled() {
            client.set_observer(Arc::new(crate::profiling::IpcFrameObserver::new(
                Arc::clone(&profiler),
            )));
        }
        let tokenizer: &'static ModelTokenizer = Box::leak(Box::new(tokenizer));
        let tokenizer_batcher = crate::tokenizer_batcher::TokenizerBatcher::new(
            tokenizer,
            tokenizer_coalesce_wait,
            tokenizer_max_batch,
        );
        let max_model_len = descriptor
            .get("max_model_len")
            .and_then(Value::as_u64)
            .unwrap_or(32_768) as usize;
        Self {
            client,
            tokenizer,
            served_model_name,
            grammar,
            tool_parser,
            preserve_special_tokens,
            max_model_len,
            enable_lora,
            responses: RwLock::new(HashMap::new()),
            auth: AuthState::new(Vec::new()),
            profiler,
            metrics: Arc::new(crate::replica_metrics::ReplicaMetrics::new()),
            tokenizer_batcher,
            fetch_config: crate::remote_media::FetchConfig::from_env(),
            pd: None,
            admin: None,
            controller: Arc::new(crate::control_plane::Controller::new()),
            lease_tracker: crate::control_plane::LeaseTracker::default(),
            weight_update: None,
            replica_router: None,
            radix_router: Arc::new(mega_cp_router::radix_router::DistributedRadixRouter::default()),
            stage_graph: None,
            graph_backend: mega_cp_gateway::HttpGraphBackend::from_env().ok().flatten(),
        }
    }

    /// Enable opt-in prefill/decode disaggregation routing.
    pub fn with_pd(mut self, pd: Option<Arc<crate::pd_router::PDRouter>>) -> Self {
        self.pd = pd;
        self
    }

    /// Enable the opt-in admin / controller / weight-update control plane.
    pub fn with_control_plane(mut self, enabled: bool) -> anyhow::Result<Self> {
        if enabled {
            let admin = Arc::new(crate::control_plane::AdminController::new());
            let controller = Arc::new(crate::control_plane::Controller::new());
            self.weight_update = Some(Arc::new(
                crate::control_plane::WeightUpdateCoordinator::new(admin.clone())
                    .map_err(anyhow::Error::msg)?,
            ));
            self.admin = Some(admin);
            self.lease_tracker =
                crate::control_plane::LeaseTracker::new(Some(controller.clone()));
            self.controller = controller;
        }
        Ok(self)
    }

    /// Enable the opt-in horizontal replica router.
    pub fn with_replica_router(
        mut self,
        router: Option<Arc<crate::replica_router::ReplicaRouter>>,
    ) -> Self {
        self.replica_router = router;
        self
    }

    /// Attach a prebuilt in-process stage graph runtime.
    pub fn with_stage_graph(
        mut self,
        graph: Option<Arc<crate::stage_graph::StageGraphRuntime>>,
    ) -> Self {
        if let Some(graph) = &graph {
            let _ = graph.start();
        }
        self.stage_graph = graph;
        self
    }

    /// Attach a `GraphRuntime` HTTP/in-process backend to `/v1/vision/infer` and `/v1/graph/infer`.
    pub fn with_graph_backend(
        mut self,
        backend: Option<Arc<dyn GraphRuntimeBackend>>,
    ) -> Self {
        if backend.is_some() {
            self.graph_backend = backend;
        }
        self
    }

    /// Configure the API keys accepted by guarded HTTP routes.
    pub fn with_api_keys(mut self, api_keys: Vec<String>) -> Self {
        self.auth = AuthState::new(api_keys);
        self
    }
}
