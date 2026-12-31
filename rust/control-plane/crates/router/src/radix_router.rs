//! Distributed Radix / KV-aware multi-replica router and EPD/PD route planner.
//!
//! Tracks replica roles (`Encoder | Prefill | Decode | Unified`), per-replica
//! prefix-hash affinity maps, KV cache block occupancy, queue depth, and
//! dynamic lifecycle (`register`, `heartbeat`, `drain`, `activate`,
//! `deregister`, stale heartbeat reaping).

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// Serving role played by a replica in a unified, PD, or EPD deployment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplicaRole {
    Encoder,
    Prefill,
    Decode,
    Unified,
}

impl ReplicaRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Encoder => "encoder",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Unified => "unified",
        }
    }
}

/// Registration payload for one serving replica.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RadixReplicaSpec {
    pub replica_id: String,
    pub url: String,
    #[serde(default = "default_role")]
    pub role: ReplicaRole,
    #[serde(default = "default_capacity")]
    pub capacity: u32,
    #[serde(default = "default_kv_blocks")]
    pub kv_total_blocks: u64,
    #[serde(default)]
    pub prefixes: Vec<String>,
    /// Optional accelerator family reported by Layer 0 (e.g. `"cuda"`, `"mps"`, `"metax"`, `"npu"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_family: Option<String>,
    /// Optional sustained FP16/BF16 compute throughput (TFLOPS) for prefill affinity scoring.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp16_tflops: Option<f64>,
    /// Optional sustained memory bandwidth (GB/s) for decode affinity scoring.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_bandwidth_gbps: Option<f64>,
    /// True for unified-memory hosts (e.g. Apple Silicon UMA) with zero-copy decode staging.
    #[serde(default)]
    pub unified_memory: bool,
    /// Optional host identifier used to detect intra-node IPC eligibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_id: Option<String>,
    /// Optional Layer 0 `backend="hetero"` logical rank for direct `kv_put_batch` routing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hetero_rank: Option<i32>,
    /// Optional measured link RTT (ms) to the peer pool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_rtt_ms: Option<f64>,
    /// Optional measured link bandwidth (Mbps) to the peer pool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_bw_mbps: Option<f64>,
    /// Optional preferred KV connector advertised by this replica (`"hetero"`, `"cuda_ipc"`, `"mooncake"`, `"nixl"`, `"tcp"`, `"shm"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_connector: Option<String>,
}

impl Default for RadixReplicaSpec {
    fn default() -> Self {
        Self {
            replica_id: String::new(),
            url: String::new(),
            role: default_role(),
            capacity: default_capacity(),
            kv_total_blocks: default_kv_blocks(),
            prefixes: Vec::new(),
            device_family: None,
            fp16_tflops: None,
            memory_bandwidth_gbps: None,
            unified_memory: false,
            host_id: None,
            hetero_rank: None,
            link_rtt_ms: None,
            link_bw_mbps: None,
            kv_connector: None,
        }
    }
}

impl Default for ReplicaRole {
    fn default() -> Self {
        Self::Unified
    }
}

fn default_role() -> ReplicaRole {
    ReplicaRole::Unified
}

fn default_capacity() -> u32 {
    64
}

fn default_kv_blocks() -> u64 {
    1024
}

/// Live telemetry heartbeat emitted by a replica.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReplicaHeartbeat {
    pub replica_id: String,
    #[serde(default)]
    pub inflight: u32,
    #[serde(default)]
    pub queue_depth: u32,
    #[serde(default)]
    pub kv_used_blocks: u64,
    #[serde(default)]
    pub kv_total_blocks: Option<u64>,
    #[serde(default)]
    pub prefixes: Option<Vec<String>>,
    #[serde(default)]
    pub healthy: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_rtt_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_bw_mbps: Option<f64>,
}

/// Tunable linear scoring weights used to rank candidate replicas.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RadixScoringWeights {
    /// Bonus per matched prefix-hash depth (favors replicas with warmer KV).
    pub prefix_match_weight: f64,
    /// Bonus scaled by free KV block fraction in `[0, 1]`.
    pub kv_free_weight: f64,
    /// Penalty scaled by `queue_depth / capacity`.
    pub queue_penalty_weight: f64,
    /// Penalty scaled by `inflight / capacity`.
    pub inflight_penalty_weight: f64,
    /// Bonus scaled by role-matched hardware capability (TFLOPS for prefill,
    /// memory bandwidth + UMA for decode).
    #[serde(default = "default_hardware_affinity_weight")]
    pub hardware_affinity_weight: f64,
    /// Extra multiplier applied to `prefix_match_weight` on high-RTT WAN links
    /// (`link_rtt_ms >= 5.0`) so cache-hit locality dominates cross-WAN KV transfer.
    #[serde(default = "default_wan_cache_locality_boost")]
    pub wan_cache_locality_boost: f64,
}

fn default_hardware_affinity_weight() -> f64 {
    0.75
}

fn default_wan_cache_locality_boost() -> f64 {
    2.5
}

impl Default for RadixScoringWeights {
    fn default() -> Self {
        Self {
            prefix_match_weight: 4.0,
            kv_free_weight: 2.0,
            queue_penalty_weight: 3.0,
            inflight_penalty_weight: 1.5,
            hardware_affinity_weight: default_hardware_affinity_weight(),
            wan_cache_locality_boost: default_wan_cache_locality_boost(),
        }
    }
}

/// Recommended Layer 0 / transport-plane KV transfer plan for PD/EPD routes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvTransferRecommendation {
    /// `"cuda_ipc"` | `"hetero"` | `"mooncake"` | `"nixl"` | `"tcp"` | `"shm"`
    pub connector: String,
    /// `"off"` | `"fp8"` | `"int8"`
    pub codec: String,
    pub cross_vendor: bool,
    pub wan_link: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_rank: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_rank: Option<i32>,
}

/// One selected replica inside a [`RoutePlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectedReplica {
    pub replica_id: String,
    pub url: String,
    pub role: ReplicaRole,
    pub matched_prefix_depth: usize,
    pub kv_occupancy: f64,
    pub queue_depth: u32,
    pub score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hetero_rank: Option<i32>,
}

/// Planned execution path for one request across Encoder / Prefill / Decode or
/// Unified replica pools.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutePlan {
    /// `"epd"` | `"pd"` | `"unified"`
    pub mode: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoder: Option<SelectedReplica>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill: Option<SelectedReplica>,
    pub decode: SelectedReplica,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_transfer: Option<KvTransferRecommendation>,
}

#[derive(Debug, Clone)]
struct ReplicaEntry {
    replica_id: String,
    url: String,
    role: ReplicaRole,
    capacity: u32,
    inflight: u32,
    queue_depth: u32,
    kv_used_blocks: u64,
    kv_total_blocks: u64,
    prefixes: HashSet<String>,
    healthy: bool,
    draining: bool,
    last_heartbeat_ms: u128,
    device_family: Option<String>,
    fp16_tflops: Option<f64>,
    memory_bandwidth_gbps: Option<f64>,
    unified_memory: bool,
    host_id: Option<String>,
    hetero_rank: Option<i32>,
    link_rtt_ms: Option<f64>,
    link_bw_mbps: Option<f64>,
    kv_connector: Option<String>,
}

const WAN_RTT_THRESHOLD_MS: f64 = 5.0;

fn recommend_codec_from_bw(bw_mbps: Option<f64>) -> &'static str {
    match bw_mbps {
        Some(bw) if bw.is_finite() && bw > 0.0 => {
            let mbytes_s = bw / 8.0;
            if mbytes_s >= 500.0 {
                "off"
            } else if mbytes_s >= 50.0 {
                "fp8"
            } else {
                "int8"
            }
        }
        _ => "off",
    }
}

impl ReplicaEntry {
    fn kv_occupancy(&self) -> f64 {
        if self.kv_total_blocks == 0 {
            return 0.0;
        }
        (self.kv_used_blocks as f64 / self.kv_total_blocks as f64).clamp(0.0, 1.0)
    }

    fn is_routable(&self, now: u128, heartbeat_ttl_ms: u128) -> bool {
        self.healthy
            && !self.draining
            && now.saturating_sub(self.last_heartbeat_ms) <= heartbeat_ttl_ms
    }

    fn is_wan_link(&self) -> bool {
        self.link_rtt_ms
            .map(|rtt| rtt.is_finite() && rtt >= WAN_RTT_THRESHOLD_MS)
            .unwrap_or(false)
    }

    /// Role-specific hardware affinity score in `[0, ~1.5]`.
    /// Returns `0.0` when no hardware telemetry is registered so homogeneous
    /// deployments keep identical legacy scoring behavior.
    fn hardware_affinity_score(&self, role: ReplicaRole) -> f64 {
        match role {
            ReplicaRole::Prefill | ReplicaRole::Encoder => {
                // Compute-bound: prefer higher FP16/BF16 TFLOPS (log-scaled).
                match self.fp16_tflops {
                    Some(tf) if tf.is_finite() && tf > 0.0 => (1.0 + tf).log2() / 10.0,
                    _ => 0.0,
                }
            }
            ReplicaRole::Decode => {
                // Memory-bandwidth + capacity bound: favor high BW and UMA zero-copy.
                let bw_term = match self.memory_bandwidth_gbps {
                    Some(bw) if bw.is_finite() && bw > 0.0 => (1.0 + bw).log2() / 12.0,
                    _ => 0.0,
                };
                let uma_term = if self.unified_memory { 0.35 } else { 0.0 };
                bw_term + uma_term
            }
            ReplicaRole::Unified => {
                let tf_term = match self.fp16_tflops {
                    Some(tf) if tf.is_finite() && tf > 0.0 => (1.0 + tf).log2() / 20.0,
                    _ => 0.0,
                };
                let bw_term = match self.memory_bandwidth_gbps {
                    Some(bw) if bw.is_finite() && bw > 0.0 => (1.0 + bw).log2() / 24.0,
                    _ => 0.0,
                };
                tf_term + bw_term
            }
        }
    }
}

#[derive(Debug, Default)]
struct InnerState {
    replicas: HashMap<String, ReplicaEntry>,
    /// Prefix hash -> set of replica IDs currently holding that KV prefix.
    prefix_index: HashMap<String, HashSet<String>>,
}

impl InnerState {
    fn remove_replica_prefixes(&mut self, replica_id: &str, old_prefixes: &HashSet<String>) {
        for hash in old_prefixes {
            if let Some(holders) = self.prefix_index.get_mut(hash) {
                holders.remove(replica_id);
                if holders.is_empty() {
                    self.prefix_index.remove(hash);
                }
            }
        }
    }

    fn add_replica_prefixes(&mut self, replica_id: &str, prefixes: &[String]) -> HashSet<String> {
        let mut set = HashSet::with_capacity(prefixes.len());
        for hash in prefixes {
            if hash.is_empty() {
                continue;
            }
            set.insert(hash.clone());
            self.prefix_index
                .entry(hash.clone())
                .or_default()
                .insert(replica_id.to_string());
        }
        set
    }
}

/// Thread-safe distributed Radix/KV-aware router supporting EPD, PD, and
/// Unified replica pools.
pub struct DistributedRadixRouter {
    state: Mutex<InnerState>,
    weights: RadixScoringWeights,
    heartbeat_ttl_ms: u128,
}

impl Default for DistributedRadixRouter {
    fn default() -> Self {
        Self::new(RadixScoringWeights::default(), 30_000)
    }
}

impl DistributedRadixRouter {
    pub fn new(weights: RadixScoringWeights, heartbeat_ttl_ms: u128) -> Self {
        Self {
            state: Mutex::new(InnerState::default()),
            weights,
            heartbeat_ttl_ms: heartbeat_ttl_ms.max(1),
        }
    }

    pub fn register(&self, spec: RadixReplicaSpec) -> Result<(), String> {
        self.register_at(spec, now_ms())
    }

    pub fn register_at(&self, spec: RadixReplicaSpec, at_ms: u128) -> Result<(), String> {
        if spec.replica_id.trim().is_empty() {
            return Err("replica_id must not be empty".into());
        }
        if spec.url.trim().is_empty() {
            return Err("replica url must not be empty".into());
        }
        if spec.capacity == 0 {
            return Err("replica capacity must be positive".into());
        }
        let mut inner = self.state.lock().unwrap();
        if let Some(prev) = inner.replicas.remove(&spec.replica_id) {
            inner.remove_replica_prefixes(&prev.replica_id, &prev.prefixes);
        }
        let prefixes = inner.add_replica_prefixes(&spec.replica_id, &spec.prefixes);
        inner.replicas.insert(
            spec.replica_id.clone(),
            ReplicaEntry {
                replica_id: spec.replica_id,
                url: spec.url,
                role: spec.role,
                capacity: spec.capacity,
                inflight: 0,
                queue_depth: 0,
                kv_used_blocks: 0,
                kv_total_blocks: spec.kv_total_blocks,
                prefixes,
                healthy: true,
                draining: false,
                last_heartbeat_ms: at_ms,
                device_family: spec.device_family.map(|s| s.to_ascii_lowercase()),
                fp16_tflops: spec.fp16_tflops,
                memory_bandwidth_gbps: spec.memory_bandwidth_gbps,
                unified_memory: spec.unified_memory,
                host_id: spec.host_id,
                hetero_rank: spec.hetero_rank,
                link_rtt_ms: spec.link_rtt_ms,
                link_bw_mbps: spec.link_bw_mbps,
                kv_connector: spec.kv_connector.map(|s| s.to_ascii_lowercase()),
            },
        );
        Ok(())
    }

    pub fn heartbeat(&self, hb: ReplicaHeartbeat) -> bool {
        self.heartbeat_at(hb, now_ms())
    }

    pub fn heartbeat_at(&self, hb: ReplicaHeartbeat, at_ms: u128) -> bool {
        let mut inner = self.state.lock().unwrap();
        let old_prefixes = match inner.replicas.get(&hb.replica_id) {
            Some(entry) => hb.prefixes.as_ref().map(|_| entry.prefixes.clone()),
            None => return false,
        };
        if let (Some(old), Some(new_list)) = (old_prefixes, hb.prefixes.as_ref()) {
            inner.remove_replica_prefixes(&hb.replica_id, &old);
            let new_set = inner.add_replica_prefixes(&hb.replica_id, new_list);
            if let Some(entry) = inner.replicas.get_mut(&hb.replica_id) {
                entry.prefixes = new_set;
            }
        }
        if let Some(entry) = inner.replicas.get_mut(&hb.replica_id) {
            entry.inflight = hb.inflight;
            entry.queue_depth = hb.queue_depth;
            entry.kv_used_blocks = hb.kv_used_blocks;
            if let Some(total) = hb.kv_total_blocks {
                entry.kv_total_blocks = total;
            }
            if let Some(healthy) = hb.healthy {
                entry.healthy = healthy;
            }
            if let Some(rtt) = hb.link_rtt_ms {
                entry.link_rtt_ms = Some(rtt);
            }
            if let Some(bw) = hb.link_bw_mbps {
                entry.link_bw_mbps = Some(bw);
            }
            entry.last_heartbeat_ms = at_ms;
            return true;
        }
        false
    }

    /// Record additional prefix hashes cached on `replica_id` (for example after
    /// routing a request that populates KV blocks).
    pub fn record_prefix_hit(&self, replica_id: &str, prefix_hashes: &[String]) -> bool {
        let mut inner = self.state.lock().unwrap();
        if !inner.replicas.contains_key(replica_id) {
            return false;
        }
        for hash in prefix_hashes {
            if hash.is_empty() {
                continue;
            }
            inner
                .prefix_index
                .entry(hash.clone())
                .or_default()
                .insert(replica_id.to_string());
            if let Some(entry) = inner.replicas.get_mut(replica_id) {
                entry.prefixes.insert(hash.clone());
            }
        }
        true
    }

    pub fn drain(&self, replica_id: &str) -> bool {
        let mut inner = self.state.lock().unwrap();
        match inner.replicas.get_mut(replica_id) {
            Some(entry) => {
                entry.draining = true;
                true
            }
            None => false,
        }
    }

    pub fn activate(&self, replica_id: &str) -> bool {
        let mut inner = self.state.lock().unwrap();
        match inner.replicas.get_mut(replica_id) {
            Some(entry) => {
                entry.draining = false;
                entry.healthy = true;
                entry.last_heartbeat_ms = now_ms();
                true
            }
            None => false,
        }
    }

    pub fn deregister(&self, replica_id: &str) -> bool {
        let mut inner = self.state.lock().unwrap();
        if let Some(prev) = inner.replicas.remove(replica_id) {
            inner.remove_replica_prefixes(&prev.replica_id, &prev.prefixes);
            true
        } else {
            false
        }
    }

    /// Mark replicas whose heartbeats have expired as unhealthy. Returns the
    /// number of replicas newly marked unhealthy.
    pub fn reap_stale_at(&self, at_ms: u128) -> usize {
        let mut inner = self.state.lock().unwrap();
        let mut reaped = 0usize;
        for entry in inner.replicas.values_mut() {
            if entry.healthy && at_ms.saturating_sub(entry.last_heartbeat_ms) > self.heartbeat_ttl_ms {
                entry.healthy = false;
                reaped += 1;
            }
        }
        reaped
    }

    /// Score and pick the best routable replica for a specific `role`.
    ///
    /// `prefix_hashes` should be ordered from shortest to longest prefix block
    /// (for example `[h(p0), h(p0..p1), h(p0..p2)]`); deeper matches score
    /// higher.
    pub fn select_for_role(
        &self,
        role: ReplicaRole,
        prefix_hashes: &[String],
        use_prefix_affinity: bool,
    ) -> Option<SelectedReplica> {
        self.select_for_role_at(role, prefix_hashes, use_prefix_affinity, now_ms())
    }

    pub fn select_for_role_at(
        &self,
        role: ReplicaRole,
        prefix_hashes: &[String],
        use_prefix_affinity: bool,
        at_ms: u128,
    ) -> Option<SelectedReplica> {
        let inner = self.state.lock().unwrap();

        // Build per-replica longest prefix depth match using the inverted index.
        let mut matched_depth: HashMap<&str, usize> = HashMap::new();
        if use_prefix_affinity {
            for (depth_idx, hash) in prefix_hashes.iter().enumerate() {
                if let Some(holders) = inner.prefix_index.get(hash) {
                    for replica_id in holders {
                        let depth = depth_idx + 1;
                        let slot = matched_depth.entry(replica_id.as_str()).or_insert(0);
                        if depth > *slot {
                            *slot = depth;
                        }
                    }
                }
            }
        }

        let mut best: Option<SelectedReplica> = None;
        for entry in inner.replicas.values() {
            if entry.role != role || !entry.is_routable(at_ms, self.heartbeat_ttl_ms) {
                continue;
            }
            let prefix_depth = if use_prefix_affinity {
                matched_depth.get(entry.replica_id.as_str()).copied().unwrap_or(0)
            } else {
                0
            };
            let kv_occ = entry.kv_occupancy();
            let kv_free = 1.0 - kv_occ;
            let cap = entry.capacity.max(1) as f64;
            let queue_ratio = entry.queue_depth as f64 / cap;
            let inflight_ratio = entry.inflight as f64 / cap;

            let effective_prefix_weight = if entry.is_wan_link() {
                self.weights.prefix_match_weight * self.weights.wan_cache_locality_boost.max(1.0)
            } else {
                self.weights.prefix_match_weight
            };
            let hw_bonus =
                entry.hardware_affinity_score(role) * self.weights.hardware_affinity_weight;

            let score = (prefix_depth as f64) * effective_prefix_weight
                + kv_free * self.weights.kv_free_weight
                + hw_bonus
                - queue_ratio * self.weights.queue_penalty_weight
                - inflight_ratio * self.weights.inflight_penalty_weight;

            let candidate = SelectedReplica {
                replica_id: entry.replica_id.clone(),
                url: entry.url.clone(),
                role: entry.role,
                matched_prefix_depth: prefix_depth,
                kv_occupancy: kv_occ,
                queue_depth: entry.queue_depth,
                score,
                device_family: entry.device_family.clone(),
                hetero_rank: entry.hetero_rank,
            };

            let replace = match &best {
                None => true,
                Some(current) => {
                    candidate.score > current.score
                        || ((candidate.score - current.score).abs() < 1e-12
                            && candidate.replica_id < current.replica_id)
                }
            };
            if replace {
                best = Some(candidate);
            }
        }
        best
    }

    /// Plan an EPD, PD, or Unified route for a request.
    ///
    /// * If dedicated `Prefill` and `Decode` pools are healthy, plans PD (and
    ///   attaches a dedicated `Encoder` when `has_multimodal` is true and an
    ///   `Encoder` replica is healthy, yielding EPD).
    /// * Otherwise falls back to the `Unified` replica pool using full
    ///   prefix-hash affinity + KV occupancy + queue-depth scoring.
    pub fn plan_route(
        &self,
        prefix_hashes: &[String],
        has_multimodal: bool,
    ) -> Result<RoutePlan, String> {
        self.plan_route_at(prefix_hashes, has_multimodal, now_ms())
    }

    pub fn plan_route_at(
        &self,
        prefix_hashes: &[String],
        has_multimodal: bool,
        at_ms: u128,
    ) -> Result<RoutePlan, String> {
        let prefill = self.select_for_role_at(ReplicaRole::Prefill, prefix_hashes, true, at_ms);
        let decode = self.select_for_role_at(ReplicaRole::Decode, prefix_hashes, false, at_ms);

        if let (Some(prefill), Some(decode)) = (prefill, decode) {
            let encoder = if has_multimodal {
                self.select_for_role_at(ReplicaRole::Encoder, &[], false, at_ms)
            } else {
                None
            };
            let kv_transfer = self.recommend_kv_transfer(&prefill.replica_id, &decode.replica_id);
            let mode = if encoder.is_some() { "epd" } else { "pd" };
            return Ok(RoutePlan {
                mode: mode.to_string(),
                encoder,
                prefill: Some(prefill),
                decode,
                kv_transfer,
            });
        }

        if let Some(unified) =
            self.select_for_role_at(ReplicaRole::Unified, prefix_hashes, true, at_ms)
        {
            return Ok(RoutePlan {
                mode: "unified".to_string(),
                encoder: None,
                prefill: None,
                decode: unified,
                kv_transfer: None,
            });
        }

        Err("no healthy routable replica available for requested topology".into())
    }

    fn recommend_kv_transfer(
        &self,
        prefill_id: &str,
        decode_id: &str,
    ) -> Option<KvTransferRecommendation> {
        let inner = self.state.lock().unwrap();
        let pf = inner.replicas.get(prefill_id)?;
        let dc = inner.replicas.get(decode_id)?;

        let pf_dev = pf.device_family.as_deref().unwrap_or("");
        let dc_dev = dc.device_family.as_deref().unwrap_or("");
        let cross_vendor = !pf_dev.is_empty() && !dc_dev.is_empty() && pf_dev != dc_dev;

        let same_host = matches!(
            (pf.host_id.as_deref(), dc.host_id.as_deref()),
            (Some(a), Some(b)) if !a.is_empty() && a == b
        );
        let wan_link = pf.is_wan_link() || dc.is_wan_link();
        let link_bw = match (pf.link_bw_mbps, dc.link_bw_mbps) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let codec = if same_host && !cross_vendor {
            "off"
        } else {
            recommend_codec_from_bw(link_bw)
        };

        let explicit_shared = match (pf.kv_connector.as_deref(), dc.kv_connector.as_deref()) {
            (Some(a), Some(b)) if !a.is_empty() && a == b => Some(a.to_string()),
            _ => None,
        };

        let connector = if let Some(shared) = explicit_shared {
            shared
        } else if same_host
            && !cross_vendor
            && matches!(pf_dev, "cuda" | "metax" | "rocm" | "dcu")
        {
            "cuda_ipc".to_string()
        } else if cross_vendor
            || pf.hetero_rank.is_some()
            || dc.hetero_rank.is_some()
            || pf.kv_connector.as_deref() == Some("hetero")
            || dc.kv_connector.as_deref() == Some("hetero")
        {
            "hetero".to_string()
        } else if same_host {
            "shm".to_string()
        } else {
            "tcp".to_string()
        };

        Some(KvTransferRecommendation {
            connector,
            codec: codec.to_string(),
            cross_vendor,
            wan_link,
            prefill_rank: pf.hetero_rank,
            decode_rank: dc.hetero_rank,
        })
    }

    /// Return a deterministic JSON snapshot of all replicas and prefix index size.
    pub fn snapshot(&self) -> Value {
        self.snapshot_at(now_ms())
    }

    pub fn snapshot_at(&self, at_ms: u128) -> Value {
        let inner = self.state.lock().unwrap();
        let mut ids: Vec<&String> = inner.replicas.keys().collect();
        ids.sort();
        let replicas: Vec<Value> = ids
            .into_iter()
            .filter_map(|id| inner.replicas.get(id))
            .map(|r| {
                json!({
                    "replica_id": r.replica_id,
                    "url": r.url,
                    "role": r.role.as_str(),
                    "capacity": r.capacity,
                    "inflight": r.inflight,
                    "queue_depth": r.queue_depth,
                    "kv_used_blocks": r.kv_used_blocks,
                    "kv_total_blocks": r.kv_total_blocks,
                    "kv_occupancy": r.kv_occupancy(),
                    "prefix_count": r.prefixes.len(),
                    "healthy": r.healthy,
                    "draining": r.draining,
                    "routable": r.is_routable(at_ms, self.heartbeat_ttl_ms),
                    "device_family": r.device_family,
                    "fp16_tflops": r.fp16_tflops,
                    "memory_bandwidth_gbps": r.memory_bandwidth_gbps,
                    "unified_memory": r.unified_memory,
                    "hetero_rank": r.hetero_rank,
                    "link_rtt_ms": r.link_rtt_ms,
                    "link_bw_mbps": r.link_bw_mbps,
                    "kv_connector": r.kv_connector,
                })
            })
            .collect();
        json!({
            "replica_count": replicas.len(),
            "indexed_prefixes": inner.prefix_index.len(),
            "replicas": replicas,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_deeper_prefix_affinity_over_slightly_lower_load() {
        let router = DistributedRadixRouter::new(RadixScoringWeights::default(), 10_000);
        router
            .register_at(
                RadixReplicaSpec {
                    replica_id: "u1".into(),
                    url: "http://u1:8000".into(),
                    role: ReplicaRole::Unified,
                    capacity: 16,
                    kv_total_blocks: 100,
                    prefixes: vec!["h1".into()],
                    ..Default::default()
                },
                1000,
            )
            .unwrap();
        router
            .register_at(
                RadixReplicaSpec {
                    replica_id: "u2".into(),
                    url: "http://u2:8000".into(),
                    role: ReplicaRole::Unified,
                    capacity: 16,
                    kv_total_blocks: 100,
                    prefixes: vec!["h1".into(), "h2".into()],
                    ..Default::default()
                },
                1000,
            )
            .unwrap();
        router.heartbeat_at(
            ReplicaHeartbeat {
                replica_id: "u2".into(),
                inflight: 2,
                queue_depth: 1,
                kv_used_blocks: 20,
                ..Default::default()
            },
            1000,
        );

        let plan = router
            .plan_route_at(&["h1".into(), "h2".into()], false, 1500)
            .unwrap();
        assert_eq!(plan.mode, "unified");
        assert_eq!(plan.decode.replica_id, "u2");
        assert_eq!(plan.decode.matched_prefix_depth, 2);
        assert!(plan.kv_transfer.is_none());
    }

    #[test]
    fn plans_epd_and_pd_routes_and_respects_drain_and_stale_heartbeats() {
        let router = DistributedRadixRouter::new(RadixScoringWeights::default(), 5_000);
        for (id, role, prefixes) in [
            ("enc-1", ReplicaRole::Encoder, vec![]),
            ("pref-1", ReplicaRole::Prefill, vec!["p-sys".into()]),
            ("pref-2", ReplicaRole::Prefill, vec![]),
            ("dec-1", ReplicaRole::Decode, vec![]),
            ("dec-2", ReplicaRole::Decode, vec![]),
        ] {
            router
                .register_at(
                    RadixReplicaSpec {
                        replica_id: id.into(),
                        url: format!("http://{id}:8000"),
                        role,
                        capacity: 16,
                        kv_total_blocks: 100,
                        prefixes,
                        ..Default::default()
                    },
                    1000,
                )
                .unwrap();
        }
        // Make dec-1 heavily loaded so dec-2 wins decode selection.
        router.heartbeat_at(
            ReplicaHeartbeat {
                replica_id: "dec-1".into(),
                inflight: 12,
                queue_depth: 8,
                kv_used_blocks: 90,
                ..Default::default()
            },
            1000,
        );

        let epd = router
            .plan_route_at(&["p-sys".into()], true, 2000)
            .unwrap();
        assert_eq!(epd.mode, "epd");
        assert_eq!(epd.encoder.unwrap().replica_id, "enc-1");
        assert_eq!(epd.prefill.unwrap().replica_id, "pref-1");
        assert_eq!(epd.decode.replica_id, "dec-2");

        // Text-only request uses PD (no encoder hop).
        let pd = router
            .plan_route_at(&["p-sys".into()], false, 2000)
            .unwrap();
        assert_eq!(pd.mode, "pd");
        assert!(pd.encoder.is_none());

        // Draining pref-1 routes prefill to pref-2.
        assert!(router.drain("pref-1"));
        let pd2 = router
            .plan_route_at(&["p-sys".into()], false, 2000)
            .unwrap();
        assert_eq!(pd2.prefill.unwrap().replica_id, "pref-2");

        // After heartbeat TTL expires, reap_stale_at marks all replicas unhealthy.
        assert_eq!(router.reap_stale_at(10_000), 5);
        assert!(router.plan_route_at(&["p-sys".into()], false, 10_000).is_err());
    }

    #[test]
    fn scores_hetero_pd_hardware_affinity_and_recommends_layer0_codec() {
        let router = DistributedRadixRouter::new(RadixScoringWeights::default(), 30_000);
        // Two prefill replicas: high-TFLOPS MetaX C550 vs lower-TFLOPS edge GPU.
        router
            .register_at(
                RadixReplicaSpec {
                    replica_id: "pf-c550".into(),
                    url: "http://c550:8001".into(),
                    role: ReplicaRole::Prefill,
                    capacity: 32,
                    kv_total_blocks: 2048,
                    device_family: Some("metax".into()),
                    fp16_tflops: Some(240.0),
                    memory_bandwidth_gbps: Some(1600.0),
                    host_id: Some("xili-metax".into()),
                    hetero_rank: Some(2),
                    link_rtt_ms: Some(85.0),
                    link_bw_mbps: Some(120.0),
                    ..Default::default()
                },
                1000,
            )
            .unwrap();
        router
            .register_at(
                RadixReplicaSpec {
                    replica_id: "pf-t4".into(),
                    url: "http://t4:8001".into(),
                    role: ReplicaRole::Prefill,
                    capacity: 32,
                    kv_total_blocks: 2048,
                    device_family: Some("cuda".into()),
                    fp16_tflops: Some(65.0),
                    memory_bandwidth_gbps: Some(300.0),
                    host_id: Some("edge-cuda".into()),
                    hetero_rank: Some(0),
                    link_rtt_ms: Some(85.0),
                    link_bw_mbps: Some(120.0),
                    ..Default::default()
                },
                1000,
            )
            .unwrap();
        // Two decode replicas: Apple M6 UMA vs lower-BW discrete card.
        router
            .register_at(
                RadixReplicaSpec {
                    replica_id: "dec-m6-uma".into(),
                    url: "http://hb05:8002".into(),
                    role: ReplicaRole::Decode,
                    capacity: 32,
                    kv_total_blocks: 4096,
                    device_family: Some("mps".into()),
                    fp16_tflops: Some(72.0),
                    memory_bandwidth_gbps: Some(680.0),
                    unified_memory: true,
                    host_id: Some("hb05".into()),
                    hetero_rank: Some(1),
                    link_rtt_ms: Some(85.0),
                    link_bw_mbps: Some(120.0),
                    ..Default::default()
                },
                1000,
            )
            .unwrap();
        router
            .register_at(
                RadixReplicaSpec {
                    replica_id: "dec-lowbw".into(),
                    url: "http://lowbw:8002".into(),
                    role: ReplicaRole::Decode,
                    capacity: 32,
                    kv_total_blocks: 4096,
                    device_family: Some("cuda".into()),
                    fp16_tflops: Some(65.0),
                    memory_bandwidth_gbps: Some(300.0),
                    unified_memory: false,
                    host_id: Some("lowbw".into()),
                    hetero_rank: Some(3),
                    link_rtt_ms: Some(85.0),
                    link_bw_mbps: Some(120.0),
                    ..Default::default()
                },
                1000,
            )
            .unwrap();

        let plan = router.plan_route_at(&[], false, 1500).unwrap();
        assert_eq!(plan.mode, "pd");
        assert_eq!(plan.prefill.as_ref().unwrap().replica_id, "pf-c550");
        assert_eq!(plan.decode.replica_id, "dec-m6-uma");
        let kv = plan.kv_transfer.expect("PD plan must include kv_transfer");
        assert_eq!(kv.connector, "hetero");
        assert_eq!(kv.codec, "int8");
        assert!(kv.cross_vendor);
        assert!(kv.wan_link);
        assert_eq!(kv.prefill_rank, Some(2));
        assert_eq!(kv.decode_rank, Some(1));
    }

    #[test]
    fn wan_link_boosts_prefix_cache_locality_and_same_host_prefers_cuda_ipc() {
        let router = DistributedRadixRouter::new(RadixScoringWeights::default(), 30_000);
        // WAN unified pool: warm replica has heavy queue depth, but WAN cache locality
        // boost still prefers hitting its cached prefix over cold remote prefill.
        router
            .register_at(
                RadixReplicaSpec {
                    replica_id: "wan-warm".into(),
                    url: "http://wan-warm:8000".into(),
                    role: ReplicaRole::Unified,
                    capacity: 16,
                    kv_total_blocks: 100,
                    prefixes: vec!["sys-a".into()],
                    device_family: Some("mps".into()),
                    link_rtt_ms: Some(90.0),
                    link_bw_mbps: Some(100.0),
                    ..Default::default()
                },
                1000,
            )
            .unwrap();
        router
            .register_at(
                RadixReplicaSpec {
                    replica_id: "wan-cold".into(),
                    url: "http://wan-cold:8000".into(),
                    role: ReplicaRole::Unified,
                    capacity: 16,
                    kv_total_blocks: 100,
                    device_family: Some("cuda".into()),
                    link_rtt_ms: Some(90.0),
                    link_bw_mbps: Some(100.0),
                    ..Default::default()
                },
                1000,
            )
            .unwrap();
        router.heartbeat_at(
            ReplicaHeartbeat {
                replica_id: "wan-warm".into(),
                inflight: 12,
                queue_depth: 16,
                kv_used_blocks: 70,
                ..Default::default()
            },
            1000,
        );
        let wan_plan = router
            .plan_route_at(&["sys-a".into()], false, 1500)
            .unwrap();
        assert_eq!(wan_plan.decode.replica_id, "wan-warm");

        // Same-host CUDA PD recommends zero-copy cuda_ipc + off codec.
        let local_router = DistributedRadixRouter::new(RadixScoringWeights::default(), 30_000);
        for (id, role) in [("pf-local", ReplicaRole::Prefill), ("dc-local", ReplicaRole::Decode)] {
            local_router
                .register_at(
                    RadixReplicaSpec {
                        replica_id: id.into(),
                        url: format!("http://127.0.0.1:800{role:?}"),
                        role,
                        device_family: Some("cuda".into()),
                        host_id: Some("node-0".into()),
                        link_rtt_ms: Some(0.05),
                        link_bw_mbps: Some(200_000.0),
                        ..Default::default()
                    },
                    1000,
                )
                .unwrap();
        }
        let local_plan = local_router.plan_route_at(&[], false, 1500).unwrap();
        let kv = local_plan.kv_transfer.unwrap();
        assert_eq!(kv.connector, "cuda_ipc");
        assert_eq!(kv.codec, "off");
        assert!(!kv.cross_vendor);
        assert!(!kv.wan_link);
    }
}
