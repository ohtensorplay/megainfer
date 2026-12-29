//! Shared worker-pool selection, cooldown tracking, and admin pause gate.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Standard HTTP hop-by-hop headers stripped when forwarding responses across
/// gateway and worker hops.
pub const HOP_BY_HOP_HEADERS: &[&str] = &[
    "connection",
    "content-length",
    "transfer-encoding",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "upgrade",
];

fn now_ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}

fn rand_index() -> usize {
    static SEED: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    let x = SEED.fetch_add(1, Ordering::Relaxed);
    let mut x = x ^ (x << 13);
    x ^= x >> 7;
    x ^= x << 17;
    x as usize
}

/// Worker selection strategy for stateless horizontal replica routing.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingPolicy {
    #[default]
    RoundRobin,
    LeastRequest,
    Random,
}

impl RoutingPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            RoutingPolicy::RoundRobin => "round_robin",
            RoutingPolicy::LeastRequest => "least_request",
            RoutingPolicy::Random => "random",
        }
    }
}

/// Static endpoint descriptor for one worker in a pool.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WorkerEndpoint {
    pub url: String,
    pub name: String,
}

/// Per-worker runtime routing counters and circuit-breaker cooldown state.
#[derive(Debug, Clone, Default, Serialize)]
pub struct WorkerPoolStats {
    pub inflight: i64,
    pub requests: i64,
    pub failures: i64,
    pub consecutive_failures: i64,
    pub disabled_until_ns: Option<u128>,
}

/// Thread-safe worker pool supporting round-robin, least-request, and random
/// selection with consecutive-failure cooldown circuit breaking.
pub struct WorkerPool {
    workers: Vec<WorkerEndpoint>,
    policy: RoutingPolicy,
    failure_threshold: i64,
    cooldown_s: f64,
    stats: Mutex<HashMap<String, WorkerPoolStats>>,
    next: AtomicUsize,
}

impl WorkerPool {
    pub fn new(
        workers: Vec<WorkerEndpoint>,
        policy: RoutingPolicy,
        failure_threshold: i64,
        cooldown_s: f64,
    ) -> Self {
        let mut stats = HashMap::new();
        for worker in &workers {
            stats.insert(worker.name.clone(), WorkerPoolStats::default());
        }
        Self {
            workers,
            policy,
            failure_threshold,
            cooldown_s,
            stats: Mutex::new(stats),
            next: AtomicUsize::new(0),
        }
    }

    pub fn workers(&self) -> &[WorkerEndpoint] {
        &self.workers
    }

    pub fn policy(&self) -> RoutingPolicy {
        self.policy
    }

    pub fn enabled_indices(&self) -> Vec<usize> {
        let now = now_ns();
        let stats = self.stats.lock().unwrap();
        (0..self.workers.len())
            .filter(|index| {
                stats
                    .get(&self.workers[*index].name)
                    .is_none_or(|stat| stat.disabled_until_ns.is_none_or(|until| until <= now))
            })
            .collect()
    }

    pub fn mark_start(&self, index: usize) {
        let name = &self.workers[index].name;
        let mut stats = self.stats.lock().unwrap();
        if let Some(stat) = stats.get_mut(name) {
            stat.inflight += 1;
            stat.requests += 1;
        }
    }

    pub fn mark_failure(&self, index: usize) {
        let name = &self.workers[index].name;
        let mut stats = self.stats.lock().unwrap();
        if let Some(stat) = stats.get_mut(name) {
            stat.failures += 1;
            stat.consecutive_failures += 1;
            stat.inflight = (stat.inflight - 1).max(0);
            if stat.consecutive_failures >= self.failure_threshold {
                stat.disabled_until_ns = Some(now_ns() + (self.cooldown_s * 1e9) as u128);
            }
        }
    }

    pub fn mark_success(&self, index: usize) {
        let name = &self.workers[index].name;
        let mut stats = self.stats.lock().unwrap();
        if let Some(stat) = stats.get_mut(name) {
            stat.consecutive_failures = 0;
            stat.inflight = (stat.inflight - 1).max(0);
        }
    }

    pub fn select(&self) -> Result<usize, String> {
        let enabled = self.enabled_indices();
        if enabled.is_empty() {
            return Err("no healthy replica is available".into());
        }
        match self.policy {
            RoutingPolicy::RoundRobin => {
                Ok(enabled[self.next.fetch_add(1, Ordering::Relaxed) % enabled.len()])
            }
            RoutingPolicy::LeastRequest => {
                let stats = self.stats.lock().unwrap();
                Ok(*enabled
                    .iter()
                    .min_by_key(|index| {
                        stats
                            .get(&self.workers[**index].name)
                            .map(|stat| stat.inflight)
                            .unwrap_or(0)
                    })
                    .unwrap())
            }
            RoutingPolicy::Random => Ok(enabled[rand_index() % enabled.len()]),
        }
    }

    pub fn snapshot(&self) -> Value {
        let stats = self.stats.lock().unwrap();
        json!({
            "policy": self.policy.as_str(),
            "workers": self.workers.iter().map(|worker| {
                let stat = stats.get(&worker.name).cloned().unwrap_or_default();
                json!({
                    "name": worker.name,
                    "url": worker.url,
                    "inflight": stat.inflight,
                    "requests": stat.requests,
                    "failures": stat.failures,
                    "consecutive_failures": stat.consecutive_failures,
                    "disabled_until_ns": stat.disabled_until_ns,
                })
            }).collect::<Vec<_>>(),
        })
    }
}

/// Serializable state of an [`AdminGate`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct AdminSnapshot {
    pub paused: bool,
    pub reason: String,
    pub pause_count: u64,
    pub paused_at_ns: Option<u128>,
    pub resumed_at_ns: Option<u128>,
}

/// Thread-safe pause/resume admission fence shared across HTTP gateways.
#[derive(Clone, Default)]
pub struct AdminGate {
    state: Arc<Mutex<AdminSnapshot>>,
}

impl AdminGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_paused(&self) -> bool {
        self.state.lock().unwrap().paused
    }

    pub fn pause(&self, reason: &str) -> Value {
        let mut state = self.state.lock().unwrap();
        state.paused = true;
        state.reason = reason.to_string();
        state.pause_count += 1;
        state.paused_at_ns = Some(now_ns());
        tracing::warn!(reason = %reason, "admin_paused");
        serde_json::to_value(&*state).unwrap_or(Value::Null)
    }

    pub fn resume(&self) -> Value {
        let mut state = self.state.lock().unwrap();
        state.paused = false;
        state.reason.clear();
        state.resumed_at_ns = Some(now_ns());
        tracing::info!("admin_resumed");
        serde_json::to_value(&*state).unwrap_or(Value::Null)
    }

    pub fn snapshot(&self) -> Value {
        serde_json::to_value(&*self.state.lock().unwrap()).unwrap_or(Value::Null)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_pool_circuit_breaker_and_policies() {
        let pool = WorkerPool::new(
            vec![
                WorkerEndpoint { url: "http://a.example".into(), name: "a".into() },
                WorkerEndpoint { url: "http://b.example".into(), name: "b".into() },
            ],
            RoutingPolicy::LeastRequest,
            2,
            0.001,
        );
        pool.mark_start(0);
        assert_eq!(pool.select().unwrap(), 1);
        pool.mark_failure(0);
        pool.mark_failure(0);
        assert!(!pool.enabled_indices().contains(&0));
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(pool.enabled_indices().contains(&0));
    }

    #[test]
    fn admin_gate_pause_and_resume() {
        let gate = AdminGate::new();
        assert!(!gate.is_paused());
        let paused = gate.pause("maintenance");
        assert_eq!(paused["paused"], true);
        assert_eq!(paused["pause_count"], 1);
        let resumed = gate.resume();
        assert_eq!(resumed["paused"], false);
        assert_eq!(resumed["reason"], "");
    }
}
