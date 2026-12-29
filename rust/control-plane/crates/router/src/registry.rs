//! Monotonic model-version registry (STAGED -> COMMITTED -> RETIRED / ABORTED).

use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionState {
    Staged,
    Committed,
    Retired,
    Aborted,
}

impl VersionState {
    pub fn as_str(self) -> &'static str {
        match self {
            VersionState::Staged => "staged",
            VersionState::Committed => "committed",
            VersionState::Retired => "retired",
            VersionState::Aborted => "aborted",
        }
    }
}

#[derive(Debug, Clone)]
pub struct VersionEntry {
    pub version: u64,
    pub digest: String,
    pub workers: Vec<String>,
    pub state: VersionState,
    pub published_at_ms: u128,
}

#[derive(Debug, Clone)]
struct ModelState {
    versions: BTreeMap<u64, VersionEntry>,
    active: Option<u64>,
    highest_seen: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegistryError {
    StaleVersion { got: u64, highest: u64 },
    DuplicateVersion(u64),
    BadDigest,
    NoWorkers,
    UnknownModel,
    UnknownVersion(u64),
    NotStaged(u64),
}

impl std::fmt::Display for RegistryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RegistryError::StaleVersion { got, highest } => {
                write!(f, "version {got} is stale (highest seen is {highest})")
            }
            RegistryError::DuplicateVersion(v) => write!(f, "version {v} already published"),
            RegistryError::BadDigest => write!(f, "digest must be 64 lowercase hex chars (SHA-256)"),
            RegistryError::NoWorkers => write!(f, "a version needs at least one worker"),
            RegistryError::UnknownModel => write!(f, "unknown model"),
            RegistryError::UnknownVersion(v) => write!(f, "unknown version {v}"),
            RegistryError::NotStaged(v) => write!(f, "version {v} is not staged"),
        }
    }
}

impl std::error::Error for RegistryError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitResult {
    pub committed: u64,
    pub retired: Option<u64>,
}

#[derive(Debug, Default)]
pub struct ModelRegistry {
    models: Mutex<HashMap<String, ModelState>>,
}

fn valid_digest(digest: &str) -> bool {
    digest.len() == 64 && digest.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn publish(
        &self,
        model: &str,
        version: u64,
        digest: &str,
        workers: Vec<String>,
    ) -> Result<(), RegistryError> {
        if !valid_digest(digest) {
            return Err(RegistryError::BadDigest);
        }
        if workers.is_empty() {
            return Err(RegistryError::NoWorkers);
        }
        let mut models = self.models.lock().unwrap();
        let state = models.entry(model.to_string()).or_insert_with(|| ModelState {
            versions: BTreeMap::new(),
            active: None,
            highest_seen: 0,
        });
        if version < state.highest_seen {
            return Err(RegistryError::StaleVersion {
                got: version,
                highest: state.highest_seen,
            });
        }
        if state.versions.contains_key(&version) {
            return Err(RegistryError::DuplicateVersion(version));
        }
        state.versions.insert(
            version,
            VersionEntry {
                version,
                digest: digest.to_string(),
                workers,
                state: VersionState::Staged,
                published_at_ms: now_ms(),
            },
        );
        state.highest_seen = version;
        Ok(())
    }

    pub fn commit(&self, model: &str, version: u64) -> Result<CommitResult, RegistryError> {
        let mut models = self.models.lock().unwrap();
        let state = models.get_mut(model).ok_or(RegistryError::UnknownModel)?;
        let target_state = state
            .versions
            .get(&version)
            .ok_or(RegistryError::UnknownVersion(version))?
            .state;
        if target_state != VersionState::Staged {
            return Err(RegistryError::NotStaged(version));
        }
        let retired = state.active.replace(version);
        if let Some(old) = retired {
            if let Some(old_entry) = state.versions.get_mut(&old) {
                old_entry.state = VersionState::Retired;
            }
        }
        if let Some(entry) = state.versions.get_mut(&version) {
            entry.state = VersionState::Committed;
        }
        Ok(CommitResult {
            committed: version,
            retired,
        })
    }

    pub fn abort(&self, model: &str, version: u64) -> Result<(), RegistryError> {
        let mut models = self.models.lock().unwrap();
        let state = models.get_mut(model).ok_or(RegistryError::UnknownModel)?;
        let entry = state
            .versions
            .get_mut(&version)
            .ok_or(RegistryError::UnknownVersion(version))?;
        if entry.state != VersionState::Staged {
            return Err(RegistryError::NotStaged(version));
        }
        entry.state = VersionState::Aborted;
        Ok(())
    }

    pub fn active_version(&self, model: &str) -> Option<u64> {
        self.models
            .lock()
            .unwrap()
            .get(model)
            .and_then(|s| s.active)
    }

    pub fn active_workers(&self, model: &str) -> Option<Vec<String>> {
        let models = self.models.lock().unwrap();
        let state = models.get(model)?;
        let active = state.active?;
        state.versions.get(&active).map(|e| e.workers.clone())
    }

    pub fn snapshot(&self, model: &str) -> Option<Value> {
        let models = self.models.lock().unwrap();
        let state = models.get(model)?;
        let versions = state
            .versions
            .values()
            .map(|e| {
                json!({
                    "version": e.version,
                    "digest": e.digest,
                    "workers": e.workers,
                    "state": e.state.as_str(),
                    "published_at_ms": e.published_at_ms,
                })
            })
            .collect::<Vec<_>>();
        Some(json!({
            "model": model,
            "active": state.active,
            "highest_seen": state.highest_seen,
            "versions": versions,
        }))
    }

    pub fn list(&self) -> Value {
        let models = self.models.lock().unwrap();
        let mut names: Vec<_> = models.keys().cloned().collect();
        names.sort();
        let snapshots = names
            .iter()
            .filter_map(|name| {
                let state = models.get(name)?;
                let versions = state
                    .versions
                    .values()
                    .map(|e| {
                        json!({
                            "version": e.version,
                            "digest": e.digest,
                            "workers": e.workers,
                            "state": e.state.as_str(),
                            "published_at_ms": e.published_at_ms,
                        })
                    })
                    .collect::<Vec<_>>();
                Some(json!({
                    "model": name,
                    "active": state.active,
                    "highest_seen": state.highest_seen,
                    "versions": versions,
                }))
            })
            .collect::<Vec<_>>();
        Value::Array(snapshots)
    }

    pub fn gc(&self, model: &str, keep: usize) -> usize {
        let mut models = self.models.lock().unwrap();
        let Some(state) = models.get_mut(model) else {
            return 0;
        };
        let terminal: Vec<u64> = state
            .versions
            .values()
            .filter(|e| matches!(e.state, VersionState::Retired | VersionState::Aborted))
            .map(|e| e.version)
            .collect();
        if terminal.len() <= keep {
            return 0;
        }
        let drop_count = terminal.len() - keep;
        let to_drop: Vec<u64> = terminal.into_iter().take(drop_count).collect();
        for v in to_drop {
            state.versions.remove(&v);
        }
        drop_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(n: u8) -> String {
        format!("{:02x}", n).repeat(32)
    }

    #[test]
    fn lifecycle_publish_commit_abort_gc() {
        let reg = ModelRegistry::new();
        reg.publish("p", 1, &digest(1), vec!["w1".into()]).unwrap();
        assert_eq!(reg.commit("p", 1).unwrap(), CommitResult { committed: 1, retired: None });
        reg.publish("p", 2, &digest(2), vec!["w2".into()]).unwrap();
        assert_eq!(reg.abort("p", 2), Ok(()));
        reg.publish("p", 3, &digest(3), vec!["w3".into()]).unwrap();
        assert_eq!(reg.commit("p", 3).unwrap(), CommitResult { committed: 3, retired: Some(1) });
        assert_eq!(reg.active_workers("p").unwrap(), vec!["w3"]);
        assert_eq!(reg.gc("p", 1), 1);
    }
}
