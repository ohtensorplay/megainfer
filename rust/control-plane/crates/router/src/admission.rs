//! Admission control, staleness budgeting, rate limiting, pacing, token-slot
//! backpressure, and per-token policy version ledgers.

use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StalenessBudget {
    pub max_staleness: u64,
    pub consumer_batch_size: u32,
    pub concurrency: u32,
}

impl StalenessBudget {
    /// `capacity = min(concurrency, (max_staleness + current_version + 1) * consumer_bs - (accepted + running))`.
    pub fn capacity(&self, current_version: u64, accepted: u64, running: u64) -> u32 {
        let upper = self
            .max_staleness
            .saturating_add(current_version)
            .saturating_add(1)
            .saturating_mul(self.consumer_batch_size as u64);
        let remaining = upper.saturating_sub(accepted.saturating_add(running));
        remaining.min(self.concurrency as u64) as u32
    }

    /// Re-base admitted work after a checkpoint restore so the next admission
    /// window stays bounded instead of bursting.
    pub fn rebase_after_recovery(&self, recovered_version: u64) -> u64 {
        recovered_version.saturating_mul(self.consumer_batch_size as u64)
    }

    /// Returns true if `current_version - token_version > max_staleness`.
    pub fn is_stale(&self, current_version: u64, token_version: u64) -> bool {
        current_version.saturating_sub(token_version) > self.max_staleness
    }
}

/// Non-blocking token-bucket rate limiter shaping requests per second.
#[derive(Debug, Clone)]
pub struct TokenBucketRateLimiter {
    rate_per_sec: f64,
    burst: u64,
    tokens: f64,
    last_ms: u128,
}

impl TokenBucketRateLimiter {
    pub fn new(rate_per_sec: f64, burst: u64) -> Self {
        assert!(rate_per_sec.is_finite() && rate_per_sec > 0.0, "rate must be positive");
        assert!(burst >= 1, "burst must be positive");
        Self {
            rate_per_sec,
            burst,
            tokens: burst as f64,
            last_ms: now_ms(),
        }
    }

    fn refill(&mut self, at_ms: u128) {
        let elapsed_ms = at_ms.saturating_sub(self.last_ms);
        self.tokens = (self.tokens + elapsed_ms as f64 * self.rate_per_sec / 1000.0)
            .min(self.burst as f64);
        self.last_ms = at_ms;
    }

    pub fn try_acquire(&mut self, count: u64) -> bool {
        self.try_acquire_at(count, now_ms())
    }

    pub fn try_acquire_at(&mut self, count: u64, at_ms: u128) -> bool {
        self.refill(at_ms);
        if self.tokens >= count as f64 {
            self.tokens -= count as f64;
            true
        } else {
            false
        }
    }

    pub fn available(&mut self) -> f64 {
        self.refill(now_ms());
        self.tokens
    }

    pub fn retry_after_ms(&mut self, count: u64) -> u64 {
        self.retry_after_ms_at(count, now_ms())
    }

    pub fn retry_after_ms_at(&mut self, count: u64, at_ms: u128) -> u64 {
        self.refill(at_ms);
        if self.tokens >= count as f64 {
            return 0;
        }
        let missing = count as f64 - self.tokens;
        (missing * 1000.0 / self.rate_per_sec).ceil().max(0.0) as u64
    }
}

/// Batched paced wake-up for a waiter queue to prevent burst stampedes.
#[derive(Debug, Clone)]
pub struct AsyncPacer {
    rate_per_sec: f64,
    batch_size: u32,
    credits: f64,
    last_ms: u128,
}

impl AsyncPacer {
    pub fn new(rate_per_sec: f64, batch_size: u32) -> Self {
        assert!(rate_per_sec.is_finite() && rate_per_sec > 0.0, "rate must be positive");
        assert!(batch_size >= 1, "batch size must be positive");
        Self {
            rate_per_sec,
            batch_size,
            credits: 0.0,
            last_ms: now_ms(),
        }
    }

    fn refill(&mut self, at_ms: u128) {
        let elapsed = at_ms.saturating_sub(self.last_ms);
        self.credits = (self.credits + elapsed as f64 * self.rate_per_sec / 1000.0)
            .min(self.batch_size as f64);
        self.last_ms = at_ms;
    }

    pub fn wake(&mut self, waiting: u32) -> u32 {
        self.wake_at(waiting, now_ms())
    }

    pub fn wake_at(&mut self, waiting: u32, at_ms: u128) -> u32 {
        self.refill(at_ms);
        if waiting == 0 {
            return 0;
        }
        let granted = (self.credits.floor() as u32).min(waiting).min(self.batch_size);
        self.credits -= granted as f64;
        granted
    }

    pub fn retry_after_ms(&mut self) -> u64 {
        self.retry_after_ms_at(now_ms())
    }

    pub fn retry_after_ms_at(&mut self, at_ms: u128) -> u64 {
        self.refill(at_ms);
        if self.credits >= 1.0 {
            return 0;
        }
        ((1.0 - self.credits) * 1000.0 / self.rate_per_sec)
            .ceil()
            .max(0.0) as u64
    }
}

/// Reusable slot pool with TTL-guarded lease tokens for in-flight backpressure.
#[derive(Debug, Clone)]
pub struct TokenSlotSemaphore {
    slots: Vec<Slot>,
    next_token: u64,
    ttl_ms: u128,
}

#[derive(Debug, Clone, Copy)]
struct Slot {
    token: u64,
    deadline_ms: u128,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotLease {
    pub index: usize,
    pub token: u64,
}

impl TokenSlotSemaphore {
    pub fn new(capacity: usize, ttl_secs: f64) -> Self {
        assert!(capacity >= 1, "capacity must be positive");
        assert!(ttl_secs.is_finite() && ttl_secs > 0.0, "ttl must be positive");
        Self {
            slots: vec![Slot { token: 0, deadline_ms: 0 }; capacity],
            next_token: 1,
            ttl_ms: (ttl_secs * 1000.0) as u128,
        }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn try_acquire(&mut self) -> Option<SlotLease> {
        self.try_acquire_at(now_ms())
    }

    pub fn try_acquire_at(&mut self, at_ms: u128) -> Option<SlotLease> {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if slot.token == 0 || at_ms >= slot.deadline_ms {
                let token = self.next_token;
                self.next_token = self.next_token.wrapping_add(1).max(1);
                *slot = Slot {
                    token,
                    deadline_ms: at_ms.saturating_add(self.ttl_ms),
                };
                return Some(SlotLease { index, token });
            }
        }
        None
    }

    pub fn release(&mut self, lease: SlotLease) -> bool {
        match self.slots.get_mut(lease.index) {
            Some(slot) if lease.token != 0 && slot.token == lease.token => {
                slot.token = 0;
                slot.deadline_ms = 0;
                true
            }
            _ => false,
        }
    }

    pub fn reap(&mut self, at_ms: u128) -> usize {
        let mut freed = 0;
        for slot in &mut self.slots {
            if slot.token != 0 && at_ms >= slot.deadline_ms {
                slot.token = 0;
                slot.deadline_ms = 0;
                freed += 1;
            }
        }
        freed
    }

    pub fn available(&mut self, at_ms: u128) -> usize {
        self.reap(at_ms);
        self.slots.iter().filter(|slot| slot.token == 0).count()
    }

    pub fn in_use(&self, at_ms: u128) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.token != 0 && at_ms < slot.deadline_ms)
            .count()
    }
}

/// Authoritative per-token policy version ledger for partial rollouts.
#[derive(Debug, Default)]
pub struct VersionLedger {
    versions: HashMap<u64, Vec<u64>>,
}

impl VersionLedger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(
        &mut self,
        request_id: u64,
        token_count: usize,
        versions: Vec<u64>,
    ) -> Result<(), LedgerError> {
        if versions.len() != token_count {
            return Err(LedgerError::LengthMismatch {
                tokens: token_count,
                versions: versions.len(),
            });
        }
        if versions.is_empty() {
            return Err(LedgerError::Empty);
        }
        self.versions.insert(request_id, versions);
        Ok(())
    }

    pub fn forget(&mut self, request_id: u64) -> bool {
        self.versions.remove(&request_id).is_some()
    }

    pub fn len(&self) -> usize {
        self.versions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.versions.is_empty()
    }

    pub fn versions(&self, request_id: u64) -> Option<&[u64]> {
        self.versions.get(&request_id).map(Vec::as_slice)
    }

    pub fn stale_tokens(&self, budget: &StalenessBudget, current_version: u64) -> usize {
        self.versions
            .values()
            .flat_map(|vs| vs.iter())
            .filter(|&&v| budget.is_stale(current_version, v))
            .count()
    }

    pub fn token_count(&self) -> usize {
        self.versions.values().map(Vec::len).sum()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum LedgerError {
    LengthMismatch { tokens: usize, versions: usize },
    Empty,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_and_staleness_behave_as_specified() {
        let budget = StalenessBudget {
            max_staleness: 4,
            consumer_batch_size: 8,
            concurrency: 32,
        };
        assert_eq!(budget.capacity(7, 10, 6), 32);
        assert_eq!(budget.capacity(0, 40, 0), 0);
        assert_eq!(budget.rebase_after_recovery(7), 56);
        assert!(!budget.is_stale(7, 3));
        assert!(budget.is_stale(7, 2));
    }

    #[test]
    fn rate_limiter_pacer_and_semaphore() {
        let mut limiter = TokenBucketRateLimiter::new(10.0, 2);
        assert!(limiter.try_acquire_at(2, 0));
        assert!(!limiter.try_acquire_at(1, 0));
        assert_eq!(limiter.retry_after_ms_at(1, 0), 100);
        assert!(limiter.try_acquire_at(1, 100));

        let mut pacer = AsyncPacer::new(100.0, 3);
        assert_eq!(pacer.wake_at(10, 0), 0);
        assert_eq!(pacer.wake_at(10, 20), 2);
        assert_eq!(pacer.wake_at(10, 50), 3);

        let mut sem = TokenSlotSemaphore::new(2, 1.0);
        let a = sem.try_acquire_at(0).unwrap();
        let b = sem.try_acquire_at(0).unwrap();
        assert_eq!(sem.try_acquire_at(0), None);
        assert!(!sem.release(SlotLease { index: a.index, token: a.token + 100 }));
        assert!(sem.release(a));
        assert_eq!(sem.reap(2_000), 1);
        assert!(!sem.release(b));
    }

    #[test]
    fn ledger_tracks_mixed_versions() {
        let mut ledger = VersionLedger::new();
        assert_eq!(
            ledger.record(1, 3, vec![1, 2]),
            Err(LedgerError::LengthMismatch { tokens: 3, versions: 2 })
        );
        ledger.record(1, 4, vec![3, 3, 5, 5]).unwrap();
        let budget = StalenessBudget {
            max_staleness: 1,
            consumer_batch_size: 8,
            concurrency: 32,
        };
        assert_eq!(ledger.stale_tokens(&budget, 5), 2);
        assert_eq!(ledger.token_count(), 4);
    }
}
