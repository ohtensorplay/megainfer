//! Out-of-band data-plane lease bookkeeping and RDMA/shard write primitives.

use std::collections::HashMap;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lease {
    pub id: u64,
    pub handle: u64,
    pub expires_at: Instant,
}

#[derive(Debug, Default)]
pub struct LeaseTable {
    next_id: u64,
    leases: HashMap<u64, Lease>,
}

impl LeaseTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn acquire(&mut self, handle: u64, ttl: Duration) -> u64 {
        self.acquire_at(handle, ttl, Instant::now())
    }

    pub fn acquire_at(&mut self, handle: u64, ttl: Duration, now: Instant) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.leases.insert(
            id,
            Lease {
                id,
                handle,
                expires_at: now + ttl,
            },
        );
        id
    }

    pub fn renew(&mut self, id: u64, ttl: Duration) -> bool {
        self.renew_at(id, ttl, Instant::now())
    }

    pub fn renew_at(&mut self, id: u64, ttl: Duration, now: Instant) -> bool {
        match self.leases.get_mut(&id) {
            Some(lease) => {
                lease.expires_at = now + ttl;
                true
            }
            None => false,
        }
    }

    pub fn release(&mut self, id: u64) -> Option<u64> {
        self.leases.remove(&id).map(|lease| lease.handle)
    }

    pub fn get(&self, id: u64) -> Option<&Lease> {
        self.leases.get(&id)
    }

    pub fn len(&self) -> usize {
        self.leases.len()
    }

    pub fn is_empty(&self) -> bool {
        self.leases.is_empty()
    }

    pub fn reclaim_expired_at(&mut self, now: Instant) -> Vec<u64> {
        let expired: Vec<u64> = self
            .leases
            .iter()
            .filter(|(_, lease)| lease.expires_at <= now)
            .map(|(&id, _)| id)
            .collect();
        expired
            .into_iter()
            .filter_map(|id| self.leases.remove(&id).map(|lease| lease.handle))
            .collect()
    }

    pub fn reclaim_expired(&mut self) -> Vec<u64> {
        self.reclaim_expired_at(Instant::now())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryRegion {
    pub key: u32,
    pub size: u64,
}

pub trait RdmaProvider {
    fn register(&mut self, data: &[u8]) -> Result<MemoryRegion, String>;
    fn write(&mut self, region: &MemoryRegion, offset: u64, data: &[u8]) -> Result<(), String>;
    fn read(&self, region: &MemoryRegion) -> Result<Vec<u8>, String>;
    fn deregister(&mut self, region: &MemoryRegion);
}

#[derive(Debug, Default)]
pub struct LocalRdmaProvider {
    regions: HashMap<u32, Vec<u8>>,
    next_key: u32,
}

impl RdmaProvider for LocalRdmaProvider {
    fn register(&mut self, data: &[u8]) -> Result<MemoryRegion, String> {
        let key = self.next_key;
        self.next_key = self.next_key.wrapping_add(1);
        self.regions.insert(key, data.to_vec());
        Ok(MemoryRegion {
            key,
            size: data.len() as u64,
        })
    }

    fn write(&mut self, region: &MemoryRegion, offset: u64, data: &[u8]) -> Result<(), String> {
        let buffer = self
            .regions
            .get_mut(&region.key)
            .ok_or_else(|| format!("unknown region key {}", region.key))?;
        let start = offset as usize;
        let end = start
            .checked_add(data.len())
            .ok_or_else(|| "write overflow".to_string())?;
        if end > buffer.len() {
            return Err(format!(
                "write [{start},{end}) out of bounds for region of {} bytes",
                buffer.len()
            ));
        }
        buffer[start..end].copy_from_slice(data);
        Ok(())
    }

    fn read(&self, region: &MemoryRegion) -> Result<Vec<u8>, String> {
        self.regions
            .get(&region.key)
            .cloned()
            .ok_or_else(|| format!("unknown region key {}", region.key))
    }

    fn deregister(&mut self, region: &MemoryRegion) {
        self.regions.remove(&region.key);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorShard {
    pub name: String,
    pub rank: u32,
    pub tp_size: u32,
    pub shard_dim: usize,
    pub shape: Vec<u64>,
    pub global_offset: u64,
    pub local_offset: u64,
    pub length: u64,
}

pub fn plan_tp_shards(name: &str, shape: &[u64], tp_size: u32, shard_dim: usize) -> Vec<TensorShard> {
    assert!(tp_size > 0, "tp_size must be positive");
    assert!(shard_dim < shape.len(), "shard_dim out of range");
    let elements: u64 = shape.iter().product();
    assert_eq!(elements % tp_size as u64, 0, "shard dim must divide evenly");
    let per_rank = elements / tp_size as u64;
    (0..tp_size)
        .map(|rank| TensorShard {
            name: name.to_string(),
            rank,
            tp_size,
            shard_dim,
            shape: shape.to_vec(),
            global_offset: rank as u64 * per_rank,
            local_offset: 0,
            length: per_rank,
        })
        .collect()
}

pub fn map_range_to_shards(
    shards: &[TensorShard],
    offset: u64,
    length: u64,
) -> Vec<(u32, u64, u64, u64)> {
    let mut out = Vec::new();
    for shard in shards {
        let end = shard.global_offset + shard.length;
        let start = offset.max(shard.global_offset);
        let stop = (offset + length).min(end);
        if start < stop {
            out.push((
                shard.rank,
                start,
                start - shard.global_offset + shard.local_offset,
                stop - start,
            ));
        }
    }
    out
}

pub fn write_shard<P: RdmaProvider>(
    provider: &mut P,
    region: &MemoryRegion,
    local_offset: u64,
    data: &[u8],
) -> Result<(), String> {
    provider.write(region, local_offset, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lease_table_and_rdma_shards() {
        let now = Instant::now();
        let mut table = LeaseTable::new();
        let old = table.acquire_at(11, Duration::from_secs(1), now);
        let fresh = table.acquire_at(22, Duration::from_secs(10), now);
        assert_eq!(table.reclaim_expired_at(now + Duration::from_secs(2)), vec![11]);
        assert_eq!(table.get(old), None);
        assert_eq!(table.get(fresh).map(|l| l.handle), Some(22));

        let mut provider = LocalRdmaProvider::default();
        let shards = plan_tp_shards("w", &[8], 4, 0);
        let regions: Vec<MemoryRegion> = shards
            .iter()
            .map(|_| provider.register(&[0u8; 2]).unwrap())
            .collect();
        for (rank, _, local_offset, length) in map_range_to_shards(&shards, 3, 3) {
            write_shard(&mut provider, &regions[rank as usize], local_offset, &vec![9; length as usize]).unwrap();
        }
        assert_eq!(provider.read(&regions[1]).unwrap(), vec![0, 9]);
        assert_eq!(provider.read(&regions[2]).unwrap(), vec![9, 9]);
    }
}
