use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

/// Unique identifier for a single routed MoE expert slice `(physical_layer, expert_id)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert: u16,
}

impl ExpertKey {
    pub fn new(layer: usize, expert: usize) -> Self {
        Self {
            layer: layer as u16,
            expert: expert as u16,
        }
    }
}

/// Which memory tier satisfied an expert fetch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheTier {
    /// Tier 0: Blackwell GDDR7 VRAM (pinned or S3-FIFO resident)
    Vram,
    /// Tier 1: Strictly RAM-capped pinned host buffer (async PCIe DMA to VRAM)
    HostRam,
    /// Tier 2: Direct-NVMe unbuffered read bypassing OS page cache
    DirectNvme,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CacheStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub nvme_fetches: u64,
    pub evictions: u64,
    pub prefetch_issued: u64,
    pub prefetch_hits: u64,
    pub vram_used_bytes: u64,
    pub vram_capacity_bytes: u64,
    pub ram_used_bytes: u64,
    pub ram_cap_bytes: u64,
    pub pinned_slots: usize,
    pub active_vram_slots: usize,
    pub max_vram_slots: usize,
}

impl CacheStats {
    pub fn total_lookups(&self) -> u64 {
        self.vram_hits + self.ram_hits + self.nvme_fetches
    }

    pub fn vram_hit_rate(&self) -> f64 {
        let total = self.total_lookups();
        if total == 0 {
            1.0
        } else {
            self.vram_hits as f64 / total as f64
        }
    }
}

#[derive(Debug, Clone)]
struct SlotEntry {
    slot_id: usize,
    freq: u8,
    in_main: bool,
    pinned: bool,
}

/// Result of inserting/accessing an expert in the S3-FIFO VRAM slot directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotDecision {
    /// Already resident in VRAM at `slot_id`.
    Hit { slot_id: usize },
    /// Miss: caller should DMA expert weights into `slot_id` (optionally replacing `evicted`).
    Miss {
        slot_id: usize,
        evicted: Option<ExpertKey>,
    },
}

/// Loop-Aware S3-FIFO VRAM Expert Cache Directory.
///
/// Manages fixed-size VRAM expert slots (`0..max_slots`) with:
/// - **Pinned slots** for Inkling 2 Mini's 3× looped core layers (`6..=17`)
/// - **Small probationary FIFO (10%)** that filters one-hit cold experts from polluting VRAM
/// - **Main hot FIFO (90%)** with 2-bit frequency second-chance reinsertion
/// - **Ghost queue** so recently evicted hot experts promote directly to Main upon return
pub struct S3FifoExpertCache {
    max_slots: usize,
    small_limit: usize,
    slot_bytes: u64,
    pinned_layers: HashSet<u16>,

    entries: HashMap<ExpertKey, SlotEntry>,
    free_slots: Vec<usize>,
    small_q: VecDeque<ExpertKey>,
    main_q: VecDeque<ExpertKey>,
    ghost_q: VecDeque<ExpertKey>,
    ghost_set: HashSet<ExpertKey>,

    pub stats: CacheStats,
}

impl S3FifoExpertCache {
    pub fn new(
        max_slots: usize,
        slot_bytes: u64,
        pinned_layers: impl IntoIterator<Item = u16>,
    ) -> Self {
        let max_slots = max_slots.max(1);
        let small_limit = (max_slots / 10).max(1);
        let free_slots: Vec<usize> = (0..max_slots).rev().collect();
        let pinned_set: HashSet<u16> = pinned_layers.into_iter().collect();

        Self {
            max_slots,
            small_limit,
            slot_bytes,
            pinned_layers: pinned_set,
            entries: HashMap::with_capacity(max_slots),
            free_slots,
            small_q: VecDeque::new(),
            main_q: VecDeque::new(),
            ghost_q: VecDeque::new(),
            ghost_set: HashSet::new(),
            stats: CacheStats {
                vram_capacity_bytes: (max_slots as u64) * slot_bytes,
                max_vram_slots: max_slots,
                ..Default::default()
            },
        }
    }

    pub fn contains(&self, key: ExpertKey) -> Option<usize> {
        self.entries.get(&key).map(|e| e.slot_id)
    }

    /// Returns true once all VRAM slots in this cache have been filled at least once.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.free_slots.is_empty()
    }

    /// Returns true if `key` was recently evicted from VRAM (S3-FIFO ghost hit = proven
    /// thrashing working-set expert that should be admitted to Tier-1 Host RAM with ZERO D2H!).
    #[inline]
    pub fn is_ghost(&self, key: ExpertKey) -> bool {
        self.ghost_set.contains(&key)
    }

    /// Look up or allocate a VRAM slot for `key`.
    pub fn access(&mut self, key: ExpertKey) -> SlotDecision {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.freq = entry.freq.saturating_add(1).min(3);
            self.stats.vram_hits += 1;
            return SlotDecision::Hit {
                slot_id: entry.slot_id,
            };
        }

        // Miss: acquire a free slot or evict one via S3-FIFO.
        let (slot_id, evicted) = if let Some(free) = self.free_slots.pop() {
            (free, None)
        } else {
            self.evict_one()
        };

        let is_pinned = self.pinned_layers.contains(&key.layer)
            && self.stats.pinned_slots + 1 < self.max_slots;
        let from_ghost = self.ghost_set.remove(&key);
        let go_main = is_pinned || from_ghost;

        let entry = SlotEntry {
            slot_id,
            freq: if from_ghost { 1 } else { 0 },
            in_main: go_main,
            pinned: is_pinned,
        };
        self.entries.insert(key, entry);

        if is_pinned {
            self.stats.pinned_slots += 1;
        } else if go_main {
            self.main_q.push_back(key);
        } else {
            self.small_q.push_back(key);
        }

        self.stats.active_vram_slots = self.entries.len();
        self.stats.vram_used_bytes = (self.entries.len() as u64) * self.slot_bytes;

        SlotDecision::Miss { slot_id, evicted }
    }

    fn evict_one(&mut self) -> (usize, Option<ExpertKey>) {
        // Prefer evicting from small probationary queue when over its 10% quota
        if self.small_q.len() >= self.small_limit {
            if let Some(res) = self.evict_from_small() {
                return res;
            }
        }
        if let Some(res) = self.evict_from_main() {
            return res;
        }
        if let Some(res) = self.evict_from_small() {
            return res;
        }
        // Fallback: if everything is pinned (edge case), evict any arbitrary entry.
        if let Some((&k, _)) = self.entries.iter().next() {
            let e = self.entries.remove(&k).unwrap();
            if e.pinned {
                self.stats.pinned_slots = self.stats.pinned_slots.saturating_sub(1);
            }
            self.stats.evictions += 1;
            return (e.slot_id, Some(k));
        }
        (0, None)
    }

    fn evict_from_small(&mut self) -> Option<(usize, Option<ExpertKey>)> {
        while let Some(cand) = self.small_q.pop_front() {
            let Some(entry) = self.entries.get_mut(&cand) else {
                continue;
            };
            if entry.pinned {
                continue;
            }
            if entry.freq > 0 {
                // Promote hot probationary expert to Main queue!
                entry.freq = 0;
                entry.in_main = true;
                self.main_q.push_back(cand);
                if self.main_q.len() > self.max_slots.saturating_sub(self.small_limit) {
                    if let Some(res) = self.evict_from_main() {
                        return Some(res);
                    }
                }
            } else {
                let removed = self.entries.remove(&cand).unwrap();
                self.record_ghost(cand);
                self.stats.evictions += 1;
                return Some((removed.slot_id, Some(cand)));
            }
        }
        None
    }

    fn evict_from_main(&mut self) -> Option<(usize, Option<ExpertKey>)> {
        let mut guard = self.main_q.len() * 4 + 1;
        while guard > 0 {
            guard -= 1;
            let Some(cand) = self.main_q.pop_front() else {
                break;
            };
            let Some(entry) = self.entries.get_mut(&cand) else {
                continue;
            };
            if entry.pinned {
                continue;
            }
            if entry.freq > 0 {
                entry.freq -= 1;
                self.main_q.push_back(cand);
            } else {
                let removed = self.entries.remove(&cand).unwrap();
                self.record_ghost(cand);
                self.stats.evictions += 1;
                return Some((removed.slot_id, Some(cand)));
            }
        }
        None
    }

    fn record_ghost(&mut self, key: ExpertKey) {
        if self.ghost_set.insert(key) {
            self.ghost_q.push_back(key);
            while self.ghost_q.len() > self.max_slots {
                if let Some(old) = self.ghost_q.pop_front() {
                    self.ghost_set.remove(&old);
                }
            }
        }
    }
}

/// Strictly Hard-Capped Tier-1 Host RAM Expert Buffer.
///
/// Guarantees that Gravel Engine's warm host-RAM buffer NEVER exceeds `cap_bytes`
/// (e.g. 2 GiB on a 16 GiB machine), immediately evicting the oldest warm slab before
/// accepting a new one.
pub struct BoundedRamPool {
    cap_bytes: usize,
    used_bytes: usize,
    slabs: HashMap<ExpertKey, Vec<u8>>,
    fifo: VecDeque<ExpertKey>,
    /// Reusable pre-faulted buffers (eliminates Windows VirtualAlloc/VirtualFree + 24-core TLB
    /// shootdowns on 1 MiB expert allocations!). Counted strictly inside `used_bytes <= cap_bytes`.
    recycle: Vec<Vec<u8>>,
}

impl BoundedRamPool {
    pub fn new(cap_bytes: usize) -> Self {
        Self {
            cap_bytes,
            used_bytes: 0,
            slabs: HashMap::new(),
            fifo: VecDeque::new(),
            recycle: Vec::new(),
        }
    }

    pub fn cap_bytes(&self) -> usize {
        self.cap_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn get(&self, key: ExpertKey) -> Option<&[u8]> {
        self.slabs.get(&key).map(|v| v.as_slice())
    }

    /// Remove and return an expert slab (for exclusive Tier-1 victim caching:
    /// promoting an expert back into VRAM frees its RAM slot for another victim!).
    pub fn take(&mut self, key: ExpertKey) -> Option<Vec<u8>> {
        let data = self.slabs.remove(&key)?;
        self.used_bytes = self.used_bytes.saturating_sub(data.len());
        Some(data)
    }

    /// Obtain a pre-faulted buffer of exact length `len` from the internal recycler (avoiding
    /// Windows `NtAllocateVirtualMemory` + page-fault overhead on ~1 MiB expert buffers!).
    pub fn alloc_slab(&mut self, len: usize) -> Vec<u8> {
        if let Some(pos) = self.recycle.iter().position(|v| v.capacity() >= len) {
            let mut buf = self.recycle.swap_remove(pos);
            self.used_bytes = self.used_bytes.saturating_sub(buf.len());
            buf.resize(len, 0);
            return buf;
        }
        vec![0u8; len]
    }

    /// Return an unused slab buffer to the recycler so future misses avoid OS page faults.
    /// Evicts oldest RAM entry if needed so the recycler ALWAYS stays warm (up to 12 slabs)
    /// while strictly keeping `used_bytes <= cap_bytes`!
    pub fn recycle_slab(&mut self, buf: Vec<u8>) {
        let sz = buf.len();
        if sz == 0 || sz > self.cap_bytes || self.recycle.len() >= 12 {
            return;
        }
        while self.used_bytes + sz > self.cap_bytes {
            let Some(victim) = self.fifo.pop_front() else {
                return;
            };
            if let Some(old) = self.slabs.remove(&victim) {
                self.used_bytes = self.used_bytes.saturating_sub(old.len());
            }
        }
        self.used_bytes += sz;
        self.recycle.push(buf);
    }

    /// Insert an expert slab while strictly honoring `cap_bytes`.
    /// Evicted slabs are ALWAYS moved to the recycler (up to 12 slabs) instead of being
    /// `drop()`ed, eliminating Windows `VirtualFree` + 24-core TLB shootdowns at steady state!
    pub fn insert(&mut self, key: ExpertKey, data: Vec<u8>) -> bool {
        let sz = data.len();
        if sz > self.cap_bytes {
            return false;
        }
        if let Some(old) = self.slabs.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.len());
            if self.recycle.len() < 12 && self.used_bytes + old.len() + sz <= self.cap_bytes {
                self.used_bytes += old.len();
                self.recycle.push(old);
            }
        }
        while self.used_bytes + sz > self.cap_bytes {
            // Evict oldest FIFO entry first (and recycle its pre-faulted Vec when recycle < 8!)
            if let Some(victim) = self.fifo.pop_front() {
                if let Some(buf) = self.slabs.remove(&victim) {
                    self.used_bytes = self.used_bytes.saturating_sub(buf.len());
                    if self.recycle.len() < 8 && self.used_bytes + buf.len() + sz <= self.cap_bytes
                    {
                        self.used_bytes += buf.len();
                        self.recycle.push(buf);
                    }
                    continue;
                }
            }
            if let Some(rec) = self.recycle.pop() {
                self.used_bytes = self.used_bytes.saturating_sub(rec.len());
                continue;
            }
            break;
        }
        self.used_bytes += sz;
        self.slabs.insert(key, data);
        self.fifo.push_back(key);
        true
    }
}

/// Online Cross-Layer Speculative Expert Prefetcher.
///
/// Learns transition frequencies `(layer L, active_expert_i) -> (layer L+1, next_expert_j)`
/// during decoding so Gravel can issue async Direct-NVMe -> Pinned Ring -> Blackwell DMA
/// prefetches for layer `L+1` while layer `L`'s tensor kernels are executing!
pub struct ExpertPrefetcher {
    /// Map `(layer, expert) -> Vec<(next_expert, score)>`
    transitions: HashMap<ExpertKey, HashMap<u16, f32>>,
    decay: f32,
}

impl Default for ExpertPrefetcher {
    fn default() -> Self {
        Self::new()
    }
}

impl ExpertPrefetcher {
    pub fn new() -> Self {
        Self {
            transitions: HashMap::new(),
            decay: 0.92,
        }
    }

    /// Observe that `prev_experts` at `prev_layer` were followed by `next_experts` at `prev_layer + 1`.
    pub fn observe(&mut self, prev_layer: u16, prev_experts: &[u16], next_experts: &[u16]) {
        for &pe in prev_experts {
            let table = self
                .transitions
                .entry(ExpertKey {
                    layer: prev_layer,
                    expert: pe,
                })
                .or_default();
            for score in table.values_mut() {
                *score *= self.decay;
            }
            for &ne in next_experts {
                *table.entry(ne).or_insert(0.0) += 1.0;
            }
            // Keep table tiny and bounded per expert
            if table.len() > 24 {
                let mut pairs: Vec<(u16, f32)> = table.drain().collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                pairs.truncate(16);
                for (k, v) in pairs {
                    table.insert(k, v);
                }
            }
        }
    }

    /// Predict the top `count` likely experts for `current_layer + 1`.
    pub fn predict_next(&self, current_layer: u16, current_experts: &[u16], count: usize) -> Vec<ExpertKey> {
        let mut scores: HashMap<u16, f32> = HashMap::new();
        for &ce in current_experts {
            if let Some(table) = self.transitions.get(&ExpertKey {
                layer: current_layer,
                expert: ce,
            }) {
                for (&ne, &s) in table {
                    *scores.entry(ne).or_insert(0.0) += s;
                }
            }
        }
        let mut ranked: Vec<(u16, f32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked
            .into_iter()
            .take(count)
            .map(|(e, _)| ExpertKey {
                layer: current_layer + 1,
                expert: e,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_s3fifo_resists_one_hit_scan_pollution() {
        let mut cache = S3FifoExpertCache::new(10, 1024, []);
        // Warm 6 hot experts (accessed multiple times -> promoted to Main)
        for _ in 0..3 {
            for e in 0..6 {
                cache.access(ExpertKey::new(0, e));
            }
        }
        // Stream 30 one-hit cold experts
        for e in 100..130 {
            cache.access(ExpertKey::new(0, e));
        }
        // Hot experts should largely survive in Main!
        let survived = (0..6)
            .filter(|&e| cache.contains(ExpertKey::new(0, e)).is_some())
            .count();
        assert!(survived >= 5, "S3-FIFO should protect hot experts, only {survived}/6 survived");
    }

    #[test]
    fn test_inkling_loop_pinning() {
        // Pin looped core layer 6
        let mut cache = S3FifoExpertCache::new(8, 1024, [6u16]);
        for e in 0..4 {
            cache.access(ExpertKey::new(6, e));
        }
        for e in 0..40 {
            cache.access(ExpertKey::new(1, e));
        }
        // All 4 experts from pinned layer 6 must remain resident!
        for e in 0..4 {
            assert!(cache.contains(ExpertKey::new(6, e)).is_some());
        }
    }

    #[test]
    fn test_bounded_ram_pool_never_exceeds_cap() {
        let mut pool = BoundedRamPool::new(4096);
        for i in 0..20 {
            assert!(pool.insert(ExpertKey::new(0, i), vec![0u8; 1024]));
            assert!(pool.used_bytes() <= 4096);
        }
        assert_eq!(pool.used_bytes(), 4096);
    }

    #[test]
    fn test_prefetcher_learns_cross_layer_routing() {
        let mut pf = ExpertPrefetcher::new();
        for _ in 0..5 {
            pf.observe(3, &[12, 44], &[7, 99, 101]);
        }
        let preds = pf.predict_next(3, &[12, 44], 3);
        let ids: HashSet<u16> = preds.iter().map(|k| k.expert).collect();
        assert!(ids.contains(&7) && ids.contains(&99) && ids.contains(&101));
    }
}
