//! Unified 3-Tier Virtual Tensor Memory (`VtmEngine`) orchestrating Tier-2 `NVMe`,
//! Tier-1 pinned RAM slab cache (W-TinyLFU), and Tier-0 CUDA VRAM slab pool.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

use moelith_core::{MemoryTier, MoelithError, Result, TILE_ALIGNMENT, TileId, TraceEvent};
use moelith_format::{MltIndex, TileEntry, read_mlt_index};

use crate::aligned::AlignedBuffer;
use crate::cache::WTinyLfuSketch;
use crate::cuda::{CudaRuntime, VramSlabPool};
use crate::storage::{DirectTileReader, IoBackendKind, TileReadRequest};
use crate::{PageTable, ResidencyState, TierBudgets, VirtualTensorPager};

/// Configuration for [`VtmEngine`].
#[derive(Debug, Clone, Copy)]
pub struct VtmConfig {
    pub budgets: TierBudgets,
    /// Optional fixed slab size override. When `None`, derived from the `.mlt` max `padded_len`.
    pub slot_bytes: Option<usize>,
    /// Verify SHA-256 checksum on every cold `NVMe` tile load.
    pub verify_checksums: bool,
    /// Attempt to initialize Tier-0 CUDA VRAM slab pool (requires `budgets.vram_bytes > 0`).
    pub enable_cuda: bool,
    /// Attempt `mlock` on Tier-1 RAM slabs (Linux).
    pub try_mlock: bool,
}

/// Live runtime telemetry counters for [`VtmEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VtmStats {
    pub nvme_reads: u64,
    pub nvme_bytes: u64,
    pub ram_hits: u64,
    pub vram_hits: u64,
    pub ram_evictions: u64,
    pub vram_evictions: u64,
    pub dedup_skips: u64,
    pub io_backend: IoBackendKind,
    pub cuda_active: bool,
    pub ram_slots: usize,
    pub vram_slots: usize,
}

/// Pre-allocated Tier-1 4096B-aligned RAM slab pool enforcing `ram_bytes`.
#[derive(Debug)]
struct RamSlabPool {
    slabs: Vec<AlignedBuffer>,
    free_slots: Vec<usize>,
    slot_bytes: usize,
}

impl RamSlabPool {
    fn new(ram_budget_bytes: usize, slot_bytes: usize, try_mlock: bool) -> Result<Self> {
        if slot_bytes == 0 {
            return Err(MoelithError::InvalidArg("slot_bytes must be > 0".into()));
        }
        let total_slots = ram_budget_bytes / slot_bytes;
        if total_slots == 0 {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Ram,
                requested: slot_bytes,
            });
        }
        let mut slabs = Vec::with_capacity(total_slots);
        for _ in 0..total_slots {
            slabs.push(AlignedBuffer::new(slot_bytes, try_mlock)?);
        }
        let free_slots = (0..total_slots).rev().collect();
        Ok(Self {
            slabs,
            free_slots,
            slot_bytes,
        })
    }

    fn alloc_slot(&mut self) -> Option<usize> {
        self.free_slots.pop()
    }

    fn free_slot(&mut self, slot: usize) {
        self.free_slots.push(slot);
    }
}

/// Hard cap on in-memory VTM trace ring events (prevents unbounded heap growth in long-running daemons).
pub const MAX_TRACE_RING_EVENTS: usize = 16_384;

/// Deterministic 3-tier Virtual Tensor Memory engine backed by a real `.mlt` file.
#[derive(Debug)]
pub struct VtmEngine {
    index: MltIndex,
    tile_map: HashMap<TileId, TileEntry>,
    reader: DirectTileReader,
    ram_pool: RamSlabPool,
    vram_pool: Option<VramSlabPool>,
    ram_slots: HashMap<TileId, usize>,
    vram_slots: HashMap<TileId, usize>,
    page_table: PageTable,
    sketch: WTinyLfuSketch,
    verify_checksums: bool,
    started_at: Instant,
    trace_ring: Vec<TraceEvent>,
    trace_cursor: usize,
    stats: VtmStats,
}

impl VtmEngine {
    /// Opens a `.mlt` container and pre-allocates Tier-1 RAM and (optionally) Tier-0 CUDA VRAM pools.
    pub fn open(path: impl AsRef<Path>, cfg: VtmConfig) -> Result<Self> {
        let index_file = File::open(path.as_ref())?;
        let mut br = BufReader::new(index_file);
        let index = read_mlt_index(&mut br)?;

        let mut tile_map = HashMap::with_capacity(index.tiles.len());
        let mut max_padded = u64::from(TILE_ALIGNMENT);
        for &entry in &index.tiles {
            max_padded = max_padded.max(entry.padded_len);
            tile_map.insert(entry.tile_id(), entry);
        }

        let align = TILE_ALIGNMENT as usize;
        let slot_bytes = cfg
            .slot_bytes
            .unwrap_or(max_padded as usize)
            .max(align)
            .div_ceil(align)
            * align;

        let reader = DirectTileReader::open(path.as_ref())?;
        let ram_pool = RamSlabPool::new(cfg.budgets.ram_bytes, slot_bytes, cfg.try_mlock)?;

        let vram_pool = if cfg.enable_cuda && cfg.budgets.vram_bytes >= slot_bytes {
            match CudaRuntime::try_load() {
                Some(rt) => Some(VramSlabPool::new(rt, cfg.budgets.vram_bytes, slot_bytes)?),
                None => None,
            }
        } else {
            None
        };

        let stats = VtmStats {
            nvme_reads: 0,
            nvme_bytes: 0,
            ram_hits: 0,
            vram_hits: 0,
            ram_evictions: 0,
            vram_evictions: 0,
            dedup_skips: 0,
            io_backend: reader.backend_kind(),
            cuda_active: vram_pool.is_some(),
            ram_slots: ram_pool.slabs.len(),
            vram_slots: vram_pool.as_ref().map_or(0, VramSlabPool::total_slots),
        };

        Ok(Self {
            index,
            tile_map,
            reader,
            ram_pool,
            vram_pool,
            ram_slots: HashMap::new(),
            vram_slots: HashMap::new(),
            page_table: PageTable::new(),
            sketch: WTinyLfuSketch::new(2048),
            verify_checksums: cfg.verify_checksums,
            started_at: Instant::now(),
            trace_ring: Vec::with_capacity(MAX_TRACE_RING_EVENTS.min(1024)),
            trace_cursor: 0,
            stats,
        })
    }

    pub const fn index(&self) -> &MltIndex {
        &self.index
    }

    pub const fn stats(&self) -> VtmStats {
        self.stats
    }

    pub fn trace_events(&self) -> &[TraceEvent] {
        &self.trace_ring
    }

    fn emit_trace(&mut self, tile: TileId, tier: MemoryTier, bytes: u64, hit: bool) {
        let ev = TraceEvent {
            timestamp_ns: self.started_at.elapsed().as_nanos() as u64,
            tile,
            tier,
            bytes,
            hit,
        };
        if self.trace_ring.len() < MAX_TRACE_RING_EVENTS {
            self.trace_ring.push(ev);
        } else {
            self.trace_ring[self.trace_cursor] = ev;
            self.trace_cursor = (self.trace_cursor + 1) % MAX_TRACE_RING_EVENTS;
        }
    }

    fn lookup_entry(&self, tile: TileId) -> Result<TileEntry> {
        self.tile_map
            .get(&tile)
            .copied()
            .ok_or_else(|| MoelithError::InvalidArg(format!("unknown tile id: {tile:?}")))
    }

    /// Selects the lowest-frequency unpinned victim in `tier` using W-TinyLFU + pin guard.
    fn pick_victim(&self, tier: MemoryTier) -> Option<TileId> {
        match tier {
            MemoryTier::Vram => self
                .vram_slots
                .keys()
                .copied()
                .filter(|id| {
                    self.page_table.state(*id) == ResidencyState::ResidentVram
                        && self.page_table.pin_count(*id) == 0
                })
                .min_by_key(|id| (self.sketch.estimate(*id), self.page_table.hits(*id))),
            // Any unpinned RAM slab (including staging copies of VRAM-resident tiles) can be reclaimed.
            MemoryTier::Ram => self
                .ram_slots
                .keys()
                .copied()
                .filter(|id| self.page_table.pin_count(*id) == 0)
                .min_by_key(|id| (self.sketch.estimate(*id), self.page_table.hits(*id))),
            MemoryTier::Nvme | MemoryTier::Mesh => None,
        }
    }

    fn acquire_ram_slot(&mut self, requested_bytes: usize) -> Result<usize> {
        if let Some(slot) = self.ram_pool.alloc_slot() {
            return Ok(slot);
        }
        let Some(victim) = self.pick_victim(MemoryTier::Ram) else {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Ram,
                requested: requested_bytes,
            });
        };
        let slot = self
            .ram_slots
            .remove(&victim)
            .ok_or(MoelithError::OutOfMemory {
                tier: MemoryTier::Ram,
                requested: requested_bytes,
            })?;
        // Only mark ColdOnDisk if victim is not still resident in Tier-0 VRAM.
        if !self.vram_slots.contains_key(&victim) {
            self.page_table.mark_cold(victim);
        }
        self.stats.ram_evictions += 1;
        Ok(slot)
    }

    fn acquire_vram_slot(&mut self, requested_bytes: usize) -> Result<usize> {
        if let Some(slot) = self.vram_pool.as_mut().and_then(VramSlabPool::alloc_slot) {
            return Ok(slot);
        }
        let Some(victim) = self.pick_victim(MemoryTier::Vram) else {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Vram,
                requested: requested_bytes,
            });
        };
        let slot = self
            .vram_slots
            .remove(&victim)
            .ok_or(MoelithError::OutOfMemory {
                tier: MemoryTier::Vram,
                requested: requested_bytes,
            })?;
        // If victim still has a backing RAM slab, demote to ResidentRam; else ColdOnDisk.
        if self.ram_slots.contains_key(&victim) {
            self.page_table
                .set_state(victim, ResidencyState::ResidentRam);
        } else {
            self.page_table.mark_cold(victim);
        }
        self.stats.vram_evictions += 1;
        Ok(slot)
    }

    /// Ensures `tile` is resident in Tier-1 RAM (loading from Tier-2 `NVMe` if cold) and returns its bytes.
    pub fn load_to_ram(&mut self, tile: TileId) -> Result<&[u8]> {
        let entry = self.lookup_entry(tile)?;
        self.sketch.record_access(tile);

        if let Some(&slot) = self.ram_slots.get(&tile) {
            self.stats.ram_hits += 1;
            self.page_table.record_hit(tile);
            self.emit_trace(tile, MemoryTier::Ram, entry.byte_len, true);
            return Ok(&self.ram_pool.slabs[slot].as_slice()[..entry.byte_len as usize]);
        }

        if entry.padded_len as usize > self.ram_pool.slot_bytes {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Ram,
                requested: entry.padded_len as usize,
            });
        }

        let slot = self.acquire_ram_slot(entry.padded_len as usize)?;
        let req = TileReadRequest {
            tile,
            file_offset: entry.file_offset,
            byte_len: entry.byte_len,
            padded_len: entry.padded_len,
            expected_sha256: if self.verify_checksums {
                Some(entry.sha256)
            } else {
                None
            },
        };

        if let Err(err) = self.reader.read_tile(&req, &mut self.ram_pool.slabs[slot]) {
            self.ram_pool.free_slot(slot);
            return Err(err);
        }

        self.ram_slots.insert(tile, slot);
        if self.page_table.state(tile) != ResidencyState::ResidentVram {
            self.page_table
                .insert_resident(tile, MemoryTier::Ram, entry.byte_len as usize);
        }
        self.stats.nvme_reads += 1;
        self.stats.nvme_bytes += entry.padded_len;
        self.emit_trace(tile, MemoryTier::Nvme, entry.padded_len, false);

        Ok(&self.ram_pool.slabs[slot].as_slice()[..entry.byte_len as usize])
    }

    /// Deduplicates `tiles` and loads all cold tiles into Tier-1 RAM in a single batched `io_uring` submission.
    pub fn prefetch_batch_to_ram(&mut self, tiles: &[TileId]) -> Result<usize> {
        let mut unique_cold = Vec::new();
        let mut seen = HashSet::with_capacity(tiles.len());
        for &tile in tiles {
            if !seen.insert(tile) {
                self.stats.dedup_skips += 1;
                continue;
            }
            if self.ram_slots.contains_key(&tile) {
                self.stats.ram_hits += 1;
                self.sketch.record_access(tile);
                self.page_table.record_hit(tile);
                continue;
            }
            unique_cold.push(tile);
        }
        if unique_cold.is_empty() {
            return Ok(0);
        }

        // Process in chunks bounded by available RAM pool capacity.
        let max_chunk = self.ram_pool.slabs.len();
        let mut loaded = 0usize;
        for chunk in unique_cold.chunks(max_chunk) {
            let mut reqs = Vec::with_capacity(chunk.len());
            let mut allocated_slots = Vec::with_capacity(chunk.len());
            let mut staging_bufs = Vec::with_capacity(chunk.len());

            for &tile in chunk {
                let entry = self.lookup_entry(tile)?;
                let slot = self.acquire_ram_slot(entry.padded_len as usize)?;
                allocated_slots.push((tile, entry, slot));
                reqs.push(TileReadRequest {
                    tile,
                    file_offset: entry.file_offset,
                    byte_len: entry.byte_len,
                    padded_len: entry.padded_len,
                    expected_sha256: if self.verify_checksums {
                        Some(entry.sha256)
                    } else {
                        None
                    },
                });
                // Swap out the pre-allocated slab into a contiguous vec for `read_batch`.
                let placeholder = AlignedBuffer::new(4096, false)?;
                let real_slab = std::mem::replace(&mut self.ram_pool.slabs[slot], placeholder);
                staging_bufs.push(real_slab);
            }

            let outcomes = self.reader.read_batch(&reqs, &mut staging_bufs)?;

            for ((tile, entry, slot), (slab, outcome)) in allocated_slots
                .into_iter()
                .zip(staging_bufs.into_iter().zip(outcomes))
            {
                self.ram_pool.slabs[slot] = slab;
                match outcome {
                    Ok(()) => {
                        self.ram_slots.insert(tile, slot);
                        self.sketch.record_access(tile);
                        if self.page_table.state(tile) != ResidencyState::ResidentVram {
                            self.page_table.insert_resident(
                                tile,
                                MemoryTier::Ram,
                                entry.byte_len as usize,
                            );
                        }
                        self.stats.nvme_reads += 1;
                        self.stats.nvme_bytes += entry.padded_len;
                        self.emit_trace(tile, MemoryTier::Nvme, entry.padded_len, false);
                        loaded += 1;
                    }
                    Err(err) => {
                        self.ram_pool.free_slot(slot);
                        return Err(err);
                    }
                }
            }
        }
        Ok(loaded)
    }

    /// Promotes `tile` into Tier-0 CUDA VRAM (loading from `NVMe` to RAM first if cold).
    pub fn promote_to_vram(&mut self, tile: TileId) -> Result<()> {
        let entry = self.lookup_entry(tile)?;
        self.sketch.record_access(tile);

        if self.vram_slots.contains_key(&tile) {
            self.stats.vram_hits += 1;
            self.page_table.record_hit(tile);
            self.emit_trace(tile, MemoryTier::Vram, entry.byte_len, true);
            return Ok(());
        }

        if self.vram_pool.is_none() {
            return Err(MoelithError::Unsupported(
                "CUDA Tier-0 VRAM pool is not active".into(),
            ));
        }

        // Ensure tile payload is resident in Tier-1 RAM first.
        let _ = self.load_to_ram(tile)?;
        let ram_slot = *self
            .ram_slots
            .get(&tile)
            .ok_or_else(|| MoelithError::InvalidArg("tile missing from RAM after load".into()))?;

        let vram_slot = self.acquire_vram_slot(entry.padded_len as usize)?;
        let payload = &self.ram_pool.slabs[ram_slot].as_slice()[..entry.byte_len as usize];

        let upload_res = self
            .vram_pool
            .as_ref()
            .ok_or_else(|| MoelithError::Unsupported("CUDA pool missing".into()))?
            .upload_sync(vram_slot, payload);

        if let Err(err) = upload_res {
            if let Some(pool) = self.vram_pool.as_mut() {
                pool.free_slot(vram_slot);
            }
            return Err(err);
        }

        self.vram_slots.insert(tile, vram_slot);
        self.page_table
            .set_state(tile, ResidencyState::ResidentVram);
        self.emit_trace(tile, MemoryTier::Vram, entry.byte_len, false);
        Ok(())
    }

    /// Reads back a `ResidentVram` tile's exact `byte_len` bytes to host RAM for parity checks.
    pub fn readback_vram(&self, tile: TileId) -> Result<Vec<u8>> {
        let entry = self.lookup_entry(tile)?;
        let &slot = self.vram_slots.get(&tile).ok_or_else(|| {
            MoelithError::InvalidArg(format!("tile not resident in VRAM: {tile:?}"))
        })?;
        let pool = self
            .vram_pool
            .as_ref()
            .ok_or_else(|| MoelithError::Unsupported("CUDA pool missing".into()))?;
        let mut out = vec![0u8; entry.byte_len as usize];
        pool.download_sync(slot, &mut out)?;
        Ok(out)
    }
}

impl VirtualTensorPager for VtmEngine {
    fn residency(&self, tile: TileId) -> ResidencyState {
        self.page_table.state(tile)
    }

    fn prefetch(&mut self, tile: TileId, target: MemoryTier) -> Result<()> {
        match target {
            MemoryTier::Vram => self.promote_to_vram(tile),
            MemoryTier::Ram => self.load_to_ram(tile).map(|_| ()),
            MemoryTier::Nvme | MemoryTier::Mesh => Err(MoelithError::Unsupported(format!(
                "cannot prefetch into tier {target:?}"
            ))),
        }
    }

    fn pin(&mut self, tile: TileId) -> Result<()> {
        self.page_table.pin(tile)
    }

    fn unpin(&mut self, tile: TileId) -> Result<()> {
        self.page_table.unpin(tile)
    }
}
