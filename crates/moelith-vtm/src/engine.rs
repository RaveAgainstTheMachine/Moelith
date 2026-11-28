//! Unified 3-Tier Virtual Tensor Memory (`VtmEngine`) orchestrating Tier-2 `NVMe`,
//! Tier-1 byte-budgeted aligned RAM cache (W-TinyLFU), and Tier-0 CUDA VRAM byte pool.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

use moelith_core::{MemoryTier, MoelithError, Result, TILE_ALIGNMENT, TileId, TraceEvent};
use moelith_format::{MltIndex, TileEntry, read_mlt_index};

use crate::aligned::AlignedBuffer;
use crate::cache::WTinyLfuSketch;
use crate::cuda::{CudaRuntime, VramBytePool};
use crate::storage::{DirectTileReader, IoBackendKind, TileReadRequest};
use crate::{PageTable, ResidencyState, TierBudgets, VirtualTensorPager};

/// Configuration for [`VtmEngine`].
#[derive(Debug, Clone, Copy)]
pub struct VtmConfig {
    pub budgets: TierBudgets,
    /// Optional reference slot size override for `ram_slots` / `vram_slots` reporting.
    pub slot_bytes: Option<usize>,
    /// Verify SHA-256 checksum on every cold `NVMe` tile load.
    pub verify_checksums: bool,
    /// Attempt to initialize Tier-0 CUDA VRAM pool (requires `budgets.vram_bytes > 0`).
    pub enable_cuda: bool,
    /// Attempt `mlock` on Tier-1 RAM buffers (Linux).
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

/// Hard cap on in-memory VTM trace ring events (prevents unbounded heap growth in long-running daemons).
pub const MAX_TRACE_RING_EVENTS: usize = 16_384;

#[derive(Debug)]
struct VramTileAlloc {
    ptr: *mut c_void,
    padded_len: usize,
}

// SAFETY: Exclusively owned by `VtmEngine` and freed in `VtmEngine::drop` / eviction.
unsafe impl Send for VramTileAlloc {}

/// Deterministic 3-tier Virtual Tensor Memory engine backed by a real `.mlt` file.
#[derive(Debug)]
pub struct VtmEngine {
    index: MltIndex,
    tile_map: HashMap<TileId, TileEntry>,
    reader: DirectTileReader,
    ram_budget_bytes: usize,
    ram_used_bytes: usize,
    try_mlock: bool,
    ram_tiles: HashMap<TileId, AlignedBuffer>,
    vram_pool: Option<VramBytePool>,
    vram_tiles: HashMap<TileId, VramTileAlloc>,
    page_table: PageTable,
    sketch: WTinyLfuSketch,
    verify_checksums: bool,
    started_at: Instant,
    trace_ring: Vec<TraceEvent>,
    trace_cursor: usize,
    stats: VtmStats,
}

impl VtmEngine {
    /// Opens a `.mlt` container and initializes byte-budgeted Tier-1 RAM and Tier-0 CUDA VRAM pools.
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
        let ref_slot_bytes = cfg
            .slot_bytes
            .unwrap_or(max_padded as usize)
            .max(align)
            .div_ceil(align)
            * align;

        if cfg.budgets.ram_bytes < align {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Ram,
                requested: align,
            });
        }

        let reader = DirectTileReader::open(path.as_ref())?;

        let vram_pool = if cfg.enable_cuda && cfg.budgets.vram_bytes >= align {
            match CudaRuntime::try_load() {
                Some(rt) => Some(VramBytePool::new(rt, cfg.budgets.vram_bytes)?),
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
            ram_slots: cfg.budgets.ram_bytes / ref_slot_bytes,
            vram_slots: vram_pool
                .as_ref()
                .map_or(0, |p| p.budget_bytes() / ref_slot_bytes),
        };

        Ok(Self {
            index,
            tile_map,
            reader,
            ram_budget_bytes: cfg.budgets.ram_bytes,
            ram_used_bytes: 0,
            try_mlock: cfg.try_mlock,
            ram_tiles: HashMap::new(),
            vram_pool,
            vram_tiles: HashMap::new(),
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

    /// Returns the active Tier-0 CUDA stream (or null if CUDA is inactive).
    pub fn cuda_stream(&self) -> *mut c_void {
        self.vram_pool
            .as_ref()
            .map_or(std::ptr::null_mut(), VramBytePool::stream)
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
                .vram_tiles
                .keys()
                .copied()
                .filter(|id| {
                    self.page_table.state(*id) == ResidencyState::ResidentVram
                        && self.page_table.pin_count(*id) == 0
                })
                .min_by_key(|id| {
                    (
                        self.sketch.estimate(*id),
                        self.page_table.hits(*id),
                        id.layer_id,
                        id.expert_id,
                        id.slice_kind,
                    )
                }),
            // Any unpinned RAM buffer (including staging copies of VRAM-resident tiles) can be reclaimed.
            // Prefer evicting expert tiles (`Base`) before shared layer/global weights (`Dense`).
            MemoryTier::Ram => self
                .ram_tiles
                .keys()
                .copied()
                .filter(|id| self.page_table.pin_count(*id) == 0)
                .min_by_key(|id| {
                    (
                        u8::from(id.slice_kind == moelith_core::SliceKind::Dense as u8),
                        self.sketch.estimate(*id),
                        self.page_table.hits(*id),
                        id.layer_id,
                        id.expert_id,
                        id.slice_kind,
                    )
                }),
            MemoryTier::Nvme | MemoryTier::Mesh => None,
        }
    }

    fn ensure_ram_capacity(&mut self, needed_bytes: usize) -> Result<()> {
        if needed_bytes > self.ram_budget_bytes {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Ram,
                requested: needed_bytes,
            });
        }
        while self.ram_used_bytes.saturating_add(needed_bytes) > self.ram_budget_bytes {
            let Some(victim) = self.pick_victim(MemoryTier::Ram) else {
                return Err(MoelithError::OutOfMemory {
                    tier: MemoryTier::Ram,
                    requested: needed_bytes,
                });
            };
            let buf = self
                .ram_tiles
                .remove(&victim)
                .ok_or(MoelithError::OutOfMemory {
                    tier: MemoryTier::Ram,
                    requested: needed_bytes,
                })?;
            self.ram_used_bytes = self.ram_used_bytes.saturating_sub(buf.len());
            if !self.vram_tiles.contains_key(&victim) {
                self.page_table.mark_cold(victim);
            }
            self.stats.ram_evictions += 1;
        }
        Ok(())
    }

    fn ensure_vram_capacity(&mut self, needed_bytes: usize) -> Result<()> {
        let budget = self
            .vram_pool
            .as_ref()
            .ok_or_else(|| MoelithError::Unsupported("CUDA Tier-0 VRAM pool is not active".into()))?
            .budget_bytes();
        if needed_bytes > budget {
            return Err(MoelithError::OutOfMemory {
                tier: MemoryTier::Vram,
                requested: needed_bytes,
            });
        }
        loop {
            let used = self.vram_pool.as_ref().map_or(0, VramBytePool::used_bytes);
            if used.saturating_add(needed_bytes) <= budget {
                return Ok(());
            }
            let Some(victim) = self.pick_victim(MemoryTier::Vram) else {
                return Err(MoelithError::OutOfMemory {
                    tier: MemoryTier::Vram,
                    requested: needed_bytes,
                });
            };
            let alloc = self
                .vram_tiles
                .remove(&victim)
                .ok_or(MoelithError::OutOfMemory {
                    tier: MemoryTier::Vram,
                    requested: needed_bytes,
                })?;
            if let Some(pool) = self.vram_pool.as_mut() {
                // SAFETY: `alloc.ptr` was allocated by `pool` with `alloc.padded_len`.
                unsafe {
                    pool.free_tile(alloc.ptr, alloc.padded_len);
                }
            }
            if self.ram_tiles.contains_key(&victim) {
                self.page_table
                    .set_state(victim, ResidencyState::ResidentRam);
            } else {
                self.page_table.mark_cold(victim);
            }
            self.stats.vram_evictions += 1;
        }
    }

    /// Ensures `tile` is resident in Tier-1 RAM (loading from Tier-2 `NVMe` if cold) and returns its bytes.
    pub fn load_to_ram(&mut self, tile: TileId) -> Result<&[u8]> {
        let entry = self.lookup_entry(tile)?;
        self.sketch.record_access(tile);

        if self.ram_tiles.contains_key(&tile) {
            self.stats.ram_hits += 1;
            self.page_table.record_hit(tile);
            self.emit_trace(tile, MemoryTier::Ram, entry.byte_len, true);
            return Ok(&self.ram_tiles[&tile].as_slice()[..entry.byte_len as usize]);
        }

        let padded = entry.padded_len as usize;
        self.ensure_ram_capacity(padded)?;
        let mut buf = AlignedBuffer::new(padded, self.try_mlock)?;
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
        self.reader.read_tile(&req, &mut buf)?;

        self.ram_used_bytes += buf.len();
        self.ram_tiles.insert(tile, buf);
        if self.page_table.state(tile) != ResidencyState::ResidentVram {
            self.page_table
                .insert_resident(tile, MemoryTier::Ram, entry.byte_len as usize);
        }
        self.stats.nvme_reads += 1;
        self.stats.nvme_bytes += entry.padded_len;
        self.emit_trace(tile, MemoryTier::Nvme, entry.padded_len, false);

        Ok(&self.ram_tiles[&tile].as_slice()[..entry.byte_len as usize])
    }

    /// Deduplicates `tiles` and loads all cold tiles into Tier-1 RAM in a single batched `io_uring` submission.
    #[allow(clippy::too_many_lines)]
    pub fn prefetch_batch_to_ram(&mut self, tiles: &[TileId]) -> Result<usize> {
        const MAX_IO_URING_BATCH: usize = 64;

        let mut seen = HashSet::with_capacity(tiles.len());
        let mut cold_entries = Vec::new();
        for &tile in tiles {
            if !seen.insert(tile) {
                self.stats.dedup_skips += 1;
                continue;
            }
            self.sketch.record_access(tile);
            if self.ram_tiles.contains_key(&tile) {
                self.stats.ram_hits += 1;
                self.page_table.record_hit(tile);
                continue;
            }
            let entry = self.lookup_entry(tile)?;
            cold_entries.push(entry);
        }

        if cold_entries.is_empty() {
            return Ok(0);
        }

        // Preserve tiles from this same batch that are already resident in RAM, pinned tiles,
        // and dense/global layer tiles so an expert prefetch burst never evicts dense weights.
        let protected_bytes: usize = self
            .ram_tiles
            .iter()
            .filter(|(tid, _)| {
                seen.contains(tid)
                    || self.page_table.pin_count(**tid) > 0
                    || tid.slice_kind == moelith_core::SliceKind::Dense as u8
            })
            .map(|(_, buf)| buf.len())
            .sum();
        let batch_budget_bytes = self.ram_budget_bytes.saturating_sub(protected_bytes);
        if batch_budget_bytes == 0 {
            return Ok(0);
        }

        let mut loaded = 0usize;
        let mut cursor = 0usize;
        while cursor < cold_entries.len() {
            let mut planned = Vec::new();
            let mut planned_bytes = 0usize;
            let mut budget_limited = false;
            while cursor + planned.len() < cold_entries.len() && planned.len() < MAX_IO_URING_BATCH
            {
                let entry = cold_entries[cursor + planned.len()];
                let padded = entry.padded_len as usize;
                if padded > batch_budget_bytes
                    || planned_bytes.saturating_add(padded) > batch_budget_bytes
                {
                    budget_limited = true;
                    break;
                }
                planned.push(entry);
                planned_bytes = planned_bytes.saturating_add(padded);
            }

            if planned.is_empty() {
                break;
            }

            // Temporarily pin already-resident tiles from this batch so reserving capacity
            // never evicts an imminent hit, then shrink if pinned tiles cap available space.
            let mut temp_pinned = Vec::new();
            for &tid in &seen {
                if self.ram_tiles.contains_key(&tid) && self.page_table.pin(tid).is_ok() {
                    temp_pinned.push(tid);
                }
            }
            while !planned.is_empty() && self.ensure_ram_capacity(planned_bytes).is_err() {
                budget_limited = true;
                if let Some(popped) = planned.pop() {
                    planned_bytes = planned_bytes.saturating_sub(popped.padded_len as usize);
                }
            }
            for tid in temp_pinned {
                let _ = self.page_table.unpin(tid);
            }
            if planned.is_empty() {
                break;
            }

            let mut requests = Vec::with_capacity(planned.len());
            let mut buffers = Vec::with_capacity(planned.len());
            for entry in &planned {
                let tid = entry.tile_id();
                let padded = entry.padded_len as usize;
                buffers.push(AlignedBuffer::new(padded, self.try_mlock)?);
                requests.push(TileReadRequest {
                    tile: tid,
                    file_offset: entry.file_offset,
                    byte_len: entry.byte_len,
                    padded_len: entry.padded_len,
                    expected_sha256: if self.verify_checksums {
                        Some(entry.sha256)
                    } else {
                        None
                    },
                });
            }

            let outcomes = self.reader.read_batch(&requests, &mut buffers)?;
            for ((entry, buf), outcome) in planned.iter().zip(buffers).zip(outcomes) {
                outcome?;
                let tid = entry.tile_id();
                self.ram_used_bytes += buf.len();
                self.ram_tiles.insert(tid, buf);
                if self.page_table.state(tid) != ResidencyState::ResidentVram {
                    self.page_table
                        .insert_resident(tid, MemoryTier::Ram, entry.byte_len as usize);
                }
                self.stats.nvme_reads += 1;
                self.stats.nvme_bytes += entry.padded_len;
                self.emit_trace(tid, MemoryTier::Nvme, entry.padded_len, false);
                loaded += 1;
            }

            cursor += planned.len();
            if budget_limited {
                break;
            }
        }
        Ok(loaded)
    }

    /// Promotes `tile` into Tier-0 CUDA VRAM (loading from `NVMe` to RAM first if cold).
    pub fn promote_to_vram(&mut self, tile: TileId) -> Result<()> {
        let entry = self.lookup_entry(tile)?;
        self.sketch.record_access(tile);

        if self.vram_tiles.contains_key(&tile) {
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
        let padded = entry.padded_len as usize;
        self.ensure_vram_capacity(padded)?;

        let payload = &self.ram_tiles[&tile].as_slice()[..entry.byte_len as usize];
        let ptr = self
            .vram_pool
            .as_mut()
            .ok_or_else(|| MoelithError::Unsupported("CUDA pool missing".into()))?
            .alloc_and_upload_sync(padded, payload)?;

        self.vram_tiles.insert(
            tile,
            VramTileAlloc {
                ptr,
                padded_len: padded,
            },
        );
        self.page_table
            .set_state(tile, ResidencyState::ResidentVram);
        self.emit_trace(tile, MemoryTier::Vram, entry.byte_len, false);
        Ok(())
    }

    /// Reads back a `ResidentVram` tile's exact `byte_len` bytes to host RAM for parity checks.
    pub fn readback_vram(&self, tile: TileId) -> Result<Vec<u8>> {
        let entry = self.lookup_entry(tile)?;
        let alloc = self.vram_tiles.get(&tile).ok_or_else(|| {
            MoelithError::InvalidArg(format!("tile not resident in VRAM: {tile:?}"))
        })?;
        let pool = self
            .vram_pool
            .as_ref()
            .ok_or_else(|| MoelithError::Unsupported("CUDA pool missing".into()))?;
        let mut out = vec![0u8; entry.byte_len as usize];
        // SAFETY: `alloc.ptr` is live and has size >= `entry.byte_len`.
        unsafe {
            pool.download_ptr_sync(alloc.ptr.cast_const(), &mut out)?;
        }
        Ok(out)
    }

    /// Leases a `ResidentVram` tile (promoting from Tier-1/Tier-2 if needed), pinning it
    /// for the lifetime of the returned [`VramTileLease`] and unpinning automatically on `Drop`.
    ///
    /// Returns `Ok(None)` when Tier-0 CUDA VRAM is inactive.
    pub fn lease_vram_tile(&mut self, tile: TileId) -> Result<Option<VramTileLease<'_>>> {
        if !self.stats.cuda_active {
            return Ok(None);
        }
        self.promote_to_vram(tile)?;
        self.try_lease_resident_vram(tile)
    }

    /// Leases `tile` ONLY if it is already resident in Tier-0 VRAM (zero promotion/eviction).
    pub fn try_lease_resident_vram(&mut self, tile: TileId) -> Result<Option<VramTileLease<'_>>> {
        let Some(alloc) = self.vram_tiles.get(&tile) else {
            return Ok(None);
        };
        let entry = self.lookup_entry(tile)?;
        let Some(pool) = self.vram_pool.as_ref() else {
            return Ok(None);
        };
        let device_ptr = alloc.ptr.cast_const();
        let stream = pool.stream();
        self.page_table.pin(tile)?;
        Ok(Some(VramTileLease {
            engine: self,
            tile,
            device_ptr,
            byte_len: entry.byte_len as usize,
            stream,
        }))
    }
}

impl Drop for VtmEngine {
    fn drop(&mut self) {
        if let Some(pool) = self.vram_pool.as_mut() {
            for (_, alloc) in self.vram_tiles.drain() {
                // SAFETY: Every entry in `vram_tiles` was allocated by `pool`.
                unsafe {
                    pool.free_tile(alloc.ptr, alloc.padded_len);
                }
            }
        }
    }
}

/// Lifetime-safe RAII guard over a pinned Tier-0 CUDA VRAM tile.
///
/// While alive, `VtmEngine` is borrowed mutably and the tile's `pin_count >= 1`, statically
/// preventing eviction or slot reuse until `Drop` automatically unpins the tile.
pub struct VramTileLease<'a> {
    engine: &'a mut VtmEngine,
    tile: TileId,
    device_ptr: *const c_void,
    byte_len: usize,
    stream: *mut c_void,
}

impl std::fmt::Debug for VramTileLease<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VramTileLease")
            .field("tile", &self.tile)
            .field("byte_len", &self.byte_len)
            .finish_non_exhaustive()
    }
}

impl VramTileLease<'_> {
    pub const fn tile_id(&self) -> TileId {
        self.tile
    }

    pub const fn device_ptr(&self) -> *const c_void {
        self.device_ptr
    }

    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub const fn stream(&self) -> *mut c_void {
        self.stream
    }

    /// Returns a bounds-checked device pointer to `offset..offset+len` within this tile.
    pub fn sub_device_ptr(&self, offset: usize, len: usize) -> Result<*const c_void> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| MoelithError::InvalidArg("VRAM sub-slice overflow".into()))?;
        if end > self.byte_len {
            return Err(MoelithError::InvalidArg(format!(
                "VRAM sub-slice {offset}..{end} exceeds tile byte_len {}",
                self.byte_len
            )));
        }
        // SAFETY: `offset <= end <= self.byte_len`, strictly within the pinned VRAM allocation.
        let ptr = unsafe { self.device_ptr.cast::<u8>().add(offset).cast::<c_void>() };
        Ok(ptr)
    }
}

impl Drop for VramTileLease<'_> {
    fn drop(&mut self) {
        let _ = self.engine.page_table.unpin(self.tile);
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
