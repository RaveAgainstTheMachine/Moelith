//! RFC-0002 4-Tier Virtual Tensor Memory (VTM) pager types, residency state machine, and traits.

use std::collections::HashMap;

use moelith_core::{MemoryTier, MoelithError, Result, TileId};

/// Hard byte budgets per physical tier (RFC-0002).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierBudgets {
    pub vram_bytes: usize,
    pub ram_bytes: usize,
}

/// Tile residency state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidencyState {
    ColdOnDisk,
    LoadingToRam,
    ResidentRam,
    LoadingToVram,
    ResidentVram,
}

/// Bookkeeping record for a tracked tensor tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageEntry {
    pub state: ResidencyState,
    pub pin_count: u32,
    pub byte_len: usize,
    pub hits: u64,
}

/// Core async-ready trait implemented by hardware-specific VTM backends (CUDA + `io_uring` / Metal).
pub trait VirtualTensorPager {
    fn residency(&self, tile: TileId) -> ResidencyState;
    fn prefetch(&mut self, tile: TileId, target: MemoryTier) -> Result<()>;
    fn pin(&mut self, tile: TileId) -> Result<()>;
    fn unpin(&mut self, tile: TileId) -> Result<()>;
}

/// Deterministic page-table tracker enforcing pin-count eviction invariants (RFC-0002 §3).
#[derive(Debug, Default)]
pub struct PageTable {
    entries: HashMap<TileId, PageEntry>,
}

impl PageTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_resident(&mut self, tile: TileId, tier: MemoryTier, byte_len: usize) {
        let state = match tier {
            MemoryTier::Vram => ResidencyState::ResidentVram,
            MemoryTier::Ram => ResidencyState::ResidentRam,
            MemoryTier::Nvme | MemoryTier::Mesh => ResidencyState::ColdOnDisk,
        };
        self.entries.insert(
            tile,
            PageEntry {
                state,
                pin_count: 0,
                byte_len,
                hits: 1,
            },
        );
    }

    pub fn state(&self, tile: TileId) -> ResidencyState {
        self.entries
            .get(&tile)
            .map_or(ResidencyState::ColdOnDisk, |e| e.state)
    }

    pub fn pin(&mut self, tile: TileId) -> Result<()> {
        let entry = self
            .entries
            .get_mut(&tile)
            .ok_or_else(|| MoelithError::InvalidArg(format!("tile not tracked: {tile:?}")))?;
        entry.pin_count = entry
            .pin_count
            .checked_add(1)
            .ok_or_else(|| MoelithError::InvalidArg("pin_count overflow".into()))?;
        entry.hits += 1;
        Ok(())
    }

    pub fn unpin(&mut self, tile: TileId) -> Result<()> {
        let entry = self
            .entries
            .get_mut(&tile)
            .ok_or_else(|| MoelithError::InvalidArg(format!("tile not tracked: {tile:?}")))?;
        if entry.pin_count == 0 {
            return Err(MoelithError::InvalidArg(format!(
                "cannot unpin tile with pin_count == 0: {tile:?}"
            )));
        }
        entry.pin_count -= 1;
        Ok(())
    }

    /// Picks the lowest-hit unpinned eviction candidate in `tier`. Never evicts pinned tiles.
    pub fn select_eviction_victim(&self, tier: MemoryTier) -> Option<TileId> {
        let wanted = match tier {
            MemoryTier::Vram => ResidencyState::ResidentVram,
            MemoryTier::Ram => ResidencyState::ResidentRam,
            MemoryTier::Nvme | MemoryTier::Mesh => return None,
        };
        self.entries
            .iter()
            .filter(|(_, e)| e.state == wanted && e.pin_count == 0)
            .min_by_key(|(_, e)| e.hits)
            .map(|(id, _)| *id)
    }
}

#[cfg(test)]
mod tests {
    use moelith_core::SliceKind;

    use super::*;

    #[test]
    fn pinned_tiles_are_never_evicted() {
        let mut pt = PageTable::new();
        let t0 = TileId::new(0, 0, SliceKind::Base);
        let t1 = TileId::new(0, 1, SliceKind::Base);
        pt.insert_resident(t0, MemoryTier::Vram, 4096);
        pt.insert_resident(t1, MemoryTier::Vram, 4096);

        pt.pin(t0).unwrap();
        assert_eq!(pt.select_eviction_victim(MemoryTier::Vram), Some(t1));

        pt.pin(t1).unwrap();
        assert_eq!(pt.select_eviction_victim(MemoryTier::Vram), None);

        pt.unpin(t0).unwrap();
        assert_eq!(pt.select_eviction_victim(MemoryTier::Vram), Some(t0));
    }
}
