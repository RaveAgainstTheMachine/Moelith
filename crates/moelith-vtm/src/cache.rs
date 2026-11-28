//! W-TinyLFU frequency sketch for Tier-0 VRAM and Tier-1 RAM victim selection.

use moelith_core::TileId;

const CMS_ROWS: usize = 4;
const CMS_COLS: usize = 256;
const MAX_COUNTER: u8 = 15;

/// Compact 4-bit Count-Min Sketch with periodic halving (W-TinyLFU).
#[derive(Debug, Clone)]
pub struct WTinyLfuSketch {
    counters: [[u8; CMS_COLS]; CMS_ROWS],
    additions: u64,
    reset_threshold: u64,
}

impl WTinyLfuSketch {
    pub const fn new(reset_threshold: u64) -> Self {
        Self {
            counters: [[0u8; CMS_COLS]; CMS_ROWS],
            additions: 0,
            reset_threshold: if reset_threshold == 0 {
                1024
            } else {
                reset_threshold
            },
        }
    }

    /// Records a tile access, incrementing its 4-bit saturating frequency estimate.
    pub fn record_access(&mut self, tile: TileId) {
        let key = tile_hash_key(tile);
        for (row, counters_row) in self.counters.iter_mut().enumerate() {
            let col = hash_row(key, row);
            let slot = &mut counters_row[col];
            if *slot < MAX_COUNTER {
                *slot += 1;
            }
        }
        self.additions += 1;
        if self.additions >= self.reset_threshold {
            self.halve();
            self.additions = 0;
        }
    }

    /// Estimates recent access frequency for `tile` (`0..=15`).
    pub fn estimate(&self, tile: TileId) -> u8 {
        let key = tile_hash_key(tile);
        let mut min_val = MAX_COUNTER;
        for (row, counters_row) in self.counters.iter().enumerate() {
            let col = hash_row(key, row);
            min_val = min_val.min(counters_row[col]);
        }
        min_val
    }

    fn halve(&mut self) {
        for row in &mut self.counters {
            for c in row.iter_mut() {
                *c >>= 1;
            }
        }
    }
}

const fn tile_hash_key(tile: TileId) -> u64 {
    ((tile.layer_id as u64) << 24) | ((tile.expert_id as u64) << 8) | (tile.slice_kind as u64)
}

const fn hash_row(key: u64, row: usize) -> usize {
    const SEEDS: [u64; CMS_ROWS] = [
        0x9E37_79B9_7F4A_7C15,
        0xBF58_476D_1CE4_E5B9,
        0x94D0_49BB_1331_11EB,
        0xD6E8_FEB8_6659_FD93,
    ];
    let mut x = key.wrapping_add(SEEDS[row]);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x as usize) & (CMS_COLS - 1)
}
