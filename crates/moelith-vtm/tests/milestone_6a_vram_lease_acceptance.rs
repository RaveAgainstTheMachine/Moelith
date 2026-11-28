//! Independent zero-mock acceptance tests for Phase 6 (`v0.6.0`) `VramTileLease` & `VramBytePool`
//! (`AGENTS.md` §4).

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use moelith_core::{
    MemoryTier, MoelithError, QuantType, SliceKind, TILE_ALIGNMENT, TileId, align_up,
};
use moelith_format::{TileInput, write_mlt};
use moelith_vtm::cuda::{CudaRuntime, VramBytePool};
use moelith_vtm::{ResidencyState, TierBudgets, VirtualTensorPager, VtmConfig, VtmEngine};
use sha2::{Digest, Sha256};

fn make_payload(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_mul(37).wrapping_add((i & 0xFF) as u8) ^ (((i >> 8) & 0xFF) as u8))
        .collect()
}

fn write_heterogeneous_mlt(
    path: &Path,
    sizes: &[usize],
) -> (Vec<TileId>, Vec<Vec<u8>>, Vec<usize>) {
    let align = u64::from(TILE_ALIGNMENT);
    let mut ids = Vec::with_capacity(sizes.len());
    let mut payloads = Vec::with_capacity(sizes.len());
    let mut padded_lens = Vec::with_capacity(sizes.len());
    let mut digests = Vec::with_capacity(sizes.len());

    for (idx, &sz) in sizes.iter().enumerate() {
        let id = TileId::new(0, idx as u16, SliceKind::Base);
        let data = make_payload((idx as u8).wrapping_add(1), sz);
        let digest: [u8; 32] = Sha256::digest(&data).into();
        let padded = align_up(sz as u64, align).expect("align_up") as usize;
        ids.push(id);
        payloads.push(data);
        padded_lens.push(padded);
        digests.push(digest);
    }

    let inputs: Vec<TileInput<'_>> = ids
        .iter()
        .zip(payloads.iter().zip(digests.iter()))
        .map(|(&id, (data, &sha256))| TileInput {
            layer_id: id.layer_id,
            expert_id: id.expert_id,
            slice_kind: SliceKind::Base,
            quant_type: QuantType::Q4K,
            data: data.as_slice(),
            sha256,
        })
        .collect();

    let mut file = File::create(path).expect("create test mlt");
    write_mlt(&mut file, r#"{"arch":"test_vram_lease"}"#, &inputs).expect("write_mlt");
    file.flush().expect("flush test mlt");

    (ids, payloads, padded_lens)
}

fn verify_cpu_lease_returns_none(mlt_path: &Path, tile: TileId, tile_padded: usize) {
    let mut cpu_engine = VtmEngine::open(
        mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: 0,
                ram_bytes: 4 * tile_padded,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: false,
            try_mlock: false,
        },
    )
    .expect("open CPU VtmEngine");
    assert!(!cpu_engine.stats().cuda_active);
    assert!(
        cpu_engine
            .lease_vram_tile(tile)
            .expect("CPU lease_vram_tile must return Ok(None)")
            .is_none()
    );
    assert!(
        cpu_engine
            .try_lease_resident_vram(tile)
            .expect("CPU try_lease_resident_vram must return Ok(None)")
            .is_none()
    );
}

fn verify_single_tile_lease_and_bounds(
    mlt_path: &Path,
    ids: &[TileId],
    payloads: &[Vec<u8>],
    tile_padded: usize,
) -> bool {
    let mut engine = VtmEngine::open(
        mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: tile_padded,
                ram_bytes: 4 * tile_padded,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: true,
            try_mlock: false,
        },
    )
    .expect("open 1-tile VRAM VtmEngine");

    if !engine.stats().cuda_active {
        return false;
    }

    {
        let lease = engine
            .lease_vram_tile(ids[0])
            .expect("lease_vram_tile(t0) must succeed")
            .expect("CUDA active must yield Some(VramTileLease)");
        assert_eq!(lease.tile_id(), ids[0]);
        assert_eq!(lease.byte_len(), payloads[0].len());
        assert!(!lease.device_ptr().is_null());
        assert!(!lease.stream().is_null());

        let base_ptr = lease
            .sub_device_ptr(0, 64)
            .expect("valid start sub_device_ptr must succeed");
        assert_eq!(base_ptr, lease.device_ptr());
        let tail_ptr = lease
            .sub_device_ptr(lease.byte_len() - 64, 64)
            .expect("valid tail sub_device_ptr must succeed");
        assert_ne!(tail_ptr, base_ptr);
        assert!(lease.sub_device_ptr(lease.byte_len(), 0).is_ok());

        assert!(matches!(
            lease.sub_device_ptr(lease.byte_len() - 10, 11),
            Err(MoelithError::InvalidArg(_))
        ));
        assert!(matches!(
            lease.sub_device_ptr(lease.byte_len(), 1),
            Err(MoelithError::InvalidArg(_))
        ));
        assert!(matches!(
            lease.sub_device_ptr(usize::MAX - 4, 8),
            Err(MoelithError::InvalidArg(_))
        ));
    }

    // `lease` dropped: t0 is unpinned so t1 can evict t0 in a 1-tile pool.
    {
        let lease1 = engine
            .lease_vram_tile(ids[1])
            .expect("lease_vram_tile(t1) after dropping t0 lease must succeed")
            .expect("Some(lease1)");
        assert_eq!(lease1.tile_id(), ids[1]);
    }
    assert!(engine.stats().vram_evictions >= 1);
    assert_eq!(engine.residency(ids[1]), ResidencyState::ResidentVram);
    assert_ne!(engine.residency(ids[0]), ResidencyState::ResidentVram);
    assert_eq!(
        engine.readback_vram(ids[1]).expect("readback t1"),
        payloads[1]
    );
    true
}

fn verify_two_tile_pin_and_lease_guard(
    mlt_path: &Path,
    ids: &[TileId],
    payloads: &[Vec<u8>],
    tile_padded: usize,
) {
    let mut engine = VtmEngine::open(
        mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: 2 * tile_padded,
                ram_bytes: 4 * tile_padded,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: true,
            try_mlock: false,
        },
    )
    .expect("open 2-tile VRAM VtmEngine");

    engine.promote_to_vram(ids[0]).expect("promote t0");
    engine.pin(ids[0]).expect("pin t0");

    {
        let lease1 = engine
            .lease_vram_tile(ids[1])
            .expect("lease t1")
            .expect("Some(lease1)");
        assert_eq!(lease1.tile_id(), ids[1]);
    }
    assert_eq!(engine.residency(ids[0]), ResidencyState::ResidentVram);
    assert_eq!(engine.residency(ids[1]), ResidencyState::ResidentVram);

    // Loading t2 must evict unpinned t1 (not pinned t0).
    {
        let lease2 = engine
            .lease_vram_tile(ids[2])
            .expect("lease t2 must evict unpinned t1")
            .expect("Some(lease2)");
        assert_eq!(lease2.tile_id(), ids[2]);
    }
    assert_eq!(engine.residency(ids[0]), ResidencyState::ResidentVram);
    assert_eq!(engine.residency(ids[2]), ResidencyState::ResidentVram);
    assert_ne!(engine.residency(ids[1]), ResidencyState::ResidentVram);

    // Pin t2 too -> all 2 VRAM slots pinned -> leasing t3 must return OOM(Vram).
    engine.pin(ids[2]).expect("pin t2");
    let oom_err = engine
        .lease_vram_tile(ids[3])
        .expect_err("all VRAM tiles pinned must fail with OutOfMemory(Vram)");
    assert!(matches!(
        oom_err,
        MoelithError::OutOfMemory {
            tier: MemoryTier::Vram,
            ..
        }
    ));

    engine.unpin(ids[0]).expect("unpin t0");
    {
        let lease3 = engine
            .lease_vram_tile(ids[3])
            .expect("lease t3 after unpinning t0 must succeed")
            .expect("Some(lease3)");
        assert_eq!(lease3.tile_id(), ids[3]);
    }
    assert_eq!(engine.residency(ids[3]), ResidencyState::ResidentVram);
    assert_ne!(engine.residency(ids[0]), ResidencyState::ResidentVram);
    assert_eq!(
        engine.readback_vram(ids[3]).expect("readback t3"),
        payloads[3]
    );
    engine.unpin(ids[2]).expect("unpin t2");
}

#[test]
fn vram_tile_lease_raii_bounds_and_unpin_on_drop() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("milestone_6a_lease");
    std::fs::create_dir_all(&dir).expect("create tmpdir");
    let mlt_path = dir.join("lease_acceptance.mlt");

    let sizes = [5_000, 5_000, 5_000, 5_000];
    let (ids, payloads, padded_lens) = write_heterogeneous_mlt(&mlt_path, &sizes);
    let tile_padded = padded_lens[0];
    assert_eq!(tile_padded, 8_192);

    verify_cpu_lease_returns_none(&mlt_path, ids[0], tile_padded);
    if !verify_single_tile_lease_and_bounds(&mlt_path, &ids, &payloads, tile_padded) {
        return;
    }
    verify_two_tile_pin_and_lease_guard(&mlt_path, &ids, &payloads, tile_padded);
}

fn verify_direct_vram_byte_pool(budget: usize) {
    let Some(rt) = CudaRuntime::try_load() else {
        return;
    };
    let mut pool = VramBytePool::new(rt, budget).expect("create VramBytePool");
    assert_eq!(pool.budget_bytes(), budget);
    assert_eq!(pool.used_bytes(), 0);

    let large_data = make_payload(0xAA, 20_000);
    let small_data = make_payload(0x55, 5_000);

    let large_ptr = pool
        .alloc_and_upload_sync(20_480, &large_data)
        .expect("alloc large tile within 24,576 B budget");
    assert_eq!(pool.used_bytes(), 20_480);

    let oom = pool
        .alloc_and_upload_sync(8_192, &small_data)
        .expect_err("exceeding VramBytePool budget must fail");
    assert!(matches!(
        oom,
        MoelithError::OutOfMemory {
            tier: MemoryTier::Vram,
            requested: 8_192
        }
    ));
    assert_eq!(pool.used_bytes(), 20_480);

    // SAFETY: `large_ptr` was allocated by `pool` with `20_480` bytes.
    unsafe { pool.free_tile(large_ptr, 20_480) };
    assert_eq!(pool.used_bytes(), 0);

    let s1 = pool.alloc_and_upload_sync(8_192, &small_data).expect("s1");
    let s2 = pool.alloc_and_upload_sync(8_192, &small_data).expect("s2");
    assert_eq!(pool.used_bytes(), 16_384);

    let mut roundtrip = vec![0u8; 5_000];
    // SAFETY: `s2` holds at least 5,000 uploaded bytes.
    unsafe { pool.download_ptr_sync(s2.cast_const(), &mut roundtrip) }.expect("download_ptr_sync");
    assert_eq!(roundtrip, small_data);

    // SAFETY: `s1` and `s2` were allocated by `pool` with `8_192` bytes each.
    unsafe {
        pool.free_tile(s1, 8_192);
        pool.free_tile(s2, 8_192);
    }
    assert_eq!(pool.used_bytes(), 0);
}

#[test]
fn vram_byte_pool_heterogeneous_eviction_and_budget_compliance() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("milestone_6a_byte_pool");
    std::fs::create_dir_all(&dir).expect("create tmpdir");
    let mlt_path = dir.join("hetero_vram.mlt");

    // 1 large tile (20,000 B -> 20,480 padded) + 4 small tiles (5,000 B -> 8,192 padded each).
    let sizes = [20_000, 5_000, 5_000, 5_000, 5_000];
    let (ids, payloads, padded_lens) = write_heterogeneous_mlt(&mlt_path, &sizes);
    assert_eq!(padded_lens[0], 20_480);
    assert_eq!(padded_lens[1], 8_192);

    let budget = 24_576usize;
    let mut engine = VtmEngine::open(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: budget,
                ram_bytes: 128 * 1024,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: true,
            try_mlock: false,
        },
    )
    .expect("open heterogeneous VtmEngine");

    if !engine.stats().cuda_active {
        return;
    }

    verify_direct_vram_byte_pool(budget);

    engine.promote_to_vram(ids[0]).expect("promote large tile");
    assert_eq!(engine.residency(ids[0]), ResidencyState::ResidentVram);
    assert_eq!(
        engine.readback_vram(ids[0]).expect("readback large"),
        payloads[0]
    );

    // 20,480 + 8,192 > 24,576 -> MUST evict large tile.
    engine.promote_to_vram(ids[1]).expect("promote small 1");
    assert!(engine.stats().vram_evictions >= 1);
    assert_ne!(engine.residency(ids[0]), ResidencyState::ResidentVram);
    assert_eq!(engine.residency(ids[1]), ResidencyState::ResidentVram);

    // 3 * 8,192 = 24,576 fits without eviction.
    let ev_before_23 = engine.stats().vram_evictions;
    engine.promote_to_vram(ids[2]).expect("promote small 2");
    engine.promote_to_vram(ids[3]).expect("promote small 3");
    assert_eq!(engine.stats().vram_evictions, ev_before_23);

    engine.promote_to_vram(ids[4]).expect("promote small 4");
    assert!(engine.stats().vram_evictions > ev_before_23);

    // Reloading large tile (20,480 B) must evict all 3 resident small tiles.
    let ev_before_large = engine.stats().vram_evictions;
    {
        let lease_large = engine
            .lease_vram_tile(ids[0])
            .expect("re-lease large tile")
            .expect("Some(lease_large)");
        assert_eq!(lease_large.byte_len(), payloads[0].len());
    }
    assert!(engine.stats().vram_evictions >= ev_before_large + 3);
    assert_eq!(engine.residency(ids[0]), ResidencyState::ResidentVram);
    assert_eq!(
        engine.readback_vram(ids[0]).expect("readback large again"),
        payloads[0]
    );
    let resident_small = (1..=4)
        .filter(|&i| engine.residency(ids[i]) == ResidencyState::ResidentVram)
        .count();
    assert_eq!(resident_small, 0);
}
