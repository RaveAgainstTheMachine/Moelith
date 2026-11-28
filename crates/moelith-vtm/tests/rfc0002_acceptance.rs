use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use moelith_core::{MemoryTier, MoelithError, QuantType, SliceKind, TileId};
use moelith_format::{TileInput, write_mlt};
use moelith_vtm::{
    IoBackendKind, ResidencyState, TierBudgets, VirtualTensorPager, VtmConfig, VtmEngine,
};
use sha2::{Digest, Sha256};

const TILE_PAYLOAD_LEN: usize = 5000;
const SLOT_BYTES: usize = 8192;

fn make_payload(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            seed.wrapping_mul(41)
                .wrapping_add((i & 0xFF) as u8)
                .wrapping_add(((i >> 8) & 0xFF) as u8)
        })
        .collect()
}

fn write_test_mlt(path: &PathBuf, count: u16) -> (Vec<TileId>, Vec<Vec<u8>>, Vec<[u8; 32]>) {
    let mut ids = Vec::with_capacity(usize::from(count));
    let mut payloads = Vec::with_capacity(usize::from(count));
    let mut digests = Vec::with_capacity(usize::from(count));

    for idx in 0..count {
        let id = TileId::new(0, idx, SliceKind::Base);
        let data = make_payload((idx as u8).wrapping_add(1), TILE_PAYLOAD_LEN);
        let digest: [u8; 32] = Sha256::digest(&data).into();
        ids.push(id);
        payloads.push(data);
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
    write_mlt(&mut file, r#"{"arch":"test_moe"}"#, &inputs).expect("write_mlt");
    file.flush().expect("flush test mlt");

    (ids, payloads, digests)
}

fn verify_prefetch_and_ram_pin_guard(engine: &mut VtmEngine, ids: &[TileId], payloads: &[Vec<u8>]) {
    // 1. Deduplicated batched prefetch + exact byte parity.
    let loaded = engine
        .prefetch_batch_to_ram(&[ids[0], ids[1], ids[0], ids[2], ids[1]])
        .expect("prefetch_batch_to_ram must succeed");
    assert_eq!(loaded, 3);
    assert!(engine.stats().dedup_skips >= 2);
    assert_eq!(engine.stats().nvme_reads, 3);

    for idx in 0..3 {
        let bytes = engine.load_to_ram(ids[idx]).expect("RAM hit");
        assert_eq!(bytes, payloads[idx].as_slice());
    }
    assert_eq!(engine.stats().ram_hits, 3);

    // 2. Pin-count guard + eviction on Tier-1 RAM (3 slots).
    engine.pin(ids[0]).expect("pin t0");
    engine.pin(ids[1]).expect("pin t1");
    engine.pin(ids[2]).expect("pin t2");

    let ram_oom = engine
        .load_to_ram(ids[3])
        .expect_err("all 3 RAM slots pinned must return OutOfMemory");
    assert!(
        matches!(
            ram_oom,
            MoelithError::OutOfMemory {
                tier: MemoryTier::Ram,
                ..
            }
        ),
        "expected OutOfMemory(Ram), got {ram_oom:?}"
    );

    engine.unpin(ids[1]).expect("unpin t1");
    let t3_bytes = engine
        .load_to_ram(ids[3])
        .expect("loading t3 after unpinning t1 must succeed");
    assert_eq!(t3_bytes, payloads[3].as_slice());
    assert!(engine.stats().ram_evictions >= 1);
    assert_eq!(engine.residency(ids[1]), ResidencyState::ColdOnDisk);
    assert_eq!(engine.residency(ids[3]), ResidencyState::ResidentRam);

    engine.unpin(ids[0]).expect("unpin t0");
    engine.unpin(ids[2]).expect("unpin t2");
}

fn verify_wtinylfu_and_cuda_vram(engine: &mut VtmEngine, ids: &[TileId], payloads: &[Vec<u8>]) {
    // W-TinyLFU eviction with all slots unpinned: warm t0 and t2, keep t3 cold -> loading t4 evicts t3.
    let _ = engine.load_to_ram(ids[0]).expect("warm t0");
    let _ = engine.load_to_ram(ids[0]).expect("warm t0 again");
    let _ = engine.load_to_ram(ids[2]).expect("warm t2");
    let _ = engine.load_to_ram(ids[2]).expect("warm t2 again");
    let t4_bytes = engine.load_to_ram(ids[4]).expect("load t4");
    assert_eq!(t4_bytes, payloads[4].as_slice());
    assert_eq!(engine.residency(ids[3]), ResidencyState::ColdOnDisk);
    assert_eq!(engine.residency(ids[0]), ResidencyState::ResidentRam);
    assert_eq!(engine.residency(ids[2]), ResidencyState::ResidentRam);
    assert_eq!(engine.residency(ids[4]), ResidencyState::ResidentRam);

    // Real CUDA Tier-0 VRAM (2 slots): pin guard, eviction, and readback_vram parity.
    if engine.stats().cuda_active {
        assert_eq!(engine.stats().vram_slots, 2);

        engine.promote_to_vram(ids[0]).expect("promote t0");
        engine.pin(ids[0]).expect("pin t0 in vram");
        engine.promote_to_vram(ids[2]).expect("promote t2");
        engine.pin(ids[2]).expect("pin t2 in vram");

        assert_eq!(
            engine.readback_vram(ids[0]).expect("readback t0"),
            payloads[0]
        );
        assert_eq!(
            engine.readback_vram(ids[2]).expect("readback t2"),
            payloads[2]
        );

        let vram_oom = engine
            .promote_to_vram(ids[3])
            .expect_err("all 2 VRAM slots pinned must return OutOfMemory");
        assert!(
            matches!(
                vram_oom,
                MoelithError::OutOfMemory {
                    tier: MemoryTier::Vram,
                    ..
                }
            ),
            "expected OutOfMemory(Vram), got {vram_oom:?}"
        );

        engine.unpin(ids[0]).expect("unpin t0 in vram");
        engine
            .promote_to_vram(ids[3])
            .expect("promoting t3 after unpinning t0 must succeed");
        assert!(engine.stats().vram_evictions >= 1);
        assert_eq!(engine.residency(ids[3]), ResidencyState::ResidentVram);
        assert_ne!(engine.residency(ids[0]), ResidencyState::ResidentVram);
        assert_eq!(
            engine.readback_vram(ids[3]).expect("readback t3"),
            payloads[3]
        );

        engine.unpin(ids[2]).expect("unpin t2 in vram");
    }
}

#[test]
fn vtm_io_uring_eviction_pin_guard_and_cuda_parity() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("rfc0002_acceptance");
    std::fs::create_dir_all(&dir).expect("create tmpdir");
    let mlt_path = dir.join("vtm_acceptance.mlt");

    let (ids, payloads, _digests) = write_test_mlt(&mlt_path, 5);

    let mut engine = VtmEngine::open(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: 2 * SLOT_BYTES,
                ram_bytes: 3 * SLOT_BYTES,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: true,
            try_mlock: false,
        },
    )
    .expect("VtmEngine::open must succeed");

    let init_stats = engine.stats();
    eprintln!(
        "VTM stats: io_backend={:?}, cuda_active={}, ram_slots={}, vram_slots={}",
        init_stats.io_backend, init_stats.cuda_active, init_stats.ram_slots, init_stats.vram_slots
    );
    assert_eq!(init_stats.ram_slots, 3);
    if cfg!(target_os = "linux") {
        assert_eq!(
            init_stats.io_backend,
            IoBackendKind::IoUringDirect,
            "CARGO_TARGET_TMPDIR on Linux NVMe must select IoUringDirect"
        );
    }

    verify_prefetch_and_ram_pin_guard(&mut engine, &ids, &payloads);
    verify_wtinylfu_and_cuda_vram(&mut engine, &ids, &payloads);
}

#[test]
fn vtm_detects_nvme_checksum_corruption() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("rfc0002_corruption");
    std::fs::create_dir_all(&dir).expect("create tmpdir");
    let mlt_path = dir.join("corrupt_vtm.mlt");

    let (ids, _payloads, _digests) = write_test_mlt(&mlt_path, 2);

    // Flip 1 byte in tile 0 payload on disk.
    let engine_probe = VtmEngine::open(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: 0,
                ram_bytes: 2 * SLOT_BYTES,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: false,
            try_mlock: false,
        },
    )
    .expect("open probe engine");
    let tile0_entry = engine_probe.index().tiles[0];
    drop(engine_probe);

    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&mlt_path)
            .expect("open corrupt_vtm.mlt");
        let flip_pos = tile0_entry.file_offset + 123;
        let mut byte = [0u8; 1];
        f.seek(SeekFrom::Start(flip_pos)).expect("seek");
        f.read_exact(&mut byte).expect("read");
        byte[0] ^= 0x5A;
        f.seek(SeekFrom::Start(flip_pos)).expect("seek");
        f.write_all(&byte).expect("write");
        f.flush().expect("flush");
    }

    let mut engine = VtmEngine::open(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: 0,
                ram_bytes: 2 * SLOT_BYTES,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: false,
            try_mlock: false,
        },
    )
    .expect("open corrupted mlt in VtmEngine");

    let err = engine
        .load_to_ram(ids[0])
        .expect_err("corrupted NVMe tile must fail checksum verification");
    assert!(
        matches!(err, MoelithError::ChecksumMismatch { tile } if tile == ids[0]),
        "expected ChecksumMismatch for {:?}, got {err:?}",
        ids[0]
    );
}

#[test]
fn vtm_batched_prefetch_eviction_pin_shrink_and_batch_corruption() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("rfc0002_batched_prefetch");
    std::fs::create_dir_all(&dir).expect("create tmpdir");
    let mlt_path = dir.join("batched_prefetch.mlt");

    let (ids, payloads, _digests) = write_test_mlt(&mlt_path, 8);

    let mut engine = VtmEngine::open(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: 0,
                ram_bytes: 4 * SLOT_BYTES,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: false,
            try_mlock: false,
        },
    )
    .expect("open VtmEngine");

    // Load 4 tiles in one batched io_uring submission and verify exact byte parity.
    let loaded = engine
        .prefetch_batch_to_ram(&ids[0..4])
        .expect("batched prefetch of 4 tiles");
    assert_eq!(loaded, 4);
    for idx in 0..4 {
        assert_eq!(
            engine.load_to_ram(ids[idx]).expect("hit"),
            payloads[idx].as_slice()
        );
    }

    // Pin 2 tiles so only 2 slots remain evictable, then request 4 cold tiles:
    // batch must shrink to 2 tiles without error and keep pinned tiles resident.
    engine.pin(ids[0]).expect("pin 0");
    engine.pin(ids[1]).expect("pin 1");
    let loaded_partial = engine
        .prefetch_batch_to_ram(&ids[4..8])
        .expect("partial batched prefetch under pin pressure");
    assert_eq!(loaded_partial, 2);
    assert_eq!(engine.residency(ids[0]), ResidencyState::ResidentRam);
    assert_eq!(engine.residency(ids[1]), ResidencyState::ResidentRam);
    assert_eq!(
        engine.load_to_ram(ids[4]).expect("hit 4"),
        payloads[4].as_slice()
    );
    assert_eq!(
        engine.load_to_ram(ids[5]).expect("hit 5"),
        payloads[5].as_slice()
    );
    engine.unpin(ids[0]).expect("unpin 0");
    engine.unpin(ids[1]).expect("unpin 1");
}

#[test]
fn vtm_prefetch_batch_detects_checksum_corruption_in_third_tile() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("rfc0002_batch_corruption");
    std::fs::create_dir_all(&dir).expect("create tmpdir");
    let mlt_path = dir.join("batch_corrupt.mlt");

    let (ids, _payloads, _digests) = write_test_mlt(&mlt_path, 4);

    let probe = VtmEngine::open(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: 0,
                ram_bytes: 4 * SLOT_BYTES,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: false,
            try_mlock: false,
        },
    )
    .expect("open probe engine");
    let tile2_entry = probe.index().tiles[2];
    drop(probe);

    // Flip 1 byte in the 3rd tile's payload on disk.
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&mlt_path)
            .expect("open batch_corrupt.mlt");
        let flip_pos = tile2_entry.file_offset + 77;
        let mut byte = [0u8; 1];
        f.seek(SeekFrom::Start(flip_pos)).expect("seek");
        f.read_exact(&mut byte).expect("read");
        byte[0] ^= 0x3C;
        f.seek(SeekFrom::Start(flip_pos)).expect("seek");
        f.write_all(&byte).expect("write");
        f.flush().expect("flush");
    }

    let mut engine = VtmEngine::open(
        &mlt_path,
        VtmConfig {
            budgets: TierBudgets {
                vram_bytes: 0,
                ram_bytes: 4 * SLOT_BYTES,
            },
            slot_bytes: None,
            verify_checksums: true,
            enable_cuda: false,
            try_mlock: false,
        },
    )
    .expect("open corrupted mlt in VtmEngine");

    let err = engine
        .prefetch_batch_to_ram(&ids[0..4])
        .expect_err("corrupted 3rd tile in 4-tile batch must fail checksum verification");
    assert!(
        matches!(err, MoelithError::ChecksumMismatch { tile } if tile == ids[2]),
        "expected ChecksumMismatch for {:?}, got {err:?}",
        ids[2]
    );
    assert_eq!(engine.residency(ids[2]), ResidencyState::ColdOnDisk);
}
