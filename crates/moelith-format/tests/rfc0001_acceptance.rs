use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use moelith_core::{MoelithError, QuantType, SliceKind, TILE_ALIGNMENT, TileId, align_up};
use moelith_format::{MltManifest, PackOptions, pack_gguf_to_mlt, verify_mlt_file};

struct GgufTensorSpec {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn deterministic_bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            seed.wrapping_mul(31)
                .wrapping_add((i & 0xFF) as u8)
                .wrapping_add(((i >> 8) & 0xFF) as u8)
        })
        .collect()
}

fn build_gguf_v3(path: &PathBuf, alignment: u32, tensors: &[GgufTensorSpec]) {
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes()); // GGUF v3
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&3u64.to_le_bytes()); // metadata_kv_count

    // KV 1: general.architecture = "qwen3_moe" (string type = 8)
    write_gguf_string(&mut header, "general.architecture");
    header.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_string(&mut header, "qwen3_moe");

    // KV 2: general.alignment (u32 type = 4)
    write_gguf_string(&mut header, "general.alignment");
    header.extend_from_slice(&4u32.to_le_bytes());
    header.extend_from_slice(&alignment.to_le_bytes());

    // KV 3: >64-element metadata array (type = 9, elem_type = 8 string, len = 72)
    write_gguf_string(&mut header, "tokenizer.ggml.tokens");
    header.extend_from_slice(&9u32.to_le_bytes());
    header.extend_from_slice(&8u32.to_le_bytes());
    header.extend_from_slice(&72u64.to_le_bytes());
    for idx in 0..72u32 {
        write_gguf_string(&mut header, &format!("tok_{idx:03}"));
    }

    let align = u64::from(alignment);
    let mut rel_offset = 0u64;
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        write_gguf_string(&mut header, &t.name);
        header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&t.ggml_type.to_le_bytes());
        header.extend_from_slice(&rel_offset.to_le_bytes());
        rel_offsets.push(rel_offset);
        rel_offset = align_up(rel_offset + t.data.len() as u64, align).expect("offset align");
    }

    let data_offset = align_up(header.len() as u64, align).expect("data_offset align");
    header.resize(data_offset as usize, 0);

    let mut file = File::create(path).expect("create temp gguf");
    file.write_all(&header).expect("write gguf header");

    let mut cursor = 0u64;
    for (t, &off) in tensors.iter().zip(&rel_offsets) {
        if off > cursor {
            let pad = vec![0u8; (off - cursor) as usize];
            file.write_all(&pad).expect("write gguf pad");
            cursor = off;
        }
        file.write_all(&t.data).expect("write gguf tensor data");
        cursor += t.data.len() as u64;
    }
    file.flush().expect("flush gguf");
}

fn sample_tensors() -> Vec<GgufTensorSpec> {
    // ggml_type: 0 = F32 (1 elem = 4B), 12 = Q4_K (256 elems = 144B)
    vec![
        GgufTensorSpec {
            name: "token_embd.weight".to_owned(),
            dims: vec![256, 4],
            ggml_type: 12,
            data: deterministic_bytes(1, 4 * 144),
        },
        GgufTensorSpec {
            name: "blk.0.attn_norm.weight".to_owned(),
            dims: vec![128],
            ggml_type: 0,
            data: deterministic_bytes(2, 128 * 4),
        },
        GgufTensorSpec {
            name: "blk.0.ffn_gate_inp.weight".to_owned(),
            dims: vec![128, 3],
            ggml_type: 0,
            data: deterministic_bytes(3, 128 * 3 * 4),
        },
        GgufTensorSpec {
            name: "blk.0.ffn_gate_exps.weight".to_owned(),
            // 3 experts, each 512 * 16 Q4_K = 2 * 144 * 16 = 4608B (> 4096B -> padded_len = 8192B)
            dims: vec![512, 16, 3],
            ggml_type: 12,
            data: deterministic_bytes(4, 3 * 4608),
        },
    ]
}

fn assert_packed_invariants(mlt_path: &PathBuf, tensors: &[GgufTensorSpec]) {
    let index = verify_mlt_file(mlt_path, true).expect("verify_mlt_file must pass");
    assert_eq!(index.tiles.len(), 6);

    let align = u64::from(TILE_ALIGNMENT);
    for entry in &index.tiles {
        assert_eq!(
            entry.file_offset % align,
            0,
            "tile offset must be 4KB aligned"
        );
        assert_eq!(
            entry.padded_len % align,
            0,
            "tile padded_len must be 4KB aligned"
        );
        assert!(entry.byte_len <= entry.padded_len);
    }

    let manifest: MltManifest =
        serde_json::from_str(&index.manifest_json).expect("manifest must be valid JSON");
    assert_eq!(manifest.arch, "qwen3_moe");
    assert_eq!(manifest.source_format, "gguf");
    assert_eq!(manifest.gguf_version, 3);
    assert_eq!(manifest.layer_count, 1);
    assert_eq!(manifest.expert_count, 3);
    // 5 weight tiles in manifest + 1 embedded SliceKind::Tokenizer tile in directory.
    assert_eq!(manifest.tiles.len() + 1, index.tiles.len());

    let mut mlt_file = File::open(mlt_path).expect("open mlt for parity check");
    let expert_src = &tensors[3].data;
    let per_expert = expert_src.len() / 3;
    assert_eq!(per_expert, 4608);

    for expert_id in 0..3u16 {
        let entry = index
            .tiles
            .iter()
            .find(|e| {
                e.layer_id == 0 && e.expert_id == expert_id && e.slice_kind == SliceKind::Base
            })
            .expect("expert tile entry must exist");
        assert_eq!(entry.quant_type, QuantType::Q4K);
        assert_eq!(entry.byte_len, per_expert as u64);
        assert_eq!(entry.padded_len, 8192);

        let mut actual = vec![0u8; per_expert];
        mlt_file
            .seek(SeekFrom::Start(entry.file_offset))
            .expect("seek expert tile");
        mlt_file.read_exact(&mut actual).expect("read expert tile");

        let start = usize::from(expert_id) * per_expert;
        let expected = &expert_src[start..start + per_expert];
        assert_eq!(
            actual, expected,
            "expert {expert_id} bytes must match source GGUF"
        );
    }

    // Verify layer 0 dense tile contains both F32 norms/router bytes verbatim.
    let dense_entry = index
        .tiles
        .iter()
        .find(|e| {
            e.layer_id == 0
                && e.expert_id == TileId::DENSE_EXPERT
                && e.slice_kind == SliceKind::Dense
        })
        .expect("layer 0 dense tile must exist");
    assert_eq!(dense_entry.quant_type, QuantType::F32);
    let mut dense_actual = vec![0u8; dense_entry.byte_len as usize];
    mlt_file
        .seek(SeekFrom::Start(dense_entry.file_offset))
        .expect("seek dense tile");
    mlt_file
        .read_exact(&mut dense_actual)
        .expect("read dense tile");

    let mut dense_expected = Vec::new();
    dense_expected.extend_from_slice(&tensors[1].data);
    dense_expected.extend_from_slice(&tensors[2].data);
    assert_eq!(dense_actual, dense_expected);
}

#[test]
fn pack_gguf_v3_and_reject_corruption_and_truncation() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("rfc0001_acceptance");
    std::fs::create_dir_all(&dir).expect("create tmpdir");

    let gguf_path = dir.join("synthetic_moe_v3.gguf");
    let mlt_path = dir.join("synthetic_moe_v3.mlt");
    let tensors = sample_tensors();
    build_gguf_v3(&gguf_path, 32, &tensors);

    let summary = pack_gguf_to_mlt(
        &gguf_path,
        &mlt_path,
        PackOptions {
            max_layers: None,
            verify_after_write: true,
        },
    )
    .expect("pack_gguf_to_mlt must succeed");

    assert_eq!(summary.tiles_written, 6);
    assert_eq!(summary.expert_tiles, 3);
    assert_eq!(summary.dense_tiles, 2);

    assert_packed_invariants(&mlt_path, &tensors);

    // Adversarial check 1: flip 1 byte in an expert tile payload -> ChecksumMismatch.
    let index = verify_mlt_file(&mlt_path, false).expect("read index");
    let victim = index
        .tiles
        .iter()
        .find(|e| e.layer_id == 0 && e.expert_id == 1 && e.slice_kind == SliceKind::Base)
        .expect("victim tile");

    let corrupted_path = dir.join("corrupted_payload.mlt");
    std::fs::copy(&mlt_path, &corrupted_path).expect("copy mlt for corruption");
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&corrupted_path)
            .expect("open corrupted mlt");
        let mut byte = [0u8; 1];
        let flip_pos = victim.file_offset + 17;
        f.seek(SeekFrom::Start(flip_pos)).expect("seek flip pos");
        f.read_exact(&mut byte).expect("read byte");
        byte[0] ^= 0xFF;
        f.seek(SeekFrom::Start(flip_pos)).expect("seek flip pos");
        f.write_all(&byte).expect("write flipped byte");
        f.flush().expect("flush");
    }

    let corrupt_err =
        verify_mlt_file(&corrupted_path, true).expect_err("corrupted payload must fail checksum");
    assert!(
        matches!(corrupt_err, MoelithError::ChecksumMismatch { tile } if tile == victim.tile_id()),
        "expected ChecksumMismatch for {:?}, got {corrupt_err:?}",
        victim.tile_id()
    );

    // Adversarial check 2: truncate file -> InvalidFormat(_).
    let truncated_path = dir.join("truncated.mlt");
    std::fs::copy(&mlt_path, &truncated_path).expect("copy mlt for truncation");
    {
        let f = OpenOptions::new()
            .write(true)
            .open(&truncated_path)
            .expect("open truncated mlt");
        let orig_len = f.metadata().expect("metadata").len();
        f.set_len(orig_len - 128).expect("truncate file");
    }

    let trunc_err =
        verify_mlt_file(&truncated_path, true).expect_err("truncated mlt must fail validation");
    assert!(
        matches!(trunc_err, MoelithError::InvalidFormat(_)),
        "expected InvalidFormat on truncated file, got {trunc_err:?}"
    );
}
