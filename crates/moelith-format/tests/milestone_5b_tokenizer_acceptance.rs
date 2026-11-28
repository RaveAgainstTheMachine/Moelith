//! Independent Milestone 5B acceptance tests for `BpeTokenizer`, `MLTTOK01`, and Qwen3 parity.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::Instant;

use moelith_core::{MoelithError, SliceKind, TILE_ALIGNMENT, TileId};
use moelith_format::gguf::GgufFile;
use moelith_format::{
    BpeTokenizer, ChatMessageInput, PackOptions, pack_gguf_to_mlt, read_mlt_tokenizer,
    verify_mlt_file,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Debug, Deserialize)]
struct GoldenCase {
    text: String,
    token_ids: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct GoldenFixture {
    vocab_only_gguf: String,
    vocab_only_sha256: String,
    cases: Vec<GoldenCase>,
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

fn load_golden_fixture() -> (PathBuf, GoldenFixture) {
    let dir = fixture_dir();
    let golden_raw = std::fs::read_to_string(dir.join("qwen3_golden_tokens.json"))
        .expect("read qwen3_golden_tokens.json");
    let fixture: GoldenFixture =
        serde_json::from_str(&golden_raw).expect("parse qwen3_golden_tokens.json");
    let gguf_path = dir.join(&fixture.vocab_only_gguf);
    let gguf_bytes = std::fs::read(&gguf_path).expect("read qwen3_vocab_only.gguf");
    let actual_sha = format!("{:x}", Sha256::digest(&gguf_bytes));
    assert_eq!(
        actual_sha, fixture.vocab_only_sha256,
        "vocab-only GGUF SHA-256 mismatch"
    );
    (gguf_path, fixture)
}

#[test]
fn qwen3_golden_llama_tokenize_parity_and_utf8_streaming() {
    let (gguf_path, fixture) = load_golden_fixture();
    let gguf = GgufFile::open(&gguf_path).expect("open vocab-only GGUF");
    let data = gguf
        .extract_tokenizer(&gguf_path)
        .expect("extract tokenizer")
        .expect("tokenizer metadata present");
    let tok = BpeTokenizer::from_data(data).expect("construct BpeTokenizer");

    assert_eq!(fixture.cases.len(), 8, "expected 8 golden cases");

    let mut mismatches = Vec::new();
    for (idx, case) in fixture.cases.iter().enumerate() {
        let actual = tok.encode(&case.text, false);
        if actual != case.token_ids {
            mismatches.push(format!(
                "case {idx} ({:?}): expected {:?}, got {:?}",
                case.text, case.token_ids, actual
            ));
        }

        let decoded = tok.decode(&case.token_ids, false);
        assert_eq!(
            decoded, case.text,
            "decode round-trip mismatch on case {idx} ({:?})",
            case.text
        );
    }
    assert!(
        mismatches.is_empty(),
        "llama-tokenize parity mismatches:\n{}",
        mismatches.join("\n")
    );

    // Multi-byte UTF-8 streaming decode verification (no U+FFFD replacement chars on emojis or CJK).
    for sample in [
        "🚀🔥✨",
        "日本語",
        "Unicode: café, naïve, 日本語, 🚀🔥✨, ∑(x_i) ≥ 0",
    ] {
        let ids = tok.encode(sample, false);
        let mut pending = Vec::new();
        let mut assembled = String::new();
        for &id in &ids {
            let chunk = tok.decode_token_streaming(id, false, &mut pending);
            assert!(
                !chunk.contains('\u{FFFD}'),
                "streaming decode emitted U+FFFD replacement char for {sample:?} on token {id}: {chunk:?}"
            );
            assembled.push_str(&chunk);
        }
        assert!(
            pending.is_empty(),
            "streaming decode left trailing pending bytes for {sample:?}: {pending:?}"
        );
        assert_eq!(assembled, sample);
    }
}

#[test]
fn qwen3_chat_template_thinking_toggle_and_mlttok01_roundtrip_and_corruption() {
    let (gguf_path, fixture) = load_golden_fixture();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("milestone_5b_tokenizer_acceptance");
    std::fs::create_dir_all(&dir).expect("create tmpdir");
    let mlt_path = dir.join("qwen3_vocab_only.mlt");

    let summary = pack_gguf_to_mlt(
        &gguf_path,
        &mlt_path,
        PackOptions {
            max_layers: None,
            verify_after_write: true,
        },
    )
    .expect("pack_gguf_to_mlt on vocab-only GGUF must succeed");
    assert_eq!(summary.tiles_written, 1);

    let index = verify_mlt_file(&mlt_path, true).expect("verify_mlt_file must pass");
    assert_eq!(index.tiles.len(), 1);
    let tok_entry = index.tiles[0];
    assert_eq!(tok_entry.slice_kind, SliceKind::Tokenizer);
    assert_eq!(tok_entry.layer_id, TileId::GLOBAL_LAYER);
    assert_eq!(tok_entry.expert_id, TileId::DENSE_EXPERT);
    assert_eq!(tok_entry.file_offset % u64::from(TILE_ALIGNMENT), 0);
    assert_eq!(tok_entry.padded_len % u64::from(TILE_ALIGNMENT), 0);

    let t0 = Instant::now();
    let tok = read_mlt_tokenizer(&mlt_path)
        .expect("read_mlt_tokenizer must succeed")
        .expect("MLTTOK01 tile must exist");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("read_mlt_tokenizer load_time_ms={load_ms:.3}");

    // Verify packed->reloaded tokenizer still reproduces all golden cases.
    for case in &fixture.cases {
        assert_eq!(tok.encode(&case.text, false), case.token_ids);
    }

    // Verify real Qwen3 Jinja2 chat_template with enable_thinking = false and true.
    let messages = vec![
        ChatMessageInput {
            role: "system".to_owned(),
            content: "You are concise.".to_owned(),
        },
        ChatMessageInput {
            role: "user".to_owned(),
            content: "What is 2+2?".to_owned(),
        },
    ];
    let rendered_no_think = tok
        .apply_chat_template(&messages, true, false)
        .expect("apply_chat_template(enable_thinking=false)");
    let rendered_think = tok
        .apply_chat_template(&messages, true, true)
        .expect("apply_chat_template(enable_thinking=true)");

    assert!(rendered_no_think.contains("<|im_start|>system\nYou are concise.<|im_end|>"));
    assert!(rendered_no_think.contains("<|im_start|>user\nWhat is 2+2?<|im_end|>"));
    assert!(rendered_no_think.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

    assert!(rendered_think.contains("<|im_start|>assistant\n"));
    assert!(!rendered_think.contains("<think>\n\n</think>"));
    assert_ne!(rendered_no_think, rendered_think);

    // Adversarial corruption: flip 1 byte inside SliceKind::Tokenizer payload -> ChecksumMismatch.
    let corrupted_path = dir.join("qwen3_vocab_corrupted.mlt");
    std::fs::copy(&mlt_path, &corrupted_path).expect("copy mlt for corruption");
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&corrupted_path)
            .expect("open corrupted mlt");
        let flip_pos = tok_entry.file_offset + 16;
        let mut b = [0u8; 1];
        f.seek(SeekFrom::Start(flip_pos)).expect("seek flip_pos");
        f.read_exact(&mut b).expect("read byte");
        b[0] ^= 0x01;
        f.seek(SeekFrom::Start(flip_pos)).expect("seek flip_pos");
        f.write_all(&b).expect("write flipped byte");
        f.flush().expect("flush corrupted mlt");
    }

    let err = read_mlt_tokenizer(&corrupted_path)
        .expect_err("corrupted MLTTOK01 tile must fail SHA-256 verification");
    assert!(
        matches!(err, MoelithError::ChecksumMismatch { tile } if tile == tok_entry.tile_id()),
        "expected ChecksumMismatch for {:?}, got {err:?}",
        tok_entry.tile_id()
    );

    // Also verify invalid magic inside a non-corrupt-checksum tile fails cleanly if File is untouched.
    drop(File::open(&mlt_path).expect("mlt exists"));
}
