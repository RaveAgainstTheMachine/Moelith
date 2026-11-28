//! Independent zero-mock acceptance tests for Moelith v0.6.1 Milestone 6.1A (`AGENTS.md` §3 & §4):
//! - `iq3s_grid` SHA-256 verification and `SUPPORTED_CUDA_DEV_GEMV_TYPES ⊆ SUPPORTED_GEMV_TYPES`
//! - Block-size boundary (`cols = 32` / `cols = 256`) and odd-row (`1, 3, 5, 17`) parity across
//!   all 8 newly added CUDA `*_dev` GEMV types (`F16`, `Q4_0`, `Q8_0`, `Q5_K`, `IQ4_NL`, `IQ3_S`,
//!   `IQ4_XS`, `BF16`) plus `Q4_K` and `Q6_K` against independent FP64 reference oracles
//! - Adversarial non-divisible `cols` (`30, 48, 128, 250`) rejection in both CPU and CUDA paths.

use std::fmt::Write as _;

use moelith_core::MoelithError;
use moelith_kernels::cuda_dev::{
    CudaDeviceBuf, CudaStreamHandle, SUPPORTED_CUDA_DEV_GEMV_TYPES, cuda_gemv_ggml_dev,
    cuda_stream_sync,
};
use moelith_kernels::{
    SUPPORTED_GEMV_TYPES, SUPPORTED_ROW_TYPES, cosine_similarity, dequant_ggml_row,
    gemv_ggml_bytes, ggml_type_name, has_cuda_kernels, iq3s_grid,
};
use sha2::{Digest, Sha256};

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn require_cuda_if_enforced() -> bool {
    let enforced = std::env::var("MOELITH_REQUIRE_CUDA")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if enforced {
        assert!(
            has_cuda_kernels(),
            "MOELITH_REQUIRE_CUDA=1 set, but CUDA kernels were not compiled"
        );
    }
    has_cuda_kernels()
}

fn fp16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;
    match exp {
        0 => {
            if mant == 0 {
                sign * 0.0
            } else {
                sign * f64::from(mant) * 2.0f64.powi(-24)
            }
        }
        31 => {
            if mant == 0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => sign * (1.0 + f64::from(mant) / 1024.0) * 2.0f64.powi(i32::from(exp) - 15),
    }
}

fn f32_to_fp16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed() - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn bf16_bits_to_f64(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[allow(clippy::too_many_lines)]
fn make_weights(ggml_type: u32, rows: usize, cols: usize) -> Vec<u8> {
    let d_choices: [u16; 4] = [0x3400, 0x3000, 0x2C00, 0xB000];
    let dmin_choices: [u16; 4] = [0x2C00, 0x2800, 0x3000, 0x2400];
    match ggml_type {
        1 => {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for r in 0..rows {
                for c in 0..cols {
                    let v = 0.2 + 0.7 * (((r * 19 + c * 7) as f32) * 0.11).sin();
                    out.extend_from_slice(&f32_to_fp16_bits(v).to_le_bytes());
                }
            }
            out
        }
        30 => {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for r in 0..rows {
                for c in 0..cols {
                    let v = 0.25 + 0.65 * (((r * 23 + c * 11) as f32) * 0.09).cos();
                    let bf16 = (v.to_bits() >> 16) as u16;
                    out.extend_from_slice(&bf16.to_le_bytes());
                }
            }
            out
        }
        2 | 20 => {
            assert!(cols.is_multiple_of(32));
            let bpr = cols / 32;
            let mut out = vec![0u8; rows * bpr * 18];
            for r in 0..rows {
                for b in 0..bpr {
                    let off = (r * bpr + b) * 18;
                    let d = d_choices[(r + b) % d_choices.len()];
                    out[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    for j in 0..16 {
                        let lo = ((r * 5 + b * 3 + j * 7 + 1) % 16) as u8;
                        let hi = ((r * 11 + b * 9 + j * 5 + 3) % 16) as u8;
                        out[off + 2 + j] = lo | (hi << 4);
                    }
                }
            }
            out
        }
        8 => {
            assert!(cols.is_multiple_of(32));
            let bpr = cols / 32;
            let mut out = vec![0u8; rows * bpr * 34];
            for r in 0..rows {
                for b in 0..bpr {
                    let off = (r * bpr + b) * 34;
                    let d = d_choices[(r * 3 + b) % d_choices.len()];
                    out[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    for j in 0..32 {
                        let q = (((r * 13 + b * 7 + j * 5 + 11) % 200) as u8).wrapping_sub(90);
                        out[off + 2 + j] = q;
                    }
                }
            }
            out
        }
        12 => {
            assert!(cols.is_multiple_of(256));
            let bpr = cols / 256;
            let mut out = vec![0u8; rows * bpr * 144];
            for r in 0..rows {
                for b in 0..bpr {
                    let off = (r * bpr + b) * 144;
                    out[off..off + 2].copy_from_slice(&d_choices[(r + b) % 4].to_le_bytes());
                    out[off + 2..off + 4]
                        .copy_from_slice(&dmin_choices[(r * 2 + b) % 4].to_le_bytes());
                    for s in 0..12 {
                        out[off + 4 + s] = ((r * 17 + b * 7 + s * 11 + 5) & 0xFF) as u8;
                    }
                    for q in 0..128 {
                        out[off + 16 + q] = ((r * 23 + b * 13 + q * 5 + 3) & 0xFF) as u8;
                    }
                }
            }
            out
        }
        13 => {
            assert!(cols.is_multiple_of(256));
            let bpr = cols / 256;
            let mut out = vec![0u8; rows * bpr * 176];
            for r in 0..rows {
                for b in 0..bpr {
                    let off = (r * bpr + b) * 176;
                    out[off..off + 2].copy_from_slice(&d_choices[(r + b) % 4].to_le_bytes());
                    out[off + 2..off + 4]
                        .copy_from_slice(&dmin_choices[(r * 3 + b) % 4].to_le_bytes());
                    for s in 0..12 {
                        out[off + 4 + s] = ((r * 19 + b * 5 + s * 7 + 9) & 0xFF) as u8;
                    }
                    for h in 0..32 {
                        out[off + 16 + h] = ((r * 29 + b * 11 + h * 13 + 1) & 0xFF) as u8;
                    }
                    for q in 0..128 {
                        out[off + 48 + q] = ((r * 31 + b * 17 + q * 3 + 7) & 0xFF) as u8;
                    }
                }
            }
            out
        }
        14 => {
            assert!(cols.is_multiple_of(256));
            let bpr = cols / 256;
            let mut out = vec![0u8; rows * bpr * 210];
            for r in 0..rows {
                for b in 0..bpr {
                    let off = (r * bpr + b) * 210;
                    for i in 0..128 {
                        out[off + i] = ((r * 31 + b * 17 + i * 7 + 1) & 0xFF) as u8;
                    }
                    for i in 0..64 {
                        out[off + 128 + i] = ((r * 13 + b * 29 + i * 11 + 3) & 0xFF) as u8;
                    }
                    for i in 0..16 {
                        let raw = ((r * 7 + b * 5 + i * 13 + 9) % 41) as i8 - 18;
                        out[off + 192 + i] = raw.to_ne_bytes()[0];
                    }
                    out[off + 208..off + 210]
                        .copy_from_slice(&d_choices[(r + b) % 4].to_le_bytes());
                }
            }
            out
        }
        21 => {
            assert!(cols.is_multiple_of(256));
            let bpr = cols / 256;
            let mut out = vec![0u8; rows * bpr * 110];
            for r in 0..rows {
                for b in 0..bpr {
                    let off = (r * bpr + b) * 110;
                    out[off..off + 2].copy_from_slice(&d_choices[(r + b) % 4].to_le_bytes());
                    for i in 0..64 {
                        out[off + 2 + i] = ((r * 37 + b * 19 + i * 11 + 5) & 0xFF) as u8;
                    }
                    for i in 0..8 {
                        out[off + 66 + i] = ((r * 13 + b * 7 + i * 29 + 3) & 0xFF) as u8;
                    }
                    for i in 0..32 {
                        out[off + 74 + i] = ((r * 17 + b * 23 + i * 9 + 1) & 0xFF) as u8;
                    }
                    for i in 0..4 {
                        out[off + 106 + i] = ((r * 7 + b * 3 + i * 19 + 0x21) & 0xFF) as u8;
                    }
                }
            }
            out
        }
        23 => {
            assert!(cols.is_multiple_of(256));
            let bpr = cols / 256;
            let mut out = vec![0u8; rows * bpr * 136];
            for r in 0..rows {
                for b in 0..bpr {
                    let off = (r * bpr + b) * 136;
                    out[off..off + 2].copy_from_slice(&d_choices[(r + b) % 4].to_le_bytes());
                    let sh = (((r * 97 + b * 41 + 0x1555) & 0xFFFF) as u16).to_le_bytes();
                    out[off + 2..off + 4].copy_from_slice(&sh);
                    for i in 0..4 {
                        out[off + 4 + i] = ((r * 11 + b * 7 + i * 17 + 0x53) & 0xFF) as u8;
                    }
                    for i in 0..128 {
                        out[off + 8 + i] = ((r * 23 + b * 13 + i * 7 + 5) & 0xFF) as u8;
                    }
                }
            }
            out
        }
        other => panic!("unsupported test ggml_type {other}"),
    }
}

#[allow(clippy::too_many_lines)]
fn fp64_dequant_row_ref(ggml_type: u32, weights: &[u8], row: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; cols];
    match ggml_type {
        1 => {
            let base = row * cols * 2;
            for c in 0..cols {
                let bits = u16::from_le_bytes([weights[base + c * 2], weights[base + c * 2 + 1]]);
                out[c] = fp16_bits_to_f64(bits);
            }
        }
        30 => {
            let base = row * cols * 2;
            for c in 0..cols {
                let bits = u16::from_le_bytes([weights[base + c * 2], weights[base + c * 2 + 1]]);
                out[c] = bf16_bits_to_f64(bits);
            }
        }
        2 => {
            let bpr = cols / 32;
            let start = row * bpr * 18;
            for b in 0..bpr {
                let blk = &weights[start + b * 18..start + (b + 1) * 18];
                let d = fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                for j in 0..16 {
                    out[b * 32 + j] = d * f64::from(i32::from(qs[j] & 0x0F) - 8);
                    out[b * 32 + j + 16] = d * f64::from(i32::from(qs[j] >> 4) - 8);
                }
            }
        }
        8 => {
            let bpr = cols / 32;
            let start = row * bpr * 34;
            for b in 0..bpr {
                let blk = &weights[start + b * 34..start + (b + 1) * 34];
                let d = fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..32 {
                    out[b * 32 + j] = d * f64::from(blk[2 + j].cast_signed());
                }
            }
        }
        12 => {
            let bpr = cols / 256;
            let start = row * bpr * 144;
            for b in 0..bpr {
                let blk = &weights[start + b * 144..start + (b + 1) * 144];
                let d = fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = fp16_bits_to_f64(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                for group in 0..4usize {
                    let (sc1, m1) = get_scale_min_k4(group * 2, scales);
                    let (sc2, m2) = get_scale_min_k4(group * 2 + 1, scales);
                    let d1 = d * f64::from(sc1);
                    let min1 = dmin * f64::from(m1);
                    let d2 = d * f64::from(sc2);
                    let min2 = dmin * f64::from(m2);
                    let q = &qs[group * 32..(group + 1) * 32];
                    for l in 0..32 {
                        out[b * 256 + group * 64 + l] = d1 * f64::from(q[l] & 0x0F) - min1;
                        out[b * 256 + group * 64 + 32 + l] = d2 * f64::from(q[l] >> 4) - min2;
                    }
                }
            }
        }
        13 => {
            let bpr = cols / 256;
            let start = row * bpr * 176;
            for b in 0..bpr {
                let blk = &weights[start + b * 176..start + (b + 1) * 176];
                let d = fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = fp16_bits_to_f64(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for group in 0..4usize {
                    let (sc1, m1) = get_scale_min_k4(group * 2, scales);
                    let (sc2, m2) = get_scale_min_k4(group * 2 + 1, scales);
                    let d1 = d * f64::from(sc1);
                    let min1 = dmin * f64::from(m1);
                    let d2 = d * f64::from(sc2);
                    let min2 = dmin * f64::from(m2);
                    let ql = &qs[group * 32..(group + 1) * 32];
                    for l in 0..32 {
                        let v0 = i32::from(ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let v1 = i32::from(ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[b * 256 + group * 64 + l] = d1 * f64::from(v0) - min1;
                        out[b * 256 + group * 64 + 32 + l] = d2 * f64::from(v1) - min2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        14 => {
            let bpr = cols / 256;
            let start = row * bpr * 210;
            for b in 0..bpr {
                let blk = &weights[start + b * 210..start + (b + 1) * 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = fp16_bits_to_f64(u16::from_le_bytes([blk[208], blk[209]]));
                for n in (0..256).step_by(128) {
                    let ql_n = &ql[n / 2..];
                    let high_bits = &qh[n / 4..];
                    let sc_n = &sc[n / 16..];
                    let base = b * 256 + n;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = i32::from((ql_n[l] & 0x0F) | ((high_bits[l] & 3) << 4)) - 32;
                        let q2 =
                            i32::from((ql_n[l + 32] & 0x0F) | (((high_bits[l] >> 2) & 3) << 4))
                                - 32;
                        let q3 = i32::from((ql_n[l] >> 4) | (((high_bits[l] >> 4) & 3) << 4)) - 32;
                        let q4 =
                            i32::from((ql_n[l + 32] >> 4) | (((high_bits[l] >> 6) & 3) << 4)) - 32;
                        out[base + l] = d * f64::from(sc_n[is].cast_signed()) * f64::from(q1);
                        out[base + l + 32] =
                            d * f64::from(sc_n[is + 2].cast_signed()) * f64::from(q2);
                        out[base + l + 64] =
                            d * f64::from(sc_n[is + 4].cast_signed()) * f64::from(q3);
                        out[base + l + 96] =
                            d * f64::from(sc_n[is + 6].cast_signed()) * f64::from(q4);
                    }
                }
            }
        }
        20 => {
            let bpr = cols / 32;
            let start = row * bpr * 18;
            for b in 0..bpr {
                let blk = &weights[start + b * 18..start + (b + 1) * 18];
                let d = fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                for j in 0..16 {
                    out[b * 32 + j] = d * f64::from(KVALUES_IQ4NL[usize::from(qs[j] & 0x0F)]);
                    out[b * 32 + j + 16] = d * f64::from(KVALUES_IQ4NL[usize::from(qs[j] >> 4)]);
                }
            }
        }
        21 => {
            let bpr = cols / 256;
            let start = row * bpr * 110;
            let grid = iq3s_grid();
            for b in 0..bpr {
                let blk = &weights[start + b * 110..start + (b + 1) * 110];
                let d = fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..66];
                let qh = &blk[66..74];
                let signs = &blk[74..106];
                let scales = &blk[106..110];
                for ib32 in 0..8usize {
                    let sc = u32::from((scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0x0F);
                    let dl = d * f64::from(1 + 2 * sc);
                    let qh_b = qh[ib32];
                    for l in 0..4usize {
                        let idx1 = usize::from(qs[8 * ib32 + 2 * l])
                            | (usize::from((qh_b >> (2 * l)) & 1) << 8);
                        let idx2 = usize::from(qs[8 * ib32 + 2 * l + 1])
                            | (usize::from((qh_b >> (2 * l + 1)) & 1) << 8);
                        let g1 = grid[idx1];
                        let g2 = grid[idx2];
                        let sb = signs[4 * ib32 + l];
                        let base = b * 256 + 32 * ib32 + 8 * l;
                        for j in 0..4usize {
                            let b1 = f64::from((g1 >> (8 * j)) & 0xFF);
                            let b2 = f64::from((g2 >> (8 * j)) & 0xFF);
                            let s1 = if (sb & (1 << j)) != 0 { -dl } else { dl };
                            let s2 = if (sb & (1 << (j + 4))) != 0 { -dl } else { dl };
                            out[base + j] = s1 * b1;
                            out[base + 4 + j] = s2 * b2;
                        }
                    }
                }
            }
        }
        23 => {
            let bpr = cols / 256;
            let start = row * bpr * 136;
            for b in 0..bpr {
                let blk = &weights[start + b * 136..start + (b + 1) * 136];
                let d = fp16_bits_to_f64(u16::from_le_bytes([blk[0], blk[1]]));
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8usize {
                    let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                        | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
                    let dl = d * f64::from(ls - 32);
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    for j in 0..16 {
                        out[b * 256 + ib * 32 + j] =
                            dl * f64::from(KVALUES_IQ4NL[usize::from(q[j] & 0x0F)]);
                        out[b * 256 + ib * 32 + j + 16] =
                            dl * f64::from(KVALUES_IQ4NL[usize::from(q[j] >> 4)]);
                    }
                }
            }
        }
        other => panic!("unsupported ref ggml_type {other}"),
    }
    out
}

fn fp64_gemv_ref(ggml_type: u32, weights: &[u8], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            let row_vals = fp64_dequant_row_ref(ggml_type, weights, r, cols);
            let acc: f64 = row_vals
                .iter()
                .zip(x)
                .map(|(&w, &xi)| w * f64::from(xi))
                .sum();
            acc as f32
        })
        .collect()
}

#[test]
fn iq3s_grid_sha256_and_supported_type_sets() {
    let mut hasher = Sha256::new();
    for &word in iq3s_grid() {
        hasher.update(word.to_le_bytes());
    }
    let mut hex = String::with_capacity(64);
    for byte in hasher.finalize() {
        let _ = write!(hex, "{byte:02x}");
    }
    assert_eq!(
        hex, "bd1af4945a1717c65610b0284e4628b9a1ba3b306fae3a06f6e5f597356e349f",
        "iq3s_grid SHA-256 mismatch"
    );

    for &ty in SUPPORTED_CUDA_DEV_GEMV_TYPES {
        assert!(
            SUPPORTED_GEMV_TYPES.contains(&ty),
            "SUPPORTED_CUDA_DEV_GEMV_TYPES contains {ty} ({}) absent from SUPPORTED_GEMV_TYPES",
            ggml_type_name(ty)
        );
        assert!(
            SUPPORTED_ROW_TYPES.contains(&ty),
            "SUPPORTED_CUDA_DEV_GEMV_TYPES contains {ty} ({}) absent from SUPPORTED_ROW_TYPES",
            ggml_type_name(ty)
        );
    }
    assert_eq!(SUPPORTED_CUDA_DEV_GEMV_TYPES, SUPPORTED_GEMV_TYPES);
    assert_eq!(SUPPORTED_GEMV_TYPES, SUPPORTED_ROW_TYPES);
}

#[test]
fn cuda_dev_gemv_block_boundary_and_odd_rows_parity() {
    let cuda_ready = require_cuda_if_enforced();

    // (ggml_type, boundary_cols):
    // - 32-element block types (`Q4_0=2`, `Q8_0=8`, `IQ4_NL=20`) at cols = 32
    // - 256-element block types (`Q4_K=12`, `Q5_K=13`, `Q6_K=14`, `IQ3_S=21`, `IQ4_XS=23`) at cols = 256
    // - Dense 16-bit types (`F16=1`, `BF16=30`) at cols = 32 and cols = 37 (non-32-aligned dense)
    let cases: &[(u32, usize)] = &[
        (1, 32),
        (1, 37),
        (30, 32),
        (30, 37),
        (2, 32),
        (8, 32),
        (20, 32),
        (12, 256),
        (13, 256),
        (14, 256),
        (21, 256),
        (23, 256),
    ];
    let odd_rows = [1usize, 3, 5, 17];
    let st = CudaStreamHandle::default_stream();

    for &(ggml_type, cols) in cases {
        let x: Vec<f32> = (0..cols)
            .map(|c| 0.35 + 0.55 * ((c as f32) * 0.137 + 0.41).sin())
            .collect();

        for &rows in &odd_rows {
            let weights = make_weights(ggml_type, rows, cols);
            let expected = fp64_gemv_ref(ggml_type, &weights, &x, rows, cols);

            // Cross-check CPU row dequant + CPU GEMV against independent FP64 reference.
            let mut cpu_row = vec![0.0f32; cols];
            for r in 0..rows {
                dequant_ggml_row(ggml_type, &weights, r, cols, &mut cpu_row)
                    .expect("dequant_ggml_row");
                let ref_row = fp64_dequant_row_ref(ggml_type, &weights, r, cols);
                for (c, (&got, &exp_f64)) in cpu_row.iter().zip(&ref_row).enumerate() {
                    let exp = exp_f64 as f32;
                    let rel = (got - exp).abs() / exp.abs().max(1e-6);
                    assert!(
                        rel < 1e-5,
                        "CPU dequant_ggml_row rel={rel:.3e} >= 1e-5 for {} (type={ggml_type}) rows={rows} cols={cols} r={r} c={c}: got={got} exp={exp}",
                        ggml_type_name(ggml_type)
                    );
                }
            }

            let mut cpu_out = vec![0.0f32; rows];
            gemv_ggml_bytes(ggml_type, &weights, &x, &mut cpu_out, rows, cols)
                .expect("gemv_ggml_bytes");
            for (r, (&got, &exp)) in cpu_out.iter().zip(&expected).enumerate() {
                let rel = (got - exp).abs() / exp.abs().max(1e-6);
                assert!(
                    rel < 1e-4,
                    "CPU GEMV rel={rel:.3e} >= 1e-4 for {} (type={ggml_type}) rows={rows} cols={cols} r={r}: got={got} exp={exp}",
                    ggml_type_name(ggml_type)
                );
            }

            if !cuda_ready {
                continue;
            }

            let mut d_w = CudaDeviceBuf::<u8>::alloc(weights.len()).expect("alloc d_w");
            let mut d_x = CudaDeviceBuf::<f32>::alloc(cols).expect("alloc d_x");
            let mut d_out = CudaDeviceBuf::<f32>::alloc(rows).expect("alloc d_out");
            d_w.copy_from_host(&weights, st).expect("h2d w");
            d_x.copy_from_host(&x, st).expect("h2d x");

            // SAFETY: `d_w` holds exact serialized bytes for `rows x cols` of `ggml_type`.
            unsafe {
                cuda_gemv_ggml_dev(
                    ggml_type,
                    d_w.as_ptr().cast(),
                    &d_x,
                    &mut d_out,
                    rows,
                    cols,
                    st,
                )
            }
            .unwrap_or_else(|e| {
                panic!(
                    "cuda_gemv_ggml_dev failed for {} (type={ggml_type}) rows={rows} cols={cols}: {e:?}",
                    ggml_type_name(ggml_type)
                )
            });

            let mut actual = vec![0.0f32; rows];
            d_out.copy_to_host(&mut actual, st).expect("d2h out");

            for (r, (&got, &exp)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    exp.abs() > 1e-3,
                    "test setup yielded near-zero reference dot ({exp}) at {} rows={rows} cols={cols} r={r}",
                    ggml_type_name(ggml_type)
                );
                let rel = (got - exp).abs() / exp.abs();
                assert!(
                    rel < 1e-4,
                    "CUDA *_dev GEMV rel={rel:.3e} >= 1e-4 for {} (type={ggml_type}) rows={rows} cols={cols} r={r}: got={got} exp={exp}",
                    ggml_type_name(ggml_type)
                );
            }
            let cos = cosine_similarity(&expected, &actual).expect("cosine_similarity");
            assert!(
                cos > 0.999_999,
                "CUDA *_dev GEMV cosine={cos:.9} <= 0.999999 for {} (type={ggml_type}) rows={rows} cols={cols}",
                ggml_type_name(ggml_type)
            );
        }
    }
}

#[test]
fn adversarial_non_divisible_cols_rejected_cpu_and_cuda() {
    let cuda_ready = require_cuda_if_enforced();
    let block32_types = [2u32, 8, 20]; // Q4_0, Q8_0, IQ4_NL
    let block256_types = [12u32, 13, 14, 21, 23]; // Q4_K, Q5_K, Q6_K, IQ3_S, IQ4_XS
    let bad_cols_32 = [30usize, 48, 250];
    let bad_cols_256 = [30usize, 48, 128, 250];

    let rows = 3usize;
    let oversized_host_weights = vec![0x55u8; 8192];
    let st = CudaStreamHandle::default_stream();

    let d_w = if cuda_ready {
        let mut buf = CudaDeviceBuf::<u8>::alloc(oversized_host_weights.len()).expect("alloc d_w");
        buf.copy_from_host(&oversized_host_weights, st)
            .expect("h2d oversized");
        Some(buf)
    } else {
        None
    };

    let check_group = |types: &[u32], bad_cols: &[usize]| {
        for &ggml_type in types {
            for &cols in bad_cols {
                let x = vec![1.0f32; cols];
                let mut gemv_out = vec![0.0f32; rows];
                let mut row_out = vec![0.0f32; cols];

                let cpu_gemv = gemv_ggml_bytes(
                    ggml_type,
                    &oversized_host_weights,
                    &x,
                    &mut gemv_out,
                    rows,
                    cols,
                );
                assert!(
                    matches!(cpu_gemv, Err(MoelithError::InvalidArg(_))),
                    "CPU gemv_ggml_bytes must reject {} (type={ggml_type}) cols={cols}, got {cpu_gemv:?}",
                    ggml_type_name(ggml_type)
                );

                let cpu_row =
                    dequant_ggml_row(ggml_type, &oversized_host_weights, 0, cols, &mut row_out);
                assert!(
                    matches!(cpu_row, Err(MoelithError::InvalidArg(_))),
                    "CPU dequant_ggml_row must reject {} (type={ggml_type}) cols={cols}, got {cpu_row:?}",
                    ggml_type_name(ggml_type)
                );

                if let Some(ref d_weights) = d_w {
                    let mut d_x = CudaDeviceBuf::<f32>::alloc(cols).expect("alloc d_x");
                    let mut d_out = CudaDeviceBuf::<f32>::alloc(rows).expect("alloc d_out");
                    d_x.copy_from_host(&x, st).expect("h2d x");
                    // SAFETY: `d_weights` is oversized (`8192` bytes); call must fail on `cols`
                    // divisibility validation before launching any kernel.
                    let cuda_res = unsafe {
                        cuda_gemv_ggml_dev(
                            ggml_type,
                            d_weights.as_ptr().cast(),
                            &d_x,
                            &mut d_out,
                            rows,
                            cols,
                            st,
                        )
                    };
                    assert!(
                        cuda_res.is_err(),
                        "CUDA cuda_gemv_ggml_dev must reject {} (type={ggml_type}) cols={cols}, got {cuda_res:?}",
                        ggml_type_name(ggml_type)
                    );
                }
            }
        }
    };

    check_group(&block32_types, &bad_cols_32);
    check_group(&block256_types, &bad_cols_256);

    if cuda_ready {
        cuda_stream_sync(st).expect("CUDA stream must remain clean after rejected bad cols");
    }
}
