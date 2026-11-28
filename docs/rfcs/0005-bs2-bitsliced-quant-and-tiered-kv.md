# RFC-0005: `BS2+2` Bit-Sliced Progressive Quantization & 3-Tier 1M+ Landmark KV Cache

- **Status:** Accepted
- **Created:** 2026-11-28
- **Crates Affected:** `moelith-core`, `moelith-format`, `moelith-kernels`, `moelith-kv`, `moelith-spec`

## 1. Motivation & Problem Statement

Even after Phase 2 expert coalescing, two fundamental bottlenecks remain on consumer hardware (`12–24 GB` VRAM + `32–64 GB` RAM + Gen4 NVMe):
1. **Uniform Precision Waste on Low-Entropy Tokens:** Fetching full 4-bit weights for predictable code/boilerplate tokens moves twice as many NVMe bytes as needed. Standard quantization (`Q4_K`, `IQ3_S`) cannot fetch a 2-bit approximation first and conditionally stream a `+2-bit` refinement only when token entropy is high.
2. **Linear KV Cache Explosion at 256K–1M Context:** Standard FP16 KV caches exceed 24 GB VRAM well before 256K context, forcing either context truncation or full-sequence NVMe KV scans.

RFC-0005 introduces:
1. **`BS2+2` Bit-Sliced Progressive Quantization:** Splits each 32-element weight block into an independent 2-bit `BS2_BASE` slab (`SliceKind::Base`, 10 B / 32 elems) and an optional `+2-bit` `BS2_DELTA` refinement slab (`SliceKind::Delta`, 8 B / 32 elems) stored as separate 4096B-aligned `.mlt` tiles.
2. **3-Tier 1M+ Landmark KV Cache (`moelith-kv`):** Keeps attention sinks + local sliding window in full precision alongside a VRAM-resident 128-bit SimHash/PQ landmark index (`16 B` per 64-token block = `256 KB` for 1M tokens) pointing to 2-bit compressed cold KV blocks.

## 2. Detailed Design

### 2.1 `BS2+2` Bit-Sliced Block Layout (32 Elements per Block)

For a 32-element FP32 block with `max_abs = max_i |w_i|` and `scale = max_abs / 7.5`:
- Quantize each element to a 4-bit unsigned integer `q4 = clamp(round(w_i / scale + 7.5), 0, 15)`.
- Split `q4` into two 2-bit planes:
  - `c_base = q4 >> 2` (`0..=3`, upper 2 bits)
  - `c_delta = q4 & 3` (`0..=3`, lower 2 bits)
- **Plane 0 (`BS2_BASE`, `QuantType::Bs2Base`, 10 bytes / 32 elements):**
  - Bytes `0..2`: IEEE-754 `fp16` `scale` (little-endian).
  - Bytes `2..10`: `base_q[8]` packing 4 × 2-bit `c_base` codes per byte (LSB-first).
  - Base-only reconstruction: `w_base = scale * (4.0 * c_base - 6.0)`.
- **Plane 1 (`BS2_DELTA`, `QuantType::Bs2Delta`, 8 bytes / 32 elements):**
  - Bytes `0..8`: `delta_q[8]` packing 4 × 2-bit `c_delta` codes per byte (LSB-first).
  - Exact fused reconstruction: `w_full = w_base + scale * (c_delta - 1.5) = scale * (4.0 * c_base + c_delta - 7.5)`.

**Entropy Gate (`should_fetch_bs2_delta`):**
- Computes Shannon entropy $H(p) = -\sum_i p_i \ln p_i$ (nats) of the draft/router distribution.
- When `H(p) <= entropy_threshold`, only `SliceKind::Base` is fetched (**44.4% NVMe byte reduction** vs full 4-bit). When `H(p) > entropy_threshold`, both `Base` and `Delta` are fetched and evaluated via the fused `BS2+2` kernel.

### 2.2 3-Tier 1M+ Landmark KV Cache (`TieredKvCache`)

- **Attention Sinks (`0..sink_tokens`):** Permanently pinned in Tier-0 full precision.
- **Local Sliding Window (most recent `local_window_tokens`):** Kept in Tier-0 full precision.
- **Cold Compressed Blocks (`CompressedKvBlock`):**
  - When a full `block_tokens`-sized chunk ages out of the local window, its `K` and `V` tensors are quantized to 2-bit per-block compressed representation (`scale_fp16 + 2-bit codes`, 8× smaller than FP16).
  - A 128-bit **SimHash Landmark Signature** (`LandmarkSig`) is computed from the block's mean Key vector using 128 deterministic Rademacher hyperplanes (`bit_i = 1` iff `dot(mean_k, h_i) >= 0`).
- **Sub-Linear Query Retrieval (`retrieve_blocks_for_query`):**
  - Computes `q_sig = LandmarkSig::from_vector(q)`.
  - Ranks all cold blocks by `q_sig.hamming_distance(block.sig)` (single `POPCNT` on `u128`) and returns the `top_k_blocks` closest blocks for decompression and attention.

## 3. Numerical & Performance Invariants

- **Exact `BS2+2` Algebraic Identity:** Fused `BS2_BASE + BS2_DELTA` GEMV must match the FP64 reference 4-bit dequantization within `max_abs_err < 1e-4` on both C11 CPU and SM89 CUDA, and strictly improve MSE over `BS2_BASE`-only reconstruction.
- **Zero-Allocation Landmark Retrieval:** Hamming scoring uses pure `u128` XOR + `count_ones()`.
- **256K+ Needle-in-a-Haystack Recall:** Across 256K+ logical tokens (4,096 blocks × 64 tokens), `TieredKvCache` must achieve **$\ge 98\%$ top-K needle recall** while holding only `sink_tokens + local_window_tokens` in Tier-0 FP32.

## 4. Verification & Adversarial Test Plan

- `BS2+2` encode/decode round-trip, C11 CPU & RTX 4090 CUDA fused GEMV numerical parity (`< 1e-4`), MSE improvement check (`mse_fused < mse_base`), and entropy-gating NVMe read-reduction verification.
- 256K-token (4,096-block) needle-in-a-haystack benchmark asserting `recall >= 98%` and verifying 2-bit cold KV block compression ratio (`>= 7×` vs FP16).

## 5. Alternatives Considered

- **Separate 2-bit and 4-bit weight checkpoints:** Doubles disk storage and prevents progressive refinement.
- **Exact FP16 centroid k-means PQ index:** Higher build latency than deterministic 128-bit SimHash with identical 16-byte VRAM footprint per block.
