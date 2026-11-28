# RFC-0001: The `.mlt` 4096-Byte-Aligned Tensor Tile Container Format

- **Status:** Accepted (Phase 0 Header/Directory Implemented; Phase 1 Importer Pending)
- **Created:** 2026-11-27
- **Crates Affected:** `moelith-core`, `moelith-format`, `moelith-vtm`

## 1. Motivation & Problem Statement

Standard checkpoint formats (`GGUF`, `safetensors`) lay out tensors sequentially with arbitrary byte alignment optimized for `mmap` into OS page cache. When streaming 100B–750B+ Mixture-of-Experts (MoE) weights directly off NVMe via `io_uring` + `O_DIRECT`, unaligned tensors cause:
- OS page-cache double-buffering (evicting pinned RAM caches and causing unpredictable latency spikes).
- Multi-sector read amplification and split DMA copies.
- Inability to fetch only a **2-bit base slice** of a cold expert independently from its **+2-bit residual delta slice**.

`.mlt` (Moelith Tile Container) is a little-endian, strictly **4096-byte-aligned** binary container designed for zero-copy direct NVMe streaming, instant O(1) tile indexing, bit-sliced progressive quantization, and embedded lookahead router probes.

## 2. Binary Layout (Little-Endian)

```text
Offset 0x0000  ┌──────────────────────────────────────────────────────┐
               │ FileHeader (64 bytes, padded to 4096-byte boundary)  │
Offset 0x1000  ├──────────────────────────────────────────────────────┤
               │ JSON Model Manifest (UTF-8, padded to 4096B)         │
               ├──────────────────────────────────────────────────────┤
               │ TileDirectory: N × TileEntry (64 bytes each, 4KB pad)│
               ├──────────────────────────────────────────────────────┤
               │ Optional Lookahead Probes Blob (4KB-aligned)         │
               ├──────────────────────────────────────────────────────┤
               │ Contiguous 4096B-Aligned Tensor/Expert Tile Payloads │
               │   - Dense backbone tiles (attention, norms, routers) │
               │   - Expert Base slices (slice_kind = 0)              │
               │   - Expert Delta slices (slice_kind = 1, optional)   │
               └──────────────────────────────────────────────────────┘
```

### 2.1 `FileHeader` (64 bytes)

| Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| `0` | `8` | `magic` | ASCII `"MOELITH\0"` (`[0x4d, 0x4f, 0x45, 0x4c, 0x49, 0x54, 0x48, 0x00]`) |
| `8` | `2` | `format_version` | Major format version (`1`) |
| `10` | `2` | `flags` | Bit 0: has bit-sliced deltas; Bit 1: has embedded lookahead probes |
| `12` | `4` | `tile_alignment` | Mandatory payload alignment in bytes (default & minimum: `4096`) |
| `16` | `8` | `manifest_offset` | Byte offset of UTF-8 JSON manifest (multiple of `tile_alignment`) |
| `24` | `8` | `manifest_len` | Unpadded length of UTF-8 JSON manifest in bytes |
| `32` | `8` | `directory_offset` | Byte offset of `TileEntry` array (multiple of `tile_alignment`) |
| `40` | `8` | `tile_count` | Number of 64-byte `TileEntry` records |
| `48` | `8` | `probes_offset` | Byte offset of lookahead probes section (`0` if absent) |
| `56` | `8` | `probes_len` | Byte length of lookahead probes section (`0` if absent) |

### 2.2 `TileEntry` (64 bytes)

| Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| `0` | `2` | `layer_id` | Transformer layer index (`0xFFFF` for global embeddings/head/vision) |
| `2` | `2` | `expert_id` | Routed expert index (`0xFFFF` for dense/shared weights) |
| `4` | `1` | `slice_kind` | `0 = Base`, `1 = Delta`, `2 = Dense`, `3 = NgramTable`, `4 = Vision`, `5 = Tokenizer` |
| `5` | `1` | `quant_type` | `0 = FP16`, `1 = BF16`, `2 = FP8_E4M3`, `3 = Q4_K`, `4 = IQ3_S`, `5 = IQ2_XS`, `6 = BS2_BASE`, `7 = BS2_DELTA`, `8 = F32`, `9 = Q8_0`, `10 = Q6_K`, `11 = Q5_K`, `12 = Q4_0`, `13 = TQ1_0`, `254 = Mixed` (composite tile; per-subtensor dtypes in manifest) |
| `6` | `2` | `reserved` | Must be `0` |
| `8` | `8` | `file_offset` | **Must be a multiple of `tile_alignment` (`4096`)** |
| `16` | `8` | `byte_len` | Actual serialized tensor bytes (`<= padded_len`) |
| `24` | `8` | `padded_len` | Disk footprint rounded up to `tile_alignment` (for `O_DIRECT` read size) |
| `32` | `32` | `sha256` | SHA-256 digest of the `byte_len` payload bytes (all-zero only if unverified draft) |

### 2.3 JSON Model Manifest Schema (Composite Tiles)

To enable **single-IOP NVMe fetching** of an entire expert (`ffn_gate` + `ffn_up` + `ffn_down`) or a layer's dense backbone (norms, attention projections, router gate), a single `.mlt` tile may pack multiple contiguous sub-tensors. The UTF-8 JSON manifest records:
- Top-level model metadata (`arch`, `source_format`, `layer_count`, `expert_count`, `hidden_size`, etc.).
- `tiles`: map/list of tile descriptors indexed by `(layer_id, expert_id, slice_kind)` containing an ordered `tensors` array:
  - `name`: canonical tensor name (e.g., `blk.0.ffn_gate.3.weight`)
  - `shape`: tensor dimensions (`[u64]`)
  - `ggml_type`: original GGML type id (`u32`) for lossless round-trip
  - `quant_type`: Moelith `QuantType` id (`u8`)
  - `offset_in_tile`: byte offset relative to the tile's `file_offset`
  - `byte_len`: exact byte length of the sub-tensor within the tile

When all sub-tensors in a tile share the same `QuantType`, `TileEntry.quant_type` stores that type; otherwise `TileEntry.quant_type = 254` (`Mixed`).

### 2.4 Embedded Tokenizer Tile (`SliceKind::Tokenizer = 5`, `MLTTOK01`)

To keep `MltManifest` JSON compact and fast to parse while making `.mlt` containers fully self-contained for conversational inference, tokenizer metadata extracted from GGUF is stored as a dedicated `4096 B`-aligned, SHA-256-verified tile at `(layer_id = 0xFFFF, expert_id = 0xFFFF, slice_kind = 5, quant_type = 254)`:
- Bytes `[0..8]`: ASCII magic `"MLTTOK01"`
- Bytes `[8..byte_len]`: UTF-8 JSON `TokenizerData` preserving `model`, `pre`, `tokens`, `merges`, `scores`, `token_type`, `bos_token_id`, `eos_token_id`, `pad_token_id`, `add_bos_token`, `add_eos_token`, and model-provided `chat_template`.
- Backward-compatible with `format_version = 1`: readers that ignore `SliceKind::Tokenizer` continue to load weight tiles unchanged.

## 3. Companion `.mlt.usage` Sidecar

To keep `.mlt` weight files immutable and content-addressable on Hugging Face, learned routing statistics live in an optional companion `<model>.mlt.usage` file storing:
- Per-`(layer_id, expert_id)` activation frequency priors (for warm boot pinning).
- Per-domain Markov transition counts $C(E_{L+k} \mid E_L)$ for subgraph working-set prefetching.

## 4. Invariants & Verification

- **Strict Alignment:** Opening a `.mlt` file must reject any `TileEntry` whose `file_offset % tile_alignment != 0` or `padded_len % tile_alignment != 0` or `byte_len > padded_len` or whose range exceeds EOF.
- **Zero-Trust Parsing:** Truncated headers, invalid magic, unknown `format_version`, integer overflow in `offset + padded_len`, or duplicate `(layer_id, expert_id, slice_kind)` keys must fail deterministically with structured `MoelithError`.
