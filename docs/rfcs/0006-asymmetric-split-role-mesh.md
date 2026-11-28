# RFC-0006: Asymmetric Split-Role Hardware Mesh & Grammar-Constrained Speculative Pruning

- **Status:** Accepted
- **Created:** 2026-11-28
- **Crates Affected:** `moelith-core`, `moelith-mesh`, `moelith-kernels`, `moelith-spec`, `moelith-server`

## 1. Motivation & Problem Statement

Consumer workstations often pair a **discrete GPU PC** (fast GDDR6X attention & tensor cores, limited 16–24 GB VRAM) with a **high-unified-memory peer** (e.g., Apple Silicon Mac Mini / Studio with 64–192 GB unified memory at `200–546 GB/s` bandwidth) on the same 10GbE LAN or Thunderbolt link.

Sending full expert weights (`8–16 MB`) over 10GbE (`1.25 GB/s`) is slower than local NVMe, **but sending only the hidden activation vectors** (`K × H × 4 bytes` ≈ `8 × 2048 × 4 = 64 KB`, **128×–256× smaller than the weights!**) to the warm-expert peer and receiving back the `64 KB` expert output turns a 10GbE link into a low-latency remote compute tier (`Tier 3`).

In addition, structured code/JSON generation benefits from **grammar/AST-constrained speculative pruning**: rejecting grammatically invalid draft tokens *before* dispatching expensive target-model NVMe or mesh expert batches.

## 2. Detailed Design

### 2.1 Split-Role Topology

| Role | Hardware | Owned Workloads |
| :--- | :--- | :--- |
| **`CoordinatorGpu`** | Discrete GPU PC (RTX 4090) | Attention, KV Tier-0, draft tree, lookahead probes, hot VRAM experts |
| **`WarmExpertBank`** | Apple Silicon / High-RAM Peer | Warm routed expert slabs in unified memory; executes `SwiGLU` / `BS2+2` over `Metal MSL` or CPU SIMD |

### 2.2 Binary Wire Protocol (`MLTMESH1`, 40-Byte Fixed Frame Header)

All integers are little-endian:

| Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| `0` | `8` | `magic` | ASCII `"MLTMESH1"` |
| `8` | `2` | `opcode` | `1 = Ping`, `2 = Pong`, `3 = ExecExpertReq`, `4 = ExecExpertResp`, `5 = Error` |
| `10` | `2` | `flags` | `0 = FP32 activations` (`1 = FP16 activations` reserved) |
| `12` | `4` | `payload_len` | Payload byte length (`<= 64 MiB` hard cap) |
| `16` | `24` | `rpc` | `ExpertRpcHeader { request_id: u64, tile: TileId, token_batch_k: u32, hidden_dim: u32 }` |

- `ExecExpertReq` payload: `token_batch_k * hidden_dim` little-endian `f32` input activations.
- `ExecExpertResp` payload: `token_batch_k * hidden_dim` little-endian `f32` expert outputs.
- Sockets set `TCP_NODELAY = true` to eliminate Nagle latency on 64 KB activation frames.

### 2.3 Grammar-Constrained Speculative Tree Pruning (`moelith-spec`)

- `TokenConstraint` trait defines `is_allowed(history, token_id) -> bool`.
- `apply_logit_mask(logits, history, constraint)` masks disallowed tokens to `f32::NEG_INFINITY` before argmax/sampling.
- `prune_draft_tokens(draft_tokens, history, constraint)` truncates a draft sequence at the first grammatically disallowed token before target-model verification.

## 3. Numerical & Performance Invariants

- **Bit-Exact Wire Fidelity:** Remote `ExecExpertReq` → `ExecExpertResp` over TCP must preserve `f32` outputs bit-for-bit (`max_abs_err == 0.0`) against local execution of the same `ExpertExecutor`.
- **Zero-Trust Framing:** Bad magic, unknown opcode, `payload_len > 64 MiB`, mismatched `request_id`/`tile`, or truncated frames must fail deterministically with `MoelithError::InvalidFormat` / `MoelithError::Io`.
- **Grammar Soundness:** Every token emitted by `SpeculativeDecoder::generate_constrained` must satisfy `constraint.is_allowed(&prefix, tok) == true`.

## 4. Verification & Adversarial Test Plan

- Real loopback TCP `MeshWorkerServer` + `MeshClient` acceptance test: `Ping`/`Pong`, multi-batch `ExecExpertReq`/`ExecExpertResp` bit-exact parity, and malformed-frame rejection.
- Grammar-constrained speculative decoding test verifying draft pruning + logit masking guarantees 100% constraint compliance + exact equivalence to constrained sequential greedy decoding.

## 5. Alternatives Considered

- **HTTP/JSON or gRPC for expert activations:** Unnecessary framing/protobuf overhead on the sub-millisecond per-layer hot path.
- **Weight-pulling over LAN:** Moving 8–16 MB expert slabs per token saturates 10GbE; activation-shipping moves only ~64 KB.
