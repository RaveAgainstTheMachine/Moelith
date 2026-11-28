# AGENTS.md — Moelith Engineering & Autonomous Agent Governance

This repository contains **Moelith** (`v0.6.1`), an open-source, Apache-2.0 frontier Mixture-of-Experts (MoE) inference engine written in **Rust (2024 edition)** with isolated native **CUDA C++/PTX**, **Metal MSL**, and **C AVX-512 / AMX / NEON** micro-kernels.

This codebase is designed for **both human systems engineers and autonomous AI agents** (including future self-hosted development via Splitch + Moelith). Every rule below is strict and non-negotiable.

---

## 1. Mandatory Pre-Flight Harness

Before committing, opening a PR, or cutting a release, run:

```bash
./scripts/preflight.sh
```

`scripts/preflight.sh` enforces:
1. **Public-Repo Zero-Leak Gate:** Scans all tracked files for private LAN IPs, personal usernames, local machine mount paths, and secret tokens.
2. **Strict SemVer 2.0.0 Parity:** Asserts identical version across `Cargo.toml` (`[workspace.package].version`), `include/moelith/c_api.h`, `AGENTS.md`, and `CHANGELOG.md`.
3. **POSIX Shell Syntax:** Validates `sh -n scripts/preflight.sh` and any other shell scripts under `scripts/`.
4. **Rust Formatting & Zero-Warning Static Analysis:** Runs `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings`.
5. **Automated Test Suite:** Runs `cargo test --workspace`.

---

## 2. RFC-First Architecture

- Never implement a new subsystem (`format`, `vtm`, `router`, `spec`, `kv`, `kernels`, `mesh`, `server`) or break an on-disk/wire format without first authoring or updating its numbered RFC in `docs/rfcs/`.
- Copy `docs/rfcs/0000-template.md` for every new RFC and keep status (`Draft`, `Accepted`, `Implemented`, `Superseded`) accurate.

---

## 3. Numerical Parity Over Speed (Zero Silent Corruption)

- Speed optimizations that silently degrade logits are **bugs**, not features.
- Every compute kernel in `crates/moelith-kernels/` must live behind a single narrow `extern "C"` boundary and pass standalone numerical parity tests against the FP32 reference implementation (`max_abs_err` and cosine similarity bounds).
- Every model milestone must pass end-to-end parity against an independent FP16/BF16 PyTorch or reference checkpoint oracle (`tests/parity/`):
  - Strict greedy mode (`--cache-bias-eps 0.0`): `KL-div < 1e-3` on reference prompts; WikiText-2 perplexity delta `< 0.05`.
  - Approximate / opt-in acceleration (`--cache-bias-eps > 0`, `BS2+2` bit-sliced streaming): must publish the exact `(PPL delta, tok/s gain)` Pareto curve in `docs/benchmarks/`.

---

## 4. Zero-Mock & Independent Verification Policy

- **Role-Split Verification:** The agent implementing a feature, kernel, or scheduler must **not** be the sole author of its acceptance tests. Invoke an independent verifier subagent given only the RFC/spec and the `git diff` to write adversarial & edge-case tests and verify at least one **failure-injection check** (deliberately break an invariant, confirm the test fails, then restore cleanly).
- **Zero Fake Kernels / Zero Fake I/O in Acceptance Tests:**
  - Never stub `io_uring`, `O_DIRECT`, CUDA kernels, or `.mlt` binary layout with in-memory mocks for milestone acceptance.
  - Test `moelith-format` against real temporary `.mlt` files (including 4096-byte alignment, truncated files, bad magic, corrupted tile SHA-256).
  - Test `moelith-vtm` under artificially capped VRAM/RAM budgets so eviction, promotion, and cold NVMe reads are genuinely exercised.
  - Test `moelith-server` with real loopback HTTP/SSE sockets and full lifecycle verification (`load` → `stream` → `metrics` → `unload`).
- **Active Real-Hardware Smoke Gate:** Before marking any Phase 1–4 milestone complete, run real inference + benchmark capture on target hardware and commit the reproducible benchmark report under `docs/benchmarks/`.

---

## 5. Hardware Telemetry & Profiling First

- Never guess where latency goes. Profile with `nsys`/`ncu` (CUDA), `perf` (Linux CPU), `iostat` (NVMe), or Xcode Instruments (Metal), and inspect Moelith's binary trace ring (`--trace-out`) before tuning schedulers or kernels.
- Hot paths (`vtm`, `router`, `spec`, `kv`, `kernels`) must never perform uncached heap allocations, blocking mutexes across I/O, or synchronous disk reads on the compute thread.

---

## 6. Cross-Boundary ABI & Workspace Invariants

- **Crate Dependency DAG (No Cycles):**
  - `moelith-core` ← foundation (zero workspace deps)
  - `moelith-format`, `moelith-kernels` ← depend only on `moelith-core`
  - `moelith-vtm`, `moelith-router`, `moelith-kv`, `moelith-mesh` ← depend on `moelith-core` (+ `moelith-format` where needed)
  - `moelith-spec` ← orchestrates `router`, `vtm`, `kv`, `kernels`
  - `moelith-server` ← CLI, daemon (`moelithd`), OpenAI HTTP/SSE, C11 FFI export (`libmoelith`)
- Any change to exported C types in `include/moelith/c_api.h` must match `#[repr(C)]` structs in Rust verbatim and include an ABI layout assertion test (`size_of` / `align_of`).

---

## 7. Graphify Knowledge Graph Navigation (Local Cache)

- When `graphify-out/` and the `graphify` MCP server are present in the local environment, query `graphify` (`query_graph`, `get_node`, `get_neighbors`, `shortest_path`, `god_nodes`) or `graphify-out/GRAPH_REPORT.md` **before** running exploratory `grep` or reading files `> 200` lines, then read only the targeted symbol line ranges.
- `graphify-out/` is gitignored and kept current automatically via local git `post-commit` / `post-merge` / `post-checkout` hooks (or manually via `graphify update .` after large uncommitted refactors).
