# Changelog

All notable changes to **Moelith** are documented in this file.
This project adheres to [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html), enforced automatically across `Cargo.toml`, `include/moelith/c_api.h`, `AGENTS.md`, and `CHANGELOG.md` by `./scripts/preflight.sh`.

## [0.0.1] - 2026-11-27

### Foundation (Phase 0)
- **Open-Source Governance & Architecture:** Added Apache-2.0 `LICENSE`, `README.md`, `CONTRIBUTING.md`, `AGENTS.md`, `docs/MASTER_PLAN.md`, `docs/rfcs/0001-mlt-container-format.md`, `docs/rfcs/0002-virtual-tensor-memory.md`, and `docs/benchmarks/README.md`.
- **Rust 2024 Cargo Workspace & C11 ABI:** Scaffolded 9 modular crates (`moelith-core`, `moelith-format`, `moelith-vtm`, `moelith-router`, `moelith-spec`, `moelith-kv`, `moelith-kernels`, `moelith-mesh`, `moelith-server`) plus `include/moelith/c_api.h` and baseline unit tests.
- **Pre-Flight & CI Harness:** Added `scripts/preflight.sh` (zero-leak scan, SemVer parity, `rustfmt`, `clippy -D warnings`, `cargo test`) and cross-platform `.github/workflows/ci.yml` (Linux, macOS, Windows).
