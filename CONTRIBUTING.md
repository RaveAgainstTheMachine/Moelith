# Contributing to Moelith

Moelith is built for transparent, reproducible, frontier-grade systems engineering. Every contribution — human or AI-agent authored — follows the same rigorous standard.

## 1. Workflow

1. **RFC First for Architecture Changes:** Copy `docs/rfcs/0000-template.md` to `docs/rfcs/NNNN-short-title.md` before changing container layouts, memory paging algorithms, routing probes, speculation trees, or mesh protocols.
2. **Conventional Commits:** Use `feat(crate): ...`, `fix(crate): ...`, `perf(crate): ...`, `rfc: ...`, `bench: ...`, `docs: ...`.
3. **Pre-Flight Check:** Run `./scripts/preflight.sh` locally and verify zero warnings and 100% passing tests before opening a PR.

## 2. Kernel & Performance PR Requirements

- **Numerical Parity:** Every CUDA, Metal, or SIMD CPU kernel PR must include a unit test comparing output against the FP32 reference oracle in `crates/moelith-kernels` across edge-case dimensions (non-power-of-two, tail tiles, NaN/Inf guards, zero vectors).
- **Reproducible Benchmarks:** Every `perf(...)` PR must attach before/after measurements produced by `tools/moelith-bench` with full hardware disclosure (GPU, driver/CUDA version, CPU, RAM speed, NVMe model, exact model checkpoint + quant, exact CLI flags). Unreproducible benchmark claims will not be merged.

## 3. License

By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
