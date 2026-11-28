# Moelith Benchmarks & Transparency Policy

Every performance and parity claim in Moelith must be **100% reproducible, raw, and un-cherry-picked**.

## Benchmark Categories

To avoid conflating component proofs with production inference throughput, every artifact under `docs/benchmarks/` is explicitly tagged into one of four categories:

1. **Synthetic Component Benchmarks** (e.g. `phase2-coalesced-rtx4090.md`): Deterministic synthetic `.mlt` containers testing isolated mechanisms (expert coalescing, VTM eviction, `io_uring` bandwidth) under artificially capped memory budgets.
2. **Real-Checkpoint Correctness Benchmarks** (e.g. `tier1-parity-qwen3-4b.md`): Teacher-forced logit `KL-div`, `max_abs_err`, top-1 agreement, and high-margin (`top1 - top2 >= 0.5` logit units) parity against a single pinned `llama.cpp` build on real GGUF checkpoints (with GGUF SHA-256 and `llama.cpp` commit hash).
3. **Real-Checkpoint Performance Benchmarks**: Separate prefill `tok/s` and decode `tok/s`, pinned `MOELITH_THREADS`, CPU/GPU model, and NVMe/RAM/VRAM telemetry on real checkpoints.
4. **End-to-End Comparative Benchmarks** (e.g. `day0-llamacpp-rtx4090.md`): Side-by-side baselines (`llama.cpp`, `KTransformers`, etc.) on identical prompts, context lengths, templates, and quantizations.

## Mandatory Hardware & Run Disclosure

Every committed benchmark report (`docs/benchmarks/<milestone>-<model>-<host>.md` + raw `.csv`/`.json`) must include:
1. **Hardware:** Exact GPU model + VRAM, CPU model, System RAM capacity/speed, NVMe model, OS/kernel/driver/CUDA version, and pinned `MOELITH_THREADS` (CPU runs).
2. **Model & Quantization:** Exact model name (`<MODEL_DIR>/...` placeholder — never local user paths), GGUF SHA-256, quantization format, and `.mlt` tile alignment.
3. **Exact Commands:** Reproducible CLI invocations for both Moelith and every baseline on identical prompts, templates (`enable_thinking`), context lengths, and greedy/sampling parameters.
4. **Quality + Speed Together (Never Speed Without Quality):**
   - Separate Prefill `tok/s` and Decode `tok/s`, TTFT (`ms`)
   - Teacher-forced `KL-div` (full scientific precision) & `max_abs_err` against pinned reference
   - Peak VRAM (MB), Peak RAM (MB), Total NVMe bytes read, and exact raw-byte ratios verified via `scripts/verify_benchmark_ratios.py`
