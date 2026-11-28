# Moelith Benchmarks & Transparency Policy

Every performance claim in Moelith must be **100% reproducible, raw, and un-cherry-picked**.

## Mandatory Hardware & Run Disclosure

Every committed benchmark report (`docs/benchmarks/<milestone>-<model>-<host>.md` + raw `.csv`/`.json`) must include:
1. **Hardware:** Exact GPU model + VRAM, CPU model, System RAM capacity/speed, NVMe model + measured sequential/random 4K–2M read GB/s (`fio`), OS/kernel/driver/CUDA version.
2. **Model & Quantization:** Exact Hugging Face repo ID, revision SHA, quantization format, and `.mlt` tile size/alignment.
3. **Exact Commands:** Reproducible CLI invocations for both Moelith and every baseline (`llama.cpp`, `KTransformers`, `Colibrì`, `Strata`) on identical prompts, context lengths, and temperatures.
4. **Quality + Speed Together (Never Speed Without Quality):**
   - Decode `tok/s` (mean, p50, p95), Prefill `tok/s`, TTFT (`ms`)
   - WikiText-2 Perplexity & reference KL-divergence delta
   - Peak VRAM (MB), Peak RAM (MB), Total NVMe bytes read per 100 tokens, Lookahead recall %, Speculative tree acceptance length $K$
