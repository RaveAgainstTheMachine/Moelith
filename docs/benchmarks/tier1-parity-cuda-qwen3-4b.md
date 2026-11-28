# Tier-1 Teacher-Forced Logit Parity Report

- **Model:** `<MODEL_DIR>/Qwen3-4B-Q4_K_M.gguf`
- **GGUF SHA-256:** `f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a`
- **Moelith Backend:** `cuda` (`vram_mb=4096`)
- **Pinned `llama.cpp`:** `version: 1.0.0-dev (build 12359, commit b1b770d90d)` (both `llama-tokenize` and `libllama.so`)
- **Positions Evaluated:** `13` (`785,6722,315,9625,374,12095,13,20721,4938,14043,19819,6816,13`)
- **Noise Floor Reference:** llama.cpp CPU (Q8_K act) vs GPU (FP16/FP32 act) on same Q4_K_M GGUF
  - `mean_kl = 2.630472e-02`, `max_kl = 2.985781e-01`, `max_abs_err = 4.371507e+00`, `top1_match = 12/13`, `margin>=0.5_match = 11/11`
- **Pre-Committed KL Gate (`max(1e-3, 2 * noise_floor)`):** `5.260944e-02`

## Moelith vs `llama.cpp` Results

| Reference | Mean KL-div | Max KL-div | Max Abs Err | Top-1 Match | Margin ≥ 0.5 (logits) Qualifying | Margin ≥ 0.5 Match | Gate (`<= 5.261e-02`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `llama.cpp` GPU (FP16/FP32 act) | `8.240077e-4` | `2.870387e-3` | `3.918893e-1` | `13/13` | `11/13` | `11/11` | `PASS` |
| `llama.cpp` CPU (`Q8_K` act) | `2.943094e-2` | `3.437248e-1` | `4.513166e0` | `12/13` | `11/13` | `11/11` | `PASS` |
