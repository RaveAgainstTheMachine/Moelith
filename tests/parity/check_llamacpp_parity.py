#!/usr/bin/env python3
"""
Moelith Tier-1 Teacher-Forced Logit Parity Harness (Milestone 5A).

Compares Moelith's raw FP32 logits against the single pinned system llama.cpp
shared library (`libllama.so` + `llama-tokenize` from the same build/commit).

Measures:
  1. Empirical activation-quantization noise floor (`llama.cpp` CPU Q8_K-act vs GPU FP16-act
     on the identical GGUF weights, or optional F16 reference GGUF).
  2. Teacher-forced per-position FP64 KL-divergence `KL(P_ref || P_moelith)`, `max_abs_err`,
     top-1 agreement, and exact greedy match on `top1 - top2 >= 0.5` (logit units).
  3. Pre-committed gate: `mean_kl <= max(1e-3, 2 * measured_noise_floor)`.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

MAGIC = b"MLTLOG01"
CLEAR_MARGIN_LOGITS = 0.5
DEFAULT_PROMPT = (
    "The capital of France is Paris. In computer architecture, virtual memory maps "
    "logical addresses to physical pages across tiered storage."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def get_llama_version() -> str:
    res = subprocess.run(
        ["llama-cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = (res.stdout + res.stderr).strip().splitlines()
    return out[0] if out else "unknown"


def compile_dumper(repo_root: Path, out_bin: Path) -> None:
    src = repo_root / "tests" / "parity" / "dump_llama_logits.c"
    subprocess.run(
        ["cc", "-O2", str(src), "-lllama", "-o", str(out_bin)],
        check=True,
    )


def tokenize_with_llama(gguf: Path, prompt: str) -> list[int]:
    res = subprocess.run(
        ["llama-tokenize", "-m", str(gguf), "--ids", "-p", prompt],
        capture_output=True,
        text=True,
        check=True,
    )
    nums = re.findall(r"\d+", res.stdout)
    if not nums:
        raise RuntimeError(f"llama-tokenize produced no token IDs: {res.stdout!r} {res.stderr!r}")
    return [int(x) for x in nums]


def read_mltlog(path: Path) -> tuple[list[int], int, list[list[float]]]:
    with path.open("rb") as f:
        hdr = f.read(16)
        if len(hdr) != 16 or hdr[:8] != MAGIC:
            raise ValueError(f"Invalid MLTLOG01 header in {path}")
        n_pos, vocab = struct.unpack("<II", hdr[8:16])
        toks = list(struct.unpack(f"<{n_pos}I", f.read(4 * n_pos)))
        logits: list[list[float]] = []
        fmt = f"<{vocab}f"
        for _ in range(n_pos):
            logits.append(list(struct.unpack(fmt, f.read(4 * vocab))))
    return toks, vocab, logits


def kl_and_stats(p_logits: list[float], q_logits: list[float]) -> tuple[float, float, int, int, float]:
    p_max = max(p_logits)
    q_max = max(q_logits)
    p_lse = p_max + math.log(sum(math.exp(v - p_max) for v in p_logits))
    q_lse = q_max + math.log(sum(math.exp(v - q_max) for v in q_logits))

    kl = 0.0
    max_abs = 0.0
    best_idx = 0
    best_val = -math.inf
    second_val = -math.inf
    q_best_idx = 0
    q_best_val = -math.inf

    for i, (pv, qv) in enumerate(zip(p_logits, q_logits)):
        lp = pv - p_lse
        lq = qv - q_lse
        p = math.exp(lp)
        if p > 0.0:
            kl += p * (lp - lq)
        d = abs(pv - qv)
        if d > max_abs:
            max_abs = d
        if pv > best_val:
            second_val = best_val
            best_val = pv
            best_idx = i
        elif pv > second_val:
            second_val = pv
        if qv > q_best_val:
            q_best_val = qv
            q_best_idx = i

    return max(kl, 0.0), max_abs, best_idx, q_best_idx, best_val - second_val


def compare_mltlog_files(ref_path: Path, cand_path: Path) -> dict[str, float | int]:
    toks_a, vocab_a, logs_a = read_mltlog(ref_path)
    toks_b, vocab_b, logs_b = read_mltlog(cand_path)
    if toks_a != toks_b or vocab_a != vocab_b:
        raise ValueError("MLTLOG01 token/vocab mismatch")
    n_pos = len(toks_a)
    kl_sum = 0.0
    max_kl = 0.0
    max_abs = 0.0
    top1_ok = 0
    margin_qual = 0
    margin_ok = 0
    for pa, pb in zip(logs_a, logs_b):
        kl, ma, ra, rb, margin = kl_and_stats(pa, pb)
        kl_sum += kl
        max_kl = max(max_kl, kl)
        max_abs = max(max_abs, ma)
        if ra == rb:
            top1_ok += 1
        if margin >= CLEAR_MARGIN_LOGITS:
            margin_qual += 1
            if ra == rb:
                margin_ok += 1
    return {
        "n_pos": n_pos,
        "mean_kl": kl_sum / n_pos,
        "max_kl": max_kl,
        "max_abs": max_abs,
        "top1_ok": top1_ok,
        "margin_qual": margin_qual,
        "margin_ok": margin_ok,
    }


def parse_moelith_compare(stdout: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" in line and not line.startswith("pos,"):
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    return kv


def main() -> int:
    ap = argparse.ArgumentParser(description="Moelith Tier-1 teacher-forced logit parity harness")
    ap.add_argument("--gguf", type=Path, required=True, help="Path to Q4_K_M GGUF checkpoint")
    ap.add_argument("--f16-gguf", type=Path, default=None, help="Optional F16/BF16 reference GGUF")
    ap.add_argument("--mlt", type=Path, default=None, help="Pre-packed .mlt (packs to /tmp if omitted)")
    ap.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    ap.add_argument("--tokens", type=str, default=None, help="Explicit comma-separated token IDs")
    ap.add_argument("--backend", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Moelith compute backend")
    ap.add_argument("--vram-mb", type=int, default=None, help="Optional VRAM budget in MiB for Moelith")
    ap.add_argument("--report", type=Path, default=None, help="Optional Markdown report output path")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    moelith_bin = repo_root / "target" / "release" / "moelith"
    pack_bin = repo_root / "target" / "release" / "moelith-pack"
    if not moelith_bin.exists() or not pack_bin.exists():
        subprocess.run(
            ["cargo", "build", "--release", "--bin", "moelith", "--bin", "moelith-pack"],
            cwd=repo_root,
            check=True,
        )

    llama_ver = get_llama_version()
    gguf_sha = sha256_file(args.gguf)
    tokens = (
        [int(x.strip()) for x in args.tokens.split(",") if x.strip()]
        if args.tokens
        else tokenize_with_llama(args.gguf, args.prompt)
    )
    tok_csv = ",".join(str(t) for t in tokens)

    with tempfile.TemporaryDirectory(prefix="moelith_parity_") as td:
        tmp = Path(td)
        dumper = tmp / "dump_llama_logits"
        compile_dumper(repo_root, dumper)

        mlt_path = args.mlt if args.mlt else (tmp / "model.mlt")
        if not mlt_path.exists():
            subprocess.run(
                [str(pack_bin), "--input", str(args.gguf), "--output", str(mlt_path)],
                check=True,
            )

        llama_cpu_bin = tmp / "llama_cpu.bin"
        llama_gpu_bin = tmp / "llama_gpu.bin"
        subprocess.run([str(dumper), str(args.gguf), tok_csv, str(llama_cpu_bin), "0"], check=True)
        subprocess.run([str(dumper), str(args.gguf), tok_csv, str(llama_gpu_bin), "99"], check=True)

        # Noise floor: if F16 GGUF is supplied, compare Q4_K_M vs F16; otherwise compare
        # llama.cpp GPU (FP16/FP32 act) vs llama.cpp CPU (Q8_K act) on identical weights.
        if args.f16_gguf:
            f16_bin = tmp / "llama_f16.bin"
            subprocess.run([str(dumper), str(args.f16_gguf), tok_csv, str(f16_bin), "99"], check=True)
            floor_stats = compare_mltlog_files(f16_bin, llama_cpu_bin)
            floor_label = "llama.cpp Q4_K_M (CPU) vs F16"
        else:
            floor_stats = compare_mltlog_files(llama_gpu_bin, llama_cpu_bin)
            floor_label = "llama.cpp CPU (Q8_K act) vs GPU (FP16/FP32 act) on same Q4_K_M GGUF"

        noise_floor = float(floor_stats["mean_kl"])
        gate_kl = max(1e-3, 2.0 * noise_floor)

        moelith_base_cmd = [
            str(moelith_bin),
            "eval-tokens",
            str(mlt_path),
            "--backend",
            args.backend,
        ]
        if args.vram_mb is not None:
            moelith_base_cmd.extend(["--vram-mb", str(args.vram_mb)])

        res_gpu = subprocess.run(
            [*moelith_base_cmd, "--compare-logits", str(llama_gpu_bin)],
            capture_output=True,
            text=True,
            check=True,
        )
        res_cpu = subprocess.run(
            [*moelith_base_cmd, "--compare-logits", str(llama_cpu_bin)],
            capture_output=True,
            text=True,
            check=True,
        )
        m_gpu = parse_moelith_compare(res_gpu.stdout)
        m_cpu = parse_moelith_compare(res_cpu.stdout)

        moelith_vs_gpu_kl = float(m_gpu["MEAN_KL"])
        moelith_vs_cpu_kl = float(m_cpu["MEAN_KL"])
        passed = moelith_vs_gpu_kl <= gate_kl and moelith_vs_cpu_kl <= gate_kl

        backend_line = f"- **Moelith Backend:** `{args.backend}`" + (
            f" (`vram_mb={args.vram_mb}`)" if args.vram_mb is not None else ""
        )
        summary = f"""# Tier-1 Teacher-Forced Logit Parity Report

- **Model:** `<MODEL_DIR>/{args.gguf.name}`
- **GGUF SHA-256:** `{gguf_sha}`
{backend_line}
- **Pinned `llama.cpp`:** `{llama_ver}` (both `llama-tokenize` and `libllama.so`)
- **Positions Evaluated:** `{len(tokens)}` (`{tok_csv}`)
- **Noise Floor Reference:** {floor_label}
  - `mean_kl = {noise_floor:.6e}`, `max_kl = {floor_stats['max_kl']:.6e}`, `max_abs_err = {floor_stats['max_abs']:.6e}`, `top1_match = {floor_stats['top1_ok']}/{floor_stats['n_pos']}`, `margin>=0.5_match = {floor_stats['margin_ok']}/{floor_stats['margin_qual']}`
- **Pre-Committed KL Gate (`max(1e-3, 2 * noise_floor)`):** `{gate_kl:.6e}`

## Moelith vs `llama.cpp` Results

| Reference | Mean KL-div | Max KL-div | Max Abs Err | Top-1 Match | Margin ≥ 0.5 (logits) Qualifying | Margin ≥ 0.5 Match | Gate (`<= {gate_kl:.3e}`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `llama.cpp` GPU (FP16/FP32 act) | `{m_gpu['MEAN_KL']}` | `{m_gpu['MAX_KL']}` | `{m_gpu['MAX_ABS_ERR']}` | `{m_gpu['TOP1_MATCH']}` | `{m_gpu['MARGIN_0_5_QUALIFYING']}` | `{m_gpu['MARGIN_0_5_MATCH']}` | `{'PASS' if moelith_vs_gpu_kl <= gate_kl else 'FAIL'}` |
| `llama.cpp` CPU (`Q8_K` act) | `{m_cpu['MEAN_KL']}` | `{m_cpu['MAX_KL']}` | `{m_cpu['MAX_ABS_ERR']}` | `{m_cpu['TOP1_MATCH']}` | `{m_cpu['MARGIN_0_5_QUALIFYING']}` | `{m_cpu['MARGIN_0_5_MATCH']}` | `{'PASS' if moelith_vs_cpu_kl <= gate_kl else 'FAIL'}` |
"""
        print(summary)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(summary, encoding="utf-8")

        return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
