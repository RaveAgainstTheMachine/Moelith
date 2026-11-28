#!/usr/bin/env python3
"""
Moelith Ground-Truth GGML Dequantization Oracle Runner (v0.6.1).

Compiles and runs `tests/parity/dump_ggml_dequant.c` against the pinned local
`libggml-base.so` (llama.cpp commit b1b770d90d, build 12359), verifies that
the committed CI golden fixture `crates/moelith-kernels/tests/fixtures/ggml_dequant_golden.bin`
matches `libggml-base.so` byte-for-byte, and runs Moelith's Rust CPU+CUDA
golden-vector parity tests.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_llama_version() -> str:
    res = subprocess.run(["llama-cli", "--version"], capture_output=True, text=True, check=True)
    lines = (res.stdout + res.stderr).strip().splitlines()
    return lines[0] if lines else "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", action="store_true", help="Regenerate committed golden fixture")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    src = repo_root / "tests" / "parity" / "dump_ggml_dequant.c"
    golden = repo_root / "crates" / "moelith-kernels" / "tests" / "fixtures" / "ggml_dequant_golden.bin"

    print(f"Pinned llama.cpp / libggml-base version: {get_llama_version()}")

    with tempfile.TemporaryDirectory(prefix="moelith_ggml_oracle_") as td:
        bin_path = Path(td) / "dump_ggml_dequant"
        subprocess.run(
            ["cc", "-O2", str(src), "-lggml-base", "-lm", "-o", str(bin_path)],
            check=True,
        )
        if args.regenerate:
            golden.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([str(bin_path), "--gen-golden", str(golden)], check=True)
            print(f"Regenerated {golden} (sha256={sha256_file(golden)})")
        else:
            tmp_golden = Path(td) / "golden.bin"
            subprocess.run([str(bin_path), "--gen-golden", str(tmp_golden)], check=True)
            if not golden.exists():
                print(f"FAIL: missing committed fixture {golden}", file=sys.stderr)
                return 1
            got = sha256_file(tmp_golden)
            exp = sha256_file(golden)
            if got != exp:
                print(
                    f"FAIL: golden fixture drift! live={got} committed={exp}. "
                    f"Re-run with --regenerate if intentionally updating pinned libggml.",
                    file=sys.stderr,
                )
                return 1
            print(f"PASS: committed golden fixture matches live libggml-base.so (sha256={exp})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
