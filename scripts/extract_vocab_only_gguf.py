#!/usr/bin/env python3
"""
Reproducibly extracts an untrimmed vocab-only GGUF (`n_tensors = 0`, metadata KV only)
from a source GGUF (e.g. Apache-2.0 Qwen3-4B) and generates golden token IDs using
the pinned system `llama-tokenize` binary for CI tokenizer parity testing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

EDGE_CASES = [
    "Hello, world!",
    "The capital of France is Paris.",
    "  leading   and\tmultiple\n\nnewlines   trailing  ",
    "Numbers: 0, 42, 1234567890, 3.14159",
    "Contractions: I'm, you're, we've, they'll, it's, don't, I'd",
    "Code: fn main() -> Result<(), Error> { println!(\"{:?}\", x); }",
    "Unicode: café, naïve, 日本語, 🚀🔥✨, ∑(x_i) ≥ 0",
    "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
]


def skip_gguf_value(f, vtype: int) -> None:
    if vtype in (0, 1, 7):
        f.seek(1, 1)
    elif vtype in (2, 3):
        f.seek(2, 1)
    elif vtype in (4, 5, 6):
        f.seek(4, 1)
    elif vtype in (10, 11, 12):
        f.seek(8, 1)
    elif vtype == 8:
        slen = struct.unpack("<Q", f.read(8))[0]
        f.seek(slen, 1)
    elif vtype == 9:
        etype, arr_len = struct.unpack("<IQ", f.read(12))
        fixed = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}.get(etype)
        if fixed is not None:
            f.seek(arr_len * fixed, 1)
        else:
            for _ in range(arr_len):
                skip_gguf_value(f, etype)
    else:
        raise ValueError(f"Unknown GGUF value type: {vtype}")


def extract_vocab_only_gguf(src: Path, dst: Path) -> str:
    with src.open("rb") as fin:
        hdr = fin.read(24)
        magic, ver, _n_tensors, n_kv = struct.unpack("<4sIQQ", hdr)
        if magic != b"GGUF":
            raise ValueError("Not a GGUF file")
        kv_start = fin.tell()
        for _ in range(n_kv):
            klen = struct.unpack("<Q", fin.read(8))[0]
            fin.seek(klen, 1)
            vtype = struct.unpack("<I", fin.read(4))[0]
            skip_gguf_value(fin, vtype)
        kv_end = fin.tell()
        fin.seek(kv_start)
        kv_bytes = fin.read(kv_end - kv_start)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as fout:
        # Write GGUF header with n_tensors = 0 and identical n_kv + KV payload, padded to 32B.
        fout.write(struct.pack("<4sIQQ", magic, ver, 0, n_kv))
        fout.write(kv_bytes)
        rem = fout.tell() % 32
        if rem:
            fout.write(b"\x00" * (32 - rem))

    return hashlib.sha256(dst.read_bytes()).hexdigest()


def run_llama_tokenize(gguf: Path, text: str) -> list[int]:
    res = subprocess.run(
        ["llama-tokenize", "-m", str(gguf), "--ids", "--no-bos", "-p", text],
        capture_output=True,
        text=True,
        check=True,
    )
    return [int(x) for x in re.findall(r"\d+", res.stdout)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-gguf", type=Path, required=True)
    ap.add_argument("--out-golden", type=Path, required=True)
    args = ap.parse_args()

    sha = extract_vocab_only_gguf(args.input, args.out_gguf)
    ver_res = subprocess.run(["llama-cli", "--version"], capture_output=True, text=True, check=True)
    ver = (ver_res.stdout + ver_res.stderr).strip().splitlines()[0]

    cases = []
    for text in EDGE_CASES:
        ids = run_llama_tokenize(args.out_gguf, text)
        cases.append({"text": text, "token_ids": ids})

    golden = {
        "source_model": f"<MODEL_DIR>/{args.input.name}",
        "vocab_only_gguf": args.out_gguf.name,
        "vocab_only_sha256": sha,
        "llama_cpp_version": ver,
        "cases": cases,
    }
    args.out_golden.parent.mkdir(parents=True, exist_ok=True)
    args.out_golden.write_text(json.dumps(golden, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_gguf} ({args.out_gguf.stat().st_size} B, sha256={sha})")
    print(f"Wrote {args.out_golden} ({len(cases)} golden cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
