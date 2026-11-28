#!/usr/bin/env python3
"""Verifies that benchmark ratios cited in docs match raw CSV bytes verbatim."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CSV_PATH = REPO / "docs" / "benchmarks" / "phase2-coalesced-baseline.csv"


def main() -> int:
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    seq = next(r for r in rows if r["mode"] == "sequential_k1")
    coal = next(r for r in rows if r["mode"] == "coalesced_k8" and float(r["cache_bias_eps"]) == 0.0)

    seq_bytes = int(seq["nvme_bytes"])
    coal_bytes = int(coal["nvme_bytes"])
    seq_reads = int(seq["nvme_reads"])
    coal_reads = int(coal["nvme_reads"])

    byte_ratio = seq_bytes / coal_bytes
    read_ratio = seq_reads / coal_reads
    expected_ratio_str = f"{byte_ratio:.2f}×"

    print(
        f"CSV verified: {seq_bytes} -> {coal_bytes} B ({byte_ratio:.4f}x -> {expected_ratio_str}), "
        f"reads {seq_reads} -> {coal_reads} ({read_ratio:.2f}x)"
    )

    docs = [
        REPO / "CHANGELOG.md",
        REPO / "docs" / "MASTER_PLAN.md",
        REPO / "docs" / "benchmarks" / "phase2-coalesced-rtx4090.md",
    ]
    failed = False
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        if expected_ratio_str not in text:
            print(f"ERROR: {doc.relative_to(REPO)} missing expected ratio '{expected_ratio_str}'", file=sys.stderr)
            failed = True
        if "10.42×" in text or "243.7 MB" in text:
            print(f"ERROR: {doc.relative_to(REPO)} still contains stale 10.42x/243.7 MB claim", file=sys.stderr)
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
