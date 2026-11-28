# RFC-NNNN: Short Descriptive Title

- **Status:** Draft | Accepted | Implemented | Superseded
- **Created:** YYYY-MM-DD
- **Crates Affected:** `moelith-...`

## 1. Motivation & Problem Statement

Why does this subsystem or change need to exist? What hardware or algorithmic bottleneck does it solve?

## 2. Detailed Design

Exact binary layouts, trait contracts, algorithms, concurrency invariants, and failure modes.

## 3. Numerical & Performance Invariants

- Maximum permitted logit/KL-divergence/perplexity delta against reference.
- Target memory/bandwidth/latency bounds and how they will be measured via `tools/moelith-bench`.

## 4. Verification & Adversarial Test Plan

- Unit tests, integration tests, real-hardware smoke tests, and failure-injection scenarios.

## 5. Alternatives Considered

What simpler or competing designs were evaluated and why were they rejected?
