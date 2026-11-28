#!/bin/sh
set -eu

# Moelith Mandatory Pre-Flight Verification Harness
# Run before every commit, PR, or release.

REPO_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$REPO_ROOT"

echo "[preflight 1/5] Checking repository hygiene & zero private leaks..."
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  FILE_LIST="$(git ls-files)"
else
  FILE_LIST="$(find . -maxdepth 4 -type f ! -path './target/*' ! -path './.git/*' | sed 's|^\./||')"
fi

LEAKS=""
for f in $FILE_LIST; do
  [ -f "$f" ] || continue
  case "$f" in
    scripts/preflight.sh|*.png|*.jpg|*.ico) continue ;;
  esac
  if grep -En '(10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|192\.168\.[0-9]{1,3}\.[0-9]{1,3}|/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})' "$f" >/dev/null 2>&1; then
    LEAKS="${LEAKS}\n  LEAK in ${f}"
  fi
done
if [ -n "$LEAKS" ]; then
  printf "ERROR: Private IP, home path, or secret detected:%b\n" "$LEAKS" >&2
  exit 1
fi
echo "  ✓ 0 private data leaks"

echo "[preflight 2/5] Checking SemVer 2.0.0 parity across manifests..."
CARGO_VER="$(awk -F'"' '/^version = / { print $2; exit }' Cargo.toml)"
HEADER_VER="$(awk -F'"' '/MOELITH_VERSION_STRING/ { print $2; exit }' include/moelith/c_api.h)"
if [ -z "$CARGO_VER" ] || [ "$CARGO_VER" != "$HEADER_VER" ]; then
  echo "ERROR: Version mismatch: Cargo.toml=${CARGO_VER} vs include/moelith/c_api.h=${HEADER_VER}" >&2
  exit 1
fi
if ! grep -Fq "(\`v${CARGO_VER}\`)" AGENTS.md; then
  echo "ERROR: AGENTS.md does not reference v${CARGO_VER}" >&2
  exit 1
fi
if ! grep -Fq "## [${CARGO_VER}]" CHANGELOG.md; then
  echo "ERROR: CHANGELOG.md missing section ## [${CARGO_VER}]" >&2
  exit 1
fi
echo "  ✓ SemVer parity verified: v${CARGO_VER}"

echo "[preflight 3/5] Validating POSIX shell scripts..."
for shf in scripts/*.sh; do
  [ -f "$shf" ] && sh -n "$shf"
done
echo "  ✓ Shell scripts syntax valid"

echo "[preflight 4/5] Running rustfmt & clippy (-D warnings)..."
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
echo "  ✓ rustfmt & clippy passed"

echo "[preflight 5/5] Running full workspace test suite..."
cargo test --workspace
echo "[preflight] All checks passed!"
