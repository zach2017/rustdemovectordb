#!/usr/bin/env bash
# Complete test and quality verification script for rustdemovectordb.
#
# Usage:
#   ./scripts/test.sh               # Full suite: fmt, clippy, unit/integration/doc tests, rustdoc, shell syntax
#   ./scripts/test.sh --quick       # Fast loop: unit, integration, and doc tests only
#   ./scripts/test.sh --offline     # Run all Cargo steps without network access
#   ./scripts/test.sh --no-fmt      # Skip rustfmt check

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

QUICK=false
SKIP_FMT=false
OFFLINE_FLAG=()

usage() {
  cat <<'EOF'
Usage: ./scripts/test.sh [OPTIONS]

Runs formatting checks, Clippy lints, unit tests, HTTP integration tests,
doc-tests, rustdoc verification, and shell script syntax validation.

Options:
  --quick     Run `cargo test` only (skip fmt, clippy, docs, and shell checks)
  --offline   Pass --offline to all Cargo commands
  --no-fmt    Skip `cargo fmt --check`
  -h, --help  Show this help message
EOF
}

for arg in "$@"; do
  case "$arg" in
    --quick) QUICK=true ;;
    --offline) OFFLINE_FLAG=("--offline") ;;
    --no-fmt) SKIP_FMT=true ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [ "$QUICK" = false ]; then
  if [ "$SKIP_FMT" = false ]; then
    echo "==> 1/5 Checking formatting (cargo fmt --check)..."
    cargo fmt --check
  else
    echo "==> 1/5 Skipping formatting check (--no-fmt)"
  fi

  echo "==> 2/5 Running Clippy linter (-D warnings)..."
  cargo clippy "${OFFLINE_FLAG[@]}" --all-targets -- -D warnings
fi

echo "==> 3/5 Running unit, integration, and doc tests (cargo test)..."
cargo test "${OFFLINE_FLAG[@]}"

if [ "$QUICK" = false ]; then
  echo "==> 4/5 Verifying rustdoc builds cleanly (cargo doc --no-deps)..."
  cargo doc "${OFFLINE_FLAG[@]}" --no-deps

  echo "==> 5/5 Checking shell script syntax (bash -n)..."
  for script in "$ROOT_DIR"/scripts/*.sh "$ROOT_DIR/examples/demo.sh"; do
    if [ -f "$script" ]; then
      bash -n "$script"
      echo "  ok: ${script#"$ROOT_DIR"/}"
    fi
  done
fi

echo
echo "All checks passed!"
