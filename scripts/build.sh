#!/usr/bin/env bash
# Build script for rustdemovectordb (debug or release, with optional rustdoc HTML).
#
# Usage:
#   ./scripts/build.sh              # Build debug binary
#   ./scripts/build.sh --release    # Build optimized release binary
#   ./scripts/build.sh --docs       # Also generate rustdoc HTML documentation
#   ./scripts/build.sh --offline    # Build strictly from cached Cargo crates

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PROFILE="debug"
BUILD_DOCS=false
CARGO_FLAGS=()

usage() {
  cat <<'EOF'
Usage: ./scripts/build.sh [OPTIONS]

Compiles the rustdemovectordb server binary and library.

Options:
  --release   Build with full LLVM optimizations (recommended for production/benchmarks)
  --docs      Also generate local HTML API docs (target/doc/rustdemovectordb/index.html)
  --offline   Build without network access using cached crates
  -h, --help  Show this help message
EOF
}

for arg in "$@"; do
  case "$arg" in
    --release)
      PROFILE="release"
      CARGO_FLAGS+=("--release")
      ;;
    --docs)
      BUILD_DOCS=true
      ;;
    --offline)
      CARGO_FLAGS+=("--offline")
      ;;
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

echo "==> Building rustdemovectordb ($PROFILE profile)..."
cargo build "${CARGO_FLAGS[@]}"

BIN_PATH="$ROOT_DIR/target/$PROFILE/rustdemovectordb"
if [ -f "$BIN_PATH" ]; then
  BIN_SIZE="$(ls -lh "$BIN_PATH" | awk '{print $5}')"
  echo "==> Built binary: $BIN_PATH ($BIN_SIZE)"
fi

if [ "$BUILD_DOCS" = true ]; then
  echo "==> Generating rustdoc HTML documentation..."
  DOC_FLAGS=(--no-deps)
  for f in "${CARGO_FLAGS[@]}"; do
    if [ "$f" = "--offline" ]; then
      DOC_FLAGS+=("--offline")
    fi
  done
  cargo doc "${DOC_FLAGS[@]}"
  echo "==> Docs generated at: $ROOT_DIR/target/doc/rustdemovectordb/index.html"
fi

echo "Build finished successfully."
