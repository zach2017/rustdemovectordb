#!/usr/bin/env bash
# First-time developer environment setup for rustdemovectordb.
#
# Usage:
#   ./scripts/setup.sh              # Verify toolchain, add rustfmt/clippy, fetch crates, run cargo check
#   ./scripts/setup.sh --offline    # Skip network crate fetch (use local Cargo cache only)
#   ./scripts/setup.sh --install-rust  # Install Rust via rustup if rustc/cargo are missing

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OFFLINE=false
INSTALL_RUST=false

usage() {
  cat <<'EOF'
Usage: ./scripts/setup.sh [OPTIONS]

Sets up the local Rust toolchain components and Cargo dependencies for rustdemovectordb.

Options:
  --offline        Use locally cached crates without accessing crates.io
  --install-rust   Automatically run rustup installer if rustc/cargo are not found
  -h, --help       Show this help message
EOF
}

for arg in "$@"; do
  case "$arg" in
    --offline) OFFLINE=true ;;
    --install-rust) INSTALL_RUST=true ;;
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

echo "==> Checking Rust toolchain..."
if ! command -v rustc >/dev/null 2>&1 || ! command -v cargo >/dev/null 2>&1; then
  if [ "$INSTALL_RUST" = true ]; then
    echo "Installing Rust via rustup..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
  else
    echo "Error: rustc and/or cargo were not found on PATH." >&2
    echo "Install Rust from https://rustup.rs or re-run with: ./scripts/setup.sh --install-rust" >&2
    exit 1
  fi
fi

rustc --version
cargo --version

echo "==> Checking rustfmt and clippy components..."
if command -v rustup >/dev/null 2>&1; then
  if ! cargo fmt --version >/dev/null 2>&1; then
    echo "Installing rustfmt component..."
    rustup component add rustfmt
  else
    echo "rustfmt: $(cargo fmt --version)"
  fi

  if ! cargo clippy --version >/dev/null 2>&1; then
    echo "Installing clippy component..."
    rustup component add clippy
  else
    echo "clippy: $(cargo clippy --version)"
  fi
else
  echo "Note: rustup not found; skipping automatic rustfmt/clippy component installation."
fi

echo "==> Preparing local directories and executable permissions..."
mkdir -p "$ROOT_DIR/data"
chmod +x "$ROOT_DIR"/scripts/*.sh "$ROOT_DIR/examples/demo.sh" 2>/dev/null || true

if [ "$OFFLINE" = true ]; then
  echo "==> Verifying project compiles offline..."
  cargo check --offline --all-targets
else
  echo "==> Fetching Cargo dependencies..."
  cargo fetch
  echo "==> Verifying project compiles..."
  cargo check --all-targets
fi

cat <<'EOF'

Setup complete! Next steps:
  ./scripts/test.sh                # Run formatting, clippy, unit/integration/doc tests
  ./scripts/build.sh --release     # Build optimized production binary
  ./scripts/run.sh --seed          # Start server with sample knowledge base on :3000
EOF
