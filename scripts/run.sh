#!/usr/bin/env bash
# Convenience launcher for running the rustdemovectordb HTTP server.
#
# Usage:
#   ./scripts/run.sh                      # Start on 127.0.0.1:3000 with JSON persistence
#   ./scripts/run.sh --seed               # Preload examples/sample_knowledge.json if DB is empty
#   ./scripts/run.sh --memory --seed      # Run purely in memory with sample knowledge loaded
#   ./scripts/run.sh --port 8080 --release

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CARGO_FLAGS=()

usage() {
  cat <<'EOF'
Usage: ./scripts/run.sh [OPTIONS]

Starts the rustdemovectordb HTTP server with optional presets.

Options:
  --seed            Preload examples/sample_knowledge.json when starting an empty DB
  --seed-school     Preload examples/school_and_grocery_knowledge.json when starting an empty DB
  --memory          Run in pure in-memory mode (DB_PATH=memory)
  --port <PORT>     TCP port to listen on (default: 3000)
  --host <HOST>     Interface to bind to (default: 127.0.0.1)
  --release         Run the optimized release build
  --offline         Pass --offline to cargo run
  -h, --help        Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --seed)
      export SEED_FILE="$ROOT_DIR/examples/sample_knowledge.json"
      shift
      ;;
    --seed-school)
      export SEED_FILE="$ROOT_DIR/examples/school_and_grocery_knowledge.json"
      shift
      ;;
    --memory)
      export DB_PATH="memory"
      shift
      ;;
    --port)
      export PORT="${2:?Missing value for --port}"
      shift 2
      ;;
    --host)
      export HOST="${2:?Missing value for --host}"
      shift 2
      ;;
    --release)
      CARGO_FLAGS+=("--release")
      shift
      ;;
    --offline)
      CARGO_FLAGS+=("--offline")
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

exec cargo run "${CARGO_FLAGS[@]}"
