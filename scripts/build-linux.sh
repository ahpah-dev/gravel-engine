#!/usr/bin/env bash
set -euo pipefail
echo "Building Gravel Engine (release)..."
cargo build --release --workspace
echo ""
echo "Binary ready at: target/release/gravel"
echo "Try: ./target/release/gravel doctor"
echo "Try: ./target/release/gravel bench"
echo "Try: ./target/release/gravel plan all"
