#!/usr/bin/env bash
set -euo pipefail

# Build a macOS Universal Binary (x86_64 + arm64) combining both slices with `lipo`.
# Note: macOS PyTorch workers MUST run natively in venv/uv with Metal/MPS (not Docker Desktop).
OUT_DIR="${1:-dist/macos}"
mkdir -p "${OUT_DIR}"

for target in "x86_64-apple-darwin" "aarch64-apple-darwin"; do
  echo "==> Building neuronode-net for ${target}"
  if command -v cargo-zigbuild >/dev/null 2>&1; then
    cargo zigbuild --release --package neuronode-net --target "${target}"
  else
    cargo build --release --package neuronode-net --target "${target}"
  fi
done

if ! command -v lipo >/dev/null 2>&1; then
  echo "error: lipo is required to combine macOS architectures into a universal binary" >&2
  exit 1
fi

lipo -create \
  "target/x86_64-apple-darwin/release/neuronode-net" \
  "target/aarch64-apple-darwin/release/neuronode-net" \
  -output "${OUT_DIR}/neuronode-net-universal-apple-darwin"

echo "Built macOS universal binary at ${OUT_DIR}/neuronode-net-universal-apple-darwin"
