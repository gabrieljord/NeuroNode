#!/usr/bin/env bash
set -euo pipefail

# Cross-compile static musl Rust control-plane binaries for Linux x86_64 and aarch64.
# Requires `cargo-zigbuild` (preferred) or `cross`.
OUT_DIR="${1:-dist/linux}"
mkdir -p "${OUT_DIR}"

TARGETS=(
  "x86_64-unknown-linux-musl"
  "aarch64-unknown-linux-musl"
)

if command -v cargo-zigbuild >/dev/null 2>&1; then
  BUILDER=(cargo zigbuild --release --package neuronode-net)
elif command -v cross >/dev/null 2>&1; then
  BUILDER=(cross build --release --package neuronode-net)
else
  echo "error: install cargo-zigbuild or cross to cross-compile Linux static binaries" >&2
  exit 1
fi

for target in "${TARGETS[@]}"; do
  echo "==> Building neuronode-net for ${target}"
  "${BUILDER[@]}" --target "${target}"
  cp "target/${target}/release/neuronode-net" "${OUT_DIR}/neuronode-net-${target}"
done

echo "Built Linux binaries in ${OUT_DIR}"
