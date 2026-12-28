#!/usr/bin/env bash
set -euo pipefail

# Build multi-arch OCI worker image for Linux amd64 & arm64 (CUDA or CPU fallback).
IMAGE_TAG="${1:-ghcr.io/neuronode/worker:latest}"
TORCH_EXTRA="${TORCH_EXTRA:-cpu}"
BASE_IMAGE="${BASE_IMAGE:-python:3.12-slim}"

docker buildx build \
  --platform linux/amd64,linux/arm64 \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  --build-arg "TORCH_EXTRA=${TORCH_EXTRA}" \
  -f packaging/Dockerfile.worker \
  -t "${IMAGE_TAG}" \
  .
