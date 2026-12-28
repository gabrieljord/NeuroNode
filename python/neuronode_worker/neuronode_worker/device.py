"""Compute backend selection across CUDA, Apple Silicon Metal/MPS, and CPU."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ComputeDevice:
    backend: str  # "cuda" | "mps" | "cpu"
    device_name: str
    unified_memory: bool


def select_device(prefer: str | None = None) -> ComputeDevice:
    """Selects the best available PyTorch accelerator (CUDA -> MPS -> CPU)."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return ComputeDevice(backend="cpu", device_name="cpu-no-torch", unified_memory=True)

    if prefer in (None, "cuda") and torch.cuda.is_available():
        return ComputeDevice(
            backend="cuda",
            device_name=torch.cuda.get_device_name(0),
            unified_memory=False,
        )
    if (
        prefer in (None, "mps")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return ComputeDevice(
            backend="mps",
            device_name="apple-silicon-mps",
            unified_memory=True,
        )
    return ComputeDevice(backend="cpu", device_name="cpu", unified_memory=True)
