"""Cross-platform PyTorch data-plane worker package for NeuroNode."""

from .device import ComputeDevice, select_device
from .shm_bridge import (
    MACOS_SHM_NAME_MAX_LEN,
    SharedTensorBuffer,
    default_uds_path,
    validate_posix_shm_name,
)

__all__ = [
    "ComputeDevice",
    "MACOS_SHM_NAME_MAX_LEN",
    "SharedTensorBuffer",
    "default_uds_path",
    "select_device",
    "validate_posix_shm_name",
]
