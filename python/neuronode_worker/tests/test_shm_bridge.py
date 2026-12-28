import tempfile
import unittest
from pathlib import Path

from neuronode_worker.device import select_device
from neuronode_worker.shm_bridge import (
    MACOS_SHM_NAME_MAX_LEN,
    SharedTensorBuffer,
    validate_posix_shm_name,
)


class TestShmBridge(unittest.TestCase):
    def test_validate_posix_shm_name_rules(self) -> None:
        validate_posix_shm_name("/nn_1a2b_deadbeef")
        with self.assertRaises(ValueError):
            validate_posix_shm_name("missing_slash")
        with self.assertRaises(ValueError):
            validate_posix_shm_name("/" + "x" * MACOS_SHM_NAME_MAX_LEN)
        with self.assertRaises(ValueError):
            validate_posix_shm_name("/nn/invalid")

    def test_zero_copy_linux_dir_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shm_dir = Path(tmp)
            payload = bytes((i % 251) for i in range(4096))
            name = "/nn_py_roundtrip"
            with SharedTensorBuffer.create(
                name, len(payload), shm_dir=shm_dir, use_posix_shm=False, unlink_on_close=False
            ) as writer:
                writer.write_bytes(payload)

            with SharedTensorBuffer.open_existing(
                name, len(payload), readonly=True, shm_dir=shm_dir, use_posix_shm=False
            ) as reader:
                with reader.as_memoryview() as mv:
                    self.assertEqual(len(mv), len(payload))
                    self.assertEqual(mv.tobytes(), payload)

            (shm_dir / name[1:]).unlink()

    def test_device_selector_returns_valid_backend(self) -> None:
        dev = select_device()
        self.assertIn(dev.backend, {"cuda", "mps", "cpu"})


if __name__ == "__main__":
    unittest.main()
