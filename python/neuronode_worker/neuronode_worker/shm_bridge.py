"""Zero-copy shared-memory bridge handing mapped buffers directly to `torch.UntypedStorage`.

- **Linux:** opens `/dev/shm/<name>` (or explicit `shm_dir`) and maps with `mmap.MAP_SHARED`.
- **macOS:** uses POSIX `shm_open(3)` via `ctypes` enforcing the 31-character name limit.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import mmap
import os
import platform
import string
from pathlib import Path

MACOS_SHM_NAME_MAX_LEN = 31
_ALLOWED_NAME_CHARS = set(string.ascii_letters + string.digits + "_-")


def validate_posix_shm_name(name: str) -> None:
    """Enforces macOS POSIX `shm_open` naming rules across all platforms."""
    if not name:
        raise ValueError("POSIX shm_open name must not be empty")
    if not name.startswith("/"):
        raise ValueError(f"POSIX shm_open name {name!r} must start with '/'")
    if len(name) > MACOS_SHM_NAME_MAX_LEN:
        raise ValueError(
            f"POSIX shm_open name {name!r} length {len(name)} exceeds "
            f"macOS {MACOS_SHM_NAME_MAX_LEN}-character limit"
        )
    body = name[1:]
    if not body or any(ch not in _ALLOWED_NAME_CHARS for ch in body):
        raise ValueError(f"POSIX shm_open name {name!r} contains invalid characters")


def default_uds_path() -> Path:
    """Matches Rust `neuronode-ipc::paths::default_uds_path()`."""
    if platform.system() == "Darwin":
        home = os.environ.get("HOME")
        if home:
            return Path(home) / "Library" / "Application Support" / "neuronode" / "worker.sock"
        return Path(os.environ.get("TMPDIR", "/tmp")) / "neuronode" / "worker.sock"
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        return Path(xdg) / "neuronode" / "worker.sock"
    return Path("/tmp") / "neuronode" / "worker.sock"


def _load_libc() -> ctypes.CDLL:
    lib_name = ctypes.util.find_library("c")
    if not lib_name:
        raise RuntimeError("failed to locate libc for POSIX shm_open")
    libc = ctypes.CDLL(lib_name, use_errno=True)
    libc.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
    libc.shm_open.restype = ctypes.c_int
    libc.shm_unlink.argtypes = [ctypes.c_char_p]
    libc.shm_unlink.restype = ctypes.c_int
    return libc


class SharedTensorBuffer:
    """Context-managed zero-copy mapping backed by Linux `/dev/shm` or macOS `shm_open`."""

    def __init__(
        self,
        name: str,
        byte_len: int,
        *,
        fd: int,
        mm: mmap.mmap,
        shm_dir: Path | None,
        use_posix_shm: bool,
        unlink_on_close: bool,
    ) -> None:
        self.name = name
        self.byte_len = byte_len
        self._fd = fd
        self._mm = mm
        self._shm_dir = shm_dir
        self._use_posix_shm = use_posix_shm
        self._unlink_on_close = unlink_on_close
        self._closed = False

    @classmethod
    def open_existing(
        cls,
        name: str,
        byte_len: int,
        *,
        readonly: bool = True,
        shm_dir: Path | None = None,
        use_posix_shm: bool | None = None,
    ) -> "SharedTensorBuffer":
        validate_posix_shm_name(name)
        if byte_len <= 0:
            raise ValueError("byte_len must be > 0")

        if use_posix_shm is None:
            use_posix_shm = platform.system() == "Darwin"

        if use_posix_shm:
            libc = _load_libc()
            flags = os.O_RDONLY if readonly else os.O_RDWR
            fd = libc.shm_open(name.encode("ascii"), flags, 0o600)
            if fd < 0:
                errno = ctypes.get_errno()
                raise OSError(errno, os.strerror(errno), name)
            resolved_dir = None
        else:
            resolved_dir = shm_dir if shm_dir is not None else Path("/dev/shm")
            path = resolved_dir / name[1:]
            flags = os.O_RDONLY if readonly else os.O_RDWR
            fd = os.open(path, flags)

        access = mmap.ACCESS_READ if readonly else mmap.ACCESS_WRITE
        mm = mmap.mmap(fd, byte_len, access=access)
        return cls(
            name=name,
            byte_len=byte_len,
            fd=fd,
            mm=mm,
            shm_dir=resolved_dir,
            use_posix_shm=use_posix_shm,
            unlink_on_close=False,
        )

    @classmethod
    def create(
        cls,
        name: str,
        byte_len: int,
        *,
        shm_dir: Path | None = None,
        use_posix_shm: bool | None = None,
        unlink_on_close: bool = True,
    ) -> "SharedTensorBuffer":
        validate_posix_shm_name(name)
        if byte_len <= 0:
            raise ValueError("byte_len must be > 0")

        if use_posix_shm is None:
            use_posix_shm = platform.system() == "Darwin"

        if use_posix_shm:
            libc = _load_libc()
            fd = libc.shm_open(name.encode("ascii"), os.O_CREAT | os.O_RDWR, 0o600)
            if fd < 0:
                errno = ctypes.get_errno()
                raise OSError(errno, os.strerror(errno), name)
            resolved_dir = None
        else:
            resolved_dir = shm_dir if shm_dir is not None else Path("/dev/shm")
            resolved_dir.mkdir(parents=True, exist_ok=True)
            path = resolved_dir / name[1:]
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)

        os.ftruncate(fd, byte_len)
        mm = mmap.mmap(fd, byte_len, access=mmap.ACCESS_WRITE)
        return cls(
            name=name,
            byte_len=byte_len,
            fd=fd,
            mm=mm,
            shm_dir=resolved_dir,
            use_posix_shm=use_posix_shm,
            unlink_on_close=unlink_on_close,
        )

    def as_memoryview(self) -> memoryview:
        """Returns a zero-copy `memoryview` over the mapped region.

        Callers must release the view (`with buf.as_memoryview() as mv:`) before closing.
        """
        return memoryview(self._mm)

    def write_bytes(self, data: bytes) -> None:
        if len(data) > self.byte_len:
            raise ValueError(f"payload {len(data)} exceeds region {self.byte_len}")
        self._mm[: len(data)] = data

    def sha256_or_blake3_check(self, expected_digest: bytes, algo: str = "blake3") -> bool:
        """Utility digest verification (uses `blake3` package if installed, else sha256)."""
        with self.as_memoryview() as mv:
            if algo == "blake3":
                import blake3  # type: ignore[import-not-found]

                return blake3.blake3(mv).digest() == expected_digest
            return hashlib.sha256(mv).digest() == expected_digest

    def to_torch_storage(self, offset: int = 0, byte_len: int | None = None):
        """Zero-copy view into `torch.UntypedStorage` backed directly by the mmap."""
        import torch  # type: ignore[import-not-found]

        length = self.byte_len - offset if byte_len is None else byte_len
        mv = self.as_memoryview()[offset : offset + length]
        return torch.UntypedStorage.from_buffer(mv, dtype=torch.uint8)

    def to_torch_tensor(self, dtype_name: str, shape: tuple[int, ...], offset: int = 0):
        """Zero-copy `torch.Tensor` constructed over `to_torch_storage`."""
        import torch  # type: ignore[import-not-found]

        dtype_map = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "int8": torch.int8,
        }
        if dtype_name not in dtype_map:
            raise ValueError(f"unsupported dtype: {dtype_name}")
        dtype = dtype_map[dtype_name]
        element_size = torch.tensor([], dtype=dtype).element_size()
        n_bytes = element_size
        for dim in shape:
            n_bytes *= dim
        storage = self.to_torch_storage(offset=offset, byte_len=n_bytes)
        return torch.empty(0, dtype=dtype).set_(storage, 0, shape)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._mm.close()
        finally:
            os.close(self._fd)
            if self._unlink_on_close:
                if self._use_posix_shm:
                    _load_libc().shm_unlink(self.name.encode("ascii"))
                elif self._shm_dir is not None:
                    try:
                        (self._shm_dir / self.name[1:]).unlink()
                    except FileNotFoundError:
                        pass

    def __enter__(self) -> "SharedTensorBuffer":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
