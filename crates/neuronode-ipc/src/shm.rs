//! Zero-copy shared-memory tensor bridge supporting Linux `/dev/shm` and macOS POSIX `shm_open`.

use std::ffi::CString;
use std::fs::{self, OpenOptions};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use thiserror::Error;

use crate::paths::{
    PathError, SHM_PREFIX, default_dev_shm_dir, shm_filename, validate_posix_shm_name,
};
use crate::proto::{ShmHandle, ShmPlatform};
use crate::state::{StateError, StateStore};

/// Errors produced by shared-memory creation, mapping, or cleanup operations.
#[derive(Debug, Error)]
pub enum ShmError {
    #[error("invalid shared memory name: {0}")]
    Path(#[from] PathError),
    #[error("shared memory length must be > 0")]
    ZeroLength,
    #[error("buffer length {buf_len} exceeds mapped region length {region_len}")]
    Overflow { buf_len: usize, region_len: usize },
    #[error("I/O error on shared memory '{name}': {source}")]
    Io {
        name: String,
        #[source]
        source: std::io::Error,
    },
    #[error("state store error during SHM cleanup: {0}")]
    State(#[from] StateError),
}

/// Platform backing mechanism for zero-copy tensor handoff.
#[derive(Debug, Clone)]
pub enum ShmBackend {
    /// Linux file-backed tmpfs under `/dev/shm` (or an isolated directory for tests).
    LinuxDevShm { dir: PathBuf },
    /// macOS / POSIX `shm_open(3)` namespace (strictly `<= 31`-character names).
    PosixShmOpen,
}

impl ShmBackend {
    /// Returns the native backend for the current operating system.
    pub fn native() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::PosixShmOpen
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self::LinuxDevShm {
                dir: default_dev_shm_dir(),
            }
        }
    }

    /// Returns a `LinuxDevShm` backend rooted at `dir` (ideal for isolated tests/containers).
    pub fn with_dir(dir: impl Into<PathBuf>) -> Self {
        Self::LinuxDevShm { dir: dir.into() }
    }

    pub fn platform_proto(&self) -> ShmPlatform {
        match self {
            Self::LinuxDevShm { .. } => ShmPlatform::LinuxDevShm,
            Self::PosixShmOpen => ShmPlatform::MacosPosixShmOpen,
        }
    }

    /// Creates and maps a new read/write shared memory region holding `byte_len` bytes.
    pub fn create(&self, name: &str, byte_len: usize) -> Result<SharedTensorRegion, ShmError> {
        validate_posix_shm_name(name)?;
        if byte_len == 0 {
            return Err(ShmError::ZeroLength);
        }

        let _span = tracing::info_span!("shm.create", shm_name = name, byte_len).entered();

        let (fd_guard, path) = match self {
            Self::LinuxDevShm { dir } => {
                fs::create_dir_all(dir).map_err(|source| ShmError::Io {
                    name: name.to_string(),
                    source,
                })?;
                let file_name = shm_filename(name)?;
                let full_path = dir.join(file_name);
                let file = OpenOptions::new()
                    .create(true)
                    .truncate(true)
                    .read(true)
                    .write(true)
                    .open(&full_path)
                    .map_err(|source| ShmError::Io {
                        name: name.to_string(),
                        source,
                    })?;
                let fd = file.as_raw_fd();
                let ret = unsafe { libc::ftruncate(fd, byte_len as libc::off_t) };
                if ret != 0 {
                    return Err(ShmError::Io {
                        name: name.to_string(),
                        source: std::io::Error::last_os_error(),
                    });
                }
                (FdHolder::File(file), Some(full_path))
            }
            Self::PosixShmOpen => {
                let c_name = CString::new(name).map_err(|_| {
                    ShmError::Path(PathError::InvalidShmNameChars(name.to_string()))
                })?;
                let fd =
                    unsafe { libc::shm_open(c_name.as_ptr(), libc::O_CREAT | libc::O_RDWR, 0o600) };
                if fd < 0 {
                    return Err(ShmError::Io {
                        name: name.to_string(),
                        source: std::io::Error::last_os_error(),
                    });
                }
                let ret = unsafe { libc::ftruncate(fd, byte_len as libc::off_t) };
                if ret != 0 {
                    let err = std::io::Error::last_os_error();
                    unsafe {
                        libc::close(fd);
                        libc::shm_unlink(c_name.as_ptr());
                    }
                    return Err(ShmError::Io {
                        name: name.to_string(),
                        source: err,
                    });
                }
                (FdHolder::Raw(fd), None)
            }
        };

        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                byte_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd_guard.raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            drop(fd_guard);
            let _ = self.unlink(name);
            return Err(ShmError::Io {
                name: name.to_string(),
                source: err,
            });
        }
        // `mmap` retains its own reference to the underlying object after closing the fd.
        drop(fd_guard);

        Ok(SharedTensorRegion {
            name: name.to_string(),
            path,
            backend: self.clone(),
            ptr: NonNull::new(ptr.cast::<u8>()).expect("mmap succeeded so ptr is non-null"),
            len: byte_len,
            unlink_on_drop: true,
        })
    }

    /// Maps an existing shared memory region read-only for zero-copy consumption.
    pub fn open_readonly(
        &self,
        name: &str,
        expected_len: usize,
    ) -> Result<SharedTensorRegion, ShmError> {
        validate_posix_shm_name(name)?;
        if expected_len == 0 {
            return Err(ShmError::ZeroLength);
        }

        let _span =
            tracing::info_span!("shm.open_readonly", shm_name = name, expected_len).entered();

        let (fd_guard, path) = match self {
            Self::LinuxDevShm { dir } => {
                let full_path = dir.join(shm_filename(name)?);
                let file = OpenOptions::new()
                    .read(true)
                    .open(&full_path)
                    .map_err(|source| ShmError::Io {
                        name: name.to_string(),
                        source,
                    })?;
                (FdHolder::File(file), Some(full_path))
            }
            Self::PosixShmOpen => {
                let c_name = CString::new(name).map_err(|_| {
                    ShmError::Path(PathError::InvalidShmNameChars(name.to_string()))
                })?;
                let fd = unsafe { libc::shm_open(c_name.as_ptr(), libc::O_RDONLY, 0o600) };
                if fd < 0 {
                    return Err(ShmError::Io {
                        name: name.to_string(),
                        source: std::io::Error::last_os_error(),
                    });
                }
                (FdHolder::Raw(fd), None)
            }
        };

        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                expected_len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd_guard.raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(ShmError::Io {
                name: name.to_string(),
                source: std::io::Error::last_os_error(),
            });
        }
        drop(fd_guard);

        Ok(SharedTensorRegion {
            name: name.to_string(),
            path,
            backend: self.clone(),
            ptr: NonNull::new(ptr.cast::<u8>()).expect("mmap succeeded so ptr is non-null"),
            len: expected_len,
            unlink_on_drop: false,
        })
    }

    /// Unlinks the backing shared memory entry if present.
    pub fn unlink(&self, name: &str) -> Result<bool, ShmError> {
        validate_posix_shm_name(name)?;
        match self {
            Self::LinuxDevShm { dir } => {
                let path = dir.join(shm_filename(name)?);
                match fs::remove_file(&path) {
                    Ok(()) => Ok(true),
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
                    Err(source) => Err(ShmError::Io {
                        name: name.to_string(),
                        source,
                    }),
                }
            }
            Self::PosixShmOpen => {
                let c_name = CString::new(name).map_err(|_| {
                    ShmError::Path(PathError::InvalidShmNameChars(name.to_string()))
                })?;
                let ret = unsafe { libc::shm_unlink(c_name.as_ptr()) };
                if ret == 0 {
                    Ok(true)
                } else {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::ENOENT) {
                        Ok(false)
                    } else {
                        Err(ShmError::Io {
                            name: name.to_string(),
                            source: err,
                        })
                    }
                }
            }
        }
    }

    /// Returns `true` if the backing file exists (for `LinuxDevShm`).
    pub fn exists(&self, name: &str) -> bool {
        match self {
            Self::LinuxDevShm { dir } => shm_filename(name)
                .map(|f| dir.join(f).exists())
                .unwrap_or(false),
            Self::PosixShmOpen => {
                let Ok(c_name) = CString::new(name) else {
                    return false;
                };
                let fd = unsafe { libc::shm_open(c_name.as_ptr(), libc::O_RDONLY, 0) };
                if fd >= 0 {
                    unsafe { libc::close(fd) };
                    true
                } else {
                    false
                }
            }
        }
    }
}

enum FdHolder {
    File(fs::File),
    Raw(libc::c_int),
}

impl FdHolder {
    fn raw_fd(&self) -> libc::c_int {
        match self {
            Self::File(f) => f.as_raw_fd(),
            Self::Raw(fd) => *fd,
        }
    }
}

impl Drop for FdHolder {
    fn drop(&mut self) {
        if let Self::Raw(fd) = self {
            unsafe {
                libc::close(*fd);
            }
        }
    }
}

/// Safe wrapper over a memory-mapped shared tensor buffer.
pub struct SharedTensorRegion {
    name: String,
    path: Option<PathBuf>,
    backend: ShmBackend,
    ptr: NonNull<u8>,
    len: usize,
    unlink_on_drop: bool,
}

// Safety: `SharedTensorRegion` owns the mmap address range uniquely and unmaps it in `Drop`.
unsafe impl Send for SharedTensorRegion {}
unsafe impl Sync for SharedTensorRegion {}

impl SharedTensorRegion {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Writes `data` at offset 0 inside the shared region.
    pub fn write_bytes(&mut self, data: &[u8]) -> Result<(), ShmError> {
        let _span =
            tracing::info_span!("shm.write", shm_name = %self.name, bytes = data.len()).entered();
        if data.len() > self.len {
            return Err(ShmError::Overflow {
                buf_len: data.len(),
                region_len: self.len,
            });
        }
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.as_ptr(), data.len());
        }
        Ok(())
    }

    /// Returns a zero-copy byte view of the mapped region.
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Computes the BLAKE3 digest directly over the mapped memory without copying.
    pub fn blake3_digest(&self) -> [u8; 32] {
        *blake3::hash(self.as_slice()).as_bytes()
    }

    /// Builds the protobuf [`ShmHandle`] descriptor sent over Tonic gRPC UDS.
    pub fn to_handle(&self, owner_pid: u32, lease_id: u64) -> ShmHandle {
        ShmHandle {
            name: self.name.clone(),
            offset: 0,
            byte_len: self.len as u64,
            platform: self.backend.platform_proto() as i32,
            owner_pid,
            lease_id,
        }
    }

    /// Keeps the backing segment alive after this handle drops (used when transferring ownership
    /// to an external worker process or simulating a mid-step crash).
    pub fn keep_alive_on_drop(&mut self) {
        self.unlink_on_drop = false;
    }
}

impl Drop for SharedTensorRegion {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast::<libc::c_void>(), self.len);
        }
        if self.unlink_on_drop {
            let _ = self.backend.unlink(&self.name);
        }
    }
}

/// Checks whether a Unix process ID is currently alive via `kill(pid, 0)`.
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let ret = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if ret == 0 {
        true
    } else {
        let err = std::io::Error::last_os_error().raw_os_error();
        err == Some(libc::EPERM)
    }
}

/// Reaps orphaned shared-memory segments belonging to dead processes (e.g., after `SIGKILL`).
///
/// Checks both active SQLite WAL `shm_leases` rows AND unrecorded `nn_*` files in `LinuxDevShm`.
/// Returns the names of all unlinked segments.
pub fn cleanup_orphaned_segments<F>(
    backend: &ShmBackend,
    state: &StateStore,
    mut pid_alive: F,
) -> Result<Vec<String>, ShmError>
where
    F: FnMut(u32) -> bool,
{
    let mut reaped = Vec::new();
    let active_leases = state.active_shm_leases()?;
    let mut live_names = std::collections::HashSet::new();

    for lease in active_leases {
        if pid_alive(lease.owner_pid) {
            live_names.insert(lease.shm_name);
        } else {
            let _ = backend.unlink(&lease.shm_name)?;
            state.mark_shm_reaped(lease.lease_id)?;
            reaped.push(lease.shm_name);
        }
    }

    // Also sweep untracked `nn_*` files left behind on `/dev/shm` if a crash happened before SQLite commit.
    if let ShmBackend::LinuxDevShm { dir } = backend
        && let Ok(entries) = fs::read_dir(dir)
    {
        for entry in entries.flatten() {
            let fname_os = entry.file_name();
            if let Ok(fname) = std::str::from_utf8(fname_os.as_bytes())
                && fname.starts_with(SHM_PREFIX)
            {
                let shm_name = format!("/{fname}");
                if !live_names.contains(&shm_name) && !reaped.contains(&shm_name) {
                    let _ = backend.unlink(&shm_name);
                    reaped.push(shm_name);
                }
            }
        }
    }

    Ok(reaped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths::make_shm_name;

    #[test]
    fn zero_copy_write_read_and_blake3_verify_on_linux_dir_backend() {
        let dir = tempfile::tempdir().unwrap();
        let backend = ShmBackend::with_dir(dir.path());
        let data: Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
        let digest = *blake3::hash(&data).as_bytes();
        let name = make_shm_name(1, &digest);

        let mut writer = backend.create(&name, data.len()).unwrap();
        writer.write_bytes(&data).unwrap();
        assert_eq!(writer.blake3_digest(), digest);

        let reader = backend.open_readonly(&name, data.len()).unwrap();
        assert_eq!(reader.as_slice(), data.as_slice());
        assert_eq!(reader.blake3_digest(), digest);

        drop(reader);
        drop(writer);
        assert!(!backend.exists(&name));
    }

    #[test]
    fn orphan_cleanup_unlinks_dead_pid_segments_and_keeps_live_ones() {
        let dir = tempfile::tempdir().unwrap();
        let backend = ShmBackend::with_dir(dir.path());
        let state = StateStore::open_in_memory().unwrap();

        let dead_name = make_shm_name(10, &[0xAA; 6]);
        let mut dead_seg = backend.create(&dead_name, 1024).unwrap();
        dead_seg.keep_alive_on_drop();
        drop(dead_seg);
        state
            .record_shm_lease(&dead_name, 1024, 99999, "job", 1)
            .unwrap();

        let live_name = make_shm_name(11, &[0xBB; 6]);
        let mut live_seg = backend.create(&live_name, 1024).unwrap();
        live_seg.keep_alive_on_drop();
        drop(live_seg);
        state
            .record_shm_lease(&live_name, 1024, std::process::id(), "job", 2)
            .unwrap();

        let reaped =
            cleanup_orphaned_segments(&backend, &state, |pid| pid == std::process::id()).unwrap();
        assert_eq!(reaped, vec![dead_name.clone()]);
        assert!(!backend.exists(&dead_name));
        assert!(backend.exists(&live_name));

        // Cleanup live segment after test.
        backend.unlink(&live_name).unwrap();
    }
}
