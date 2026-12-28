//! Cross-platform Unix Domain Socket (UDS) and POSIX shared-memory naming/path rules.

use std::path::PathBuf;

use thiserror::Error;

/// Maximum length of a POSIX `shm_open` name on macOS (excluding NUL terminator).
pub const MACOS_SHM_NAME_MAX_LEN: usize = 31;

/// Managed prefix identifying segments owned by `neuronode`.
pub const SHM_PREFIX: &str = "nn_";

/// Errors returned when validating or deriving IPC paths and SHM names.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PathError {
    #[error("POSIX shm_open name '{0}' is empty")]
    EmptyShmName(String),
    #[error("POSIX shm_open name '{0}' must start with '/'")]
    MissingLeadingSlash(String),
    #[error("POSIX shm_open name '{name}' length {len} exceeds macOS 31-character limit")]
    ShmNameTooLong { name: String, len: usize },
    #[error("POSIX shm_open name '{0}' contains invalid characters or extra '/'")]
    InvalidShmNameChars(String),
}

/// Validates a POSIX `shm_open` identifier strictly against macOS's 31-character limit.
///
/// Enforcing the macOS rule on every platform ensures portable descriptors across
/// heterogeneous Linux and Apple Silicon swarms.
pub fn validate_posix_shm_name(name: &str) -> Result<(), PathError> {
    if name.is_empty() {
        return Err(PathError::EmptyShmName(name.to_string()));
    }
    if !name.starts_with('/') {
        return Err(PathError::MissingLeadingSlash(name.to_string()));
    }
    if name.len() > MACOS_SHM_NAME_MAX_LEN {
        return Err(PathError::ShmNameTooLong {
            name: name.to_string(),
            len: name.len(),
        });
    }
    let body = &name[1..];
    if body.is_empty()
        || !body
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(PathError::InvalidShmNameChars(name.to_string()));
    }
    Ok(())
}

/// Generates a deterministic-format, collision-resistant POSIX SHM name (`<= 31` chars).
///
/// Example output: `/nn_0123456789abcdef0123` (24 ASCII chars).
pub fn make_shm_name(lease_id: u64, digest_prefix: &[u8]) -> String {
    let mut hex = String::with_capacity(12);
    for b in digest_prefix.iter().take(6) {
        hex.push_str(&format!("{b:02x}"));
    }
    let candidate = format!("/{SHM_PREFIX}{lease_id:x}_{hex}");
    // Guarantee <= 31 chars even if lease_id is u64::MAX (16 hex chars).
    if candidate.len() <= MACOS_SHM_NAME_MAX_LEN {
        candidate
    } else {
        candidate[..MACOS_SHM_NAME_MAX_LEN].to_string()
    }
}

/// Returns the default UDS path for daemon <-> PyTorch worker control signaling.
///
/// - **macOS:** `~/Library/Application Support/neuronode/worker.sock` (fallback `$TMPDIR`).
/// - **Linux/other Unix:** `$XDG_RUNTIME_DIR/neuronode/worker.sock` (fallback `/tmp/neuronode`).
pub fn default_uds_path() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("neuronode")
                .join("worker.sock");
        }
        let tmp = std::env::var_os("TMPDIR").unwrap_or_else(|| "/tmp".into());
        PathBuf::from(tmp).join("neuronode").join("worker.sock")
    }
    #[cfg(not(target_os = "macos"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_RUNTIME_DIR") {
            return PathBuf::from(xdg).join("neuronode").join("worker.sock");
        }
        PathBuf::from("/tmp").join("neuronode").join("worker.sock")
    }
}

/// Returns the default Linux `/dev/shm` directory (or `TMPDIR` on non-Linux dev hosts).
pub fn default_dev_shm_dir() -> PathBuf {
    #[cfg(target_os = "linux")]
    {
        PathBuf::from("/dev/shm")
    }
    #[cfg(not(target_os = "linux"))]
    {
        let tmp = std::env::var_os("TMPDIR").unwrap_or_else(|| "/tmp".into());
        PathBuf::from(tmp)
    }
}

/// Strips the leading `/` from a POSIX shm name when mapping to a Linux `/dev/shm` filename.
pub fn shm_filename(name: &str) -> Result<&str, PathError> {
    validate_posix_shm_name(name)?;
    Ok(&name[1..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_macos_31_char_posix_shm_name() {
        let valid = make_shm_name(42, &[0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22]);
        assert!(valid.len() <= MACOS_SHM_NAME_MAX_LEN);
        assert!(validate_posix_shm_name(&valid).is_ok());
        assert_eq!(shm_filename(&valid).unwrap(), &valid[1..]);

        let max_lease = make_shm_name(u64::MAX, &[0xFF; 8]);
        assert!(max_lease.len() <= MACOS_SHM_NAME_MAX_LEN);
        assert!(validate_posix_shm_name(&max_lease).is_ok());

        assert!(matches!(
            validate_posix_shm_name("nn_missing_slash"),
            Err(PathError::MissingLeadingSlash(_))
        ));
        assert!(matches!(
            validate_posix_shm_name(&format!("/{}", "a".repeat(31))),
            Err(PathError::ShmNameTooLong { .. })
        ));
        assert!(matches!(
            validate_posix_shm_name("/nn/bad"),
            Err(PathError::InvalidShmNameChars(_))
        ));
    }
}
