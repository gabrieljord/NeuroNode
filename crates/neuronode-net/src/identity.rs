//! Persistent Ed25519 node identity management.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use libp2p::PeerId;
use libp2p::identity::{DecodingError, Keypair};
use thiserror::Error;

/// Errors encountered while loading or persisting an Ed25519 identity.
#[derive(Debug, Error)]
pub enum IdentityError {
    #[error("I/O error accessing identity file {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to decode identity keypair: {0}")]
    Decode(#[from] DecodingError),
    #[error("failed to encode identity keypair: {0}")]
    Encode(String),
    #[error("loaded keypair at {path} is not Ed25519")]
    NotEd25519 { path: PathBuf },
}

/// Loads an existing Ed25519 keypair from `path`, or generates and persists a new one if absent.
///
/// The keypair is stored in libp2p's standard protobuf wire format with restrictive file
/// permissions (`0600`) on Unix systems.
pub fn load_or_generate(path: impl AsRef<Path>) -> Result<Keypair, IdentityError> {
    let path = path.as_ref();
    if path.exists() {
        return load_keypair(path);
    }

    let keypair = Keypair::generate_ed25519();
    save_keypair(path, &keypair)?;
    tracing::info!(peer_id = %PeerId::from(keypair.public()), path = %path.display(), "generated new persistent Ed25519 identity");
    Ok(keypair)
}

/// Loads an Ed25519 keypair from `path`.
pub fn load_keypair(path: impl AsRef<Path>) -> Result<Keypair, IdentityError> {
    let path = path.as_ref();
    let bytes = fs::read(path).map_err(|source| IdentityError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let keypair = Keypair::from_protobuf_encoding(&bytes)?;
    // Verify the persisted key is strictly Ed25519 as required by the node contract.
    if keypair.clone().try_into_ed25519().is_err() {
        return Err(IdentityError::NotEd25519 {
            path: path.to_path_buf(),
        });
    }
    tracing::info!(peer_id = %PeerId::from(keypair.public()), path = %path.display(), "loaded persistent Ed25519 identity");
    Ok(keypair)
}

/// Persists an Ed25519 keypair atomically to `path`.
pub fn save_keypair(path: impl AsRef<Path>, keypair: &Keypair) -> Result<(), IdentityError> {
    let path = path.as_ref();
    let encoded = keypair
        .to_protobuf_encoding()
        .map_err(|err| IdentityError::Encode(err.to_string()))?;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| IdentityError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let tmp_path = path.with_extension("key.tmp");
    let mut file = create_restricted_file(&tmp_path)?;
    file.write_all(&encoded)
        .map_err(|source| IdentityError::Io {
            path: tmp_path.clone(),
            source,
        })?;
    file.sync_all().map_err(|source| IdentityError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    drop(file);

    fs::rename(&tmp_path, path).map_err(|source| IdentityError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

#[cfg(unix)]
fn create_restricted_file(path: &Path) -> Result<fs::File, IdentityError> {
    use std::os::unix::fs::OpenOptionsExt;

    fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .map_err(|source| IdentityError::Io {
            path: path.to_path_buf(),
            source,
        })
}

#[cfg(not(unix))]
fn create_restricted_file(path: &Path) -> Result<fs::File, IdentityError> {
    fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(path)
        .map_err(|source| IdentityError::Io {
            path: path.to_path_buf(),
            source,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_persists_and_reloads_same_peer_id() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("nested").join("node.key");

        let kp1 = load_or_generate(&path).expect("generate identity");
        let kp2 = load_or_generate(&path).expect("reload identity");
        assert_eq!(PeerId::from(kp1.public()), PeerId::from(kp2.public()));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).expect("metadata").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "identity key must be owner read/write only");
        }
    }

    #[test]
    fn rejects_non_ed25519_or_corrupt_bytes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("bad.key");
        fs::write(&path, b"not-a-valid-protobuf-key").expect("write");
        assert!(load_keypair(&path).is_err());
    }
}
