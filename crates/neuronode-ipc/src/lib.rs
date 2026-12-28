//! `neuronode-ipc` — Split-plane IPC core for NeuroNode.
//!
//! Includes:
//! - Vendored-`protoc` Tonic gRPC definitions for daemon <-> PyTorch worker signaling over UDS.
//! - Cross-platform zero-copy shared memory bridge (Linux `/dev/shm` & macOS POSIX `shm_open`
//!   enforcing the 31-character naming limit) with orphan segment reaping.
//! - SQLite WAL metadata store strictly for leases, step transitions, peer health, and audit logs.

pub mod proto {
    tonic::include_proto!("neuronode.v1");
}

pub mod paths;
pub mod shm;
pub mod state;
pub mod uds;

pub use paths::{
    MACOS_SHM_NAME_MAX_LEN, PathError, SHM_PREFIX, default_dev_shm_dir, default_uds_path,
    make_shm_name, shm_filename, validate_posix_shm_name,
};
pub use shm::{SharedTensorRegion, ShmBackend, ShmError, cleanup_orphaned_segments, is_pid_alive};
pub use state::{
    AuditLogRecord, JobLeaseRecord, LeaseStatus, PeerHealthRecord, ShmLeaseRecord, StateError,
    StateStore,
};
pub use uds::{UdsError, ZeroCopyMockWorker, connect_uds, serve_uds};
