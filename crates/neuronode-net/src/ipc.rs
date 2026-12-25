//! Clean IPC boundary between the networking swarm and a future sandboxed PyTorch worker
//! (e.g., Tonic gRPC + `/dev/shm` zero-copy buffers), plus the aggregator hook trait and mocks.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use libp2p::PeerId;
use thiserror::Error;
use tokio::sync::{Mutex, Notify};

use crate::protocol::control::{EpochSync, Heartbeat, SlashingReport, TensorAnnounce};
use crate::protocol::tensor::TensorManifest;
use crate::security::PeerTier;

/// Errors surfaced by a [`WorkerBridge`] or [`TensorAggregator`] implementation.
#[derive(Debug, Error)]
pub enum WorkerBridgeError {
    #[error("worker rejected event: {0}")]
    Rejected(String),
    #[error("worker IPC unavailable: {0}")]
    Unavailable(String),
    #[error("internal worker error: {0}")]
    Internal(String),
}

/// Verified payload container passed across the IPC boundary.
///
/// Today standalone tests use `Bytes`, while a future Tonic gRPC + `/dev/shm` bridge can
/// hand off a shared-memory file path without modifying the swarm event loop.
#[derive(Debug, Clone)]
pub enum TensorPayload {
    Bytes(Vec<u8>),
    SharedMemory { path: PathBuf, len: u64 },
}

impl TensorPayload {
    pub fn len(&self) -> u64 {
        match self {
            Self::Bytes(b) => b.len() as u64,
            Self::SharedMemory { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Fully verified pseudo-gradient tensor delivered from the data plane.
#[derive(Debug, Clone)]
pub struct ReceivedTensor {
    pub manifest: TensorManifest,
    pub payload: TensorPayload,
    /// Sybil-adjusted peer weight computed by `SubnetTracker` at receipt time.
    pub peer_weight: f64,
    /// Sender reputation tier at receipt time.
    pub peer_tier: PeerTier,
}

/// Validated control-plane events forwarded to the worker/coordinator layer.
#[derive(Debug, Clone)]
pub enum ControlEvent {
    Heartbeat(Heartbeat),
    EpochSync(EpochSync),
    TensorAnnounce(TensorAnnounce),
    SlashingReport(SlashingReport),
    NatStatusChanged { is_public: bool, status: String },
}

/// Boundary trait where verified incoming tensors are handed off to a future Byzantine
/// aggregator (no aggregation math is implemented in `neuronode-net`).
#[async_trait]
pub trait TensorAggregator: Send + Sync {
    async fn submit_tensor(
        &self,
        from: PeerId,
        tensor: &ReceivedTensor,
    ) -> Result<(), WorkerBridgeError>;
}

/// Default no-op aggregator hook used when running standalone.
#[derive(Debug, Default)]
pub struct NoopAggregator;

#[async_trait]
impl TensorAggregator for NoopAggregator {
    async fn submit_tensor(
        &self,
        _from: PeerId,
        _tensor: &ReceivedTensor,
    ) -> Result<(), WorkerBridgeError> {
        Ok(())
    }
}

/// Async IPC boundary connecting `neuronode-net` to an external worker process.
#[async_trait]
pub trait WorkerBridge: Send + Sync {
    /// Invoked whenever a validated control-plane message or NAT status update arrives.
    async fn on_control_event(
        &self,
        from: PeerId,
        event: ControlEvent,
    ) -> Result<(), WorkerBridgeError>;

    /// Invoked whenever a full content-addressed tensor passes BLAKE3 verification.
    async fn on_tensor_received(
        &self,
        from: PeerId,
        tensor: ReceivedTensor,
    ) -> Result<(), WorkerBridgeError>;

    /// Invoked when a peer transitions trust tier in the reputation state machine.
    async fn on_peer_tier_changed(&self, _peer_id: PeerId, _old: PeerTier, _new: PeerTier) {}

    /// Invoked when all connections to a peer have closed.
    async fn on_peer_disconnected(&self, _peer_id: PeerId) {}
}

/// In-memory mock implementation of [`WorkerBridge`] for standalone operation and testing.
#[derive(Clone, Default)]
pub struct MockWorkerBridge {
    control_events: Arc<Mutex<Vec<(PeerId, ControlEvent)>>>,
    received_tensors: Arc<Mutex<Vec<(PeerId, ReceivedTensor)>>>,
    tier_changes: Arc<Mutex<Vec<(PeerId, PeerTier, PeerTier)>>>,
    disconnected_peers: Arc<Mutex<Vec<PeerId>>>,
    control_notify: Arc<Notify>,
    tensor_notify: Arc<Notify>,
    aggregator: Option<Arc<dyn TensorAggregator>>,
}

impl std::fmt::Debug for MockWorkerBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockWorkerBridge")
            .field("has_aggregator", &self.aggregator.is_some())
            .finish()
    }
}

impl MockWorkerBridge {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_aggregator(aggregator: Arc<dyn TensorAggregator>) -> Self {
        Self {
            aggregator: Some(aggregator),
            ..Self::default()
        }
    }

    pub async fn control_events(&self) -> Vec<(PeerId, ControlEvent)> {
        self.control_events.lock().await.clone()
    }

    pub async fn received_tensors(&self) -> Vec<(PeerId, ReceivedTensor)> {
        self.received_tensors.lock().await.clone()
    }

    pub async fn tier_changes(&self) -> Vec<(PeerId, PeerTier, PeerTier)> {
        self.tier_changes.lock().await.clone()
    }

    pub async fn disconnected_peers(&self) -> Vec<PeerId> {
        self.disconnected_peers.lock().await.clone()
    }

    /// Waits until a new control event notification fires.
    pub async fn notified_control(&self) {
        self.control_notify.notified().await;
    }

    /// Waits until a new verified tensor notification fires.
    pub async fn notified_tensor(&self) {
        self.tensor_notify.notified().await;
    }
}

#[async_trait]
impl WorkerBridge for MockWorkerBridge {
    async fn on_control_event(
        &self,
        from: PeerId,
        event: ControlEvent,
    ) -> Result<(), WorkerBridgeError> {
        tracing::debug!(peer = %from, ?event, "mock worker received control event");
        self.control_events.lock().await.push((from, event));
        self.control_notify.notify_waiters();
        Ok(())
    }

    async fn on_tensor_received(
        &self,
        from: PeerId,
        tensor: ReceivedTensor,
    ) -> Result<(), WorkerBridgeError> {
        tracing::debug!(
            peer = %from,
            tensor_id = %tensor.manifest.tensor_id,
            bytes = tensor.payload.len(),
            weight = tensor.peer_weight,
            tier = ?tensor.peer_tier,
            "mock worker received verified tensor"
        );
        if let Some(ref agg) = self.aggregator {
            agg.submit_tensor(from, &tensor).await?;
        }
        self.received_tensors.lock().await.push((from, tensor));
        self.tensor_notify.notify_waiters();
        Ok(())
    }

    async fn on_peer_tier_changed(&self, peer_id: PeerId, old: PeerTier, new: PeerTier) {
        self.tier_changes.lock().await.push((peer_id, old, new));
    }

    async fn on_peer_disconnected(&self, peer_id: PeerId) {
        self.disconnected_peers.lock().await.push(peer_id);
    }
}
