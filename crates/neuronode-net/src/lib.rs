//! `neuronode-net` — P2P networking layer for NeuroNode decentralized DiLoCo training.
//!
//! Provides:
//! - Peer discovery and NAT traversal (Kademlia DHT, Identify, AutoNAT, Circuit Relay v2, DCUtR).
//! - Low-latency control-plane GossipSub messaging with versioned Protobuf (`prost`) schemas.
//! - High-throughput, content-addressed, chunked tensor transfers with BLAKE3 integrity checking
//!   and token-bucket bandwidth throttling.
//! - Tor-inspired anti-abuse protections (IPv4 `/16` and IPv6 `/32` subnet caps, peer weighting,
//!   tiered reputation state machine, strict message validation).
//! - Clean async [`WorkerBridge`] and [`TensorAggregator`] traits decoupling the swarm from any
//!   future PyTorch worker (Tonic gRPC + `/dev/shm`) or Byzantine aggregator implementation.

pub mod behaviour;
pub mod config;
pub mod identity;
pub mod ipc;
pub mod protocol;
pub mod security;
pub mod swarm;

use std::sync::Arc;
use std::time::Duration;

use libp2p::autonat::v1::NatStatus;
use libp2p::gossipsub::MessageId;
use libp2p::identity::Keypair;
use libp2p::{Multiaddr, PeerId};
pub mod libp2p_peer_marker {
    pub use libp2p::PeerId;
}
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

pub use behaviour::{BehaviourError, NeuroNodeBehaviour, NeuroNodeBehaviourEvent};
pub use config::{
    BandwidthConfig, ConfigError, DEFAULT_CHUNK_SIZE_BYTES, MAX_CHUNK_SIZE_BYTES,
    MAX_GOSSIP_CONTROL_BYTES, NodeConfig, SecurityConfig,
};
pub use identity::IdentityError;
pub use ipc::{
    ControlEvent, MockWorkerBridge, NoopAggregator, ReceivedTensor, TensorAggregator,
    TensorPayload, WorkerBridge, WorkerBridgeError,
};
pub use protocol::control::{
    CONTROL_SCHEMA_VERSION, CapabilityAd, ControlEnvelope, ControlError, ControlPayload,
    ControlTopics, EpochPhase, EpochSync, Heartbeat, SlashingReason, SlashingReport,
    TensorAnnounce,
};
pub use protocol::tensor::{
    FileTensorStore, InMemoryTensorStore, ShardRouter, TENSOR_PROTOCOL_NAME, TENSOR_SCHEMA_VERSION,
    TensorAssembler, TensorChunk, TensorCodec, TensorError, TensorId, TensorManifest,
    TensorProtocol, TensorRequest, TensorResponse, TensorStore, TransferCheckpoint, chunk_tensor,
};
pub use security::{
    BandwidthLimiter, PeerRecord, PeerTier, ReputationError, ReputationManager, ReputationSnapshot,
    SubnetDenial, SubnetPrefix, SubnetTracker, extract_direct_ip,
};
pub use swarm::{SwarmCommand, SwarmError, SwarmRunner, build_swarm};

/// Cloneable async handle for issuing commands to a running [`SwarmRunner`].
#[derive(Debug, Clone)]
pub struct SwarmHandle {
    local_peer_id: PeerId,
    cmd_tx: mpsc::Sender<SwarmCommand>,
}

impl SwarmHandle {
    pub fn new(local_peer_id: PeerId, cmd_tx: mpsc::Sender<SwarmCommand>) -> Self {
        Self {
            local_peer_id,
            cmd_tx,
        }
    }

    pub fn local_peer_id(&self) -> PeerId {
        self.local_peer_id
    }

    async fn send_cmd(&self, cmd: SwarmCommand) -> Result<(), SwarmError> {
        self.cmd_tx
            .send(cmd)
            .await
            .map_err(|_| SwarmError::ChannelClosed)
    }

    /// Dials a remote multiaddress.
    pub async fn dial(&self, addr: Multiaddr) -> Result<(), SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::Dial { addr, reply }).await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)?
    }

    /// Publishes a versioned control-plane payload to its corresponding GossipSub topic.
    pub async fn publish_control(&self, payload: ControlPayload) -> Result<MessageId, SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::PublishControl { payload, reply })
            .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)?
    }

    /// Convenience helper broadcasting an [`EpochSync`] control message.
    pub async fn publish_epoch_sync(&self, sync: EpochSync) -> Result<MessageId, SwarmError> {
        self.publish_control(ControlPayload::EpochSync(sync)).await
    }

    /// Convenience helper broadcasting a [`TensorAnnounce`] control message.
    pub async fn announce_tensor(&self, announce: TensorAnnounce) -> Result<MessageId, SwarmError> {
        self.publish_control(ControlPayload::TensorAnnounce(announce))
            .await
    }

    /// Convenience helper broadcasting a [`SlashingReport`] control message.
    pub async fn report_slashing(&self, report: SlashingReport) -> Result<MessageId, SwarmError> {
        self.publish_control(ControlPayload::SlashingReport(report))
            .await
    }

    /// Fetches a content-addressed tensor chunk-by-chunk from `peer` with BLAKE3 verification.
    pub async fn fetch_tensor(
        &self,
        peer: PeerId,
        tensor_id: TensorId,
    ) -> Result<TensorManifest, SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::FetchTensor {
            peer,
            tensor_id,
            reply,
        })
        .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)?
    }

    /// Returns the currently connected peer IDs.
    pub async fn connected_peers(&self) -> Result<Vec<PeerId>, SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::GetConnectedPeers { reply })
            .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)
    }

    /// Returns the node's currently active listening multiaddresses.
    pub async fn listen_addrs(&self) -> Result<Vec<Multiaddr>, SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::GetListenAddrs { reply })
            .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)
    }

    /// Returns the reputation snapshot for a specific peer, if known.
    pub async fn peer_reputation(
        &self,
        peer: PeerId,
    ) -> Result<Option<ReputationSnapshot>, SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::GetPeerReputation { peer, reply })
            .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)
    }

    /// Returns reputation snapshots for all tracked peers.
    pub async fn all_reputations(&self) -> Result<Vec<ReputationSnapshot>, SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::GetAllReputations { reply })
            .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)
    }

    /// Returns the node's current AutoNAT reachability status.
    pub async fn nat_status(&self) -> Result<NatStatus, SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::GetNatStatus { reply }).await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)
    }

    /// Returns cumulative `(upload_bytes, download_bytes)` accounted by the tensor limiters.
    pub async fn bandwidth_stats(&self) -> Result<(u64, u64), SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::GetBandwidthStats { reply })
            .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)
    }

    /// Manually triggers a Kademlia DHT bootstrap query.
    pub async fn bootstrap(&self) -> Result<(), SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::TriggerBootstrap { reply })
            .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)?
    }

    /// Explicitly bans a peer temporarily and disconnects any active connections to it.
    pub async fn ban_peer(
        &self,
        peer: PeerId,
        reason: impl Into<String>,
        duration: Option<Duration>,
    ) -> Result<(), SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::BanPeer {
            peer,
            reason: reason.into(),
            duration,
            reply,
        })
        .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)
    }

    /// Permanently bans a hostile `PeerId` via libp2p's `allow_block_list`.
    pub async fn permanent_ban_peer(
        &self,
        peer: PeerId,
        reason: impl Into<String>,
    ) -> Result<(), SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::PermanentBanPeer {
            peer,
            reason: reason.into(),
            reply,
        })
        .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)
    }

    /// Returns `true` if `peer` is permanently blocked in `allow_block_list`.
    pub async fn is_permanently_blocked(&self, peer: PeerId) -> Result<bool, SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::IsPermanentlyBlocked { peer, reply })
            .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)
    }

    /// Queries the live GossipSub PeerScore for `peer`.
    pub async fn gossip_peer_score(&self, peer: PeerId) -> Result<Option<f64>, SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::GetGossipPeerScore { peer, reply })
            .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)
    }

    /// Publishes an origin reachability record (including fallback relay addrs) to Kademlia DHT.
    pub async fn publish_origin_record(
        &self,
        key: Vec<u8>,
        value: Vec<u8>,
    ) -> Result<(), SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::PublishOriginRecord { key, value, reply })
            .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)?
    }

    /// Initiates a Kademlia DHT lookup for an origin reachability record.
    pub async fn resolve_origin_record(&self, key: Vec<u8>) -> Result<(), SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::ResolveOriginRecord { key, reply })
            .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)
    }

    /// Returns the resumable transfer checkpoint recorded for `tensor_id`, if any.
    pub async fn transfer_checkpoint(
        &self,
        tensor_id: TensorId,
    ) -> Result<Option<TransferCheckpoint>, SwarmError> {
        let (reply, rx) = oneshot::channel();
        self.send_cmd(SwarmCommand::GetTransferCheckpoint { tensor_id, reply })
            .await?;
        rx.await.map_err(|_| SwarmError::ChannelClosed)
    }

    /// Requests graceful shutdown of the swarm event loop.
    pub async fn shutdown(&self) -> Result<(), SwarmError> {
        self.send_cmd(SwarmCommand::Shutdown).await
    }
}

/// Running node instance containing the command handle, tensor store reference, and loop task.
pub struct RunningNode {
    pub handle: SwarmHandle,
    pub store: Arc<dyn TensorStore>,
    pub task: JoinHandle<()>,
}

/// Validates config, constructs the `libp2p` swarm, and spawns the background event loop.
pub fn spawn_node(
    keypair: Keypair,
    config: NodeConfig,
    worker: Arc<dyn WorkerBridge>,
    store: Arc<dyn TensorStore>,
) -> Result<RunningNode, anyhow::Error> {
    config.validate()?;

    let upload_limiter = BandwidthLimiter::from_mbps(
        config.bandwidth.max_upload_mbps,
        config.bandwidth.burst_bytes,
    );
    let download_limiter = BandwidthLimiter::from_mbps(
        config.bandwidth.max_download_mbps,
        config.bandwidth.burst_bytes,
    );

    let swarm = build_swarm(
        keypair,
        &config,
        upload_limiter.clone(),
        download_limiter.clone(),
    )?;
    let local_peer_id = *swarm.local_peer_id();
    let (cmd_tx, cmd_rx) = mpsc::channel(256);

    let runner = SwarmRunner::new(
        swarm,
        config,
        cmd_rx,
        worker,
        Arc::clone(&store),
        upload_limiter,
        download_limiter,
    );
    let task = tokio::spawn(runner.run());

    Ok(RunningNode {
        handle: SwarmHandle::new(local_peer_id, cmd_tx),
        store,
        task,
    })
}
