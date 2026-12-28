//! Swarm event loop, command channel handler, validation pipeline, and tensor transfer state machine.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use libp2p::gossipsub::{self, MessageAcceptance, MessageId};
use libp2p::multiaddr::Protocol;
use libp2p::request_response::{self, OutboundRequestId, ResponseChannel};
use libp2p::swarm::SwarmEvent;
use libp2p::{
    Multiaddr, PeerId, Swarm, SwarmBuilder, autonat, dcutr, identify, kad, noise, relay, tcp, yamux,
};
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};

use crate::behaviour::{BehaviourError, NeuroNodeBehaviour, NeuroNodeBehaviourEvent};
use crate::config::{MAX_GOSSIP_CONTROL_BYTES, NodeConfig};
use crate::ipc::{ControlEvent, ReceivedTensor, TensorPayload, WorkerBridge};
use crate::protocol::control::{
    CapabilityAd, ControlEnvelope, ControlPayload, ControlTopics, Heartbeat, now_unix_ms,
};
use crate::protocol::tensor::{
    TENSOR_SCHEMA_VERSION, TensorAssembler, TensorId, TensorManifest, TensorRequest,
    TensorResponse, TensorStore, TransferCheckpoint,
};
use crate::security::{
    BandwidthLimiter, PeerTier, ReputationManager, ReputationSnapshot, SubnetTracker,
    extract_direct_ip,
};

/// Errors produced by swarm construction or command execution.
#[derive(Debug, Error)]
pub enum SwarmError {
    #[error("behaviour initialization failed: {0}")]
    Behaviour(#[from] BehaviourError),
    #[error("transport setup failed: {0}")]
    Transport(String),
    #[error("failed to listen on {addr}: {source}")]
    Listen {
        addr: Multiaddr,
        #[source]
        source: libp2p::TransportError<std::io::Error>,
    },
    #[error("failed to dial {addr}: {source}")]
    Dial {
        addr: Multiaddr,
        #[source]
        source: libp2p::swarm::DialError,
    },
    #[error("failed to subscribe to control topic {topic}: {reason}")]
    Subscribe { topic: String, reason: String },
    #[error("failed to publish control message: {0}")]
    Publish(String),
    #[error("Kademlia bootstrap error: {0}")]
    Bootstrap(String),
    #[error("tensor transfer failed: {0}")]
    TensorTransfer(String),
    #[error("swarm event loop has shut down")]
    ChannelClosed,
    #[error("peer {0} is banned")]
    PeerBanned(PeerId),
}

/// Commands accepted by the swarm event loop over the control channel.
pub enum SwarmCommand {
    Dial {
        addr: Multiaddr,
        reply: oneshot::Sender<Result<(), SwarmError>>,
    },
    PublishControl {
        payload: ControlPayload,
        reply: oneshot::Sender<Result<MessageId, SwarmError>>,
    },
    FetchTensor {
        peer: PeerId,
        tensor_id: TensorId,
        reply: oneshot::Sender<Result<TensorManifest, SwarmError>>,
    },
    GetConnectedPeers {
        reply: oneshot::Sender<Vec<PeerId>>,
    },
    GetListenAddrs {
        reply: oneshot::Sender<Vec<Multiaddr>>,
    },
    GetPeerReputation {
        peer: PeerId,
        reply: oneshot::Sender<Option<ReputationSnapshot>>,
    },
    GetAllReputations {
        reply: oneshot::Sender<Vec<ReputationSnapshot>>,
    },
    GetNatStatus {
        reply: oneshot::Sender<autonat::v1::NatStatus>,
    },
    GetBandwidthStats {
        reply: oneshot::Sender<(u64, u64)>,
    },
    TriggerBootstrap {
        reply: oneshot::Sender<Result<(), SwarmError>>,
    },
    BanPeer {
        peer: PeerId,
        reason: String,
        duration: Option<Duration>,
        reply: oneshot::Sender<()>,
    },
    /// Permanently bans a hostile PeerId via libp2p's `allow_block_list`.
    PermanentBanPeer {
        peer: PeerId,
        reason: String,
        reply: oneshot::Sender<()>,
    },
    IsPermanentlyBlocked {
        peer: PeerId,
        reply: oneshot::Sender<bool>,
    },
    GetGossipPeerScore {
        peer: PeerId,
        reply: oneshot::Sender<Option<f64>>,
    },
    /// Publishes an origin reachability record (including fallback relay multiaddrs) in Kademlia.
    PublishOriginRecord {
        key: Vec<u8>,
        value: Vec<u8>,
        reply: oneshot::Sender<Result<(), SwarmError>>,
    },
    /// Starts a Kademlia lookup for an origin record.
    ResolveOriginRecord {
        key: Vec<u8>,
        reply: oneshot::Sender<()>,
    },
    GetTransferCheckpoint {
        tensor_id: TensorId,
        reply: oneshot::Sender<Option<TransferCheckpoint>>,
    },
    Shutdown,
}

enum InternalEvent {
    SendTensorResponse {
        peer: PeerId,
        channel: ResponseChannel<TensorResponse>,
        response: TensorResponse,
    },
}

enum PendingRequest {
    Manifest {
        peer: PeerId,
        tensor_id: TensorId,
        reply: oneshot::Sender<Result<TensorManifest, SwarmError>>,
    },
    Chunk {
        peer: PeerId,
        chunk_index: u32,
        assembler: TensorAssembler,
        reply: oneshot::Sender<Result<TensorManifest, SwarmError>>,
    },
}

/// Builds a configured [`Swarm<NeuroNodeBehaviour>`] ready to be driven by [`SwarmRunner`].
pub fn build_swarm(
    keypair: libp2p::identity::Keypair,
    config: &NodeConfig,
    upload_limiter: BandwidthLimiter,
    download_limiter: BandwidthLimiter,
) -> Result<Swarm<NeuroNodeBehaviour>, SwarmError> {
    let mut swarm = SwarmBuilder::with_existing_identity(keypair)
        .with_tokio()
        .with_tcp(
            tcp::Config::default(),
            noise::Config::new,
            yamux::Config::default,
        )
        .map_err(|err| SwarmError::Transport(err.to_string()))?
        .with_quic()
        .with_dns()
        .map_err(|err| SwarmError::Transport(err.to_string()))?
        .with_relay_client(noise::Config::new, yamux::Config::default)
        .map_err(|err| SwarmError::Transport(err.to_string()))?
        .with_behaviour(|kp, relay_client| {
            NeuroNodeBehaviour::new(
                kp,
                relay_client,
                config,
                upload_limiter.clone(),
                download_limiter.clone(),
            )
            .map_err(|err| -> Box<dyn std::error::Error + Send + Sync> { Box::new(err) })
        })
        .map_err(|err| SwarmError::Transport(err.to_string()))?
        .with_swarm_config(|cfg| cfg.with_idle_connection_timeout(config.idle_connection_timeout()))
        .build();

    let topics = ControlTopics::for_network(&config.network_id);
    for topic in topics.all() {
        swarm
            .behaviour_mut()
            .gossipsub
            .subscribe(topic)
            .map_err(|err| SwarmError::Subscribe {
                topic: topic.hash().to_string(),
                reason: err.to_string(),
            })?;
    }

    for addr in &config.listen_addrs {
        swarm
            .listen_on(addr.clone())
            .map_err(|source| SwarmError::Listen {
                addr: addr.clone(),
                source,
            })?;
    }

    // Seed Kademlia and dial configured bootstrap nodes.
    let mut has_bootstrap = false;
    for addr in &config.bootstrap_peers {
        if let Some(peer_id) = extract_peer_id(addr) {
            let mut dial_addr = addr.clone();
            // Add address without trailing /p2p/<id> into Kademlia if present.
            if matches!(dial_addr.iter().last(), Some(Protocol::P2p(_))) {
                dial_addr.pop();
            }
            swarm
                .behaviour_mut()
                .kademlia
                .add_address(&peer_id, dial_addr);
            has_bootstrap = true;
            if let Err(err) = swarm.dial(addr.clone()) {
                tracing::warn!(%peer_id, %addr, error = %err, "initial bootstrap dial failed");
            }
        } else {
            tracing::warn!(%addr, "bootstrap multiaddr missing /p2p/<peer_id>; dialing directly");
            if let Err(err) = swarm.dial(addr.clone()) {
                tracing::warn!(%addr, error = %err, "bootstrap dial failed");
            }
        }
    }

    if has_bootstrap {
        let _ = swarm.behaviour_mut().kademlia.bootstrap();
    }

    Ok(swarm)
}

fn extract_peer_id(addr: &Multiaddr) -> Option<PeerId> {
    addr.iter().find_map(|proto| match proto {
        Protocol::P2p(peer_id) => Some(peer_id),
        _ => None,
    })
}

/// Event loop owning the `libp2p` swarm, anti-abuse trackers, and tensor fetch state.
pub struct SwarmRunner {
    local_peer_id: PeerId,
    swarm: Swarm<NeuroNodeBehaviour>,
    config: NodeConfig,
    topics: ControlTopics,
    cmd_rx: mpsc::Receiver<SwarmCommand>,
    internal_tx: mpsc::Sender<InternalEvent>,
    internal_rx: mpsc::Receiver<InternalEvent>,
    worker: Arc<dyn WorkerBridge>,
    store: Arc<dyn TensorStore>,
    subnet_tracker: SubnetTracker,
    reputation: ReputationManager,
    upload_limiter: BandwidthLimiter,
    download_limiter: BandwidthLimiter,
    listen_addrs: HashSet<Multiaddr>,
    connected_peers: HashSet<PeerId>,
    pending_requests: HashMap<OutboundRequestId, PendingRequest>,
    transfer_checkpoints: HashMap<TensorId, TransferCheckpoint>,
    inbound_inflight: HashMap<PeerId, usize>,
    nat_status: autonat::v1::NatStatus,
    nonce_counter: u64,
    heartbeat_seq: u64,
}

impl SwarmRunner {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        swarm: Swarm<NeuroNodeBehaviour>,
        config: NodeConfig,
        cmd_rx: mpsc::Receiver<SwarmCommand>,
        worker: Arc<dyn WorkerBridge>,
        store: Arc<dyn TensorStore>,
        upload_limiter: BandwidthLimiter,
        download_limiter: BandwidthLimiter,
    ) -> Self {
        let local_peer_id = *swarm.local_peer_id();
        let topics = ControlTopics::for_network(&config.network_id);
        let subnet_tracker = SubnetTracker::new(&config.security);
        let reputation = ReputationManager::new(&config.security);
        let (internal_tx, internal_rx) = mpsc::channel(256);

        Self {
            local_peer_id,
            swarm,
            config,
            topics,
            cmd_rx,
            internal_tx,
            internal_rx,
            worker,
            store,
            subnet_tracker,
            reputation,
            upload_limiter,
            download_limiter,
            listen_addrs: HashSet::new(),
            connected_peers: HashSet::new(),
            pending_requests: HashMap::new(),
            transfer_checkpoints: HashMap::new(),
            inbound_inflight: HashMap::new(),
            nat_status: autonat::v1::NatStatus::Unknown,
            nonce_counter: 0,
            heartbeat_seq: 0,
        }
    }

    /// Runs the swarm event loop until [`SwarmCommand::Shutdown`] or channel closure.
    pub async fn run(mut self) {
        let mut heartbeat_tick = tokio::time::interval(self.config.heartbeat_interval());
        heartbeat_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Consume initial immediate tick so the node connects before broadcasting.
        heartbeat_tick.tick().await;

        let bootstrap_dur = self.config.kad_bootstrap_interval();
        let mut bootstrap_tick = if !bootstrap_dur.is_zero() {
            let mut t = tokio::time::interval(bootstrap_dur);
            t.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            t.tick().await;
            Some(t)
        } else {
            None
        };

        tracing::info!(peer_id = %self.local_peer_id, network_id = %self.config.network_id, "swarm event loop started");

        loop {
            tokio::select! {
                event = self.swarm.select_next_some() => {
                    self.handle_swarm_event(event).await;
                }
                cmd = self.cmd_rx.recv() => {
                    match cmd {
                        Some(SwarmCommand::Shutdown) | None => {
                            tracing::info!(peer_id = %self.local_peer_id, "swarm shutting down");
                            break;
                        }
                        Some(command) => self.handle_command(command).await,
                    }
                }
                internal = self.internal_rx.recv() => {
                    if let Some(InternalEvent::SendTensorResponse { peer, channel, response }) = internal {
                        self.decrement_inbound_inflight(&peer);
                        if self.swarm.behaviour_mut().tensor_transfer.send_response(channel, response).is_err() {
                            tracing::debug!(%peer, "failed to send tensor response; channel closed");
                        }
                    }
                }
                _ = heartbeat_tick.tick() => {
                    if !self.connected_peers.is_empty() {
                        self.heartbeat_seq += 1;
                        let payload = ControlPayload::Heartbeat(Heartbeat {
                            epoch: 0,
                            step: 0,
                            sequence: self.heartbeat_seq,
                            active_peers: self.connected_peers.len() as u32,
                            capabilities: Some(CapabilityAd {
                                vram_mib: 0,
                                estimated_tflops_fp16: 0.0,
                                upload_mbps: self.config.bandwidth.max_upload_mbps.round() as u32,
                                download_mbps: self.config.bandwidth.max_download_mbps.round() as u32,
                                relay_capable: self.config.enable_relay_server,
                                supported_dtypes: vec!["bf16".into(), "fp16".into(), "fp32".into()],
                            }),
                        });
                        if let Err(err) = self.publish_control(payload) {
                            tracing::debug!(error = %err, "periodic heartbeat skipped");
                        }
                    }
                }
                _ = async {
                    if let Some(ref mut t) = bootstrap_tick {
                        t.tick().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {
                    if !self.connected_peers.is_empty()
                        && let Err(err) = self.swarm.behaviour_mut().kademlia.bootstrap()
                    {
                        tracing::debug!(error = %err, "periodic Kademlia bootstrap skipped");
                    }
                }
            }
        }
    }

    fn next_nonce(&mut self) -> u64 {
        self.nonce_counter = self.nonce_counter.wrapping_add(1);
        self.nonce_counter
    }

    fn decrement_inbound_inflight(&mut self, peer: &PeerId) {
        if let Some(count) = self.inbound_inflight.get_mut(peer) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.inbound_inflight.remove(peer);
            }
        }
    }

    fn sync_gossip_score(&mut self, peer: PeerId) {
        if let Some(rec) = self.reputation.get(&peer) {
            let _ = self
                .swarm
                .behaviour_mut()
                .gossipsub
                .set_application_score(&peer, rec.score);
        }
    }

    async fn notify_tier_change(&mut self, peer: PeerId, old_tier: PeerTier, new_tier: PeerTier) {
        self.sync_gossip_score(peer);
        if old_tier != new_tier {
            tracing::info!(%peer, ?old_tier, ?new_tier, "peer trust tier changed");
            self.worker
                .on_peer_tier_changed(peer, old_tier, new_tier)
                .await;
            if new_tier == PeerTier::Banned {
                let _ = self.swarm.disconnect_peer_id(peer);
            }
        }
    }

    async fn penalize_invalid(&mut self, peer: PeerId, reason: &str) {
        let old = self.reputation.tier_of(&peer);
        let new = self.reputation.record_invalid_event(peer, reason);
        tracing::warn!(%peer, reason, ?new, "penalized peer for invalid protocol event");
        self.notify_tier_change(peer, old, new).await;
    }

    async fn reward_contribution(&mut self, peer: PeerId) {
        let old = self.reputation.tier_of(&peer);
        let new = self.reputation.record_valid_contribution(peer);
        self.notify_tier_change(peer, old, new).await;
    }

    fn publish_control(&mut self, payload: ControlPayload) -> Result<MessageId, SwarmError> {
        let topic = match &payload {
            ControlPayload::Heartbeat(_) => self.topics.heartbeat.clone(),
            ControlPayload::EpochSync(_) => self.topics.epoch.clone(),
            ControlPayload::TensorAnnounce(_) => self.topics.tensor_announce.clone(),
            ControlPayload::SlashingReport(_) => self.topics.slashing.clone(),
        };
        let env = ControlEnvelope::new(self.local_peer_id, self.next_nonce(), payload);
        let bytes = env.encode_bytes();
        let max_bytes = self
            .config
            .security
            .max_control_message_bytes
            .min(MAX_GOSSIP_CONTROL_BYTES);
        if bytes.len() > max_bytes {
            return Err(SwarmError::Publish(format!(
                "control message size {} exceeds GossipSub cap {max_bytes} (bulk tensors are forbidden on GossipSub)",
                bytes.len()
            )));
        }
        self.swarm
            .behaviour_mut()
            .gossipsub
            .publish(topic, bytes)
            .map_err(|err| SwarmError::Publish(err.to_string()))
    }

    async fn handle_command(&mut self, cmd: SwarmCommand) {
        match cmd {
            SwarmCommand::Dial { addr, reply } => {
                let res = self
                    .swarm
                    .dial(addr.clone())
                    .map_err(|source| SwarmError::Dial { addr, source });
                let _ = reply.send(res);
            }
            SwarmCommand::PublishControl { payload, reply } => {
                let _ = reply.send(self.publish_control(payload));
            }
            SwarmCommand::FetchTensor {
                peer,
                tensor_id,
                reply,
            } => {
                if self.reputation.is_banned(&peer) {
                    let _ = reply.send(Err(SwarmError::PeerBanned(peer)));
                    return;
                }
                let req_id = self
                    .swarm
                    .behaviour_mut()
                    .tensor_transfer
                    .send_request(&peer, TensorRequest::GetManifest { tensor_id });
                self.pending_requests.insert(
                    req_id,
                    PendingRequest::Manifest {
                        peer,
                        tensor_id,
                        reply,
                    },
                );
            }
            SwarmCommand::GetConnectedPeers { reply } => {
                let _ = reply.send(self.connected_peers.iter().copied().collect());
            }
            SwarmCommand::GetListenAddrs { reply } => {
                let _ = reply.send(self.listen_addrs.iter().cloned().collect());
            }
            SwarmCommand::GetPeerReputation { peer, reply } => {
                let snap = self.reputation.get(&peer).map(|rec| ReputationSnapshot {
                    peer_id: peer.to_string(),
                    tier: rec.tier,
                    score: rec.score,
                    valid_contributions: rec.valid_contributions,
                    invalid_events: rec.invalid_events,
                    slashing_events: rec.slashing_events,
                    ban_reason: rec.ban_reason.clone(),
                });
                let _ = reply.send(snap);
            }
            SwarmCommand::GetAllReputations { reply } => {
                let _ = reply.send(self.reputation.snapshots());
            }
            SwarmCommand::GetNatStatus { reply } => {
                let _ = reply.send(self.nat_status.clone());
            }
            SwarmCommand::GetBandwidthStats { reply } => {
                let _ = reply.send((
                    self.upload_limiter.bytes_transferred(),
                    self.download_limiter.bytes_transferred(),
                ));
            }
            SwarmCommand::TriggerBootstrap { reply } => {
                let res = self
                    .swarm
                    .behaviour_mut()
                    .kademlia
                    .bootstrap()
                    .map(|_| ())
                    .map_err(|err| SwarmError::Bootstrap(err.to_string()));
                let _ = reply.send(res);
            }
            SwarmCommand::BanPeer {
                peer,
                reason,
                duration,
                reply,
            } => {
                let old = self.reputation.tier_of(&peer);
                self.reputation.ban_peer(peer, reason, duration);
                self.notify_tier_change(peer, old, PeerTier::Banned).await;
                let _ = reply.send(());
            }
            SwarmCommand::PermanentBanPeer {
                peer,
                reason,
                reply,
            } => {
                let old = self.reputation.tier_of(&peer);
                self.reputation.ban_peer(
                    peer,
                    reason.clone(),
                    Some(Duration::from_secs(365 * 86_400 * 10)),
                );
                // Feed confirmed hostile PeerId straight into libp2p's allow_block_list.
                self.swarm.behaviour_mut().blocked_peers.block_peer(peer);
                tracing::warn!(%peer, reason, "peer permanently blocked via allow_block_list");
                self.notify_tier_change(peer, old, PeerTier::Banned).await;
                let _ = reply.send(());
            }
            SwarmCommand::IsPermanentlyBlocked { peer, reply } => {
                let blocked = self
                    .swarm
                    .behaviour()
                    .blocked_peers
                    .blocked_peers()
                    .contains(&peer);
                let _ = reply.send(blocked);
            }
            SwarmCommand::GetGossipPeerScore { peer, reply } => {
                let score = self.swarm.behaviour().gossipsub.peer_score(&peer);
                let _ = reply.send(score);
            }
            SwarmCommand::PublishOriginRecord { key, value, reply } => {
                let record = kad::Record::new(key, value);
                let res = self
                    .swarm
                    .behaviour_mut()
                    .kademlia
                    .put_record(record, kad::Quorum::One)
                    .map(|_| ())
                    .map_err(|err| SwarmError::Bootstrap(err.to_string()));
                let _ = reply.send(res);
            }
            SwarmCommand::ResolveOriginRecord { key, reply } => {
                let _ = self
                    .swarm
                    .behaviour_mut()
                    .kademlia
                    .get_record(kad::RecordKey::new(&key));
                let _ = reply.send(());
            }
            SwarmCommand::GetTransferCheckpoint { tensor_id, reply } => {
                let _ = reply.send(self.transfer_checkpoints.get(&tensor_id).cloned());
            }
            SwarmCommand::Shutdown => {}
        }
    }

    async fn handle_swarm_event(&mut self, event: SwarmEvent<NeuroNodeBehaviourEvent>) {
        match event {
            SwarmEvent::NewListenAddr { address, .. } => {
                tracing::info!(%address, "listening");
                self.listen_addrs.insert(address);
            }
            SwarmEvent::ExpiredListenAddr { address, .. } => {
                self.listen_addrs.remove(&address);
            }
            SwarmEvent::ConnectionEstablished {
                peer_id,
                connection_id,
                endpoint,
                ..
            } => {
                if self.reputation.is_banned(&peer_id) {
                    tracing::warn!(%peer_id, %connection_id, "closing connection from banned peer");
                    self.swarm.close_connection(connection_id);
                    return;
                }

                let remote_addr = endpoint.get_remote_address();
                let ip = extract_direct_ip(remote_addr);
                if let Err(denial) =
                    self.subnet_tracker
                        .register_connection(connection_id, peer_id, ip)
                {
                    tracing::warn!(%peer_id, %remote_addr, error = %denial, "closing connection violating subnet/global cap");
                    self.swarm.close_connection(connection_id);
                    return;
                }

                self.connected_peers.insert(peer_id);
                self.reputation.record_seen(peer_id);
                tracing::debug!(%peer_id, %remote_addr, "connection established");
            }
            SwarmEvent::ConnectionClosed {
                peer_id,
                connection_id,
                num_established,
                ..
            } => {
                self.subnet_tracker.unregister_connection(connection_id);
                if num_established == 0 {
                    self.connected_peers.remove(&peer_id);
                    self.inbound_inflight.remove(&peer_id);
                    self.worker.on_peer_disconnected(peer_id).await;
                    tracing::debug!(%peer_id, "all connections closed");
                }
            }
            SwarmEvent::Behaviour(ev) => self.handle_behaviour_event(ev).await,
            SwarmEvent::Dialing { peer_id, .. } => {
                tracing::trace!(?peer_id, "dialing peer");
            }
            SwarmEvent::OutgoingConnectionError { peer_id, error, .. } => {
                tracing::debug!(?peer_id, error = %error, "outgoing connection failed");
            }
            SwarmEvent::IncomingConnectionError {
                local_addr,
                send_back_addr,
                error,
                ..
            } => {
                tracing::debug!(%local_addr, %send_back_addr, error = %error, "incoming connection failed");
            }
            _ => {}
        }
    }

    async fn handle_behaviour_event(&mut self, event: NeuroNodeBehaviourEvent) {
        match event {
            NeuroNodeBehaviourEvent::Identify(identify::Event::Received {
                peer_id, info, ..
            }) => {
                if !self.reputation.is_banned(&peer_id) {
                    for addr in info.listen_addrs {
                        self.swarm
                            .behaviour_mut()
                            .kademlia
                            .add_address(&peer_id, addr);
                    }
                }
            }
            NeuroNodeBehaviourEvent::Autonat(autonat::v1::Event::StatusChanged { old, new }) => {
                tracing::info!(?old, ?new, "AutoNAT reachability status changed");
                let is_public = new.is_public();
                let status = format!("{new:?}");
                self.nat_status = new;
                let _ = self
                    .worker
                    .on_control_event(
                        self.local_peer_id,
                        ControlEvent::NatStatusChanged { is_public, status },
                    )
                    .await;
            }
            NeuroNodeBehaviourEvent::RelayClient(ev) => match ev {
                relay::client::Event::ReservationReqAccepted {
                    relay_peer_id,
                    renewal,
                    ..
                } => {
                    tracing::info!(%relay_peer_id, renewal, "relay reservation accepted");
                }
                relay::client::Event::OutboundCircuitEstablished { relay_peer_id, .. } => {
                    tracing::debug!(%relay_peer_id, "outbound relay circuit established");
                }
                relay::client::Event::InboundCircuitEstablished { src_peer_id, .. } => {
                    tracing::debug!(%src_peer_id, "inbound relay circuit established");
                }
            },
            NeuroNodeBehaviourEvent::RelayServer(ev) => {
                tracing::debug!(?ev, "relay server event");
            }
            NeuroNodeBehaviourEvent::Dcutr(dcutr::Event {
                remote_peer_id,
                result,
            }) => match result {
                Ok(conn_id) => {
                    tracing::info!(%remote_peer_id, %conn_id, "DCUtR hole-punch succeeded");
                }
                Err(err) => {
                    tracing::debug!(%remote_peer_id, error = %err, "DCUtR hole-punch failed");
                }
            },
            NeuroNodeBehaviourEvent::Kademlia(kad::Event::OutboundQueryProgressed {
                result,
                ..
            }) => {
                tracing::trace!(?result, "Kademlia query progressed");
            }
            NeuroNodeBehaviourEvent::Gossipsub(gossipsub::Event::Message {
                propagation_source,
                message_id,
                message,
            }) => {
                self.handle_gossip_message(propagation_source, message_id, message)
                    .await;
            }
            NeuroNodeBehaviourEvent::TensorTransfer(ev) => {
                self.handle_tensor_event(ev).await;
            }
            _ => {}
        }
    }

    async fn handle_gossip_message(
        &mut self,
        propagation_source: PeerId,
        message_id: MessageId,
        message: gossipsub::Message,
    ) {
        if self.reputation.is_banned(&propagation_source) {
            self.swarm
                .behaviour_mut()
                .gossipsub
                .report_message_validation_result(
                    &message_id,
                    &propagation_source,
                    MessageAcceptance::Reject,
                );
            return;
        }

        if let Some(src) = message.source
            && self.reputation.is_banned(&src)
        {
            self.swarm
                .behaviour_mut()
                .gossipsub
                .report_message_validation_result(
                    &message_id,
                    &propagation_source,
                    MessageAcceptance::Reject,
                );
            return;
        }

        let envelope = match ControlEnvelope::decode_bytes(
            &message.data,
            self.config.security.max_control_message_bytes,
        ) {
            Ok(env) => env,
            Err(err) => {
                self.penalize_invalid(
                    propagation_source,
                    &format!("malformed control frame: {err}"),
                )
                .await;
                self.swarm
                    .behaviour_mut()
                    .gossipsub
                    .report_message_validation_result(
                        &message_id,
                        &propagation_source,
                        MessageAcceptance::Reject,
                    );
                return;
            }
        };

        let sender = match envelope.validate(
            message.source,
            now_unix_ms(),
            self.config.security.max_clock_skew_secs,
            self.config.security.max_message_age_secs,
            self.config.max_tensor_bytes,
        ) {
            Ok(peer) => peer,
            Err(err) => {
                self.penalize_invalid(
                    propagation_source,
                    &format!("invalid control envelope: {err}"),
                )
                .await;
                self.swarm
                    .behaviour_mut()
                    .gossipsub
                    .report_message_validation_result(
                        &message_id,
                        &propagation_source,
                        MessageAcceptance::Reject,
                    );
                return;
            }
        };

        let Some(payload) = envelope.payload else {
            self.swarm
                .behaviour_mut()
                .gossipsub
                .report_message_validation_result(
                    &message_id,
                    &propagation_source,
                    MessageAcceptance::Reject,
                );
            return;
        };

        // Ensure message topic matches payload variant to prevent cross-topic spoofing.
        let expected_topic_hash = match &payload {
            ControlPayload::Heartbeat(_) => self.topics.heartbeat.hash(),
            ControlPayload::EpochSync(_) => self.topics.epoch.hash(),
            ControlPayload::TensorAnnounce(_) => self.topics.tensor_announce.hash(),
            ControlPayload::SlashingReport(_) => self.topics.slashing.hash(),
        };
        if message.topic != expected_topic_hash {
            self.penalize_invalid(sender, "control payload topic mismatch")
                .await;
            self.swarm
                .behaviour_mut()
                .gossipsub
                .report_message_validation_result(
                    &message_id,
                    &propagation_source,
                    MessageAcceptance::Reject,
                );
            return;
        }

        let tier = self.reputation.tier_of(&sender);
        let (allowed, event) = match payload {
            ControlPayload::Heartbeat(hb) => (true, ControlEvent::Heartbeat(hb)),
            ControlPayload::EpochSync(sync) => {
                (tier.can_sync_epoch(), ControlEvent::EpochSync(sync))
            }
            ControlPayload::TensorAnnounce(ann) => (
                tier.can_announce_tensor(),
                ControlEvent::TensorAnnounce(ann),
            ),
            ControlPayload::SlashingReport(report) => (
                tier.can_relay_slashing(),
                ControlEvent::SlashingReport(report),
            ),
        };

        if !allowed {
            tracing::debug!(%sender, ?tier, "ignoring control message below required trust tier");
            self.swarm
                .behaviour_mut()
                .gossipsub
                .report_message_validation_result(
                    &message_id,
                    &propagation_source,
                    MessageAcceptance::Ignore,
                );
            return;
        }

        self.reputation.record_seen(sender);
        self.swarm
            .behaviour_mut()
            .gossipsub
            .report_message_validation_result(
                &message_id,
                &propagation_source,
                MessageAcceptance::Accept,
            );

        if let Err(err) = self.worker.on_control_event(sender, event).await {
            tracing::warn!(%sender, error = %err, "worker bridge rejected control event");
        }
    }

    async fn handle_tensor_event(
        &mut self,
        ev: request_response::Event<TensorRequest, TensorResponse>,
    ) {
        match ev {
            request_response::Event::Message { peer, message, .. } => match message {
                request_response::Message::Request {
                    request, channel, ..
                } => {
                    let tier = self.reputation.tier_of(&peer);
                    if tier == PeerTier::Banned {
                        let _ = self.swarm.behaviour_mut().tensor_transfer.send_response(
                            channel,
                            TensorResponse::Error {
                                code: 403,
                                message: "peer is banned".into(),
                            },
                        );
                        return;
                    }

                    let current = self.inbound_inflight.get(&peer).copied().unwrap_or(0);
                    let limit = tier.max_concurrent_tensor_requests();
                    if current >= limit {
                        let _ = self.swarm.behaviour_mut().tensor_transfer.send_response(
                            channel,
                            TensorResponse::Error {
                                code: 429,
                                message: format!(
                                    "concurrency limit ({limit}) exceeded for tier {tier:?}"
                                ),
                            },
                        );
                        return;
                    }

                    *self.inbound_inflight.entry(peer).or_insert(0) += 1;
                    let store = Arc::clone(&self.store);
                    let internal_tx = self.internal_tx.clone();
                    tokio::spawn(async move {
                        let response = match request {
                            TensorRequest::GetManifest { tensor_id } => {
                                match store.get_manifest(tensor_id).await {
                                    Some(manifest) => TensorResponse::Manifest(manifest),
                                    None => TensorResponse::NotFound { tensor_id },
                                }
                            }
                            TensorRequest::GetChunk {
                                tensor_id,
                                chunk_index,
                            } => match store.get_chunk(tensor_id, chunk_index).await {
                                Some(chunk) => TensorResponse::Chunk(chunk),
                                None => TensorResponse::NotFound { tensor_id },
                            },
                        };
                        let _ = internal_tx
                            .send(InternalEvent::SendTensorResponse {
                                peer,
                                channel,
                                response,
                            })
                            .await;
                    });
                }
                request_response::Message::Response {
                    request_id,
                    response,
                } => {
                    self.handle_tensor_response(request_id, peer, response)
                        .await;
                }
            },
            request_response::Event::OutboundFailure {
                request_id,
                peer,
                error,
                ..
            } => {
                if let Some(pending) = self.pending_requests.remove(&request_id) {
                    let reply = match pending {
                        PendingRequest::Manifest { reply, .. } => reply,
                        PendingRequest::Chunk { reply, .. } => reply,
                    };
                    let _ = reply.send(Err(SwarmError::TensorTransfer(format!(
                        "outbound request to {peer} failed: {error}"
                    ))));
                }
            }
            request_response::Event::InboundFailure { peer, error, .. } => {
                tracing::debug!(%peer, error = %error, "inbound tensor request failed");
            }
            request_response::Event::ResponseSent { .. } => {}
        }
    }

    async fn handle_tensor_response(
        &mut self,
        request_id: OutboundRequestId,
        peer: PeerId,
        response: TensorResponse,
    ) {
        let Some(pending) = self.pending_requests.remove(&request_id) else {
            return;
        };

        match pending {
            PendingRequest::Manifest {
                peer: expected_peer,
                tensor_id,
                reply,
            } => {
                if peer != expected_peer {
                    let _ = reply.send(Err(SwarmError::TensorTransfer(format!(
                        "unexpected response sender {peer} (expected {expected_peer})"
                    ))));
                    return;
                }
                match response {
                    TensorResponse::Manifest(manifest) => {
                        if manifest.schema_version != TENSOR_SCHEMA_VERSION
                            || manifest.tensor_id != tensor_id
                        {
                            self.penalize_invalid(peer, "manifest tensor_id or schema mismatch")
                                .await;
                            let _ = reply.send(Err(SwarmError::TensorTransfer(
                                "manifest tensor_id or schema mismatch".into(),
                            )));
                            return;
                        }
                        let assembler =
                            match TensorAssembler::new(manifest, self.config.max_tensor_bytes) {
                                Ok(a) => a,
                                Err(err) => {
                                    self.penalize_invalid(
                                        peer,
                                        &format!("invalid manifest: {err}"),
                                    )
                                    .await;
                                    let _ = reply
                                        .send(Err(SwarmError::TensorTransfer(err.to_string())));
                                    return;
                                }
                            };
                        let next_req = self.swarm.behaviour_mut().tensor_transfer.send_request(
                            &peer,
                            TensorRequest::GetChunk {
                                tensor_id,
                                chunk_index: 0,
                            },
                        );
                        self.pending_requests.insert(
                            next_req,
                            PendingRequest::Chunk {
                                peer,
                                chunk_index: 0,
                                assembler,
                                reply,
                            },
                        );
                    }
                    TensorResponse::NotFound { .. } => {
                        let _ = reply.send(Err(SwarmError::TensorTransfer(format!(
                            "tensor {tensor_id} not found on peer {peer}"
                        ))));
                    }
                    TensorResponse::Error { code, message } => {
                        let _ = reply.send(Err(SwarmError::TensorTransfer(format!(
                            "peer error {code}: {message}"
                        ))));
                    }
                    TensorResponse::Chunk(_) => {
                        self.penalize_invalid(peer, "unexpected chunk in response to GetManifest")
                            .await;
                        let _ = reply.send(Err(SwarmError::TensorTransfer(
                            "unexpected chunk response".into(),
                        )));
                    }
                }
            }
            PendingRequest::Chunk {
                peer: expected_peer,
                chunk_index,
                mut assembler,
                reply,
            } => {
                if peer != expected_peer {
                    let _ = reply.send(Err(SwarmError::TensorTransfer(format!(
                        "unexpected response sender {peer} (expected {expected_peer})"
                    ))));
                    return;
                }
                match response {
                    TensorResponse::Chunk(chunk) => {
                        if chunk.chunk_index != chunk_index {
                            self.penalize_invalid(peer, "chunk index mismatch").await;
                            let _ = reply.send(Err(SwarmError::TensorTransfer(
                                "chunk index mismatch".into(),
                            )));
                            return;
                        }
                        match assembler.insert_chunk(chunk) {
                            Ok(true) => match assembler.finalize() {
                                Ok((manifest, bytes)) => {
                                    self.transfer_checkpoints.remove(&manifest.tensor_id);
                                    if let Err(err) =
                                        self.store.put_tensor(manifest.clone(), bytes.clone()).await
                                    {
                                        let _ = reply
                                            .send(Err(SwarmError::TensorTransfer(err.to_string())));
                                        return;
                                    }
                                    self.reward_contribution(peer).await;
                                    let peer_weight = self.subnet_tracker.peer_weight(&peer);
                                    let peer_tier = self.reputation.tier_of(&peer);
                                    let received = ReceivedTensor {
                                        manifest: manifest.clone(),
                                        payload: TensorPayload::Bytes(bytes),
                                        peer_weight,
                                        peer_tier,
                                    };
                                    if let Err(err) =
                                        self.worker.on_tensor_received(peer, received).await
                                    {
                                        tracing::warn!(%peer, error = %err, "worker rejected verified tensor");
                                    }
                                    let _ = reply.send(Ok(manifest));
                                }
                                Err(err) => {
                                    self.penalize_invalid(
                                        peer,
                                        &format!("full tensor BLAKE3 mismatch: {err}"),
                                    )
                                    .await;
                                    let _ = reply
                                        .send(Err(SwarmError::TensorTransfer(err.to_string())));
                                }
                            },
                            Ok(false) => {
                                let cp = assembler.checkpoint();
                                let tensor_id = cp.tensor_id;
                                self.transfer_checkpoints.insert(tensor_id, cp);
                                let next_idx = chunk_index + 1;
                                let next_req =
                                    self.swarm.behaviour_mut().tensor_transfer.send_request(
                                        &peer,
                                        TensorRequest::GetChunk {
                                            tensor_id,
                                            chunk_index: next_idx,
                                        },
                                    );
                                self.pending_requests.insert(
                                    next_req,
                                    PendingRequest::Chunk {
                                        peer,
                                        chunk_index: next_idx,
                                        assembler,
                                        reply,
                                    },
                                );
                            }
                            Err(err) => {
                                self.penalize_invalid(
                                    peer,
                                    &format!("corrupt tensor chunk: {err}"),
                                )
                                .await;
                                let _ =
                                    reply.send(Err(SwarmError::TensorTransfer(err.to_string())));
                            }
                        }
                    }
                    TensorResponse::NotFound { tensor_id } => {
                        let _ = reply.send(Err(SwarmError::TensorTransfer(format!(
                            "chunk {chunk_index} of tensor {tensor_id} missing on peer {peer}"
                        ))));
                    }
                    TensorResponse::Error { code, message } => {
                        let _ = reply.send(Err(SwarmError::TensorTransfer(format!(
                            "peer error {code}: {message}"
                        ))));
                    }
                    TensorResponse::Manifest(_) => {
                        self.penalize_invalid(peer, "unexpected manifest in response to GetChunk")
                            .await;
                        let _ = reply.send(Err(SwarmError::TensorTransfer(
                            "unexpected manifest response".into(),
                        )));
                    }
                }
            }
        }
    }
}
