//! Combined libp2p `NetworkBehaviour` integrating discovery, NAT traversal, control, and data planes.

use std::time::Duration;

use libp2p::identity::Keypair;
use libp2p::swarm::NetworkBehaviour;
use libp2p::swarm::behaviour::toggle::Toggle;
use libp2p::{
    PeerId, StreamProtocol, allow_block_list, autonat, dcutr, gossipsub, identify, kad, relay,
    request_response,
};
use thiserror::Error;

use crate::config::NodeConfig;
use crate::protocol::control::ControlTopics;
use crate::protocol::tensor::{
    DEFAULT_MAX_FRAME_BYTES, TENSOR_PROTOCOL_NAME, TensorCodec, TensorProtocol,
};
use crate::security::BandwidthLimiter;

/// Protocol version advertised via libp2p Identify.
pub const IDENTIFY_PROTOCOL_VERSION: &str = "/neuronode/1.0.0";
/// Agent version string advertised via libp2p Identify.
pub const IDENTIFY_AGENT_VERSION: &str = concat!("neuronode-net/", env!("CARGO_PKG_VERSION"));

/// Errors encountered while constructing [`NeuroNodeBehaviour`].
#[derive(Debug, Error)]
pub enum BehaviourError {
    #[error("failed to configure gossipsub: {0}")]
    GossipsubConfig(String),
    #[error("failed to initialize gossipsub behaviour: {0}")]
    GossipsubInit(String),
    #[error("failed to configure gossipsub peer scoring: {0}")]
    GossipsubPeerScore(String),
    #[error("invalid Kademlia protocol name derived from network_id '{0}': {1}")]
    InvalidKadProtocol(String, String),
}

/// Combined `libp2p` behaviour driving all `neuronode-net` protocols.
#[derive(NetworkBehaviour)]
pub struct NeuroNodeBehaviour {
    /// Permanent ban list dropping connections and halting routing for confirmed hostile PeerIds.
    pub blocked_peers: allow_block_list::Behaviour<allow_block_list::BlockedPeers>,
    /// Low-latency control-plane pub/sub mesh with strict message validation & PeerScores.
    pub gossipsub: gossipsub::Behaviour,
    /// Kademlia DHT for decentralized peer discovery and routing.
    pub kademlia: kad::Behaviour<kad::store::MemoryStore>,
    /// Peer protocol/address advertisement and signed peer records.
    pub identify: identify::Behaviour,
    /// NAT reachability probing for consumer/home networks.
    pub autonat: autonat::v1::Behaviour,
    /// Circuit Relay v2 client transport behaviour for NAT-traversed dialing/listening.
    pub relay_client: relay::client::Behaviour,
    /// Optional Circuit Relay v2 server (enabled only on publicly reachable helper nodes).
    pub relay_server: Toggle<relay::Behaviour>,
    /// Direct Connection Upgrade through Relay (hole punching).
    pub dcutr: dcutr::Behaviour,
    /// Chunked, BLAKE3-verified, bandwidth-capped tensor transfer protocol.
    pub tensor_transfer: request_response::Behaviour<TensorCodec>,
}

impl NeuroNodeBehaviour {
    /// Constructs the combined behaviour wired to the node's keypair, relay client, and rate limiters.
    pub fn new(
        keypair: &Keypair,
        relay_client: relay::client::Behaviour,
        config: &NodeConfig,
        upload_limiter: BandwidthLimiter,
        download_limiter: BandwidthLimiter,
    ) -> Result<Self, BehaviourError> {
        let local_peer_id = PeerId::from(keypair.public());

        // GossipSub: strict authenticity + explicit application validation + PeerScores.
        let gossipsub_config = gossipsub::ConfigBuilder::default()
            .heartbeat_interval(Duration::from_secs(1))
            .validation_mode(gossipsub::ValidationMode::Strict)
            .validate_messages()
            .max_transmit_size(config.security.max_control_message_bytes)
            .message_id_fn(|message: &gossipsub::Message| {
                let mut hasher = blake3::Hasher::new();
                hasher.update(message.topic.as_str().as_bytes());
                if let Some(source) = message.source {
                    hasher.update(&source.to_bytes());
                }
                hasher.update(&message.data);
                gossipsub::MessageId::from(hasher.finalize().as_bytes().to_vec())
            })
            .build()
            .map_err(|err| BehaviourError::GossipsubConfig(err.to_string()))?;

        let mut gossipsub = gossipsub::Behaviour::new(
            gossipsub::MessageAuthenticity::Signed(keypair.clone()),
            gossipsub_config,
        )
        .map_err(|err| BehaviourError::GossipsubInit(err.to_string()))?;

        // Tune GossipSub PeerScoreParams so invalid messages, failed BLAKE3 checks, or
        // missed heartbeats automatically quarantine and graylist borderline peers.
        let topics = ControlTopics::for_network(&config.network_id);
        let mut score_params = gossipsub::PeerScoreParams {
            app_specific_weight: 1.0,
            ip_colocation_factor_weight: if config.security.allow_loopback_subnet_bypass {
                0.0
            } else {
                -5.0
            },
            ip_colocation_factor_threshold: config.security.max_peers_per_subnet as f64,
            ..Default::default()
        };
        for topic in topics.all() {
            score_params.topics.insert(
                topic.hash(),
                gossipsub::TopicScoreParams {
                    topic_weight: 1.0,
                    time_in_mesh_weight: 0.05,
                    time_in_mesh_quantum: Duration::from_secs(1),
                    time_in_mesh_cap: 100.0,
                    first_message_deliveries_weight: 0.5,
                    first_message_deliveries_decay: 0.9,
                    first_message_deliveries_cap: 20.0,
                    mesh_message_deliveries_weight: -0.5,
                    mesh_message_deliveries_decay: 0.9,
                    mesh_message_deliveries_cap: 10.0,
                    mesh_message_deliveries_threshold: 1.0,
                    mesh_message_deliveries_window: Duration::from_secs(5),
                    mesh_message_deliveries_activation: Duration::from_secs(30),
                    mesh_failure_penalty_weight: -1.0,
                    mesh_failure_penalty_decay: 0.9,
                    invalid_message_deliveries_weight: -20.0,
                    invalid_message_deliveries_decay: 0.9,
                },
            );
        }
        let score_thresholds = gossipsub::PeerScoreThresholds {
            gossip_threshold: config.security.gossip_quarantine_threshold,
            publish_threshold: config.security.gossip_quarantine_threshold * 2.5,
            graylist_threshold: config.security.gossip_graylist_threshold,
            accept_px_threshold: 10.0,
            opportunistic_graft_threshold: 15.0,
        };
        gossipsub
            .with_peer_score(score_params, score_thresholds)
            .map_err(BehaviourError::GossipsubPeerScore)?;

        // Kademlia DHT namespaced by `network_id`.
        let kad_proto_str = format!("/neuronode/{}/kad/1.0.0", config.network_id);
        let kad_protocol = StreamProtocol::try_from_owned(kad_proto_str).map_err(|err| {
            BehaviourError::InvalidKadProtocol(config.network_id.clone(), err.to_string())
        })?;
        let mut kad_config = kad::Config::new(kad_protocol);
        kad_config.set_query_timeout(Duration::from_secs(30));
        let kad_store = kad::store::MemoryStore::new(local_peer_id);
        let kademlia = kad::Behaviour::with_config(local_peer_id, kad_store, kad_config);

        // Identify with signed peer records so observed addresses are cryptographically bound.
        let identify_config = identify::Config::new_with_signed_peer_record(
            IDENTIFY_PROTOCOL_VERSION.to_string(),
            keypair,
        )
        .with_agent_version(IDENTIFY_AGENT_VERSION.to_string());
        let identify = identify::Behaviour::new(identify_config);

        // AutoNAT probes connected peers to classify Public vs Private reachability.
        let autonat_config = autonat::v1::Config {
            timeout: Duration::from_secs(10),
            boot_delay: Duration::from_secs(5),
            refresh_interval: Duration::from_secs(60),
            retry_interval: Duration::from_secs(15),
            throttle_server_period: Duration::from_secs(10),
            use_connected: true,
            ..Default::default()
        };
        let autonat = autonat::v1::Behaviour::new(local_peer_id, autonat_config);

        // Optional Circuit Relay v2 server for public bootstrap/relay helpers.
        let relay_server = Toggle::from(if config.enable_relay_server {
            Some(relay::Behaviour::new(
                local_peer_id,
                relay::Config::default(),
            ))
        } else {
            None
        });

        // DCUtR upgrades relayed connections to direct peer-to-peer hole-punched links.
        let dcutr = dcutr::Behaviour::new(local_peer_id);

        // Chunked tensor transfer codec with upload/download token-bucket limits.
        let max_frame_size = (config.tensor_chunk_size_bytes.saturating_add(64 * 1024))
            .min(DEFAULT_MAX_FRAME_BYTES)
            .max(64 * 1024);
        let tensor_codec = TensorCodec::new(upload_limiter, download_limiter, max_frame_size);
        let tensor_protocol: TensorProtocol = StreamProtocol::new(TENSOR_PROTOCOL_NAME);
        let rr_config = request_response::Config::default()
            .with_request_timeout(config.tensor_request_timeout())
            .with_max_concurrent_streams(config.max_concurrent_tensor_streams);
        let tensor_transfer = request_response::Behaviour::with_codec(
            tensor_codec,
            std::iter::once((tensor_protocol, request_response::ProtocolSupport::Full)),
            rr_config,
        );

        Ok(Self {
            blocked_peers: allow_block_list::Behaviour::default(),
            gossipsub,
            kademlia,
            identify,
            autonat,
            relay_client,
            relay_server,
            dcutr,
            tensor_transfer,
        })
    }
}
