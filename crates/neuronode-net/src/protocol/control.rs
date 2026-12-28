//! Versioned Protobuf (`prost`) control-plane wire schemas and validation.

use std::time::{SystemTime, UNIX_EPOCH};

use libp2p::PeerId;
use libp2p::gossipsub::IdentTopic;
use prost::{Enumeration, Message, Oneof};
use thiserror::Error;

/// Current control-plane wire schema version.
pub const CONTROL_SCHEMA_VERSION: u32 = 1;

/// Returns the current Unix epoch timestamp in milliseconds.
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// GossipSub topic set namespaced by `network_id`.
#[derive(Debug, Clone)]
pub struct ControlTopics {
    pub heartbeat: IdentTopic,
    pub epoch: IdentTopic,
    pub tensor_announce: IdentTopic,
    pub slashing: IdentTopic,
}

impl ControlTopics {
    /// Builds namespaced topics for the given training swarm identifier.
    pub fn for_network(network_id: &str) -> Self {
        let base = format!("neuronode/{network_id}/control/v1");
        Self {
            heartbeat: IdentTopic::new(format!("{base}/heartbeat")),
            epoch: IdentTopic::new(format!("{base}/epoch")),
            tensor_announce: IdentTopic::new(format!("{base}/tensor-announce")),
            slashing: IdentTopic::new(format!("{base}/slashing")),
        }
    }

    /// Returns all control topics in deterministic order.
    pub fn all(&self) -> [&IdentTopic; 4] {
        [
            &self.heartbeat,
            &self.epoch,
            &self.tensor_announce,
            &self.slashing,
        ]
    }
}

/// Errors encountered while decoding or validating a control-plane message.
#[derive(Debug, Error)]
pub enum ControlError {
    #[error("control message size {actual} exceeds maximum {max} bytes")]
    MessageTooLarge { actual: usize, max: usize },
    #[error("failed to decode protobuf control envelope: {0}")]
    Decode(#[from] prost::DecodeError),
    #[error("unsupported control schema version: got {got}, expected {expected}")]
    UnsupportedSchemaVersion { got: u32, expected: u32 },
    #[error("control envelope missing payload")]
    MissingPayload,
    #[error("invalid sender peer id in envelope: {0}")]
    InvalidSenderPeerId(String),
    #[error("envelope sender {claimed} does not match authenticated source {source_peer}")]
    SenderMismatch {
        claimed: PeerId,
        source_peer: PeerId,
    },
    #[error("message timestamp {timestamp_ms} is too far in the future (now={now_ms})")]
    TimestampFromFuture { timestamp_ms: u64, now_ms: u64 },
    #[error("message timestamp {timestamp_ms} is stale (now={now_ms})")]
    StaleMessage { timestamp_ms: u64, now_ms: u64 },
    #[error("invalid control payload field: {0}")]
    InvalidField(String),
}

/// Versioned outer envelope carried over GossipSub control topics.
#[derive(Clone, PartialEq, Message)]
pub struct ControlEnvelope {
    #[prost(uint32, tag = "1")]
    pub schema_version: u32,
    #[prost(string, tag = "2")]
    pub sender_peer_id: String,
    #[prost(uint64, tag = "3")]
    pub timestamp_ms: u64,
    #[prost(uint64, tag = "4")]
    pub nonce: u64,
    #[prost(oneof = "ControlPayload", tags = "10, 11, 12, 13")]
    pub payload: Option<ControlPayload>,
}

/// Inner typed control-plane message variants.
#[derive(Clone, PartialEq, Oneof)]
pub enum ControlPayload {
    #[prost(message, tag = "10")]
    Heartbeat(Heartbeat),
    #[prost(message, tag = "11")]
    EpochSync(EpochSync),
    #[prost(message, tag = "12")]
    TensorAnnounce(TensorAnnounce),
    #[prost(message, tag = "13")]
    SlashingReport(SlashingReport),
}

/// Node hardware and network capability advertisement carried in [`Heartbeat`].
#[derive(Clone, PartialEq, Message)]
pub struct CapabilityAd {
    #[prost(uint32, tag = "1")]
    pub vram_mib: u32,
    #[prost(float, tag = "2")]
    pub estimated_tflops_fp16: f32,
    #[prost(uint32, tag = "3")]
    pub upload_mbps: u32,
    #[prost(uint32, tag = "4")]
    pub download_mbps: u32,
    #[prost(bool, tag = "5")]
    pub relay_capable: bool,
    #[prost(string, repeated, tag = "6")]
    pub supported_dtypes: Vec<String>,
}

/// Liveness heartbeat and capability advertisement.
#[derive(Clone, PartialEq, Message)]
pub struct Heartbeat {
    #[prost(uint64, tag = "1")]
    pub epoch: u64,
    #[prost(uint64, tag = "2")]
    pub step: u64,
    #[prost(uint64, tag = "3")]
    pub sequence: u64,
    #[prost(uint32, tag = "4")]
    pub active_peers: u32,
    #[prost(message, optional, tag = "5")]
    pub capabilities: Option<CapabilityAd>,
}

/// Phase within a DiLoCo / Local SGD outer synchronization epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Enumeration)]
#[repr(i32)]
pub enum EpochPhase {
    Unspecified = 0,
    LocalTraining = 1,
    PseudoGradientExchange = 2,
    Aggregating = 3,
    Committed = 4,
}

/// Epoch coordination broadcast.
#[derive(Clone, PartialEq, Message)]
pub struct EpochSync {
    #[prost(uint64, tag = "1")]
    pub epoch: u64,
    #[prost(uint64, tag = "2")]
    pub step: u64,
    #[prost(enumeration = "EpochPhase", tag = "3")]
    pub phase: i32,
    #[prost(uint32, tag = "4")]
    pub expected_participants: u32,
    #[prost(bytes = "vec", tag = "5")]
    pub state_digest: Vec<u8>,
}

/// Content-addressed announcement that a peer has a pseudo-gradient tensor ready for fetch.
#[derive(Clone, PartialEq, Message)]
pub struct TensorAnnounce {
    /// 32-byte BLAKE3 digest of the full tensor payload.
    #[prost(bytes = "vec", tag = "1")]
    pub tensor_id: Vec<u8>,
    #[prost(uint64, tag = "2")]
    pub epoch: u64,
    #[prost(uint64, tag = "3")]
    pub step: u64,
    #[prost(string, tag = "4")]
    pub layer_name: String,
    #[prost(string, tag = "5")]
    pub dtype: String,
    #[prost(uint64, tag = "6")]
    pub total_size: u64,
    #[prost(uint32, tag = "7")]
    pub chunk_size: u32,
    #[prost(uint32, tag = "8")]
    pub chunk_count: u32,
    /// Optional reachable multiaddresses (including `/p2p-circuit` relays) for the origin peer.
    #[prost(string, repeated, tag = "9")]
    pub origin_multiaddrs: Vec<String>,
}

/// Reason classification for a reputation slashing report.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Enumeration)]
#[repr(i32)]
pub enum SlashingReason {
    Unspecified = 0,
    CorruptTensor = 1,
    Equivocation = 2,
    ProtocolAbuse = 3,
    StaleReplay = 4,
    Other = 5,
}

/// Reputation gossip reporting suspected or proven peer misbehavior.
#[derive(Clone, PartialEq, Message)]
pub struct SlashingReport {
    #[prost(string, tag = "1")]
    pub offender_peer_id: String,
    #[prost(uint64, tag = "2")]
    pub epoch: u64,
    #[prost(enumeration = "SlashingReason", tag = "3")]
    pub reason: i32,
    #[prost(string, tag = "4")]
    pub detail: String,
    /// Optional 32-byte BLAKE3 digest referencing the offending payload or transcript.
    #[prost(bytes = "vec", tag = "5")]
    pub evidence_digest: Vec<u8>,
}

impl ControlEnvelope {
    /// Constructs a new versioned envelope stamped with the current Unix time.
    pub fn new(sender: PeerId, nonce: u64, payload: ControlPayload) -> Self {
        Self {
            schema_version: CONTROL_SCHEMA_VERSION,
            sender_peer_id: sender.to_string(),
            timestamp_ms: now_unix_ms(),
            nonce,
            payload: Some(payload),
        }
    }

    /// Encodes the envelope to Protobuf bytes.
    pub fn encode_bytes(&self) -> Vec<u8> {
        self.encode_to_vec()
    }

    /// Decodes a Protobuf byte slice enforcing `max_bytes` before parsing.
    pub fn decode_bytes(bytes: &[u8], max_bytes: usize) -> Result<Self, ControlError> {
        if bytes.len() > max_bytes {
            return Err(ControlError::MessageTooLarge {
                actual: bytes.len(),
                max: max_bytes,
            });
        }
        Ok(Self::decode(bytes)?)
    }

    /// Validates schema version, sender authenticity, freshness window, and payload invariants.
    pub fn validate(
        &self,
        expected_source: Option<PeerId>,
        now_ms: u64,
        max_clock_skew_secs: u64,
        max_message_age_secs: u64,
        max_tensor_bytes: u64,
    ) -> Result<PeerId, ControlError> {
        if self.schema_version != CONTROL_SCHEMA_VERSION {
            return Err(ControlError::UnsupportedSchemaVersion {
                got: self.schema_version,
                expected: CONTROL_SCHEMA_VERSION,
            });
        }

        let claimed_sender: PeerId = self
            .sender_peer_id
            .parse()
            .map_err(|err| ControlError::InvalidSenderPeerId(format!("{err}")))?;

        if let Some(source_peer) = expected_source
            && claimed_sender != source_peer
        {
            return Err(ControlError::SenderMismatch {
                claimed: claimed_sender,
                source_peer,
            });
        }

        let max_skew_ms = max_clock_skew_secs.saturating_mul(1000);
        if self.timestamp_ms > now_ms.saturating_add(max_skew_ms) {
            return Err(ControlError::TimestampFromFuture {
                timestamp_ms: self.timestamp_ms,
                now_ms,
            });
        }

        let max_age_ms = max_message_age_secs.saturating_mul(1000);
        if now_ms > self.timestamp_ms.saturating_add(max_age_ms) {
            return Err(ControlError::StaleMessage {
                timestamp_ms: self.timestamp_ms,
                now_ms,
            });
        }

        let payload = self.payload.as_ref().ok_or(ControlError::MissingPayload)?;
        match payload {
            ControlPayload::Heartbeat(hb) => {
                if let Some(caps) = &hb.capabilities {
                    if !caps.estimated_tflops_fp16.is_finite() || caps.estimated_tflops_fp16 < 0.0 {
                        return Err(ControlError::InvalidField(
                            "estimated_tflops_fp16 must be finite and >= 0".into(),
                        ));
                    }
                    if caps.supported_dtypes.len() > 16 {
                        return Err(ControlError::InvalidField(
                            "supported_dtypes exceeds max length 16".into(),
                        ));
                    }
                }
            }
            ControlPayload::EpochSync(sync) => {
                if EpochPhase::try_from(sync.phase).unwrap_or(EpochPhase::Unspecified)
                    == EpochPhase::Unspecified
                {
                    return Err(ControlError::InvalidField(
                        "epoch phase must not be unspecified".into(),
                    ));
                }
                if !sync.state_digest.is_empty() && sync.state_digest.len() != 32 {
                    return Err(ControlError::InvalidField(
                        "state_digest must be empty or 32 bytes".into(),
                    ));
                }
            }
            ControlPayload::TensorAnnounce(ann) => {
                if ann.tensor_id.len() != 32 {
                    return Err(ControlError::InvalidField(
                        "tensor_id must be a 32-byte BLAKE3 digest".into(),
                    ));
                }
                if ann.layer_name.trim().is_empty() || ann.layer_name.len() > 256 {
                    return Err(ControlError::InvalidField(
                        "layer_name must be 1..=256 bytes".into(),
                    ));
                }
                if ann.dtype.trim().is_empty() || ann.dtype.len() > 32 {
                    return Err(ControlError::InvalidField(
                        "dtype must be 1..=32 bytes".into(),
                    ));
                }
                if ann.total_size == 0 || ann.total_size > max_tensor_bytes {
                    return Err(ControlError::InvalidField(
                        "total_size out of allowed bounds".into(),
                    ));
                }
                if ann.chunk_size == 0 {
                    return Err(ControlError::InvalidField("chunk_size must be > 0".into()));
                }
                let expected_chunks = ann.total_size.div_ceil(ann.chunk_size as u64);
                if ann.chunk_count as u64 != expected_chunks {
                    return Err(ControlError::InvalidField(format!(
                        "chunk_count {} does not match expected {}",
                        ann.chunk_count, expected_chunks
                    )));
                }
            }
            ControlPayload::SlashingReport(report) => {
                let offender: PeerId = report.offender_peer_id.parse().map_err(|_| {
                    ControlError::InvalidField("offender_peer_id is not a valid PeerId".into())
                })?;
                if offender == claimed_sender {
                    return Err(ControlError::InvalidField(
                        "peer cannot submit slashing report against itself".into(),
                    ));
                }
                if SlashingReason::try_from(report.reason).unwrap_or(SlashingReason::Unspecified)
                    == SlashingReason::Unspecified
                {
                    return Err(ControlError::InvalidField(
                        "slashing reason must not be unspecified".into(),
                    ));
                }
                if report.detail.len() > 1024 {
                    return Err(ControlError::InvalidField(
                        "slashing detail exceeds 1024 bytes".into(),
                    ));
                }
                if !report.evidence_digest.is_empty() && report.evidence_digest.len() != 32 {
                    return Err(ControlError::InvalidField(
                        "evidence_digest must be empty or 32 bytes".into(),
                    ));
                }
            }
        }

        Ok(claimed_sender)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_and_validates_all_control_variants() {
        let sender = PeerId::random();
        let offender = PeerId::random();
        let now = now_unix_ms();

        let messages = vec![
            ControlPayload::Heartbeat(Heartbeat {
                epoch: 3,
                step: 150,
                sequence: 7,
                active_peers: 12,
                capabilities: Some(CapabilityAd {
                    vram_mib: 24576,
                    estimated_tflops_fp16: 82.5,
                    upload_mbps: 100,
                    download_mbps: 500,
                    relay_capable: false,
                    supported_dtypes: vec!["bf16".into(), "fp16".into()],
                }),
            }),
            ControlPayload::EpochSync(EpochSync {
                epoch: 3,
                step: 500,
                phase: EpochPhase::PseudoGradientExchange as i32,
                expected_participants: 8,
                state_digest: vec![0xAA; 32],
            }),
            ControlPayload::TensorAnnounce(TensorAnnounce {
                tensor_id: vec![0x11; 32],
                epoch: 3,
                step: 500,
                layer_name: "model.layers.0.self_attn.q_proj".into(),
                dtype: "bf16".into(),
                total_size: 1024,
                chunk_size: 300,
                chunk_count: 4,
                origin_multiaddrs: vec!["/ip4/127.0.0.1/udp/4001/quic-v1".into()],
            }),
            ControlPayload::SlashingReport(SlashingReport {
                offender_peer_id: offender.to_string(),
                epoch: 3,
                reason: SlashingReason::CorruptTensor as i32,
                detail: "chunk hash mismatch".into(),
                evidence_digest: vec![0x22; 32],
            }),
        ];

        for payload in messages {
            let env = ControlEnvelope::new(sender, 42, payload);
            let bytes = env.encode_bytes();
            let decoded = ControlEnvelope::decode_bytes(&bytes, 64 * 1024).unwrap();
            let peer = decoded
                .validate(Some(sender), now, 60, 300, 1024 * 1024)
                .unwrap();
            assert_eq!(peer, sender);
            assert_eq!(decoded, env);
        }
    }

    #[test]
    fn rejects_spoofed_sender_bad_version_and_stale_timestamp() {
        let sender = PeerId::random();
        let other = PeerId::random();
        let now = now_unix_ms();

        let env = ControlEnvelope::new(
            sender,
            1,
            ControlPayload::Heartbeat(Heartbeat {
                epoch: 1,
                step: 1,
                sequence: 1,
                active_peers: 1,
                capabilities: None,
            }),
        );
        assert!(matches!(
            env.validate(Some(other), now, 60, 300, 1024),
            Err(ControlError::SenderMismatch { .. })
        ));

        let mut bad_ver = env.clone();
        bad_ver.schema_version = 99;
        assert!(matches!(
            bad_ver.validate(Some(sender), now, 60, 300, 1024),
            Err(ControlError::UnsupportedSchemaVersion { .. })
        ));

        let mut stale = env;
        stale.timestamp_ms = now.saturating_sub(600_000);
        assert!(matches!(
            stale.validate(Some(sender), now, 60, 300, 1024),
            Err(ControlError::StaleMessage { .. })
        ));
    }
}
