//! Node configuration structs with TOML loading and validation.

use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use libp2p::Multiaddr;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default QUIC UDP listen port.
pub const DEFAULT_PORT: u16 = 4001;
/// Default tensor chunk size in bytes (4 MiB — within the 4–16 MiB streaming target).
pub const DEFAULT_CHUNK_SIZE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum allowed tensor chunk size in bytes (16 MiB).
pub const MAX_CHUNK_SIZE_BYTES: usize = 16 * 1024 * 1024;
/// Hard ceiling for GossipSub control-plane payloads (strictly `< 1 MB`).
pub const MAX_GOSSIP_CONTROL_BYTES: usize = 1_024 * 1_024 - 1;
/// Default maximum tensor payload size in bytes (256 MiB).
pub const DEFAULT_MAX_TENSOR_BYTES: u64 = 256 * 1024 * 1024;
/// Default gossipsub control-plane max transmit size in bytes (256 KiB).
pub const DEFAULT_MAX_CONTROL_MSG_BYTES: usize = 256 * 1024;

/// Errors returned while loading or validating [`NodeConfig`].
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse TOML config: {0}")]
    TomlParse(#[from] toml::de::Error),
    #[error("failed to serialize TOML config: {0}")]
    TomlSerialize(#[from] toml::ser::Error),
    #[error("invalid configuration: {0}")]
    Validation(String),
}

/// Top-level configuration for a `neuronode-net` daemon instance.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeConfig {
    /// Multiaddresses to listen on (e.g., `/ip4/0.0.0.0/udp/4001/quic-v1` and `/ip4/0.0.0.0/tcp/4001`).
    pub listen_addrs: Vec<Multiaddr>,
    /// Bootstrap peer multiaddresses (must include `/p2p/<peer_id>` to dial & register in Kademlia).
    pub bootstrap_peers: Vec<Multiaddr>,
    /// Path to the persistent Ed25519 identity keypair file.
    pub identity_path: PathBuf,
    /// Optional training swarm/run identifier used to namespace gossipsub topics and Kad protocol.
    pub network_id: String,
    /// Enable Circuit Relay v2 server mode on this node (only appropriate for publicly reachable nodes).
    pub enable_relay_server: bool,
    /// Idle connection timeout in seconds before closing unused connections.
    pub idle_connection_timeout_secs: u64,
    /// Heartbeat broadcast interval in seconds.
    pub heartbeat_interval_secs: u64,
    /// Kademlia periodic bootstrap interval in seconds.
    pub kad_bootstrap_interval_secs: u64,
    /// Request timeout for tensor transfer requests in seconds.
    pub tensor_request_timeout_secs: u64,
    /// Maximum concurrent inbound + outbound tensor transfer streams.
    pub max_concurrent_tensor_streams: usize,
    /// Default chunk size when splitting tensors for transfer.
    pub tensor_chunk_size_bytes: usize,
    /// Maximum total size accepted for a single tensor transfer.
    pub max_tensor_bytes: u64,
    /// Upload/download bandwidth shaping settings.
    pub bandwidth: BandwidthConfig,
    /// Anti-abuse, subnet cap, and reputation settings.
    pub security: SecurityConfig,
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self::with_port(DEFAULT_PORT)
    }
}

impl NodeConfig {
    /// Creates a default config listening on both QUIC/UDP and TCP on the given port.
    pub fn with_port(port: u16) -> Self {
        let quic: Multiaddr = format!("/ip4/0.0.0.0/udp/{port}/quic-v1")
            .parse()
            .expect("valid default QUIC multiaddr");
        let tcp: Multiaddr = format!("/ip4/0.0.0.0/tcp/{port}")
            .parse()
            .expect("valid default TCP multiaddr");
        Self {
            listen_addrs: vec![quic, tcp],
            bootstrap_peers: Vec::new(),
            identity_path: PathBuf::from("data/identity.key"),
            network_id: "neuronode-mainnet".to_string(),
            enable_relay_server: false,
            idle_connection_timeout_secs: 60,
            heartbeat_interval_secs: 15,
            kad_bootstrap_interval_secs: 300,
            tensor_request_timeout_secs: 30,
            max_concurrent_tensor_streams: 32,
            tensor_chunk_size_bytes: DEFAULT_CHUNK_SIZE_BYTES,
            max_tensor_bytes: DEFAULT_MAX_TENSOR_BYTES,
            bandwidth: BandwidthConfig::default(),
            security: SecurityConfig::default(),
        }
    }

    /// Loads a [`NodeConfig`] from a TOML file and validates it.
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let contents = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let cfg: Self = toml::from_str(&contents)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Serializes this configuration to a TOML string.
    pub fn to_toml_string(&self) -> Result<String, ConfigError> {
        Ok(toml::to_string_pretty(self)?)
    }

    /// Validates all configuration invariants.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.listen_addrs.is_empty() {
            return Err(ConfigError::Validation(
                "listen_addrs must not be empty".into(),
            ));
        }
        if self.network_id.trim().is_empty() {
            return Err(ConfigError::Validation(
                "network_id must not be empty".into(),
            ));
        }
        if self.idle_connection_timeout_secs == 0 {
            return Err(ConfigError::Validation(
                "idle_connection_timeout_secs must be > 0".into(),
            ));
        }
        if self.heartbeat_interval_secs == 0 {
            return Err(ConfigError::Validation(
                "heartbeat_interval_secs must be > 0".into(),
            ));
        }
        if self.tensor_request_timeout_secs == 0 {
            return Err(ConfigError::Validation(
                "tensor_request_timeout_secs must be > 0".into(),
            ));
        }
        if self.max_concurrent_tensor_streams == 0 {
            return Err(ConfigError::Validation(
                "max_concurrent_tensor_streams must be > 0".into(),
            ));
        }
        if self.tensor_chunk_size_bytes == 0 || self.tensor_chunk_size_bytes > MAX_CHUNK_SIZE_BYTES
        {
            return Err(ConfigError::Validation(format!(
                "tensor_chunk_size_bytes must be between 1 byte and {MAX_CHUNK_SIZE_BYTES} bytes (16 MiB)"
            )));
        }
        if self.max_tensor_bytes == 0 {
            return Err(ConfigError::Validation(
                "max_tensor_bytes must be > 0".into(),
            ));
        }
        self.bandwidth.validate()?;
        self.security.validate()?;
        Ok(())
    }

    pub fn idle_connection_timeout(&self) -> Duration {
        Duration::from_secs(self.idle_connection_timeout_secs)
    }

    pub fn heartbeat_interval(&self) -> Duration {
        Duration::from_secs(self.heartbeat_interval_secs)
    }

    pub fn kad_bootstrap_interval(&self) -> Duration {
        Duration::from_secs(self.kad_bootstrap_interval_secs)
    }

    pub fn tensor_request_timeout(&self) -> Duration {
        Duration::from_secs(self.tensor_request_timeout_secs)
    }
}

/// Bandwidth throttling limits for data-plane tensor transfers.
///
/// Rates are expressed in decimal megabits per second (`1 Mbps = 125,000 bytes/sec`).
/// A value of `0.0` disables throttling for that direction.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BandwidthConfig {
    /// Maximum upload bandwidth in Mbps (`0.0` = unlimited).
    pub max_upload_mbps: f64,
    /// Maximum download bandwidth in Mbps (`0.0` = unlimited).
    pub max_download_mbps: f64,
    /// Maximum token-bucket burst size in bytes (clamped internally to remain valid).
    pub burst_bytes: usize,
}

impl Default for BandwidthConfig {
    fn default() -> Self {
        Self {
            max_upload_mbps: 100.0,
            max_download_mbps: 200.0,
            burst_bytes: 512 * 1024,
        }
    }
}

impl BandwidthConfig {
    pub fn unlimited() -> Self {
        Self {
            max_upload_mbps: 0.0,
            max_download_mbps: 0.0,
            burst_bytes: 512 * 1024,
        }
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if !self.max_upload_mbps.is_finite() || self.max_upload_mbps < 0.0 {
            return Err(ConfigError::Validation(
                "bandwidth.max_upload_mbps must be finite and >= 0".into(),
            ));
        }
        if !self.max_download_mbps.is_finite() || self.max_download_mbps < 0.0 {
            return Err(ConfigError::Validation(
                "bandwidth.max_download_mbps must be finite and >= 0".into(),
            ));
        }
        if self.burst_bytes == 0 {
            return Err(ConfigError::Validation(
                "bandwidth.burst_bytes must be > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Tor-inspired anti-abuse, Sybil defense, and message validation parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SecurityConfig {
    /// Maximum active connections allowed from a single IPv4 `/16` or IPv6 `/32` prefix.
    pub max_connections_per_subnet: usize,
    /// Maximum distinct peers tracked/allowed per IPv4 `/16` or IPv6 `/32` prefix.
    pub max_peers_per_subnet: usize,
    /// Maximum aggregate peer weight allocated to any single IPv4 `/16` or IPv6 `/32` prefix.
    pub max_subnet_weight: f64,
    /// Maximum total concurrent connections across all subnets.
    pub max_total_connections: usize,
    /// Exempt loopback addresses (`127.0.0.0/8`, `::1`) from subnet caps (useful for local tests).
    pub allow_loopback_subnet_bypass: bool,
    /// Explicit IP allowlist exempt from subnet caps (e.g., trusted co-located test nodes).
    pub subnet_exempt_ips: Vec<IpAddr>,
    /// Maximum serialized byte size of a single gossipsub control message.
    pub max_control_message_bytes: usize,
    /// Maximum acceptable clock skew (seconds) for control-plane timestamps.
    pub max_clock_skew_secs: u64,
    /// Maximum lifetime (seconds) of a control-plane message before rejection as stale.
    pub max_message_age_secs: u64,
    /// Reputation score required to promote from `Probationary` to `Verified`.
    pub verified_score_threshold: f64,
    /// Reputation score required to promote from `Verified` to `Validator`.
    pub validator_score_threshold: f64,
    /// Minimum number of valid contributions required before promoting to `Verified`.
    pub verified_min_contributions: u64,
    /// Minimum number of valid contributions required before promoting to `Validator`.
    pub validator_min_contributions: u64,
    /// Reputation score at or below which a peer is automatically transitioned to `Banned`.
    pub ban_score_threshold: f64,
    /// Duration (seconds) a peer remains banned before it may re-enter as `Probationary`.
    pub ban_duration_secs: u64,
    /// Penalty applied to a peer's score on an invalid control message or corrupt chunk.
    pub invalid_message_penalty: f64,
    /// Penalty applied on a confirmed slashing offense.
    pub slashing_penalty: f64,
    /// Reward applied to a peer's score on a valid epoch contribution or verified tensor.
    pub valid_contribution_reward: f64,
    /// GossipSub PeerScore threshold below which gossip propagation is suppressed (quarantine).
    pub gossip_quarantine_threshold: f64,
    /// GossipSub PeerScore threshold below which all message processing is suppressed (graylist).
    pub gossip_graylist_threshold: f64,
}

impl Default for SecurityConfig {
    fn default() -> Self {
        Self {
            max_connections_per_subnet: 4,
            max_peers_per_subnet: 3,
            max_subnet_weight: 2.0,
            max_total_connections: 128,
            allow_loopback_subnet_bypass: false,
            subnet_exempt_ips: Vec::new(),
            max_control_message_bytes: DEFAULT_MAX_CONTROL_MSG_BYTES,
            max_clock_skew_secs: 60,
            max_message_age_secs: 300,
            verified_score_threshold: 25.0,
            validator_score_threshold: 75.0,
            verified_min_contributions: 3,
            validator_min_contributions: 20,
            ban_score_threshold: -20.0,
            ban_duration_secs: 3600,
            invalid_message_penalty: 10.0,
            slashing_penalty: 50.0,
            valid_contribution_reward: 5.0,
            gossip_quarantine_threshold: -10.0,
            gossip_graylist_threshold: -50.0,
        }
    }
}

impl SecurityConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.max_connections_per_subnet == 0 {
            return Err(ConfigError::Validation(
                "security.max_connections_per_subnet must be > 0".into(),
            ));
        }
        if self.max_peers_per_subnet == 0 {
            return Err(ConfigError::Validation(
                "security.max_peers_per_subnet must be > 0".into(),
            ));
        }
        if !self.max_subnet_weight.is_finite() || self.max_subnet_weight <= 0.0 {
            return Err(ConfigError::Validation(
                "security.max_subnet_weight must be finite and > 0".into(),
            ));
        }
        if self.max_total_connections == 0 {
            return Err(ConfigError::Validation(
                "security.max_total_connections must be > 0".into(),
            ));
        }
        if self.max_control_message_bytes == 0
            || self.max_control_message_bytes > MAX_GOSSIP_CONTROL_BYTES
        {
            return Err(ConfigError::Validation(format!(
                "security.max_control_message_bytes must be in 1..={MAX_GOSSIP_CONTROL_BYTES} (< 1 MiB)"
            )));
        }
        if !(self.gossip_graylist_threshold <= self.gossip_quarantine_threshold
            && self.gossip_quarantine_threshold <= 0.0)
        {
            return Err(ConfigError::Validation(
                "gossip thresholds must satisfy graylist <= quarantine <= 0".into(),
            ));
        }
        if !(self.ban_score_threshold < self.verified_score_threshold
            && self.verified_score_threshold <= self.validator_score_threshold)
        {
            return Err(ConfigError::Validation(
                "reputation thresholds must satisfy ban < verified <= validator".into(),
            ));
        }
        Ok(())
    }

    pub fn ban_duration(&self) -> Duration {
        Duration::from_secs(self.ban_duration_secs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_roundtrips_toml() {
        let cfg = NodeConfig::with_port(4123);
        cfg.validate().expect("default config must be valid");
        let serialized = cfg.to_toml_string().expect("serialize toml");
        let parsed: NodeConfig = toml::from_str(&serialized).expect("deserialize toml");
        parsed.validate().expect("parsed config must be valid");
        assert_eq!(parsed.listen_addrs, cfg.listen_addrs);
        assert_eq!(
            parsed.security.max_peers_per_subnet,
            cfg.security.max_peers_per_subnet
        );
    }

    #[test]
    fn rejects_invalid_thresholds_and_bandwidth() {
        let mut cfg = NodeConfig::default();
        cfg.bandwidth.max_upload_mbps = -1.0;
        assert!(cfg.validate().is_err());

        let mut cfg = NodeConfig::default();
        cfg.security.verified_score_threshold = 90.0;
        cfg.security.validator_score_threshold = 50.0;
        assert!(cfg.validate().is_err());
    }
}
