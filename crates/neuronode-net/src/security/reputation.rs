//! Tiered peer reputation state machine (`Probationary -> Verified -> Validator -> Banned`).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use libp2p::PeerId;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::SecurityConfig;

/// Trust tier assigned to each peer in the swarm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PeerTier {
    /// Temporarily banned due to slashing or excessive abuse.
    Banned = 0,
    /// Newly seen peer with restricted privileges.
    Probationary = 1,
    /// Peer with sustained valid contributions; permitted to announce tensors and join epoch sync.
    Verified = 2,
    /// High-trust peer permitted to relay slashing reports and receive higher transfer concurrency.
    Validator = 3,
}

impl PeerTier {
    /// Maximum concurrent tensor requests honored for a peer in this tier.
    pub fn max_concurrent_tensor_requests(self) -> usize {
        match self {
            Self::Banned => 0,
            Self::Probationary => 1,
            Self::Verified => 4,
            Self::Validator => 8,
        }
    }

    /// Whether the peer is allowed to participate in `EpochSync` coordination messages.
    pub fn can_sync_epoch(self) -> bool {
        !matches!(self, Self::Banned)
    }

    /// Whether the peer is allowed to announce pseudo-gradient tensors on the control plane.
    pub fn can_announce_tensor(self) -> bool {
        matches!(self, Self::Probationary | Self::Verified | Self::Validator)
    }

    /// Whether the peer's slashing reports should be propagated across the gossip mesh.
    pub fn can_relay_slashing(self) -> bool {
        matches!(self, Self::Verified | Self::Validator)
    }
}

/// Errors produced when validating or forcing reputation transitions.
#[derive(Debug, Error)]
pub enum ReputationError {
    #[error("peer {peer} is banned until {:?}: {reason}", banned_until)]
    PeerBanned {
        peer: PeerId,
        banned_until: Option<Instant>,
        reason: String,
    },
}

/// Per-peer reputation state tracked by [`ReputationManager`].
#[derive(Debug, Clone)]
pub struct PeerRecord {
    pub tier: PeerTier,
    pub score: f64,
    pub valid_contributions: u64,
    pub invalid_events: u64,
    pub slashing_events: u64,
    pub last_seen: Instant,
    pub banned_until: Option<Instant>,
    pub ban_reason: Option<String>,
}

/// Serializable point-in-time snapshot of a peer's reputation state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReputationSnapshot {
    pub peer_id: String,
    pub tier: PeerTier,
    pub score: f64,
    pub valid_contributions: u64,
    pub invalid_events: u64,
    pub slashing_events: u64,
    pub ban_reason: Option<String>,
}

/// State machine managing peer trust tiers, scoring, penalties, and temporary bans.
#[derive(Debug)]
pub struct ReputationManager {
    verified_threshold: f64,
    validator_threshold: f64,
    verified_min_contributions: u64,
    validator_min_contributions: u64,
    ban_threshold: f64,
    ban_duration: Duration,
    invalid_message_penalty: f64,
    slashing_penalty: f64,
    valid_contribution_reward: f64,
    peers: HashMap<PeerId, PeerRecord>,
}

impl ReputationManager {
    pub fn new(config: &SecurityConfig) -> Self {
        Self {
            verified_threshold: config.verified_score_threshold,
            validator_threshold: config.validator_score_threshold,
            verified_min_contributions: config.verified_min_contributions,
            validator_min_contributions: config.validator_min_contributions,
            ban_threshold: config.ban_score_threshold,
            ban_duration: config.ban_duration(),
            invalid_message_penalty: config.invalid_message_penalty,
            slashing_penalty: config.slashing_penalty,
            valid_contribution_reward: config.valid_contribution_reward,
            peers: HashMap::new(),
        }
    }

    fn ensure_entry(&mut self, peer_id: PeerId, now: Instant) -> &mut PeerRecord {
        self.peers.entry(peer_id).or_insert_with(|| PeerRecord {
            tier: PeerTier::Probationary,
            score: 0.0,
            valid_contributions: 0,
            invalid_events: 0,
            slashing_events: 0,
            last_seen: now,
            banned_until: None,
            ban_reason: None,
        })
    }

    /// Expires a peer's ban if `now >= banned_until`, returning it to `Probationary`.
    fn maybe_expire_ban(record: &mut PeerRecord, now: Instant) {
        if record.tier == PeerTier::Banned
            && let Some(until) = record.banned_until
            && now >= until
        {
            record.tier = PeerTier::Probationary;
            record.score = 0.0;
            record.banned_until = None;
            record.ban_reason = None;
        }
    }

    /// Recomputes tier based on score and contribution count (hysteresis prevents flapping).
    fn recompute_tier(&self, record: &mut PeerRecord, now: Instant, reason: &str) -> PeerTier {
        if record.score <= self.ban_threshold {
            record.tier = PeerTier::Banned;
            record.banned_until = Some(now + self.ban_duration);
            record.ban_reason = Some(reason.to_string());
            return record.tier;
        }

        if record.tier == PeerTier::Banned {
            return PeerTier::Banned;
        }

        let new_tier = if record.score >= self.validator_threshold
            && record.valid_contributions >= self.validator_min_contributions
        {
            PeerTier::Validator
        } else if record.score >= self.verified_threshold
            && record.valid_contributions >= self.verified_min_contributions
        {
            PeerTier::Verified
        } else {
            PeerTier::Probationary
        };

        record.tier = new_tier;
        record.tier
    }

    /// Returns the peer's current tier at `now` (defaults to `Probationary` for unknown peers).
    pub fn tier_of_at(&mut self, peer_id: &PeerId, now: Instant) -> PeerTier {
        if let Some(record) = self.peers.get_mut(peer_id) {
            Self::maybe_expire_ban(record, now);
            record.tier
        } else {
            PeerTier::Probationary
        }
    }

    /// Returns the peer's current tier using `Instant::now()`.
    pub fn tier_of(&mut self, peer_id: &PeerId) -> PeerTier {
        self.tier_of_at(peer_id, Instant::now())
    }

    /// Returns `true` if `peer_id` is currently banned.
    pub fn is_banned_at(&mut self, peer_id: &PeerId, now: Instant) -> bool {
        self.tier_of_at(peer_id, now) == PeerTier::Banned
    }

    /// Returns `true` if `peer_id` is currently banned using `Instant::now()`.
    pub fn is_banned(&mut self, peer_id: &PeerId) -> bool {
        self.is_banned_at(peer_id, Instant::now())
    }

    /// Records a heartbeat or benign interaction without granting contribution credit.
    pub fn record_seen(&mut self, peer_id: PeerId) {
        let now = Instant::now();
        let record = self.ensure_entry(peer_id, now);
        Self::maybe_expire_ban(record, now);
        record.last_seen = now;
    }

    /// Rewards a peer for a verified contribution (valid tensor chunk/manifest or epoch ack).
    pub fn record_valid_contribution(&mut self, peer_id: PeerId) -> PeerTier {
        self.record_valid_contribution_at(peer_id, Instant::now())
    }

    pub fn record_valid_contribution_at(&mut self, peer_id: PeerId, now: Instant) -> PeerTier {
        let reward = self.valid_contribution_reward;
        let record = self.ensure_entry(peer_id, now);
        Self::maybe_expire_ban(record, now);
        record.last_seen = now;
        if record.tier == PeerTier::Banned {
            return PeerTier::Banned;
        }
        record.valid_contributions += 1;
        record.score = (record.score + reward).min(200.0);
        let mut updated = record.clone();
        let tier = self.recompute_tier(&mut updated, now, "");
        self.peers.insert(peer_id, updated);
        tier
    }

    /// Penalizes a peer for a malformed control message, stale timestamp, or corrupt tensor chunk.
    pub fn record_invalid_event(&mut self, peer_id: PeerId, reason: &str) -> PeerTier {
        self.record_invalid_event_at(peer_id, reason, Instant::now())
    }

    pub fn record_invalid_event_at(
        &mut self,
        peer_id: PeerId,
        reason: &str,
        now: Instant,
    ) -> PeerTier {
        let penalty = self.invalid_message_penalty;
        let record = self.ensure_entry(peer_id, now);
        Self::maybe_expire_ban(record, now);
        record.last_seen = now;
        record.invalid_events += 1;
        record.score -= penalty;
        let mut updated = record.clone();
        let tier = self.recompute_tier(&mut updated, now, reason);
        self.peers.insert(peer_id, updated);
        tier
    }

    /// Applies a heavy slashing penalty (e.g. verified Byzantine/equivocation evidence).
    pub fn record_slashing_offense(&mut self, peer_id: PeerId, reason: &str) -> PeerTier {
        self.record_slashing_offense_at(peer_id, reason, Instant::now())
    }

    pub fn record_slashing_offense_at(
        &mut self,
        peer_id: PeerId,
        reason: &str,
        now: Instant,
    ) -> PeerTier {
        let penalty = self.slashing_penalty;
        let record = self.ensure_entry(peer_id, now);
        Self::maybe_expire_ban(record, now);
        record.last_seen = now;
        record.slashing_events += 1;
        record.score -= penalty;
        let mut updated = record.clone();
        let tier = self.recompute_tier(&mut updated, now, reason);
        self.peers.insert(peer_id, updated);
        tier
    }

    /// Explicitly bans a peer for `self.ban_duration` (or a custom override).
    pub fn ban_peer(
        &mut self,
        peer_id: PeerId,
        reason: impl Into<String>,
        duration: Option<Duration>,
    ) {
        let now = Instant::now();
        let dur = duration.unwrap_or(self.ban_duration);
        let ban_threshold = self.ban_threshold;
        let record = self.ensure_entry(peer_id, now);
        record.tier = PeerTier::Banned;
        record.banned_until = Some(now + dur);
        record.ban_reason = Some(reason.into());
        record.score = record.score.min(ban_threshold);
    }

    /// Returns a read-only view of a peer's record if known.
    pub fn get(&self, peer_id: &PeerId) -> Option<&PeerRecord> {
        self.peers.get(peer_id)
    }

    /// Returns snapshots of all tracked peers.
    pub fn snapshots(&self) -> Vec<ReputationSnapshot> {
        self.peers
            .iter()
            .map(|(peer_id, rec)| ReputationSnapshot {
                peer_id: peer_id.to_string(),
                tier: rec.tier,
                score: rec.score,
                valid_contributions: rec.valid_contributions,
                invalid_events: rec.invalid_events,
                slashing_events: rec.slashing_events,
                ban_reason: rec.ban_reason.clone(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> SecurityConfig {
        SecurityConfig {
            verified_score_threshold: 10.0,
            validator_score_threshold: 25.0,
            verified_min_contributions: 2,
            validator_min_contributions: 5,
            ban_score_threshold: -15.0,
            ban_duration_secs: 60,
            invalid_message_penalty: 10.0,
            slashing_penalty: 30.0,
            valid_contribution_reward: 5.0,
            ..SecurityConfig::default()
        }
    }

    #[test]
    fn promotes_demotes_bans_and_expires() {
        let mut mgr = ReputationManager::new(&test_config());
        let peer = PeerId::random();
        let t0 = Instant::now();

        assert_eq!(mgr.tier_of_at(&peer, t0), PeerTier::Probationary);

        // 1 contribution (+5) -> still Probationary
        assert_eq!(
            mgr.record_valid_contribution_at(peer, t0),
            PeerTier::Probationary
        );
        // 2 contributions (+10) -> Verified
        assert_eq!(
            mgr.record_valid_contribution_at(peer, t0),
            PeerTier::Verified
        );
        // 5 contributions (+25) -> Validator
        for _ in 0..3 {
            mgr.record_valid_contribution_at(peer, t0);
        }
        assert_eq!(mgr.tier_of_at(&peer, t0), PeerTier::Validator);
        assert!(mgr.tier_of_at(&peer, t0).can_relay_slashing());

        // One invalid event (-10 -> score 15) -> demotes to Verified
        assert_eq!(
            mgr.record_invalid_event_at(peer, "bad chunk", t0),
            PeerTier::Verified
        );

        // Slashing offense (-30 -> score -15) -> Banned
        assert_eq!(
            mgr.record_slashing_offense_at(peer, "equivocation", t0),
            PeerTier::Banned
        );
        assert!(mgr.is_banned_at(&peer, t0 + Duration::from_secs(30)));

        // After ban duration expires, peer returns to Probationary with reset score.
        let after = t0 + Duration::from_secs(61);
        assert_eq!(mgr.tier_of_at(&peer, after), PeerTier::Probationary);
        assert!(!mgr.is_banned_at(&peer, after));
        assert_eq!(mgr.get(&peer).unwrap().score, 0.0);
    }
}
