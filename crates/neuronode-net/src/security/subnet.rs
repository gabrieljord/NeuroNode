//! IPv4 `/16` and IPv6 `/32` subnet connection cap and peer-weight tracker.
//!
//! Inspired by Tor's `/16` family/subnet defenses, this tracker prevents a single
//! autonomous system or residential ISP block from dominating connection slots or
//! inflating aggregate voting/selection weight by spinning up many Ed25519 identities.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use libp2p::multiaddr::Protocol;
use libp2p::swarm::ConnectionId;
use libp2p::{Multiaddr, PeerId};

use crate::config::SecurityConfig;

/// Canonical network prefix used for Sybil capping (`IPv4 /16` or `IPv6 /32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubnetPrefix {
    /// IPv4 `/16` prefix (`a.b.0.0/16`).
    V4(u8, u8),
    /// IPv6 `/32` prefix (`xxxx:yyyy::/32`).
    V6(u16, u16),
}

impl SubnetPrefix {
    /// Maps an IP address to its canonical prefix.
    ///
    /// IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`) are normalized to IPv4 `/16`
    /// so attackers cannot bypass IPv4 subnet caps via dual-stack notation.
    pub fn from_ip(ip: IpAddr) -> Self {
        match ip {
            IpAddr::V4(v4) => Self::from_ipv4(v4),
            IpAddr::V6(v6) => {
                if let Some(mapped) = v6.to_ipv4_mapped() {
                    Self::from_ipv4(mapped)
                } else {
                    Self::from_ipv6(v6)
                }
            }
        }
    }

    fn from_ipv4(v4: Ipv4Addr) -> Self {
        let octets = v4.octets();
        Self::V4(octets[0], octets[1])
    }

    fn from_ipv6(v6: Ipv6Addr) -> Self {
        let segments = v6.segments();
        Self::V6(segments[0], segments[1])
    }
}

impl fmt::Display for SubnetPrefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::V4(a, b) => write!(f, "{a}.{b}.0.0/16"),
            Self::V6(s0, s1) => write!(f, "{s0:x}:{s1:x}::/32"),
        }
    }
}

/// Extracts the direct remote IP address from a multiaddr.
///
/// Returns `None` for circuit-relayed (`/p2p-circuit`) addresses because the IP in
/// such a multiaddr belongs to the relay server, not the tunneled peer.
pub fn extract_direct_ip(addr: &Multiaddr) -> Option<IpAddr> {
    let mut found_ip = None;
    for proto in addr.iter() {
        match proto {
            Protocol::P2pCircuit => return None,
            Protocol::Ip4(ip) => found_ip = Some(IpAddr::V4(ip)),
            Protocol::Ip6(ip) => found_ip = Some(IpAddr::V6(ip)),
            _ => {}
        }
    }
    found_ip
}

/// Reason a connection was rejected by [`SubnetTracker`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SubnetDenial {
    #[error("global connection limit reached ({limit})")]
    TotalConnectionLimit { limit: usize },
    #[error("subnet {subnet} connection limit reached ({limit})")]
    SubnetConnectionLimit { subnet: SubnetPrefix, limit: usize },
    #[error("subnet {subnet} distinct peer limit reached ({limit})")]
    SubnetPeerLimit { subnet: SubnetPrefix, limit: usize },
}

#[derive(Debug, Default)]
struct SubnetState {
    connections: usize,
    peer_connections: HashMap<PeerId, usize>,
}

/// Tracks active connections and peer counts per IPv4 `/16` and IPv6 `/32` subnet.
#[derive(Debug)]
pub struct SubnetTracker {
    max_connections_per_subnet: usize,
    max_peers_per_subnet: usize,
    max_subnet_weight: f64,
    max_total_connections: usize,
    allow_loopback_bypass: bool,
    exempt_ips: HashSet<IpAddr>,
    total_connections: usize,
    subnets: HashMap<SubnetPrefix, SubnetState>,
    conn_index: HashMap<ConnectionId, (PeerId, Option<SubnetPrefix>)>,
    /// Tracks distinct subnets each peer is connected from so peer weight uses the worst-case subnet.
    peer_subnets: HashMap<PeerId, HashMap<SubnetPrefix, usize>>,
}

impl SubnetTracker {
    pub fn new(config: &SecurityConfig) -> Self {
        Self {
            max_connections_per_subnet: config.max_connections_per_subnet,
            max_peers_per_subnet: config.max_peers_per_subnet,
            max_subnet_weight: config.max_subnet_weight,
            max_total_connections: config.max_total_connections,
            allow_loopback_bypass: config.allow_loopback_subnet_bypass,
            exempt_ips: config.subnet_exempt_ips.iter().copied().collect(),
            total_connections: 0,
            subnets: HashMap::new(),
            conn_index: HashMap::new(),
            peer_subnets: HashMap::new(),
        }
    }

    fn is_exempt(&self, ip: IpAddr) -> bool {
        let normalized = match ip {
            IpAddr::V6(v6) => v6.to_ipv4_mapped().map(IpAddr::V4).unwrap_or(ip),
            other => other,
        };
        (self.allow_loopback_bypass && normalized.is_loopback())
            || self.exempt_ips.contains(&ip)
            || self.exempt_ips.contains(&normalized)
    }

    /// Checks whether a connection from `peer_id` at `ip` would be allowed without mutating state.
    pub fn check_allowed(&self, peer_id: PeerId, ip: Option<IpAddr>) -> Result<(), SubnetDenial> {
        if self.total_connections >= self.max_total_connections {
            return Err(SubnetDenial::TotalConnectionLimit {
                limit: self.max_total_connections,
            });
        }

        let Some(ip) = ip else {
            return Ok(());
        };
        if self.is_exempt(ip) {
            return Ok(());
        }

        let subnet = SubnetPrefix::from_ip(ip);
        if let Some(state) = self.subnets.get(&subnet) {
            if state.connections >= self.max_connections_per_subnet {
                return Err(SubnetDenial::SubnetConnectionLimit {
                    subnet,
                    limit: self.max_connections_per_subnet,
                });
            }
            if !state.peer_connections.contains_key(&peer_id)
                && state.peer_connections.len() >= self.max_peers_per_subnet
            {
                return Err(SubnetDenial::SubnetPeerLimit {
                    subnet,
                    limit: self.max_peers_per_subnet,
                });
            }
        }
        Ok(())
    }

    /// Registers an established connection and enforces global + per-subnet caps.
    ///
    /// Returns `Ok(Some(subnet))` for direct non-exempt connections, `Ok(None)` for relayed
    /// or exempt connections, or `Err(SubnetDenial)` if the connection violates a cap.
    pub fn register_connection(
        &mut self,
        conn_id: ConnectionId,
        peer_id: PeerId,
        ip: Option<IpAddr>,
    ) -> Result<Option<SubnetPrefix>, SubnetDenial> {
        if self.conn_index.contains_key(&conn_id) {
            return Ok(self.conn_index[&conn_id].1);
        }

        self.check_allowed(peer_id, ip)?;

        let tracked_subnet = ip
            .filter(|addr| !self.is_exempt(*addr))
            .map(SubnetPrefix::from_ip);

        self.total_connections += 1;
        if let Some(subnet) = tracked_subnet {
            let state = self.subnets.entry(subnet).or_default();
            state.connections += 1;
            *state.peer_connections.entry(peer_id).or_insert(0) += 1;
            *self
                .peer_subnets
                .entry(peer_id)
                .or_default()
                .entry(subnet)
                .or_insert(0) += 1;
        }
        self.conn_index.insert(conn_id, (peer_id, tracked_subnet));
        Ok(tracked_subnet)
    }

    /// Removes a closed connection from the tracker. Safe to call if the connection was rejected.
    pub fn unregister_connection(&mut self, conn_id: ConnectionId) {
        let Some((peer_id, tracked_subnet)) = self.conn_index.remove(&conn_id) else {
            return;
        };

        self.total_connections = self.total_connections.saturating_sub(1);

        if let Some(subnet) = tracked_subnet {
            if let Some(state) = self.subnets.get_mut(&subnet) {
                state.connections = state.connections.saturating_sub(1);
                if let Some(count) = state.peer_connections.get_mut(&peer_id) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        state.peer_connections.remove(&peer_id);
                    }
                }
                if state.connections == 0 && state.peer_connections.is_empty() {
                    self.subnets.remove(&subnet);
                }
            }

            if let Some(map) = self.peer_subnets.get_mut(&peer_id) {
                if let Some(count) = map.get_mut(&subnet) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        map.remove(&subnet);
                    }
                }
                if map.is_empty() {
                    self.peer_subnets.remove(&peer_id);
                }
            }
        }
    }

    /// Computes a peer's Sybil-adjusted weight in `(0.0, 1.0]`.
    ///
    /// When a subnet hosts `k` distinct peers, each peer receives at most
    /// `min(1.0, max_subnet_weight / k)`. If a peer spans multiple tracked subnets,
    /// its most crowded subnet governs its weight.
    pub fn peer_weight(&self, peer_id: &PeerId) -> f64 {
        let Some(subnets) = self.peer_subnets.get(peer_id) else {
            return 1.0;
        };
        let mut min_weight: f64 = 1.0;
        for subnet in subnets.keys() {
            if let Some(state) = self.subnets.get(subnet) {
                let peer_count = state.peer_connections.len().max(1) as f64;
                let w = (self.max_subnet_weight / peer_count).min(1.0);
                if w < min_weight {
                    min_weight = w;
                }
            }
        }
        min_weight
    }

    /// Returns the number of active connections from `subnet`.
    pub fn subnet_connection_count(&self, subnet: SubnetPrefix) -> usize {
        self.subnets.get(&subnet).map_or(0, |s| s.connections)
    }

    /// Returns the number of distinct peers currently connected from `subnet`.
    pub fn subnet_peer_count(&self, subnet: SubnetPrefix) -> usize {
        self.subnets
            .get(&subnet)
            .map_or(0, |s| s.peer_connections.len())
    }

    /// Returns total active connections tracked across all subnets.
    pub fn total_connections(&self) -> usize {
        self.total_connections
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> SecurityConfig {
        SecurityConfig {
            max_connections_per_subnet: 3,
            max_peers_per_subnet: 2,
            max_subnet_weight: 1.0,
            max_total_connections: 10,
            allow_loopback_subnet_bypass: false,
            ..SecurityConfig::default()
        }
    }

    #[test]
    fn enforces_ipv4_slash_16_and_ipv4_mapped_ipv6_caps() {
        let mut tracker = SubnetTracker::new(&test_config());
        let p1 = PeerId::random();
        let p2 = PeerId::random();
        let p3 = PeerId::random();

        let ip_v4 = IpAddr::V4(Ipv4Addr::new(198, 51, 10, 1));
        let ip_mapped = IpAddr::V6("::ffff:198.51.99.42".parse().unwrap());
        assert_eq!(
            SubnetPrefix::from_ip(ip_v4),
            SubnetPrefix::from_ip(ip_mapped)
        );

        let c1 = ConnectionId::new_unchecked(1);
        let c2 = ConnectionId::new_unchecked(2);
        let c3 = ConnectionId::new_unchecked(3);
        let c4 = ConnectionId::new_unchecked(4);

        assert!(tracker.register_connection(c1, p1, Some(ip_v4)).is_ok());
        assert!(tracker.register_connection(c2, p2, Some(ip_mapped)).is_ok());
        // Third distinct peer in same /16 rejected.
        assert!(matches!(
            tracker.register_connection(c3, p3, Some(ip_v4)),
            Err(SubnetDenial::SubnetPeerLimit { .. })
        ));
        // Each of the 2 peers shares max_subnet_weight=1.0 => 0.5 each.
        assert!((tracker.peer_weight(&p1) - 0.5).abs() < 1e-9);
        assert!((tracker.peer_weight(&p2) - 0.5).abs() < 1e-9);

        // Second connection from existing peer p1 succeeds (3 <= max_connections_per_subnet).
        assert!(tracker.register_connection(c3, p1, Some(ip_v4)).is_ok());
        // Fourth connection in subnet rejected.
        assert!(matches!(
            tracker.register_connection(c4, p2, Some(ip_v4)),
            Err(SubnetDenial::SubnetConnectionLimit { .. })
        ));

        // Unregistering frees the peer slot once all of p2's connections close.
        tracker.unregister_connection(c2);
        assert_eq!(tracker.subnet_peer_count(SubnetPrefix::from_ip(ip_v4)), 1);
        assert!((tracker.peer_weight(&p1) - 1.0).abs() < 1e-9);
        assert!(tracker.register_connection(c4, p3, Some(ip_v4)).is_ok());
    }

    #[test]
    fn enforces_ipv6_slash_32_caps() {
        let mut tracker = SubnetTracker::new(&test_config());
        let p1 = PeerId::random();
        let p2 = PeerId::random();
        let p3 = PeerId::random();

        let ip1: IpAddr = "2001:db8:1111::1".parse().unwrap();
        let ip2: IpAddr = "2001:db8:2222::9".parse().unwrap();
        let ip3: IpAddr = "2001:db9::1".parse().unwrap();

        assert_eq!(SubnetPrefix::from_ip(ip1), SubnetPrefix::from_ip(ip2));
        assert_ne!(SubnetPrefix::from_ip(ip1), SubnetPrefix::from_ip(ip3));

        tracker
            .register_connection(ConnectionId::new_unchecked(1), p1, Some(ip1))
            .unwrap();
        tracker
            .register_connection(ConnectionId::new_unchecked(2), p2, Some(ip2))
            .unwrap();
        assert!(
            tracker
                .register_connection(ConnectionId::new_unchecked(3), p3, Some(ip2))
                .is_err()
        );
        // Different /32 is permitted.
        assert!(
            tracker
                .register_connection(ConnectionId::new_unchecked(4), p3, Some(ip3))
                .is_ok()
        );
    }

    #[test]
    fn ignores_relayed_multiaddrs_and_respects_loopback_bypass() {
        let relayed: Multiaddr = "/ip4/203.0.113.1/tcp/4001/p2p/12D3KooWDpJ7As7BWAwRMfu1VU2WCqNjvq387JEYKDBj4kx6nXTN/p2p-circuit/p2p/12D3KooWDpJ7As7BWAwRMfu1VU2WCqNjvq387JEYKDBj4kx6nXTN"
            .parse()
            .unwrap();
        assert_eq!(extract_direct_ip(&relayed), None);

        let direct: Multiaddr = "/ip4/203.0.113.1/udp/4001/quic-v1".parse().unwrap();
        assert_eq!(
            extract_direct_ip(&direct),
            Some(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 1)))
        );

        let mut cfg = test_config();
        cfg.allow_loopback_subnet_bypass = true;
        cfg.max_peers_per_subnet = 1;
        let mut tracker = SubnetTracker::new(&cfg);
        let lo = Some(IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert!(
            tracker
                .register_connection(ConnectionId::new_unchecked(1), PeerId::random(), lo)
                .unwrap()
                .is_none()
        );
        assert!(
            tracker
                .register_connection(ConnectionId::new_unchecked(2), PeerId::random(), lo)
                .unwrap()
                .is_none()
        );
    }
}
