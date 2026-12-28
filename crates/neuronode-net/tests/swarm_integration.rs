//! End-to-end integration tests exercising two+ real `neuronode-net` swarms.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use libp2p::identity::Keypair;
use libp2p::multiaddr::Protocol;
use libp2p::{Multiaddr, PeerId};
use neuronode_net::{
    BandwidthConfig, ControlEvent, EpochPhase, EpochSync, InMemoryTensorStore, MockWorkerBridge,
    NodeConfig, PeerTier, ReceivedTensor, RunningNode, SecurityConfig, TensorAggregator,
    TensorAnnounce, TensorPayload, WorkerBridgeError, spawn_node,
};

struct CountingAggregator {
    calls: AtomicUsize,
}

#[async_trait]
impl TensorAggregator for CountingAggregator {
    async fn submit_tensor(
        &self,
        _from: PeerId,
        _tensor: &ReceivedTensor,
    ) -> Result<(), WorkerBridgeError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

fn local_node_config(network_id: &str, security: SecurityConfig) -> NodeConfig {
    let mut cfg = NodeConfig::with_port(0);
    cfg.listen_addrs = vec![
        "/ip4/127.0.0.1/udp/0/quic-v1".parse().unwrap(),
        "/ip4/127.0.0.1/tcp/0".parse().unwrap(),
    ];
    cfg.network_id = network_id.to_string();
    cfg.heartbeat_interval_secs = 60;
    cfg.kad_bootstrap_interval_secs = 0;
    cfg.bandwidth = BandwidthConfig::unlimited();
    cfg.security = security;
    cfg
}

async fn wait_for_listen_addr(node: &RunningNode) -> Multiaddr {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let addrs = node.handle.listen_addrs().await.unwrap();
            if let Some(addr) = addrs
                .into_iter()
                .find(|a| a.iter().any(|p| matches!(p, Protocol::QuicV1)))
            {
                return addr.with(Protocol::P2p(node.handle.local_peer_id()));
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("timed out waiting for listen address")
}

async fn wait_for_peer_connected(node: &RunningNode, expected: PeerId) {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if node
                .handle
                .connected_peers()
                .await
                .unwrap()
                .contains(&expected)
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .expect("timed out waiting for peer connection");
}

#[tokio::test]
async fn control_gossip_and_chunked_tensor_transfer_end_to_end() {
    let sec = SecurityConfig {
        allow_loopback_subnet_bypass: true,
        verified_score_threshold: 10.0,
        verified_min_contributions: 2,
        valid_contribution_reward: 5.0,
        ..SecurityConfig::default()
    };

    let mut cfg_a = local_node_config("integration-test", sec.clone());
    cfg_a.tensor_chunk_size_bytes = 1024;
    let store_a = Arc::new(InMemoryTensorStore::new());
    let worker_a = Arc::new(MockWorkerBridge::new());
    let node_a = spawn_node(
        Keypair::generate_ed25519(),
        cfg_a,
        worker_a.clone(),
        store_a.clone(),
    )
    .unwrap();

    let addr_a = wait_for_listen_addr(&node_a).await;

    let mut cfg_b = local_node_config("integration-test", sec);
    cfg_b.tensor_chunk_size_bytes = 1024;
    let agg_b = Arc::new(CountingAggregator {
        calls: AtomicUsize::new(0),
    });
    let worker_b = Arc::new(MockWorkerBridge::with_aggregator(agg_b.clone()));
    let store_b = Arc::new(InMemoryTensorStore::new());
    let node_b = spawn_node(
        Keypair::generate_ed25519(),
        cfg_b,
        worker_b.clone(),
        store_b.clone(),
    )
    .unwrap();

    let peer_a = node_a.handle.local_peer_id();
    let peer_b = node_b.handle.local_peer_id();

    node_b.handle.dial(addr_a).await.unwrap();
    wait_for_peer_connected(&node_a, peer_b).await;
    wait_for_peer_connected(&node_b, peer_a).await;

    // Allow GossipSub mesh subscription exchange to complete.
    tokio::time::sleep(Duration::from_millis(600)).await;

    // Publish EpochSync from A -> B.
    let sync = EpochSync {
        epoch: 1,
        step: 500,
        phase: EpochPhase::PseudoGradientExchange as i32,
        expected_participants: 2,
        state_digest: vec![0xAB; 32],
    };
    node_a
        .handle
        .publish_epoch_sync(sync.clone())
        .await
        .unwrap();

    // Store a multi-chunk pseudo-gradient tensor on A and announce it over GossipSub.
    let raw_tensor: Vec<u8> = (0..5500).map(|i| (i % 253) as u8).collect();
    let manifest = store_a
        .put_bytes(&raw_tensor, 1, 500, "layers.0.q_proj", "bf16", 1024)
        .await
        .unwrap();
    assert_eq!(manifest.chunk_count, 6);

    node_a
        .handle
        .announce_tensor(TensorAnnounce {
            tensor_id: manifest.tensor_id.0.to_vec(),
            epoch: manifest.epoch,
            step: manifest.step,
            layer_name: manifest.layer_name.clone(),
            dtype: manifest.dtype.clone(),
            total_size: manifest.total_size,
            chunk_size: manifest.chunk_size,
            chunk_count: manifest.chunk_count,
            origin_multiaddrs: Vec::new(),
        })
        .await
        .unwrap();

    // Wait for B to receive both control-plane messages via MockWorkerBridge.
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let events = worker_b.control_events().await;
            let got_sync = events.iter().any(|(from, ev)| {
                *from == peer_a && matches!(ev, ControlEvent::EpochSync(s) if s == &sync)
            });
            let got_ann = events.iter().any(|(from, ev)| {
                *from == peer_a
                    && matches!(ev, ControlEvent::TensorAnnounce(a) if a.tensor_id == manifest.tensor_id.0)
            });
            if got_sync && got_ann {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("timed out waiting for control-plane gossip messages");

    // Fetch tensor chunk-by-chunk from A -> B with BLAKE3 verification.
    let fetched = node_b
        .handle
        .fetch_tensor(peer_a, manifest.tensor_id)
        .await
        .expect("fetch_tensor should succeed");
    assert_eq!(fetched.tensor_id, manifest.tensor_id);
    assert!(store_b.contains(manifest.tensor_id).await);

    let received = worker_b.received_tensors().await;
    assert_eq!(received.len(), 1);
    let (sender, tensor) = &received[0];
    assert_eq!(*sender, peer_a);
    assert_eq!(tensor.manifest.tensor_id, manifest.tensor_id);
    match &tensor.payload {
        TensorPayload::Bytes(b) => assert_eq!(b, &raw_tensor),
        TensorPayload::SharedMemory { .. } => panic!("expected in-memory bytes payload"),
    }
    assert_eq!(agg_b.calls.load(Ordering::SeqCst), 1);

    // Fetch a second tensor to verify reputation promotion (Probationary -> Verified).
    let raw_tensor_2 = vec![0x42u8; 2048];
    let manifest_2 = store_a
        .put_bytes(&raw_tensor_2, 1, 501, "layers.0.k_proj", "bf16", 1024)
        .await
        .unwrap();
    node_b
        .handle
        .fetch_tensor(peer_a, manifest_2.tensor_id)
        .await
        .expect("second fetch_tensor should succeed");

    let rep = node_b
        .handle
        .peer_reputation(peer_a)
        .await
        .unwrap()
        .expect("peer A reputation should exist");
    assert_eq!(rep.tier, PeerTier::Verified);
    assert_eq!(rep.valid_contributions, 2);

    // Upload/download bandwidth counters must be non-zero.
    let (up_a, _) = node_a.handle.bandwidth_stats().await.unwrap();
    let (_, down_b) = node_b.handle.bandwidth_stats().await.unwrap();
    assert!(up_a >= raw_tensor.len() as u64 + raw_tensor_2.len() as u64);
    assert!(down_b >= raw_tensor.len() as u64 + raw_tensor_2.len() as u64);

    // Permanent ban via allow_block_list drops connections and blocks routing/fetches.
    node_b
        .handle
        .permanent_ban_peer(peer_a, "test permanent ban")
        .await
        .unwrap();
    assert!(node_b.handle.is_permanently_blocked(peer_a).await.unwrap());
    assert!(
        node_b
            .handle
            .fetch_tensor(peer_a, manifest.tensor_id)
            .await
            .is_err()
    );

    let _ = node_a.handle.shutdown().await;
    let _ = node_b.handle.shutdown().await;
    let _ = node_a.task.await;
    let _ = node_b.task.await;
}

#[tokio::test]
async fn subnet_cap_disconnects_excess_peers_from_same_prefix() {
    let strict_sec = SecurityConfig {
        allow_loopback_subnet_bypass: false,
        max_peers_per_subnet: 1,
        max_connections_per_subnet: 4,
        ..SecurityConfig::default()
    };

    let hub = spawn_node(
        Keypair::generate_ed25519(),
        local_node_config("subnet-test", strict_sec),
        Arc::new(MockWorkerBridge::new()),
        Arc::new(InMemoryTensorStore::new()),
    )
    .unwrap();
    let hub_addr = wait_for_listen_addr(&hub).await;

    let peer_sec = SecurityConfig {
        allow_loopback_subnet_bypass: true,
        ..SecurityConfig::default()
    };
    let p1 = spawn_node(
        Keypair::generate_ed25519(),
        local_node_config("subnet-test", peer_sec.clone()),
        Arc::new(MockWorkerBridge::new()),
        Arc::new(InMemoryTensorStore::new()),
    )
    .unwrap();
    let p2 = spawn_node(
        Keypair::generate_ed25519(),
        local_node_config("subnet-test", peer_sec),
        Arc::new(MockWorkerBridge::new()),
        Arc::new(InMemoryTensorStore::new()),
    )
    .unwrap();

    p1.handle.dial(hub_addr.clone()).await.unwrap();
    wait_for_peer_connected(&hub, p1.handle.local_peer_id()).await;

    // Second peer shares 127.0.0.0/16 on loopback and must be rejected by hub.
    p2.handle.dial(hub_addr).await.unwrap();
    tokio::time::sleep(Duration::from_millis(500)).await;

    let hub_peers = hub.handle.connected_peers().await.unwrap();
    assert_eq!(hub_peers.len(), 1);
    assert!(hub_peers.contains(&p1.handle.local_peer_id()));
    assert!(!hub_peers.contains(&p2.handle.local_peer_id()));

    let _ = hub.handle.shutdown().await;
    let _ = p1.handle.shutdown().await;
    let _ = p2.handle.shutdown().await;
    let _ = hub.task.await;
    let _ = p1.task.await;
    let _ = p2.task.await;
}
