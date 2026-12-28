//! Automated Phase 5 chaos verification suite:
//! 1. Straggler latency injection (100ms–2000ms model, testing step variance `sigma_step`).
//! 2. Byzantine poisoned-gradient injection (cosine-similarity rejection + allow_block_list auto-ban).
//! 3. Mid-step `SIGKILL` crash recovery (atomic SQLite WAL recovery + orphan `/dev/shm` cleanup).
//! 4. Zero-copy UDS handoff latency benchmark via `tracing` spans.

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use libp2p::PeerId;
use libp2p::identity::Keypair;
use libp2p::multiaddr::Protocol;
use neuronode_chaos::{StragglerInjector, bench_uds_handoff_latency};
use neuronode_guard::{
    AuditConfig, AuditingAggregator, GradientAuditor, SlashingHandler, SlashingProof, encode_f32_le,
};
use neuronode_ipc::{ShmBackend, StateStore, cleanup_orphaned_segments, is_pid_alive};
use neuronode_net::{
    BandwidthConfig, InMemoryTensorStore, MockWorkerBridge, NodeConfig, NoopAggregator,
    SecurityConfig, SwarmHandle, spawn_node,
};
use neuronode_telemetry::mean_and_sigma;
use tokio::sync::Mutex;

struct AutoBanSlashingHandler {
    handle: Arc<Mutex<Option<SwarmHandle>>>,
    proofs: Arc<Mutex<Vec<SlashingProof>>>,
    banned: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl SlashingHandler for AutoBanSlashingHandler {
    async fn on_slashing_proof(&self, proof: SlashingProof) {
        let offender: PeerId = proof.offender_peer_id.parse().expect("valid PeerId");
        self.proofs.lock().await.push(proof);
        if let Some(handle) = self.handle.lock().await.clone() {
            let banned = self.banned.clone();
            // Dispatch asynchronously so we never re-enter `SwarmRunner`'s command channel
            // while `SwarmRunner` is awaiting `on_tensor_received`.
            tokio::spawn(async move {
                let _ = handle
                    .permanent_ban_peer(offender, "Byzantine gradient rejected by cosine audit")
                    .await;
                banned.notify_one();
            });
        }
    }
}

#[tokio::test]
async fn straggler_latency_injection_tracks_step_variance_sigma() {
    let injector = StragglerInjector::new(100, 220);
    let mut step_times_ms = Vec::new();
    for step in 0..5 {
        let t0 = Instant::now();
        let injected = injector.inject(step).await;
        assert!(injected >= Duration::from_millis(100));
        assert!(injected <= Duration::from_millis(220));
        step_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let (mean, sigma) = mean_and_sigma(&step_times_ms);
    assert!(mean >= 100.0, "mean={mean}");
    assert!(sigma >= 0.0, "sigma={sigma}");
}

#[tokio::test]
async fn byzantine_poisoned_gradient_triggers_rejection_and_permanent_ban() {
    let sec = SecurityConfig {
        allow_loopback_subnet_bypass: true,
        ..SecurityConfig::default()
    };
    let make_cfg = || {
        let mut cfg = NodeConfig::with_port(0);
        cfg.listen_addrs = vec![
            "/ip4/127.0.0.1/udp/0/quic-v1".parse().unwrap(),
            "/ip4/127.0.0.1/tcp/0".parse().unwrap(),
        ];
        cfg.network_id = "chaos-byzantine".into();
        cfg.heartbeat_interval_secs = 60;
        cfg.kad_bootstrap_interval_secs = 0;
        cfg.bandwidth = BandwidthConfig::unlimited();
        cfg.security = sec.clone();
        cfg
    };

    // Node A (malicious worker) publishes a sign-flipped poisoned gradient.
    let store_a = Arc::new(InMemoryTensorStore::new());
    let node_a = spawn_node(
        Keypair::generate_ed25519(),
        make_cfg(),
        Arc::new(MockWorkerBridge::new()),
        store_a.clone(),
    )
    .unwrap();
    let peer_a = node_a.handle.local_peer_id();

    let addr_a = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let addrs = node_a.handle.listen_addrs().await.unwrap();
            if let Some(a) = addrs
                .into_iter()
                .find(|m| m.iter().any(|p| matches!(p, Protocol::QuicV1)))
            {
                return a.with(Protocol::P2p(peer_a));
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();

    // Node B (origin aggregator) audits incoming tensors and auto-bans offenders.
    let reference = vec![1.0_f32, 0.5, -0.5, 0.75, -1.0, 0.25];
    let poisoned: Vec<f32> = reference.iter().map(|v| -v).collect();
    let manifest = store_a
        .put_bytes(&encode_f32_le(&poisoned), 1, 7, "layers.0", "fp32", 1024)
        .await
        .unwrap();

    let proofs = Arc::new(Mutex::new(Vec::new()));
    let handle_slot = Arc::new(Mutex::new(None));
    let banned_notify = Arc::new(tokio::sync::Notify::new());
    let slashing = Arc::new(AutoBanSlashingHandler {
        handle: handle_slot.clone(),
        proofs: proofs.clone(),
        banned: banned_notify.clone(),
    });
    let aggregator = Arc::new(AuditingAggregator::new(
        GradientAuditor::new(AuditConfig::default()),
        reference,
        Arc::new(NoopAggregator),
        Some(slashing),
    ));
    let worker_b = Arc::new(MockWorkerBridge::with_aggregator(aggregator));
    let node_b = spawn_node(
        Keypair::generate_ed25519(),
        make_cfg(),
        worker_b,
        Arc::new(InMemoryTensorStore::new()),
    )
    .unwrap();
    *handle_slot.lock().await = Some(node_b.handle.clone());

    node_b.handle.dial(addr_a).await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if node_b
                .handle
                .connected_peers()
                .await
                .unwrap()
                .contains(&peer_a)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();

    // Fetching delivers the wire-valid tensor to AuditingAggregator, which rejects and auto-bans peer_a.
    node_b
        .handle
        .fetch_tensor(peer_a, manifest.tensor_id)
        .await
        .unwrap();

    tokio::time::timeout(Duration::from_secs(5), banned_notify.notified())
        .await
        .expect("timed out waiting for auto-ban task");

    let recorded = proofs.lock().await;
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].offender_peer_id, peer_a.to_string());
    assert!(recorded[0].cosine_similarity < -0.99);
    drop(recorded);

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

#[test]
fn mid_step_sigkill_recovers_wal_and_cleans_orphan_shm() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("wal.sqlite");
    let shm_dir = dir.path().join("shm");
    let helper_bin = env!("CARGO_BIN_EXE_crash-worker-helper");

    let mut child = Command::new(helper_bin)
        .arg(&db_path)
        .arg(&shm_dir)
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn crash-worker-helper");

    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    reader.read_line(&mut line).expect("read READY line");
    let shm_name = line
        .trim()
        .strip_prefix("READY ")
        .expect("expected READY <shm_name>")
        .to_string();

    let child_pid = child.id();
    let backend = ShmBackend::with_dir(&shm_dir);
    assert!(
        backend.exists(&shm_name),
        "shm segment should exist pre-kill"
    );

    // Deliver real SIGKILL mid-step.
    let rc = unsafe { libc::kill(child_pid as libc::pid_t, libc::SIGKILL) };
    assert_eq!(rc, 0, "SIGKILL failed");
    let status = child.wait().expect("reap killed child");
    assert!(!status.success());

    // Reopen SQLite WAL and verify atomic recovery + orphan cleanup.
    let state = StateStore::open(&db_path).expect("reopen WAL db");
    assert_eq!(state.journal_mode().unwrap().to_lowercase(), "wal");
    assert_eq!(
        state
            .get_step_lease("chaos-job", 1, 1)
            .unwrap()
            .unwrap()
            .status,
        "committed"
    );
    assert_eq!(
        state
            .get_step_lease("chaos-job", 1, 2)
            .unwrap()
            .unwrap()
            .status,
        "active"
    );

    let recovered = state.recover_stale_leases(is_pid_alive).unwrap();
    assert_eq!(recovered.len(), 1);
    assert_eq!(recovered[0].step, 2);
    assert_eq!(recovered[0].status, "aborted");

    let reaped = cleanup_orphaned_segments(&backend, &state, is_pid_alive).unwrap();
    assert_eq!(reaped, vec![shm_name.clone()]);
    assert!(!backend.exists(&shm_name));
    assert!(state.active_shm_leases().unwrap().is_empty());
}

#[tokio::test]
async fn zero_copy_uds_handoff_latency_benchmark() {
    let dir = tempfile::tempdir().unwrap();
    let summary = bench_uds_handoff_latency(dir.path(), 64 * 1024, 30)
        .await
        .expect("benchmark failed");
    assert_eq!(summary.iterations, 30);
    assert!(summary.p50_us > 0.0);
    assert!(summary.p95_us >= summary.p50_us);
    eprintln!(
        "UDS zero-copy handoff (64 KiB, n={}): p50={:.1}us p95={:.1}us p99={:.1}us mean={:.1}us sigma={:.1}us",
        summary.iterations,
        summary.p50_us,
        summary.p95_us,
        summary.p99_us,
        summary.mean_us,
        summary.sigma_us
    );
}
