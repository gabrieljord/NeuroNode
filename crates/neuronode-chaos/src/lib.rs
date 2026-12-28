//! `neuronode-chaos` — Automated chaos engineering & UDS/SHM latency benchmark helpers.

use std::path::Path;
use std::time::{Duration, Instant};

use neuronode_ipc::paths::make_shm_name;
use neuronode_ipc::proto::{DType, TensorDescriptor};
use neuronode_ipc::shm::ShmBackend;
use neuronode_ipc::uds::{ZeroCopyMockWorker, connect_uds, serve_uds};
use neuronode_telemetry::mean_and_sigma;
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

/// Artificial straggler latency injector simulating residential WAN jitter (100ms–2000ms).
#[derive(Debug, Clone)]
pub struct StragglerInjector {
    min_delay_ms: u64,
    max_delay_ms: u64,
}

impl StragglerInjector {
    pub fn new(min_delay_ms: u64, max_delay_ms: u64) -> Self {
        let lo = min_delay_ms.min(max_delay_ms);
        let hi = min_delay_ms.max(max_delay_ms);
        Self {
            min_delay_ms: lo,
            max_delay_ms: hi,
        }
    }

    /// Deterministically computes a delay in `[min_delay_ms, max_delay_ms]` for a step index.
    pub fn delay_for_step(&self, step: u64) -> Duration {
        let span = self.max_delay_ms.saturating_sub(self.min_delay_ms);
        if span == 0 {
            return Duration::from_millis(self.min_delay_ms);
        }
        // Simple deterministic hash mix so chaos tests are reproducible.
        let hash = step.wrapping_mul(6364136223846793005).wrapping_add(1);
        Duration::from_millis(self.min_delay_ms + (hash % (span + 1)))
    }

    pub async fn inject(&self, step: u64) -> Duration {
        let d = self.delay_for_step(step);
        tokio::time::sleep(d).await;
        d
    }
}

/// Summary percentiles for latency benchmarks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencySummary {
    pub iterations: usize,
    pub payload_bytes: usize,
    pub mean_us: f64,
    pub sigma_us: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
}

/// Runs `iterations` zero-copy SHM + Tonic gRPC UDS tensor handoffs and computes latency percentiles.
pub async fn bench_uds_handoff_latency(
    work_dir: &Path,
    payload_bytes: usize,
    iterations: usize,
) -> anyhow::Result<LatencySummary> {
    let sock_path = work_dir.join("bench.sock");
    let shm_backend = ShmBackend::with_dir(work_dir.join("shm"));
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    let server_sock = sock_path.clone();
    let worker = ZeroCopyMockWorker::new(shm_backend.clone());
    let server = tokio::spawn(async move {
        serve_uds(server_sock, worker, async {
            let _ = shutdown_rx.await;
        })
        .await
    });

    for _ in 0..50 {
        if sock_path.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let payload = vec![0x5Au8; payload_bytes];
    let digest = *blake3::hash(&payload).as_bytes();
    let shm_name = make_shm_name(1, &digest);
    let mut region = shm_backend.create(&shm_name, payload_bytes)?;
    region.write_bytes(&payload)?;

    let mut client = connect_uds(&sock_path).await?;
    let mut samples_us = Vec::with_capacity(iterations);

    for step in 0..iterations {
        let _span = tracing::info_span!("bench.uds_handoff", step, payload_bytes).entered();
        let t0 = Instant::now();
        let ack = client
            .deliver_tensor(TensorDescriptor {
                blake3_digest: digest.to_vec(),
                epoch: 1,
                step: step as u64,
                layer_name: "bench.layer.0".into(),
                dtype: DType::DtypeFp32 as i32,
                shape: vec![(payload_bytes / 4) as u64],
                shm: Some(region.to_handle(std::process::id(), 1)),
                origin_peer_id: "12D3KooWBench".into(),
                layer_norm_stats: Vec::new(),
            })
            .await?
            .into_inner();
        anyhow::ensure!(ack.accepted, "worker rejected benchmark tensor");
        samples_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }

    let _ = shutdown_tx.send(());
    let _ = server.await?;

    let (mean_us, sigma_us) = mean_and_sigma(&samples_us);
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| -> f64 {
        if samples_us.is_empty() {
            return 0.0;
        }
        let idx = ((samples_us.len() - 1) as f64 * p).round() as usize;
        samples_us[idx]
    };

    Ok(LatencySummary {
        iterations,
        payload_bytes,
        mean_us,
        sigma_us,
        p50_us: pct(0.50),
        p95_us: pct(0.95),
        p99_us: pct(0.99),
    })
}
