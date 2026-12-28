//! Privacy-preserving immutable telemetry snapshots and EWMA smoothing utilities.
//!
//! **Privacy invariant:** Nodes are identified exclusively by cryptographic `PeerId`.
//! Raw IP addresses, hostnames, multiaddresses, and OS usernames are intentionally absent.

use serde::{Deserialize, Serialize};

/// Exponentially Weighted Moving Average helper for bandwidth and latency telemetry.
#[derive(Debug, Clone)]
pub struct Ewma {
    alpha: f64,
    value: Option<f64>,
}

impl Ewma {
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha: alpha.clamp(0.01, 1.0),
            value: None,
        }
    }

    pub fn update(&mut self, sample: f64) -> f64 {
        let next = match self.value {
            Some(prev) => self.alpha * sample + (1.0 - self.alpha) * prev,
            None => sample,
        };
        self.value = Some(next);
        next
    }

    pub fn current(&self) -> f64 {
        self.value.unwrap_or(0.0)
    }
}

/// Anonymized per-peer metrics (strictly PeerId-keyed — no IP or host details).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnonymizedNodeStat {
    pub peer_id: String,
    pub tier: String,
    pub tflops_fp16: f64,
    pub bandwidth_mbps: f64,
    pub gpu_busy_ratio: f64,
    pub paused_for_idle: bool,
}

/// Anonymized slashing proof surfaced on the public dashboard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnonymizedSlashingProof {
    pub offender_peer_id: String,
    pub epoch: u64,
    pub step: u64,
    pub reason: String,
    pub cosine_similarity: f64,
    pub evidence_digest_hex: String,
    pub timestamp_ms: u64,
}

/// Immutable snapshot broadcast over `tokio::sync::watch` to all SSE clients.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub timestamp_ms: u64,
    pub active_nodes: usize,
    pub total_tflops_fp16: f64,
    pub ewma_bandwidth_mbps: f64,
    pub active_step: u64,
    pub current_loss: f64,
    pub step_time_ms_mean: f64,
    pub step_time_ms_sigma: f64,
    pub samples_per_watt_hour: f64,
    pub slashing_proofs: Vec<AnonymizedSlashingProof>,
    pub nodes: Vec<AnonymizedNodeStat>,
}

/// Computes `(mean, population_stddev)` over step durations in milliseconds.
pub fn mean_and_sigma(samples: &[f64]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let variance = samples
        .iter()
        .map(|s| {
            let d = s - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    (mean, variance.sqrt())
}
