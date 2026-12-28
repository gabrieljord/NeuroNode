//! Byzantine gradient auditing: cosine-similarity checks (with cross-GPU FP drift tolerance),
//! norm-ratio bounds, finite-value guards, and layer-norm activation statistic verification.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use neuronode_net::libp2p_peer_marker;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned while decoding or auditing gradient tensors.
#[derive(Debug, Error)]
pub enum AuditError {
    #[error("gradient length {got} does not match reference length {expected}")]
    LengthMismatch { expected: usize, got: usize },
    #[error("reference gradient must not be empty")]
    EmptyGradient,
    #[error("raw f32 buffer byte length {0} is not a multiple of 4")]
    UnalignedF32Bytes(usize),
}

/// Summary statistics for a layer-norm activation emitted alongside a gradient shard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerNormStats {
    pub layer_name: String,
    pub mean: f64,
    pub variance: f64,
}

/// Configurable thresholds accounting for heterogeneous GPU/MPS/CPU floating-point drift.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditConfig {
    /// Minimum cosine similarity required against the reference direction (after drift margin).
    pub min_cosine_similarity: f64,
    /// Extra tolerance subtracted from `min_cosine_similarity` for cross-backend FP16/BF16 drift
    /// (CUDA vs Metal/MPS vs CPU).
    pub fp_drift_tolerance: f64,
    /// Minimum allowed ratio `||candidate|| / ||reference||`.
    pub min_norm_ratio: f64,
    /// Maximum allowed ratio `||candidate|| / ||reference||` (blocks scaling attacks).
    pub max_norm_ratio: f64,
    /// Maximum allowed `|mean|` for audited layer-norm activations.
    pub max_layer_norm_abs_mean: f64,
    /// Allowed variance band `(min, max)` for audited layer-norm activations.
    pub layer_norm_variance_bounds: (f64, f64),
}

impl Default for AuditConfig {
    fn default() -> Self {
        Self {
            min_cosine_similarity: 0.70,
            fp_drift_tolerance: 0.05,
            min_norm_ratio: 0.20,
            max_norm_ratio: 5.0,
            max_layer_norm_abs_mean: 0.50,
            layer_norm_variance_bounds: (0.25, 4.0),
        }
    }
}

/// Reason a gradient shard failed Byzantine validation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum RejectionReason {
    NonFiniteValues {
        count: usize,
    },
    CosineSimilarityTooLow {
        observed: f64,
        minimum: f64,
    },
    NormRatioOutOfBounds {
        observed: f64,
        min: f64,
        max: f64,
    },
    LayerNormMeanOutOfBounds {
        layer: String,
        observed: f64,
        max_abs: f64,
    },
    LayerNormVarianceOutOfBounds {
        layer: String,
        observed: f64,
        min: f64,
        max: f64,
    },
    LengthMismatch {
        expected: usize,
        got: usize,
    },
}

/// Verifiable cryptographic slashing proof suitable for gossip, SQLite WAL audit logs,
/// permanent `allow_block_list` banning, and anonymized telemetry reporting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlashingProof {
    /// Offender cryptographic `PeerId` (never raw IP/hostname).
    pub offender_peer_id: String,
    pub epoch: u64,
    pub step: u64,
    pub layer_name: String,
    pub cosine_similarity: f64,
    pub norm_ratio: f64,
    pub reasons: Vec<RejectionReason>,
    /// Hex-encoded BLAKE3 digest binding the offending tensor payload & proof metadata.
    pub evidence_digest_hex: String,
    pub created_unix_ms: u64,
}

/// Outcome of auditing a candidate gradient shard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AuditVerdict {
    Accepted {
        cosine_similarity: f64,
        norm_ratio: f64,
    },
    Rejected {
        proof: SlashingProof,
    },
}

/// Candidate gradient submission to verify prior to aggregation.
#[derive(Debug, Clone)]
pub struct GradientCandidate<'a> {
    pub peer_id: &'a str,
    pub epoch: u64,
    pub step: u64,
    pub layer_name: &'a str,
    pub values: &'a [f32],
    pub layer_norm_stats: &'a [LayerNormStats],
}

/// Decodes little-endian `f32` bytes into a `Vec<f32>`.
pub fn decode_f32_le(bytes: &[u8]) -> Result<Vec<f32>, AuditError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(AuditError::UnalignedF32Bytes(bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

/// Encodes `f32` values into little-endian bytes.
pub fn encode_f32_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Computes `(cosine_similarity, norm_ratio)` using `f64` accumulation to avoid precision drift.
pub fn cosine_and_norm_ratio(
    candidate: &[f32],
    reference: &[f32],
) -> Result<(f64, f64), AuditError> {
    if reference.is_empty() {
        return Err(AuditError::EmptyGradient);
    }
    if candidate.len() != reference.len() {
        return Err(AuditError::LengthMismatch {
            expected: reference.len(),
            got: candidate.len(),
        });
    }

    let mut dot = 0.0_f64;
    let mut cand_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&c, &r) in candidate.iter().zip(reference.iter()) {
        let cf = c as f64;
        let rf = r as f64;
        dot += cf * rf;
        cand_sq += cf * cf;
        ref_sq += rf * rf;
    }

    let cand_norm = cand_sq.sqrt();
    let ref_norm = ref_sq.sqrt();
    if ref_norm == 0.0 {
        return Ok((0.0, 0.0));
    }
    let ratio = cand_norm / ref_norm;
    let cos = if cand_norm == 0.0 {
        0.0
    } else {
        (dot / (cand_norm * ref_norm)).clamp(-1.0, 1.0)
    };
    Ok((cos, ratio))
}

/// Byzantine gradient auditor validating incoming shards prior to aggregation.
#[derive(Debug, Clone)]
pub struct GradientAuditor {
    config: AuditConfig,
}

impl GradientAuditor {
    pub fn new(config: AuditConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &AuditConfig {
        &self.config
    }

    /// Audits `candidate` against `reference` and returns either `Accepted` or a signed-ready `SlashingProof`.
    pub fn audit(&self, candidate: &GradientCandidate<'_>, reference: &[f32]) -> AuditVerdict {
        let mut reasons = Vec::new();
        let mut cosine = 0.0_f64;
        let mut norm_ratio = 0.0_f64;

        if candidate.values.len() != reference.len() {
            reasons.push(RejectionReason::LengthMismatch {
                expected: reference.len(),
                got: candidate.values.len(),
            });
        } else {
            let non_finite = candidate.values.iter().filter(|v| !v.is_finite()).count();
            if non_finite > 0 {
                reasons.push(RejectionReason::NonFiniteValues { count: non_finite });
            } else if let Ok((c, r)) = cosine_and_norm_ratio(candidate.values, reference) {
                cosine = c;
                norm_ratio = r;
                let effective_min_cos =
                    (self.config.min_cosine_similarity - self.config.fp_drift_tolerance).max(-1.0);
                if cosine < effective_min_cos {
                    reasons.push(RejectionReason::CosineSimilarityTooLow {
                        observed: cosine,
                        minimum: effective_min_cos,
                    });
                }
                if norm_ratio < self.config.min_norm_ratio
                    || norm_ratio > self.config.max_norm_ratio
                {
                    reasons.push(RejectionReason::NormRatioOutOfBounds {
                        observed: norm_ratio,
                        min: self.config.min_norm_ratio,
                        max: self.config.max_norm_ratio,
                    });
                }
            }
        }

        // Layer-wise statistic auditing (mean / variance bounds on layer-norm activations).
        let (var_min, var_max) = self.config.layer_norm_variance_bounds;
        for stat in candidate.layer_norm_stats {
            if !stat.mean.is_finite() || stat.mean.abs() > self.config.max_layer_norm_abs_mean {
                reasons.push(RejectionReason::LayerNormMeanOutOfBounds {
                    layer: stat.layer_name.clone(),
                    observed: stat.mean,
                    max_abs: self.config.max_layer_norm_abs_mean,
                });
            }
            if !stat.variance.is_finite() || stat.variance < var_min || stat.variance > var_max {
                reasons.push(RejectionReason::LayerNormVarianceOutOfBounds {
                    layer: stat.layer_name.clone(),
                    observed: stat.variance,
                    min: var_min,
                    max: var_max,
                });
            }
        }

        if reasons.is_empty() {
            return AuditVerdict::Accepted {
                cosine_similarity: cosine,
                norm_ratio,
            };
        }

        let mut hasher = blake3::Hasher::new();
        hasher.update(candidate.peer_id.as_bytes());
        hasher.update(&candidate.epoch.to_le_bytes());
        hasher.update(&candidate.step.to_le_bytes());
        hasher.update(candidate.layer_name.as_bytes());
        for v in candidate.values {
            hasher.update(&v.to_le_bytes());
        }
        let evidence_digest_hex = hasher.finalize().to_hex().to_string();

        let created_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        AuditVerdict::Rejected {
            proof: SlashingProof {
                offender_peer_id: candidate.peer_id.to_string(),
                epoch: candidate.epoch,
                step: candidate.step,
                layer_name: candidate.layer_name.to_string(),
                cosine_similarity: cosine,
                norm_ratio,
                reasons,
                evidence_digest_hex,
                created_unix_ms,
            },
        }
    }
}

/// Callback invoked whenever [`AuditingAggregator`] rejects a Byzantine peer.
#[async_trait]
pub trait SlashingHandler: Send + Sync {
    async fn on_slashing_proof(&self, proof: SlashingProof);
}

/// Reference `neuronode_net::TensorAggregator` wrapper that runs [`GradientAuditor`]
/// prior to forwarding verified tensors to a downstream aggregator.
pub struct AuditingAggregator {
    auditor: GradientAuditor,
    reference: Arc<tokio::sync::RwLock<Vec<f32>>>,
    downstream: Arc<dyn neuronode_net::TensorAggregator>,
    slashing_handler: Option<Arc<dyn SlashingHandler>>,
}

impl AuditingAggregator {
    pub fn new(
        auditor: GradientAuditor,
        reference: Vec<f32>,
        downstream: Arc<dyn neuronode_net::TensorAggregator>,
        slashing_handler: Option<Arc<dyn SlashingHandler>>,
    ) -> Self {
        Self {
            auditor,
            reference: Arc::new(tokio::sync::RwLock::new(reference)),
            downstream,
            slashing_handler,
        }
    }

    pub async fn update_reference(&self, reference: Vec<f32>) {
        *self.reference.write().await = reference;
    }
}

#[async_trait]
impl neuronode_net::TensorAggregator for AuditingAggregator {
    async fn submit_tensor(
        &self,
        from: libp2p_peer_marker::PeerId,
        tensor: &neuronode_net::ReceivedTensor,
    ) -> Result<(), neuronode_net::WorkerBridgeError> {
        let neuronode_net::TensorPayload::Bytes(bytes) = &tensor.payload else {
            // Shared-memory tensors are audited directly by the worker bridge before commit.
            return self.downstream.submit_tensor(from, tensor).await;
        };
        let values = decode_f32_le(bytes)
            .map_err(|err| neuronode_net::WorkerBridgeError::Rejected(err.to_string()))?;
        let peer_str = from.to_string();
        let ref_guard = self.reference.read().await;
        let verdict = self.auditor.audit(
            &GradientCandidate {
                peer_id: &peer_str,
                epoch: tensor.manifest.epoch,
                step: tensor.manifest.step,
                layer_name: &tensor.manifest.layer_name,
                values: &values,
                layer_norm_stats: &[],
            },
            &ref_guard,
        );
        drop(ref_guard);

        match verdict {
            AuditVerdict::Accepted { .. } => self.downstream.submit_tensor(from, tensor).await,
            AuditVerdict::Rejected { proof } => {
                if let Some(ref handler) = self.slashing_handler {
                    handler.on_slashing_proof(proof.clone()).await;
                }
                Err(neuronode_net::WorkerBridgeError::Rejected(format!(
                    "Byzantine gradient rejected (evidence={})",
                    proof.evidence_digest_hex
                )))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_fp_drift_and_rejects_poisoned_gradients() {
        let auditor = GradientAuditor::new(AuditConfig::default());
        let reference = vec![1.0_f32, 0.5, -0.5, 0.25, -1.0, 0.75];

        // Honest gradient with slight cross-GPU FP16/BF16 drift.
        let honest = vec![0.99_f32, 0.52, -0.48, 0.24, -1.02, 0.73];
        let stats_ok = [LayerNormStats {
            layer_name: "ln1".into(),
            mean: 0.02,
            variance: 1.04,
        }];
        let verdict = auditor.audit(
            &GradientCandidate {
                peer_id: "12D3KooWHonest",
                epoch: 1,
                step: 10,
                layer_name: "layers.0",
                values: &honest,
                layer_norm_stats: &stats_ok,
            },
            &reference,
        );
        assert!(matches!(verdict, AuditVerdict::Accepted { .. }));

        // Sign-flipped Byzantine attack.
        let flipped: Vec<f32> = reference.iter().map(|v| -v).collect();
        let bad_cos = auditor.audit(
            &GradientCandidate {
                peer_id: "12D3KooWByzantine",
                epoch: 1,
                step: 10,
                layer_name: "layers.0",
                values: &flipped,
                layer_norm_stats: &stats_ok,
            },
            &reference,
        );
        assert!(matches!(bad_cos, AuditVerdict::Rejected { .. }));

        // Magnitude scaling attack (cosine = 1.0, norm ratio = 100.0).
        let scaled: Vec<f32> = reference.iter().map(|v| v * 100.0).collect();
        let bad_norm = auditor.audit(
            &GradientCandidate {
                peer_id: "12D3KooWScaler",
                epoch: 1,
                step: 10,
                layer_name: "layers.0",
                values: &scaled,
                layer_norm_stats: &stats_ok,
            },
            &reference,
        );
        assert!(matches!(bad_norm, AuditVerdict::Rejected { .. }));

        // NaN poisoning attack.
        let mut nan_grad = reference.clone();
        nan_grad[2] = f32::NAN;
        let bad_nan = auditor.audit(
            &GradientCandidate {
                peer_id: "12D3KooWNaN",
                epoch: 1,
                step: 10,
                layer_name: "layers.0",
                values: &nan_grad,
                layer_norm_stats: &stats_ok,
            },
            &reference,
        );
        assert!(matches!(bad_nan, AuditVerdict::Rejected { .. }));

        // Exploding layer-norm variance activation statistic.
        let bad_ln = auditor.audit(
            &GradientCandidate {
                peer_id: "12D3KooWBadLN",
                epoch: 1,
                step: 10,
                layer_name: "layers.0",
                values: &honest,
                layer_norm_stats: &[LayerNormStats {
                    layer_name: "ln1".into(),
                    mean: 3.5,
                    variance: 42.0,
                }],
            },
            &reference,
        );
        assert!(matches!(bad_ln, AuditVerdict::Rejected { .. }));
    }
}
