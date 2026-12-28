//! `neuronode-guard` — Byzantine defense auditing and volunteer host idle detection.

pub mod auditor;
pub mod idle;

pub use auditor::{
    AuditConfig, AuditError, AuditVerdict, AuditingAggregator, GradientAuditor, GradientCandidate,
    LayerNormStats, RejectionReason, SlashingHandler, SlashingProof, cosine_and_norm_ratio,
    decode_f32_le, encode_f32_le,
};
pub use idle::{
    HostActivity, HostActivityProbe, IdleDecision, IdleMonitor, IdlePolicy, SystemActivityProbe,
};
