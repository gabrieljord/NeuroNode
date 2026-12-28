//! `neuronode-telemetry` — Privacy-preserving `axum` + SSE telemetry dashboard backend.

pub mod server;
pub mod snapshot;

pub use server::{
    InMemoryTelemetrySource, TelemetrySource, TelemetryState, build_router, spawn_aggregator,
};
pub use snapshot::{
    AnonymizedNodeStat, AnonymizedSlashingProof, Ewma, TelemetrySnapshot, mean_and_sigma,
};
