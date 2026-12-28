//! `axum` + SSE telemetry pipeline driven by a single background `tokio::sync::watch` aggregator.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::get;
use axum::{Json, Router};
use tokio::sync::{RwLock, watch};
use tokio::task::JoinHandle;
use tokio_stream::Stream;

use crate::snapshot::TelemetrySnapshot;

/// Read-only cache source polled periodically by the single aggregator task.
///
/// Frontends never query active P2P nodes directly; they only subscribe to the
/// watch channel fed from this cache (e.g., local heartbeat cache or Redis read replica).
#[async_trait]
pub trait TelemetrySource: Send + Sync {
    async fn fetch_snapshot(&self) -> TelemetrySnapshot;
}

/// Thread-safe in-memory [`TelemetrySource`] suitable for standalone daemons and tests.
#[derive(Debug, Clone, Default)]
pub struct InMemoryTelemetrySource {
    inner: Arc<RwLock<TelemetrySnapshot>>,
}

impl InMemoryTelemetrySource {
    pub fn new(initial: TelemetrySnapshot) -> Self {
        Self {
            inner: Arc::new(RwLock::new(initial)),
        }
    }

    pub async fn set(&self, snapshot: TelemetrySnapshot) {
        *self.inner.write().await = snapshot;
    }
}

#[async_trait]
impl TelemetrySource for InMemoryTelemetrySource {
    async fn fetch_snapshot(&self) -> TelemetrySnapshot {
        self.inner.read().await.clone()
    }
}

/// Shared state held by `axum` handlers (just a cloned `watch::Receiver`).
#[derive(Clone)]
pub struct TelemetryState {
    rx: watch::Receiver<Arc<TelemetrySnapshot>>,
}

impl TelemetryState {
    pub fn new(rx: watch::Receiver<Arc<TelemetrySnapshot>>) -> Self {
        Self { rx }
    }

    pub fn receiver(&self) -> watch::Receiver<Arc<TelemetrySnapshot>> {
        self.rx.clone()
    }
}

/// Spawns the single background aggregator task polling `source` every `poll_interval`
/// (typically 2–5 seconds) and broadcasting immutable `Arc<TelemetrySnapshot>` values.
pub fn spawn_aggregator(
    source: Arc<dyn TelemetrySource>,
    poll_interval: Duration,
) -> (watch::Receiver<Arc<TelemetrySnapshot>>, JoinHandle<()>) {
    let (tx, rx) = watch::channel(Arc::new(TelemetrySnapshot::default()));
    let handle = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(poll_interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticker.tick().await;
            let next = Arc::new(source.fetch_snapshot().await);
            tx.send_replace(next);
        }
    });
    (rx, handle)
}

/// Builds the `axum` router exposing:
/// - `GET /api/v1/telemetry/stream` (SSE with immediate snapshot + 15s KeepAlive)
/// - `GET /api/v1/telemetry/snapshot` (JSON read of current immutable snapshot)
/// - `GET /healthz`
pub fn build_router(rx: watch::Receiver<Arc<TelemetrySnapshot>>) -> Router {
    let state = TelemetryState::new(rx);
    Router::new()
        .route("/api/v1/telemetry/stream", get(sse_stream))
        .route("/api/v1/telemetry/snapshot", get(get_snapshot))
        .route("/healthz", get(healthz))
        .with_state(state)
}

async fn healthz() -> &'static str {
    "ok"
}

async fn get_snapshot(State(state): State<TelemetryState>) -> Json<TelemetrySnapshot> {
    let snap = state.rx.borrow().clone();
    Json((*snap).clone())
}

async fn sse_stream(
    State(state): State<TelemetryState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = state.receiver();
    let event_stream = make_watch_sse_stream(rx);
    Sse::new(event_stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keep-alive"),
    )
}

fn make_watch_sse_stream(
    rx: watch::Receiver<Arc<TelemetrySnapshot>>,
) -> impl Stream<Item = Result<Event, Infallible>> + Send + 'static {
    struct WatchSse {
        rx: watch::Receiver<Arc<TelemetrySnapshot>>,
        sent_initial: bool,
        pending: Option<
            std::pin::Pin<
                Box<
                    dyn std::future::Future<
                            Output = (
                                Result<(), watch::error::RecvError>,
                                watch::Receiver<Arc<TelemetrySnapshot>>,
                            ),
                        > + Send,
                >,
            >,
        >,
    }

    fn encode(snap: &TelemetrySnapshot) -> Event {
        Event::default()
            .event("snapshot")
            .json_data(snap)
            .unwrap_or_else(|_| Event::default().event("snapshot").data("{}"))
    }

    impl Stream for WatchSse {
        type Item = Result<Event, Infallible>;

        fn poll_next(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            if !self.sent_initial {
                self.sent_initial = true;
                let snap = self.rx.borrow_and_update().clone();
                return std::task::Poll::Ready(Some(Ok(encode(&snap))));
            }

            loop {
                if self.pending.is_none() {
                    let mut rx_clone = self.rx.clone();
                    self.pending = Some(Box::pin(async move {
                        let res = rx_clone.changed().await;
                        (res, rx_clone)
                    }));
                }

                let fut = self.pending.as_mut().expect("pending initialized");
                match fut.as_mut().poll(cx) {
                    std::task::Poll::Pending => return std::task::Poll::Pending,
                    std::task::Poll::Ready((Ok(()), updated_rx)) => {
                        self.pending = None;
                        self.rx = updated_rx;
                        let snap = self.rx.borrow_and_update().clone();
                        return std::task::Poll::Ready(Some(Ok(encode(&snap))));
                    }
                    std::task::Poll::Ready((Err(_), _)) => {
                        self.pending = None;
                        return std::task::Poll::Ready(None);
                    }
                }
            }
        }
    }

    WatchSse {
        rx,
        sent_initial: false,
        pending: None,
    }
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use super::*;
    use crate::snapshot::{AnonymizedNodeStat, AnonymizedSlashingProof};

    #[tokio::test]
    async fn snapshot_never_exposes_raw_ip_and_sse_emits_initial_and_updated_events() {
        let initial = TelemetrySnapshot {
            timestamp_ms: 1000,
            active_nodes: 2,
            total_tflops_fp16: 120.5,
            ewma_bandwidth_mbps: 85.0,
            active_step: 42,
            current_loss: 1.85,
            step_time_ms_mean: 500.0,
            step_time_ms_sigma: 12.3,
            samples_per_watt_hour: 4100.0,
            slashing_proofs: vec![AnonymizedSlashingProof {
                offender_peer_id: "12D3KooWOffender".into(),
                epoch: 1,
                step: 41,
                reason: "cosine=-0.95".into(),
                cosine_similarity: -0.95,
                evidence_digest_hex: "abcd1234".into(),
                timestamp_ms: 900,
            }],
            nodes: vec![AnonymizedNodeStat {
                peer_id: "12D3KooWPeerA".into(),
                tier: "Validator".into(),
                tflops_fp16: 80.0,
                bandwidth_mbps: 50.0,
                gpu_busy_ratio: 0.91,
                paused_for_idle: false,
            }],
        };

        let (tx, rx) = watch::channel(Arc::new(initial.clone()));
        let app = build_router(rx);

        // Verify JSON snapshot endpoint omits any raw IP/hostname/multiaddr fields.
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/telemetry/snapshot")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains("12D3KooWPeerA"));
        assert!(!text.contains("ip_addr"));
        assert!(!text.contains("hostname"));
        assert!(!text.contains("multiaddr"));

        // Verify SSE endpoint emits initial snapshot immediately and pushes updates via watch.
        let sse_resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/v1/telemetry/stream")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), StatusCode::OK);
        let mut body = sse_resp.into_body();
        let first_frame = body.frame().await.unwrap().unwrap();
        let first_text = String::from_utf8(first_frame.into_data().unwrap().to_vec()).unwrap();
        assert!(first_text.contains("event: snapshot"));
        assert!(first_text.contains("\"active_step\":42"));

        let mut updated = initial;
        updated.active_step = 43;
        tx.send_replace(Arc::new(updated));

        let second_frame = body.frame().await.unwrap().unwrap();
        let second_text = String::from_utf8(second_frame.into_data().unwrap().to_vec()).unwrap();
        assert!(second_text.contains("event: snapshot"));
        assert!(second_text.contains("\"active_step\":43"));
    }
}
