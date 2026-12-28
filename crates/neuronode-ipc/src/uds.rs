//! Tonic gRPC transport over Unix Domain Sockets (UDS) for daemon <-> PyTorch worker control.

use std::path::{Path, PathBuf};
use std::time::Instant;

use hyper_util::rt::TokioIo;
use thiserror::Error;
use tokio::net::{UnixListener, UnixStream};
use tokio_stream::wrappers::UnixListenerStream;
use tonic::transport::{Channel, Endpoint, Server};
use tonic::{Request, Response, Status};
use tower::service_fn;

use crate::proto::worker_service_client::WorkerServiceClient;
use crate::proto::worker_service_server::{WorkerService, WorkerServiceServer};
use crate::proto::{
    CapabilitiesRequest, CapabilitiesResponse, ComputeBackend, DType, ExecutionStateRequest,
    ExecutionStateResponse, HeartbeatRequest, HeartbeatResponse, StepRequest, StepResponse,
    TensorAck, TensorDescriptor,
};
use crate::shm::{ShmBackend, ShmError};

/// Errors produced when binding or connecting to the worker UDS gRPC endpoint.
#[derive(Debug, Error)]
pub enum UdsError {
    #[error("I/O error on Unix Domain Socket {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("tonic transport error: {0}")]
    Transport(#[from] tonic::transport::Error),
    #[error("shared memory error: {0}")]
    Shm(#[from] ShmError),
}

/// Serves a [`WorkerService`] implementation over a Unix Domain Socket until `shutdown` resolves.
pub async fn serve_uds<S, F>(
    socket_path: impl AsRef<Path>,
    service: S,
    shutdown: F,
) -> Result<(), UdsError>
where
    S: WorkerService,
    F: std::future::Future<Output = ()> + Send + 'static,
{
    let path = socket_path.as_ref().to_path_buf();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|source| UdsError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    if path.exists() {
        let _ = std::fs::remove_file(&path);
    }

    let listener = UnixListener::bind(&path).map_err(|source| UdsError::Io {
        path: path.clone(),
        source,
    })?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }

    let incoming = UnixListenerStream::new(listener);
    let result = Server::builder()
        .add_service(WorkerServiceServer::new(service))
        .serve_with_incoming_shutdown(incoming, shutdown)
        .await;

    let _ = std::fs::remove_file(&path);
    result?;
    Ok(())
}

/// Connects a typed [`WorkerServiceClient`] over a Unix Domain Socket.
pub async fn connect_uds(
    socket_path: impl AsRef<Path>,
) -> Result<WorkerServiceClient<Channel>, UdsError> {
    let path = socket_path.as_ref().to_path_buf();
    let endpoint = Endpoint::from_static("http://[::]:50051");
    let channel = endpoint
        .connect_with_connector(service_fn(move |_| {
            let p = path.clone();
            async move {
                let stream = UnixStream::connect(p).await?;
                Ok::<_, std::io::Error>(TokioIo::new(stream))
            }
        }))
        .await?;
    Ok(WorkerServiceClient::new(channel))
}

/// Reference in-process [`WorkerService`] verifying zero-copy SHM reads and measuring handoff latency.
#[derive(Debug, Clone)]
pub struct ZeroCopyMockWorker {
    shm_backend: ShmBackend,
}

impl ZeroCopyMockWorker {
    pub fn new(shm_backend: ShmBackend) -> Self {
        Self { shm_backend }
    }
}

#[tonic::async_trait]
impl WorkerService for ZeroCopyMockWorker {
    async fn get_capabilities(
        &self,
        _request: Request<CapabilitiesRequest>,
    ) -> Result<Response<CapabilitiesResponse>, Status> {
        Ok(Response::new(CapabilitiesResponse {
            backend: ComputeBackend::Cpu as i32,
            vram_mib: 0,
            estimated_tflops_fp16: 1.0,
            supported_dtypes: vec![DType::DtypeFp32 as i32, DType::DtypeFp16 as i32],
            device_name: "mock-cpu-worker".to_string(),
            unified_memory: true,
        }))
    }

    async fn execute_step(
        &self,
        request: Request<StepRequest>,
    ) -> Result<Response<StepResponse>, Status> {
        let req = request.into_inner();
        let start = Instant::now();
        let input = req
            .input_weights
            .ok_or_else(|| Status::invalid_argument("missing input_weights"))?;
        let shm = input
            .shm
            .ok_or_else(|| Status::invalid_argument("missing shm handle"))?;
        let region = self
            .shm_backend
            .open_readonly(&shm.name, shm.byte_len as usize)
            .map_err(|err| Status::internal(format!("shm open failed: {err}")))?;
        let digest = region.blake3_digest();
        if digest.as_slice() != input.blake3_digest.as_slice() {
            return Err(Status::data_loss("input weight BLAKE3 mismatch"));
        }

        Ok(Response::new(StepResponse {
            ok: true,
            loss: 1.0 / (req.step.max(1) as f64),
            samples_processed: 32,
            step_duration_ms: start.elapsed().as_secs_f64() * 1000.0,
            gpu_busy_ratio: 0.91,
            output_gradient: Some(TensorDescriptor {
                blake3_digest: digest.to_vec(),
                epoch: req.epoch,
                step: req.step,
                layer_name: input.layer_name,
                dtype: input.dtype,
                shape: input.shape,
                shm: Some(shm),
                origin_peer_id: input.origin_peer_id,
                layer_norm_stats: Vec::new(),
            }),
            error_message: String::new(),
        }))
    }

    async fn deliver_tensor(
        &self,
        request: Request<TensorDescriptor>,
    ) -> Result<Response<TensorAck>, Status> {
        let start = Instant::now();
        let _span = tracing::info_span!("ipc.deliver_tensor").entered();
        let desc = request.into_inner();
        let shm = desc
            .shm
            .ok_or_else(|| Status::invalid_argument("missing shm handle"))?;
        let region = self
            .shm_backend
            .open_readonly(&shm.name, shm.byte_len as usize)
            .map_err(|err| Status::internal(format!("shm open failed: {err}")))?;
        let digest = region.blake3_digest();
        let accepted = digest.as_slice() == desc.blake3_digest.as_slice();
        let latency_us = start.elapsed().as_micros() as u64;
        Ok(Response::new(TensorAck {
            accepted,
            reason: if accepted {
                "ok".into()
            } else {
                "BLAKE3 digest mismatch".into()
            },
            handoff_latency_us: latency_us,
        }))
    }

    async fn set_execution_state(
        &self,
        request: Request<ExecutionStateRequest>,
    ) -> Result<Response<ExecutionStateResponse>, Status> {
        Ok(Response::new(ExecutionStateResponse {
            paused: request.into_inner().paused,
        }))
    }

    async fn heartbeat(
        &self,
        _request: Request<HeartbeatRequest>,
    ) -> Result<Response<HeartbeatResponse>, Status> {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        Ok(Response::new(HeartbeatResponse {
            continue_running: true,
            server_unix_ms: now_ms,
        }))
    }
}

#[cfg(test)]
mod tests {
    use tokio::sync::oneshot;

    use super::*;
    use crate::paths::make_shm_name;

    #[tokio::test]
    async fn tonic_uds_zero_copy_tensor_handoff_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let sock_path = dir.path().join("worker.sock");
        let shm_backend = ShmBackend::with_dir(dir.path().join("shm"));

        let (tx, rx) = oneshot::channel::<()>();
        let worker = ZeroCopyMockWorker::new(shm_backend.clone());
        let server_sock = sock_path.clone();
        let server = tokio::spawn(async move {
            serve_uds(server_sock, worker, async {
                let _ = rx.await;
            })
            .await
            .unwrap();
        });

        // Wait briefly for listener socket creation.
        for _ in 0..40 {
            if sock_path.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let payload: Vec<u8> = (0..65536).map(|i| (i % 253) as u8).collect();
        let digest = *blake3::hash(&payload).as_bytes();
        let shm_name = make_shm_name(7, &digest);
        let mut region = shm_backend.create(&shm_name, payload.len()).unwrap();
        region.write_bytes(&payload).unwrap();

        let mut client = connect_uds(&sock_path).await.unwrap();
        let ack = client
            .deliver_tensor(TensorDescriptor {
                blake3_digest: digest.to_vec(),
                epoch: 1,
                step: 1,
                layer_name: "model.layers.0".into(),
                dtype: DType::DtypeFp32 as i32,
                shape: vec![16384],
                shm: Some(region.to_handle(std::process::id(), 7)),
                origin_peer_id: "12D3KooWOrigin".into(),
                layer_norm_stats: Vec::new(),
            })
            .await
            .unwrap()
            .into_inner();
        assert!(ack.accepted, "expected accepted ack, got {:?}", ack);

        let _ = tx.send(());
        server.await.unwrap();
    }
}
