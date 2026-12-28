//! Chunked, content-addressed tensor/pseudo-gradient transfer codec with BLAKE3 verification.

use std::collections::HashMap;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use futures::prelude::*;
use libp2p::StreamProtocol;
use libp2p::request_response;
use prost::{Message, Oneof};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::RwLock;

use crate::security::BandwidthLimiter;

/// Stream protocol identifier for chunked tensor transfers.
pub const TENSOR_PROTOCOL_NAME: &str = "/neuronode/tensor/1.0.0";
/// Current tensor transfer wire schema version.
pub const TENSOR_SCHEMA_VERSION: u32 = 1;
/// Wire slice size used when applying async token-bucket bandwidth throttling.
const IO_THROTTLE_SLICE_BYTES: usize = 16 * 1024;
/// Default maximum single wire frame size (18 MiB to carry 16 MiB chunks + protobuf framing).
pub const DEFAULT_MAX_FRAME_BYTES: usize = 18 * 1024 * 1024;

/// Protocol type alias for `libp2p::request_response`.
pub type TensorProtocol = StreamProtocol;

/// Content address (32-byte BLAKE3 hash) of a full tensor payload.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TensorId(pub [u8; 32]);

impl TensorId {
    /// Computes the content address of raw tensor bytes using BLAKE3.
    pub fn from_bytes(data: &[u8]) -> Self {
        Self(*blake3::hash(data).as_bytes())
    }

    /// Parses a 32-byte slice into a [`TensorId`].
    pub fn from_slice(slice: &[u8]) -> Result<Self, TensorError> {
        let arr: [u8; 32] = slice
            .try_into()
            .map_err(|_| TensorError::InvalidTensorIdLength(slice.len()))?;
        Ok(Self(arr))
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Debug for TensorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TensorId({})", blake3::Hash::from_bytes(self.0))
    }
}

impl fmt::Display for TensorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", blake3::Hash::from_bytes(self.0))
    }
}

/// Errors produced during tensor chunking, codec framing, storage, or BLAKE3 verification.
#[derive(Debug, Error)]
pub enum TensorError {
    #[error("invalid tensor_id length: expected 32 bytes, got {0}")]
    InvalidTensorIdLength(usize),
    #[error("unsupported tensor schema version: got {got}, expected {expected}")]
    UnsupportedSchemaVersion { got: u32, expected: u32 },
    #[error("tensor size {actual} exceeds maximum allowed {max} bytes")]
    TensorTooLarge { actual: u64, max: u64 },
    #[error("tensor must not be empty")]
    EmptyTensor,
    #[error("chunk size must be > 0")]
    InvalidChunkSize,
    #[error("manifest chunk_count {got} does not match expected {expected}")]
    ChunkCountMismatch { got: u32, expected: u32 },
    #[error("manifest chunk_hashes length {got} does not match chunk_count {expected}")]
    ChunkHashesLengthMismatch { got: usize, expected: u32 },
    #[error("chunk index {index} out of bounds for tensor with {chunk_count} chunks")]
    ChunkIndexOutOfBounds { index: u32, chunk_count: u32 },
    #[error("chunk tensor_id mismatch: expected {expected}, got {got}")]
    TensorIdMismatch { expected: TensorId, got: TensorId },
    #[error("chunk {index} length mismatch: expected {expected} bytes, got {got}")]
    ChunkLengthMismatch {
        index: u32,
        expected: usize,
        got: usize,
    },
    #[error("chunk {index} BLAKE3 hash mismatch: expected {expected}, got {got}")]
    ChunkHashMismatch {
        index: u32,
        expected: TensorId,
        got: TensorId,
    },
    #[error("full tensor BLAKE3 hash mismatch: expected {expected}, got {got}")]
    TensorHashMismatch { expected: TensorId, got: TensorId },
    #[error("tensor assembly incomplete: received {received}/{expected} chunks")]
    IncompleteAssembly { received: u32, expected: u32 },
    #[error("tensor {0} not found in store")]
    NotFound(TensorId),
    #[error("storage I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Content-addressed manifest describing a chunked tensor transfer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorManifest {
    pub schema_version: u32,
    pub tensor_id: TensorId,
    pub epoch: u64,
    pub step: u64,
    pub layer_name: String,
    pub dtype: String,
    pub total_size: u64,
    pub chunk_size: u32,
    pub chunk_count: u32,
    /// Per-chunk BLAKE3 digests allowing immediate rejection of corrupted chunks.
    pub chunk_hashes: Vec<[u8; 32]>,
}

impl TensorManifest {
    /// Validates structural invariants of this manifest against `max_tensor_bytes`.
    pub fn validate(&self, max_tensor_bytes: u64) -> Result<(), TensorError> {
        if self.schema_version != TENSOR_SCHEMA_VERSION {
            return Err(TensorError::UnsupportedSchemaVersion {
                got: self.schema_version,
                expected: TENSOR_SCHEMA_VERSION,
            });
        }
        if self.total_size == 0 {
            return Err(TensorError::EmptyTensor);
        }
        if self.total_size > max_tensor_bytes {
            return Err(TensorError::TensorTooLarge {
                actual: self.total_size,
                max: max_tensor_bytes,
            });
        }
        if self.chunk_size == 0 {
            return Err(TensorError::InvalidChunkSize);
        }
        let expected_chunks = self.total_size.div_ceil(self.chunk_size as u64);
        if self.chunk_count as u64 != expected_chunks {
            return Err(TensorError::ChunkCountMismatch {
                got: self.chunk_count,
                expected: expected_chunks as u32,
            });
        }
        if self.chunk_hashes.len() != self.chunk_count as usize {
            return Err(TensorError::ChunkHashesLengthMismatch {
                got: self.chunk_hashes.len(),
                expected: self.chunk_count,
            });
        }
        Ok(())
    }

    /// Returns the exact expected byte length of `chunk_index`.
    pub fn expected_chunk_len(&self, chunk_index: u32) -> Result<usize, TensorError> {
        if chunk_index >= self.chunk_count {
            return Err(TensorError::ChunkIndexOutOfBounds {
                index: chunk_index,
                chunk_count: self.chunk_count,
            });
        }
        let start = (chunk_index as u64) * (self.chunk_size as u64);
        let remaining = self.total_size.saturating_sub(start);
        Ok(remaining.min(self.chunk_size as u64) as usize)
    }
}

/// Single content-verified slice of a tensor payload with byte offset and sequence number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorChunk {
    pub schema_version: u32,
    pub tensor_id: TensorId,
    pub chunk_index: u32,
    /// Monotonic chunk sequence number matching `chunk_index` (supports resumable tracking).
    pub sequence: u64,
    /// Starting byte offset inside the full tensor payload.
    pub offset: u64,
    pub data: Vec<u8>,
    pub chunk_hash: [u8; 32],
}

/// Request sent over the tensor data-plane protocol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorRequest {
    GetManifest {
        tensor_id: TensorId,
    },
    GetChunk {
        tensor_id: TensorId,
        chunk_index: u32,
    },
}

/// Response returned over the tensor data-plane protocol.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorResponse {
    Manifest(TensorManifest),
    Chunk(TensorChunk),
    NotFound { tensor_id: TensorId },
    Error { code: u32, message: String },
}

/// Splits raw tensor bytes into a content-addressed [`TensorManifest`] and ordered [`TensorChunk`]s.
pub fn chunk_tensor(
    data: &[u8],
    epoch: u64,
    step: u64,
    layer_name: impl Into<String>,
    dtype: impl Into<String>,
    chunk_size: usize,
) -> Result<(TensorManifest, Vec<TensorChunk>), TensorError> {
    if data.is_empty() {
        return Err(TensorError::EmptyTensor);
    }
    if chunk_size == 0 {
        return Err(TensorError::InvalidChunkSize);
    }

    let tensor_id = TensorId::from_bytes(data);
    let mut chunk_hashes = Vec::new();
    let mut chunks = Vec::new();

    let mut byte_offset = 0u64;
    for (idx, slice) in data.chunks(chunk_size).enumerate() {
        let hash = *blake3::hash(slice).as_bytes();
        chunk_hashes.push(hash);
        chunks.push(TensorChunk {
            schema_version: TENSOR_SCHEMA_VERSION,
            tensor_id,
            chunk_index: idx as u32,
            sequence: idx as u64,
            offset: byte_offset,
            data: slice.to_vec(),
            chunk_hash: hash,
        });
        byte_offset += slice.len() as u64;
    }

    let manifest = TensorManifest {
        schema_version: TENSOR_SCHEMA_VERSION,
        tensor_id,
        epoch,
        step,
        layer_name: layer_name.into(),
        dtype: dtype.into(),
        total_size: data.len() as u64,
        chunk_size: chunk_size as u32,
        chunk_count: chunks.len() as u32,
        chunk_hashes,
    };

    Ok((manifest, chunks))
}

/// Resumable offset checkpoint persisted across dropped QUIC/TCP streams.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferCheckpoint {
    pub tensor_id: TensorId,
    pub total_size: u64,
    pub chunk_size: u32,
    pub chunk_count: u32,
    /// Chunks already verified against their BLAKE3 manifest hash.
    pub verified_chunks: Vec<bool>,
    /// Contiguous verified byte offset from byte 0.
    pub verified_offset: u64,
}

impl TransferCheckpoint {
    pub fn new(manifest: &TensorManifest) -> Self {
        Self {
            tensor_id: manifest.tensor_id,
            total_size: manifest.total_size,
            chunk_size: manifest.chunk_size,
            chunk_count: manifest.chunk_count,
            verified_chunks: vec![false; manifest.chunk_count as usize],
            verified_offset: 0,
        }
    }

    pub fn mark_verified(&mut self, chunk_index: u32) {
        if let Some(slot) = self.verified_chunks.get_mut(chunk_index as usize) {
            *slot = true;
        }
        // Recompute contiguous verified offset from byte 0.
        let mut contiguous = 0u64;
        for (idx, done) in self.verified_chunks.iter().enumerate() {
            if !done {
                break;
            }
            let next = ((idx as u64) + 1) * (self.chunk_size as u64);
            contiguous = next.min(self.total_size);
        }
        self.verified_offset = contiguous;
    }

    pub fn next_missing_chunk(&self) -> Option<u32> {
        self.verified_chunks
            .iter()
            .position(|done| !done)
            .map(|idx| idx as u32)
    }

    pub fn progress_ratio(&self) -> f64 {
        if self.total_size == 0 {
            return 1.0;
        }
        self.verified_offset as f64 / self.total_size as f64
    }
}

/// Multi-origin sharding router distributing layer weight/gradient uploads across distinct
/// origin `PeerId`s via deterministic BLAKE3 rendezvous hashing (or explicit pin overrides).
#[derive(Debug, Clone, Default)]
pub struct ShardRouter {
    origins: Vec<libp2p::PeerId>,
    explicit_pins: HashMap<String, libp2p::PeerId>,
}

impl ShardRouter {
    pub fn new(mut origins: Vec<libp2p::PeerId>) -> Self {
        origins.sort();
        origins.dedup();
        Self {
            origins,
            explicit_pins: HashMap::new(),
        }
    }

    /// Pins a specific layer name (or shard key) to a dedicated origin parameter host.
    pub fn pin_layer(&mut self, layer_name: impl Into<String>, origin: libp2p::PeerId) {
        self.explicit_pins.insert(layer_name.into(), origin);
    }

    /// Resolves the destination origin `PeerId` for `layer_name`.
    /// Uses rendezvous hashing so adding/removing an origin remaps only `1/N` of layers.
    pub fn select_origin(&self, layer_name: &str) -> Option<libp2p::PeerId> {
        if let Some(pinned) = self.explicit_pins.get(layer_name) {
            return Some(*pinned);
        }
        self.origins.iter().copied().max_by_key(|peer| {
            let mut hasher = blake3::Hasher::new();
            hasher.update(layer_name.as_bytes());
            hasher.update(&peer.to_bytes());
            *hasher.finalize().as_bytes()
        })
    }

    /// Returns a mapping of each layer name to its chosen origin `PeerId`.
    pub fn shard_plan<'a>(
        &self,
        layers: impl IntoIterator<Item = &'a str>,
    ) -> HashMap<String, libp2p::PeerId> {
        layers
            .into_iter()
            .filter_map(|layer| self.select_origin(layer).map(|p| (layer.to_string(), p)))
            .collect()
    }
}

/// Incremental verifier and reassembler enforcing per-chunk and full-tensor BLAKE3 integrity.
#[derive(Debug)]
pub struct TensorAssembler {
    manifest: TensorManifest,
    chunks: Vec<Option<Vec<u8>>>,
    received: u32,
}

impl TensorAssembler {
    /// Initializes an assembler after validating the manifest against `max_tensor_bytes`.
    pub fn new(manifest: TensorManifest, max_tensor_bytes: u64) -> Result<Self, TensorError> {
        manifest.validate(max_tensor_bytes)?;
        let count = manifest.chunk_count as usize;
        Ok(Self {
            manifest,
            chunks: vec![None; count],
            received: 0,
        })
    }

    pub fn manifest(&self) -> &TensorManifest {
        &self.manifest
    }

    /// Inserts a chunk after verifying schema version, `tensor_id`, length, and BLAKE3 digest.
    ///
    /// Returns `true` when all chunks have been received and [`Self::finalize`] can be called.
    pub fn insert_chunk(&mut self, chunk: TensorChunk) -> Result<bool, TensorError> {
        if chunk.schema_version != TENSOR_SCHEMA_VERSION {
            return Err(TensorError::UnsupportedSchemaVersion {
                got: chunk.schema_version,
                expected: TENSOR_SCHEMA_VERSION,
            });
        }
        if chunk.tensor_id != self.manifest.tensor_id {
            return Err(TensorError::TensorIdMismatch {
                expected: self.manifest.tensor_id,
                got: chunk.tensor_id,
            });
        }
        let expected_len = self.manifest.expected_chunk_len(chunk.chunk_index)?;
        if chunk.data.len() != expected_len {
            return Err(TensorError::ChunkLengthMismatch {
                index: chunk.chunk_index,
                expected: expected_len,
                got: chunk.data.len(),
            });
        }
        let expected_offset = (chunk.chunk_index as u64) * (self.manifest.chunk_size as u64);
        if chunk.offset != expected_offset {
            return Err(TensorError::ChunkLengthMismatch {
                index: chunk.chunk_index,
                expected: expected_offset as usize,
                got: chunk.offset as usize,
            });
        }
        let expected_hash = self.manifest.chunk_hashes[chunk.chunk_index as usize];
        let actual_hash = *blake3::hash(&chunk.data).as_bytes();
        if actual_hash != expected_hash || chunk.chunk_hash != expected_hash {
            return Err(TensorError::ChunkHashMismatch {
                index: chunk.chunk_index,
                expected: TensorId(expected_hash),
                got: TensorId(actual_hash),
            });
        }

        let slot = &mut self.chunks[chunk.chunk_index as usize];
        if slot.is_none() {
            *slot = Some(chunk.data);
            self.received += 1;
        }
        Ok(self.is_complete())
    }

    pub fn is_complete(&self) -> bool {
        self.received == self.manifest.chunk_count
    }

    /// Returns the indices of chunks not yet received.
    pub fn missing_chunks(&self) -> Vec<u32> {
        self.chunks
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| slot.is_none().then_some(idx as u32))
            .collect()
    }

    /// Returns a checkpoint reflecting the verified chunks accumulated so far.
    pub fn checkpoint(&self) -> TransferCheckpoint {
        let mut cp = TransferCheckpoint::new(&self.manifest);
        for (idx, slot) in self.chunks.iter().enumerate() {
            if slot.is_some() {
                cp.mark_verified(idx as u32);
            }
        }
        cp
    }

    /// Reassembles all verified chunks and verifies the full-tensor BLAKE3 digest.
    pub fn finalize(self) -> Result<(TensorManifest, Vec<u8>), TensorError> {
        if !self.is_complete() {
            return Err(TensorError::IncompleteAssembly {
                received: self.received,
                expected: self.manifest.chunk_count,
            });
        }

        let mut output = Vec::with_capacity(self.manifest.total_size as usize);
        let mut hasher = blake3::Hasher::new();
        for slot in self.chunks {
            if let Some(bytes) = slot {
                hasher.update(&bytes);
                output.extend_from_slice(&bytes);
            }
        }
        let computed = TensorId(*hasher.finalize().as_bytes());
        if computed != self.manifest.tensor_id {
            return Err(TensorError::TensorHashMismatch {
                expected: self.manifest.tensor_id,
                got: computed,
            });
        }
        Ok((self.manifest, output))
    }
}

/// Abstract local tensor store serving outbound chunk requests and persisting received tensors.
#[async_trait]
pub trait TensorStore: Send + Sync {
    async fn get_manifest(&self, tensor_id: TensorId) -> Option<TensorManifest>;
    async fn get_chunk(&self, tensor_id: TensorId, chunk_index: u32) -> Option<TensorChunk>;
    async fn put_tensor(&self, manifest: TensorManifest, data: Vec<u8>) -> Result<(), TensorError>;
}

#[derive(Debug)]
struct StoredTensor {
    manifest: TensorManifest,
    chunks: Vec<TensorChunk>,
}

/// Standalone in-memory [`TensorStore`] implementation for tests and mock workers.
#[derive(Debug, Default, Clone)]
pub struct InMemoryTensorStore {
    inner: Arc<RwLock<HashMap<TensorId, StoredTensor>>>,
}

impl InMemoryTensorStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Convenience helper that chunks, hashes, stores raw bytes, and returns the manifest.
    pub async fn put_bytes(
        &self,
        data: &[u8],
        epoch: u64,
        step: u64,
        layer_name: impl Into<String>,
        dtype: impl Into<String>,
        chunk_size: usize,
    ) -> Result<TensorManifest, TensorError> {
        let (manifest, chunks) = chunk_tensor(data, epoch, step, layer_name, dtype, chunk_size)?;
        let id = manifest.tensor_id;
        self.inner.write().await.insert(
            id,
            StoredTensor {
                manifest: manifest.clone(),
                chunks,
            },
        );
        Ok(manifest)
    }

    pub async fn contains(&self, tensor_id: TensorId) -> bool {
        self.inner.read().await.contains_key(&tensor_id)
    }
}

#[async_trait]
impl TensorStore for InMemoryTensorStore {
    async fn get_manifest(&self, tensor_id: TensorId) -> Option<TensorManifest> {
        self.inner
            .read()
            .await
            .get(&tensor_id)
            .map(|entry| entry.manifest.clone())
    }

    async fn get_chunk(&self, tensor_id: TensorId, chunk_index: u32) -> Option<TensorChunk> {
        self.inner
            .read()
            .await
            .get(&tensor_id)
            .and_then(|entry| entry.chunks.get(chunk_index as usize).cloned())
    }

    async fn put_tensor(&self, manifest: TensorManifest, data: Vec<u8>) -> Result<(), TensorError> {
        manifest.validate(u64::MAX)?;
        let actual_id = TensorId::from_bytes(&data);
        if actual_id != manifest.tensor_id {
            return Err(TensorError::TensorHashMismatch {
                expected: manifest.tensor_id,
                got: actual_id,
            });
        }
        let (_, chunks) = chunk_tensor(
            &data,
            manifest.epoch,
            manifest.step,
            manifest.layer_name.clone(),
            manifest.dtype.clone(),
            manifest.chunk_size as usize,
        )?;
        self.inner
            .write()
            .await
            .insert(manifest.tensor_id, StoredTensor { manifest, chunks });
        Ok(())
    }
}

/// Optional temp-directory/file-backed [`TensorStore`] suitable for large tensors without RAM bloat.
#[derive(Debug, Clone)]
pub struct FileTensorStore {
    root: PathBuf,
    manifests: Arc<RwLock<HashMap<TensorId, TensorManifest>>>,
}

impl FileTensorStore {
    pub fn new(root: impl AsRef<Path>) -> io::Result<Self> {
        let root = root.as_ref().to_path_buf();
        std::fs::create_dir_all(&root)?;
        Ok(Self {
            root,
            manifests: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    fn tensor_path(&self, id: TensorId) -> PathBuf {
        self.root.join(format!("{id}.bin"))
    }
}

#[async_trait]
impl TensorStore for FileTensorStore {
    async fn get_manifest(&self, tensor_id: TensorId) -> Option<TensorManifest> {
        self.manifests.read().await.get(&tensor_id).cloned()
    }

    async fn get_chunk(&self, tensor_id: TensorId, chunk_index: u32) -> Option<TensorChunk> {
        let manifest = self.get_manifest(tensor_id).await?;
        let expected_len = manifest.expected_chunk_len(chunk_index).ok()?;
        let offset = (chunk_index as u64) * (manifest.chunk_size as u64);
        let path = self.tensor_path(tensor_id);

        let mut file = tokio::fs::File::open(path).await.ok()?;
        use tokio::io::{AsyncReadExt, AsyncSeekExt};
        file.seek(io::SeekFrom::Start(offset)).await.ok()?;
        let mut buf = vec![0u8; expected_len];
        file.read_exact(&mut buf).await.ok()?;
        let hash = *blake3::hash(&buf).as_bytes();
        if hash != manifest.chunk_hashes[chunk_index as usize] {
            return None;
        }
        Some(TensorChunk {
            schema_version: TENSOR_SCHEMA_VERSION,
            tensor_id,
            chunk_index,
            sequence: chunk_index as u64,
            offset,
            data: buf,
            chunk_hash: hash,
        })
    }

    async fn put_tensor(&self, manifest: TensorManifest, data: Vec<u8>) -> Result<(), TensorError> {
        manifest.validate(u64::MAX)?;
        let actual_id = TensorId::from_bytes(&data);
        if actual_id != manifest.tensor_id {
            return Err(TensorError::TensorHashMismatch {
                expected: manifest.tensor_id,
                got: actual_id,
            });
        }
        let path = self.tensor_path(manifest.tensor_id);
        let tmp = path.with_extension("bin.tmp");
        tokio::fs::write(&tmp, &data).await?;
        tokio::fs::rename(&tmp, &path).await?;
        self.manifests
            .write()
            .await
            .insert(manifest.tensor_id, manifest);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Wire framing (4-byte BE length + Protobuf envelope) with async throttling
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Message)]
struct TensorRequestWire {
    #[prost(uint32, tag = "1")]
    schema_version: u32,
    #[prost(oneof = "TensorRequestKindWire", tags = "10, 11")]
    kind: Option<TensorRequestKindWire>,
}

#[derive(Clone, PartialEq, Oneof)]
enum TensorRequestKindWire {
    #[prost(bytes = "vec", tag = "10")]
    GetManifest(Vec<u8>),
    #[prost(message, tag = "11")]
    GetChunk(GetChunkWire),
}

#[derive(Clone, PartialEq, Message)]
struct GetChunkWire {
    #[prost(bytes = "vec", tag = "1")]
    tensor_id: Vec<u8>,
    #[prost(uint32, tag = "2")]
    chunk_index: u32,
}

#[derive(Clone, PartialEq, Message)]
struct TensorResponseWire {
    #[prost(uint32, tag = "1")]
    schema_version: u32,
    #[prost(oneof = "TensorResponseKindWire", tags = "10, 11, 12, 13")]
    kind: Option<TensorResponseKindWire>,
}

#[derive(Clone, PartialEq, Oneof)]
enum TensorResponseKindWire {
    #[prost(message, tag = "10")]
    Manifest(TensorManifestWire),
    #[prost(message, tag = "11")]
    Chunk(TensorChunkWire),
    #[prost(bytes = "vec", tag = "12")]
    NotFound(Vec<u8>),
    #[prost(message, tag = "13")]
    Error(TensorErrorWire),
}

#[derive(Clone, PartialEq, Message)]
struct TensorManifestWire {
    #[prost(bytes = "vec", tag = "1")]
    tensor_id: Vec<u8>,
    #[prost(uint64, tag = "2")]
    epoch: u64,
    #[prost(uint64, tag = "3")]
    step: u64,
    #[prost(string, tag = "4")]
    layer_name: String,
    #[prost(string, tag = "5")]
    dtype: String,
    #[prost(uint64, tag = "6")]
    total_size: u64,
    #[prost(uint32, tag = "7")]
    chunk_size: u32,
    #[prost(uint32, tag = "8")]
    chunk_count: u32,
    #[prost(bytes = "vec", repeated, tag = "9")]
    chunk_hashes: Vec<Vec<u8>>,
}

#[derive(Clone, PartialEq, Message)]
struct TensorChunkWire {
    #[prost(bytes = "vec", tag = "1")]
    tensor_id: Vec<u8>,
    #[prost(uint32, tag = "2")]
    chunk_index: u32,
    #[prost(bytes = "vec", tag = "3")]
    data: Vec<u8>,
    #[prost(bytes = "vec", tag = "4")]
    chunk_hash: Vec<u8>,
    #[prost(uint64, tag = "5")]
    sequence: u64,
    #[prost(uint64, tag = "6")]
    offset: u64,
}

#[derive(Clone, PartialEq, Message)]
struct TensorErrorWire {
    #[prost(uint32, tag = "1")]
    code: u32,
    #[prost(string, tag = "2")]
    message: String,
}

fn to_io_err(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn decode_hash32(bytes: &[u8], label: &str) -> io::Result<[u8; 32]> {
    bytes
        .try_into()
        .map_err(|_| to_io_err(format!("{label} must be 32 bytes, got {}", bytes.len())))
}

async fn read_framed<T>(
    io: &mut T,
    max_frame_size: usize,
    limiter: Option<&BandwidthLimiter>,
) -> io::Result<Vec<u8>>
where
    T: AsyncRead + Unpin + Send,
{
    let mut len_buf = [0u8; 4];
    io.read_exact(&mut len_buf).await?;
    let frame_len = u32::from_be_bytes(len_buf) as usize;
    if frame_len == 0 || frame_len > max_frame_size {
        return Err(to_io_err(format!(
            "tensor frame length {frame_len} out of bounds (1..={max_frame_size})"
        )));
    }

    let mut buf = vec![0u8; frame_len];
    let mut offset = 0;
    while offset < frame_len {
        let end = (offset + IO_THROTTLE_SLICE_BYTES).min(frame_len);
        let slice = &mut buf[offset..end];
        if let Some(lim) = limiter {
            lim.acquire(slice.len()).await;
        }
        io.read_exact(slice).await?;
        offset = end;
    }
    Ok(buf)
}

async fn write_framed<T>(
    io: &mut T,
    bytes: &[u8],
    max_frame_size: usize,
    limiter: Option<&BandwidthLimiter>,
) -> io::Result<()>
where
    T: AsyncWrite + Unpin + Send,
{
    if bytes.is_empty() || bytes.len() > max_frame_size {
        return Err(to_io_err(format!(
            "outgoing tensor frame length {} out of bounds (1..={max_frame_size})",
            bytes.len()
        )));
    }

    let len_prefix = (bytes.len() as u32).to_be_bytes();
    io.write_all(&len_prefix).await?;

    let mut offset = 0;
    while offset < bytes.len() {
        let end = (offset + IO_THROTTLE_SLICE_BYTES).min(bytes.len());
        let slice = &bytes[offset..end];
        if let Some(lim) = limiter {
            lim.acquire(slice.len()).await;
        }
        io.write_all(slice).await?;
        offset = end;
    }
    io.flush().await?;
    Ok(())
}

/// `libp2p::request_response::Codec` enforcing frame size caps, schema versions, and bandwidth limits.
#[derive(Debug, Clone)]
pub struct TensorCodec {
    upload_limiter: BandwidthLimiter,
    download_limiter: BandwidthLimiter,
    max_frame_size: usize,
}

impl TensorCodec {
    pub fn new(
        upload_limiter: BandwidthLimiter,
        download_limiter: BandwidthLimiter,
        max_frame_size: usize,
    ) -> Self {
        Self {
            upload_limiter,
            download_limiter,
            max_frame_size: max_frame_size.max(1024),
        }
    }
}

impl Default for TensorCodec {
    fn default() -> Self {
        Self::new(
            BandwidthLimiter::unlimited(),
            BandwidthLimiter::unlimited(),
            DEFAULT_MAX_FRAME_BYTES,
        )
    }
}

impl request_response::Codec for TensorCodec {
    type Protocol = TensorProtocol;
    type Request = TensorRequest;
    type Response = TensorResponse;

    async fn read_request<T>(
        &mut self,
        _protocol: &Self::Protocol,
        io: &mut T,
    ) -> io::Result<Self::Request>
    where
        T: AsyncRead + Unpin + Send,
    {
        // Requests are tiny control frames; still bound strictly to prevent abuse.
        let raw = read_framed(io, self.max_frame_size.min(64 * 1024), None).await?;
        let wire = TensorRequestWire::decode(raw.as_slice())
            .map_err(|err| to_io_err(format!("decode tensor request: {err}")))?;
        if wire.schema_version != TENSOR_SCHEMA_VERSION {
            return Err(to_io_err(format!(
                "unsupported tensor request schema version: {}",
                wire.schema_version
            )));
        }
        match wire.kind {
            Some(TensorRequestKindWire::GetManifest(id)) => Ok(TensorRequest::GetManifest {
                tensor_id: TensorId(decode_hash32(&id, "tensor_id")?),
            }),
            Some(TensorRequestKindWire::GetChunk(req)) => Ok(TensorRequest::GetChunk {
                tensor_id: TensorId(decode_hash32(&req.tensor_id, "tensor_id")?),
                chunk_index: req.chunk_index,
            }),
            None => Err(to_io_err("missing tensor request variant")),
        }
    }

    async fn read_response<T>(
        &mut self,
        _protocol: &Self::Protocol,
        io: &mut T,
    ) -> io::Result<Self::Response>
    where
        T: AsyncRead + Unpin + Send,
    {
        let raw = read_framed(io, self.max_frame_size, Some(&self.download_limiter)).await?;
        let wire = TensorResponseWire::decode(raw.as_slice())
            .map_err(|err| to_io_err(format!("decode tensor response: {err}")))?;
        if wire.schema_version != TENSOR_SCHEMA_VERSION {
            return Err(to_io_err(format!(
                "unsupported tensor response schema version: {}",
                wire.schema_version
            )));
        }
        match wire.kind {
            Some(TensorResponseKindWire::Manifest(m)) => {
                let mut chunk_hashes = Vec::with_capacity(m.chunk_hashes.len());
                for h in m.chunk_hashes {
                    chunk_hashes.push(decode_hash32(&h, "chunk_hash")?);
                }
                Ok(TensorResponse::Manifest(TensorManifest {
                    schema_version: wire.schema_version,
                    tensor_id: TensorId(decode_hash32(&m.tensor_id, "tensor_id")?),
                    epoch: m.epoch,
                    step: m.step,
                    layer_name: m.layer_name,
                    dtype: m.dtype,
                    total_size: m.total_size,
                    chunk_size: m.chunk_size,
                    chunk_count: m.chunk_count,
                    chunk_hashes,
                }))
            }
            Some(TensorResponseKindWire::Chunk(c)) => Ok(TensorResponse::Chunk(TensorChunk {
                schema_version: wire.schema_version,
                tensor_id: TensorId(decode_hash32(&c.tensor_id, "tensor_id")?),
                chunk_index: c.chunk_index,
                sequence: c.sequence,
                offset: c.offset,
                data: c.data,
                chunk_hash: decode_hash32(&c.chunk_hash, "chunk_hash")?,
            })),
            Some(TensorResponseKindWire::NotFound(id)) => Ok(TensorResponse::NotFound {
                tensor_id: TensorId(decode_hash32(&id, "tensor_id")?),
            }),
            Some(TensorResponseKindWire::Error(err)) => Ok(TensorResponse::Error {
                code: err.code,
                message: err.message,
            }),
            None => Err(to_io_err("missing tensor response variant")),
        }
    }

    async fn write_request<T>(
        &mut self,
        _protocol: &Self::Protocol,
        io: &mut T,
        req: Self::Request,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let kind = match req {
            TensorRequest::GetManifest { tensor_id } => {
                TensorRequestKindWire::GetManifest(tensor_id.0.to_vec())
            }
            TensorRequest::GetChunk {
                tensor_id,
                chunk_index,
            } => TensorRequestKindWire::GetChunk(GetChunkWire {
                tensor_id: tensor_id.0.to_vec(),
                chunk_index,
            }),
        };
        let wire = TensorRequestWire {
            schema_version: TENSOR_SCHEMA_VERSION,
            kind: Some(kind),
        };
        write_framed(
            io,
            &wire.encode_to_vec(),
            self.max_frame_size.min(64 * 1024),
            None,
        )
        .await
    }

    async fn write_response<T>(
        &mut self,
        _protocol: &Self::Protocol,
        io: &mut T,
        res: Self::Response,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let kind = match res {
            TensorResponse::Manifest(m) => TensorResponseKindWire::Manifest(TensorManifestWire {
                tensor_id: m.tensor_id.0.to_vec(),
                epoch: m.epoch,
                step: m.step,
                layer_name: m.layer_name,
                dtype: m.dtype,
                total_size: m.total_size,
                chunk_size: m.chunk_size,
                chunk_count: m.chunk_count,
                chunk_hashes: m.chunk_hashes.into_iter().map(|h| h.to_vec()).collect(),
            }),
            TensorResponse::Chunk(c) => TensorResponseKindWire::Chunk(TensorChunkWire {
                tensor_id: c.tensor_id.0.to_vec(),
                chunk_index: c.chunk_index,
                data: c.data,
                chunk_hash: c.chunk_hash.to_vec(),
                sequence: c.sequence,
                offset: c.offset,
            }),
            TensorResponse::NotFound { tensor_id } => {
                TensorResponseKindWire::NotFound(tensor_id.0.to_vec())
            }
            TensorResponse::Error { code, message } => {
                TensorResponseKindWire::Error(TensorErrorWire { code, message })
            }
        };
        let wire = TensorResponseWire {
            schema_version: TENSOR_SCHEMA_VERSION,
            kind: Some(kind),
        };
        write_framed(
            io,
            &wire.encode_to_vec(),
            self.max_frame_size,
            Some(&self.upload_limiter),
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use futures::io::Cursor;
    use libp2p::request_response::Codec;

    use super::*;

    #[test]
    fn chunks_verifies_and_detects_corruption() {
        let payload: Vec<u8> = (0u32..1000).map(|i| (i % 251) as u8).collect();
        let (manifest, mut chunks) =
            chunk_tensor(&payload, 2, 50, "layer.0.weight", "fp16", 300).unwrap();
        assert_eq!(chunks.len(), 4);

        let mut assembler = TensorAssembler::new(manifest.clone(), 1024 * 1024).unwrap();
        // Out-of-order insertion succeeds.
        assert!(!assembler.insert_chunk(chunks[3].clone()).unwrap());
        assert!(!assembler.insert_chunk(chunks[1].clone()).unwrap());
        assert!(!assembler.insert_chunk(chunks[0].clone()).unwrap());

        // Tampered byte must be rejected immediately.
        let mut corrupt = chunks[2].clone();
        corrupt.data[0] ^= 0xFF;
        assert!(matches!(
            assembler.insert_chunk(corrupt),
            Err(TensorError::ChunkHashMismatch { index: 2, .. })
        ));

        // Good chunk completes assembly and matches original bytes + BLAKE3 hash.
        assert!(assembler.insert_chunk(chunks.swap_remove(2)).unwrap());
        let (out_manifest, assembled) = assembler.finalize().unwrap();
        assert_eq!(out_manifest.tensor_id, manifest.tensor_id);
        assert_eq!(assembled, payload);
    }

    #[tokio::test]
    async fn codec_roundtrips_manifest_and_chunk() {
        let payload = vec![7u8; 4096];
        let (manifest, chunks) = chunk_tensor(&payload, 1, 10, "w", "bf16", 1024).unwrap();
        let proto = StreamProtocol::new(TENSOR_PROTOCOL_NAME);
        let mut codec = TensorCodec::default();

        let mut req_buf = Vec::new();
        let req = TensorRequest::GetChunk {
            tensor_id: manifest.tensor_id,
            chunk_index: 2,
        };
        codec
            .write_request(&proto, &mut Cursor::new(&mut req_buf), req.clone())
            .await
            .unwrap();
        let read_req = codec
            .read_request(&proto, &mut Cursor::new(&req_buf))
            .await
            .unwrap();
        assert_eq!(read_req, req);

        let mut res_buf = Vec::new();
        let res = TensorResponse::Chunk(chunks[2].clone());
        codec
            .write_response(&proto, &mut Cursor::new(&mut res_buf), res.clone())
            .await
            .unwrap();
        let read_res = codec
            .read_response(&proto, &mut Cursor::new(&res_buf))
            .await
            .unwrap();
        assert_eq!(read_res, res);
    }

    #[tokio::test]
    async fn file_tensor_store_serves_verified_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let store = FileTensorStore::new(dir.path()).unwrap();
        let payload: Vec<u8> = (0..5000).map(|i| (i % 199) as u8).collect();
        let (manifest, _) = chunk_tensor(&payload, 4, 200, "fc1", "fp32", 1200).unwrap();
        store
            .put_tensor(manifest.clone(), payload.clone())
            .await
            .unwrap();

        let mut assembler = TensorAssembler::new(manifest.clone(), 1024 * 1024).unwrap();
        for idx in 0..manifest.chunk_count {
            let chunk = store.get_chunk(manifest.tensor_id, idx).await.unwrap();
            assembler.insert_chunk(chunk).unwrap();
        }
        let (_, assembled) = assembler.finalize().unwrap();
        assert_eq!(assembled, payload);
    }

    #[test]
    fn transfer_checkpoint_tracks_contiguous_offset_for_resume() {
        let payload = vec![1u8; 2500];
        let (manifest, _) = chunk_tensor(&payload, 1, 1, "l0", "fp32", 1000).unwrap();
        let mut cp = TransferCheckpoint::new(&manifest);
        assert_eq!(cp.next_missing_chunk(), Some(0));
        assert_eq!(cp.verified_offset, 0);

        // Mark chunk 2 before 0/1: contiguous offset stays 0.
        cp.mark_verified(2);
        assert_eq!(cp.verified_offset, 0);
        assert_eq!(cp.next_missing_chunk(), Some(0));

        cp.mark_verified(0);
        assert_eq!(cp.verified_offset, 1000);
        assert_eq!(cp.next_missing_chunk(), Some(1));

        cp.mark_verified(1);
        assert_eq!(cp.verified_offset, 2500);
        assert_eq!(cp.next_missing_chunk(), None);
        assert!((cp.progress_ratio() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn multi_origin_shard_router_distributes_and_respects_pins() {
        let o1 = libp2p::PeerId::random();
        let o2 = libp2p::PeerId::random();
        let o3 = libp2p::PeerId::random();
        let mut router = ShardRouter::new(vec![o1, o2, o3]);

        let layers: Vec<String> = (0..60).map(|i| format!("model.layers.{i}.proj")).collect();
        let plan = router.shard_plan(layers.iter().map(String::as_str));
        assert_eq!(plan.len(), 60);
        let used: std::collections::HashSet<_> = plan.values().copied().collect();
        assert!(used.len() >= 2, "expected sharding across multiple origins");

        router.pin_layer("model.layers.0.proj", o2);
        assert_eq!(router.select_origin("model.layers.0.proj"), Some(o2));
    }
}
