//! Out-of-band binary tensor and weight-refit transport plane.
//!
//! Provides:
//! * [`TransportBackend`]: object-safe async transport abstraction;
//! * [`TcpTransportBackend`] / [`TcpTransportServer`]: real local/LAN TCP
//!   binary `MGXF` v1 streaming with SHA-256 verification and `TransferAck`;
//! * [`UdsTransportBackend`] / [`UdsTransportServer`]: real local Unix Domain
//!   Socket binary `MGXF` v1 streaming;
//! * [`MooncakeFfiDriver`] / [`MooncakeTransport`] and [`NixlFfiDriver`] /
//!   [`NixlTransport`]: pluggable FFI boundary traits for multi-node
//!   InfiniBand/RoCE GPUDirect RDMA fabrics (deferred to physical RDMA
//!   clusters, cleanly testable via in-process mock drivers).

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use mega_cp_protocol::transfer::{
    read_transfer_frame, sha256_hex, write_transfer_frame, TransferAckMeta, TransferCodecError,
    TransferFrame, TransferKind, MAX_TRANSFER_PAYLOAD_BYTES,
};
use serde::{Deserialize, Serialize};
use tokio::net::{TcpListener, TcpStream, UnixListener, UnixStream};
use tokio::time::timeout;

/// Boxed future type keeping [`TransportBackend`] object-safe with zero extra deps.
pub type TransportFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportCapabilities {
    pub supports_tcp: bool,
    pub supports_uds: bool,
    pub supports_rdma: bool,
    pub supports_gpu_direct: bool,
    pub zero_copy: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "scheme", content = "address", rename_all = "snake_case")]
pub enum TransportEndpoint {
    Tcp(String),
    Unix(PathBuf),
    External { scheme: String, uri: String },
}

impl TransportEndpoint {
    pub fn display_uri(&self) -> String {
        match self {
            Self::Tcp(addr) => format!("tcp://{addr}"),
            Self::Unix(path) => format!("unix://{}", path.display()),
            Self::External { scheme, uri } => format!("{scheme}://{uri}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferReceipt {
    pub transfer_id: String,
    pub endpoint: String,
    pub bytes_transferred: u64,
    pub sha256: String,
    pub elapsed_ms: f64,
    pub backend: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportError {
    InvalidEndpoint(String),
    Io(String),
    Protocol(String),
    RemoteRejected(String),
    Timeout(String),
    UnsupportedHardware(String),
}

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidEndpoint(msg) => write!(f, "invalid transport endpoint: {msg}"),
            Self::Io(msg) => write!(f, "transport I/O error: {msg}"),
            Self::Protocol(msg) => write!(f, "transport protocol error: {msg}"),
            Self::RemoteRejected(msg) => write!(f, "remote receiver rejected transfer: {msg}"),
            Self::Timeout(msg) => write!(f, "transport timeout: {msg}"),
            Self::UnsupportedHardware(msg) => write!(f, "hardware transport unavailable: {msg}"),
        }
    }
}

impl std::error::Error for TransportError {}

impl From<TransferCodecError> for TransportError {
    fn from(err: TransferCodecError) -> Self {
        match err {
            TransferCodecError::Io(e) => Self::Io(e.to_string()),
            other => Self::Protocol(other.to_string()),
        }
    }
}

/// Async out-of-band binary tensor transfer backend trait.
pub trait TransportBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn capabilities(&self) -> TransportCapabilities;
    fn send_frame<'a>(
        &'a self,
        endpoint: &'a TransportEndpoint,
        frame: &'a TransferFrame,
    ) -> TransportFuture<'a, Result<TransferReceipt, TransportError>>;
}

fn transfer_id_of(frame: &TransferFrame) -> String {
    frame
        .metadata
        .get("transfer_id")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string()
}

fn parse_ack_receipt(
    ack_frame: TransferFrame,
    expected_id: &str,
    expected_sha: &str,
    endpoint: &TransportEndpoint,
    elapsed_ms: f64,
    backend: &str,
) -> Result<TransferReceipt, TransportError> {
    if ack_frame.kind != TransferKind::TransferAck {
        return Err(TransportError::Protocol(format!(
            "expected TransferAck, got {:?}",
            ack_frame.kind
        )));
    }
    let ack: TransferAckMeta = serde_json::from_value(ack_frame.metadata)
        .map_err(|e| TransportError::Protocol(format!("invalid TransferAck metadata: {e}")))?;
    if !ack.ok {
        return Err(TransportError::RemoteRejected(
            ack.error.unwrap_or_else(|| "receiver returned ok=false".into()),
        ));
    }
    if ack.transfer_id != expected_id {
        return Err(TransportError::Protocol(format!(
            "ack transfer_id mismatch: expected {expected_id}, got {}",
            ack.transfer_id
        )));
    }
    if ack.payload_sha256 != expected_sha {
        return Err(TransportError::Protocol(format!(
            "ack sha256 mismatch: expected {expected_sha}, got {}",
            ack.payload_sha256
        )));
    }
    Ok(TransferReceipt {
        transfer_id: ack.transfer_id,
        endpoint: endpoint.display_uri(),
        bytes_transferred: ack.bytes_received,
        sha256: ack.payload_sha256,
        elapsed_ms,
        backend: backend.to_string(),
    })
}

async fn handle_incoming_stream<S>(
    mut stream: S,
    max_payload_bytes: usize,
) -> Result<TransferFrame, TransportError>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    match read_transfer_frame(&mut stream, max_payload_bytes).await {
        Ok(frame) => {
            let transfer_id = transfer_id_of(&frame);
            let digest = sha256_hex(&frame.payload);
            let ack = TransferFrame::ack(TransferAckMeta {
                transfer_id,
                ok: true,
                bytes_received: frame.payload.len() as u64,
                payload_sha256: digest,
                error: None,
            });
            write_transfer_frame(&mut stream, &ack).await?;
            Ok(frame)
        }
        Err(err) => {
            let ack = TransferFrame::ack(TransferAckMeta {
                transfer_id: String::new(),
                ok: false,
                bytes_received: 0,
                payload_sha256: String::new(),
                error: Some(err.to_string()),
            });
            let _ = write_transfer_frame(&mut stream, &ack).await;
            Err(err.into())
        }
    }
}

// ---------------------------------------------------------------------------
// Real TCP out-of-band transport backend & server
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TcpTransportBackend {
    io_timeout: Duration,
    max_payload_bytes: usize,
}

impl Default for TcpTransportBackend {
    fn default() -> Self {
        Self::new(Duration::from_secs(30), MAX_TRANSFER_PAYLOAD_BYTES)
    }
}

impl TcpTransportBackend {
    pub fn new(io_timeout: Duration, max_payload_bytes: usize) -> Self {
        Self {
            io_timeout,
            max_payload_bytes,
        }
    }
}

impl TransportBackend for TcpTransportBackend {
    fn name(&self) -> &'static str {
        "tcp"
    }

    fn capabilities(&self) -> TransportCapabilities {
        TransportCapabilities {
            supports_tcp: true,
            supports_uds: false,
            supports_rdma: false,
            supports_gpu_direct: false,
            zero_copy: false,
        }
    }

    fn send_frame<'a>(
        &'a self,
        endpoint: &'a TransportEndpoint,
        frame: &'a TransferFrame,
    ) -> TransportFuture<'a, Result<TransferReceipt, TransportError>> {
        Box::pin(async move {
            let addr = match endpoint {
                TransportEndpoint::Tcp(addr) => addr.as_str(),
                other => {
                    return Err(TransportError::InvalidEndpoint(format!(
                        "TcpTransportBackend requires tcp endpoint, got {}",
                        other.display_uri()
                    )));
                }
            };
            let started = Instant::now();
            let expected_id = transfer_id_of(frame);
            let expected_sha = sha256_hex(&frame.payload);
            let work = async {
                let mut stream = TcpStream::connect(addr)
                    .await
                    .map_err(|e| TransportError::Io(format!("tcp connect {addr}: {e}")))?;
                write_transfer_frame(&mut stream, frame).await?;
                let ack = read_transfer_frame(&mut stream, self.max_payload_bytes).await?;
                Ok::<TransferFrame, TransportError>(ack)
            };
            let ack = timeout(self.io_timeout, work)
                .await
                .map_err(|_| TransportError::Timeout(format!("tcp transfer to {addr} timed out")))??;
            parse_ack_receipt(
                ack,
                &expected_id,
                &expected_sha,
                endpoint,
                started.elapsed().as_secs_f64() * 1000.0,
                self.name(),
            )
        })
    }
}

/// Real async TCP receiver for `MGXF` v1 out-of-band tensor/weight frames.
pub struct TcpTransportServer {
    listener: TcpListener,
    max_payload_bytes: usize,
}

impl TcpTransportServer {
    pub async fn bind(addr: &str) -> Result<Self, TransportError> {
        let listener = TcpListener::bind(addr)
            .await
            .map_err(|e| TransportError::Io(format!("tcp bind {addr}: {e}")))?;
        Ok(Self {
            listener,
            max_payload_bytes: MAX_TRANSFER_PAYLOAD_BYTES,
        })
    }

    pub fn local_addr(&self) -> Result<String, TransportError> {
        self.listener
            .local_addr()
            .map(|a| a.to_string())
            .map_err(|e| TransportError::Io(e.to_string()))
    }

    pub async fn accept_one(&self) -> Result<TransferFrame, TransportError> {
        let (stream, _) = self
            .listener
            .accept()
            .await
            .map_err(|e| TransportError::Io(format!("tcp accept: {e}")))?;
        handle_incoming_stream(stream, self.max_payload_bytes).await
    }
}

// ---------------------------------------------------------------------------
// Real Unix Domain Socket (UDS) out-of-band transport backend & server
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct UdsTransportBackend {
    io_timeout: Duration,
    max_payload_bytes: usize,
}

impl Default for UdsTransportBackend {
    fn default() -> Self {
        Self::new(Duration::from_secs(30), MAX_TRANSFER_PAYLOAD_BYTES)
    }
}

impl UdsTransportBackend {
    pub fn new(io_timeout: Duration, max_payload_bytes: usize) -> Self {
        Self {
            io_timeout,
            max_payload_bytes,
        }
    }
}

impl TransportBackend for UdsTransportBackend {
    fn name(&self) -> &'static str {
        "uds"
    }

    fn capabilities(&self) -> TransportCapabilities {
        TransportCapabilities {
            supports_tcp: false,
            supports_uds: true,
            supports_rdma: false,
            supports_gpu_direct: false,
            zero_copy: false,
        }
    }

    fn send_frame<'a>(
        &'a self,
        endpoint: &'a TransportEndpoint,
        frame: &'a TransferFrame,
    ) -> TransportFuture<'a, Result<TransferReceipt, TransportError>> {
        Box::pin(async move {
            let path = match endpoint {
                TransportEndpoint::Unix(path) => path.as_path(),
                other => {
                    return Err(TransportError::InvalidEndpoint(format!(
                        "UdsTransportBackend requires unix endpoint, got {}",
                        other.display_uri()
                    )));
                }
            };
            let started = Instant::now();
            let expected_id = transfer_id_of(frame);
            let expected_sha = sha256_hex(&frame.payload);
            let work = async {
                let mut stream = UnixStream::connect(path)
                    .await
                    .map_err(|e| TransportError::Io(format!("uds connect {}: {e}", path.display())))?;
                write_transfer_frame(&mut stream, frame).await?;
                let ack = read_transfer_frame(&mut stream, self.max_payload_bytes).await?;
                Ok::<TransferFrame, TransportError>(ack)
            };
            let ack = timeout(self.io_timeout, work).await.map_err(|_| {
                TransportError::Timeout(format!("uds transfer to {} timed out", path.display()))
            })??;
            parse_ack_receipt(
                ack,
                &expected_id,
                &expected_sha,
                endpoint,
                started.elapsed().as_secs_f64() * 1000.0,
                self.name(),
            )
        })
    }
}

/// Real async Unix Domain Socket receiver for `MGXF` v1 frames.
pub struct UdsTransportServer {
    listener: UnixListener,
    path: PathBuf,
    max_payload_bytes: usize,
}

impl UdsTransportServer {
    pub fn bind(path: impl AsRef<Path>) -> Result<Self, TransportError> {
        let path = path.as_ref().to_path_buf();
        if path.exists() {
            let _ = std::fs::remove_file(&path);
        }
        let listener = UnixListener::bind(&path)
            .map_err(|e| TransportError::Io(format!("uds bind {}: {e}", path.display())))?;
        Ok(Self {
            listener,
            path,
            max_payload_bytes: MAX_TRANSFER_PAYLOAD_BYTES,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub async fn accept_one(&self) -> Result<TransferFrame, TransportError> {
        let (stream, _) = self
            .listener
            .accept()
            .await
            .map_err(|e| TransportError::Io(format!("uds accept: {e}")))?;
        handle_incoming_stream(stream, self.max_payload_bytes).await
    }
}

impl Drop for UdsTransportServer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

// ---------------------------------------------------------------------------
// Pluggable Mooncake & NIXL FFI boundary traits (cluster RDMA roadmap)
// ---------------------------------------------------------------------------

/// Low-level FFI boundary for a native Mooncake Transfer Engine driver.
pub trait MooncakeFfiDriver: Send + Sync {
    fn is_available(&self) -> bool;
    fn put_bytes(
        &self,
        segment_uri: &str,
        key: &str,
        payload: &[u8],
    ) -> Result<u64, TransportError>;
}

/// Default placeholder driver on hosts without native `libmooncake_transfer_engine`.
#[derive(Debug, Default, Clone, Copy)]
pub struct UnlinkedMooncakeDriver;

impl MooncakeFfiDriver for UnlinkedMooncakeDriver {
    fn is_available(&self) -> bool {
        false
    }

    fn put_bytes(
        &self,
        segment_uri: &str,
        _key: &str,
        _payload: &[u8],
    ) -> Result<u64, TransportError> {
        Err(TransportError::UnsupportedHardware(format!(
            "Mooncake Transfer Engine native FFI library is not linked on this host (target {segment_uri}); \
             use TcpTransportBackend/UdsTransportBackend locally or attach RDMA cluster driver"
        )))
    }
}

/// Pluggable [`TransportBackend`] backed by a [`MooncakeFfiDriver`].
pub struct MooncakeTransport<D: MooncakeFfiDriver = UnlinkedMooncakeDriver> {
    driver: Arc<D>,
}

impl MooncakeTransport<UnlinkedMooncakeDriver> {
    pub fn unlinked() -> Self {
        Self {
            driver: Arc::new(UnlinkedMooncakeDriver),
        }
    }
}

impl<D: MooncakeFfiDriver> MooncakeTransport<D> {
    pub fn with_driver(driver: Arc<D>) -> Self {
        Self { driver }
    }

    pub fn is_available(&self) -> bool {
        self.driver.is_available()
    }
}

impl<D: MooncakeFfiDriver + 'static> TransportBackend for MooncakeTransport<D> {
    fn name(&self) -> &'static str {
        "mooncake"
    }

    fn capabilities(&self) -> TransportCapabilities {
        TransportCapabilities {
            supports_tcp: true,
            supports_uds: false,
            supports_rdma: true,
            supports_gpu_direct: true,
            zero_copy: true,
        }
    }

    fn send_frame<'a>(
        &'a self,
        endpoint: &'a TransportEndpoint,
        frame: &'a TransferFrame,
    ) -> TransportFuture<'a, Result<TransferReceipt, TransportError>> {
        Box::pin(async move {
            let uri = match endpoint {
                TransportEndpoint::External { scheme, uri } if scheme == "mooncake" => uri.as_str(),
                other => {
                    return Err(TransportError::InvalidEndpoint(format!(
                        "MooncakeTransport requires mooncake:// endpoint, got {}",
                        other.display_uri()
                    )));
                }
            };
            let started = Instant::now();
            let transfer_id = transfer_id_of(frame);
            let digest = sha256_hex(&frame.payload);
            let bytes = self.driver.put_bytes(uri, &transfer_id, &frame.payload)?;
            Ok(TransferReceipt {
                transfer_id,
                endpoint: endpoint.display_uri(),
                bytes_transferred: bytes,
                sha256: digest,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                backend: self.name().to_string(),
            })
        })
    }
}

/// Low-level FFI boundary for a native NVIDIA NIXL (UCX / GPUDirect RDMA) driver.
pub trait NixlFfiDriver: Send + Sync {
    fn is_available(&self) -> bool;
    fn xfer_write(
        &self,
        remote_agent_uri: &str,
        transfer_id: &str,
        payload: &[u8],
    ) -> Result<u64, TransportError>;
}

/// Default placeholder driver on hosts without native `libnixl`.
#[derive(Debug, Default, Clone, Copy)]
pub struct UnlinkedNixlDriver;

impl NixlFfiDriver for UnlinkedNixlDriver {
    fn is_available(&self) -> bool {
        false
    }

    fn xfer_write(
        &self,
        remote_agent_uri: &str,
        _transfer_id: &str,
        _payload: &[u8],
    ) -> Result<u64, TransportError> {
        Err(TransportError::UnsupportedHardware(format!(
            "NIXL native FFI library is not linked on this host (target {remote_agent_uri}); \
             use TcpTransportBackend/UdsTransportBackend locally or attach UCX/RDMA cluster driver"
        )))
    }
}

/// Pluggable [`TransportBackend`] backed by a [`NixlFfiDriver`].
pub struct NixlTransport<D: NixlFfiDriver = UnlinkedNixlDriver> {
    driver: Arc<D>,
}

impl NixlTransport<UnlinkedNixlDriver> {
    pub fn unlinked() -> Self {
        Self {
            driver: Arc::new(UnlinkedNixlDriver),
        }
    }
}

impl<D: NixlFfiDriver> NixlTransport<D> {
    pub fn with_driver(driver: Arc<D>) -> Self {
        Self { driver }
    }

    pub fn is_available(&self) -> bool {
        self.driver.is_available()
    }
}

impl<D: NixlFfiDriver + 'static> TransportBackend for NixlTransport<D> {
    fn name(&self) -> &'static str {
        "nixl"
    }

    fn capabilities(&self) -> TransportCapabilities {
        TransportCapabilities {
            supports_tcp: true,
            supports_uds: false,
            supports_rdma: true,
            supports_gpu_direct: true,
            zero_copy: true,
        }
    }

    fn send_frame<'a>(
        &'a self,
        endpoint: &'a TransportEndpoint,
        frame: &'a TransferFrame,
    ) -> TransportFuture<'a, Result<TransferReceipt, TransportError>> {
        Box::pin(async move {
            let uri = match endpoint {
                TransportEndpoint::External { scheme, uri } if scheme == "nixl" => uri.as_str(),
                other => {
                    return Err(TransportError::InvalidEndpoint(format!(
                        "NixlTransport requires nixl:// endpoint, got {}",
                        other.display_uri()
                    )));
                }
            };
            let started = Instant::now();
            let transfer_id = transfer_id_of(frame);
            let digest = sha256_hex(&frame.payload);
            let bytes = self.driver.xfer_write(uri, &transfer_id, &frame.payload)?;
            Ok(TransferReceipt {
                transfer_id,
                endpoint: endpoint.display_uri(),
                bytes_transferred: bytes,
                sha256: digest,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                backend: self.name().to_string(),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[tokio::test]
    async fn tcp_transport_streams_verified_weight_chunk() {
        let server = TcpTransportServer::bind("127.0.0.1:0").await.unwrap();
        let addr = server.local_addr().unwrap();
        let rx_task = tokio::spawn(async move { server.accept_one().await.unwrap() });

        let payload = vec![42u8; 4096];
        let frame = TransferFrame::new_weight_chunk(
            "tcp-w1",
            7,
            "model.layers.0.mlp.down_proj.weight",
            vec![64, 32],
            "bfloat16",
            0,
            payload.clone(),
        );
        let backend = TcpTransportBackend::default();
        let receipt = backend
            .send_frame(&TransportEndpoint::Tcp(addr), &frame)
            .await
            .unwrap();
        assert_eq!(receipt.transfer_id, "tcp-w1");
        assert_eq!(receipt.bytes_transferred, 4096);
        assert_eq!(receipt.sha256, sha256_hex(&payload));
        assert_eq!(receipt.backend, "tcp");

        let received = rx_task.await.unwrap();
        assert_eq!(received.payload, payload);
    }

    #[tokio::test]
    async fn uds_transport_streams_verified_kv_block() {
        let sock_path = std::env::temp_dir().join(format!(
            "megacp-uds-test-{}-{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let server = UdsTransportServer::bind(&sock_path).unwrap();
        let endpoint = TransportEndpoint::Unix(sock_path.clone());
        let rx_task = tokio::spawn(async move { server.accept_one().await.unwrap() });

        let payload = vec![9u8; 2048];
        let frame = TransferFrame::new_kv_block(
            "uds-kv-1",
            1,
            "layer0.k_block_0",
            vec![16, 64],
            "float16",
            payload.clone(),
        );
        let backend = UdsTransportBackend::default();
        let receipt = backend.send_frame(&endpoint, &frame).await.unwrap();
        assert_eq!(receipt.bytes_transferred, 2048);
        assert_eq!(receipt.backend, "uds");

        let received = rx_task.await.unwrap();
        assert_eq!(received.payload, payload);
    }

    struct MockFfiDriver {
        captured: Mutex<Vec<(String, String, Vec<u8>)>>,
    }

    impl MooncakeFfiDriver for MockFfiDriver {
        fn is_available(&self) -> bool {
            true
        }

        fn put_bytes(
            &self,
            segment_uri: &str,
            key: &str,
            payload: &[u8],
        ) -> Result<u64, TransportError> {
            self.captured
                .lock()
                .unwrap()
                .push((segment_uri.to_string(), key.to_string(), payload.to_vec()));
            Ok(payload.len() as u64)
        }
    }

    impl NixlFfiDriver for MockFfiDriver {
        fn is_available(&self) -> bool {
            true
        }

        fn xfer_write(
            &self,
            remote_agent_uri: &str,
            transfer_id: &str,
            payload: &[u8],
        ) -> Result<u64, TransportError> {
            self.captured.lock().unwrap().push((
                remote_agent_uri.to_string(),
                transfer_id.to_string(),
                payload.to_vec(),
            ));
            Ok(payload.len() as u64)
        }
    }

    #[tokio::test]
    async fn mooncake_and_nixl_ffi_boundaries_fail_cleanly_unlinked_and_work_with_driver() {
        let frame = TransferFrame::new_weight_chunk(
            "rdma-1",
            2,
            "w",
            vec![4],
            "float32",
            0,
            vec![1, 2, 3, 4],
        );

        let mc_unlinked = MooncakeTransport::unlinked();
        assert!(!mc_unlinked.is_available());
        let err = mc_unlinked
            .send_frame(
                &TransportEndpoint::External {
                    scheme: "mooncake".into(),
                    uri: "node1:50051".into(),
                },
                &frame,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, TransportError::UnsupportedHardware(_)));

        let nixl_unlinked = NixlTransport::unlinked();
        assert!(!nixl_unlinked.is_available());
        let err = nixl_unlinked
            .send_frame(
                &TransportEndpoint::External {
                    scheme: "nixl".into(),
                    uri: "agent-0".into(),
                },
                &frame,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, TransportError::UnsupportedHardware(_)));

        let driver = Arc::new(MockFfiDriver {
            captured: Mutex::new(Vec::new()),
        });
        let mc = MooncakeTransport::with_driver(Arc::clone(&driver));
        let receipt = mc
            .send_frame(
                &TransportEndpoint::External {
                    scheme: "mooncake".into(),
                    uri: "node1:50051".into(),
                },
                &frame,
            )
            .await
            .unwrap();
        assert_eq!(receipt.bytes_transferred, 4);

        let nixl = NixlTransport::with_driver(Arc::clone(&driver));
        let receipt = nixl
            .send_frame(
                &TransportEndpoint::External {
                    scheme: "nixl".into(),
                    uri: "agent-0".into(),
                },
                &frame,
            )
            .await
            .unwrap();
        assert_eq!(receipt.bytes_transferred, 4);
        assert_eq!(driver.captured.lock().unwrap().len(), 2);
    }
}
