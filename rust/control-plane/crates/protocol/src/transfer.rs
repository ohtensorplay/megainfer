//! Out-of-band binary tensor and weight-refit transfer framing (`MGXF` v1).
//!
//! Frame layout (20-byte big-endian header):
//! `b"MGXF" | version:u8 = 1 | kind:u8 | flags:u16 BE | meta_len:u32 BE | payload_len:u64 BE | meta_json | payload_bytes`.
//!
//! Every data frame carries a SHA-256 hex digest in its metadata so receivers
//! reject corrupted payloads before applying weights or KV blocks.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub const TRANSFER_MAGIC: [u8; 4] = *b"MGXF";
pub const TRANSFER_VERSION: u8 = 1;
pub const TRANSFER_HEADER_LEN: usize = 20;
pub const MAX_TRANSFER_META_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_TRANSFER_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransferKind {
    TensorPayload = 1,
    WeightChunk = 2,
    KvBlock = 3,
    TransferAck = 4,
    TransferError = 5,
}

impl TransferKind {
    pub fn from_u8(value: u8) -> Option<Self> {
        Some(match value {
            1 => Self::TensorPayload,
            2 => Self::WeightChunk,
            3 => Self::KvBlock,
            4 => Self::TransferAck,
            5 => Self::TransferError,
            _ => return None,
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TransferCodecError {
    #[error("short transfer header: got {got}, need {TRANSFER_HEADER_LEN}")]
    ShortHeader { got: usize },
    #[error("bad transfer magic, expected MGXF")]
    BadMagic,
    #[error("unsupported transfer version {0}")]
    BadVersion(u8),
    #[error("unknown transfer kind {0}")]
    UnknownKind(u8),
    #[error("transfer metadata too large: {0} bytes")]
    MetaTooLarge(usize),
    #[error("transfer payload too large: {0} bytes")]
    PayloadTooLarge(usize),
    #[error("payload checksum mismatch: expected {expected}, got {actual}")]
    ChecksumMismatch { expected: String, actual: String },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON metadata error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, TransferCodecError>;

/// Compute lowercase hex SHA-256 digest of a raw byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Metadata carried alongside a `WeightChunk`, `TensorPayload`, or `KvBlock`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorTransferMeta {
    pub transfer_id: String,
    pub version: u64,
    pub tensor_name: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    #[serde(default)]
    pub byte_offset: u64,
    pub byte_len: u64,
    pub payload_sha256: String,
    #[serde(default)]
    pub extra: Value,
}

/// Receiver acknowledgement returned after validating one `TransferFrame`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferAckMeta {
    pub transfer_id: String,
    pub ok: bool,
    pub bytes_received: u64,
    pub payload_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// One complete out-of-band transfer frame.
#[derive(Debug, Clone, PartialEq)]
pub struct TransferFrame {
    pub kind: TransferKind,
    pub flags: u16,
    pub metadata: Value,
    pub payload: Vec<u8>,
}

impl TransferFrame {
    /// Construct a self-verifying `WeightChunk` frame with automatic SHA-256.
    pub fn new_weight_chunk(
        transfer_id: impl Into<String>,
        version: u64,
        tensor_name: impl Into<String>,
        shape: Vec<u64>,
        dtype: impl Into<String>,
        byte_offset: u64,
        payload: Vec<u8>,
    ) -> Self {
        let meta = TensorTransferMeta {
            transfer_id: transfer_id.into(),
            version,
            tensor_name: tensor_name.into(),
            shape,
            dtype: dtype.into(),
            byte_offset,
            byte_len: payload.len() as u64,
            payload_sha256: sha256_hex(&payload),
            extra: Value::Null,
        };
        Self {
            kind: TransferKind::WeightChunk,
            flags: 0,
            metadata: serde_json::to_value(meta).expect("TensorTransferMeta serializes"),
            payload,
        }
    }

    /// Construct a `KvBlock` transfer frame with automatic SHA-256.
    pub fn new_kv_block(
        transfer_id: impl Into<String>,
        version: u64,
        block_name: impl Into<String>,
        shape: Vec<u64>,
        dtype: impl Into<String>,
        payload: Vec<u8>,
    ) -> Self {
        let meta = TensorTransferMeta {
            transfer_id: transfer_id.into(),
            version,
            tensor_name: block_name.into(),
            shape,
            dtype: dtype.into(),
            byte_offset: 0,
            byte_len: payload.len() as u64,
            payload_sha256: sha256_hex(&payload),
            extra: Value::Null,
        };
        Self {
            kind: TransferKind::KvBlock,
            flags: 0,
            metadata: serde_json::to_value(meta).expect("TensorTransferMeta serializes"),
            payload,
        }
    }

    /// Construct a `TransferAck` response frame.
    pub fn ack(ack: TransferAckMeta) -> Self {
        Self {
            kind: TransferKind::TransferAck,
            flags: 0,
            metadata: serde_json::to_value(ack).expect("TransferAckMeta serializes"),
            payload: Vec::new(),
        }
    }

    /// Verify `metadata["payload_sha256"]` against `self.payload` when present.
    pub fn verify_payload_checksum(&self) -> Result<String> {
        let actual = sha256_hex(&self.payload);
        if let Some(expected) = self.metadata.get("payload_sha256").and_then(Value::as_str) {
            if !expected.is_empty() && expected != actual {
                return Err(TransferCodecError::ChecksumMismatch {
                    expected: expected.to_string(),
                    actual,
                });
            }
        }
        Ok(actual)
    }

    /// Serialize into a contiguous `MGXF` v1 binary buffer.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let meta_bytes = serde_json::to_vec(&self.metadata)?;
        if meta_bytes.len() > MAX_TRANSFER_META_BYTES {
            return Err(TransferCodecError::MetaTooLarge(meta_bytes.len()));
        }
        if self.payload.len() > MAX_TRANSFER_PAYLOAD_BYTES {
            return Err(TransferCodecError::PayloadTooLarge(self.payload.len()));
        }
        let mut out =
            Vec::with_capacity(TRANSFER_HEADER_LEN + meta_bytes.len() + self.payload.len());
        out.extend_from_slice(&TRANSFER_MAGIC);
        out.push(TRANSFER_VERSION);
        out.push(self.kind as u8);
        out.extend_from_slice(&self.flags.to_be_bytes());
        out.extend_from_slice(&(meta_bytes.len() as u32).to_be_bytes());
        out.extend_from_slice(&(self.payload.len() as u64).to_be_bytes());
        out.extend_from_slice(&meta_bytes);
        out.extend_from_slice(&self.payload);
        Ok(out)
    }
}

/// Write one `MGXF` v1 frame to an async stream.
pub async fn write_transfer_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    frame: &TransferFrame,
) -> Result<()> {
    let encoded = frame.encode()?;
    writer.write_all(&encoded).await?;
    writer.flush().await?;
    Ok(())
}

/// Read and verify one `MGXF` v1 frame from an async stream.
pub async fn read_transfer_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> Result<TransferFrame> {
    let mut header = [0u8; TRANSFER_HEADER_LEN];
    reader.read_exact(&mut header).await?;
    if header[0..4] != TRANSFER_MAGIC {
        return Err(TransferCodecError::BadMagic);
    }
    if header[4] != TRANSFER_VERSION {
        return Err(TransferCodecError::BadVersion(header[4]));
    }
    let kind =
        TransferKind::from_u8(header[5]).ok_or(TransferCodecError::UnknownKind(header[5]))?;
    let flags = u16::from_be_bytes([header[6], header[7]]);
    let meta_len = u32::from_be_bytes([header[8], header[9], header[10], header[11]]) as usize;
    let payload_len = u64::from_be_bytes([
        header[12], header[13], header[14], header[15], header[16], header[17], header[18],
        header[19],
    ]) as usize;

    if meta_len > MAX_TRANSFER_META_BYTES {
        return Err(TransferCodecError::MetaTooLarge(meta_len));
    }
    if payload_len > max_payload_bytes.min(MAX_TRANSFER_PAYLOAD_BYTES) {
        return Err(TransferCodecError::PayloadTooLarge(payload_len));
    }

    let mut meta_bytes = vec![0u8; meta_len];
    reader.read_exact(&mut meta_bytes).await?;
    let metadata: Value = serde_json::from_slice(&meta_bytes)?;

    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        reader.read_exact(&mut payload).await?;
    }

    let frame = TransferFrame {
        kind,
        flags,
        metadata,
        payload,
    };
    if matches!(
        frame.kind,
        TransferKind::TensorPayload | TransferKind::WeightChunk | TransferKind::KvBlock
    ) {
        frame.verify_payload_checksum()?;
    }
    Ok(frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn transfer_frame_round_trips_and_rejects_corruption() {
        let frame = TransferFrame::new_weight_chunk(
            "xfer-1",
            4,
            "layers.0.q_proj.weight",
            vec![16, 16],
            "bfloat16",
            0,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
        );
        let mut wire = Vec::new();
        write_transfer_frame(&mut wire, &frame).await.unwrap();

        let mut cursor = std::io::Cursor::new(wire.clone());
        let decoded = read_transfer_frame(&mut cursor, MAX_TRANSFER_PAYLOAD_BYTES)
            .await
            .unwrap();
        assert_eq!(decoded, frame);

        // Flip one payload byte and confirm checksum validation rejects it.
        let last = wire.len() - 1;
        wire[last] ^= 0xFF;
        let mut bad_cursor = std::io::Cursor::new(wire);
        let err = read_transfer_frame(&mut bad_cursor, MAX_TRANSFER_PAYLOAD_BYTES)
            .await
            .unwrap_err();
        assert!(matches!(err, TransferCodecError::ChecksumMismatch { .. }));
    }
}
