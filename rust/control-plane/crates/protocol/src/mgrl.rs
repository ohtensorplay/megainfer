//! MGRL v1 binary framing and async length-prefixed stream helpers.
//!
//! Frame layout (12-byte header, little-endian integers):
//! `b"MGRL" | version:u16 LE | kind:u8 | flags:u8 | body_len:u32 LE | JSON`.

use serde::Serialize;
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub const MAGIC: [u8; 4] = *b"MGRL";
pub const VERSION: u16 = 1;
pub const HEADER_LEN: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MgrlHeader {
    pub version: u16,
    pub kind: u8,
    pub flags: u8,
    pub body_len: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum MgrlFrameError {
    #[error("frame too short: {len} bytes")]
    TooShort { len: usize },
    #[error("bad magic, expected MGRL")]
    BadMagic,
    #[error("unsupported protocol version {0}")]
    UnsupportedVersion(u16),
    #[error("payload length mismatch: declared {declared}, got {actual}")]
    LengthMismatch { declared: usize, actual: usize },
    #[error("payload JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Encode a JSON-serializable payload with a 12-byte MGRL v1 header.
pub fn encode_frame<T: Serialize>(kind: u8, value: &T) -> Result<Vec<u8>, MgrlFrameError> {
    let payload = serde_json::to_vec(value)?;
    Ok(encode_bytes(kind, 0, &payload))
}

/// Encode raw payload bytes with a 12-byte MGRL v1 header.
pub fn encode_bytes(kind: u8, flags: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.push(kind);
    out.push(flags);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// Decode and validate a 12-byte MGRL header and verify body length against `frame`.
pub fn decode_header(frame: &[u8]) -> Result<(MgrlHeader, &[u8]), MgrlFrameError> {
    if frame.len() < HEADER_LEN {
        return Err(MgrlFrameError::TooShort { len: frame.len() });
    }
    if frame[0..4] != MAGIC {
        return Err(MgrlFrameError::BadMagic);
    }
    let version = u16::from_le_bytes([frame[4], frame[5]]);
    if version != VERSION {
        return Err(MgrlFrameError::UnsupportedVersion(version));
    }
    let kind = frame[6];
    let flags = frame[7];
    let body_len = u32::from_le_bytes([frame[8], frame[9], frame[10], frame[11]]) as usize;
    let payload = &frame[HEADER_LEN..];
    if payload.len() != body_len {
        return Err(MgrlFrameError::LengthMismatch {
            declared: body_len,
            actual: payload.len(),
        });
    }
    Ok((
        MgrlHeader {
            version,
            kind,
            flags,
            body_len,
        },
        payload,
    ))
}

/// Decode a complete MGRL frame into `(raw_kind, json_value)`.
pub fn decode_json_frame(frame: &[u8]) -> Result<(u8, Value), MgrlFrameError> {
    let (header, payload) = decode_header(frame)?;
    Ok((header.kind, serde_json::from_slice(payload)?))
}

/// Write one 4-byte big-endian length-prefixed frame to an async stream.
pub async fn write_length_prefixed<W: AsyncWrite + Unpin>(
    writer: &mut W,
    frame: &[u8],
) -> std::io::Result<()> {
    let len = frame.len() as u32;
    writer.write_all(&len.to_be_bytes()).await?;
    writer.write_all(frame).await?;
    Ok(())
}

/// Read one 4-byte big-endian length-prefixed frame. Returns `Ok(None)` on the
/// zero-length end-of-response sentinel.
pub async fn read_length_prefixed<R: AsyncRead + Unpin>(
    reader: &mut R,
    max_frame_bytes: usize,
) -> Result<Option<Vec<u8>>, String> {
    let mut buf = [0u8; 4];
    reader
        .read_exact(&mut buf)
        .await
        .map_err(|e| format!("read failed: {e}"))?;
    let size = u32::from_be_bytes(buf) as usize;
    if size == 0 {
        return Ok(None);
    }
    if size > max_frame_bytes {
        return Err(format!("frame too large: {size} > {max_frame_bytes}"));
    }
    let mut payload = vec![0u8; size];
    reader
        .read_exact(&mut payload)
        .await
        .map_err(|e| format!("read failed: {e}"))?;
    Ok(Some(payload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn round_trips_mgrl_frame() {
        let frame = encode_frame(6, &json!({"probe": 7, "ok": true})).unwrap();
        let (kind, val) = decode_json_frame(&frame).unwrap();
        assert_eq!(kind, 6);
        assert_eq!(val["probe"], 7);
    }

    #[tokio::test]
    async fn length_prefixed_round_trip_and_sentinel() {
        let mut buf = Vec::new();
        write_length_prefixed(&mut buf, b"hello").await.unwrap();
        buf.extend_from_slice(&0u32.to_be_bytes());
        let mut cursor = std::io::Cursor::new(buf);
        assert_eq!(read_length_prefixed(&mut cursor, 1024).await.unwrap(), Some(b"hello".to_vec()));
        assert_eq!(read_length_prefixed(&mut cursor, 1024).await.unwrap(), None);
    }
}
