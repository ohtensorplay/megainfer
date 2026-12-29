//! MGLM v6 wire framing used between gateways and inference workers.
//!
//! Frame layout (10-byte header, big-endian integers):
//! `b"MGLM" | version:u8 = 6 | kind:u8 | body_len:u32 | body`.

use serde::de::DeserializeOwned;
use serde::Serialize;

pub const MAGIC: [u8; 4] = *b"MGLM";
pub const VERSION: u8 = 6;
pub const HEADER_LEN: usize = 10;
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
pub const FRAME_TYPE_MIN: u8 = 1;
pub const FRAME_TYPE_MAX: u8 = 19;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameType {
    Ready = 1,
    SubmitBatch = 2,
    SubmitResult = 3,
    Cancel = 4,
    Inspect = 5,
    Snapshot = 6,
    Outputs = 7,
    Stop = 8,
    Failure = 9,
    SubmitMultimodal = 10,
    SubmitMultimodalBatch = 11,
    SubmitEmbeddings = 12,
    EmbeddingResult = 13,
    SubmitDiffusion = 14,
    DiffusionResult = 15,
    SubmitAvatarStream = 16,
    AvatarChunk = 17,
    SubmitGraphInfer = 18,
    GraphInferResult = 19,
}

impl FrameType {
    pub fn from_u8(value: u8) -> Option<Self> {
        Some(match value {
            1 => Self::Ready,
            2 => Self::SubmitBatch,
            3 => Self::SubmitResult,
            4 => Self::Cancel,
            5 => Self::Inspect,
            6 => Self::Snapshot,
            7 => Self::Outputs,
            8 => Self::Stop,
            9 => Self::Failure,
            10 => Self::SubmitMultimodal,
            11 => Self::SubmitMultimodalBatch,
            12 => Self::SubmitEmbeddings,
            13 => Self::EmbeddingResult,
            14 => Self::SubmitDiffusion,
            15 => Self::DiffusionResult,
            16 => Self::SubmitAvatarStream,
            17 => Self::AvatarChunk,
            18 => Self::SubmitGraphInfer,
            19 => Self::GraphInferResult,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub kind: FrameType,
    pub body_len: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum MglmError {
    #[error("short frame header: got {got}, need {HEADER_LEN}")]
    ShortHeader { got: usize },
    #[error("bad magic in frame header")]
    BadMagic,
    #[error("unsupported protocol version {0}")]
    BadVersion(u8),
    #[error("unknown frame type {0}")]
    UnknownFrameType(u8),
    #[error("frame body too large: {0} bytes")]
    BodyTooLarge(usize),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, MglmError>;

/// Encode one frame with a JSON body.
pub fn encode_json<T: Serialize>(kind: FrameType, body: &T) -> Result<Vec<u8>> {
    let body = serde_json::to_vec(body)?;
    if body.len() > MAX_BODY_BYTES {
        return Err(MglmError::BodyTooLarge(body.len()));
    }
    Ok(encode(kind, &body))
}

/// Encode one frame with a pre-serialized body.
pub fn encode(kind: FrameType, body: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(HEADER_LEN + body.len());
    frame.extend_from_slice(&MAGIC);
    frame.push(VERSION);
    frame.push(kind as u8);
    frame.extend_from_slice(&(body.len() as u32).to_be_bytes());
    frame.extend_from_slice(body);
    frame
}

/// Encode one frame from a raw frame type tag and UTF-8 JSON payload string.
pub fn encode_raw(frame_type: u8, payload_json: &str) -> Result<Vec<u8>> {
    let kind = FrameType::from_u8(frame_type).ok_or(MglmError::UnknownFrameType(frame_type))?;
    let body = payload_json.as_bytes();
    if body.len() > MAX_BODY_BYTES {
        return Err(MglmError::BodyTooLarge(body.len()));
    }
    Ok(encode(kind, body))
}

/// Decode and validate a 10-byte MGLM frame header.
pub fn decode_header(header: &[u8]) -> Result<Header> {
    if header.len() < HEADER_LEN {
        return Err(MglmError::ShortHeader { got: header.len() });
    }
    if header[..4] != MAGIC {
        return Err(MglmError::BadMagic);
    }
    if header[4] != VERSION {
        return Err(MglmError::BadVersion(header[4]));
    }
    let kind = FrameType::from_u8(header[5]).ok_or(MglmError::UnknownFrameType(header[5]))?;
    let body_len = u32::from_be_bytes([header[6], header[7], header[8], header[9]]) as usize;
    if body_len > MAX_BODY_BYTES {
        return Err(MglmError::BodyTooLarge(body_len));
    }
    Ok(Header { kind, body_len })
}

/// Decode an exact 10-byte MGLM header into `(frame_type, body_len)`.
pub fn decode_raw_header(header: &[u8]) -> Result<(u8, usize)> {
    if header.len() != HEADER_LEN {
        return Err(MglmError::ShortHeader { got: header.len() });
    }
    let decoded = decode_header(header)?;
    Ok((decoded.kind as u8, decoded.body_len))
}

/// Deserialize a frame body into a typed value after validating length.
pub fn decode_json<T: DeserializeOwned>(header: Header, body: &[u8]) -> Result<T> {
    if body.len() != header.body_len {
        return Err(MglmError::BodyTooLarge(body.len()));
    }
    Ok(serde_json::from_slice(body)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_typed_and_raw_frames() {
        let frame = encode_json(FrameType::SubmitGraphInfer, &serde_json::json!({"ok": true})).unwrap();
        let header = decode_header(&frame[..HEADER_LEN]).unwrap();
        assert_eq!(header.kind, FrameType::SubmitGraphInfer);
        assert_eq!(header.body_len, frame.len() - HEADER_LEN);
        let value: serde_json::Value = decode_json(header, &frame[HEADER_LEN..]).unwrap();
        assert_eq!(value["ok"], true);

        let raw = encode_raw(4, r#"{"request_id":"r1"}"#).unwrap();
        let (kind, len) = decode_raw_header(&raw[..HEADER_LEN]).unwrap();
        assert_eq!(kind, 4);
        assert_eq!(len, raw.len() - HEADER_LEN);
    }

    #[test]
    fn rejects_invalid_headers() {
        assert!(matches!(decode_header(&[0; 9]), Err(MglmError::ShortHeader { got: 9 })));
        assert!(matches!(decode_header(&[0; 10]), Err(MglmError::BadMagic)));
        let mut frame = encode(FrameType::Ready, b"{}");
        frame[4] = 5;
        assert!(matches!(decode_header(&frame[..HEADER_LEN]), Err(MglmError::BadVersion(5))));
        frame[4] = VERSION;
        frame[5] = 250;
        assert!(matches!(
            decode_header(&frame[..HEADER_LEN]),
            Err(MglmError::UnknownFrameType(250))
        ));
    }
}
