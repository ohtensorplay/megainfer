//! MGLM v6 replica frame codec delegating to the shared `mega-cp-protocol` crate.

use mega_cp_protocol::mglm::{decode_raw_header, encode_raw};

/// Encode one replica frame: magic, version, type, big-endian length, body.
pub(crate) fn encode_frame(frame_type: u8, payload_json: &str) -> Result<Vec<u8>, String> {
    encode_raw(frame_type, payload_json).map_err(|err| err.to_string())
}

/// Validate a received frame header and return `(type, payload length)`.
pub(crate) fn decode_frame_header(header: &[u8]) -> Result<(u8, usize), String> {
    decode_raw_header(header).map_err(|err| err.to_string())
}

#[cfg(test)]
mod frame_tests {
    use super::{decode_frame_header, encode_frame};

    #[test]
    fn frame_round_trip() {
        let frame = encode_frame(4, r#"{"request_id":"r1"}"#).unwrap();
        assert_eq!(&frame[..4], b"MGLM");
        let (frame_type, size) = decode_frame_header(&frame[..10]).unwrap();
        assert_eq!(frame_type, 4);
        assert_eq!(size, frame.len() - 10);
    }

    #[test]
    fn rejects_bad_header() {
        assert!(decode_frame_header(&[0; 9]).is_err());
        let mut frame = encode_frame(1, "{}").unwrap();
        frame[4] = 4;
        assert!(decode_frame_header(&frame[..10])
            .unwrap_err()
            .contains("version"));
    }
}
