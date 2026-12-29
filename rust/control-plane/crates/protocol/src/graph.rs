//! Canonical HTTP and IPC contract types for stateless spatial/vision and
//! generic tensor-graph serving (`/v1/vision/infer` and `/v1/graph/infer`).
//!
//! The control plane handles only metadata, validated shapes, and encoded or
//! out-of-band tensor handles; heavy tensor computation runs inside an
//! attached `GraphRuntime` worker.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Declarative tensor payload passed over `/v1/graph/infer` or returned from a
/// graph execution step. Supports inline JSON arrays, base64 raw buffers, or
/// out-of-band shared-memory / object handles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorSpecPayload {
    pub shape: Vec<usize>,
    pub dtype: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_b64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub values: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shm_handle: Option<String>,
}

impl TensorSpecPayload {
    pub fn validate(&self, field_name: &str) -> Result<(), String> {
        if self.shape.is_empty() || self.shape.contains(&0) {
            return Err(format!("tensor '{field_name}' shape must have positive dimensions"));
        }
        if self.dtype.trim().is_empty() {
            return Err(format!("tensor '{field_name}' dtype must not be empty"));
        }
        let sources = usize::from(self.data_b64.is_some())
            + usize::from(self.values.is_some())
            + usize::from(self.shm_handle.is_some());
        if sources != 1 {
            return Err(format!(
                "tensor '{field_name}' must specify exactly one of data_b64, values, or shm_handle"
            ));
        }
        Ok(())
    }
}

/// Request contract for `POST /v1/vision/infer` (CNN, ConvNeXt, Swin, ViT,
/// VLM vision tower encoding, segmentation, or optical flow).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionInferRequest {
    pub model: String,
    /// Task hint (e.g. `"classify"`, `"embed"`, `"encode"`, `"segment"`, `"detect"`).
    #[serde(default = "default_vision_task")]
    pub task: String,
    /// Base64-encoded image bytes, data URLs, or pre-validated image handles.
    #[serde(default)]
    pub images: Vec<String>,
    /// Optional pre-tensorized input (for example NCHW or 5D video/patch tensors).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixel_values: Option<TensorSpecPayload>,
    /// Optional dynamic spatial grid metadata (for example `[t, h, w]` per item).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_grid_thw: Option<Vec<[usize; 3]>>,
    /// Optional compilation backend override (`"auto"`, `"stax"`, `"tensorrt"`, `"npu"`, `"musa"`, `"magicmind"`, `"eager"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    /// Optional top-k limit for classification tasks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// Optional caller-supplied request identifier for cross-hop tracing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

fn default_vision_task() -> String {
    "classify".to_string()
}

impl VisionInferRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.model.trim().is_empty() {
            return Err("model must not be empty".into());
        }
        if self.task.trim().is_empty() {
            return Err("task must not be empty".into());
        }
        if self.images.is_empty() && self.pixel_values.is_none() {
            return Err("vision infer request requires at least one image or pixel_values".into());
        }
        if let Some(tensor) = &self.pixel_values {
            tensor.validate("pixel_values")?;
        }
        if let Some(top_k) = self.top_k {
            if top_k == 0 {
                return Err("top_k must be positive".into());
            }
        }
        Ok(())
    }
}

/// Response contract for `POST /v1/vision/infer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionInferResponse {
    pub id: String,
    pub object: String,
    pub model: String,
    pub task: String,
    pub backend: String,
    pub outputs: BTreeMap<String, TensorSpecPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predictions: Option<Value>,
    pub latency_ms: f64,
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
}

/// Generic tensor-graph inference request for `POST /v1/graph/infer` (supports
/// CNN/Swin/ViT, DiT/UNet/VAE steps, VLA heads, physics neural operators, or
/// `.play v2` compiled graphs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphInferRequest {
    pub model: String,
    pub inputs: BTreeMap<String, TensorSpecPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bucket_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    #[serde(default)]
    pub options: BTreeMap<String, Value>,
}

impl GraphInferRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.model.trim().is_empty() {
            return Err("model must not be empty".into());
        }
        if self.inputs.is_empty() {
            return Err("graph infer request requires at least one named input tensor".into());
        }
        for (name, tensor) in &self.inputs {
            if name.trim().is_empty() {
                return Err("input tensor name must not be empty".into());
            }
            tensor.validate(name)?;
        }
        Ok(())
    }
}

/// Generic tensor-graph inference response for `POST /v1/graph/infer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphInferResponse {
    pub id: String,
    pub object: String,
    pub model: String,
    pub backend: String,
    pub outputs: BTreeMap<String, TensorSpecPayload>,
    pub latency_ms: f64,
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
}

/// Metadata describing one graph model registered on the `GraphRuntime`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphModelInfo {
    pub id: String,
    pub family: String,
    pub backend: String,
    #[serde(default)]
    pub tasks: Vec<String>,
    #[serde(default)]
    pub sleeping: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validates_vision_and_graph_requests() {
        let ok_vision = VisionInferRequest {
            model: "resnet50".into(),
            task: "classify".into(),
            images: vec!["data:image/png;base64,AAAA".into()],
            pixel_values: None,
            image_grid_thw: None,
            backend: Some("auto".into()),
            top_k: Some(5),
            request_id: Some("req-1".into()),
        };
        assert!(ok_vision.validate().is_ok());

        let bad_vision = VisionInferRequest {
            images: vec![],
            ..ok_vision.clone()
        };
        assert!(bad_vision.validate().is_err());

        let mut inputs = BTreeMap::new();
        inputs.insert(
            "x".into(),
            TensorSpecPayload {
                shape: vec![1, 3, 224, 224],
                dtype: "float16".into(),
                data_b64: None,
                values: Some(json!([0.0])),
                shm_handle: None,
            },
        );
        let graph_req = GraphInferRequest {
            model: "swin_t".into(),
            inputs,
            backend: Some("stax".into()),
            bucket_key: Some("1x3x224x224".into()),
            request_id: None,
            options: BTreeMap::new(),
        };
        assert!(graph_req.validate().is_ok());
    }

    #[test]
    fn rejects_ambiguous_or_empty_tensor_payload() {
        let both = TensorSpecPayload {
            shape: vec![1, 4],
            dtype: "float32".into(),
            data_b64: Some("AAAA".into()),
            values: Some(json!([1, 2, 3, 4])),
            shm_handle: None,
        };
        assert!(both.validate("x").is_err());

        let zero_dim = TensorSpecPayload {
            shape: vec![1, 0],
            dtype: "float32".into(),
            data_b64: None,
            values: Some(json!([])),
            shm_handle: None,
        };
        assert!(zero_dim.validate("x").is_err());
    }
}
