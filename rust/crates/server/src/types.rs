//! OpenAI-compatible request types and sampling-params lowering.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// Variables the frontend owns. Requests may not override them through
/// `chat_template_kwargs` (mirrors vLLM's `resolve_chat_template_kwargs`).
const RESERVED_TEMPLATE_VARS: &[&str] = &[
    "chat_template",
    "tokenize",
    "messages",
    "tools",
    "add_generation_prompt",
    "add_vision_id",
    "add_audio_id",
    "documents",
    "bos_token",
    "eos_token",
    "pad_token",
    "unk_token",
];

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<Value>,
    pub max_tokens: Option<u64>,
    pub max_completion_tokens: Option<u64>,
    pub stream: bool,
    pub stream_options: Option<Value>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<i64>,
    pub stop: Option<Value>,
    pub stop_token_ids: Option<Vec<u32>>,
    pub ignore_eos: bool,
    pub n: Option<usize>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<u32>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub response_format: Option<Value>,
    pub chat_template_kwargs: Option<Value>,
    pub cancel_id: Option<String>,
    #[serde(flatten)]
    #[allow(dead_code)]
    pub extra: HashMap<String, Value>,
}

impl Default for ChatCompletionRequest {
    fn default() -> Self {
        Self {
            model: String::new(),
            messages: Vec::new(),
            max_tokens: None,
            max_completion_tokens: None,
            stream: false,
            stream_options: None,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            stop: None,
            stop_token_ids: None,
            ignore_eos: false,
            n: None,
            logprobs: None,
            top_logprobs: None,
            tools: None,
            tool_choice: None,
            response_format: None,
            chat_template_kwargs: None,
            cancel_id: None,
            extra: HashMap::new(),
        }
    }
}

impl ChatCompletionRequest {
    pub fn max_new_tokens(&self) -> u64 {
        self.max_completion_tokens
            .or(self.max_tokens)
            .unwrap_or(256)
    }

    pub fn stop_sequences(&self) -> Vec<String> {
        match &self.stop {
            Some(Value::String(text)) => vec![text.clone()],
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_string))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Extra Jinja variables for the chat template, filtered to keys the
    /// template may legitimately read. `reasoning_effort` is also accepted as
    /// a top-level convenience field.
    pub fn template_extras(&self) -> std::result::Result<Option<Value>, String> {
        let mut extras = Map::new();
        if let Some(value) = &self.chat_template_kwargs {
            let Value::Object(kwargs) = value else {
                return Err("chat_template_kwargs must be an object".into());
            };
            for key in ["chat_template", "tokenize"] {
                if kwargs.contains_key(key) {
                    return Err(format!("unexpected chat template kwarg: {key}"));
                }
            }
            for (key, value) in kwargs {
                if !RESERVED_TEMPLATE_VARS.contains(&key.as_str()) {
                    extras.insert(key.clone(), value.clone());
                }
            }
        }
        if !extras.contains_key("reasoning_effort") {
            if let Some(value) = self.extra.get("reasoning_effort") {
                extras.insert("reasoning_effort".into(), value.clone());
            }
        }
        if !extras.contains_key("enable_thinking") {
            if let Some(Value::Bool(enabled)) = self.extra.get("enable_thinking") {
                extras.insert("enable_thinking".into(), Value::Bool(*enabled));
            } else if let Some(effort) = extras.get("reasoning_effort") {
                let is_none = effort
                    .as_str()
                    .is_some_and(|s| s.trim().eq_ignore_ascii_case("none"))
                    || effort.as_f64().is_some_and(|v| v == 0.0);
                if is_none {
                    extras.insert("enable_thinking".into(), Value::Bool(false));
                }
            }
        }
        Ok((!extras.is_empty()).then(|| Value::Object(extras)))
    }

    pub fn include_usage(&self) -> bool {
        self.stream_options
            .as_ref()
            .and_then(|options| options.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }

    /// Decision reads need the engine to score a fixed label set instead of
    /// sampling. The field is omitted for ordinary requests.
    pub fn sampling_with_labels(
        &self,
        structured_output: Option<Value>,
        score_labels: &[u32],
    ) -> Value {
        let mut value = self.sampling(structured_output);
        if let Value::Object(map) = &mut value {
            map.insert("score_labels".into(), json!(score_labels));
        }
        value
    }

    pub fn sampling(&self, structured_output: Option<Value>) -> Value {
        let mut map = Map::new();
        map.insert("temperature".into(), json!(self.temperature.unwrap_or(0.0)));
        map.insert("top_p".into(), json!(self.top_p.unwrap_or(1.0)));
        map.insert("top_k".into(), json!(self.top_k.unwrap_or(0)));
        map.insert("min_p".into(), json!(self.min_p.unwrap_or(0.0)));
        map.insert(
            "repetition_penalty".into(),
            json!(self.repetition_penalty.unwrap_or(1.0)),
        );
        map.insert("seed".into(), json!(self.seed));
        map.insert(
            "stop_token_ids".into(),
            json!(self.stop_token_ids.clone().unwrap_or_default()),
        );
        map.insert("ignore_eos".into(), json!(self.ignore_eos));
        map.insert("logprobs".into(), json!(self.logprobs.unwrap_or(false)));
        map.insert("top_logprobs".into(), json!(self.top_logprobs.unwrap_or(0)));
        if let Some(structured) = structured_output {
            map.insert("structured_output".into(), structured);
        }
        Value::Object(map)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: Value,
    pub max_tokens: Option<u64>,
    pub stream: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    #[serde(default)]
    pub ignore_eos: bool,
    pub cancel_id: Option<String>,
    #[serde(flatten)]
    #[allow(dead_code)]
    pub extra: HashMap<String, Value>,
}

impl Default for CompletionRequest {
    fn default() -> Self {
        Self {
            model: String::new(),
            prompt: Value::Null,
            max_tokens: None,
            stream: false,
            temperature: None,
            top_p: None,
            ignore_eos: false,
            cancel_id: None,
            extra: HashMap::new(),
        }
    }
}

/// Normalize `tools` / `tool_choice` into `(tools, forced_tool_name)`.
pub fn normalized_tools(
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
) -> Result<(Vec<Value>, Option<String>), String> {
    let mut selected = Vec::new();
    for tool in tools.unwrap_or_default() {
        if tool.get("type").and_then(Value::as_str) != Some("function") {
            continue;
        }
        let function = tool.get("function").ok_or("tool has no function")?;
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .ok_or("tool function has no name")?;
        if name.is_empty() {
            return Err("tool function name is empty".into());
        }
        if selected.iter().any(|item: &Value| {
            item.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                == Some(name)
        }) {
            return Err("duplicate tool name".into());
        }
        let mut normalized = tool.clone();
        if let Value::Object(map) = &mut normalized {
            map.insert("type".into(), json!("function"));
        }
        selected.push(normalized);
    }

    let forced = match tool_choice {
        None | Some(Value::Null) => None,
        Some(Value::String(choice)) => match choice.as_str() {
            "none" => return Ok((Vec::new(), None)),
            "auto" | "required" => None,
            other => return Err(format!("unsupported tool_choice `{other}`")),
        },
        Some(Value::Object(map)) => {
            if map.get("type").and_then(Value::as_str) == Some("function") {
                map.get("function")
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
            } else {
                return Err("unsupported tool_choice object".into());
            }
        }
        Some(_) => return Err("unsupported tool_choice".into()),
    };
    Ok((selected, forced))
}

/// Response-format mode and optional canonical JSON schema.
pub fn normalized_response_format(
    format: Option<&Value>,
) -> Result<(String, Option<String>), String> {
    let Some(format) = format else {
        return Ok((String::new(), None));
    };
    let kind = format
        .get("type")
        .and_then(Value::as_str)
        .ok_or("response_format has no type")?;
    match kind {
        "json_object" => Ok(("json_object".into(), None)),
        "json_schema" => {
            let schema = format
                .get("json_schema")
                .and_then(|schema| schema.get("schema"))
                .ok_or("response_format.json_schema has no schema")?;
            let mut canonical = serde_json::to_value(schema).map_err(|err| err.to_string())?;
            canonical = canonicalize(&canonical);
            Ok((
                "json_schema".into(),
                Some(serde_json::to_string(&canonical).map_err(|err| err.to_string())?),
            ))
        }
        other => Err(format!("unsupported response_format `{other}`")),
    }
}

fn canonicalize(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = Map::new();
            for key in keys {
                sorted.insert(key.clone(), canonicalize(&map[key]));
            }
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize).collect()),
        other => other.clone(),
    }
}

/// OpenAI-compatible embeddings request. Text inputs are tokenized by the
/// frontend; explicit token-id inputs bypass tokenization entirely.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct EmbeddingRequest {
    pub model: String,
    pub input: Value,
    pub encoding_format: String,
    pub dimensions: Option<usize>,
    pub use_activation: Option<bool>,
    pub add_special_tokens: bool,
    pub truncate_prompt_tokens: Option<usize>,
    pub truncation_side: String,
    #[serde(flatten)]
    #[allow(dead_code)]
    pub extra: HashMap<String, Value>,
}

impl Default for EmbeddingRequest {
    fn default() -> Self {
        Self {
            model: String::new(),
            input: Value::Null,
            encoding_format: "float".into(),
            dimensions: None,
            use_activation: None,
            add_special_tokens: true,
            truncate_prompt_tokens: None,
            truncation_side: "right".into(),
            extra: HashMap::new(),
        }
    }
}

/// Validated embedding input: either raw text or pre-tokenized token ids.
#[derive(Debug, Clone)]
pub enum EmbeddingInput {
    Texts(Vec<String>),
    TokenIds(Vec<Vec<u32>>),
}

impl EmbeddingRequest {
    pub fn validate(&self) -> Result<(), String> {
        if !matches!(self.encoding_format.as_str(), "float" | "base64") {
            return Err("encoding_format must be 'float' or 'base64'".into());
        }
        if self.dimensions == Some(0) {
            return Err("dimensions must be positive".into());
        }
        if self.truncate_prompt_tokens == Some(0) {
            return Err("truncate_prompt_tokens must be positive".into());
        }
        if !matches!(self.truncation_side.as_str(), "left" | "right") {
            return Err("truncation_side must be 'left' or 'right'".into());
        }
        let _ = self.input()?;
        Ok(())
    }

    pub fn input(&self) -> Result<EmbeddingInput, String> {
        match &self.input {
            Value::String(text) => {
                if text.is_empty() {
                    return Err("input text must not be empty".into());
                }
                Ok(EmbeddingInput::Texts(vec![text.clone()]))
            }
            Value::Array(items) if items.is_empty() => {
                Err("input must contain at least one item".into())
            }
            Value::Array(items) => {
                if let Some(texts) = items
                    .iter()
                    .map(|item| item.as_str().map(str::to_string))
                    .collect::<Option<Vec<_>>>()
                {
                    if texts.iter().any(String::is_empty) {
                        return Err("input text must not be empty".into());
                    }
                    return Ok(EmbeddingInput::Texts(texts));
                }
                let mut batches = Vec::with_capacity(items.len());
                for item in items {
                    let ids = item.as_array().ok_or_else(|| {
                        "input must be a string, list of strings, or list of token-id lists"
                            .to_string()
                    })?;
                    if ids.is_empty() {
                        return Err("token-id input must not be empty".into());
                    }
                    let mut row = Vec::with_capacity(ids.len());
                    for id in ids {
                        let value = id
                            .as_u64()
                            .filter(|value| *value <= u32::MAX as u64)
                            .ok_or_else(|| "token ids must be non-negative integers")?;
                        row.push(value as u32);
                    }
                    batches.push(row);
                }
                Ok(EmbeddingInput::TokenIds(batches))
            }
            _ => Err(
                "input must be a string, list of strings, or list of token-id lists".into(),
            ),
        }
    }
}

fn default_diffusion_steps() -> usize {
    20
}

fn default_guidance_scale() -> f32 {
    4.0
}

fn default_cache_strategy() -> String {
    "dbcache".into()
}

fn default_calibrator() -> String {
    "none".into()
}

/// Unified OpenAI-compatible request contract for `/v1/images/generations`
/// and `/v1/videos/generations` routed to `DiffusionEngine`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DiffusionGenerationRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default = "default_diffusion_steps")]
    pub num_steps: usize,
    #[serde(default = "default_guidance_scale")]
    pub guidance_scale: f32,
    #[serde(default)]
    pub width: Option<usize>,
    #[serde(default)]
    pub height: Option<usize>,
    #[serde(default)]
    pub num_frames: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default = "default_cache_strategy")]
    pub cache_strategy: String,
    #[serde(default = "default_calibrator")]
    pub calibrator: String,
}

impl DiffusionGenerationRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.prompt.trim().is_empty() {
            return Err("prompt must not be empty".into());
        }
        if self.num_steps == 0 || self.num_steps > 256 {
            return Err("num_steps must be in 1..=256".into());
        }
        if !self.guidance_scale.is_finite() || self.guidance_scale < 0.0 {
            return Err("guidance_scale must be finite and non-negative".into());
        }
        if !matches!(self.cache_strategy.as_str(), "none" | "dbcache" | "teacache") {
            return Err(format!(
                "unsupported cache_strategy {:?}",
                self.cache_strategy
            ));
        }
        if !matches!(self.calibrator.as_str(), "none" | "taylorseer" | "hicache") {
            return Err(format!("unsupported calibrator {:?}", self.calibrator));
        }
        Ok(())
    }
}

fn default_avatar_fps() -> f32 {
    25.0
}

fn default_avatar_chunk_frames() -> usize {
    16
}

fn default_avatar_overlap_frames() -> usize {
    4
}

fn default_temporal_window() -> usize {
    64
}

fn default_sink_tokens() -> usize {
    4
}

/// Real-time audio-driven Talking Avatar streaming request contract for `/v1/avatar/stream`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AvatarStreamRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_avatar_fps")]
    pub fps: f32,
    #[serde(default = "default_avatar_chunk_frames")]
    pub chunk_frames: usize,
    #[serde(default = "default_avatar_overlap_frames")]
    pub overlap_frames: usize,
    #[serde(default = "default_diffusion_steps")]
    pub num_steps: usize,
    #[serde(default = "default_temporal_window")]
    pub max_window_tokens: usize,
    #[serde(default = "default_sink_tokens")]
    pub sink_tokens: usize,
    #[serde(default = "default_cache_strategy")]
    pub cache_strategy: String,
    #[serde(default = "default_calibrator")]
    pub calibrator: String,
}

impl AvatarStreamRequest {
    pub fn validate(&self) -> Result<(), String> {
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err("fps must be positive".into());
        }
        if self.chunk_frames == 0 || self.overlap_frames >= self.chunk_frames {
            return Err("overlap_frames must be in 0..chunk_frames".into());
        }
        if self.num_steps == 0 || self.num_steps > 128 {
            return Err("num_steps must be in 1..=128".into());
        }
        if self.max_window_tokens == 0 || self.sink_tokens >= self.max_window_tokens {
            return Err("sink_tokens must be in 0..max_window_tokens".into());
        }
        if !matches!(self.cache_strategy.as_str(), "none" | "dbcache" | "teacache") {
            return Err(format!(
                "unsupported cache_strategy {:?}",
                self.cache_strategy
            ));
        }
        if !matches!(self.calibrator.as_str(), "none" | "taylorseer" | "hicache") {
            return Err(format!("unsupported calibrator {:?}", self.calibrator));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_extras_filters_reserved_variables() {
        let request = ChatCompletionRequest {
            chat_template_kwargs: Some(json!({
                "reasoning_effort": 0.4,
                "messages": [],
                "tools": [],
                "enable_thinking": true,
                "custom": "value",
            })),
            ..ChatCompletionRequest::default()
        };
        assert_eq!(
            request.template_extras().unwrap(),
            Some(json!({
                "reasoning_effort": 0.4,
                "enable_thinking": true,
                "custom": "value",
            }))
        );
    }

    #[test]
    fn template_extras_maps_reasoning_effort_none_to_enable_thinking_false() {
        let mut request = ChatCompletionRequest::default();
        request
            .extra
            .insert("reasoning_effort".into(), json!("none"));
        assert_eq!(
            request.template_extras().unwrap(),
            Some(json!({"reasoning_effort": "none", "enable_thinking": false}))
        );
    }

    #[test]
    fn template_extras_rejects_template_override_keys() {
        for key in ["chat_template", "tokenize"] {
            let request = ChatCompletionRequest {
                chat_template_kwargs: Some(json!({key: "x"})),
                ..ChatCompletionRequest::default()
            };
            assert!(request.template_extras().is_err());
        }
        let request = ChatCompletionRequest {
            chat_template_kwargs: Some(json!([])),
            ..ChatCompletionRequest::default()
        };
        assert!(request.template_extras().is_err());
    }

    #[test]
    fn embedding_request_accepts_texts_and_token_ids() {
        let request = EmbeddingRequest {
            input: json!(["first", "second"]),
            ..EmbeddingRequest::default()
        };
        request.validate().unwrap();
        assert!(matches!(request.input().unwrap(), EmbeddingInput::Texts(v) if v.len() == 2));

        let request = EmbeddingRequest {
            input: json!([[1, 2, 3]]),
            ..EmbeddingRequest::default()
        };
        assert!(matches!(request.input().unwrap(), EmbeddingInput::TokenIds(v) if v[0] == [1, 2, 3]));
    }

    #[test]
    fn embedding_request_rejects_invalid_inputs_and_options() {
        for input in [json!(""), json!([]), json!(["ok", 3]), json!([[1, -2]])] {
            let request = EmbeddingRequest {
                input,
                ..EmbeddingRequest::default()
            };
            assert!(request.validate().is_err());
        }
        let request = EmbeddingRequest {
            input: json!("ok"),
            encoding_format: "binary".into(),
            ..EmbeddingRequest::default()
        };
        assert!(request.validate().is_err());
        let request = EmbeddingRequest {
            input: json!("ok"),
            truncation_side: "middle".into(),
            ..EmbeddingRequest::default()
        };
        assert!(request.validate().is_err());
    }

    #[test]
    fn template_extras_accepts_top_level_reasoning_effort() {
        let mut request = ChatCompletionRequest::default();
        request
            .extra
            .insert("reasoning_effort".into(), json!("low"));
        assert_eq!(
            request.template_extras().unwrap(),
            Some(json!({"reasoning_effort": "low"}))
        );
    }

    #[test]
    fn diffusion_and_avatar_requests_validate_cache_policies() {
        let ok_diff = DiffusionGenerationRequest {
            model: Some("wan2.2".into()),
            prompt: "a futuristic robot".into(),
            negative_prompt: None,
            num_steps: 20,
            guidance_scale: 4.5,
            width: Some(1024),
            height: Some(1024),
            num_frames: Some(16),
            seed: Some(42),
            cache_strategy: "dbcache".into(),
            calibrator: "hicache".into(),
        };
        assert!(ok_diff.validate().is_ok());

        let mut bad_diff = ok_diff.clone();
        bad_diff.calibrator = "invalid".into();
        assert!(bad_diff.validate().is_err());

        let ok_avatar = AvatarStreamRequest {
            model: Some("avatar-v2".into()),
            fps: 25.0,
            chunk_frames: 16,
            overlap_frames: 4,
            num_steps: 6,
            max_window_tokens: 64,
            sink_tokens: 4,
            cache_strategy: "dbcache".into(),
            calibrator: "taylorseer".into(),
        };
        assert!(ok_avatar.validate().is_ok());

        let mut bad_avatar = ok_avatar;
        bad_avatar.sink_tokens = 64;
        assert!(bad_avatar.validate().is_err());
    }
}
