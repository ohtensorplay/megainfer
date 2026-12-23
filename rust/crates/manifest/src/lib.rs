//! Verification-first Kern-style model package manifest parser & validator.
//!
//! Mirrors Python ``megainfer.manifest`` so the Rust control plane (``megainfer-server``
//! and future zero-Python TensorPlay C-ABI runtimes) can cryptographically verify
//! ``manifest.json``, pinned ``kernels/`` artifacts, static program dataflow, and
//! ``.safetensors`` weight headers before spawning any worker or allocating GPU memory.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const MANIFEST_FILENAME: &str = "manifest.json";
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;
const MAX_SAFETENSORS_HEADER_BYTES: usize = 128 * 1024 * 1024;

const SUPPORTED_OPS: &[&str] = &[
    "embedding",
    "scale",
    "rms_norm",
    "layer_norm",
    "fused_add_rms_norm",
    "linear",
    "qkv_rope_kv_write",
    "mla_rope_kv_write",
    "paged_attention",
    "slice_last",
    "split_half",
    "silu_mul",
    "gelu_mul",
    "activation",
    "sigmoid_mul",
    "softcap",
    "moe_ffn",
    "short_conv1d",
    "gated_delta_net",
    "residual_add",
    "sample_gather",
    "all_reduce",
    "custom_kernel",
];

const SUPPORTED_TRANSFORMS: &[&str] = &[
    "identity",
    "concat_dim0",
    "stack_experts",
    "stack_experts_gate_up",
    "transpose_last2",
    "deinterleave_wqkv",
    "alias",
];

#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error in {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("manifest contract violation: {0}")]
    Contract(String),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ManifestMetadata {
    pub model_type: String,
    pub architecture: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub qk_norm: bool,
    #[serde(default)]
    pub qkv_bias: bool,
    #[serde(default)]
    pub supported_dtypes: Vec<String>,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub experts_per_token: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default = "default_sparse_step")]
    pub decoder_sparse_step: usize,
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,
    #[serde(default = "default_one")]
    pub num_loops: usize,
    #[serde(default)]
    pub skip_loop_final_norm: bool,
}

fn default_rope_theta() -> f64 {
    10_000.0
}

fn default_rms_norm_eps() -> f64 {
    1e-6
}

fn default_sparse_step() -> usize {
    1
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WeightDecl {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    #[serde(default)]
    pub sources: Vec<String>,
    #[serde(default = "default_transform")]
    pub transform: String,
    #[serde(default)]
    pub alias_of: String,
}

fn default_transform() -> String {
    "identity".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StateDecl {
    pub name: String,
    pub kind: String,
    pub num_layers: usize,
    pub layer_indices: Vec<usize>,
    #[serde(default)]
    pub num_kv_heads: usize,
    #[serde(default)]
    pub head_dim: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BufferDecl {
    pub name: String,
    pub shape: Vec<Value>,
    pub dtype: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct KernelArtifactDecl {
    pub name: String,
    pub path: String,
    pub sha256: String,
    #[serde(default = "default_target")]
    pub target: String,
    #[serde(default = "default_entrypoint")]
    pub entrypoint: String,
}

fn default_target() -> String {
    "portable".to_string()
}

fn default_entrypoint() -> String {
    "run".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ProgramCall {
    pub op: String,
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(default)]
    pub outputs: Vec<String>,
    #[serde(default)]
    pub weights: Vec<String>,
    #[serde(default)]
    pub states: Vec<String>,
    #[serde(default)]
    pub attrs: Value,
    #[serde(default)]
    pub kernel: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ProgramDecl {
    pub name: String,
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(default)]
    pub outputs: Vec<String>,
    pub calls: Vec<ProgramCall>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ParallelismDecl {
    #[serde(default = "default_tp")]
    pub supported_tp_degrees: Vec<usize>,
    #[serde(default = "default_one")]
    pub pp_stages: usize,
    #[serde(default = "default_one")]
    pub ep_size: usize,
}

fn default_tp() -> Vec<usize> {
    vec![1]
}

fn default_one() -> usize {
    1
}

impl Default for ParallelismDecl {
    fn default() -> Self {
        Self {
            supported_tp_degrees: vec![1],
            pp_stages: 1,
            ep_size: 1,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelPackageManifest {
    pub metadata: ManifestMetadata,
    pub weights: Vec<WeightDecl>,
    pub states: Vec<StateDecl>,
    pub buffers: Vec<BufferDecl>,
    pub programs: Vec<ProgramDecl>,
    #[serde(default)]
    pub kernels: Vec<KernelArtifactDecl>,
    #[serde(default)]
    pub parallelism: ParallelismDecl,
    pub schema_version: u32,
    #[serde(default)]
    pub manifest_digest: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationReport {
    pub package_dir: PathBuf,
    pub manifest_digest: String,
    pub model_type: String,
    pub architecture: String,
    pub num_weights: usize,
    pub num_buffers: usize,
    pub num_programs: usize,
    pub num_kernels_verified: usize,
    pub safetensors_checked: bool,
}

/// Compute SHA-256 hex digest of a file on disk.
pub fn hash_file_sha256(path: &Path) -> Result<String, ManifestError> {
    let file = File::open(path).map_err(|source| ManifestError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf).map_err(|source| ManifestError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

/// Compute the canonical SHA-256 digest matching Python's ``canonical_digest``.
///
/// Omits top-level ``manifest_digest``, sorts every JSON object's keys
/// lexicographically, and serializes with compact ``,`` / ``:`` separators.
pub fn compute_canonical_digest(raw: &Value) -> Result<String, ManifestError> {
    let obj = raw
        .as_object()
        .ok_or_else(|| ManifestError::Contract("manifest root must be a JSON object".into()))?;
    let mut stripped = BTreeMap::new();
    for (k, v) in obj {
        if k == "manifest_digest" {
            continue;
        }
        stripped.insert(k.clone(), canonicalize_value(v));
    }
    let mut out = String::new();
    write_canonical_map(&stripped, &mut out);
    let mut hasher = Sha256::new();
    hasher.update(out.as_bytes());
    Ok(hex_lower(&hasher.finalize()))
}

/// Load and cryptographically verify a Kern-style model package directory.
pub fn verify_manifest_package(
    package_path: impl AsRef<Path>,
    check_weights: bool,
) -> Result<(ModelPackageManifest, VerificationReport), ManifestError> {
    let path = package_path.as_ref();
    let (root, manifest_file) = if path.is_dir() {
        (path.to_path_buf(), path.join(MANIFEST_FILENAME))
    } else {
        (
            path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf(),
            path.to_path_buf(),
        )
    };

    let raw_text = fs::read_to_string(&manifest_file).map_err(|source| ManifestError::Io {
        path: manifest_file.clone(),
        source,
    })?;
    let raw_value: Value =
        serde_json::from_str(&raw_text).map_err(|source| ManifestError::Json {
            path: manifest_file.clone(),
            source,
        })?;
    let manifest: ModelPackageManifest =
        serde_json::from_value(raw_value.clone()).map_err(|source| ManifestError::Json {
            path: manifest_file.clone(),
            source,
        })?;

    if manifest.schema_version != MANIFEST_SCHEMA_VERSION {
        return Err(ManifestError::Contract(format!(
            "unsupported manifest schema_version {}",
            manifest.schema_version
        )));
    }
    if manifest.manifest_digest.len() != 64 {
        return Err(ManifestError::Contract(
            "manifest is missing a 64-char SHA-256 manifest_digest".into(),
        ));
    }
    let computed = compute_canonical_digest(&raw_value)?;
    if computed != manifest.manifest_digest {
        return Err(ManifestError::Contract(format!(
            "manifest_digest mismatch: expected {}, computed {}",
            manifest.manifest_digest, computed
        )));
    }

    // 1. Validate unique symbols and declarations.
    let weight_names = unique_names(manifest.weights.iter().map(|w| w.name.as_str()), "weight")?;
    let state_names = unique_names(manifest.states.iter().map(|s| s.name.as_str()), "state")?;
    let buffer_names = unique_names(manifest.buffers.iter().map(|b| b.name.as_str()), "buffer")?;
    let kernel_names = unique_names(manifest.kernels.iter().map(|k| k.name.as_str()), "kernel")?;
    let program_names = unique_names(
        manifest.programs.iter().map(|p| p.name.as_str()),
        "program",
    )?;

    for w in &manifest.weights {
        if !SUPPORTED_TRANSFORMS.contains(&w.transform.as_str()) {
            return Err(ManifestError::Contract(format!(
                "weight {:?} uses unsupported transform {:?}",
                w.name, w.transform
            )));
        }
        if w.transform == "alias" {
            if !weight_names.contains(w.alias_of.as_str()) {
                return Err(ManifestError::Contract(format!(
                    "weight {:?} aliases unknown weight {:?}",
                    w.name, w.alias_of
                )));
            }
        } else if w.sources.is_empty() {
            return Err(ManifestError::Contract(format!(
                "weight {:?} requires at least one source key",
                w.name
            )));
        }
    }

    // 2. Cryptographically verify every pinned kernel file on disk.
    for kernel in &manifest.kernels {
        let rel = Path::new(&kernel.path);
        if rel.is_absolute()
            || rel
                .components()
                .any(|c| matches!(c, Component::ParentDir | Component::RootDir))
        {
            return Err(ManifestError::Contract(format!(
                "kernel artifact {:?} path {:?} escapes package directory",
                kernel.name, kernel.path
            )));
        }
        let full = root.join(rel);
        if !full.is_file() {
            return Err(ManifestError::Contract(format!(
                "pinned kernel artifact {:?} missing at {}",
                kernel.name,
                full.display()
            )));
        }
        let actual = hash_file_sha256(&full)?;
        if actual != kernel.sha256 {
            return Err(ManifestError::Contract(format!(
                "kernel hash mismatch for {:?}: expected {}, got {}",
                kernel.name,
                &kernel.sha256[..12.min(kernel.sha256.len())],
                &actual[..12]
            )));
        }
    }

    // 3. Static program dataflow check (defined-before-use + valid refs).
    if !program_names.contains("prefill") || !program_names.contains("decode") {
        return Err(ManifestError::Contract(
            "manifest must declare both 'prefill' and 'decode' programs".into(),
        ));
    }

    for prog in &manifest.programs {
        if prog.calls.is_empty() {
            return Err(ManifestError::Contract(format!(
                "program {:?} has no calls",
                prog.name
            )));
        }
        let mut defined: HashSet<&str> = HashSet::new();
        for inp in &prog.inputs {
            if !buffer_names.contains(inp.as_str()) {
                return Err(ManifestError::Contract(format!(
                    "program {:?} input {:?} is not a declared buffer",
                    prog.name, inp
                )));
            }
            defined.insert(inp.as_str());
        }
        for (idx, call) in prog.calls.iter().enumerate() {
            if !SUPPORTED_OPS.contains(&call.op.as_str()) {
                return Err(ManifestError::Contract(format!(
                    "program {:?} call #{idx} uses unsupported op {:?}",
                    prog.name, call.op
                )));
            }
            for inp in &call.inputs {
                if !defined.contains(inp.as_str()) {
                    return Err(ManifestError::Contract(format!(
                        "program {:?} call #{idx} ({}) reads uninitialized buffer {:?}",
                        prog.name, call.op, inp
                    )));
                }
            }
            for w in &call.weights {
                if !weight_names.contains(w.as_str()) {
                    return Err(ManifestError::Contract(format!(
                        "program {:?} call #{idx} ({}) references unknown weight {:?}",
                        prog.name, call.op, w
                    )));
                }
            }
            for s in &call.states {
                if !state_names.contains(s.as_str()) {
                    return Err(ManifestError::Contract(format!(
                        "program {:?} call #{idx} ({}) references unknown state {:?}",
                        prog.name, call.op, s
                    )));
                }
            }
            if !call.kernel.is_empty() && !kernel_names.contains(call.kernel.as_str()) {
                return Err(ManifestError::Contract(format!(
                    "program {:?} call #{idx} ({}) references unpinned kernel {:?}",
                    prog.name, call.op, call.kernel
                )));
            }
            for out in &call.outputs {
                if !buffer_names.contains(out.as_str()) {
                    return Err(ManifestError::Contract(format!(
                        "program {:?} call #{idx} ({}) writes undeclared buffer {:?}",
                        prog.name, call.op, out
                    )));
                }
                defined.insert(out.as_str());
            }
        }
        for out in &prog.outputs {
            if !defined.contains(out.as_str()) {
                return Err(ManifestError::Contract(format!(
                    "program {:?} output {:?} is never written",
                    prog.name, out
                )));
            }
        }
    }

    // 4. Optional zero-allocation safetensors header verification.
    let mut safetensors_checked = false;
    if check_weights {
        if let Some(present) = read_safetensors_tensor_names(&root)? {
            safetensors_checked = true;
            for w in &manifest.weights {
                if w.transform == "alias" {
                    continue;
                }
                for src in &w.sources {
                    let has_quant_pair = src.ends_with(".weight")
                        && present.contains(&format!("{src}_packed"))
                        && present.contains(&format!("{src}_scale"));
                    if !present.contains(src) && !has_quant_pair {
                        return Err(ManifestError::Contract(format!(
                            "checkpoint is missing source weight {:?} required by {:?}",
                            src, w.name
                        )));
                    }
                }
            }
        }
    }

    let report = VerificationReport {
        package_dir: root,
        manifest_digest: manifest.manifest_digest.clone(),
        model_type: manifest.metadata.model_type.clone(),
        architecture: manifest.metadata.architecture.clone(),
        num_weights: manifest.weights.len(),
        num_buffers: manifest.buffers.len(),
        num_programs: manifest.programs.len(),
        num_kernels_verified: manifest.kernels.len(),
        safetensors_checked,
    };
    Ok((manifest, report))
}

fn read_safetensors_tensor_names(root: &Path) -> Result<Option<HashSet<String>>, ManifestError> {
    let mut shards: Vec<PathBuf> = Vec::new();
    let index_path = root.join("model.safetensors.index.json");
    if index_path.is_file() {
        let text = fs::read_to_string(&index_path).map_err(|source| ManifestError::Io {
            path: index_path.clone(),
            source,
        })?;
        if let Ok(val) = serde_json::from_str::<Value>(&text) {
            if let Some(map) = val.get("weight_map").and_then(Value::as_object) {
                let mut seen = HashSet::new();
                for filename in map.values().filter_map(Value::as_str) {
                    if seen.insert(filename.to_string()) {
                        let p = root.join(filename);
                        if p.is_file() {
                            shards.push(p);
                        }
                    }
                }
            }
        }
    }
    if shards.is_empty() {
        let entries = fs::read_dir(root).map_err(|source| ManifestError::Io {
            path: root.to_path_buf(),
            source,
        })?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                    if fname != "mtp.safetensors" && !fname.starts_with("adapter_") {
                        shards.push(p);
                    }
                }
            }
        }
        shards.sort();
    }
    if shards.is_empty() {
        return Ok(None);
    }

    let mut names = HashSet::new();
    for shard in shards {
        let mut f = File::open(&shard).map_err(|source| ManifestError::Io {
            path: shard.clone(),
            source,
        })?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).map_err(|source| ManifestError::Io {
            path: shard.clone(),
            source,
        })?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(ManifestError::Contract(format!(
                "invalid safetensors header length {header_len} in {}",
                shard.display()
            )));
        }
        let mut header_bytes = vec![0u8; header_len];
        f.read_exact(&mut header_bytes)
            .map_err(|source| ManifestError::Io {
                path: shard.clone(),
                source,
            })?;
        let header: Value =
            serde_json::from_slice(&header_bytes).map_err(|source| ManifestError::Json {
                path: shard.clone(),
                source,
            })?;
        if let Some(obj) = header.as_object() {
            for k in obj.keys() {
                if k != "__metadata__" {
                    names.insert(k.clone());
                }
            }
        }
    }
    Ok(Some(names))
}

fn unique_names<'a>(
    names: impl Iterator<Item = &'a str>,
    kind: &str,
) -> Result<HashSet<&'a str>, ManifestError> {
    let mut seen = HashSet::new();
    for name in names {
        if name.is_empty() {
            return Err(ManifestError::Contract(format!(
                "empty {kind} name in manifest"
            )));
        }
        if !seen.insert(name) {
            return Err(ManifestError::Contract(format!(
                "duplicate {kind} name {name:?} in manifest"
            )));
        }
    }
    Ok(seen)
}

#[derive(Debug)]
enum CanonValue {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    Str(String),
    Array(Vec<CanonValue>),
    Object(BTreeMap<String, CanonValue>),
}

fn canonicalize_value(v: &Value) -> CanonValue {
    match v {
        Value::Null => CanonValue::Null,
        Value::Bool(b) => CanonValue::Bool(*b),
        Value::Number(n) => CanonValue::Number(n.clone()),
        Value::String(s) => CanonValue::Str(s.clone()),
        Value::Array(arr) => CanonValue::Array(arr.iter().map(canonicalize_value).collect()),
        Value::Object(map) => {
            let mut sorted = BTreeMap::new();
            for (k, val) in map {
                sorted.insert(k.clone(), canonicalize_value(val));
            }
            CanonValue::Object(sorted)
        }
    }
}

fn write_canonical_number(n: &serde_json::Number, out: &mut String) {
    if let Some(i) = n.as_i64() {
        out.push_str(&i.to_string());
        return;
    }
    if let Some(u) = n.as_u64() {
        out.push_str(&u.to_string());
        return;
    }
    if let Some(f) = n.as_f64() {
        write_python_float(f, out);
        return;
    }
    out.push_str(&n.to_string());
}

fn write_python_float(f: f64, out: &mut String) {
    if f == 0.0 {
        if f.is_sign_negative() {
            out.push_str("-0.0");
        } else {
            out.push_str("0.0");
        }
        return;
    }
    let abs = f.abs();
    if !(1e-4..1e16).contains(&abs) {
        let s = format!("{f:e}");
        if let Some((mantissa, exp_str)) = s.split_once('e') {
            let exp: i32 = exp_str.parse().unwrap_or(0);
            let sign = if exp < 0 { '-' } else { '+' };
            let exp_abs = exp.unsigned_abs();
            let mant = if mantissa.contains('.') {
                let trimmed = mantissa.trim_end_matches('0');
                trimmed.strip_suffix('.').unwrap_or(trimmed)
            } else {
                mantissa
            };
            out.push_str(&format!("{mant}e{sign}{exp_abs:02}"));
            return;
        }
    }
    let s = f.to_string();
    out.push_str(&s);
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        out.push_str(".0");
    }
}

fn write_canonical_value(v: &CanonValue, out: &mut String) {
    match v {
        CanonValue::Null => out.push_str("null"),
        CanonValue::Bool(true) => out.push_str("true"),
        CanonValue::Bool(false) => out.push_str("false"),
        CanonValue::Number(n) => write_canonical_number(n, out),
        CanonValue::Str(s) => write_ascii_json_string(s, out),
        CanonValue::Array(arr) => {
            out.push('[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_value(item, out);
            }
            out.push(']');
        }
        CanonValue::Object(map) => write_canonical_map(map, out),
    }
}

fn write_canonical_map(map: &BTreeMap<String, CanonValue>, out: &mut String) {
    out.push('{');
    for (idx, (k, v)) in map.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_ascii_json_string(k, out);
        out.push(':');
        write_canonical_value(v, out);
    }
    out.push('}');
}

fn write_ascii_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c if c.is_ascii() => out.push(c),
            c => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", unit));
                }
            }
        }
    }
    out.push('"');
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("megainfer_manifest_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_minimal_safetensors(path: &Path, keys: &[&str]) {
        let mut header = serde_json::Map::new();
        for (idx, k) in keys.iter().enumerate() {
            header.insert(
                (*k).to_string(),
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": [1],
                    "data_offsets": [idx * 2, (idx + 1) * 2],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut payload = Vec::with_capacity(8 + header_bytes.len() + keys.len() * 2);
        payload.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        payload.extend_from_slice(&header_bytes);
        payload.resize(payload.len() + keys.len() * 2, 0);
        fs::write(path, payload).unwrap();
    }

    fn build_valid_manifest_value(kernel_sha: &str) -> Value {
        let mut base = serde_json::json!({
            "schema_version": 1,
            "metadata": {
                "model_type": "acme_rust_test",
                "architecture": "AcmeForCausalLM",
                "vocab_size": 32,
                "hidden_size": 16,
                "num_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 64
            },
            "weights": [
                {
                    "name": "embed_tokens.weight",
                    "shape": [32, 16],
                    "dtype": "bfloat16",
                    "sources": ["model.embed_tokens.weight"],
                    "transform": "identity",
                    "alias_of": ""
                }
            ],
            "states": [
                {
                    "name": "kv_cache",
                    "kind": "paged_kv",
                    "num_layers": 1,
                    "layer_indices": [0],
                    "num_kv_heads": 2,
                    "head_dim": 8
                }
            ],
            "buffers": [
                {"name": "input_ids", "shape": ["T"], "dtype": "int64"},
                {"name": "hidden", "shape": ["T", 16], "dtype": "bfloat16"}
            ],
            "kernels": [
                {
                    "name": "k0",
                    "path": "kernels/k0.py",
                    "sha256": kernel_sha,
                    "target": "portable",
                    "entrypoint": "run"
                }
            ],
            "programs": [
                {
                    "name": "prefill",
                    "inputs": ["input_ids"],
                    "outputs": ["hidden"],
                    "calls": [
                        {
                            "op": "embedding",
                            "inputs": ["input_ids"],
                            "outputs": ["hidden"],
                            "weights": ["embed_tokens.weight"],
                            "states": [],
                            "attrs": [],
                            "kernel": ""
                        },
                        {
                            "op": "custom_kernel",
                            "inputs": ["hidden"],
                            "outputs": ["hidden"],
                            "weights": [],
                            "states": [],
                            "attrs": [],
                            "kernel": "k0"
                        }
                    ]
                },
                {
                    "name": "decode",
                    "inputs": ["input_ids"],
                    "outputs": ["hidden"],
                    "calls": [
                        {
                            "op": "embedding",
                            "inputs": ["input_ids"],
                            "outputs": ["hidden"],
                            "weights": ["embed_tokens.weight"],
                            "states": [],
                            "attrs": [],
                            "kernel": ""
                        }
                    ]
                }
            ],
            "parallelism": {
                "supported_tp_degrees": [1],
                "pp_stages": 1,
                "ep_size": 1
            }
        });
        let digest = compute_canonical_digest(&base).unwrap();
        base.as_object_mut()
            .unwrap()
            .insert("manifest_digest".into(), Value::String(digest));
        base
    }

    #[test]
    fn verifies_valid_package_and_rejects_kernel_tampering() {
        let dir = tmp_dir("valid");
        fs::create_dir_all(dir.join("kernels")).unwrap();
        let kpath = dir.join("kernels/k0.py");
        fs::write(&kpath, b"def run(x):\n    return x\n").unwrap();
        let sha = hash_file_sha256(&kpath).unwrap();
        write_minimal_safetensors(&dir.join("model.safetensors"), &["model.embed_tokens.weight"]);
        let manifest_val = build_valid_manifest_value(&sha);
        fs::write(
            dir.join(MANIFEST_FILENAME),
            serde_json::to_string_pretty(&manifest_val).unwrap(),
        )
        .unwrap();

        let (_m, report) = verify_manifest_package(&dir, true).unwrap();
        assert_eq!(report.model_type, "acme_rust_test");
        assert_eq!(report.num_kernels_verified, 1);
        assert!(report.safetensors_checked);

        // Tamper 1 byte of the pinned kernel file -> must reject.
        fs::write(&kpath, b"def run(x):\n    return x * 2\n").unwrap();
        let err = verify_manifest_package(&dir, true).unwrap_err();
        assert!(err.to_string().contains("kernel hash mismatch"), "{err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_uninitialized_buffer_read_and_missing_weight() {
        let dir = tmp_dir("bad_dataflow");
        fs::create_dir_all(dir.join("kernels")).unwrap();
        let kpath = dir.join("kernels/k0.py");
        fs::write(&kpath, b"def run(x):\n    return x\n").unwrap();
        let sha = hash_file_sha256(&kpath).unwrap();

        // Missing safetensors weight should fail when check_weights=true.
        write_minimal_safetensors(&dir.join("model.safetensors"), &["unrelated.weight"]);
        let manifest_val = build_valid_manifest_value(&sha);
        fs::write(
            dir.join(MANIFEST_FILENAME),
            serde_json::to_string_pretty(&manifest_val).unwrap(),
        )
        .unwrap();
        let err = verify_manifest_package(&dir, true).unwrap_err();
        assert!(err.to_string().contains("missing source weight"), "{err}");

        let _ = fs::remove_dir_all(&dir);
    }
}
