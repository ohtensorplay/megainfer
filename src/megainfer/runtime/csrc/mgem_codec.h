// Copyright 2026 TensorPlay Authors
// SPDX-License-Identifier: Apache-2.0
//
// Header-only zero-dependency C++17 MGEM binary wire decoder & safety guard.
// Drops directly into Unitree Go2 / ROS 2 / embedded edge controllers to consume
// frames produced by ``megainfer.runtime.embodied.PolicyStreamCodec``:
//
// Wire layout (little-endian):
//   [0..3]   magic            = "MGEM"
//   [4..5]   version          = uint16 (1)
//   [6..9]   meta_len         = uint32 UTF-8 JSON metadata byte length
//   [10..13] payload_len      = uint32 raw float32 action bytes (H * D * 4)
//   [14 .. 14+meta_len)       JSON metadata
//   [14+meta_len .. end)      float32[chunk_horizon][action_dim]

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace mgem {

constexpr uint16_t kWireVersion = 1;
constexpr size_t kHeaderBytes = 14;

struct PolicyFrame {
  std::string embodiment_id;
  std::string norm_digest;
  std::string source;
  int64_t obs_ts_ns = 0;
  int64_t infer_done_ts_ns = 0;
  int64_t policy_version = 0;
  int32_t chunk_horizon = 0;
  int32_t action_dim = 0;
  int32_t frozen_prefix_steps = 0;
  int64_t safety_epoch = 0;
  std::vector<float> actions;  // row-major [chunk_horizon * action_dim]

  const float* step_ptr(int32_t step_idx) const {
    return actions.data() + static_cast<size_t>(step_idx) * static_cast<size_t>(action_dim);
  }
};

namespace detail {

inline uint16_t read_u16_le(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline bool extract_json_int(const std::string& json, const char* key, int64_t& out) {
  std::string needle = std::string("\"") + key + "\":";
  size_t pos = json.find(needle);
  if (pos == std::string::npos) return false;
  pos += needle.size();
  while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
  if (pos >= json.size()) return false;
  char* end_ptr = nullptr;
  long long val = std::strtoll(json.c_str() + pos, &end_ptr, 10);
  if (end_ptr == json.c_str() + pos) return false;
  out = static_cast<int64_t>(val);
  return true;
}

inline bool extract_json_str(const std::string& json, const char* key, std::string& out) {
  std::string needle = std::string("\"") + key + "\":\"";
  size_t pos = json.find(needle);
  if (pos == std::string::npos) return false;
  pos += needle.size();
  size_t end = json.find('"', pos);
  if (end == std::string::npos) return false;
  out = json.substr(pos, end - pos);
  return true;
}

}  // namespace detail

inline bool decode_frame(const uint8_t* data, size_t len, PolicyFrame& out, std::string* err = nullptr) {
  if (!data || len < kHeaderBytes) {
    if (err) *err = "truncated MGEM header";
    return false;
  }
  if (std::memcmp(data, "MGEM", 4) != 0) {
    if (err) *err = "invalid MGEM magic";
    return false;
  }
  const uint16_t version = detail::read_u16_le(data + 4);
  if (version != kWireVersion) {
    if (err) *err = "unsupported MGEM version";
    return false;
  }
  const uint32_t meta_len = detail::read_u32_le(data + 6);
  const uint32_t payload_len = detail::read_u32_le(data + 10);
  if (kHeaderBytes + static_cast<size_t>(meta_len) + static_cast<size_t>(payload_len) != len) {
    if (err) *err = "MGEM frame length mismatch";
    return false;
  }

  std::string meta(reinterpret_cast<const char*>(data + kHeaderBytes), meta_len);
  int64_t horizon = 0, dim = 0, frozen = 0;
  if (!detail::extract_json_str(meta, "embodiment_id", out.embodiment_id) ||
      !detail::extract_json_int(meta, "obs_ts_ns", out.obs_ts_ns) ||
      !detail::extract_json_int(meta, "infer_done_ts_ns", out.infer_done_ts_ns) ||
      !detail::extract_json_int(meta, "policy_version", out.policy_version) ||
      !detail::extract_json_int(meta, "chunk_horizon", horizon) ||
      !detail::extract_json_int(meta, "action_dim", dim) ||
      !detail::extract_json_int(meta, "safety_epoch", out.safety_epoch)) {
    if (err) *err = "missing required MGEM metadata fields";
    return false;
  }
  detail::extract_json_int(meta, "frozen_prefix_steps", frozen);
  detail::extract_json_str(meta, "norm_digest", out.norm_digest);
  detail::extract_json_str(meta, "source", out.source);

  if (horizon <= 0 || dim <= 0) {
    if (err) *err = "invalid chunk_horizon or action_dim";
    return false;
  }
  const size_t n_floats = static_cast<size_t>(horizon) * static_cast<size_t>(dim);
  if (n_floats * sizeof(float) != static_cast<size_t>(payload_len)) {
    if (err) *err = "MGEM float32 payload size mismatch";
    return false;
  }

  out.chunk_horizon = static_cast<int32_t>(horizon);
  out.action_dim = static_cast<int32_t>(dim);
  out.frozen_prefix_steps = static_cast<int32_t>(frozen);
  out.actions.resize(n_floats);
  std::memcpy(out.actions.data(), data + kHeaderBytes + meta_len, payload_len);
  return true;
}

class ActionSafetyGuard {
 public:
  ActionSafetyGuard(std::vector<float> min_vals,
                    std::vector<float> max_vals,
                    std::vector<float> max_delta = {},
                    int64_t max_frame_age_ns = 250'000'000)
      : min_vals_(std::move(min_vals)),
        max_vals_(std::move(max_vals)),
        max_delta_(std::move(max_delta)),
        max_frame_age_ns_(max_frame_age_ns),
        last_action_(min_vals_.size(), 0.0f) {}

  void set_safety_epoch(int64_t epoch) { expected_epoch_ = epoch; }
  void set_expected_norm_digest(std::string digest) { expected_norm_digest_ = std::move(digest); }

  bool accept_frame(const PolicyFrame& frame, int64_t now_ns, std::string* reason = nullptr) const {
    if (frame.safety_epoch != expected_epoch_) {
      if (reason) *reason = "safety_epoch mismatch";
      return false;
    }
    if (!expected_norm_digest_.empty() && frame.norm_digest != expected_norm_digest_) {
      if (reason) *reason = "norm_digest mismatch";
      return false;
    }
    if (static_cast<size_t>(frame.action_dim) != min_vals_.size()) {
      if (reason) *reason = "action_dim mismatch";
      return false;
    }
    if (max_frame_age_ns_ > 0 && (now_ns - frame.obs_ts_ns) > max_frame_age_ns_) {
      if (reason) *reason = "watchdog: frame stale";
      return false;
    }
    return true;
  }

  // Clamp one action vector through bounds + slew-rate + finite check.
  std::vector<float> sanitize(const float* raw_action, size_t dim) {
    std::vector<float> out(min_vals_.size(), 0.0f);
    const size_t n = std::min(dim, min_vals_.size());
    for (size_t i = 0; i < n; ++i) {
      float v = std::isfinite(raw_action[i]) ? raw_action[i] : last_action_[i];
      if (!max_delta_.empty() && i < max_delta_.size()) {
        const float d = max_delta_[i];
        v = std::max(last_action_[i] - d, std::min(last_action_[i] + d, v));
      }
      v = std::max(min_vals_[i], std::min(max_vals_[i], v));
      out[i] = v;
    }
    last_action_ = out;
    return out;
  }

  // Watchdog decay toward zero / safe pose when policy stream times out.
  std::vector<float> watchdog_decay(float decay = 0.8f) {
    for (size_t i = 0; i < last_action_.size(); ++i) {
      last_action_[i] *= decay;
    }
    return last_action_;
  }

 private:
  std::vector<float> min_vals_;
  std::vector<float> max_vals_;
  std::vector<float> max_delta_;
  int64_t max_frame_age_ns_ = 250'000'000;
  int64_t expected_epoch_ = 0;
  std::string expected_norm_digest_;
  std::vector<float> last_action_;
};

}  // namespace mgem
