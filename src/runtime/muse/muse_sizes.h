#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "model/muse15.h"

// Pure-host VRAM planner for Muse Glimmer 1.5 (runtime::muse::MuseEngine).
// Covers both prefill backends (--prefill-backend l0 bf16 and --prefill-backend l0-int8 native W4A8)
// and optional vision tower headroom (vision_bytes). Zero Level Zero dependencies.
namespace runtime::muse {

inline constexpr uint32_t kRing = 8192;
inline constexpr uint32_t kSlidingTgt = 34;
inline constexpr uint32_t kFullTgt = 256;
inline constexpr uint32_t kPrefillChunk = 4096;
inline constexpr uint32_t kMaxLenQuantum = 256;

struct MuseSizes {
  size_t weights = 0;       // packed FQ4 linears + lm_head + embed + norms + RoPE table
  size_t kv = 0;            // sliding bf16 rings + global packed 4-bit K/V + scale/offset
  size_t decode = 0;        // decode scratch buffers
  size_t prefill = 0;       // prompt-pass scratch buffers (l0 bf16 or l0-int8 W4A8)

  size_t total() const { return weights + kv + decode + prefill; }
};

inline size_t max_linear_kn(const model::Muse15Desc& d) {
  size_t m = 0;
  for (model::MuseLinearId id : d.layer_linears()) {
    const model::MuseLinear w = d.linear(id);
    m = std::max(m, size_t(w.K) * w.N);
  }
  return m;
}

inline MuseSizes sizes(const model::Muse15Desc& d, uint32_t max_len, bool pf_w4a8) {
  MuseSizes s;
  const uint32_t n_global = d.global_before(d.layers);
  const uint32_t n_sliding = d.sliding_before(d.layers);
  // Weights: text FQ4 tensors + layer norms (4 fp32 vectors/layer) + final norm + fp32 RoPE table.
  s.weights = d.text_weight_bytes() + size_t(d.layers) * 4 * d.hidden * 4 + size_t(d.hidden) * 4 +
              size_t(max_len) * d.head_dim * 4;
  // KV: constant 8192-row bf16 rings on sliding layers + 320 B/pos packed 4-bit cache on global layers.
  s.kv = size_t(n_sliding) * kRing * d.sliding_kv_bytes() + size_t(n_global) * max_len * d.global_kv_bytes();
  // Decode scratch (matches MuseEngine allocations).
  const uint32_t argmax_groups = (d.vocab + 1023u) / 1024u;
  const size_t part_elems = std::max({size_t(2) * d.qkvg_n(), size_t(4) * d.hidden, size_t(1) * 2 * d.inter,
                                      size_t(4) * d.vocab});
  const uint32_t max_tgt = std::max(kSlidingTgt, kFullTgt);
  s.decode = 256u + size_t(d.hidden) * 2 + size_t(d.inter) * 2 + part_elems * 4 + size_t(d.q_n()) * 6 +
             size_t(d.q_heads) * max_tgt * d.head_dim * 4 + size_t(d.q_heads) * max_tgt * 8 + size_t(d.vocab) * 4 +
             size_t(argmax_groups) * 8 + size_t(d.inter) * 2 + size_t(d.inter / 256) * 4 + size_t(d.hidden) * 2 +
             size_t(d.hidden / 256) * 16;
  // Prefill scratch (kPrefillChunk rows + widened global K/V scratch + LUTs + backend-specific buffers).
  const size_t pf_common = size_t(kPrefillChunk) * 4 + size_t(kPrefillChunk) * d.hidden * 2 +
                           size_t(kPrefillChunk) * d.inter * 2 + size_t(kPrefillChunk) * 2 * d.inter * 2 +
                           size_t(kPrefillChunk) * d.q_n() * 6 + size_t(max_len) * d.kv_n() * 4 +
                           size_t(65536) * 6;
  const size_t pf_backend = pf_w4a8
                                ? size_t(kPrefillChunk) * d.inter + size_t(kPrefillChunk) * 4 +
                                      size_t(kPrefillChunk) * (d.inter / 256) * 4
                                : max_linear_kn(d) * 2;
  s.prefill = pf_common + pf_backend;
  return s;
}

inline size_t bytes_per_pos(const model::Muse15Desc& d) {
  const uint32_t n_global = d.global_before(d.layers);
  // global 4-bit KV + widened global bf16 scratch (pf_wk_/pf_wv_) + fp32 RoPE table.
  return size_t(n_global) * d.global_kv_bytes() + size_t(d.kv_n()) * 4 + size_t(d.head_dim) * 4;
}

inline uint32_t max_len_that_fits(const model::Muse15Desc& d, size_t capacity, size_t reserve, bool pf_w4a8,
                                  size_t vision_bytes = 0) {
  const size_t hold = reserve + vision_bytes;
  if (capacity <= hold) return 0;
  const size_t avail = capacity - hold;
  const size_t fixed = sizes(d, 0, pf_w4a8).total();
  if (fixed >= avail) return 0;
  const size_t per = bytes_per_pos(d);
  const size_t raw = (avail - fixed) / per;
  const uint32_t capped = uint32_t(std::min<size_t>(raw, d.trained_max_len));
  return capped / kMaxLenQuantum * kMaxLenQuantum;
}

inline uint32_t served_max_len(const model::Muse15Desc& d, size_t capacity, size_t reserve, bool is_auto,
                               uint32_t explicit_len, bool pf_w4a8, size_t vision_bytes = 0) {
  const uint32_t fit = max_len_that_fits(d, capacity, reserve, pf_w4a8, vision_bytes);
  const uint32_t len = is_auto ? fit : explicit_len;
  const size_t hold = reserve + vision_bytes;
  if (len == 0 || capacity <= hold || sizes(d, len, pf_w4a8).total() > capacity - hold) {
    throw std::runtime_error("Muse Glimmer 1.5 does not fit one card at --max-len " +
                             std::to_string(len ? len : explicit_len) + " (" +
                             (pf_w4a8 ? "l0-int8" : "l0") + "): max_len that fits is " + std::to_string(fit) + ".");
  }
  return len;
}

}  // namespace runtime::muse
