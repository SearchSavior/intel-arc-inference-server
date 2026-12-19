#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "model/muse15.h"
#include "runtime/gpu_state.h"

// Pure-host VRAM planner and C++26 gpu_state reflection contract for Muse Glimmer 1.5 (runtime::muse::MuseEngine).
// Covers both prefill backends (--prefill-backend l0 bf16 and --prefill-backend l0-int8 native W4A8) and optional
// vision tower headroom (vision_bytes). Zero Level Zero dependencies.
namespace runtime::muse {

namespace gs = runtime::gpu_state;

inline constexpr uint32_t kRing = 8192;
inline constexpr uint32_t kRingKeep = 2047;       // sliding window 2048 includes the query -> 2047 past keys kept
inline constexpr uint32_t kBlock = 2048;          // prefix cache block stride
inline constexpr uint32_t kSlidingTgt = 34;
inline constexpr uint32_t kFullTgt = 256;
inline constexpr uint32_t kPrefillChunk = 4096;
inline constexpr uint32_t kMaxLenQuantum = 256;

enum class MuseSnapTensor : uint32_t { RingK, RingV, GlobalK, GlobalV, GlobalKvSo };
using MuseSnap = gs::Snapshot<MuseSnapTensor>;

struct WeightSizes {
  [[=gs::constant]] size_t linears = 0;      // packed FQ4 linears + lm_head + embed_tokens
  [[=gs::constant]] size_t norms = 0;        // 4 fp32 norms/layer + final fp32 norm
  [[=gs::constant]] size_t rope = 0;         // fp32 RoPE table [max_len][head_dim]
};

struct PersistentSizes {
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("restoring the sequence position reconstructs control")]]
  size_t ctrl = 0;
  [[=gs::kv, =gs::zero_on_reset, =MuseSnap{MuseSnapTensor::RingK}]] size_t ring_k = 0;
  [[=gs::kv, =gs::zero_on_reset, =MuseSnap{MuseSnapTensor::RingV}]] size_t ring_v = 0;
  [[=gs::kv, =gs::zero_on_reset, =MuseSnap{MuseSnapTensor::GlobalK}]] size_t global_k = 0;
  [[=gs::kv, =gs::zero_on_reset, =MuseSnap{MuseSnapTensor::GlobalV}]] size_t global_v = 0;
  [[=gs::kv, =gs::zero_on_reset, =MuseSnap{MuseSnapTensor::GlobalKvSo}]] size_t global_kv_so = 0;
};

struct DecodeScratchSizes {
  [[=gs::scratch]] size_t h = 0;
  [[=gs::scratch]] size_t xq = 0;
  [[=gs::scratch]] size_t part = 0;
  [[=gs::scratch]] size_t qv = 0;
  [[=gs::scratch]] size_t g = 0;
  [[=gs::scratch]] size_t attn_acc = 0;
  [[=gs::scratch]] size_t attn_ms = 0;
  [[=gs::scratch]] size_t attn_out = 0;
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t argmax_part = 0;
  [[=gs::scratch]] size_t sw_h = 0;
  [[=gs::scratch]] size_t sw_amax = 0;
  [[=gs::scratch]] size_t post_a = 0;
  [[=gs::scratch]] size_t post_ssa = 0;
  [[=gs::scratch]] size_t post_ssh = 0;
  [[=gs::scratch]] size_t post_mh = 0;
  [[=gs::scratch]] size_t post_mn = 0;
};

struct PrefillScratchSizes {
  [[=gs::scratch]] size_t pf_ids = 0;
  [[=gs::scratch]] size_t pf_h = 0;
  [[=gs::scratch]] size_t pf_xq = 0;
  [[=gs::scratch]] size_t pf_part = 0;
  [[=gs::scratch]] size_t pf_q = 0;
  [[=gs::scratch]] size_t pf_g = 0;
  [[=gs::scratch]] size_t pf_attn = 0;
  [[=gs::scratch]] size_t pf_wk = 0;
  [[=gs::scratch]] size_t pf_wv = 0;
  [[=gs::constant]] size_t pf_silu_tab = 0;
  [[=gs::constant]] size_t pf_sig_tab = 0;
  [[=gs::scratch]] size_t pf_w = 0;
  [[=gs::scratch]] size_t pf_xq_i8 = 0;
  [[=gs::scratch]] size_t pf_xs = 0;
  [[=gs::scratch]] size_t pf_xsum = 0;
};

static_assert(gs::sizes_problem<WeightSizes, MuseSnapTensor>().empty(),
              gs::sizes_problem<WeightSizes, MuseSnapTensor>());
static_assert(gs::sizes_problem<PersistentSizes, MuseSnapTensor>().empty(),
              gs::sizes_problem<PersistentSizes, MuseSnapTensor>());
static_assert(gs::sizes_problem<DecodeScratchSizes, MuseSnapTensor>().empty(),
              gs::sizes_problem<DecodeScratchSizes, MuseSnapTensor>());
static_assert(gs::sizes_problem<PrefillScratchSizes, MuseSnapTensor>().empty(),
              gs::sizes_problem<PrefillScratchSizes, MuseSnapTensor>());
static_assert(gs::snapshot_problem<MuseSnapTensor, PersistentSizes>().empty(),
              gs::snapshot_problem<MuseSnapTensor, PersistentSizes>());

struct MusePlan {
  WeightSizes weight;
  PersistentSizes persistent;
  DecodeScratchSizes decode;
  PrefillScratchSizes prefill;
};

struct MuseSizes {
  size_t weights = 0;       // packed FQ4 linears + lm_head + embed + norms + RoPE table
  size_t kv = 0;            // sliding bf16 rings + global packed 4-bit K/V + scale/offset
  size_t decode = 0;        // decode scratch + control block
  size_t prefill = 0;       // prompt-pass scratch + LUTs (l0 bf16 or l0-int8 W4A8)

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

inline MusePlan plan(const model::Muse15Desc& d, uint32_t max_len, bool pf_w4a8) {
  MusePlan p{};
  const uint32_t n_global = d.global_before(d.layers);
  const uint32_t n_sliding = d.sliding_before(d.layers);

  p.weight.linears = d.text_weight_bytes();
  p.weight.norms = size_t(d.layers) * 4 * d.hidden * 4 + size_t(d.hidden) * 4;
  p.weight.rope = size_t(max_len) * d.head_dim * 4;

  p.persistent.ctrl = 256u;
  p.persistent.ring_k = size_t(n_sliding) * kRing * d.kv_n() * 2;
  p.persistent.ring_v = size_t(n_sliding) * kRing * d.kv_n() * 2;
  p.persistent.global_k = size_t(n_global) * max_len * (d.kv_n() / 2);
  p.persistent.global_v = size_t(n_global) * max_len * (d.kv_n() / 2);
  p.persistent.global_kv_so = size_t(n_global) * max_len * (d.kv_n() / d.kv_group) * 8;

  const uint32_t argmax_groups = (d.vocab + 1023u) / 1024u;
  const size_t part_elems = std::max({size_t(2) * d.qkvg_n(), size_t(4) * d.hidden, size_t(1) * 2 * d.inter,
                                      size_t(4) * d.vocab});
  const uint32_t max_tgt = std::max(kSlidingTgt, kFullTgt);
  p.decode.h = size_t(d.hidden) * 2;
  p.decode.xq = size_t(d.inter) * 2;
  p.decode.part = part_elems * 4;
  p.decode.qv = size_t(d.q_n()) * 2;
  p.decode.g = size_t(d.q_n()) * 2;
  p.decode.attn_acc = size_t(d.q_heads) * max_tgt * d.head_dim * 4;
  p.decode.attn_ms = size_t(d.q_heads) * max_tgt * 8;
  p.decode.attn_out = size_t(d.q_n()) * 2;
  p.decode.logits = size_t(d.vocab) * 4;
  p.decode.argmax_part = size_t(argmax_groups) * 8;
  p.decode.sw_h = size_t(d.inter) * 2;
  p.decode.sw_amax = size_t(d.inter / 256) * 4;
  p.decode.post_a = size_t(d.hidden) * 2;
  p.decode.post_ssa = size_t(d.hidden / 256) * 4;
  p.decode.post_ssh = size_t(d.hidden / 256) * 4;
  p.decode.post_mh = size_t(d.hidden / 256) * 4;
  p.decode.post_mn = size_t(d.hidden / 256) * 4;

  p.prefill.pf_ids = size_t(kPrefillChunk) * 4;
  p.prefill.pf_h = size_t(kPrefillChunk) * d.hidden * 2;
  p.prefill.pf_xq = size_t(kPrefillChunk) * d.inter * 2;
  p.prefill.pf_part = size_t(kPrefillChunk) * 2 * d.inter * 2;
  p.prefill.pf_q = size_t(kPrefillChunk) * d.q_n() * 2;
  p.prefill.pf_g = size_t(kPrefillChunk) * d.q_n() * 2;
  p.prefill.pf_attn = size_t(kPrefillChunk) * d.q_n() * 2;
  p.prefill.pf_wk = size_t(max_len) * d.kv_n() * 2;
  p.prefill.pf_wv = size_t(max_len) * d.kv_n() * 2;
  p.prefill.pf_silu_tab = size_t(65536) * 4;
  p.prefill.pf_sig_tab = size_t(65536) * 2;
  if (pf_w4a8) {
    p.prefill.pf_xq_i8 = size_t(kPrefillChunk) * d.inter;
    p.prefill.pf_xs = size_t(kPrefillChunk) * 4;
    p.prefill.pf_xsum = size_t(kPrefillChunk) * (d.inter / 256) * 4;
  } else {
    p.prefill.pf_w = max_linear_kn(d) * 2;
  }
  return p;
}

inline MuseSizes sizes(const model::Muse15Desc& d, uint32_t max_len, bool pf_w4a8) {
  const MusePlan p = plan(d, max_len, pf_w4a8);
  MuseSizes s;
  s.weights = gs::bytes(p.weight);
  s.kv = gs::bytes(p.persistent, gs::Group::Kv);
  s.decode = gs::bytes(p.persistent, gs::Group::State) + gs::bytes(p.decode);
  s.prefill = gs::bytes(p.prefill);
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
