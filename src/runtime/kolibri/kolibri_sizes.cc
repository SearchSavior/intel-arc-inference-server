#include "runtime/kolibri/kolibri_sizes.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>

#include "loader/kolibri1_layout.h"
#include "runtime/control.h"

namespace runtime::kolibri {
namespace {
// The kernels' constants the sizes depend on (src/kernels/kolibri_kernels.h is their home on the host;
// this file stays free of the kernel-dir define - kolibri_capture.cc checks them against it).
constexpr uint32_t kNormG = 20, kAttnTgt = 32, kAttnPart = 130, kArgmaxChunk = 1024, kSlots = 7;
constexpr size_t kLine = 64;   // an empty group's allocation
size_t line(size_t b) { return b ? b : kLine; }

uint32_t count_full(const model::Kolibri1Desc& d, uint32_t first, uint32_t end) {
  uint32_t n = 0;
  for (uint32_t l = first; l < end; ++l) n += d.is_sliding(l) ? 0 : 1;
  return n;
}
}  // namespace

PersistentSizes persistent_sizes(const model::Kolibri1Desc& d, const model::KolPlacement& p, uint32_t dev,
                                 uint32_t max_len) {
  const uint32_t full = count_full(d, p.first(dev), p.end(dev)), sliding = p.count(dev) - full;
  PersistentSizes s;
  s.control = sizeof(Control);
  s.full_k = s.full_v = line(size_t(full) * full_layer_rows_bytes(d, max_len));
  s.ring_k = s.ring_v = line(size_t(sliding) * ring_layer_rows_bytes(d));
  return s;
}

size_t partials_floats(const model::Kolibri1Desc& d) {
  size_t m = 0;
  for (model::KolLinearId id : d.layer_linears()) {
    const model::GemvShape s = d.linear(id).shape;
    m = std::max(m, size_t(s.S) * s.N);
  }
  return m;
}

ScratchSizes scratch_sizes(const model::Kolibri1Desc& d, uint32_t M) {
  ScratchSizes s;
  s.resid = s.x = s.a = s.mo = size_t(M) * d.hidden * 2;
  s.partials = partials_floats(d) * M * 4;
  s.sumsq_a = s.sumsq_r = size_t(kNormG) * M * 4;
  s.attn_q = size_t(M) * d.q_n() * 4;
  s.attn_part = size_t(d.q_heads) * kAttnTgt * std::min(M, kAttnRowsMax) * kAttnPart * 4;
  s.attn_out = size_t(M) * d.q_n() * 2;
  s.logits_r = size_t(M) * d.router_n() * 4;
  s.routes = size_t(d.layers) * M * kRouteWords * 4;
  s.moe_h = size_t(M) * kSlots * d.moe_inter * 2;
  s.logits = size_t(M) * d.vocab * 4;
  s.argmax_part = size_t(M) * ((d.vocab + kArgmaxChunk - 1) / kArgmaxChunk) * 2 * 4;
  return s;
}

// --- Kolibri DSpark: the verify lists ------------------------------------------------------------------
VerifySizes verify_sizes(const model::Kolibri1Desc& d) {
  VerifySizes v;
  static_cast<ScratchSizes&>(v) = scratch_sizes(d, kVerifyRows);
  v.control_hi = sizeof(Control);
  return v;
}
PpLandingLayout verify_landing_layout(const model::Kolibri1Desc& d) {
  return pp_landing_layout(size_t(kVerifyRows) * d.hidden * 2, size_t(kNormG) * kVerifyRows * 4);
}
size_t verify_link_bytes(const model::Kolibri1Desc& d, uint32_t dev) { return dev == 0 ? 0 : verify_landing_layout(d).total; }
size_t verify_device_launches(const model::Kolibri1Desc& d, const model::KolPlacement& p, uint32_t dev, uint32_t M) {
  return device_launches(d, p, dev) + (M > kAttnRowsMax ? size_t(p.count(dev)) * 2 : 0);
}
uint32_t drafter_prefill_r0(uint32_t pos, uint32_t C, uint32_t end, uint32_t window, bool hooked, uint32_t block) {
  const uint32_t stop = pos + C;
  if (hooked && block != 0 && stop < end && stop % block == 0) return C > window ? C - window : 0;
  const uint32_t from = end > window ? end - window : 0;
  return from > pos ? std::min(C, from - pos) : 0;
}
size_t spec_device_bytes(const model::Kolibri1Desc& d, const model::KolPlacement& p, uint32_t dev, const SpecReserve& s) {
  size_t b = 0;
  if (s.verify) b += verify_sizes(d).total() + (p.devices == 2 ? verify_link_bytes(d, dev) : 0);
  if (dev + 1 == p.devices) b += s.drafter + s.replica;
  return b;
}

PpLandingLayout landing_layout(const model::Kolibri1Desc& d) {
  return pp_landing_layout(size_t(kM) * d.hidden * 2, size_t(kNormG) * kM * 4);
}
size_t link_bytes(const model::Kolibri1Desc& d, uint32_t dev) {
  return dev == 0 ? 0 : landing_layout(d).total;
}

size_t device_launches(const model::Kolibri1Desc& d, const model::KolPlacement& p, uint32_t dev) {
  (void)d;
  size_t n = size_t(p.count(dev)) * 15;
  if (dev == 0) n += 2;                     // embed_gather, prep_res_fold SP0
  if (dev + 1 == p.devices) n += 4;         // the head
  return n;
}

size_t decode_launches(const model::Kolibri1Desc& d, const model::KolPlacement& p) {
  size_t n = 0;
  for (uint32_t dev = 0; dev < p.devices; ++dev) n += device_launches(d, p, dev);
  return n;
}

// --- the prefill chunk ---------------------------------------------------------------------
namespace {
constexpr uint32_t kPfHdrWords = (4 + 384 + 1 + 15) / 16 * 16;   // kernels::kolibri::pf_hdr::words()
constexpr uint32_t kSlabLinears = 2;                              // q||k||v, o_proj
}  // namespace

uint32_t pf_tiles(const model::Kolibri1Desc& d, uint32_t C) {
  return (C * d.top_k + d.experts * (kPfTm - 1)) / kPfTm + (C + kPfTm - 1) / kPfTm;
}
size_t pf_block_gu_bytes(const model::Kolibri1Desc& d) { return size_t(d.hidden) * 2 * d.moe_inter * 2; }
size_t pf_block_dn_bytes(const model::Kolibri1Desc& d) { return size_t(d.moe_inter) * d.hidden * 2; }
uint32_t pf_batch_blocks_gu(const model::Kolibri1Desc& d) { return uint32_t(kPfBatchBytes / pf_block_gu_bytes(d)); }
uint32_t pf_batch_blocks_dn(const model::Kolibri1Desc& d) { return uint32_t(kPfBatchBytes / pf_block_dn_bytes(d)); }
uint32_t pf_batches_gu(const model::Kolibri1Desc& d) {
  const uint32_t per = pf_batch_blocks_gu(d);
  return (d.experts + 1 + per - 1) / per;
}
uint32_t pf_batches_dn(const model::Kolibri1Desc& d) {
  const uint32_t per = pf_batch_blocks_dn(d);
  return (d.experts + 1 + per - 1) / per;
}

PrefillSizes prefill_sizes(const model::Kolibri1Desc& d) {
  const size_t C = kPfC, T = pf_tiles(d, kPfC), R = T * kPfTm;
  uint32_t ld = 0, kmax = 0;
  for (model::KolLinearId id : d.layer_linears()) {
    const model::GemvShape s = d.linear(id).shape;
    ld = std::max(ld, pf_ld(s.N));
    kmax = std::max(kmax, s.K);
  }
  PrefillSizes s;
  s.ids = C * 4;
  s.resid = s.x = s.a = s.mo = C * d.hidden * 2;
  s.partials = C * ld * 4;
  s.slab = size_t(kmax) * kPfSlab * 2;
  s.sumsq_a = s.sumsq_r = size_t(kNormG) * C * 4;
  s.attn_q = C * d.q_n() * 4;
  s.attn_out = C * d.q_n() * 2;
  s.logits = C * d.router_n() * 4;
  s.routes = size_t(d.layers) * C * kRouteWords * 4;
  s.hdr = size_t(kPfHdrWords) * 4;
  s.tiles = T * 2 * 4;
  s.row_tok = R * 4;
  s.pair_row = C * d.top_k * 4;
  s.xg = R * d.hidden * 2;
  s.h = R * d.moe_inter * 2;
  s.w = kPfBatchBytes;
  return s;
}

PpLandingLayout pf_landing_layout(const model::Kolibri1Desc& d) {
  return pp_landing_layout(size_t(kPfC) * d.hidden * 2, size_t(kNormG) * kPfC * 4);
}
size_t pf_link_bytes(const model::Kolibri1Desc& d, uint32_t dev) {
  return dev == 0 ? 0 : pf_landing_layout(d).total;
}

size_t prefill_device_launches(const model::Kolibri1Desc& d, const model::KolPlacement& p, uint32_t dev) {
  size_t slabs = 0;
  for (model::KolLinearId id : d.layer_linears()) slabs += pf_slabs(d.linear(id).shape.N);
  static_assert(kSlabLinears == 2, "q||k||v and o_proj");
  // norm, 2 x slabs, prep, flash, fold _Z + post_add, norm, router, route, sort, gather, gate||up and
  // down batches x 2, combine, fold SP0 + post_add
  const size_t per_layer = 1 + 2 * slabs + 1 + 1 + 2 + 1 + 1 + 1 + 1 + 1 + 2 * (pf_batches_gu(d) + pf_batches_dn(d)) + 1 + 2;
  size_t n = size_t(p.count(dev)) * per_layer;
  if (dev == 0) n += 2;   // pf_embed_gather, pf_res_fold SP0
  return n;
}
size_t prefill_chunk_launches(const model::Kolibri1Desc& d, const model::KolPlacement& p) {
  size_t n = 0;
  for (uint32_t dev = 0; dev < p.devices; ++dev) n += prefill_device_launches(d, p, dev);
  return n;
}

std::vector<size_t> pp_layer_bytes(const model::Kolibri1Desc& d, uint32_t max_len) {
  const size_t w = loader::kol_layer_bytes(d).total();
  std::vector<size_t> v(d.layers);
  for (uint32_t l = 0; l < d.layers; ++l)
    v[l] = w + (d.is_sliding(l) ? ring_bytes_per_layer(d) : full_bytes_per_layer(d, max_len));
  return v;
}

namespace {
size_t fixed_state(const model::Kolibri1Desc& d) {
  return sizeof(Control) + scratch_sizes(d).total();
}
// a device's prefill scratch and its prefill link (two devices), when the run prefills.
size_t prefill_state(const model::Kolibri1Desc& d, uint32_t devices, uint32_t dev, bool prefill) {
  if (!prefill) return 0;
  return prefill_sizes(d).total() + (devices > 1 ? pf_link_bytes(d, dev) : 0);
}
}  // namespace

PpBalance pp_split(const model::Kolibri1Desc& d, uint32_t max_len, bool int8_head, bool prefill,
                   const SpecReserve& spec) {
  if (d.layers < 2) throw std::invalid_argument(d.name + ": " + std::to_string(d.layers) + " layer(s), nothing to split");
  const size_t rope = d.rope_table_bytes(max_len), state = fixed_state(d);
  const model::KolPlacement two = model::KolPlacement::two(d, 1);   // the spec terms do not depend on the split
  const size_t dev0 = loader::kol_embed_bytes(d) + rope + state + link_bytes(d, 0) + prefill_state(d, 2, 0, prefill) +
                      spec_device_bytes(d, two, 0, spec);
  const size_t dev1 = loader::kol_final_norm_bytes(d) + loader::kol_lm_head_bytes(d, int8_head) + rope + state +
                      link_bytes(d, 1) + prefill_state(d, 2, 1, prefill) + spec_device_bytes(d, two, 1, spec);
  return pp_balance(pp_layer_bytes(d, max_len), dev0, dev1);
}

std::vector<DevicePlan> plan(const model::Kolibri1Desc& d, const model::KolPlacement& p, uint32_t max_len,
                             bool int8_head, bool debug_tap, bool prefill, const SpecReserve& spec) {
  model::validate(p, d);
  std::vector<DevicePlan> out(p.devices);
  for (uint32_t dev = 0; dev < p.devices; ++dev) {
    DevicePlan& dp = out[dev];
    dp.device = dev;
    dp.weights = loader::kol_device_weight_bytes(d, p, dev, int8_head);
    dp.rope = loader::kol_device_has_sliding(d, p, dev) ? d.rope_table_bytes(max_len) : 0;
    dp.model = dp.weights + dp.rope;
    const PersistentSizes ps = persistent_sizes(d, p, dev, max_len);
    dp.full_kv = ps.full_k + ps.full_v;
    dp.rings = ps.ring_k + ps.ring_v;
    dp.kv = ps.kv();
    dp.link = p.devices > 1 ? link_bytes(d, dev) : 0;
    dp.decode_state = ps.control + scratch_sizes(d).total() + (debug_tap ? tap_bytes(d) : 0) + dp.link;
    dp.prefill_scratch = prefill_state(d, p.devices, dev, prefill);
    // Kolibri DSpark: the drafter and its replica as `drafter`, the verify terms in decode_state.
    if (dev + 1 == p.devices) dp.drafter = spec.drafter + spec.replica;
    dp.decode_state += spec_device_bytes(d, p, dev, spec) - dp.drafter;
  }
  return out;
}

uint32_t max_len_that_fits(const model::Kolibri1Desc& d, const model::KolPlacement& p, bool int8_head,
                           const std::array<size_t, kPpDevices>& device_bytes, size_t reserve, uint32_t cap,
                           bool prefill, const SpecReserve& spec) {
  if (cap == 0 || cap > d.trained_max_len) cap = d.trained_max_len;
  if (cap < kMaxLenQuantum)
    throw std::invalid_argument("kolibri::max_len_that_fits: the cap " + std::to_string(cap) + " is below one " +
                                std::to_string(kMaxLenQuantum) + "-position quantum");
  const auto fits = [&](uint32_t len) {
    const std::vector<DevicePlan> pl = plan(d, p, len, int8_head, false, prefill, spec);
    for (uint32_t i = 0; i < p.devices; ++i)
      if (pl[i].total() + reserve > device_bytes[i]) return false;
    return true;
  };
  // Every term is non-decreasing in max_len on every device: the quanta that fit are a prefix.
  uint32_t lo = std::min(kMinAutoMaxLen, cap) / kMaxLenQuantum, hi = cap / kMaxLenQuantum;
  if (!fits(lo * kMaxLenQuantum)) return 0;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo + 1) / 2;
    if (fits(mid * kMaxLenQuantum))
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo * kMaxLenQuantum;
}

PpChoice pp_split_and_len(const model::Kolibri1Desc& d, bool int8_head,
                          const std::array<size_t, kPpDevices>& device_bytes, size_t reserve, uint32_t cap,
                          bool prefill, const SpecReserve& spec) {
  uint32_t best_len = 0;
  for (uint32_t s = 1; s < d.layers; ++s) {
    const uint32_t len =
        max_len_that_fits(d, model::KolPlacement::two(d, s), int8_head, device_bytes, reserve, cap, prefill, spec);
    best_len = std::max(best_len, len);
  }
  if (best_len == 0) return {};
  // At that length, the split by bytes - the pipeline-parallel rule - among the splits that reach it.
  const PpBalance b = pp_split(d, best_len, int8_head, prefill, spec);
  if (max_len_that_fits(d, model::KolPlacement::two(d, b.split), int8_head, device_bytes, reserve, cap, prefill, spec) ==
      best_len)
    return {b.split, best_len};
  for (uint32_t s = 1; s < d.layers; ++s)   // the balanced split does not reach it: the first that does
    if (max_len_that_fits(d, model::KolPlacement::two(d, s), int8_head, device_bytes, reserve, cap, prefill, spec) ==
        best_len)
      return {s, best_len};
  return {};
}

bool fits_one_card(const model::Kolibri1Desc& d, bool int8_head, size_t device_bytes, size_t reserve, bool prefill,
                   const SpecReserve& spec) {
  const uint32_t len = std::min(kMinAutoMaxLen, d.trained_max_len);
  const std::vector<DevicePlan> pl =
      plan(d, model::KolPlacement::one(d), len, int8_head, false, prefill, spec);
  return pl[0].total() + reserve <= device_bytes;
}

std::string describe(const std::vector<DevicePlan>& p, const model::KolPlacement& pl, uint32_t max_len,
                     const std::array<size_t, kPpDevices>& device_bytes, size_t reserve) {
  std::string head;
  if (pl.devices > 1)
    head = std::format("pipeline plan at max_len {:d}, split {:d} (device 0 layers [0, {:d}), device 1 "
      "layers [{:d}, {:d})):", max_len, pl.split, pl.split, pl.split, pl.layers);
  else
    head = std::format("plan at max_len {:d} (one card, layers [0, {:d})):", max_len, pl.layers);
  std::string out = head;
  for (const DevicePlan& dp : p) {
    const std::string label = "\n  device " + std::to_string(dp.device);
    out += format_memory(label.c_str(), dp, device_bytes[dp.device]);
    std::string tail;
    tail = std::format("; + reserve {:.3f} GB = {:.3f} GB (weights {:.3f} GB, RoPE {:.3f} GB, full KV {:.3f} GB, "
      "rings {:.3f} GB, hand-off {:d} B)", reserve / 1e9, (dp.total() + reserve) / 1e9, dp.weights / 1e9,
      dp.rope / 1e9, dp.full_kv / 1e9, dp.rings / 1e9, dp.link);
    out += tail;
  }
  return out;
}

// --- prefix-cache snapshots ---------------------------------------------------------------
std::vector<SnapRun> state_runs(const model::Kolibri1Desc& d, const model::KolPlacement& p, uint32_t pos) {
  model::validate(p, d);
  const uint32_t W = state_positions(d), R = model::Kolibri1Desc::kRing;
  if (W > R)
    throw std::invalid_argument("runtime::kolibri::state_runs: the ring's " + std::to_string(R) +
                                " slots cannot hold the window's " + std::to_string(W) + " positions");
  const size_t row = size_t(d.kv_n()) * 2;
  std::vector<SnapRun> runs;
  for (SnapTensor t : {SnapTensor::RingK, SnapTensor::RingV}) {
    for (uint32_t l = 0; l < d.layers; ++l) {
      if (!d.is_sliding(l)) continue;
      const uint32_t dev = p.device_of(l);
      const size_t base = size_t(d.sliding_before(l) - d.sliding_before(p.first(dev))) * ring_layer_rows_bytes(d);
      // Positions q in [pos - W, pos): those below 0 first (one zero run over their slots
      // [R - (W - pos), R)), then the rest through the ring, split where the slots wrap.
      int64_t q = int64_t(pos) - int64_t(W);
      const int64_t end = int64_t(pos);
      if (q < 0) {
        const uint32_t n = uint32_t(-q);
        runs.push_back({dev, t, base + size_t(R - n) * row, size_t(n) * row, true});
        q = 0;
      }
      while (q < end) {
        const uint32_t slot = uint32_t(q) & (R - 1);
        const uint32_t n = uint32_t(std::min<int64_t>(end - q, int64_t(R - slot)));
        runs.push_back({dev, t, base + size_t(slot) * row, size_t(n) * row, false});
        q += n;
      }
    }
  }
  return runs;
}

std::vector<SnapRun> kv_runs(const model::Kolibri1Desc& d, const model::KolPlacement& p, uint32_t max_len,
                             uint32_t begin, uint32_t end) {
  model::validate(p, d);
  if (begin > end || end > max_len)
    throw std::invalid_argument("runtime::kolibri::kv_runs: range [" + std::to_string(begin) + ", " +
                                std::to_string(end) + ") is not within [0, max_len " + std::to_string(max_len) + ")");
  std::vector<SnapRun> runs;
  if (begin == end) return runs;
  const size_t row = size_t(d.kv_n()) * 2;
  for (SnapTensor t : {SnapTensor::FullK, SnapTensor::FullV}) {
    for (uint32_t l = 0; l < d.layers; ++l) {
      if (d.is_sliding(l)) continue;
      const uint32_t dev = p.device_of(l);
      const size_t base = size_t(d.full_before(l) - d.full_before(p.first(dev))) * full_layer_rows_bytes(d, max_len);
      runs.push_back({dev, t, base + size_t(begin) * row, size_t(end - begin) * row, false});
    }
  }
  return runs;
}

}  // namespace runtime::kolibri
