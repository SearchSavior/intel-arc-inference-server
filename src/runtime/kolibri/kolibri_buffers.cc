#include "runtime/kolibri/kolibri_buffers.h"

#include <cstring>
#include <stdexcept>
#include <string>

#include "l0/cmdlist.h"

namespace runtime::kolibri {

KolibriBuffers::KolibriBuffers(l0::Context& ctx, const model::Kolibri1Desc& d, const model::KolPlacement& p,
                               uint32_t dev, uint32_t len)
    : control(ctx, l0::MemKind::Shared, persistent_sizes(d, p, dev, len).control),
      full_k(ctx, l0::MemKind::Device, persistent_sizes(d, p, dev, len).full_k),
      full_v(ctx, l0::MemKind::Device, persistent_sizes(d, p, dev, len).full_v),
      ring_k(ctx, l0::MemKind::Device, persistent_sizes(d, p, dev, len).ring_k),
      ring_v(ctx, l0::MemKind::Device, persistent_sizes(d, p, dev, len).ring_v),
      resid(ctx, l0::MemKind::Device, scratch_sizes(d).resid),
      x(ctx, l0::MemKind::Device, scratch_sizes(d).x),
      a(ctx, l0::MemKind::Device, scratch_sizes(d).a),
      mo(ctx, l0::MemKind::Device, scratch_sizes(d).mo),
      partials(ctx, l0::MemKind::Device, scratch_sizes(d).partials),
      sumsq_a(ctx, l0::MemKind::Device, scratch_sizes(d).sumsq_a),
      sumsq_r(ctx, l0::MemKind::Device, scratch_sizes(d).sumsq_r),
      attn_q(ctx, l0::MemKind::Device, scratch_sizes(d).attn_q),
      attn_part(ctx, l0::MemKind::Device, scratch_sizes(d).attn_part),
      attn_out(ctx, l0::MemKind::Device, scratch_sizes(d).attn_out),
      logits_r(ctx, l0::MemKind::Device, scratch_sizes(d).logits_r),
      routes(ctx, l0::MemKind::Device, scratch_sizes(d).routes),
      moe_h(ctx, l0::MemKind::Device, scratch_sizes(d).moe_h),
      logits(ctx, l0::MemKind::Device, scratch_sizes(d).logits),
      argmax_part(ctx, l0::MemKind::Device, scratch_sizes(d).argmax_part),
      desc(d),
      placement(p),
      device(dev),
      max_len(len) {
  model::validate(p, d);
}

namespace {
// Layer `layer`'s index among this device's full (or sliding) layers.
uint32_t kind_index(const model::Kolibri1Desc& d, uint32_t first, uint32_t layer) {
  const bool sliding = d.is_sliding(layer);
  uint32_t n = 0;
  for (uint32_t l = first; l < layer; ++l) n += d.is_sliding(l) == sliding ? 1 : 0;
  return n;
}
// k_layer / v_layer: the layer's rows in `ring` (a sliding layer) or `full`.
void* layer_rows(const KolibriBuffers& b, uint32_t layer, const l0::Mem& ring, const l0::Mem& full) {
  if (!b.holds(layer))
    throw std::logic_error("KolibriBuffers: layer " + std::to_string(layer) + " is not on device " + std::to_string(b.device));
  const uint32_t i = kind_index(b.desc, b.placement.first(b.device), layer);
  return b.desc.is_sliding(layer) ? static_cast<uint8_t*>(ring.ptr()) + size_t(i) * ring_layer_rows_bytes(b.desc)
                                  : static_cast<uint8_t*>(full.ptr()) + size_t(i) * full_layer_rows_bytes(b.desc, b.max_len);
}
}  // namespace

void* KolibriBuffers::k_layer(uint32_t layer) const { return layer_rows(*this, layer, ring_k, full_k); }
void* KolibriBuffers::v_layer(uint32_t layer) const { return layer_rows(*this, layer, ring_v, full_v); }

size_t KolibriBuffers::scratch_bytes() const { return gs::buffer_bytes<l0::Mem, ScratchSizes>(*this); }

void KolibriBuffers::zero(l0::CmdList& imm) {
  gs::zero<l0::Mem, PersistentSizes>(*this, [&](l0::Mem& m) { imm.fill(m.ptr(), 0u, m.size()); });
}

KolibriVerifyBuffers::KolibriVerifyBuffers(l0::Context& ctx, const model::Kolibri1Desc& d)
    : resid(ctx, l0::MemKind::Device, verify_sizes(d).resid),
      x(ctx, l0::MemKind::Device, verify_sizes(d).x),
      a(ctx, l0::MemKind::Device, verify_sizes(d).a),
      mo(ctx, l0::MemKind::Device, verify_sizes(d).mo),
      partials(ctx, l0::MemKind::Device, verify_sizes(d).partials),
      sumsq_a(ctx, l0::MemKind::Device, verify_sizes(d).sumsq_a),
      sumsq_r(ctx, l0::MemKind::Device, verify_sizes(d).sumsq_r),
      attn_q(ctx, l0::MemKind::Device, verify_sizes(d).attn_q),
      attn_part(ctx, l0::MemKind::Device, verify_sizes(d).attn_part),
      attn_out(ctx, l0::MemKind::Device, verify_sizes(d).attn_out),
      logits_r(ctx, l0::MemKind::Device, verify_sizes(d).logits_r),
      routes(ctx, l0::MemKind::Device, verify_sizes(d).routes),
      moe_h(ctx, l0::MemKind::Device, verify_sizes(d).moe_h),
      logits(ctx, l0::MemKind::Device, verify_sizes(d).logits),
      argmax_part(ctx, l0::MemKind::Device, verify_sizes(d).argmax_part),
      control_hi(ctx, l0::MemKind::Shared, verify_sizes(d).control_hi) {
  std::memset(control_hi.ptr(), 0, control_hi.size());
}

size_t KolibriVerifyBuffers::bytes() const { return gs::buffer_bytes<l0::Mem, ScratchSizes, VerifySizes>(*this); }

}  // namespace runtime::kolibri
