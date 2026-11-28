#pragma once
#include <cstdint>
#include <memory>

#include "l0/context.h"
#include "l0/memory.h"
#include "model/kolibri1.h"
#include "runtime/kolibri/kolibri_sizes.h"

namespace l0 {
class CmdList;
}

// one device's Kolibri-1 decode allocations (runtime/kolibri/kolibri_sizes.h sizes every
// one; the constructor allocates exactly those): the persistent group of the device's layers - the
// full layers' growing KV and the sliding layers' rings - and the whole decode scratch.
namespace runtime::kolibri {

struct KolibriBuffers {
  KolibriBuffers(l0::Context& ctx, const model::Kolibri1Desc& d, const model::KolPlacement& p, uint32_t device,
                 uint32_t max_len);

  // --- persistent: zeroed by zero() (KolibriEngine::reset) -------------------------------------------
  l0::Mem control;                 // runtime::Control, shared memory
  l0::Mem full_k, full_v;          // bf16 [its full layers][max_len][kv_heads][128]
  l0::Mem ring_k, ring_v;          // bf16 [its sliding layers][kRing][kv_heads][128]
  // --- decode scratch: never zeroed (no step reads scratch it has not written first) -------------------
  l0::Mem resid, x, a, mo, partials, sumsq_a, sumsq_r, attn_q, attn_part, attn_out, logits_r, routes, moe_h,
      logits, argmax_part;

  const model::Kolibri1Desc& desc;
  model::KolPlacement placement;
  uint32_t device, max_len;

  // Layer `layer`'s K / V rows on this device (it must live here): a full layer's
  // [max_len][kv_heads][128] or a sliding layer's ring [kRing][kv_heads][128].
  void* k_layer(uint32_t layer) const;
  void* v_layer(uint32_t layer) const;
  bool holds(uint32_t layer) const { return layer >= placement.first(device) && layer < placement.end(device); }
  size_t persistent_bytes() const { return gs::buffer_bytes<l0::Mem, PersistentSizes>(*this); }
  size_t scratch_bytes() const;
  // control (then n_active = 1), the full KV and the rings - in construction order.
  void zero(l0::CmdList& imm);
};

// Kolibri DSpark: one device's verify allocations (runtime::kolibri::verify_sizes, exactly those) - the decode scratch at
// kVerifyRows rows under the same names, so the capture binds either, and the second Control block the attention's rows
// 4..M-1 read (pos + 4, M - 4 rows; the host writes it before each verify). Allocated only by KolibriEngine::enable_spec.
struct KolibriVerifyBuffers {
  KolibriVerifyBuffers(l0::Context& ctx, const model::Kolibri1Desc& d);
  l0::Mem resid, x, a, mo, partials, sumsq_a, sumsq_r, attn_q, attn_part, attn_out, logits_r, routes, moe_h, logits,
      argmax_part;
  l0::Mem control_hi;   // runtime::Control, shared memory
  size_t bytes() const;
};

// one allocation of each sizes member's name (runtime/gpu_state.h).
static_assert(gs::buffers_problem<l0::Mem, KolibriBuffers, PersistentSizes, ScratchSizes>().empty(),
              gs::buffers_problem<l0::Mem, KolibriBuffers, PersistentSizes, ScratchSizes>());
static_assert(gs::buffers_problem<l0::Mem, KolibriVerifyBuffers, ScratchSizes, VerifySizes>().empty(),
              gs::buffers_problem<l0::Mem, KolibriVerifyBuffers, ScratchSizes, VerifySizes>());

}  // namespace runtime::kolibri
