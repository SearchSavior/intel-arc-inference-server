#pragma once
#include <cstddef>
#include <cstdint>

#include "kernels/kolibri_kernels.h"
#include "l0/memory.h"
#include "model/kolibri1.h"

// What the decode capture (kolibri_capture.cc) and the prefill walk (kolibri_prefill.cc) both bind by.
namespace runtime::kolibri::walk {

inline uint8_t* at(const l0::Mem& m, size_t off) { return static_cast<uint8_t*>(m.ptr()) + off; }
inline const float* fat(const l0::Mem& m, size_t floats) { return static_cast<const float*>(m.ptr()) + floats; }

// The shapes the kernels bake (kernels::kolibri) but the vocabulary, which only the head reads: a descriptor may
// differ from Kolibri-1's only in layers.
inline bool kernels_shape(const model::Kolibri1Desc& d) {
  namespace kk = kernels::kolibri;
  return d.hidden == kk::kHidden && d.q_heads == kk::kQHeads && d.kv_heads == kk::kKvHeads && d.head_dim == kk::kHd &&
         d.experts == kk::kExperts && d.top_k == kk::kTopK && d.router_n() == kk::kRouterN && d.moe_inter == kk::kInter &&
         d.shared_inter == kk::kInter && d.window == kk::kWindow && model::Kolibri1Desc::kRing == kk::kRing;
}

}  // namespace runtime::kolibri::walk
