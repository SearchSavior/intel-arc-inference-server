#pragma once
#include <cstddef>
#include <cstdint>

#include "model/muse15.h"

// Muse Glimmer 1.5 on the card as device-free arithmetic: every weight allocation's size, header-only so a planner
// and the loader share it.
//
// The release packs every linear fractional_q4 g256 (common/fq4.h): unsigned codes q, w = (q + o) * s per group of
// 256 k. Two forms hold it on the card, both with the SAME codes:
//
//   codes   u32 [K/8][N], nibble i of word (r, n) = q at k = 8r + i (gemv.cl's layout-0 order); one row's word is
//           the release's 4 bytes [n][4r..4r+3] as they are (column 2j in the low nibble)
//   S4Bias  + f16 s [K/256][N] (the release's) and fp32 b = (o + 8) * s [K/256][N]: q xor 8 is the s4 q - 8, and
//           a group adds s * sum(x (q - 8)) + b * sum(x). 4.1875 bits a weight with the codes. It multiplies by the
//           fp32 (q + o) * s, not its bf16 rounding.
//   Exact   + the release's f16 s and o, each [K/256][N]: the GEMV makes bf16((q + o) * s) in registers, the trained
//           bf16 weight exactly (Fq4Packed::bf16_at). 4.125 bits a weight with the codes, the release's own size.
//
// A third form, a bf16 table of each group's 16 weights (4.5 bits), gave the exact values at 155 GB/s against the
// exact form's ~400 (the per-nibble lookup bound it: one token's linears 108.1 ms against 32.7) and was dropped.
//
// The embedding stays in the release's row form (codes [vocab][hidden/2] u8, f16 scale and offset [vocab][hidden/256])
// for the gather; lm_head is a linear like the others. The norms are fp32: a layer's four zero-centred gains
// fp32(bf16(1 + w)) [4][hidden] (input, post-attention, pre-MLP, post-MLP); the final norm's plain w [hidden].
namespace loader {

// gemv.cl's GEMV_FQ4 is the form's ordinal + 1.
enum class MuseWeightForm { S4Bias, Exact };

inline const char* muse_weight_form_name(MuseWeightForm f) { return f == MuseWeightForm::S4Bias ? "s4-bias" : "exact"; }

inline constexpr size_t muse_codes_bytes(uint32_t K, uint32_t N) { return size_t(K) * N / 2; }
inline constexpr size_t muse_side_bytes(MuseWeightForm f, uint32_t K, uint32_t N) {
  return size_t(K / 256) * N * (f == MuseWeightForm::S4Bias ? 2 + 4 : 2 + 2);
}
inline constexpr size_t muse_linear_bytes(MuseWeightForm f, uint32_t K, uint32_t N) {
  return muse_codes_bytes(K, N) + muse_side_bytes(f, K, N);
}

inline size_t muse_linear_bytes(const model::Muse15Desc& d, MuseWeightForm f, model::MuseLinearId id) {
  const model::MuseLinear w = d.linear(id);
  return muse_linear_bytes(f, w.K, w.N);
}
inline size_t muse_norm_bytes(const model::Muse15Desc& d) { return size_t(4) * d.hidden * 4; }
inline size_t muse_layer_bytes(const model::Muse15Desc& d, MuseWeightForm f) {
  size_t b = muse_norm_bytes(d);
  for (model::MuseLinearId id : d.layer_linears()) b += muse_linear_bytes(d, f, id);
  return b;
}
// The release's own bytes: the embedding is gathered from them as they are.
inline size_t muse_embed_bytes(const model::Muse15Desc& d) { return d.fq4_bytes(d.hidden, d.vocab); }
inline size_t muse_final_norm_bytes(const model::Muse15Desc& d) { return size_t(d.hidden) * 4; }
// Every weight on the card: the layers, the embedding, the final norm and lm_head.
inline size_t muse_weight_bytes(const model::Muse15Desc& d, MuseWeightForm f) {
  return size_t(d.layers) * muse_layer_bytes(d, f) + muse_embed_bytes(d) + muse_final_norm_bytes(d) +
         muse_linear_bytes(d, f, model::MuseLinearId::LmHead);
}

}  // namespace loader
