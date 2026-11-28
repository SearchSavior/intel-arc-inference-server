#include "runtime/tp_names.h"

#include <algorithm>
#include <cstdint>

#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/tp_kernels.h"
#include "loader/loader.h"
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/gemv_kind.h"
#include "runtime/verify_attn.h"

namespace runtime {
namespace {

using model::LinearId;
using Names = std::set<std::string>;

constexpr uint32_t kG = DecodeScratchDims::kNormGroups, kT = DecodeScratchDims::kAttnV2Blocks;

// A card's vocabulary half: its rows and the real ones among them (TpEngine's TpLink::vocab_used).
uint32_t half_rows(const model::ModelDesc& d) { return d.lm_int8.shape.N; }
uint32_t half_used(const model::ModelDesc& d, uint32_t rank) {
  const uint32_t rows = half_rows(d), first = rank * rows;
  return d.vocab_used > first ? std::min(rows, d.vocab_used - first) : 0;
}

std::string bf16(uint32_t M, uint32_t K, uint32_t N) {
  return kernels::gemv_bf16_variant(M, K, N, kernels::gemv_bf16_tiling(N));
}

// The attention pair at M rows over a cache of q / kv heads: v2, and where a DPAS build exists at M (verify_attn_kind
// forced) the DPAS kernel with the v2 binary's reduce at its key blocks.
void attention(Names& out, uint32_t M, bool kv8, uint32_t q, uint32_t kv) {
  const auto v2 = [&](uint32_t T) {
    return kv8 ? kernels::attn_v2_kv8_variant(M, T, q, kv) : kernels::attn_v2_variant(M, T, q, kv);
  };
  out.insert(v2(kT));
  if (verify_attn_kind(M, 1, kv8, q, kv, VerifyAttnForce::Dpas) == VerifyAttn::Dpas) {
    const uint32_t T = verify_attn_blocks(M);
    out.insert(kernels::attn_verify_dpas_variant(M, T, kv8, q, kv));
    out.insert(v2(T));
  }
}

// capture.cc's TP walk at M rows on card `rank` (Mode::Tp, TpVerify, TpVerifyTaps): `slots` 0 binds gdn_step, else
// gdn_step_slots over that many state slots.
void walk(Names& out, const model::ModelDesc& d, uint32_t M, bool kv8, bool folded, uint32_t rank, uint32_t slots) {
  const uint32_t H = d.hidden, k = d.gdn_k_heads, v = d.gdn_v_heads, q = d.fa_q_heads, kv = d.fa_kv_heads;
  out.insert(kernels::embed_gather_variant(M, H));
  out.insert(kernels::prep_res_fold_variant(M, H, 0, kG));   // layer 0's input norm; every later fold is the crossing's
  out.insert(kernels::prep_norm_finish_variant(M, H, kG, kG));
  out.insert(kernels::tp_cross_variant(M, H, kG, d.shape(LinearId::Down).S, folded, rank));
  const bool small_m = linear_kind(M, {}) == kernels::LinearKind::SmallM;
  for (LinearId id : {LinearId::QkvZ, LinearId::OutProj, LinearId::Qkv, LinearId::OProj, LinearId::GateUp,
                      LinearId::Down}) {
    const model::GemvShape& s = d.shape(id);
    const kernels::SmallMTuning* t = small_m ? kernels::small_m_tuning(s.K, s.N, s.S, s.layout) : nullptr;
    std::string n = t ? kernels::gemm_sm_variant(M, *t) : kernels::gemv_variant(M, s.K, s.N, s.S, s.layout);
    if (folded && loader::tp_row_parallel(id)) n = kernels::tp_fold_send_variant(n, t != nullptr);
    out.insert(n);
    if (id == LinearId::GateUp)
      out.insert(kernels::gemm_sm_silu_variant(M, d.intermediate, t ? kernels::gemm_sm_out_s(*t) : s.S, s.S));
  }
  const model::GemvShape& ab = d.shape(LinearId::AB);
  out.insert(bf16(M, ab.K, ab.N));
  out.insert(slots ? kernels::gdn_step_slots_variant(M, d.gdn_layers, k, v, slots) : kernels::gdn_step_variant(M, k, v));
  out.insert(kernels::prep_gated_head_variant(M, k, v));
  out.insert(kv8 ? kernels::attn_prep_kv8_variant(M, q, kv) : kernels::attn_prep_variant(M, q, kv));
  attention(out, M, kv8, q, kv);
  const model::GemvShape& lm = d.lm_int8.shape;
  const kernels::SmallMTuning* t = small_m ? kernels::small_m_tuning(lm.K, lm.N, 1, 2) : nullptr;
  out.insert(t ? kernels::gemm_sm_variant(M, *t) : kernels::gemv_i8w_variant(M, lm.K, lm.N));
  out.insert(kernels::tp_argmax_variant(M, half_rows(d), half_used(d, rank), rank * half_rows(d)));
}

// The MTP head's front at M rows, at its own (one-card) shapes: embed, the pre-fc norms, fc, input_layernorm, q||k||v
// and attn_prep - a verify list's tail and a draft list's start.
void head_front(Names& out, const model::ModelDesc& h, uint32_t M, bool kv8) {
  const uint32_t H = h.hidden;
  out.insert(kernels::embed_gather_variant(M, H));
  out.insert(kernels::prep_res_fold_pair_variant(M, H, kG));
  out.insert(kernels::prep_norm_finish_pair_variant(M, H, kG, kG));
  out.insert(bf16(M, 2 * H, H));
  out.insert(kernels::prep_res_fold_zero_variant(M, H, kG));
  out.insert(kernels::prep_norm_finish_variant(M, H, kG, kG));
  out.insert(bf16(M, H, h.fa_qkv_n()));
  out.insert(kv8 ? kernels::attn_prep_s1_kv8_variant(M, h.fa_q_heads, h.fa_kv_heads)
                 : kernels::attn_prep_s1_variant(M, h.fa_q_heads, h.fa_kv_heads));
}

// A draft list (M = 1): the whole head, its lm_head the card's int8 half, tp.cl's argmax, and the half's draft
// probability.
void draft(Names& out, const model::ModelDesc& d, const model::ModelDesc& h, bool kv8, uint32_t rank) {
  const uint32_t H = h.hidden, I = h.mtp_intermediate;
  head_front(out, h, 1, kv8);
  attention(out, 1, kv8, h.fa_q_heads, h.fa_kv_heads);
  out.insert(bf16(1, h.fa_value_dim(), H));
  out.insert(kernels::prep_res_fold_variant(1, H, 1, kG));
  out.insert(kernels::prep_norm_finish_variant(1, H, kG, kG));
  out.insert(bf16(1, H, 2 * I));
  out.insert(kernels::prep_silu_mul_s1_variant(1, I));
  out.insert(bf16(1, I, H));
  out.insert(kernels::gemv_i8w_variant(1, d.lm_int8.shape.K, d.lm_int8.shape.N));
  out.insert(kernels::tp_argmax_variant(1, half_rows(d), half_used(d, rank), rank * half_rows(d)));
  out.insert(kernels::draft_prob_variant(half_rows(d), half_used(d, rank)));
}

}  // namespace

const std::set<std::string>& tp_decode_names() {
  static const Names names = [] {
    Names out;
    const model::ModelDesc& h = model::qwen38();
    const model::ModelDesc& slices = model::tp_card_desc(h, model::TpCrossing::Slices);
    const model::ModelDesc& folded = model::tp_card_desc(h, model::TpCrossing::Folded);
    for (bool kv8 : {false, true})
      for (uint32_t rank = 0; rank < model::kTpSize; ++rank) {
        walk(out, slices, 1, kv8, false, rank, 0);
        walk(out, folded, 1, kv8, true, rank, 0);
        for (uint32_t M = 1; M <= MtpDims::kSlots; ++M) {
          walk(out, folded, M, kv8, true, rank, MtpDims::kSlots);
          head_front(out, h, M, kv8);
        }
        draft(out, folded, h, kv8, rank);
        for (uint32_t M = 1; M <= TapVerifyDims::kSlots; ++M) walk(out, folded, M, kv8, true, rank, TapVerifyDims::kSlots);
      }
    return out;
  }();
  return names;
}

const std::set<std::string>& tp_prefill_names() {
  static const Names names = [] {
    Names out;
    const model::ModelDesc& h = model::qwen38();
    const model::ModelDesc& d = model::tp_card_desc(h, model::TpCrossing::Folded);
    const uint32_t H = d.hidden, G = PrefillScratchDims::kNormGroups, k = d.gdn_k_heads, v = d.gdn_v_heads,
                   q = d.fa_q_heads, kv = d.fa_kv_heads;
    // The unit's norm: layer 0's after the embedding, every later one the fold of both cards' halves.
    out.insert(kernels::pf_embed_gather_variant(H));
    out.insert(kernels::pf_res_fold_variant(H, 0, G));
    out.insert(kernels::pf_norm_finish_variant(H, G, G));
    out.insert(kernels::pf_tp_res_fold_variant(H, G));
    // The linears: the bf16 walk's dequantised slabs (both stores), the int8 walk's quantiser and requantiser.
    for (LinearId id : {LinearId::QkvZ, LinearId::OutProj, LinearId::Qkv, LinearId::OProj, LinearId::GateUp,
                        LinearId::Down}) {
      const model::GemvShape& s = d.shape(id);
      out.insert(kernels::pf_dequant_slab_variant(s.K, s.N, s.layout));
      out.insert(kernels::pf_dequant_slab_variant(s.K, s.N, s.layout, true));
      out.insert(kernels::pf_quant_had_variant(s.K));
      out.insert(kernels::pf_requant_rot_variant(s.layout, s.K != int8_padded_k(s.K)));
    }
    // The GDN chunk at the card's 8 / 24 heads: the separate conv and l2norm, the four-launch chunk, the scan, the
    // gated head (the one-card bundle forms are 16 / 48's).
    out.insert(kernels::pf_ab_proj_variant(H));
    out.insert(kernels::pf_gdn_conv_variant(k, v));
    out.insert(kernels::pf_gdn_wy_variant(k, v));
    out.insert(kernels::pf_gdn_scan_variant(k, v));
    out.insert(kernels::pf_gated_head_variant(k, v));
    // The attention at 12 / 2: bf16 KV (the flash, or the split and its merge, then the gate) and int8 KV (the writer
    // plain, with int8 q or with the chunk's own rows; the int8-score pair, the raw flash, the split in place or over
    // the widened rows, each split also reading its own rows; the gate).
    out.insert(kernels::pf_attn_prep_q16_variant(q, kv));
    out.insert(kernels::pf_flash_attn_variant(q, kv));
    out.insert(kernels::pf_flash_attn_split_variant(q, kv));
    out.insert(kernels::pf_flash_merge_variant(q, kv));
    out.insert(kernels::pf_attn_variant(q, kv));
    for (bool own : {false, true}) {
      out.insert(kernels::pf_attn_prep_kv8_variant(q, kv, own));
      out.insert(kernels::pf_flash_attn_kv8_split_variant(q, kv, own));
      out.insert(kernels::pf_flash_attn_kv8_raw_split_variant(q, kv, own));
    }
    out.insert(kernels::pf_attn_prep_kv8_i8s_variant(q, kv));
    out.insert(kernels::pf_flash_attn_kv8_raw_pair_i8s_variant(q, kv));
    out.insert(kernels::pf_flash_attn_kv8_raw_variant(q, kv));
    out.insert(kernels::pf_attn_gate_kv8_variant(q, kv));
    // The MTP head's KV at its own shapes (step_tp_mtp_kv; its fc and q||k||v on the pf_gemm slabs).
    out.insert(kernels::pf_norm_finish_strided_variant(h.hidden, G, G, 2 * h.hidden));
    out.insert(kernels::pf_res_fold_zero_variant(h.hidden, G));
    out.insert(kernels::pf_attn_prep_q16_variant(h.fa_q_heads, h.fa_kv_heads));
    out.insert(kernels::pf_attn_prep_kv8_variant(h.fa_q_heads, h.fa_kv_heads));
    // The prompt's head (step_tp_head): the card's int8 half and tp.cl's argmax over it.
    out.insert(kernels::gemv_i8w_variant(1, d.lm_int8.shape.K, d.lm_int8.shape.N));
    for (uint32_t rank = 0; rank < model::kTpSize; ++rank)
      out.insert(kernels::tp_argmax_variant(1, half_rows(d), half_used(d, rank), rank * half_rows(d)));
    return out;
  }();
  return names;
}

}  // namespace runtime
