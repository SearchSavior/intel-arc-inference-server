#pragma once
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/tp_kernels.h"
#include "model/qwen4exp.h"

// Qwen3.8-Flash-Next's decode binaries by name - the host half of the block in
// src/kernels/CMakeLists.txt, in its own header so kernels.h (shared with every branch in flight) is not
// edited. Every family-only binary is prefixed `q4_` and carries in its name every define its code depends
// on, so a host / device disagreement names a binary that does not exist and throws at capture. The reused
// kernels keep their own names (gemv_variant, gemv_bf16_variant, gemv_i8w_variant, attn_prep_variant,
// gdn_step_variant, embed_gather_variant, argmax_*_variant - kernels.h).
//
// The shapes are Qwen3.8-Flash-Next's (model::qwen4exp(): hidden 2560 in 4 hyper-connection streams, low
// rank 320; GDN 16 / 48 heads x 128 (Qwen3.8's gdn_step); QSA 24 q / 2 kv heads x 256 with a 4 x 128 + 1 x
// 128 indexer, blocks of 4, the top 512; 512 experts top 10 x 640; PLE 16 heads x 160; vocab 248320). A
// capture checks its descriptor against them (runtime/qwen4exp/qwen4exp_capture.cc) - a synthetic
// checkpoint or --layers N differs only in its layer count.
//
// The source files (src/kernels/qwen4exp/):
//   q4_hc.cl              q4_hc_combine_norm, q4_hc_up_mix                    plain OpenCL C (up-mix _B: sub-groups)
//                         q4_hc_down_i8, q4_hc_slab_i8 (int8 form)  sub-groups / plain
//   q4_ple.cl             q4_ple_gather, q4_ple_block, q4_ple_check           plain OpenCL C
//   q4_qsa.cl             q4_qsa_prep, q4_qsa_score, q4_qsa_select            plain OpenCL C
//                         (_I4H: q4_qsa_score on sub-groups, int4 DPAS)
//   q4_qsa_attn.cl        q4_qsa_attn, q4_qsa_reduce (flash, sub-groups)       card only
//   q4_moe.cl             q4_route, q4_moe_gate_up, q4_moe_down               block reads under
//                                                                             cl_intel_subgroups, plain otherwise
// and prep.cl's prep_gated_head at -DGDN_GATE_SIGMOID=1 (the `_SIG` binary; every existing prep.cl binary's
// command line and preprocessed source unchanged - commit 6499948's rule).
//
// Every sigmoid / SiLU in the q4_ kernels (and in prep_gated_head _SIG) is 1 / (1 + exp_torch(-x)) /
// x / (1 + exp_torch(-x)): exp_torch is Sleef's expf u10 step for step (torch's Vectorized<float>::exp,
// tests/kernels/eager_attn_ref.h's), so a kernel and its host twin (tests/kernels/qwen4exp_ref.h) agree bit for bit and
// both sit on torch's own value.
namespace kernels::qwen4exp {

// --- the family's shapes (model::qwen4exp(); the capture checks the descriptor against them) ------------------
inline constexpr unsigned kHidden = 2560, kHc = 4, kHcN = 10240, kHcLow = 320, kHcDownN = 336;
inline constexpr unsigned kQHeads = 24, kKvHeads = 2, kHd = 256, kQkvgN = 13312, kQN = 6144;
inline constexpr unsigned kIdxHeads = 4, kIdxDim = 128, kIdxN = 640, kBlock = 4, kTopBlocks = 512;
inline constexpr unsigned kExperts = 512, kTopK = 10, kInter = 640, kRouterN = 528;
inline constexpr unsigned kPleHeads = 16, kPleDim = 160, kPleKvN = 12800;
inline constexpr unsigned kVocab = 248320, kVocabUsed = 248077, kPleEos = 248044;
inline constexpr unsigned kGdnHeads = 48, kGdnHd = 128, kQkvzN = 16384, kGdnZN = 6144, kAbN = 128;

// --- the device-side constants -----------------------------------------------------------------------------
inline constexpr unsigned kTailSlots = 8;     // the open block's raw keys, slot p % 8 (4 would let
                                              // a 4-row launch overwrite a completing row's keys)
inline constexpr unsigned kListMax = 2052;    // 2048 + 3 tail + 1: the positions a row may attend (<= 2051)
inline constexpr unsigned kListRow = 2064;    // u32 words of one row's list: positions [0, count), the count at
                                              // word kCountWord, padding to 64 B (8256 B)
inline constexpr unsigned kCountWord = kListMax;
inline constexpr unsigned kPleRing = 16;      // the PLE id ring and conv ring: slot p % 16 (rows p - 3, p - 6, p - 9)
inline constexpr unsigned kScoreWg = 256, kSelectWg = 1024, kAttnTgt = 32, kRouteLanes = 256;
inline constexpr unsigned kHcWg = 256, kUpMixWg = 64, kPrepWg = 128, kPleWg = 160, kPleBlockWg = 256;
inline constexpr unsigned kAttnWg = 256, kPleCheckWg = 64;
inline constexpr unsigned kUpKs = 4, kDnKs = 2;   // q4_moe K splits, PROVISIONAL (to be swept)
inline constexpr unsigned kArgmaxChunk = 1024, kArgmaxWg = 256, kEmbedWg = 256;
inline constexpr unsigned kSlots = kTopK + 1;     // 10 routed + the shared expert (slot 10)
inline constexpr unsigned kAttnPart = kHd + 2;    // {mx, sm, acc[256]} per (q head, slice, row)
inline constexpr unsigned kPleConsts = 3 + 2 * kPleHeads;   // u64: multipliers [3], sizes [16], offsets [16]

inline constexpr unsigned moe_gate_up_wg() { return 64 * kUpKs; }                         // 256
inline constexpr unsigned moe_down_wg() { return 16 * kSlots * kDnKs; }                   // 352
inline constexpr unsigned moe_down_union_wg() { return 16 * kSlots; }                   // 176: q4_moe_union.cl
inline constexpr unsigned moe_gate_up_groups() { return kSlots * (2 * kInter / 16 / 4); }   // 220
inline constexpr unsigned argmax_groups() { return (kVocab + kArgmaxChunk - 1) / kArgmaxChunk; }   // 243

// The route row q4_route writes and the MoE kernels read (q4_moe.cl R_*), u32 words per (layer, row).
namespace route {
inline constexpr unsigned kWords = 32;
inline constexpr unsigned kIds = 0;         // 10 ids in RANK order (descending p, ties to the lower id): the
                                            // combine's order (grouped_mm's topk slot order)
inline constexpr unsigned kWeights = 16;    // fp32 bits of the bf16 renormalised weight, slot order
inline constexpr unsigned kSharedGate = 26; // fp32 bits of rne(sigmoid(rne(shared gate logit)))
inline constexpr unsigned kP10 = 27, kP11 = 28;   // diagnostics: p of rank 9 and of rank 10 (the first not taken)
}  // namespace route

// What a q4_hc_combine_norm folds into H before the norm (the pending H = H0 + y (x) inj of
// the block before, vLLM's fusion).
//   Embed   layer 0: H = the embedding row repeated into the 4 streams (nothing pending)
//   Slices  the mixer's GEMV split-K slices: y = rne(sum_s slices[s]) (S 4 int4, S 1 bf16)
//   Y       the MoE block's bf16 output
//   None    nothing pending (H materialised: after the PLE block, or the hand-off's landing)
//   Halves  a tensor-parallel MoE block's two bf16 partials: y = rne(sum_s f32(slices[s])) (S 2)
enum class HcSrc { Embed, Slices, Y, None, Halves };
inline std::string m_(unsigned M) { return "_M" + std::to_string(M); }
// "q4_hc_combine_norm_M1_E" | "_S4" | "_S1" | "_Y" | "_X" | "_B2", + "_NN" without the norm (combine only).
inline std::string hc_combine_norm_variant(unsigned M, HcSrc src, unsigned S, bool norm) {
  std::string v = "q4_hc_combine_norm" + m_(M);
  switch (src) {
    case HcSrc::Embed: v += "_E"; break;
    case HcSrc::Slices: v += "_S" + std::to_string(S); break;
    case HcSrc::Y: v += "_Y"; break;
    case HcSrc::None: v += "_X"; break;
    case HcSrc::Halves: v += "_B" + std::to_string(S); break;
  }
  return norm ? v : v + "_NN";
}
// "q4_hc_up_mix_M1_I_Q8_B" (a gated residual: 320 + 4 inject rows) | "q4_hc_up_mix_M1_Q8_B" (the final mixer) over the
// int8 up tiles (`hc8` false: "_B" over bf16 tiles, qwen4exp_kernels_test's comparison form). _B
// the weights by sub-group block reads, one work-group a row at every M. Grid (2560 / 16, M).
inline std::string hc_up_mix_variant(unsigned M, bool inject, bool hc8 = true) {
  return "q4_hc_up_mix" + m_(M) + (inject ? "_I" : "") + (hc8 ? "_Q8_B" : "_B");
}
// the int8 down||inject GEMV in gemv_bf16's place (its arguments, grid N / 16): "q4_hc_down_i8_M1_N336_KS32".
// KS: the sub-groups splitting a tile's K (DN_KS; 32, was 16 - another slice and merge order,
// judged). `act` (_A, the bench's candidate): it writes the up-mix's activations (the 320 SiLUs and
// the 4 inject values) in place of the raw sums.
inline constexpr unsigned kHcDownI8Ks = 32;
inline constexpr unsigned hc_down_i8_wg() { return 16 * kHcDownI8Ks; }
inline std::string hc_down_i8_variant(unsigned M, bool inject, bool act = false) {
  return "q4_hc_down_i8" + m_(M) + "_N" + std::to_string(inject ? kHcDownN : kHcLow) + "_KS" +
         std::to_string(kHcDownI8Ks) + (act ? "_A" : "");
}
// q4_ple.cl: the gather by the table's scale dtype (bf16 the default file), the block, the check. `staged`: the q
// rows the host staged (--n-gram-location ssd, _ST; bf16 scales only).
inline std::string ple_gather_variant(unsigned M, bool bf16_scale, bool staged = false) {
  return "q4_ple_gather" + m_(M) + (bf16_scale ? "_BF16" : "_F32") + (staged ? "_ST" : "");
}
inline std::string ple_block_variant(unsigned M) { return "q4_ple_block" + m_(M); }
// q4_ple_check lives in every q4_ple binary; the engine binds the gather's.
inline std::string ple_check_variant(bool bf16_scale) { return ple_gather_variant(1, bf16_scale); }
// q4_expert_check.cl: the expert tier's load check, one binary; WG 64.
inline std::string expert_check_variant() { return "q4_expert_check"; }
inline constexpr uint32_t kExpertCheckWg = 64;
// The indexer scores in int4 x int4 on DPAS after the 128-point Hadamard (`_I4H`, QSA_I4H=1) in every decode, verify, draft
// and prefill binary. The bf16 form (no suffix) is built for the kernel test's and bench's reference only: `bf16` selects it.
// A block's slot in the indexer cache is the packed key alone - nibbles [64] then two fp32 scales: kI4KeySlot bytes - and a
// query row's packed heads sit in idx_q's fp32 row footprint.
inline constexpr unsigned kI4KeySlot = kIdxDim / 2 + 8, kI4RowBytes = kIdxHeads * kIdxDim * 4;
// q4_qsa.cl's three kernels are one binary per M (prep, score, select: attn.cl's arrangement).
inline std::string qsa_variant(unsigned M, bool bf16 = false) {
  return "q4_qsa" + m_(M) + "_T" + std::to_string(kTopBlocks) + "_W" + std::to_string(kSelectWg) + (bf16 ? "" : "_I4H");
}
// "q4_qsa_attn_M1_T32" (q4_qsa_attn + q4_qsa_reduce).
inline std::string qsa_attn_variant(unsigned M) {
  return "q4_qsa_attn" + m_(M) + "_T" + std::to_string(kAttnTgt);
}
inline std::string route_variant(unsigned M) { return "q4_route" + m_(M) + "_E512_T10_N528_L256"; }
// The shared expert's form: int4 layout-1 blocks (_SH4: the model's layers) or bf16 gemv_bf16 tiles (_SHB: the MTP
// head's layer, loader::q4_mtp_desc - built at M = 1, direct only: the draft step).
// `table` (the expert tier): w is the layer's u64 table row (_TBL). `union_read`
// (q4_moe_union.cl: _U): each distinct expert read once for every row that chose it - the same entry points,
// arguments, grids and bits as the per-row binary at M rows.
// cpu (the table form): the host-RAM experts the CPU computes (q4_moe.cl / q4_moe_union.cl CPU_ROUTE).
inline std::string moe_variant(unsigned M, bool shared_bf16, bool table = false, bool union_read = false,
                               bool cpu = false) {
  return "q4_moe" + m_(M) + "_E512_T10_D2560_I640" + (shared_bf16 ? "_SHB" : "_SH4") + (table ? "_TBL" : "") +
         (union_read ? "_U" : "") + (cpu ? "_CPU" : "");
}
inline std::string gated_head_sig_variant(unsigned M) { return "prep_gated_head" + m_(M) + "_SIG"; }

// a tensor-parallel card's decode binaries (model::q4_tp_card's shapes; src/kernels/CMakeLists.txt's
// tensor-parallel block): the MoE at the half width 320 with the card's fp32 partial (MOE_TP_PART, DN_KS 1), the GDN at
// Qwen3.8's card heads, QSA at 12 q / 1 kv heads, tp_sum at hidden 2560 (FOLD_G 20; S the local slices) after the
// send-folded out_proj / o_proj gemv.
inline constexpr unsigned kTpInter = kInter / 2;
// cpu (under tp, _TBL only): the card's host-RAM half experts computed on the CPU (q4_moe.cl CPU_ROUTE).
inline std::string tp_moe_variant(bool table, unsigned rank, unsigned M = 1, bool union_read = false,
                                  bool cpu = false) {
  return "q4_moe_M" + std::to_string(M) + "_E512_T10_D2560_I320_SH4" + (table ? "_TBL" : "") + "_TP_R" +
         std::to_string(rank) + (union_read ? "_U" : "") + (cpu ? "_CPU" : "");
}
// MOE_TP_PART: q4_moe_down writes each slot's partial, fp32 [11][M][2560], and sends it to the peer's landing (one
// chunk a down work-group: kTpMoeFoldG); q4_moe_finish waits for the peer's, sums the two and runs the epilogue.
inline constexpr unsigned kTpMoeFoldG = kHidden / 16;   // 160
inline constexpr unsigned tp_moe_gate_up_groups() { return kSlots * (2 * kTpInter / 16 / 4); }   // 110
inline constexpr unsigned tp_moe_down_wg() { return 16 * kSlots * 1; }                          // 176: DN_KS 1
inline std::string tp_gated_head_sig_variant(unsigned M = 1) { return "prep_gated_head_M" + std::to_string(M) + "_GK8V24_SIG"; }
inline std::string tp_gdn_variant() { return "gdn_step_M1_GK8V24"; }
// MTP under tp: the verify's GDN step at the card's heads - DEFERRED build, layer-major as
// gdn_defer_variant (one layer's pending rows at 8 / 24 heads a parity): gdn_step_defer_M<M>_GK8V24_G1
inline std::string tp_gdn_defer_variant(unsigned M) { return "gdn_step_defer_M" + std::to_string(M) + "_GK8V24_G1"; }
static_assert(gdn_pend_layer_bytes(8, 24) == 536576, "src/kernels/CMakeLists.txt's tp PEND_PAR");
inline std::string tp_attn_prep_variant(unsigned M = 1) { return "attn_prep_M" + std::to_string(M) + "_Q12KV1"; }
inline std::string tp_qsa_attn_variant(unsigned M = 1) { return "q4_qsa_attn_M" + std::to_string(M) + "_T32_Q12KV1"; }
inline constexpr unsigned kTpFoldG = 20, kTpWg = 256, kTpOutS = 4, kTpFinishWg = 256;
// out_proj / o_proj's crossing: the card's 4 slices summed in one card's order into one row (one card's S8). `wired`: the
// gemv sends its own work-groups' chunks (tp_out_gemv_variant) and tp_sum waits on those (TP_WIRE_COLS 64).
inline std::string tp_sum_variant(unsigned rank, unsigned M = 1, bool wired = false) {
  return "tp_cross_M" + std::to_string(M) + "_K" + std::to_string(kHidden) + "_G" + std::to_string(kTpFoldG) + "_S" + std::to_string(kTpOutS) +
         "_X_R" + std::to_string(rank) + "_sum" + (wired ? "_W64" : "");
}
// out_proj / o_proj's gemv (the card's K rows x 2560, S 4, int4 L0) with tp_send folded in (gemv.cl
// GEMV_TP_SEND): gemv(w, scales, x, out, peer_land, send_ctr); its landing has kTpOutFoldG chunks a row (one a
// work-group).
inline std::string tp_out_gemv_variant(unsigned M, unsigned K) {
  return kernels::gemv_variant(M, K, kHidden, kTpOutS, 0) + "_TP";
}
// The 16-row list's out_proj / o_proj (and the 8-row lists' at M = 5..8): its gemm_sm row (kSmWide16, the
// in-work-group split-K: one slice) with the send as its tail (gemm_sm.cl GEMV_TP_SEND, TP_MROWS 16: the wide-form
// lists' own 16-row landing), gemm_sm(w, scales, x, out, peer_land, send_ctr); a chunk is a work-group's 32 columns,
// kTpWideOutChunks a row; tp_wide_sum_variant sums the one slice of each card.
inline std::string tp_wide_out_variant(unsigned K, unsigned M = 16) {
  return kernels::gemm_sm_variant(M, *kernels::small_m_tuning(K, kHidden, kTpOutS, 0)) + "_tp";
}
inline constexpr unsigned kTpWideOutChunks = kHidden / 32;   // 80
inline std::string tp_wide_sum_variant(unsigned rank, unsigned M = 16) {
  return "tp_cross_M" + std::to_string(M) + "_K" + std::to_string(kHidden) + "_G" + std::to_string(kTpFoldG) +
         "_S1_X_R" + std::to_string(rank) + "_sum_W32";
}
inline constexpr unsigned kTpOutFoldG = kHidden / 64 * kTpOutS;   // 160

// The reused kernels at this family's shapes.
inline std::string embed_variant(unsigned M) { return embed_gather_variant(M, kHidden); }   // embed_gather_M1_D2560
// The DFlash 2 drafter's taps (tap_mean.cl): the mean of H's four streams of a list's rows into the drafter's tap rows -
// the verify lists' and the prompt chunks' (the row count and the out row stride are launch arguments).
inline std::string tap_mean_variant() { return "tap_mean_H" + std::to_string(kHidden) + "_HC" + std::to_string(kHc); }
inline constexpr unsigned kTapMeanWg = 256;
inline std::string argmax1_variant(unsigned M) { return argmax_stage1_variant(M, kVocabUsed); }   // argmax_stage1_M1
inline std::string argmax2_variant() { return argmax_stage2_variant(); }
inline std::string gdn_variant(unsigned M) { return gdn_step_variant(M); }   // Qwen3.8's gdn_step_M1 (16 / 48 heads)
// S: the fused q||gate||k||v GEMV's split-K (2 in the int4 arm, 1 in the bf16 arm: gemv_bf16 writes [M][N]).
inline std::string attn_prep_q4_variant(unsigned M, unsigned S) {
  return S == 1 ? attn_prep_s1_variant(M, kQHeads, kKvHeads) : attn_prep_variant(M, kQHeads, kKvHeads);
}
inline std::string bf16_variant(unsigned K, unsigned N) { return gemv_bf16_variant(1, K, N, gemv_bf16_tiling(N)); }
inline std::string hc_down_variant(bool inject) { return hc_down_i8_variant(1, inject); }
inline std::string idx_variant() { return bf16_variant(kHidden, kIdxN); }
inline std::string router_variant() { return bf16_variant(kHidden, kRouterN); }
inline std::string ab_variant() { return bf16_variant(kHidden, kAbN); }
inline std::string ple_kv_variant() { return bf16_variant(kHidden, kPleKvN); }
inline std::string lm_head_variant(bool int8) {
  return int8 ? gemv_i8w_variant(1, kHidden, kVocab) : bf16_variant(kHidden, kVocab);
}
// The dense arms (model::Qwen4ExpDesc's {S, layout}: int4 layout 0 qkv||z S 1, q||gate||k||v S 2 PROVISIONAL, out / o
// S 8; the MTP head's QSA layer: bf16 tiles).
inline std::string qkvz_variant() { return gemv_variant(1, kHidden, kQkvzN, 1, 0); }
inline std::string qkvg_variant(bool int4, unsigned S = 2) {
  return int4 ? gemv_variant(1, kHidden, kQkvgN, S, 0) : bf16_variant(kHidden, kQkvgN);
}
inline std::string out_variant(bool int4, unsigned S = 8) {   // GDN out_proj and QSA o_proj: both 6144 x 2560
  return int4 ? gemv_variant(1, kGdnZN, kHidden, S, 0) : bf16_variant(kGdnZN, kHidden);
}
// evidence only (qwen4exp_kernels_test --bench-attn): attention v2 at the QSA shape, dense.
inline std::string attn_v2_q4_variant(unsigned M) { return attn_v2_variant(M, kAttnTgt, kQHeads, kKvHeads); }

// --kv-cache int8, Qwen4ExpDesc::kv8: a binary's int8-KV twin - attn_prep_* (kv8.cl's writer at
// these heads), q4_qsa_attn_M* and q4_pf_sparse_attn_* (their KV8 builds): name + "_KV8"; the prompt pass's q16 writer
// (and its _KVO), dense flash and gate: kv8.cl's pf_attn_prep_kv8[_KVO] / pf_flash_attn_kv8 / pf_attn_gate_kv8 at the
inline std::string kv8_variant(const std::string& v) {
  const auto starts = [&](const char* p) { return v.rfind(p, 0) == 0; };
  if (starts("attn_prep_M") || starts("q4_qsa_attn_M") || starts("q4_pf_sparse_attn_Q")) return v + "_KV8";
  if (starts("pf_attn_prep_q16_")) return "pf_attn_prep_kv8" + v.substr(std::string("pf_attn_prep_q16").size());
  if (starts("pf_flash_attn_Q")) return "pf_flash_attn_kv8" + v.substr(std::string("pf_flash_attn").size());
  if (starts("pf_attn_Q")) return "pf_attn_gate_kv8" + v.substr(std::string("pf_attn").size());
  return v;
}
inline std::vector<std::string> kv8_variants(std::vector<std::string> v, bool kv8) {
  if (kv8)
    for (std::string& n : v) n = kv8_variant(n);
  return v;
}

// Every binary an M = 1 decode list binds, for a head form and
// the PLE scale form. Two-card lists add nothing new (the materialising _Y_NN is in every list: the PLE
// layer's prologue). Capture checks each exists before appending a command;
// tests/kernels/qwen4exp_variant_names_test.cc holds the union to the CMake block's list.
// The split-K slices a mixer GEMV leaves for the combine to sum: the int4 dense form's 8, the bf16 form's 1 (the MTP
// head's layer).
inline constexpr unsigned kHcSlicesInt4 = 8, kHcSlicesBf16 = 1;
inline std::vector<std::string> decode_variants(bool int8_head, bool ple_bf16_scale = true) {
  const unsigned S = kHcSlicesInt4;
  std::vector<std::string> v = {
      embed_variant(1),
      hc_combine_norm_variant(1, HcSrc::Embed, 0, true),
      hc_combine_norm_variant(1, HcSrc::Slices, S, true),
      hc_combine_norm_variant(1, HcSrc::Y, 0, true),
      hc_combine_norm_variant(1, HcSrc::None, 0, true),
      hc_combine_norm_variant(1, HcSrc::Y, 0, false),
      hc_down_variant(true),
      hc_down_variant(false),
      hc_up_mix_variant(1, true),
      hc_up_mix_variant(1, false),
      qkvz_variant(),
      ab_variant(),
      gdn_variant(1),
      gated_head_sig_variant(1),
      out_variant(true),
      qkvg_variant(true),
      idx_variant(),
      attn_prep_q4_variant(1, 2u),
      qsa_variant(1),
      qsa_attn_variant(1),
      router_variant(),
      route_variant(1),
      moe_variant(1, false),
      moe_variant(1, false, true),         // the expert tier's table form
      expert_check_variant(),              // its load check (engine construction, not the list)
      ple_gather_variant(1, ple_bf16_scale),
      ple_gather_variant(1, true, true),   // --n-gram-location ssd: the host-staged rows (bf16 scales only)
      ple_block_variant(1),
      ple_kv_variant(),
      lm_head_variant(int8_head),
      argmax1_variant(1),
      argmax2_variant(),
  };
  return v;
}
// The descriptor's forms (int4 dense and shared: loader::q4_forms refuses any other). `two_cards` binds nothing new (the
// materialising _Y_NN is every list's: the PLE prologue).
inline std::vector<std::string> decode_variants(const model::Qwen4ExpDesc& d, bool int8_head, bool two_cards,
                                                bool ple_bf16_scale = true) {
  (void)two_cards;
  return kv8_variants(decode_variants(int8_head, ple_bf16_scale), d.kv8);
}

// =================================================================================================================
// Qwen3.8-Flash-Next's PREFILL binaries by name - the host half of src/kernels/CMakeLists.txt's
// prefill block. A chunk of at most kPfC positions on the `l0` backend (runtime/qwen4exp/qwen4exp_prefill.h has the walk):
// the linears as slab GEMMs (prefill/pf_gemm.cl's pf_gemm_T0 over int4 dequant slabs or bf16 slabs), HC /
// indexer / PLE-gather sources rebuilt at M = kPfC, Qwen3.8's GDN chain (gdn_chunk_q4) with the sigmoid gated head,
// flash at 24 / 2 heads for the rows with <= 2051 visible positions and q4_pf_sparse_attn over each row's
// own list past them, the MoE through a 512-expert ushort sort and grouped GEMMs. New sources
// (src/kernels/qwen4exp/):
//   q4_pf_moe.cl    q4_pf_sort, q4_pf_gather[_routed], q4_pf_dequant_{gu,dn}, q4_pf_moe_combine
//   q4_pf_attn.cl   q4_pf_sparse_attn (DPAS over a gathered list)                               card only
//   q4_pf_ple.cl    q4_pf_ple_gate, q4_pf_ple_conv, q4_pf_ple_ring                               plain OpenCL C
// and three existing sources gain a define each, every existing binary's preprocessed source token for token as it
// was (commit 6499948's rule): prefill/pf_gated_head.cl GDN_GATE_SIGMOID (`pf_gated_head_SIG`), q4_qsa.cl QSA_PF
// (the M = kPfC prep without the in-launch ring write + q4_qsa_ring; `_PF`), q4_ple.cl PLE_PF (the gather's tokens
// from the chunk's id buffer, no ring write; `_PF`).
// the binaries that bake the chunk's rows (M = C: the HC, the indexer, the PLE gather and block, the head pass,
// tp's fold) are also built at kPfCWide; a variant's `C` is the scratch's chunk rows (runtime::qwen4exp::kPfC or
// kPfCWide), never a chunk's own (the fold's slots are M rows apart). In these sources M only bounds n_active, so a
// row's bits are the same at either build.
inline constexpr unsigned kPfC = 2048, kPfCWide = 4096, kPfCMax = 16384, kPfTm = 32, kPfSlab = 1024;
inline constexpr size_t kPfBatchBytes = size_t(512) << 20;   // gate||up: 513 blocks of 6,553,600 B, 81 a batch, 7
                                                             // batches; down: 3,276,800 B, 163 a batch, 4 (derived)
inline constexpr unsigned kPfSortWg = 256, kPfGatherWg = 64, kPfDequantWg = 16;
// hidden columns a combine work-group - q4_pf_moe_combine and q4_pf_moe_combine_tp 64 lanes x 8
inline constexpr unsigned kPfCombineCols = 512;
inline constexpr unsigned kPfKt = 32, kPfSparseWg = 32;      // q4_pf_sparse_attn: list entries a tile, 2 sub-groups
inline constexpr unsigned kPfPleWg = 256, kPfRingWg = 128;   // q4_pf_ple_*; q4_qsa_ring (= kPrepWg)
inline constexpr unsigned kPfIdxLd = 768;                    // the indexer GEMM's row pitch: pf_ld(640)
inline constexpr unsigned kPfHcDownLd = 512;                 // the HC down||inject GEMM's: pf_ld(336)
inline constexpr unsigned kPfHcUpRows = 4, kPfHcUpCols = 64;  // the up-mix's rows and columns a work-group (q4_hc.cl _R)
inline constexpr unsigned kPfFlashRpw = 8, kPfFlashHpw = 6;  // pf_flash_attn_Q24KV2: rows a work-group, heads (GQA 12)
// The sort's header (q4_pf_moe.cl H_*): [0] tiles used, [1] the shared expert's first row, [2] rows used, [3] C,
// [4 + e] expert e's rows, [4 + 512] C; padded to 16 words.
namespace pf_hdr {
inline constexpr unsigned kTiles = 0, kSharedRow = 1, kRows = 2, kC = 3, kCount = 4;
inline constexpr unsigned words() { return (kCount + kExperts + 1 + 15) / 16 * 16; }   // 528
}  // namespace pf_hdr

inline std::string pf_moe_variant() {   // "q4_pf_moe_E512_T10_D2560_I640_L256"
  return "q4_pf_moe_E" + std::to_string(kExperts) + "_T" + std::to_string(kTopK) + "_D" + std::to_string(kHidden) +
         "_I" + std::to_string(kInter) + "_L" + std::to_string(kPfSortWg);
}
inline std::string pf_sparse_attn_variant() {   // "q4_pf_sparse_attn_Q24KV2"
  return std::string("q4_pf_sparse_attn_Q") + std::to_string(kQHeads) + "KV" + std::to_string(kKvHeads);
}
inline std::string pf_ple_variant(unsigned C = kPfC) { return "q4_pf_ple_C" + std::to_string(C); }   // "q4_pf_ple_C2048"
// prefill/slab_bf16.cl's bf16 slab at this family's shapes (its entry point keeps the name kol_pf_bf16_slab).
inline std::string pf_bf16_slab_variant(unsigned K, unsigned N) {
  return "q4_pf_bf16_slab_K" + std::to_string(K) + "_N" + std::to_string(N);
}
// the int8 down||inject slab in the bf16 slab's place (its arguments and grid): "q4_hc_slab_i8_N336".
inline std::string pf_hc_slab_variant() { return "q4_hc_slab_i8_N" + std::to_string(kHcDownN); }
// The int4 (layout 0) slabs: whole 1024-column slabs through prefill/pf_dequant_slab.cl (qkv||z, q||gate||k||v), a
// zero-padded tail through prefill/slab_dequant_int4.cl (out_proj / o_proj: 2560 = 1024 + 1024 + 512).
inline bool pf_int4_slab_tail(unsigned N) { return N % kPfSlab != 0; }
// a chunk wider than kPfC rows (`wide`) dequantises the whole slabs with the block-store form (_BS) and runs
// pf_gemm_T0_R (the N-fastest order) - Qwen3.8's wide-chunk pair, both bit-identical to the plain pair.
inline std::string pf_int4_slab_variant(unsigned K, unsigned N, bool wide = false) {
  return pf_int4_slab_tail(N) ? "pf_int4_slab_K" + std::to_string(K) + "_N" + std::to_string(N)
                              : pf_dequant_slab_variant(K, N, 0, wide);
}
// sources at M = kPfC; the up-mix in the _R form (kPfHcUpRows rows of kPfHcUpCols columns a work-group,
// grid (2560 / kPfHcUpCols, C / kPfHcUpRows)) - each row bitwise the one-row form's.
inline std::string pf_hc_combine_norm_variant(HcSrc src, bool norm, unsigned C = kPfC) {
  return hc_combine_norm_variant(C, src, 1, norm);
}
// "q4_hc_up_mix_M2048_I_D512_R4C64_Q8": UP_DOWN = the GEMM's pitch; "_Q8" over the int8 up tiles (`hc8`
// false: over bf16 tiles, the kernels tests' comparison form)
inline std::string pf_hc_up_mix_variant(unsigned C = kPfC, bool hc8 = true) {
  return "q4_hc_up_mix" + m_(C) + "_I_D" + std::to_string(kPfHcDownLd) + "_R" + std::to_string(kPfHcUpRows) + "C" +
         std::to_string(kPfHcUpCols) + (hc8 ? "_Q8" : "");
}
// "q4_hc_up_gemm_M2048_D512": the chunk walk's up-mix on the matrix engine (q4_hc.cl UP_GEMM: q4_hc_up_act,
// q4_hc_up_slab_i8, q4_hc_up_fin around pf_gemm); the head's pass keeps pf_hc_up_mix_variant
inline std::string pf_hc_up_gemm_variant(unsigned C = kPfC) {
  return "q4_hc_up_gemm" + m_(C) + "_D" + std::to_string(kPfHcDownLd);
}
// "q4_qsa_M2048_T512_W256_PF_I4H" (bf16: the reference form without the suffix). The prompt pass selects with 256
// lanes a row (decode's one row keeps kSelectWg): the same lists, 0.31-0.40x the time at an 8192-row chunk 8-32k
// deep, 0.72x at 128k (probe_qsa_select).
inline constexpr unsigned kPfSelectWg = 256;
inline std::string pf_qsa_variant(unsigned C = kPfC, bool bf16 = false) {
  return "q4_qsa" + m_(C) + "_T" + std::to_string(kTopBlocks) + "_W" + std::to_string(kPfSelectWg) + "_PF" +
         (bf16 ? "" : "_I4H");
}
// Its q4_qsa_score: SCORE_R rows a work-group (src/kernels/CMakeLists.txt), grid (ceil(n / kScoreWg), pf_score_groups).
inline constexpr unsigned kPfScoreRows = 4;
inline unsigned pf_score_groups(unsigned C) { return (C + kPfScoreRows - 1) / kPfScoreRows; }
inline std::string pf_ple_gather_variant(bool bf16_scale, unsigned C = kPfC, bool staged = false) {
  return ple_gather_variant(C, bf16_scale) + "_PF" + (staged ? "_ST" : "");
}
// The reused prefill binaries at this family's shapes.
inline std::string pf_embed_variant() { return pf_embed_gather_variant(kHidden); }          // pf_embed_gather_D2560
inline std::string pf_ab_variant() { return pf_ab_proj_variant(kHidden); }                  // pf_ab_proj_D2560
inline std::string pf_router_variant() { return pf_moe_router_variant(kHidden, kRouterN); }
// MoE-model prefill what the walk binds for the router and a||b now - their weights re-laid as
// pf_gemm_T0's B slabs each chunk, the GEMM's rows at pitch P read by q4_route (ROUTE_LN = P) and pf_gdn_gate
// (AB_STRIDE = P). The two GEMVs above stay for the kernel tests' decode-row references.
inline constexpr unsigned kPfRouterPitch = 768, kPfAbPitch = 256;   // kernels::pf_route_slab_pitch(528 / 128)
inline std::string pf_router_slab_variant() { return kernels::pf_route_slab_variant(kHidden, kRouterN); }
inline std::string pf_ab_slab_variant() { return kernels::pf_route_slab_variant(kHidden, 128); }
inline std::string pf_route_gemm_variant() { return route_variant(1) + "_P" + std::to_string(kPfRouterPitch); }
inline std::string pf_gdn_gate_gemm_variant() { return kernels::pf_gdn_gate_gemm_variant(16, 48, kPfAbPitch); }
// The batch walk's grouped GEMMs over dequantised blocks (the kernel tests' reference for pf_moe_q4gemm; no chunk binds them).
inline std::string pf_gemm_gu_variant() { return pf_moe_gemm_variant(kHidden, 2 * kInter, false, true); }
inline std::string pf_gemm_dn_variant() { return pf_moe_gemm_variant(kInter, kHidden, false, false); }
// the walk's gate||up, the shared expert's rows read from x itself (SH_X: "pf_moe_q4gemm_K2560_N1280_SILU[_TBL]_SHX")
inline std::string pf_moe_gu_variant(bool table) { return pf_moe_q4gemm_variant(kHidden, 2 * kInter, true, table) + "_SHX"; }
// the sigmoid head one sub-group a (position, head) on the scan's bf16 o (pf_gated_head_SIG_OB)
inline std::string pf_gated_head_sig_variant() { return pf_gated_head_variant() + "_SIG_OB"; }
inline std::string pf_attn_prep_q4_variant() { return pf_attn_prep_q16_variant(kQHeads, kKvHeads); }
inline std::string pf_flash_q4_variant() { return pf_flash_attn_variant(kQHeads, kKvHeads); }
inline std::string pf_gate_q4_variant() { return pf_attn_variant(kQHeads, kKvHeads); }

// Every binary a prefill chunk binds (runtime/qwen4exp/qwen4exp_prefill.cc), for an attention form and the PLE scale
// form. The last row's head is decode's binaries (decode_variants: the capture checks them). Two cards add nothing (the
// chunk crosses by copy).
inline std::vector<std::string> prefill_variants(bool ple_bf16_scale = true, unsigned C = kPfC) {
  const bool wide = C > kPfC;
  std::vector<std::string> v = {
      pf_embed_variant(),
      pf_hc_combine_norm_variant(HcSrc::Embed, true, C),
      pf_hc_combine_norm_variant(HcSrc::Slices, true, C),
      pf_hc_combine_norm_variant(HcSrc::Y, true, C),
      pf_hc_combine_norm_variant(HcSrc::None, true, C),
      pf_hc_combine_norm_variant(HcSrc::Y, false, C),
      pf_hc_slab_variant(),
      pf_gemm_variant(false),
      pf_gemm_variant(false, wide),
      pf_hc_up_gemm_variant(C),
      kernels::pf_gemm_hcfin_variant(wide),
      pf_ab_variant(),
      pf_gdn_conv_variant(),
      pf_gdn_intra_variant(),       // A / solve / W-U / A2 in one launch (Qwen3.8's binary)
      pf_gdn_scan_variant() + "_OB",    // Qwen3.8's one-card scan (o as bf16 words) and front
      pf_gdn_front_variant() + "_PL",   // MoE-model prefill phase 2: conv + l2norm in one launch
      pf_gdn_front_variant() + "_PL_PB",   // a chunk past kPfSmallMaxRows rows: qkv||z as bf16 (pf_gemm_T0_B16)
      kernels::pf_gemm_bf16c_variant(),
      kernels::pf_gemm_bf16c_variant(wide),   // 4096-row chunk: pf_gemm_T0_B16_R
      pf_gated_head_sig_variant() + "_PB",
      pf_router_slab_variant(),     // the router and a||b on the dense GEMM
      pf_ab_slab_variant(),
      pf_route_gemm_variant(),
      pf_gdn_gate_gemm_variant(),
      pf_gated_head_sig_variant(),
      pf_bf16_slab_variant(kHidden, kIdxN),
      pf_attn_prep_q4_variant(),
      pf_qsa_variant(C),
      pf_flash_q4_variant(),
      pf_sparse_attn_variant(),
      pf_gate_q4_variant(),
      pf_router_variant(),
      route_variant(1),
      pf_moe_variant(),
      pf_moe_sort_mw_variant(kExperts, kTopK),            // the sort and the fused GEMMs
      pf_moe_gu_variant(false),                           // the shared expert's rows from x
      kernels::pf_gemm_silu_variant(),                    // pf_silu_table: the gate||up's SiLU table
      pf_moe_q4gemm_variant(kInter, kHidden, false),
      pf_moe_gu_variant(true),                            // the expert tier's table form
      pf_moe_q4gemm_variant(kInter, kHidden, false, true),
      pf_ple_gather_variant(ple_bf16_scale, C),
      pf_bf16_slab_variant(kHidden, kPleKvN),
      pf_ple_variant(C),
      pf_int4_slab_variant(kHidden, kQkvzN, wide),
      pf_int4_slab_variant(kHidden, kQkvgN, wide),
      pf_int4_slab_variant(kGdnZN, kHidden),
      // a chunk of at most kPfSmallMaxRows rows: the dense GEMMs as pf_gemm_small (runtime/prefill/gemm_l0.cc
      // pf_small_tile: up to 896 rows, then up to 1024)
      pf_gemm_small_variant(2, 2, 4, false),
      pf_gemm_small_variant(4, 2, 4, false),
  };
  return v;
}

// The int8 walk's binaries (desc.pf_int8) for `card`'s four int4 dense linears (one card's descriptor, or a tp
// card's: model::q4_tp_card) - the rotating quantiser at each K, the requant (_PAD where K is not whole 1024 blocks),
// pf_gemm_i8 and its bf16-output form.
inline std::vector<std::string> pf_int8_variants(const model::Qwen4ExpDesc& card) {
  std::vector<std::string> v = {pf_gemm_i8_variant(false), "pf_gemm_i8_B16"};
  for (model::Q4LinearId id : {model::Q4LinearId::GdnQkvz, model::Q4LinearId::GdnOut, model::Q4LinearId::QsaQkvg,
                               model::Q4LinearId::QsaO}) {
    const unsigned K = card.linear(id).shape.K;
    for (const std::string& b : {pf_quant_had_variant(K), pf_requant_rot_variant(0, K % 1024 != 0)})
      if (std::find(v.begin(), v.end(), b) == v.end()) v.push_back(b);
  }
  if (card.kv8) {   // over the int8 cache: the writer's int8 q and the sparse rows' int8 scores
    const std::string tag = "Q" + std::to_string(card.q_heads) + "KV" + std::to_string(card.kv_heads);
    v.push_back("pf_attn_prep_kv8_" + tag + "_I8S");
    v.push_back("q4_pf_sparse_attn_" + tag + "_KV8_I8S");
  }
  return v;
}

// a tensor-parallel card's prefill binaries (src/kernels/CMakeLists.txt's tensor-parallel prefill block;
// the walk: runtime/qwen4exp/qwen4exp_prefill.cc, tp). The card's linears, GDN at 8 / 24 heads, the attention at 12 q /
// 1 kv heads, the MoE at the half width 320 with the down's bf16 rows and the card's combine, the fold of the two cards'
// partials.
inline constexpr unsigned kTpGdnK = 8, kTpGdnV = 24, kTpQHeads = 12, kTpKvHeads = 1;
inline constexpr unsigned kTpPfGuWgN = 128;   // pf_moe_q4gemm_K2560_N640_SILU's columns a work-group (WGN 4)
inline std::string tp_pf_moe_gu_variant(bool table) {   // "pf_moe_q4gemm_K2560_N640_SILU[_TBL]_SHX"
  return pf_moe_q4gemm_variant(kHidden, 2 * kTpInter, true, table) + "_SHX";
}
inline std::string tp_pf_moe_dn_variant(bool table) {   // "pf_moe_q4gemm_K320_N2560[_TBL]"
  return pf_moe_q4gemm_variant(kTpInter, kHidden, false, table);
}
inline std::string tp_pf_combine_variant() { return "q4_pf_moe_combine_tp_E512_T10_D2560"; }
// the fold of the two cards' partials: the mixers' fp32 (_S2) or the MoE's bf16 (_B2, `halves`)
inline std::string tp_pf_fold_variant(bool norm, unsigned C = kPfC, bool halves = false) {
  return hc_combine_norm_variant(C, halves ? HcSrc::Halves : HcSrc::Slices, 2, norm);
}
inline std::string tp_head_fold_variant() { return hc_combine_norm_variant(1, HcSrc::Halves, 2, true); }
inline std::string tp_pf_sparse_attn_variant() { return "q4_pf_sparse_attn_Q12KV1"; }
inline std::vector<std::string> tp_prefill_variants(const model::Qwen4ExpDesc& one, bool ple_bf16_scale = true,
                                                   unsigned C = kPfC) {
  const model::Qwen4ExpDesc c = model::q4_tp_card(one, 0);
  const bool wide = C > kPfC;
  std::vector<std::string> v = {
      pf_embed_variant(), pf_hc_combine_norm_variant(HcSrc::Embed, true, C), pf_hc_combine_norm_variant(HcSrc::None, true, C),
      tp_pf_fold_variant(true, C), tp_pf_fold_variant(false, C), tp_pf_fold_variant(true, C, true),
      tp_pf_fold_variant(false, C, true), tp_head_fold_variant(), pf_hc_slab_variant(),
      pf_gemm_variant(false), pf_gemm_variant(false, wide), pf_hc_up_gemm_variant(C), kernels::pf_gemm_hcfin_variant(wide),
      pf_gdn_conv_variant(kTpGdnK, kTpGdnV),
      pf_gdn_intra_variant(kTpGdnK, kTpGdnV), pf_gdn_scan_variant(kTpGdnK, kTpGdnV) + "_OB_V16",
      pf_gdn_front_variant(kTpGdnK, kTpGdnV) + "_PL", pf_gdn_front_variant(kTpGdnK, kTpGdnV) + "_PL_PB",
      kernels::pf_gemm_bf16c_variant(), kernels::pf_gemm_bf16c_variant(wide),
      pf_gated_head_variant(kTpGdnK, kTpGdnV) + "_SIG_OB_PB",
      pf_router_slab_variant(), pf_ab_slab_variant(), pf_route_gemm_variant(),
      kernels::pf_gdn_gate_gemm_variant(kTpGdnK, kTpGdnV, kPfAbPitch), pf_gated_head_variant(kTpGdnK, kTpGdnV) + "_SIG_OB",
      pf_bf16_slab_variant(kHidden, kIdxN), pf_attn_prep_q16_variant(kTpQHeads, kTpKvHeads), pf_qsa_variant(C),
      pf_flash_attn_variant(kTpQHeads, kTpKvHeads), tp_pf_sparse_attn_variant(), pf_attn_variant(kTpQHeads, kTpKvHeads),
      pf_moe_variant(), pf_moe_sort_mw_variant(kExperts, kTopK), tp_pf_moe_gu_variant(false), tp_pf_moe_dn_variant(false),
      tp_pf_moe_gu_variant(true), tp_pf_moe_dn_variant(true), tp_pf_combine_variant(),
      pf_ple_gather_variant(ple_bf16_scale, C), pf_bf16_slab_variant(kHidden, kPleKvN), pf_ple_variant(C),
      pf_gemm_small_variant(2, 2, 4, false), pf_gemm_small_variant(4, 2, 4, false)};   // chunks of <= 1024 rows
  for (const model::Q4LinearId id :
       {model::Q4LinearId::GdnQkvz, model::Q4LinearId::QsaQkvg, model::Q4LinearId::GdnOut}) {
    const model::Q4Linear l = c.linear(id);
    v.push_back(pf_int4_slab_variant(l.shape.K, l.shape.N, wide));
  }
  return v;
}

// =================================================================================================================
// Qwen3.8-Flash-Next's MTP head and verify lists by name - the host half of src/kernels/
// CMakeLists.txt's block (B70_Q4EXP and B70_MTP). What the lists bind (runtime/qwen4exp/qwen4exp_capture.cc):
//   verify at M = k + 1 (1..4), every device: decode list at M rows - every kernel rebuilt at M = 2..4 (the
//     q4_ sources, attn_prep _Q24KV2 / _S1, prep_gated_head _SIG, embed_gather D2560, the GEMVs at this family's
//     shapes) - with the GDN step `gdn_step_defer_M<M>_G1` (verify-cost-m8's DEFERRED build, no per-row state,
//     the committed rows replayed by the next launch; PEND_PAR = ONE layer's pending rows: the engine lays a layer's
//     two parities side by side, layer-major, so it does not bake a layer count - Qwen3.8's `gdn_step_defer_M<M>`
//     bakes 48 layers a parity) and, on the PLE layer at M > 1, q4_pf_ple (three-launch
//     cut of q4_ple_block, which is M = 1 only) at C = 4; argmax_stage1_M<M> is Qwen3.8's (vocab 248077 used);
//   the head's KV pass in every verify list (last device): q4_mtp (norm, fuse) at M, fc_embedding gemv_bf16 {2560,
//     2560} at M and fc_hidden at M = 4 a row, the attn side's gated residual (_X: H materialised by the fuse), the
//     head's bf16 q||gate||k||v and indexer at M, attn_prep _Q24KV2_S1 and q4_qsa at M;
//   a draft step (M = 1): q4_mtp_M1, the fc's, the head's QSA layer (bf16 dense, int4 experts, bf16 shared: _SHB) and
//     its final mixer, lm_head, argmax - every M = 1 decode binary but q4_mtp and the fc's;
//   the prefill's head pass (M = kPfC): q4_mtp _PF (the chunk's ids), the fc's as bf16 slabs {2560, 2560}, then the prefill's
//     binaries (combine _X / _Y_NN, the HC down slab, up_mix, the k||v slab of q||gate||k||v, the indexer slab,
//     pf_attn_prep_q16, q4_qsa _PF).
// The norm form of pre_fc_norm_hidden is a binary: `_SINGLE` (one RMS over the row's 10240, vLLM's) or
inline constexpr unsigned kMtpVerifyRows = 4;   // = runtime::qwen4exp::kVerifyRows
inline constexpr unsigned kMtpWg = 256;
// "q4_mtp_M1_SINGLE", + "_PF" at M = kPfC (the prefill's head pass: tokens from the chunk's ids).
inline std::string mtp_variant(unsigned M, bool pf = false) {
  return "q4_mtp" + m_(M) + "_SINGLE" + (pf ? "_PF" : "");
}
inline std::string gdn_defer_variant(unsigned M) { return "gdn_step_defer_M" + std::to_string(M) + "_G1"; }
static_assert(gdn_pend_layer_bytes(16, kGdnHeads) == 1073152, "src/kernels/CMakeLists.txt's PEND_PAR (_G1)");
inline std::string pf_ple_verify_variant() { return "q4_pf_ple_C" + std::to_string(kMtpVerifyRows); }   // q4_pf_ple_C4
inline std::string bf16_m_variant(unsigned M, unsigned K, unsigned N) { return gemv_bf16_variant(M, K, N, gemv_bf16_tiling(N)); }
inline std::string fc_variant(unsigned M) { return bf16_m_variant(M, kHidden, kHidden); }   // gemv_bf16_M<M>_K2560_N2560
// The dense / head linears at M rows (M = 1 helpers above are these at M = 1). The int4 / int8 forms
// by `k` - gemv_kind(M) in the lists (gemv / gemv_i8w at M = 1, gemm_sm at M >= 2, kSmallMTuning's Flash-Next rows),
// Gemv under the tests' override (runtime::CaptureOptions::force_linear) and by default here.
inline std::string qkvz_m_variant(unsigned M, LinearKind k = LinearKind::Gemv) {
  return int4_linear_variant(k, M, kHidden, kQkvzN, 1, 0);
}
inline std::string qkvg_m_variant(unsigned M, bool int4, LinearKind k = LinearKind::Gemv) {
  return int4 ? int4_linear_variant(k, M, kHidden, kQkvgN, 2, 0) : bf16_m_variant(M, kHidden, kQkvgN);
}
inline std::string out_m_variant(unsigned M, LinearKind k = LinearKind::Gemv) {
  return int4_linear_variant(k, M, kGdnZN, kHidden, 8, 0);
}
inline std::string lm_head_m_variant(unsigned M, bool int8, LinearKind k = LinearKind::Gemv) {
  return int8 ? int8_linear_variant(k, M, kHidden, kVocab) : bf16_m_variant(M, kHidden, kVocab);
}

// Every binary a verify list at M binds (one device or the last of two: the union), for the head form, the PLE
// scale form. Two cards add nothing new (the materialising _Y_NN is every list's).
inline std::vector<std::string> verify_variants(unsigned M, bool int8_head, bool ple_bf16_scale,
                                                LinearKind k) {
  const unsigned S = kHcSlicesInt4;
  std::vector<std::string> v = {
      embed_variant(M),
      hc_combine_norm_variant(M, HcSrc::Embed, 0, true),
      hc_combine_norm_variant(M, HcSrc::Slices, S, true),
      hc_combine_norm_variant(M, HcSrc::Y, 0, true),
      hc_combine_norm_variant(M, HcSrc::None, 0, true),
      hc_combine_norm_variant(M, HcSrc::Y, 0, false),
      hc_down_i8_variant(M, true),
      hc_down_i8_variant(M, false),
      hc_up_mix_variant(M, true),
      hc_up_mix_variant(M, false),
      qkvz_m_variant(M, k),
      bf16_m_variant(M, kHidden, kAbN),
      gdn_defer_variant(M),
      gated_head_sig_variant(M),
      out_m_variant(M, k),
      qkvg_m_variant(M, true, k),
      bf16_m_variant(M, kHidden, kIdxN),
      attn_prep_q4_variant(M, 2u),
      qsa_variant(M),
      qsa_attn_variant(M),
      bf16_m_variant(M, kHidden, kRouterN),
      route_variant(M),
      moe_variant(M, false, false, M > 1),   // the union-read MoE at M >= 2
      moe_variant(M, false, true, M > 1),
      ple_gather_variant(M, ple_bf16_scale),
      bf16_m_variant(M, kHidden, kPleKvN),
      M == 1 ? ple_block_variant(1) : pf_ple_verify_variant(),
      lm_head_m_variant(M, int8_head, k),
      argmax1_variant(M),
      argmax2_variant(),
      // the head's KV pass
      mtp_variant(M),
      fc_variant(M),
      fc_variant(kMtpVerifyRows),
      qkvg_m_variant(M, false),
      attn_prep_q4_variant(M, 1u),
  };
  return v;
}
// Without `k`: the lists' rule, gemv_kind(M).
inline std::vector<std::string> verify_variants(unsigned M, bool int8_head, bool ple_bf16_scale) {
  return verify_variants(M, int8_head, ple_bf16_scale, gemv_kind(M));
}
inline std::vector<std::string> verify_variants(const model::Qwen4ExpDesc& d, unsigned M, bool int8_head,
                                                bool ple_bf16_scale, LinearKind k) {
  return kv8_variants(verify_variants(M, int8_head, ple_bf16_scale, k), d.kv8);
}
inline std::vector<std::string> verify_variants(const model::Qwen4ExpDesc& d, unsigned M, bool int8_head,
                                                bool ple_bf16_scale) {
  return verify_variants(d, M, int8_head, ple_bf16_scale, gemv_kind(M));
}
// The 16-row verify list (prompt lookup's long runs; src/kernels/CMakeLists.txt's 16-row block, runtime::qwen4exp::
// kWideRows): the verify list's walk at 16 rows, its ids in Control::wide_cur / wide_out. Where a rejected row would
// overwrite a ring slot the next step reads, the list writes none and the commit list writes the accepted rows':
// the indexer prep is q4_qsa.cl's prefill form at the GEMV's pitch (wide_qsa_variant: q4_qsa_ring is its commit
// launch), the PLE gather its prefill form (ids from wide_cur) and the PLE block q4_pf_ple at C = 16 (its ring launch
// at the commit). The CPU route's MoE build (q4_moe_M16_..._TBL_U_CPU) is bound where the engine has the route.
// The 8-row verify lists (the DFlash drafter's up to 7 drafts; the 8-row block, runtime::qwen4exp::kDfRows) are the
// same form at M = 5..8 rows: a 5..8-row launch would overwrite tail-ring slots of the open block, so their ring
// writes move to the commit list as well. Their ids are Control::cur_token / out_token (8 slots: the narrow lists'
// embed_gather and argmax_stage2), the engine copying them to wide_cur for the PLE gather and the commit's ring.
inline constexpr unsigned kWideRows = 16;
inline constexpr unsigned kDfRows = 8;
inline std::string wide_qsa_variant(unsigned M = kWideRows) { return qsa_variant(M, true) + "_PF_I4H_LD640"; }   // q4_qsa_M16_T512_W1024_PF_I4H_LD640
inline std::string wide_ple_variant(unsigned M = kWideRows) { return pf_ple_variant(M); }              // q4_pf_ple_C16
// The MoE at 16 (or 5..8) rows: the union read with its schedule written once a layer (q4_moe_union.cl UNION_PLAN:
// q4_moe_plan, gate||up, the down over its sets into fp32 [M][11][2560] partials, q4_moe_finish); _CPU with the CPU
// route.
inline std::string wide_moe_variant(unsigned M, bool table, bool cpu = false) {
  return moe_variant(M, false, table, true) + "_PL" + (cpu ? "_CPU" : "");
}
inline constexpr unsigned kWideMoePlanWg = 256, kWideMoeFinishWg = 256;
inline constexpr unsigned wide_moe_plan_words(unsigned M = kWideRows) { return 1 + 4 * (M * kTopK + 1) + M * kSlots; }
// `head`: the MTP head's KV pass in the list (the drafter's lists have none).
inline std::vector<std::string> wide_variants(const model::Qwen4ExpDesc& d, bool int8_head, bool ple_bf16_scale,
                                              unsigned M = kWideRows, bool head = true) {
  const unsigned S = kHcSlicesInt4;
  const LinearKind k = LinearKind::SmallM;
  std::vector<std::string> v = {
      embed_variant(M),
      hc_combine_norm_variant(M, HcSrc::Embed, 0, true),
      hc_combine_norm_variant(M, HcSrc::Slices, S, true),
      hc_combine_norm_variant(M, HcSrc::Y, 0, true),
      hc_combine_norm_variant(M, HcSrc::None, 0, true),
      hc_combine_norm_variant(M, HcSrc::Y, 0, false),
      hc_down_i8_variant(M, true),
      hc_down_i8_variant(M, false),
      hc_up_mix_variant(M, true),
      hc_up_mix_variant(M, false),
      qkvz_m_variant(M, k),
      bf16_m_variant(M, kHidden, kAbN),
      gdn_defer_variant(M),
      gated_head_sig_variant(M),
      out_m_variant(M, k),
      qkvg_m_variant(M, true, k),
      bf16_m_variant(M, kHidden, kIdxN),
      attn_prep_q4_variant(M, 2u),
      wide_qsa_variant(M),
      qsa_attn_variant(M),
      bf16_m_variant(M, kHidden, kRouterN),
      route_variant(M),
      wide_moe_variant(M, false),
      wide_moe_variant(M, true),
      pf_ple_gather_variant(ple_bf16_scale, M),
      bf16_m_variant(M, kHidden, kPleKvN),
      wide_ple_variant(M),
      lm_head_m_variant(M, int8_head, k),
      argmax1_variant(M),
      argmax_stage2_variant(M),
  };
  if (head)   // the head's KV pass
    for (const std::string& h : {mtp_variant(M), fc_variant(M), fc_variant(kMtpVerifyRows), qkvg_m_variant(M, false),
                                 attn_prep_q4_variant(M, 1u)})
      v.push_back(h);
  return kv8_variants(v, d.kv8);
}

// The 16-row list under tp (src/kernels/CMakeLists.txt's tp 16-row block): a card's binaries at its shapes beyond the
// one-card 16-row list's replicated ones. The MoE: the union read with its schedule at the half width (q4_moe_plan,
// gate||up, the down into the card's fp32 partials [16][11][2560]), the card's own combine (q4_moe_finish_part: the
// routed sum and the shared partial [16][2][2560]), the two cards' summed by tp_send + tp_sum over them as one
// [16][2 x 2560] row block (kTpWideMoeFoldG chunks a row), then q4_moe_finish_sum into y.
// cpu (_TBL only): the card's host-RAM half experts computed on the CPU.
// The 8-row lists under tp (the DFlash drafter's up to 7 drafts; the tp 8-row block) are the same form at M = 5..8
// rows, over the same 16-row landings (TP_MROWS 16: lists of fewer rows advance the counters of the rows they skip).
inline std::string tp_wide_moe_variant(unsigned M, bool table, bool cpu = false) {
  return "q4_moe_M" + std::to_string(M) + "_E512_T10_D2560_I320_SH4" + std::string(table ? "_TBL" : "") + "_U_PL" +
         (cpu ? "_CPU" : "");
}
inline constexpr unsigned kTpWideMoeFoldG = 40;
inline std::string tp_wide_moe_cross_variant(unsigned rank, unsigned M = kWideRows) {
  return "tp_cross_M" + std::to_string(M) + "_K" + std::to_string(2 * kHidden) + "_G" +
         std::to_string(kTpWideMoeFoldG) + "_S1_X_R" + std::to_string(rank) + "_sum";
}
// (bf16 KV names: kv8_variants gives the int8 KV twins.)
inline std::vector<std::string> tp_wide_variants(const model::Qwen4ExpDesc& card, unsigned rank, bool table,
                                                 unsigned M = kWideRows) {
  return {
      kernels::gemm_sm_variant(M, *kernels::small_m_tuning(kHidden, card.qkvz_n(), 1, 0)),
      kernels::gemm_sm_variant(M, *kernels::small_m_tuning(kHidden, card.qkvg_n(), 2, 0)),
      tp_wide_out_variant(card.q_n(), M),
      tp_wide_sum_variant(rank, M),
      tp_gdn_defer_variant(M),
      tp_gated_head_sig_variant(M),
      tp_attn_prep_variant(M),
      tp_qsa_attn_variant(M),
      tp_wide_moe_variant(M, table),
      tp_wide_moe_cross_variant(rank, M),
      kernels::gemv_i8w_variant(M, kHidden, card.vocab),
      kernels::tp_argmax_variant(M, card.vocab, card.vocab_used, rank * card.vocab),
  };
}

// Every binary a draft step binds (the last device, M = 1): the head's layer is bf16 dense and bf16 shared
// (loader::q4_mtp_desc) with int4 experts, whatever the main model's form.
inline std::vector<std::string> draft_variants(bool int8_head) {
  return {mtp_variant(1),
          fc_variant(1),
          fc_variant(kMtpVerifyRows),
          hc_combine_norm_variant(1, HcSrc::None, 0, true),
          hc_combine_norm_variant(1, HcSrc::Slices, 1, true),
          hc_combine_norm_variant(1, HcSrc::Y, 0, true),
          hc_down_variant(true),
          hc_down_variant(false),
          hc_up_mix_variant(1, true),
          hc_up_mix_variant(1, false),
          qkvg_variant(false),
          idx_variant(),
          attn_prep_q4_variant(1, 1u),
          qsa_variant(1),
          qsa_attn_variant(1),
          out_variant(false),
          router_variant(),
          route_variant(1),
          moe_variant(1, true),
          lm_head_variant(int8_head),
          argmax1_variant(1),
          argmax2_variant(),
          draft_prob_variant(kVocab, kVocabUsed)};   // the head's probability for the step-K choice
}
// Every binary the prefill's head pass binds (the last device, a chunk).
inline std::vector<std::string> mtp_prefill_variants(unsigned C = kPfC) {
  return {mtp_variant(C, true),
          pf_bf16_slab_variant(kHidden, kHidden),
          pf_gemm_variant(false),
          pf_gemm_variant(false, C > kPfC),
          pf_hc_combine_norm_variant(HcSrc::None, true, C),
          pf_hc_combine_norm_variant(HcSrc::Y, false, C),
          pf_hc_slab_variant(),
          pf_hc_up_mix_variant(C),
          pf_bf16_slab_variant(kHidden, kQkvgN),
          pf_bf16_slab_variant(kHidden, kIdxN),
          kernels::kv_only(pf_attn_prep_q4_variant()),   // the kv heads only
          pf_qsa_variant(C),
          hc_combine_norm_variant(1, HcSrc::None, 0, true)};   // prefill_head's final mixer over R (H materialised)
}

}  // namespace kernels::qwen4exp
