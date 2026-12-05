#pragma once
#include <cstdint>

#include "runtime/buffers.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"
#include "runtime/prefill_backend.h"

namespace runtime::prefill {

// The WY-representation chunked gated delta rule for ONE GDN layer over `C` new
// positions, intra-chunk 64. Reads and writes the SAME `gdn_state` and
// `conv_ring` buffers `gdn_step` uses, in place and in decode's layouts, so
// decode continues from position `pos + C` with no translation.
//
//   qkvz_partials  fp32 [C][16384]   the layer's qkv‖z GEMV output at **S = 1**.
//                                    Rounded to bf16 INSIDE, at the single point
//                                    gdn_step.cl:253 rounds -
//                                    which is what self-consistency
//                                    bar rests on.
//   ab_out         fp32 [C][128]     decode's ab_out layout: a at [0,48),
//                                    b at [48,96), zero-padded to 128. The bf16
//                                    round happens inside, at gdn_step.cl:289-290.
//   gdn_state      fp32 [48][128][128]  THIS layer's slice, k-major
//   conv_ring      bf16 [16][10240]     THIS layer's slice, slot-major
//   small          the layer's GDN block base: conv weights at 0, negA at
//                  NEGA_OFF, dt_bias at DTBIAS_OFF, the gated norm at
//                  loader::kGdnOffGatedNorm
//   y              bf16 [C][6144]    the out_proj input.
//                                    `gdn_chunk` owns the WHOLE GDN mixer, so
//                                    its tenth and last launch is
//                                    `pf_gated_head` and `y` is post-gate.
//
// `layer` is not a parameter: the caller passes that layer's pointers, which is
// how `capture.cc:492-493` binds them.
//
// **Two parameters interfaces.md's declaration does not have, both mechanical
// and both recorded rather than silent:**
//   * `PrefillScratch& s` - the nine kernels' scratch. The same deviation
//     is taken for `gdn_chunk` and `attn_chunk`. The tensor contract above is unchanged.
//   * `KernelCache& kc` - binary loading was put on `Context` as
//     `Context::kernel(variant, entry, wg)`; the cache lives beside `Context`
//     instead (`kernels.h`).
//
// At most ten launches per call (gdn_chunk_launches), in the order `gdn.cc` lists them. `C` must be in
// (0, s.chunk_cap()]; anything else throws.
//
// `backend` (phase 2): on a MoE model the l0 backend binds the one-launch intra-chunk kernel; l0-int8 keeps the
// four launches. `one_card`: Qwen3.8's one-card walk and a pipeline stage (its rings are one card's,
// bitwise) bind it on both backends; the tp card keeps the four.
void gdn_chunk(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t pos, uint32_t C,
               const void* qkvz_partials, const float* ab_out, float* gdn_state,
               uint16_t* conv_ring, const void* small, uint16_t* y,
               PrefillBackend backend = PrefillBackend::L0, bool partials_bf16 = false, bool one_card = false);

// What one `gdn_chunk` call appends to the L0 list. Asserted through
// `Context::launches()` rather than restated in prose; launch
// arithmetic reads it.
inline constexpr size_t kGdnChunkLaunches = 10;

// MoE-model prefill phase 2: a MoE model's
// gdn_chunk (Ornith) runs the conv + l2norm as one launch (pf_gdn_front, bitwise) and, on the l0 backend, A / T /
// w, u / A2 as one launch (pf_gdn_intra, judged). Qwen3.8 runs the front too (nine launches), and on one card the
// one-launch intra as well (six); its TP card keeps the ten.
// The launches one gdn_chunk call appends for `d` on backend `b`.
size_t gdn_chunk_launches(const model::ModelDesc& d, PrefillBackend b, bool one_card);

// on a MoE model the a||b runs as the dense GEMM (tiled_gemm on its B slab, made once by
// make_route_slabs - still one launch) into rows at pitch pf_route_slab_pitch(128) = 256 in the MoE scratch's
// GEMM region, and gdn_chunk's pf_gdn_gate reads that pitch (pf_gdn_conv _AB256). On both backends since
// the Ornith l0-int8 change (l0-int8's GEMV form left Ornith's served tool-call row on a 0.05-ulp tie the f32 judge rejects). Qwen3.8 at
// its one-card heads (runtime::prefill_ab_on_gemm) the same, into ab_out at pitch 256 (judged, not bitwise: 47 ms of
// GEMV at 4k); a tensor-parallel card: one pf_ab_proj launch into ab_out.
bool ab_on_gemm(const model::ModelDesc& d);

// A MoE model's (Ornith) and Qwen3.8's at 16 / 48 heads (one card, a pipeline stage) qkv||z partials at a chunk of
// more than kPfSmallMaxRows rows (pf_gemm, pf_gemm_i8): stored as the bf16
// words pf_gdn_front and pf_gated_head round them to (linear_l0's `bf16_out`, gdn_chunk's `partials_bf16`) -
// bitwise, half the bytes. Shorter chunks keep fp32 (pf_gemm_q4 / pf_gemm_small have no bf16 C).
bool qkvz_bf16(const model::ModelDesc& d, uint32_t C);

// --- the scan's DISPATCH PROOF ----------------------------------------------
// Rule: a
// gate run was not admissible evidence unless the run itself said which scan
// entry it launched (the B70_PREFILL_GDN_SCAN selector is gone since the
// zero-config cleanup; the proof stays). The 2026-09-21
// record that declared the split scan green was measuring `pf_gdn_scan`, and
// nothing in its output could have shown that.
//
//   * `gdn_scan_entry_name()` is the entry `gdn_chunk` binds.
//   * `gdn_scan_launched_entry()` is the entry string the LAST scan launch was
//     actually built with - `nullptr` until one has happened. A test that
//     prints it after its prefill is reporting the kernel that ran, not the
//     kernel it asked for.
//
// Neither is a configuration API: the selector stays private to `gdn.cc`.
const char* gdn_scan_entry_name();
const char* gdn_scan_launched_entry();

// The `pf_gdn_wy` entry that makes the scan's A2 (launch 8). The scan reads A2 as
// packed hi / lo bf16 words (runtime/prefill/gdn_a2_pack.h), so a walk that binds
// `gdn_scan_entry_name()` binds this A2 entry with it.
const char* gdn_a2_entry_name();

}  // namespace runtime::prefill
