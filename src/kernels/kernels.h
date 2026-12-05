#pragma once
#include <cstddef>
#include <string>
#include <vector>

#include "kernels/linear_kind.h"
#include "kernels/xe_cores.h"
#include "kernels/shape_suffix.h"

namespace kernels {
// Absolute path of the build's compiled device binaries, as compiled in; defined in the build's generated
// kernel_dir.cc, which b70_target_kernel_dir in CMake links.
const char* compiled_kernel_dir();
// The directory kernels are read from: the compiled-in path when it exists (the Docker image, a build tree),
// else <the executable's directory>/../kernels (an extracted release tarball, found through /proc/self/exe).
// resolve_kernel_dir is the lookup itself, pure apart from the two paths, so a host test drives it; kernel_dir()
// applies it to this process and throws one plain sentence naming both places when neither exists.
std::string resolve_kernel_dir(const std::string& compiled, const std::string& exe_path);
const std::string& kernel_dir();
// Absolute path of a compiled device binary by variant name.
std::string path(const std::string& variant);
// gemv.cl's in-work-group K split (GEMV_KSL) of a shape, at every M. A tensor parallel card's qkv||z (Qwen3.8
// 5120 x 8192 L1, Qwen3.8-Flash-Next 2560 x 8192 L0, both S 1 - gdn_step and the gated head read one slice) launches
// N / 16 = 512 sub-groups, a quarter of what the card holds, and read at 394 GB/s; four K-slice sub-groups a column tile
// make 2,048 on the same grid. The name carries _KS<n> and the work-group is 64 x n (gemv_wg_size), so a binary built
// at another split is a missing file, not a wrong launch. add_gemv_variant (src/kernels/CMakeLists.txt) holds the same
// rule.
inline constexpr unsigned gemv_ksl(unsigned K, unsigned N, unsigned S, unsigned L) {
  return N == 8192 && S == 1 && ((K == 5120 && L == 1) || (K == 2560 && L == 0)) ? 4 : 1;
}
inline constexpr unsigned gemv_wg_size(unsigned K, unsigned N, unsigned S, unsigned L) {
  return 64 * gemv_ksl(K, N, S, L);
}
inline std::string gemv_variant(unsigned M, unsigned K, unsigned N, unsigned S, unsigned L) {
  const unsigned ksl = gemv_ksl(K, N, S, L);
  return "gemv_M" + std::to_string(M) + "_K" + std::to_string(K) + "_N" + std::to_string(N) +
         "_S" + std::to_string(S) + "_L" + std::to_string(L) + (ksl > 1 ? "_KS" + std::to_string(ksl) : "");
}
// **`gemv_bf16`'s tiling - two compile-time knobs, chosen per shape.** They are
// the kernel's `COLS_PER_WG` and `KSPLIT` (src/kernels/gemv_bf16.cl); together
// they fix the compiled variant's name, the work-group size
// (`cols * ksplit` lanes) and the grid (`N / cols` work-groups). `{64, 1}` is
// what every bf16 GEMV was compiled at until the retiling.
//
// **The choice is a function of `N` and lives here** so that the two callers
// that must agree - the runtime (src/runtime/capture.cc) and the table check
// (tests/kernels/kernel_table_test.cc) - cannot drift apart. It is not a
// project-wide invariant: tools/probe/probe_gemv.cc builds its own tiling and
// bypasses this function. That is harmless because the probe times `lm_head`
// only, at the default `{64, 1}`, which is what this function would hand it -
// but a probe row for any other shape must be routed through here first.
//
// `lm_head` (N = 248320) keeps `{64, 1}`: 3880 work-groups at 98.5% of measured
// bandwidth in situ, nothing to win, and measured unmoved in situ across the
// change - **4378.555 -> 4379.089 µs/launch, +0.012%** (before at `43bb720`,
// after at the committed `a1e2d3a`; docs/12 `gemv_bf16` carries both rollups).
//
// Its **binary is not** byte-identical, though its ocloc command line is:
// restructuring the K loop for `KSPLIT` changed IGC's output at `KSPLIT == 1`
// too. What covers lm_head's numerics is therefore not the defines but the
// acceptance that ran after the change - the golden gate 96/96 element-exact
// (every token passes through lm_head's logits and argmax) and
// replay_determinism_test green. `-cl-fp32-correctly-rounded-divide-sqrt` does
// not pin `FP_CONTRACT`, so "same defines ⇒ same numerics" was never airtight
// for any kernel here; the gate is the arbiter and always was.
// `a‖b` (N = 128) takes `{16, 16}` - 8 work-groups of 16 K-slice subgroups, so
// **128 hardware threads over the launch instead of 8**, and both halves of the
// pair earn their place: the `ksplit` is what creates the threads and the
// `cols` is what spreads them over eight Xe-cores rather than one.
//
// The width is measured, not chosen (docs/12 `gemv_bf16`, in situ, three points):
// ksplit 1 / 4 / 16 read **48.774 / 13.115 / 5.340 µs** per launch. 16 stops
// 2.4x above the shape's 2.22 µs traffic floor, so at most 0.15 ms/token is
// left in it and a 32-way split cannot repay its own gate run.
//
// **`ksplit > 1` changes the summation order** (the K slices are merged by a
// fixed SLM tree - gemv_bf16.cl states the order), so a variant with it is held
// to the reference tolerance and to the golden gate, not to bit-identity.
inline constexpr unsigned kGemvBf16Cols = 64;      // 4 subgroups per work-group
inline constexpr unsigned kGemvBf16TinyCols = 16;  // 1 column tile per work-group
// kBuiltXeCores (kernels/xe_cores.h): a shape whose default grid already puts at least
// one work-group on every core is not the tiny-N case.
struct GemvBf16Tiling {
  unsigned cols;    // COLS_PER_WG: output columns per work-group
  unsigned ksplit;  // KSPLIT: subgroups splitting one tile's K, merged in SLM
};
inline constexpr GemvBf16Tiling gemv_bf16_tiling(unsigned N) {
  return N / kGemvBf16Cols >= kBuiltXeCores ? GemvBf16Tiling{kGemvBf16Cols, 1}
                                             : GemvBf16Tiling{kGemvBf16TinyCols, 16};
}
// Both suffixes are empty at the default tiling, so `{64, 1}` names exactly the
// binaries that existed before this knob did. `_S` is `gemv.cl`'s letter for a
// split-K width and means the same thing here, one level down (in a work-group
// rather than across them).
// `_RG`: the ROWG build - groups of M rows on grid dimension 0, the column work-groups on dimension 1.
inline std::string gemv_bf16_variant(unsigned M, unsigned K, unsigned N, GemvBf16Tiling t, bool rowg = false) {
  return "gemv_bf16_M" + std::to_string(M) + "_K" + std::to_string(K) + "_N" + std::to_string(N) +
         (t.cols == kGemvBf16Cols ? "" : "_C" + std::to_string(t.cols)) +
         (t.ksplit == 1 ? "" : "_S" + std::to_string(t.ksplit)) + (rowg ? "_RG" : "");
}

// the int8 `lm_head` GEMV (src/kernels/gemv_i8w.cl). One tiling, gemv_bf16's
// lm_head one: 64 columns (four 16-lane subgroups) per work-group, no K split, grid
// N / 64. Its binaries exist for the lm_head shape only, at M = 1 (decode, prefill's
// step_head, the MTP draft) and M = 2..4 (the MTP verify lists).
inline constexpr unsigned kGemvI8wCols = 64;
inline std::string gemv_i8w_variant(unsigned M, unsigned K, unsigned N) {
  return "gemv_i8w_M" + std::to_string(M) + "_K" + std::to_string(K) + "_N" + std::to_string(N);
}

// ---- the small-M GEMM (src/kernels/gemm_sm.cl) ------------------------------------
//
// Which kernel a linear at M rows binds is `runtime::gemv_kind(M)` (runtime/gemv_kind.h): `Gemv`
// at M = 1 - today's gemv / gemv_i8w binaries, untouched -, `SmallM` at M >= 2. `SmallM` binds
// gemm_sm / gemm_sm_i8w when the shape has a row in `kSmallMTuning` and gemv / gemv_i8w otherwise
// (the models the small-M tuning does not cover keep their M-row GEMVs; Kolibri has no M >= 2 list). the
// DFlash drafter's int8 linears (block of 8) and its draft heads (7 rows), and Qwen3.8-Flash-Next's own capture
// (its verify lists' M = 2..4) bind gemm_sm too.
// LinearKind and the rule kernels::gemv_kind(M) are in kernels/linear_kind.h (no kernel-directory dependency).

// One row per weight shape: THE source of truth for its gemm_sm variant at every M (
// property R needs the same row block, group order, S and work-group shape at every M >= 2 - the
// table has no M column, so it cannot vary by M). `layout` 0 / 1 int4 (gemv's S and layout, the
// key), 2 int8 (gemv_i8w's: S 1). The knobs are gemm_sm.cl's:
//   wg      the in-work-group split-K (2 column x 8 K-slice sub-groups, SLM reduction). It writes
//           ONE slice (gemm_sm_out_s): where gemv's S is already 1 no consumer changes; gate||up's
//           consumer (prep_silu_mul, SILU_S baked) is bound at its _S1 build instead (capture.cc mlp(),
//           kernels::gemm_sm_silu_variant) - "another S with the consumer variant it needs",
//           taken because a measurement showed it >= 5 % faster at M = 8. No other consumer may change S.
//   magic   the magic-exponent dequant (bit-identical output to the shift form; speed only). Layout 3:
//           the codes as 1 + c / 4 and the offset after the DPAS - another rounding, f32-judged.
//   grf256  the variant's ocloc line carries -cl-intel-256-GRF-per-thread.
//   blk2d   layout 0: the 2D block weight read, copied from gemv's production cell of the shape.
// The choices are measured ("as built"); src/kernels/CMakeLists.txt builds exactly these rows
// (gemm_sm_names_test holds the two together).
// The M a row is built at (`mset`): the CMake block builds exactly these (gemm_sm_built_m).
enum : unsigned char { kSmAll = 0, kSmVerify4 = 1, kSmDraft8 = 2, kSmDraft7 = 3, kSmVerify8 = 4, kSmDraft8W = 5,
                       kSmDraft7W = 6, kSmVerify16 = 7, kSmWide16 = 8, kSmRows16 = 9, kSmVerify8D31 = 10,
                       kSmTpRows = 11, kSmTpWide32 = 12, kSmTpWide16 = 13 };
// an int4 row's gemm_sm_wide shape past 16 rows (src/kernels/gemm_sm_wide.cl; both were measured):
// kWideRc32 - row chunks of 32 a sub-group, a weight prefetch one group ahead, 256 GRF; kWideSwap - one sub-group for
// every row, the prefetch two groups ahead, 128 GRF. The 64-row list: kWideRc32U - kWideRc32 with the K walk unrolled
// by 2 and the scale row by a block read; kWideRc32H - that at 128 GRF with half the A operands held at a time (eight
// threads a vector engine; it loses on the N = 5120 shapes, whose 2,560 sub-groups then run as 1.25 waves).
enum : unsigned char { kWideNone = 0, kWideRc32 = 1, kWideSwap = 2, kWideRc32U = 3, kWideRc32H = 4 };
struct SmallMTuning {
  unsigned K, N, S, layout;
  bool wg, magic, grf256, blk2d;
  // kSmAll: M 2..8 and 16; kSmVerify4: 2..4; kSmDraft8: 8 (the DFlash drafter's block); kSmDraft7: 7 (its draft head);
  // kSmVerify8: 2..8 (a TP card's verify rows with a DFlash drafter). kSmAll also 32 and 64.
  // kSmVerify16: 2..8 and 16 (Qwen3.8-Flash-Next's verify lists, its 8-row DFlash verify lists and its 16-row lookup
  // verify). kSmWide16: 5..8 and 16 (a tp card's 8-row DFlash verify lists and its 16-row lookup verify).
  // kSmDraft8W / kSmDraft7W: the drafter's 8 / 7 and its batched pass of four blocks, 32 / 31.
  // kSmRows16: 2..16 (Inkling's verify rows and its row steps of several requests).
  // kSmVerify8D31: 2..8 and 31 (Inkling's 2-bit candidate head: the verify rows and the batched draft's four heads).
  // kSmTpRows: 2..8, 16 and 32 (a tp card's verify rows and its row steps of 16 and 32 rows across requests).
  // kSmTpWide32: 32 (a tp card's 32-row step alone, kernels::tp_gate_up_s).
  // kSmTpWide16: 16 (a tp card's 16-row lookup verify alone: a model without a drafter's 8-row lists).
  unsigned char mset = kSmAll;
  // from this M on the variant carries 256 GRF (0: never; grf256 already means every M). GRF changes who
  // holds a value, not the value, so it is the one knob that may vary with M (property R).
  unsigned g256_from = 0;
  // the gemm_sm_wide shape at 32 and at 64 rows (kWideNone: gemm_sm, which spills there). Same arguments,
  // output, grid and per-row arithmetic as gemm_sm, so every row is bitwise gemm_sm's at 16 rows (property R).
  unsigned char wide_32 = kWideNone, wide_64 = kWideNone;
  // wg's K-slice sub-groups a work-group (gemm_sm.cl WG_KSL; 8 the default, any other in the name: _wg<n>).
  unsigned char wg_ksl = 8;
};
inline constexpr SmallMTuning kSmallMTuning[] = {
    // Inkling's row-scale int8 projections. Its K=2304 does not divide the
    // eight-way in-work-group split, so these use the unsplit variant.
    {2304, 3072, 1, 2, false, false, false, false, kSmVerify8},
    {2304, 1024, 1, 2, false, false, false, false, kSmVerify8},
    {2304, 384, 1, 2, false, false, false, false, kSmVerify8},
    {2304, 64, 1, 2, false, false, false, false, kSmVerify8},
    {2304, 200064, 1, 2, false, false, false, false, kSmRows16},   // the head (9..16: several requests' rows)
    {3072, 2304, 1, 2, true, false, false, false, kSmRows16},    // o_proj: 36 column groups took 62 us at 2 rows
    {2304, 200064, 1, 3, false, true, false, false, kSmVerify8D31, 31},   // the head's 2-bit candidate pass
                                                                   // (magic: 1 + c / 4 dequant); the batched draft's
                                                                   // 31 rows at 256 GRF (11.6 ms spilling at 128)
    {2304, 100032, 1, 3, false, true, false, false, kSmDraft7W, 31},   // its half rows on a `--parallel tp` card (draft,
                                                                       // and the batched draft's 31)
    {2304, 512, 1, 2, false, false, false, false, kSmVerify8},     // and the exact rescore (the full head's knobs)
    {1536, 2304, 1, 2, true, false, false, false, kSmRows16},    // o_proj on a `--parallel tp` card (its 12 heads)
    // Inkling's DFlash 2 drafter's int8 linears - the block's q||k||v, o, gate||up, down, the conv
    // kernel projections and the selector's at 8 rows (kSmDraft8), the context's fc and k||v at 2..16 (a
    // several-request step's rows; kSmRows16); the
    // in-work-group K split at the probe's best slice count a shape (probe_df2_linears, 8 rows: down 58.0 -> 30.8 us,
    // o 34.3 -> 18.5, the conv / selector projections 19.9 -> 4.1 / 3.2; the K sum in other order, f32-judged)
    {2304, 6144, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {4096, 2304, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 4},
    {2304, 13824, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {6912, 2304, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {2304, 576, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {2304, 256, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {9216, 2304, 1, 2, true, false, false, false, kSmRows16, 0, kWideNone, kWideNone, 16},
    {2304, 2048, 1, 2, true, false, false, false, kSmRows16, 0, kWideNone, kWideNone, 12},
    // the packed int4 g64 drafter (layout 1) at the same sites, each at kernels::dflash::int4_slices' S (the
    // split prep / selector folds); magic dequant (bit-identical to the shift form); also at the batched draft's 32 rows
    // by gemm_sm_wide's row chunk (gemm_sm spills there at 128 GRF: the pass's 15 linears 7.0 ms against ~0.5 at 8 rows)
    {2304, 6144, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {4096, 2304, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {2304, 13824, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {6912, 2304, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {2304, 576, 12, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {2304, 256, 12, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {9216, 2304, 8, 1, false, true, false, false, kSmRows16},
    {2304, 2048, 4, 1, false, true, false, false, kSmRows16},
    // Qwen3.8-Flash-Next's DFlash 2 drafter, the packed int4 g64 form (layout 1) at its block's 8 rows - q||k||v, o,
    // gate||up, down, the conv kernel projections, the selector's, fc over the five taps and the context's k||v - each
    // the in-work-group split-K writing one slice (df_prep / df_select then read plain rows: no FOLD build at these
    // shapes), magic dequant; the target head's 2-bit candidate pass at the 7 draft rows
    {2560, 6144, 1, 1, true, true, false, false, kSmDraft8},
    {4096, 2560, 1, 1, true, true, false, false, kSmDraft8},
    {2560, 15360, 1, 1, true, true, false, false, kSmDraft8},
    {7680, 2560, 1, 1, true, true, false, false, kSmDraft8},
    {2560, 640, 1, 1, true, true, false, false, kSmDraft8},
    {2560, 256, 1, 1, true, true, false, false, kSmDraft8},
    {12800, 2560, 1, 1, true, true, false, false, kSmDraft8},
    {2560, 2048, 1, 1, true, true, false, false, kSmDraft8},
    {2560, 248320, 1, 3, false, true, false, false, kSmDraft7},
    // Qwen4-35B-A3B's DFlash 2 drafter loaded as int8 (its bf16 release quantised at load) at its block's 8 rows -
    // q||k||v, o, gate||up, down, fc over the five taps and the selector's; the in-work-group split-K, as z-lab's
    // drafter's int8 rows (its conv kernel projections and the context's k||v are 2048 x 512: Ornith's rescore row below)
    {2048, 2560, 1, 2, true, false, false, false, kSmDraft8},
    {2048, 2048, 1, 2, true, false, false, false, kSmDraft8},
    {2048, 12288, 1, 2, true, false, false, false, kSmDraft8},
    {6144, 2048, 1, 2, true, false, false, false, kSmDraft8},
    {10240, 2048, 1, 2, true, false, false, false, kSmDraft8},
    {2048, 256, 1, 2, true, false, false, false, kSmDraft8},
    // Qwen3.8
    // (g256_from 32: at 32 rows gemm_sm spills at 128 GRF - qkv||z 1285 us against 99 at 256; the int4
    // rows take gemm_sm_wide at 32 and 64 rows instead: the per-shape best of arms, a
    // token's int4 linears 29.85 ms at 32 rows and 44.13 ms at 64; the arms at 64 rows)
    {5120, 16384, 1, 1, false, true, false, false, kSmAll, 0, kWideRc32, kWideRc32H},  // qkv||z      48 layers
    {6144, 5120, 4, 0, false, true, false, true, kSmAll, 0, kWideSwap, kWideRc32U},    // out_proj, o_proj
    {5120, 14336, 2, 0, false, true, false, true, kSmAll, 0, kWideRc32, kWideRc32H},   // q||k||v
    {5120, 34816, 8, 0, true, true, false, true, kSmAll, 0, kWideRc32, kWideRc32H},    // gate||up (2x8 work-group: one
                                                                                   // slice, SiLU at S 1; the 2D read)
    {17408, 5120, 4, 0, false, true, false, true, kSmAll, 0, kWideRc32, kWideRc32U},   // down
    {5120, 248320, 1, 2, true, false, false, false, kSmAll, 32},  // the int8 lm_head (gemm_sm_i8w at 32 and 64 too)
    // Ornith 1.5 35B-A3B's dense projections (added with the small-M tuning, 2026-11-01) at its verify
    // lists' M = 2..4 and its sequence slots' row lists' 5..8 - gemv's PROVISIONAL S / layout, magic
    // dequant, no lever swept; the routed experts (moe.cl) and the bf16 router stay as they are. Also at the wide lookup verify lists' 16 / 32 / 64 rows - at 32 / 64 the int4 rows take gemm_sm_wide with the
    // arms of Qwen3.8's row of the same form, the head 256 GRF from 32 rows (PROVISIONAL, not swept at Ornith's shapes)
    {2048, 12288, 1, 1, false, true, false, false, kSmAll, 0, kWideRc32, kWideRc32H},   // qkv||z
    {4096, 2048, 4, 0, false, true, false, false, kSmAll, 0, kWideSwap, kWideRc32U},    // out_proj, o_proj
    {2048, 9216, 2, 0, false, true, false, false, kSmAll, 0, kWideRc32, kWideRc32H},    // q||k||v
    {2048, 128, 1, 1, false, true, false, false, kSmAll, 0, kWideRc32, kWideRc32H},     // a||b (the int4
                                                                                                // checkpoint's)
    {2048, 248320, 1, 2, false, false, false, false, kSmAll, 32},                       // the int8 lm_head
    {2048, 248320, 1, 3, false, false, false, false, kSmVerify8},   // the head's 2-bit candidate pass
    {2048, 512, 1, 2, false, false, false, false, kSmVerify8},      // and the exact rescore (the full head's knobs)
    // z-lab/Qwen3.8-27B-DFlash2's int8 linears at its block's M = 8 (the draft and projection lists,
    // runtime/dflash/dflash_capture.cc) (the full head is Qwen3.8's row above, built at 7). All in-work-group split-K: the int8 form has no grid split-K, and without it a column's
    // K walk is one sub-group's (K up to 25600) - the int8-head measurement chose wg too.
    {5120, 6144, 1, 2, true, false, false, false, kSmDraft8},        // q||k||v
    {4096, 5120, 1, 2, true, false, false, false, kSmDraft8},        // o_proj
    {5120, 34816, 1, 2, true, false, false, false, kSmDraft8},       // gate||up
    {17408, 5120, 1, 2, true, false, false, false, kSmDraft8},       // down
    {25600, 5120, 1, 2, true, false, false, false, kSmDraft8},       // fc (5 taps)
    {5120, 2048, 1, 2, true, false, false, false, kSmDraft8},        // the context's k||v (the projection list)
    {5120, 1280, 1, 2, true, false, false, false, kSmDraft8},        // the conv kernel projections (DFlash 2)
    {5120, 256, 1, 2, true, false, false, false, kSmDraft8},         // the selector's projection (DFlash 2)
    // the RTN int4 g64 drafter, layout 1 and one output slice. Only the block's M 8; other lists keep
    // their existing rows. Groups stay ascending as in gemv; magic dequant is exact. Device cost gates still apply.
    {5120, 6144, 1, 1, false, true, false, false, kSmDraft8},
    {4096, 5120, 1, 1, false, true, false, false, kSmDraft8},
    {5120, 34816, 1, 1, false, true, false, false, kSmDraft8},
    {17408, 5120, 1, 1, false, true, false, false, kSmDraft8},
    {25600, 5120, 1, 1, false, true, false, false, kSmDraft8},
    {5120, 2048, 1, 1, false, true, false, false, kSmDraft8},
    {5120, 1280, 1, 1, false, true, false, false, kSmDraft8},
    {5120, 256, 1, 1, false, true, false, false, kSmDraft8},
    // grid split-K; the DF consumers fold the partials without another launch. Also at
    // the batched pass's 32 rows (four blocks), by gemm_sm_wide's row-chunk shape - every row gemm_sm's (property R).
    {5120, 6144, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {4096, 5120, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {5120, 34816, 8, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {17408, 5120, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {25600, 5120, 8, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {5120, 2048, 8, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {5120, 1280, 16, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {5120, 256, 16, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    // full int4 candidate head, followed by exact int8-row reranking.
    {5120, 248320, 1, 1, false, true, false, false, kSmDraft7},
    // the 2-bit candidate head (gated at the verify lists' 2..8); and
    // the batched pass's 31 head rows, 256 GRF
    {5120, 248320, 1, 3, false, true, false, false, kSmDraft7W, 31},   // magic
    {5120, 512, 1, 2, true, false, false, false, kSmVerify8},      // the exact rescore of the main head's
                                                                   // candidates (gated builds; the full head's knobs)
    // Qwen3.8-Flash-Next's dense int4 projections (GPTQ layout 0, model::qwen4exp's S) and its int8 head at
    // its verify lists' M = 2..4, 5..8 (the 8-row lists) and 16 (runtime/qwen4exp/qwen4exp_capture.cc) - magic dequant (bit-identical to the shift
    // form), no lever swept; the head the in-work-group form (the int8-head choice). Its bf16 linears (a||b, the
    // indexer, the router, the HC and the MTP head's) stay gemv_bf16.
    {2560, 16384, 1, 0, false, true, false, false, kSmVerify16},     // GDN qkv||z
    {2560, 13312, 2, 0, false, true, false, false, kSmVerify16},     // QSA q||gate||k||v
    {6144, 2560, 8, 0, false, true, false, false, kSmVerify16},      // GDN out_proj, QSA o_proj (S8)
    // the qwen4_exp shape sets' (kernels::qwen4exp::kShapeSets) int4 linears that no other model's row covers, at
    // Flash-Next's lists' M and its knobs: q4d's qkv||z and out_proj / o_proj (Qwen3.8-27B's rows are layout 1 / S4),
    // q4m's (Ornith's: layout 1 / S4); their q||gate||k||v, dense MLP and heads are Qwen3.8-27B's and Ornith's rows
    {5120, 16384, 1, 0, false, true, false, false, kSmVerify16},     // q4d GDN qkv||z
    {6144, 5120, 8, 0, false, true, false, false, kSmVerify16},      // q4d GDN out_proj, QSA o_proj (S8)
    {2048, 12288, 1, 0, false, true, false, false, kSmVerify16},     // q4m GDN qkv||z
    {4096, 2048, 8, 0, false, true, false, false, kSmVerify16},      // q4m GDN out_proj, QSA o_proj (S8)
    {2560, 248320, 1, 2, true, false, false, false, kSmVerify16},    // the int8 lm_head
    // its tp card's halves in the 16-row list alone (the card's narrow verify rows stay gemv): the one-card rows' knobs
    {2560, 8192, 1, 0, false, true, false, false, kSmWide16},        // GDN qkv||z, the card's heads
    {2560, 6656, 2, 0, false, true, false, false, kSmWide16},        // QSA q||gate||k||v, the card's heads
    {3072, 2560, 4, 0, true, true, false, false, kSmWide16},         // GDN out_proj, QSA o_proj (bound as its _tp build)
    // q4m's card (Qwen4-35B-A3B under tp), its 16-row list (no 8-row lists: no drafter); the same knobs
    {2048, 6144, 1, 0, false, true, false, false, kSmTpWide16},      // q4m GDN qkv||z, the card's heads
    {2048, 4608, 2, 0, false, true, false, false, kSmTpWide16},      // q4m QSA q||gate||k||v, the card's heads
    {2048, 2048, 4, 0, true, true, false, false, kSmTpWide16},       // q4m GDN out_proj, QSA o_proj (its _tp build)
    // a tensor-parallel card's shapes (model::tp_card_desc, the folded crossing) at its verify lists'
    // M = 2..4 - each the one-card row's knobs for the per-card cell (gemv's S / layout, magic dequant, the 2D read
    // where the one-card cell has it); gate||up at gemv's grid S 8 (its SiLU the S 8 build), the int8 head's
    // vocabulary half in the in-work-group form, as the one-card head's. Built at M = 2..8 (kSmVerify8) -
    // a DFlash drafter's verify rows; M = 2..4 are the same binaries as before.
    // Also at the row steps' 16 and 32 rows (kSmTpRows): the int4 rows by gemm_sm_wide at 32 (the arm of the one-card
    // row of the same form, not swept at the card's shapes), the head 256 GRF from 32 rows.
    {5120, 8192, 1, 1, true, true, false, false, kSmTpRows, 0, kWideRc32},   // qkv||z, a card's heads (the 2x8
                                                                     // work-group, 4,096 sub-groups for gemv's 512)
    {5120, 7168, 2, 0, false, true, false, true, kSmTpRows, 0, kWideRc32},   // q||k||v
    {5120, 17408, 8, 0, false, true, false, false, kSmTpRows, 0, kWideRc32},   // gate||up, the card's half
    // its 32-row step's gate||up in the 2x8 work-group (one slice, the SiLU's _S1 build): the grid S 8's slices were
    // 8 x 32 x 17408 fp32 a layer, written and read again (the 32-row SiLU 1.72 ms a step against 0.57 at 16 rows)
    {5120, 17408, 1, 0, true, true, false, false, kSmTpWide32, 0, kWideRc32},
    {3072, 5120, 4, 0, false, true, false, true, kSmTpRows, 0, kWideSwap},   // out_proj, o_proj: the card's K rows
    {8704, 5120, 4, 0, false, true, false, true, kSmTpRows, 0, kWideRc32},   // down
    {5120, 124160, 1, 2, true, false, false, false, kSmTpRows, 32},  // the int8 head's vocabulary half
    // the DFlash drafter's half on a TP card (kernels::dflash::kQwen38Tp) at its block's M = 8 - each the
    // one-card drafter row's knobs at the half shape (int8: the in-work-group form; int4 g64 layout 1: the grid
    // split-K the split prep folds); the candidate heads' vocabulary half at its 7 draft rows.
    {5120, 3072, 1, 2, true, false, false, false, kSmDraft8},        // q||k||v (16 q / 4 kv heads)
    {2048, 5120, 1, 2, true, false, false, false, kSmDraft8},        // o (its K rows)
    {5120, 17408, 1, 2, true, false, false, false, kSmDraft8},       // gate||up (the MLP's half)
    {8704, 5120, 1, 2, true, false, false, false, kSmDraft8},        // down (its K rows)
    {5120, 1024, 1, 2, true, false, false, false, kSmDraft8},        // the context's k||v (4 kv heads)
    // the int4 rows also at the batched pass's 32 rows (four blocks under tp), by gemm_sm_wide's row chunk, and the 2-bit
    // candidate head's half at its 31 rows at 256 GRF - the one-card batched pass's forms at the half's shapes.
    {5120, 3072, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {2048, 5120, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {5120, 17408, 8, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {8704, 5120, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {5120, 1024, 8, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {5120, 124160, 1, 1, false, true, false, false, kSmDraft7},      // the int4 candidate head's half
    {5120, 124160, 1, 3, false, true, false, false, kSmDraft7W, 31},   // the 2-bit candidate head's half
};
// The row of a shape, or null (that shape keeps gemv / gemv_i8w at every M). int8: layout 2, S 1.
inline constexpr const SmallMTuning* small_m_tuning(unsigned K, unsigned N, unsigned S, unsigned layout) {
  for (const SmallMTuning& t : kSmallMTuning)
    if (t.K == K && t.N == N && t.S == S && t.layout == layout) return &t;
  return nullptr;
}
// The output's split-K slices (what the consumer folds): gemv's S, or 1 under wg.
inline constexpr unsigned gemm_sm_out_s(const SmallMTuning& t) { return t.wg ? 1 : t.S; }
// Work-group size and grid (N / cols, S): grid split-K 4 x 16 columns, wg 2 x 16 columns x wg_ksl (8) slices.
inline constexpr unsigned gemm_sm_wg_size(const SmallMTuning& t) { return t.wg ? 32u * t.wg_ksl : 64; }
inline constexpr unsigned gemm_sm_cols(const SmallMTuning& t) { return t.wg ? 32 : 64; }
inline constexpr unsigned gemm_sm_grid_y(const SmallMTuning& t) { return t.wg ? 1 : t.S; }
inline constexpr bool small_m_table_ok() {
  for (const SmallMTuning& t : kSmallMTuning) {
    // wg writes one slice: only where gemv's S is 1, Qwen3.8's gate||up (the SiLU has an _S1 build) or a
    // tp card's 16-row out_proj / o_proj (Flash-Next's, q4m's: its crossing sums the one slice)
    if (t.wg && t.S != 1 && !(t.layout == 0 && t.K == 5120 && t.N == 2 * 17408) &&
        !(t.layout == 0 && (t.mset == kSmWide16 || t.mset == kSmTpWide16)))
      return false;
    if (t.layout == 2 && (t.S != 1 || t.magic || t.blk2d)) return false;
    if (t.blk2d && t.layout != 0) return false;
    if (t.K % 64 != 0 || (t.K / 64) % t.S != 0 || (t.wg && (t.K / 64) % t.wg_ksl != 0)) return false;
    if (t.wg_ksl != 8 && (!t.wg || t.wg_ksl == 0 || 32u * t.wg_ksl > 1024)) return false;
    if (t.N % gemm_sm_cols(t) != 0) return false;
    if ((t.wide_32 || t.wide_64) && t.layout > 1) return false;   // gemm_sm_wide is int4 layouts 0 / 1
  }
  return true;
}
static_assert(small_m_table_ok(), "kSmallMTuning: a row breaks gemm_sm.cl's #error guards or changes a consumer's S");
// gemm_sm_M<M>_K<K>_N<N>_S<S>_L<L>[_wg][_mg][_g256][_b2d] (int4; S the OUTPUT's slices, the binary's S define) /
// gemm_sm_i8w_M<M>_K<K>_N<N>[_wg[<ksl>]] (int8): every knob is in the name, so a table row CMake does not build is a
// missing file at capture.
// gemm_sm_wide_M<M>_K<K>_N<N>_S<S>_L<L>[_wg][_mg][_b2d]_rc32_pf1_g256 | _sw_pf2 | _rc32_u2_sb_pf1_g256 |
// _rc32_ah_u2_sb_pf1 where a row binds the wide form at M.
inline constexpr unsigned char gemm_sm_wide_arm(unsigned M, const SmallMTuning& t) {
  return M == 64 ? t.wide_64 : M == 32 ? t.wide_32 : (unsigned char)kWideNone;
}
inline std::string gemm_sm_variant(unsigned M, const SmallMTuning& t) {
  const std::string mk = "_M" + std::to_string(M) + "_K" + std::to_string(t.K) + "_N" + std::to_string(t.N);
  if (const unsigned char a = gemm_sm_wide_arm(M, t))
    return "gemm_sm_wide" + mk + "_S" + std::to_string(gemm_sm_out_s(t)) + "_L" + std::to_string(t.layout) +
           (t.wg ? "_wg" : "") + (t.magic ? "_mg" : "") + (t.blk2d ? "_b2d" : "") +
           (a == kWideRc32    ? "_rc32_pf1_g256"
            : a == kWideRc32U ? "_rc32_u2_sb_pf1_g256"
            : a == kWideRc32H ? "_rc32_ah_u2_sb_pf1"
                              : "_sw_pf2");
  const std::string knobs = std::string(t.wg ? "_wg" : "") + (t.wg && t.wg_ksl != 8 ? std::to_string(t.wg_ksl) : "") +
                            (t.magic ? "_mg" : "") + (t.grf256 || (t.g256_from && M >= t.g256_from) ? "_g256" : "") +
                            (t.blk2d ? "_b2d" : "");
  if (t.layout == 2) return "gemm_sm_i8w" + mk + knobs;
  return "gemm_sm" + mk + "_S" + std::to_string(gemm_sm_out_s(t)) + "_L" + std::to_string(t.layout) + knobs;
}
// The M each row is built at (src/kernels/CMakeLists.txt's block; gemm_sm_names_test holds the two
// together): 2..8 and 16 for Qwen3.8's linears and head; Ornith's at 2..8 (its verify lists, its slots' row lists),
// Flash-Next's at its verify lists' 2..8 and 16; the DFlash drafter's linears at its block's 8 and its draft heads at 7
inline std::vector<unsigned> gemm_sm_built_m(const SmallMTuning& t) {
  switch (t.mset) {
    case kSmVerify4: return {2, 3, 4};
    case kSmVerify16: return {2, 3, 4, 5, 6, 7, 8, 16};
    case kSmWide16: return {5, 6, 7, 8, 16};
    case kSmVerify8: return {2, 3, 4, 5, 6, 7, 8};
    case kSmRows16: return {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    case kSmDraft8: return {8};
    case kSmDraft7: return {7};
    case kSmDraft8W: return {8, 32};
    case kSmDraft7W: return {7, 31};
    case kSmVerify8D31: return {2, 3, 4, 5, 6, 7, 8, 31};
    case kSmTpRows: return {2, 3, 4, 5, 6, 7, 8, 16, 32};
    case kSmTpWide32: return {32};
    case kSmTpWide16: return {16};
    default: return {2, 3, 4, 5, 6, 7, 8, 16, 32, 64};   // 32 / 64: deep verify lists
  }
}
// a build with head_gate.h's extra argument - gate 1 the full head, 2 the candidate pass's kernels.
inline std::string gated_variant(const std::string& v, unsigned gate) { return v + "_gate" + std::to_string(gate); }
inline std::string head_cand_variant(unsigned K) { return "head_cand_K" + std::to_string(K) + "_C64_NC512"; }
inline constexpr unsigned kHeadCandC = 64, kHeadCandNc = 512;   // head_cand.cl's C and NC: 8 rows x 64
inline constexpr const char* gemm_sm_entry(const SmallMTuning& t) { return t.layout == 2 ? "gemm_sm_i8w" : "gemm_sm"; }
// The entry and work-group size of the variant at M rows: gemm_sm's, or gemm_sm_wide's (the row-chunk shape's work-group
// holds M / 32 chunks of gemm_sm's); the grid is gemm_sm's at every M (gemm_sm_cols, gemm_sm_grid_y).
inline constexpr const char* gemm_sm_entry(unsigned M, const SmallMTuning& t) {
  return gemm_sm_wide_arm(M, t) ? "gemm_sm_wide" : gemm_sm_entry(t);
}
inline constexpr unsigned gemm_sm_wg_size(unsigned M, const SmallMTuning& t) {
  const unsigned char a = gemm_sm_wide_arm(M, t);
  return gemm_sm_wg_size(t) * (a == kWideRc32 || a == kWideRc32U || a == kWideRc32H ? M / 32 : 1);
}
// The int4 / int8 linear a capture binds at M rows of kind `k` - the one naming rule the captures and
// the names tests share.
inline std::string int4_linear_variant(LinearKind k, unsigned M, unsigned K, unsigned N, unsigned S, unsigned L) {
  const SmallMTuning* t = k == LinearKind::SmallM ? small_m_tuning(K, N, S, L) : nullptr;
  return t ? gemm_sm_variant(M, *t) : gemv_variant(M, K, N, S, L);
}
inline std::string int8_linear_variant(LinearKind k, unsigned M, unsigned K, unsigned N) {
  const SmallMTuning* t = k == LinearKind::SmallM ? small_m_tuning(K, N, 1, 2) : nullptr;
  return t ? gemm_sm_variant(M, *t) : gemv_i8w_variant(M, K, N);
}

// The between-GEMV kernels (src/kernels/prep.cl). Only `prep_res_norm` varies
// in shape: `prep_silu_mul` and `prep_gated_head` have the model's dimensions
// (17408 / gate||up S=4, 48x128 / qkv||z S=1) baked into the source, so `M` is
// their whole variant space.
inline std::string prep_res_norm_variant(unsigned M, unsigned K, unsigned S_PREV) {
  return "prep_res_norm_M" + std::to_string(M) + "_K" + std::to_string(K) + "_SP" +
         std::to_string(S_PREV);
}
// **The two-stage split of `prep_res_norm`**. The runtime
// binds this pair at every one of the 129 sites; `prep_res_norm_variant` above
// still names the single-work-group kernel, which stays compiled and stays run
// by tests/kernels/prep_test.cc as the pair's reference.
//
// `G` is stage A's work-group count and therefore the number of fp32 partial
// sums-of-squares it writes; stage B's `G` is how many it folds, and the two
// MUST be the same number - the grid `runtime::DecodeBuffers::kNormGroups`
// launches, and the size `norm_sumsq` is allocated at. It is in both names for
// that reason: pairing mismatched grids names a binary that does not exist and
// throws at capture rather than reducing the wrong number of slices.
//
// `W` is stage B's own work-group count. W = G spreads the rescale pass over
// the same grid the fold uses; W = 1 is the plan's literal single-work-group
// finish and is compiled as the measurement control (src/kernels/CMakeLists.txt).
inline std::string prep_res_fold_variant(unsigned M, unsigned K, unsigned S_PREV, unsigned G) {
  return "prep_res_fold_M" + std::to_string(M) + "_K" + std::to_string(K) + "_SP" +
         std::to_string(S_PREV) + "_G" + std::to_string(G);
}
inline std::string prep_norm_finish_variant(unsigned M, unsigned K, unsigned G, unsigned W) {
  return "prep_norm_finish_M" + std::to_string(M) + "_K" + std::to_string(K) + "_G" +
         std::to_string(G) + "_W" + std::to_string(W);
}
// the MLP intermediate size is baked into prep_silu_mul (prep.cl's
// SILU_N). Qwen3.8's 17408 keeps the historical name and command line; any other
// width is a separate binary named `_I<intermediate>` (model::ModelDesc::
// intermediate_suffix() - the same rule), built with -DINTERMEDIATE=<I>.
inline std::string intermediate_suffix(unsigned I) {
  return I == 17408 ? std::string() : "_I" + std::to_string(I);
}
inline std::string prep_silu_mul_variant(unsigned M, unsigned I) {
  return "prep_silu_mul_M" + std::to_string(M) + intermediate_suffix(I);
}
// the kernels below that bake a MODEL shape their other parameters do
// not name take it as trailing arguments - hidden for embed_gather, the GDN heads
// for prep_gated_head / gdn_step*, the FA heads for the attention kernels - and
// append kernels/shape_suffix.h's suffix: empty at Qwen3.8's shapes, so no
// existing binary is renamed. The defaults are those
// reference shapes, for the kernel tests that bind Qwen3.8's binaries; the
// runtime always passes the model descriptor's.
inline std::string prep_gated_head_variant(unsigned M, unsigned gdn_k = kRefGdnKHeads,
                                           unsigned gdn_v = kRefGdnVHeads) {
  return "prep_gated_head_M" + std::to_string(M) + gdn_suffix(gdn_k, gdn_v);
}

// The GDN decode step (src/kernels/gdn_step.cl). Grid (48 heads, 4 state-column
// chunks), work-group 256; `M` is its whole variant space, every other
// dimension being the model's and baked into the source.
inline std::string gdn_step_variant(unsigned M, unsigned gdn_k = kRefGdnKHeads,
                                    unsigned gdn_v = kRefGdnVHeads) {
  return "gdn_step_M" + std::to_string(M) + gdn_suffix(gdn_k, gdn_v);
}

// The decode-attention trio (src/kernels/attn.cl), the 16 full-attention
// layers. `attn_prep` runs a grid of (28, M) - 24 q-heads then 4 kv-heads - and
// indexes the KV caches by absolute position, so `M` is its whole variant
// space. `attn_decode` (grid (4 kv-heads, max_len/BLOCK blocks)) and
// `attn_reduce` (grid (24, M)) additionally bake `MAXLEN` **and** `BLOCK`,
// because `attn_part` is strided `[24][MAXLEN/BLOCK][M][258]` and the stride
// has to be a compile-time constant; the grid itself is set at capture from
// `buffers.max_len`, which must therefore equal the `MAXLEN` of the variant
// bound to it.
//
// `BLOCK` is in the name - `attn_decode_M1_L16384_B64` - for the reason
// `prep_res_fold`'s `G` is: it is the ONE number the host and the device must
// agree on that neither can check against the other. The host's copy is
// `runtime::DecodeBuffers::kAttnBlock`, and it sizes `attn_part` and sets the
// grid; the device's is `-DATTN_BLOCK` in src/kernels/CMakeLists.txt. Putting
// it in the name turns a disagreement into "no such binary" at capture instead
// of a buffer strided one way and written another. The block cut from 256 to 64 moved
// it from 256 to 64 and is why it is a parameter at all.
inline std::string attn_prep_variant(unsigned M, unsigned q = kRefFaQHeads,
                                     unsigned kv = kRefFaKvHeads) {
  return "attn_prep_M" + std::to_string(M) + fa_suffix(q, kv);
}
inline std::string attn_decode_variant(unsigned M, unsigned MAXLEN, unsigned BLOCK,
                                       unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attn_decode_M" + std::to_string(M) + "_L" + std::to_string(MAXLEN) + "_B" +
         std::to_string(BLOCK) + fa_suffix(q, kv);
}
inline std::string attn_reduce_variant(unsigned M, unsigned MAXLEN, unsigned BLOCK,
                                       unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attn_reduce_M" + std::to_string(M) + "_L" + std::to_string(MAXLEN) + "_B" +
         std::to_string(BLOCK) + fa_suffix(q, kv);
}

// decode attention v2 (src/kernels/attn_v2.cl) - `attn_decode_v2`
// and `attn_reduce_v2` in ONE binary per M. No MAXLEN: the grid is (4, T) and
// `attn_part` is strided [24][T][M][258] whatever max_len is. `T` (work-groups per kv
// head, the stride target) is in the name for the reason `B` is above: the host's copy
// is `runtime::DecodeScratch::kAttnV2Blocks`, the device's `-DTGT`.
inline std::string attn_v2_variant(unsigned M, unsigned T, unsigned q = kRefFaQHeads,
                                   unsigned kv = kRefFaKvHeads) {
  return "attn_v2_M" + std::to_string(M) + "_T" + std::to_string(T) + fa_suffix(q, kv);
}

// the MTP lists' variants (src/kernels/CMakeLists.txt, B70_MTP).
// `_Z`: prep_res_fold with ZERO_RESID (the residual starts at the fold's partials);
// `_X<stride>`: prep_norm_finish writing rows at that pitch; `_S1`: the kernel's baked
// split-K of its producer is 1 (the MTP head's bf16 linears write [M][N] directly).
inline std::string prep_res_fold_zero_variant(unsigned M, unsigned K, unsigned G) {
  return prep_res_fold_variant(M, K, 1, G) + "_Z";
}
inline std::string prep_norm_finish_strided_variant(unsigned M, unsigned K, unsigned G,
                                                    unsigned W, unsigned X) {
  return prep_norm_finish_variant(M, K, G, W) + "_X" + std::to_string(X);
}
// `_P2` (PRE_FC_PAIR) - the head's two pre-fc norms, one fold over both sources (grid 2G) and one finish
// writing both halves of the [M][2K] row (grid 2W).
inline std::string prep_res_fold_pair_variant(unsigned M, unsigned K, unsigned G) {
  return prep_res_fold_variant(M, K, 0, G) + "_P2";
}
inline std::string prep_norm_finish_pair_variant(unsigned M, unsigned K, unsigned G, unsigned W) {
  return prep_norm_finish_strided_variant(M, K, G, W, 2 * K) + "_P2";
}
// The MTP head's bf16 gate||up (SILU_S = 1), at the head's own intermediate (17408 on
// Qwen3.8).
inline std::string prep_silu_mul_s1_variant(unsigned M, unsigned I) {
  return prep_silu_mul_variant(M, I) + "_S1";
}
// the SiLU a decode list binds after gate||up, by the slices gate||up wrote - gemv's S (SILU_S baked,
// the plain build) or 1 (gemm_sm's 2x8 work-group, the _S1 build; built at M 2..8 for I 17408).
inline std::string gemm_sm_silu_variant(unsigned M, unsigned I, unsigned gate_up_s, unsigned gemv_s) {
  return gate_up_s == gemv_s ? prep_silu_mul_variant(M, I) : prep_silu_mul_s1_variant(M, I);
}
inline std::string attn_prep_s1_variant(unsigned M, unsigned q = kRefFaQHeads,
                                        unsigned kv = kRefFaKvHeads) {
  return attn_prep_variant(M, q, kv) + "_S1";
}

// `--kv-cache int8`, src/kernels/kv8.cl: the int8 KV cache's writer and
// decode reader, each the `_KV8` twin of the bf16 binary it replaces - same grid, two
// more arguments (the K and V scales). Additive: no existing binary's name or command
// line moves, and a bf16 engine binds none of these.
inline std::string attn_prep_kv8_variant(unsigned M, unsigned q = kRefFaQHeads,
                                         unsigned kv = kRefFaKvHeads) {
  return attn_prep_variant(M, q, kv) + "_KV8";
}
inline std::string attn_prep_s1_kv8_variant(unsigned M, unsigned q = kRefFaQHeads,
                                            unsigned kv = kRefFaKvHeads) {
  return attn_prep_s1_variant(M, q, kv) + "_KV8";
}
inline std::string attn_v2_kv8_variant(unsigned M, unsigned T, unsigned q = kRefFaQHeads,
                                       unsigned kv = kRefFaKvHeads) {
  return attn_v2_variant(M, T, q, kv) + "_KV8";
}
// src/kernels/attn_verify_dpas.cl: the verify attention on DPAS - entry
// `attn_verify_dpas` (`attn_verify_dpas_kv8` in the `_KV8` binary) - writing v2's partials, so
// the reduce stays attn_v2_variant(M, T)'s (or attn_v2_kv8_variant's) attn_reduce_v2[_kv8].
// Built at Qwen3.8's heads only (fa_suffix is empty there); M = 2..8 bf16 and int8.
inline std::string attn_verify_dpas_variant(unsigned M, unsigned T, bool kv8, unsigned q = kRefFaQHeads,
                                            unsigned kv = kRefFaKvHeads) {
  return "attn_verify_dpas_M" + std::to_string(M) + "_T" + std::to_string(T) + fa_suffix(q, kv) +
         (kv8 ? "_KV8" : "");
}
// The rows of one work-group's chunk where a list's DPAS attention runs in row chunks (attn_verify_dpas.cl, RCHUNK):
// 16 at groups of 6 heads (Qwen3.8's deep lists), 8 at Ornith's groups of 8 (every wide list, 16 rows too).
inline constexpr unsigned attn_verify_chunk_rows(unsigned q, unsigned kv) { return q == 16 && kv == 2 ? 8 : 16; }
// SPEC_SLOT_STRIDE (one slot of MtpBuffers::gdn_spec, gdn_layers x 48 x 128 x 128
// floats) is baked, so a model with another GDN layer count is another binary:
// Qwen3.8's 48 keeps the historical name, any other count is `_G<gdn_layers>`; the
// v-head count (in the stride too) and the k-heads follow as the GDN suffix.
// `slots` is the kernel's N_SLOTS (the ring of states row m writes into, (live + m) %
// slots): 4 keeps every historical name; verify probe at M = 5..8
// binds the 8-slot build, `_N8` (runtime::MtpBuffers::slots).
// verify-cost-m8: gdn_step.cl's DEFERRED build at M rows (M = 1..8), Qwen3.8's 48 GDN layers and heads only - the
// pending rows' parity stride is baked: kGdnPendParityBytes = 48 layers x kGdnPendLayerBytes.
// Ornith's (30 layers, 16 / 32 heads, M = 1..4) too, `_G30_GK16V32` - one layer's rows at its heads
// (gdn_pend_layer_bytes), its parity stride baked as Ornith's PEND_PAR.
inline constexpr size_t gdn_pend_layer_bytes(unsigned gdn_k, unsigned gdn_v) {
  return size_t{64} * (gdn_k + gdn_v) * 128 * 2 + size_t{64} * gdn_v * 2 * 4;   // PR = 64 rows
}
inline constexpr size_t gdn_pend_parity_bytes(unsigned gdn_layers, unsigned gdn_k, unsigned gdn_v) {
  return gdn_layers * gdn_pend_layer_bytes(gdn_k, gdn_v);
}
inline constexpr size_t kGdnPendLayerBytes = gdn_pend_layer_bytes(16, 48);
inline constexpr size_t kGdnPendParityBytes = gdn_pend_parity_bytes(48, 16, 48);
static_assert(kGdnPendParityBytes == 51511296, "src/kernels/CMakeLists.txt's PEND_PAR");
static_assert(gdn_pend_parity_bytes(30, 16, 32) == 24084480, "src/kernels/CMakeLists.txt's Ornith PEND_PAR");
static_assert(gdn_pend_parity_bytes(48, 8, 24) == 25755648, "src/kernels/CMakeLists.txt's tp card PEND_PAR");
// The shapes a DEFERRED build exists for: Qwen3.8's, a Qwen3.8 tp card's (the row steps' wide build and the flush) and
// Ornith's.
inline constexpr bool gdn_defer_built(unsigned gdn_layers, unsigned gdn_k, unsigned gdn_v) {
  return (gdn_layers == 48 && gdn_k == 16 && gdn_v == 48) || (gdn_layers == 48 && gdn_k == 8 && gdn_v == 24) ||
         (gdn_layers == 30 && gdn_k == 16 && gdn_v == 32);
}
inline std::string gdn_step_defer_variant(unsigned M, unsigned gdn_layers = 48, unsigned gdn_k = kRefGdnKHeads,
                                          unsigned gdn_v = kRefGdnVHeads) {
  return "gdn_step_defer_M" + std::to_string(M) + (gdn_layers == 48 ? std::string() : "_G" + std::to_string(gdn_layers)) +
         gdn_suffix(gdn_k, gdn_v);
}
// a link of the 32- / 64-row lists' chain (gdn_step.cl, ROW0) and its scratch: the conv rows 16.. of a list,
// [48 GDN layers][48 rows][10240] bf16; the ring copy (gdn_ring_commit.cl) moves the committed ones into the ring.
// Ornith's links are its 16-row DEFERRED build's name with `_R<row0>`, its conv scratch at its 8192 channels
// and its ring copy `gdn_ring_commit_C8192` (CONV_ROWS); Qwen3.8's names are unchanged.
inline std::string gdn_step_chain_variant(unsigned row0, unsigned gdn_layers = 48, unsigned gdn_k = kRefGdnKHeads,
                                          unsigned gdn_v = kRefGdnVHeads) {
  return gdn_step_defer_variant(16, gdn_layers, gdn_k, gdn_v) + "_R" + std::to_string(row0);
}
inline constexpr size_t kGdnConvXRows = 48;
inline constexpr size_t gdn_conv_x_layer_bytes(unsigned conv_rows) { return kGdnConvXRows * conv_rows * 2; }
inline constexpr size_t kGdnConvXLayerBytes = gdn_conv_x_layer_bytes(10240);
inline std::string gdn_ring_commit_variant(unsigned conv_rows) {
  return conv_rows == 10240 ? std::string("gdn_ring_commit") : "gdn_ring_commit_C" + std::to_string(conv_rows);
}
inline std::string gdn_step_slots_variant(unsigned M, unsigned gdn_layers,
                                          unsigned gdn_k = kRefGdnKHeads,
                                          unsigned gdn_v = kRefGdnVHeads, unsigned slots = 4) {
  return "gdn_step_slots_M" + std::to_string(M) +
         (slots == 4 ? std::string() : "_N" + std::to_string(slots)) +
         (gdn_layers == 48 ? std::string() : "_G" + std::to_string(gdn_layers)) +
         gdn_suffix(gdn_k, gdn_v);
}

// The control block as the kernels see it: `runtime::Control`
// (src/runtime/control.h) indexed as a flat `uint` array. The device side gets
// these numbers from ONE place - the `CTRL_DEFINES` line in
// src/kernels/CMakeLists.txt - and this is the host mirror, checked against
// `offsetof(runtime::Control, …)` by tests/kernels/argmax_test.cc (and by the
// capture unit). Keep the three in step; a mismatch is a silently wrong token.
namespace ctrl_index {
inline constexpr unsigned kPos = 0;         // Control::pos
inline constexpr unsigned kNActive = 1;     // Control::n_active
inline constexpr unsigned kCurToken = 2;    // Control::cur_token[8]
inline constexpr unsigned kOutToken = 10;   // Control::out_token[8]
inline constexpr unsigned kDebugFlag = 18;  // Control::debug_flag
inline constexpr unsigned kGdnLive = 19;    // Control::gdn_live (SPEC_SLOTS only)
inline constexpr unsigned kGdnPend = 30;    // Control::gdn_pend (gdn_step.cl's DEFERRED build, CTRL_PEND)
inline constexpr unsigned kDraftStat = 28;  // Control::draft_stat[2] (draft_prob.cl's CTRL_DSTAT)
inline constexpr unsigned kWideCur = 32;    // Control::wide_cur[16] (the 16-row builds' CTRL_CUR)
inline constexpr unsigned kWideOut = 48;    // Control::wide_out[16] (their CTRL_OUT)
inline constexpr unsigned kDeepCur = 64;    // Control::deep_cur[64] (the 32- / 64-row builds' CTRL_CUR)
inline constexpr unsigned kDeepOut = 128;   // Control::deep_out[64] (their CTRL_OUT)
inline constexpr unsigned kRingCommit = 31; // Control::ring_commit (gdn_ring_commit.cl's CTRL_RC)
}  // namespace ctrl_index

// The token-boundary kernels (src/kernels/embed_gather.cl, argmax.cl). `M` is
// the launch grid's y extent, i.e. the tokens in flight; it appears in the name
// because the runtime asks for kernels by (kernel, M), even though these two
// generate M-independent code (M only bounds a compile-time assert).
inline std::string embed_gather_variant(unsigned M, unsigned hidden = kRefHidden) {
  return "embed_gather_M" + std::to_string(M) + hidden_suffix(hidden);
}
// VOCAB_USED (the ids the tokenizer defines) is baked: Qwen3.8's 248077 keeps the
// historical name, any other count is `_V<vocab_used>`.
inline std::string argmax_stage1_variant(unsigned M, unsigned vocab_used) {
  return "argmax_stage1_M" + std::to_string(M) +
         (vocab_used == 248077 ? std::string() : "_V" + std::to_string(vocab_used));
}
// Stage 2 is a single work-group that loops m < ctrl.n_active internally: no
// variants at all, so the binary is named after the entry point.
// the 16-row list's stage 2 writes Control::wide_out and wide_cur[0] (CTRL_OUT 48, CTRL_CUR 32).
inline std::string argmax_stage2_variant(unsigned M = 1) {
  return M > 16 ? "argmax_stage2_W" + std::to_string(M) : M > 8 ? "argmax_stage2_W16" : "argmax_stage2";   // W32 / W64
}
// the draft's probability over a logits row of `rows` entries, `used` of them real ids
// (src/kernels/draft_prob.cl: draft_prob_stage1 / _stage2 in one binary, WG 256, 1024 logits per stage-1 group).
inline std::string draft_prob_variant(unsigned rows, unsigned used) {
  return "draft_prob_N" + std::to_string(rows) + "_U" + std::to_string(used);
}

// the mixture-of-experts block's three kernels (src/kernels/moe.cl) -
// moe_route, moe_gate_up, moe_down - in ONE binary per (M, shape), as prep.cl's entry
// points share theirs: `moe_M<M>_E<experts>_T<top_k>_D<hidden>_I<expert intermediate>`.
// Before them the decode list runs gemv_bf16 over the router || shared-gate rows at
// N = MoeDesc::router_n() (kernels::gemv_bf16_tiling: {16, 16} at 272).
inline std::string moe_variant(unsigned M, unsigned experts, unsigned top_k, unsigned hidden,
                               unsigned inter) {
  return "moe_M" + std::to_string(M) + "_E" + std::to_string(experts) + "_T" +
         std::to_string(top_k) + "_D" + std::to_string(hidden) + "_I" + std::to_string(inter);
}
// The two in-work-group K splits moe.cl is compiled with (its UP_KS / DN_KS, passed by
// src/kernels/CMakeLists.txt's MOE_DEFINES - the device side's one home). They fix the
// work-groups the capture sets: moe_gate_up 64 x UP_KS lanes, moe_down 16 x (top_k + 1)
// x DN_KS lanes; moe_route is one lane per expert. A host/device disagreement is a
// group-size error at capture, not a wrong sum.
inline constexpr unsigned kMoeUpKs = 4, kMoeDnKs = 2;
inline constexpr unsigned moe_gate_up_wg() { return 64 * kMoeUpKs; }
inline constexpr unsigned moe_down_wg(unsigned top_k) { return 16 * (top_k + 1) * kMoeDnKs; }
// moe_gate_up's grid x: (top_k + 1) slots x (2 I / 16 n-tiles / 4 per work-group).
inline constexpr unsigned moe_gate_up_groups(unsigned top_k, unsigned inter) {
  return (top_k + 1) * (2 * inter / 16 / 4);
}
// The route row moe_route writes and the two expert kernels read: u32 words per
// (layer, token), moe.cl's R_* defines. tests/kernels/moe_test.cc reads each by name.
namespace moe_route {
inline constexpr unsigned kWords = 32;
inline constexpr unsigned kIds = 0;          // u32 expert id of slot k, k < top_k
inline constexpr unsigned kWeights = 8;      // fp32 bits: w_k, a bf16 value
inline constexpr unsigned kSharedGate = 16;  // fp32 bits: s_b, a bf16 value
inline constexpr unsigned kProbs = 17;       // fp32 bits: p_k before renormalisation
inline constexpr unsigned kProb9 = 25;       // fp32 bits: p of rank top_k (first not taken)
}  // namespace moe_route

}  // namespace kernels
