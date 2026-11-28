#pragma once
#include <cstddef>
#include <cstdint>

#include "kernels/dflash_dims.h"

// the DFlash lists' two host-visible blocks (shared memory), beside runtime::Control - which the draft list
// reads for the anchor (pos, cur_token[0]) and writes the drafts into (cur_token[1..K], what the verify list reads) and
// which nothing here changes.
//
//   DFlashCtl        what varies per draft or per projection and is not Control's: K (the drafts this replay makes,
//                    1..7 - one list captured for every K: rows past K are masked), the walk's
//                    temperature and 64-bit seed (Gumbel-argmax at the request's temperature), and the
//                    projection's first position and row count (DFlash's commit list: the committed rows j + 1).
//                    The host writes it before a replay under the drain rule (docs/04: a host write to a block the
//                    list reads is preceded by a drain).
//   DFlashDraftOut   the draft list's readback: per draft row j < K the chosen id and its index among the row's 16
//                    candidates, the candidates (real ids), their head logits (unary) and the
//                    selector's realized scores (the draft distribution q for sampled acceptance is their softmax at
//                    the temperature). Written by df_select (src/kernels/dflash/df_select.cl's OUT_* words).
namespace runtime::dflash {

struct DFlashCtl {
  uint32_t k = 0;            // DCTL_K: drafts this replay (1 .. kernels::dflash::kR)
  uint32_t proj_pos = 0;     // DCTL_PPOS: the projection's first position
  uint32_t proj_n = 0;       // DCTL_PN: the projection's rows (<= kernels::dflash::kM)
  float temperature = 0.0f;  // DCTL_TEMP: 0 = greedy (argmax)
  uint32_t seed_lo = 0, seed_hi = 0;   // DCTL_SEED_LO / _HI
  uint32_t pad[10] = {};
};
static_assert(sizeof(DFlashCtl) == 64, "the DFlash control block is one cache line");
static_assert(offsetof(DFlashCtl, k) == kernels::dflash::kDctlK * 4 &&
                  offsetof(DFlashCtl, proj_pos) == kernels::dflash::kDctlProjPos * 4 &&
                  offsetof(DFlashCtl, proj_n) == kernels::dflash::kDctlProjN * 4 &&
                  offsetof(DFlashCtl, temperature) == kernels::dflash::kDctlTemp * 4 &&
                  offsetof(DFlashCtl, seed_lo) == kernels::dflash::kDctlSeedLo * 4 &&
                  offsetof(DFlashCtl, seed_hi) == kernels::dflash::kDctlSeedHi * 4,
              "DFlashCtl and the CMake block's DCTL_DEFINES disagree");

struct DFlashDraftOut {
  static constexpr uint32_t kRows = kernels::dflash::kM, kTopK = kernels::dflash::kTopK;
  uint32_t k;                       // OUT_K: the K this replay drafted
  uint32_t anchor;                  // OUT_ANCHOR: ctrl.cur_token[0] when it ran
  uint32_t pos;                     // OUT_POS: ctrl.pos (the anchor's position)
  uint32_t pad0;
  uint32_t ids[kRows];              // OUT_IDS: draft j's id (j < k)
  uint32_t chosen[kRows];           // OUT_CHOSEN: its index in cand[j]
  uint32_t cand[kRows][kTopK];      // OUT_CAND: row j's 16 candidates, best unary first (ties: lower id)
  float unary[kRows][kTopK];        // OUT_UNARY: their head logits (x out_mult, softcapped)
  float scores[kRows][kTopK];       // OUT_SCORES: the selector's realized scores (v1: = unary)
};
static_assert(offsetof(DFlashDraftOut, ids) == 4 * 4 && offsetof(DFlashDraftOut, chosen) == 12 * 4 &&
                  offsetof(DFlashDraftOut, cand) == 20 * 4 && offsetof(DFlashDraftOut, unary) == (20 + 128) * 4 &&
                  offsetof(DFlashDraftOut, scores) == (20 + 256) * 4 && sizeof(DFlashDraftOut) == 404 * 4,
              "DFlashDraftOut and df_select.cl's OUT_* words disagree");

}  // namespace runtime::dflash
