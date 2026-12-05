// tap_mean: a DFlash 2 drafter's tap row - after the combine that materialises layer l's
// output H, the mean of H's HC hyper-connection streams goes to tap row l: an fp32 sum, then one rounding to bf16
// (the drafter's authors' capture: hidden_states.unflatten(-1, (HC, H)).mean(-2) on bf16, one rounding).
//
//   in   bf16 [rows][HC * H]           the materialised H, stream k at the row's offset k * H
//   out  bf16 [rows][out_stride]       the tap rows (the caller's buffer at tap l's offset: the drafter's
//                                      [row][tap][H] rows have out_stride = taps x H)
//
// One work-item a hidden column of one row, grid (H, rows) - the row count and the stride are launch arguments, so
// one binary serves the verify lists and the prompt chunks. The mean's division by HC is exact in fp32 (HC a power of
// two), so the fp32 sum then one bf16 rounding is the kernel's arithmetic. HC 1 copies one bf16 row (exact): the
// taps read at the next layer's attention input (kernels::qwen4exp::taps_at_read), `in` its x rows.
#include "bf16.h"

#ifndef HC
#error "tap_mean: HC (the stream count) is the variant's"
#endif
#ifndef H
#error "tap_mean: H (the hidden width) is the variant's"
#endif

// 256 work-items a group (kernels::qwen4exp::kTapMeanWg; the prefill launcher takes the group from here)
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void tap_mean(__global const ushort* restrict in, __global ushort* restrict out, uint rows,
                       uint out_stride) {
  const uint c = get_global_id(0);
  const uint r = get_global_id(1);
  if (c >= H || r >= rows) return;
  const __global const ushort* row = in + (size_t)r * HC * H + c;
  float sum = 0.0f;
  for (uint k = 0; k < HC; ++k) sum += bf16f(row[(size_t)k * H]);
  out[(size_t)r * out_stride + c] = rne_bf16(sum / HC);
}
