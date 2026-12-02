// pf_gemm - the prefill GEMM on the Level Zero list. It is probe P-A's
// pf_gemm_bf16 (tools/probe/pf_gemm_bf16.cl, measured 156.53 TFLOP/s and bitwise equal to
// sycl-tla, docs/08-decode-vs-prefill.md ("How prefill got here")) with the tile,
// the 32-dpas k-tile body, the 2D block loads, the 2-deep prefetch and the split barrier
// UNCHANGED, generalised in three ways:
//   * lda / ldb / ldc are runtime arguments (the probe fixed them to K, N, N);
//   * a batch index l = get_group_id(2) offsets A, B and C by strideA/B/C elements
//     (one launch per batched GEMM, as sycl-tla's gemm_bf16_batched);
//   * TRANSB=1 reads B stored [N][K] (K contiguous: the KV cache) with transposed 32-bit
//     loads instead of the VNNI-transform loads of a [K][N] B.
//
//   C[l][m][n] fp32 = Σ_k A[l][m][k] · B[l][k][n],   0 <= m < M, 0 <= n < N, 0 <= k < K
//   A: bf16, element (m, k) at A + l·strideA + m·lda + k
//   B: bf16, TRANSB 0: (k, n) at B + l·strideB + k·ldb + n ;  TRANSB 1: (k, n) at B + l·strideB + n·ldb + k
//   C: fp32, (m, n) at C + l·strideC + m·ldc + n
//
// Requirements (runtime::prefill::gemm_l0 asserts every one before launching):
//   M % 256 == 0 and N % 256 == 0 -- the CALLER pads (the padding is computed
//   and never read); K % 32 == 0; every base (after the batch offset) 64-byte aligned;
//   lda·2, ldb·2, ldc·4 multiples of 16 bytes; lda >= K; ldb >= N (T0) or >= K (T1);
//   ldc >= N. The `width` of every 2D block descriptor below is the LOGICAL matrix width
//   in bytes and the `pitch` is the leading dimension, so a read never clamps inside the
//   matrix and never reaches past it.
//
// TRANSB's B fragment. The DPAS B operand for one k-step is, per lane n, eight 32-bit words
// holding (B[2t][n], B[2t+1][n]) pairs, even k in the low half. With B stored [N][K]
// (K contiguous) those pairs are ADJACENT 16-bit words, so the [N][K] surface read as
// 32-bit [N][K/2] already holds every operand word; a TRANSPOSED 2D block load
// (intel_sub_group_2d_block_read_transpose_32b_16r8x1c: 16 rows x 8 dwords, lane = row =
// n, registers = dword columns = k-pairs) delivers lane n's 8 k-pairs = one k half-tile of
// one n-atom. Eight of them (four n-atoms x two k-halves) cover the subgroup's 64 n for a
// whole 32-k tile, against two transform loads on the T0 side. (S0's build gate found the
// spec's originally-assumed 16-dword-wide read, `..._16r16x1c`, undeclared on this driver;
// only the 8-dword row is exposed, so each n-atom's fragment is two 8-dword loads instead
// of one 16-dword load -- same coverage, same k order.) Same dpas instructions, same k
// order, so the two variants are expected to be bitwise equal.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable

#ifndef TRANSB
#error "pf_gemm: TRANSB must be defined (0: B is [K][N]; 1: B is [N][K])"
#endif

// Parity-program S2(a): the gate||up epilogue. Built as a THIRD variant
// (pf_gemm_T0_SILU) so the two production binaries stay the same text they
// were -- at SILU_EPI = 0 the preprocessed source is character for character
// what it was before this block existed.
//
// `pf_silu_mul` (pf_prep.cl) reads the fp32 [M][34816] `partials` this GEMM
// writes and emits bf16 x [M][17408]. Its two operands are 16 columns apart --
// `gflat = (k/16).32 + k%16`, `uflat = gflat + 16` -- and a subgroup's four
// 16-wide n-atoms sit at n0 + 64.sn + 16.b with n0 a multiple of 256, so
// (n0 + 64.sn + 16.b)/16 has the parity of b: **atom b = 2p is a gate block and
// atom b = 2p+1 is its up block**, both already in this subgroup's registers,
// one lane per column, with no cross-lane traffic and no SLM. The epilogue
// therefore runs pf_silu_mul's whole chain itself and stores bf16, and the fp32
// [2048][34816] intermediate is never written and never read.
//
// The x column of gate column `gflat` is (gflat/32).16 + gflat%16 = gflat/2 +
// lane (lane < 16), so a subgroup's two pairs land on 16 CONTIGUOUS bf16 each.
// The caller passes X = x + n0_slab/2 and carries `ldx` in the `ldc` slot; the
// slab base is a multiple of 1024 and hence of 32, which is what makes the
// parity above a property of the launch-local n0 as well as the global column.
#ifndef SILU_EPI
#define SILU_EPI 0
#endif
#ifndef RASTER
#define RASTER 0
#endif
#if SILU_EPI && TRANSB
#error "pf_gemm: the SiLU epilogue belongs to the gate||up slab GEMM, whose B is [K][N]"
#endif
// C_BF16 1: C is bf16, rne_bf16 of each fp32 sum - Ornith's qkv||z, whose every reader (pf_gdn_front,
// pf_gated_head) rounds the fp32 partial to that word first; `C_base` carries the bf16 C and `ldc` its pitch in
// elements. Unlike S2(b) below, the bytes saved are the readers', not this epilogue's.
#ifndef C_BF16
#define C_BF16 0
#endif
#if C_BF16 && (SILU_EPI || TRANSB)
#error "pf_gemm: the bf16 C is the untransposed plain GEMM's"
#endif
// COL_SCALE 1 (Inkling's int8 linears): each fp32 sum times its column's scale before the store, the product the
// separate pass (pf_ink_scale) formed from the stored sum; `col_scale` is the scale of C's column 0.
#ifndef COL_SCALE
#define COL_SCALE 0
#endif
#if COL_SCALE && (SILU_EPI || TRANSB || C_BF16)
#error "pf_gemm: the column scale is the plain fp32 epilogue's"
#endif
// HC_FIN = the hidden width (Qwen3.8-Flash-Next's hyper-connection up-mix, 2560): q4_hc_up_fin (q4_hc.cl) in the
// epilogue. The up linear's slab (q4_hc_up_slab_i8 _P) lays its 4 x hidden columns so that slab column j holds stream
// (j % 64) / 16 of output column 16 (j / 64) + j % 16: a sub-group's four 16-wide atoms are the four streams of the
// same 16 columns, one lane a column, so the gate, the product with xn and the 4-stream mean run on the registers and
// the fp32 [M][4 x hidden] sums are never written. `C_base` carries x (bf16, offset by the slab's n0 / 4), `ldc` its
// pitch; `xn` bf16 [M][4][hidden], offset the same. The fin's arithmetic, in its order: bitwise.
#ifndef HC_FIN
#define HC_FIN 0
#endif
#if HC_FIN && (SILU_EPI || TRANSB || C_BF16 || COL_SCALE)
#error "pf_gemm: the up-mix's fin is the untransposed slab GEMM's own epilogue"
#endif
// HC_SIG 1 (with HC_FIN): the gate rf(sigmoid_t(rf(sum))) read from `sig`, a 65536-entry table over every bf16 input
// (sig[h] = rne(sigmoid_t(bf16f(h))): loader::q4_hc_sig_table, held word for word by probe_hc_fin to pf_hc_sig_table,
// the card's own): bitwise the inline form, one gather in place of the exp chain and the divide (0.65-0.74x the
// launch at 4096-16384 rows).
// SILU_SIG 1 (with SILU_EPI): the same for the SiLU, sig[h] = rne(silu_f32(bf16f(h))) - the table pf_silu_table
// below writes on the card itself (OpenCL's `exp` has no host copy; KernelCache::silu_table runs it once a device),
// the one every SiLU epilogue built with SILU_SIG reads (pf_int8.cl, pf_moe_q4gemm.cl, pf_moe_w4a8.cl): equal word
// for word to the inline chain at every non-NaN input (pf_prep_test), 0.963-0.966x Qwen3.8-27B's gate||up slab launch.
#ifndef HC_SIG
#define HC_SIG 0
#endif
#if HC_SIG && !HC_FIN
#error "pf_gemm: the gate table is the up-mix fin's"
#endif
#ifndef SILU_SIG
#define SILU_SIG 0
#endif
#if SILU_SIG && !SILU_EPI
#error "pf_gemm: the SiLU table is the SiLU epilogue's"
#endif
//
// **Storing `rne_bf16(acc)` for the OTHER linears was measured and rejected**
// (parity program S2(b)). Every
// consumer opens with that same round, so it is bitwise free, but it does not
// pay: this driver declares no 16-bit block write wider or taller than
// `..._16b_8r16x1c`, so a bf16 C tile needs exactly as MANY store messages as
// the fp32 one, each carrying half the bytes -- and this epilogue is bound by
// the message count, not the bytes (the two SiLU store forms below measure the
// same for the same reason). Measured +9.3 ms on `slab_gemm` against -7.3 on
// `slab_dequant` and -1.7 on `norm`: a wash, five runs an arm. Recorded here so
// the next reader does not re-derive the idea and re-measure it.
// **The residual add in this store was measured and dropped as well** (2026-11-28): out_proj / o_proj /
// down folding rne(f32(resid) + f32(rne(acc))) into the bf16 residual in place - 2 16-bit 32 x 32 reads and C_BF16's 8
// packed stores a sub-group, bitwise - took pf_res_norm 67 -> 48 ms at 4k but this GEMM +25-35 ms (a 2D prefetch of
// the residual 8 k-tiles ahead, or both reads before the first store, did not recover it); the slab walk's
// 64-work-group launches end on the reads. pf_gemm_i8 (pf_int8.cl RESID_EPI) carries it.
#define SG 16
// WG_M 128 (the up-mix's _HCFIN builds): 16 sub-groups a work-group, so two work-groups share a core and one's
// epilogue (the fin's four sigmoids an output) runs beside the other's DPAS; the same tiles a sub-group, the same chain.
#ifndef WG_M
#define WG_M 256
#endif
#if WG_M != 256 && (WG_M != 128 || TRANSB)
#error "pf_gemm: WG_M is 256, or 128 with B [K][N]"
#endif
#define WG_N 256
#define WG_K 32

#if SILU_EPI
// **Copied verbatim from pf_prep.cl**, which is the numerics contract: both
// bf16 RNE steps, plain `exp` (never `native_exp`), and silu kept as the LAST
// factor so everything before it stays bit-comparable with the host. The two
// files must be edited together -- pf_prep.cl's header already says that of
// prep.cl, and this is the same relationship one level out.
#include "bf16.h"
inline float silu_f32(float x) { return x / (1.0f + exp(-x)); }
#if SILU_SIG
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void pf_silu_table(__global ushort* restrict sig) {
  const uint h = get_global_id(0);
  sig[h] = rne_bf16(silu_f32(bf16f((ushort)h)));
}
#endif
#endif
#if C_BF16
#include "bf16.h"
#endif
#if HC_FIN
// **Copied verbatim from q4_hc.cl** (rf, exp_torch, sigmoid_t), the numerics contract of q4_hc_up_fin: edit together.
#pragma OPENCL FP_CONTRACT OFF
#include "bf16.h"
inline float rf(float f) { return bf16f(rne_bf16(f)); }
inline float exp_torch(float d) {
  const int q = convert_int_rte(d * 1.442695040888963407359924681001892137426645954152985934135449406931f);
  const float qf = (float)q;
  float s = fma(qf, -0.693145751953125f, d);
  s = fma(qf, -1.428606765330187045e-06f, s);
  float u = 0.000198527617612853646278381f;
  u = fma(u, s, 0.00139304355252534151077271f);
  u = fma(u, s, 0.00833336077630519866943359f);
  u = fma(u, s, 0.0416664853692054748535156f);
  u = fma(u, s, 0.166666671633720397949219f);
  u = fma(u, s, 0.5f);
  const float ss = s * s;
  u = 1.0f + fma(ss, u, s);
  if (d < -104.0f) return 0.0f;
  if (100.0f < d) return INFINITY;
  u = u * as_float((uint)((q >> 1) + 127) << 23);
  return u * as_float((uint)((q - (q >> 1)) + 127) << 23);
}
inline float sigmoid_t(float x) { return 1.0f / (1.0f + exp_torch(-x)); }
#if HC_SIG
// the gate table: grid (65536 / 256), WG 256
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void pf_hc_sig_table(__global ushort* restrict sig) {
  const uint h = get_global_id(0);
  sig[h] = rne_bf16(sigmoid_t(bf16f((ushort)h)));
}
#endif
#endif

__attribute__((reqd_work_group_size(2 * WG_M, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_gemm(__global const ushort* restrict A_base,
                      __global const ushort* restrict B_base,
                      __global float* restrict C_base,
                      uint M, uint K, uint N, uint lda, uint ldb, uint ldc,
#if COL_SCALE
                      ulong strideA, ulong strideB, ulong strideC, __global const float* restrict col_scale) {
#elif SILU_SIG
                      ulong strideA, ulong strideB, ulong strideC, __global const ushort* restrict sig) {
#elif HC_FIN && HC_SIG
                      ulong strideA, ulong strideB, ulong strideC, __global const ushort* restrict xn,
                      __global const ushort* restrict sig) {
#elif HC_FIN
                      ulong strideA, ulong strideB, ulong strideC, __global const ushort* restrict xn) {
#else
                      ulong strideA, ulong strideB, ulong strideC) {
#endif
#if RASTER
  // The work-group order with the N axis fastest: the dispatch walks group ids x-first, so
  // consecutive work-groups take the same row block's column blocks (a 1024-column slab is 4
  // of them) and a wave of 32 holds 8 row blocks x 4 column blocks of the tile grid instead
  // of 16 x 2 - each A row block is read from memory once per slab, not once per wave.
  const uint wid = get_group_id(0) + get_num_groups(0) * get_group_id(1);
  const uint gx = wid / get_num_groups(1);   // M axis
  const uint gy = wid % get_num_groups(1);   // N axis
#else
  const uint gx = get_group_id(0);   // M axis: consecutive ids share a B column block
  const uint gy = get_group_id(1);   // N axis
#endif
  const ulong l = get_group_id(2);   // batch
  __global const ushort* restrict A = A_base + l * strideA;
  __global const ushort* restrict B = B_base + l * strideB;
#if SILU_EPI
  // `C_base` carries x (bf16) and `ldc` carries `ldx`; nothing writes fp32 here.
  __global ushort* restrict X = (__global ushort*)C_base + l * strideC;
  const uint ldx = ldc;
#elif C_BF16 || HC_FIN
  __global ushort* restrict C = (__global ushort*)C_base + l * strideC;
#else
  __global float* restrict C = C_base + l * strideC;
#endif
  const uint m0 = gx * WG_M;
  const uint n0 = gy * WG_N;
  const uint s = get_sub_group_id();   // 0..31
  const uint sm = s >> 2;              // 0..7: rows m0 + 32 sm .. +31
  const uint sn = s & 3u;              // 0..3: cols n0 + 64 sn .. +63

  // 2D block descriptors: (width bytes, height rows, pitch bytes).
  const int a_w = (int)(K * 2u), a_h = (int)M, a_p = (int)(lda * 2u);
#if TRANSB
  const int b_w = (int)(K * 2u), b_h = (int)N, b_p = (int)(ldb * 2u);   // [N][K] seen as [N][K/2] dwords
#else
  const int b_w = (int)(N * 2u), b_h = (int)K, b_p = (int)(ldb * 2u);   // [K][N]
#endif
#if SILU_EPI
  // The x window this LAUNCH owns: a slab's N interleaved columns are N/2 x
  // columns, so the descriptor is N bytes wide from X (which the caller already
  // offset to the slab's first x column) over a row pitch of ldx. Exactly the
  // arrangement the fp32 `c_w` below has -- a 1024-column window inside a
  // 34816-wide matrix -- one element size down.
  const int x_w = (int)(N * 2u), x_h = (int)M, x_p = (int)(ldx * 2u);
#elif C_BF16
  const int c_w = (int)(N * 2u), c_h = (int)M, c_p = (int)(ldc * 2u);
#elif HC_FIN
  // x: the launch's N / 4 columns; xn: its four streams, the last at 3 x hidden past the first
  const int c_w = (int)(N / 2u), c_h = (int)M, c_p = (int)(ldc * 2u);
  const int xn_w = (int)((3u * HC_FIN + N / 4u) * 2u), xn_p = (int)(4u * HC_FIN * 2u);
#else
  const int c_w = (int)(N * 4u), c_h = (int)M, c_p = (int)(ldc * 4u);
#endif
  const uint num_k_tiles = K / WG_K;

  float8 acc[4][4];
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) acc[a][b] = (float8)(0.0f);

  // --- prologue: prefetch k-tiles 0 and 1. A: subgroup s takes rows m0+8s..+7 of the
  // 256 x 32 tile. B (T0): 8 k-rows x 32 n per subgroup over the 32 x 256 tile.
  // B (T1): the tile is 256 n-rows x 32 k; subgroup s takes rows n0+8s..+7.
#pragma unroll
  for (int pf = 0; pf < 2; ++pf) {
    const int k_pf = pf * WG_K;
    intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)A, a_w, a_h, a_p,
                                                  (int2)(k_pf, (int)(m0 + 8u * s)));
#if TRANSB
    intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)B, b_w, b_h, b_p,
                                                  (int2)(k_pf, (int)(n0 + 8u * s)));
#else
    intel_sub_group_2d_block_prefetch_16b_8r16x2c(
        (__global void*)B, b_w, b_h, b_p,
        (int2)((int)(n0 + 32u * (s & 7u)), k_pf + (int)(8u * (s >> 3))));
#if WG_M == 128
    intel_sub_group_2d_block_prefetch_16b_8r16x2c(
        (__global void*)B, b_w, b_h, b_p,
        (int2)((int)(n0 + 32u * (s & 7u)), k_pf + 16 + (int)(8u * (s >> 3))));
#endif
#endif
  }

  for (uint t = 0; t < num_k_tiles; ++t) {
    const uint k0 = t * WG_K;
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);

    // A: 32 m x 32 k, one message. afrag[c*32 + r] = A[m0+32sm+r][k0+16c+lane].
    ushort afrag[64];
    intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)A, a_w, a_h, a_p,
                                               (int2)((int)k0, (int)(m0 + 32u * sm)), afrag);

#if TRANSB
    // B: eight transposed dword loads, two per n-atom b. S0's build gate found
    // intel_sub_group_2d_block_read_transpose_32b_16r16x1c undeclared on this driver
    // (ocloc: "did you mean intel_sub_group_2d_block_read_transpose_32b_16r8x1c?" --
    // only the 8-dword-wide row is exposed); each n-atom's 16-dword fragment is instead
    // two 8-dword transposed loads, one per k half-tile ks -- exactly the split the dpas
    // loop below already reads by (same k order, same lane, so still bitwise-equality
    // candidate). bfrag[b][8ks + j] holds, for lane n = n0+64sn+16b+lane,
    // the pair (B[k0+16ks+2j][n], B[k0+16ks+2j+1][n]), even k low.
    uint bfrag[4][16];
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
            (__global void*)B, b_w, b_h, b_p,
            (int2)((int)(k0 / 2u) + 8 * ks, (int)(n0 + 64u * sn + 16u * b)), bfrag[b] + 8 * ks);
#else
    // B: 32 k x 64 n, two VNNI-transform messages.
    // bfrag[h][c*16 + j] = (B[k0+2j+1][n0+64sn+32h+16c+lane] << 16) | B[k0+2j][...].
    uint bfrag[2][32];
    intel_sub_group_2d_block_read_transform_16b_32r16x2c(
        (__global void*)B, b_w, b_h, b_p, (int2)((int)(n0 + 64u * sn), (int)k0), bfrag[0]);
    intel_sub_group_2d_block_read_transform_16b_32r16x2c(
        (__global void*)B, b_w, b_h, b_p, (int2)((int)(n0 + 64u * sn + 32u), (int)k0), bfrag[1]);
#endif

    if (t + 2 < num_k_tiles) {   // prefetch k-tile t+2
      const int k_pf = (int)((t + 2) * WG_K);
      intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)A, a_w, a_h, a_p,
                                                    (int2)(k_pf, (int)(m0 + 8u * s)));
#if TRANSB
      intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)B, b_w, b_h, b_p,
                                                    (int2)(k_pf, (int)(n0 + 8u * s)));
#else
      intel_sub_group_2d_block_prefetch_16b_8r16x2c(
          (__global void*)B, b_w, b_h, b_p,
          (int2)((int)(n0 + 32u * (s & 7u)), k_pf + (int)(8u * (s >> 3))));
#if WG_M == 128
      intel_sub_group_2d_block_prefetch_16b_8r16x2c(
          (__global void*)B, b_w, b_h, b_p,
          (int2)((int)(n0 + 32u * (s & 7u)), k_pf + 16 + (int)(8u * (s >> 3))));
#endif
#endif
    }

    // 32 dpas per k-tile, b-outer a-inner (four consecutive dpas share src1).
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      short8 af[4];
#pragma unroll
      for (int a = 0; a < 4; ++a)
        af[a] = as_short8(vload8(0, afrag + (uint)(ks * 32 + 8 * a)));
#pragma unroll
      for (int b = 0; b < 4; ++b) {
#if TRANSB
        const int8 bv = as_int8(vload8(0, bfrag[b] + (uint)(8 * ks)));
#else
        const int h = b >> 1, c = b & 1;
        const int8 bv = as_int8(vload8(0, bfrag[h] + (uint)(c * 16 + 8 * ks)));
#endif
#pragma unroll
        for (int a = 0; a < 4; ++a)
          acc[a][b] = intel_sub_group_bf16_bf16_matrix_mad_k16(af[a], bv, acc[a][b]);
      }
    }
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
  }

#if SILU_EPI
  // epilogue: pf_silu_mul's chain over the two gate||up atom pairs this subgroup
  // already holds, then 16 contiguous bf16 per row. acc[a][b].sR is
  // C[m0+32sm+8a+R][n0+64sn+16b+lane], lane being the subgroup-local id -- the
  // 2D block write in the #else branch below states that mapping, and this
  // reads the same registers before storing them.
  // Eight stores per subgroup, 8 rows x 32 B each -- the SAME 2D block write
  // shape the fp32 epilogue uses, one element size down.
  //
  // **The store is not what this epilogue costs.** Both forms were built and
  // measured against the same control (device 1, 4096 ids, `slab_gemm` L0 GPU
  // ms): 64 scalar ushort stores per subgroup gave a median of 1410.2 and these
  // eight block messages 1409.3, against 1373.6 for the plain fp32 epilogue.
  // The +36 ms is the ARITHMETIC -- one `exp` and four `rne_bf16` per output
  // element, 4.56 G of them per request -- and it buys the 99.1 ms
  // `pf_silu_mul` row outright, plus 19.6 ms off `slab_dequant`. The block form
  // is kept because it is the file's own idiom, not because it was faster.
#if SILU_SIG
#define PF_SILU(g) sig[g]
#else
#define PF_SILU(g) rne_bf16(silu_f32(bf16f(g)))
#endif
#define PF_SILU_ROW(r)                                             \
  do {                                                             \
    const ushort g_b = rne_bf16(gv.s##r), u_b = rne_bf16(uv.s##r); \
    const ushort s_b = PF_SILU(g_b);                               \
    xv[r] = rne_bf16(bf16f(s_b) * bf16f(u_b));                     \
  } while (0)
#pragma unroll
  for (int a = 0; a < 4; ++a) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const float8 gv = acc[a][2 * p], uv = acc[a][2 * p + 1];
      const uint ng = n0 + 64u * sn + 32u * (uint)p;   // the GATE atom's column base
      ushort xv[8];
      PF_SILU_ROW(0); PF_SILU_ROW(1); PF_SILU_ROW(2); PF_SILU_ROW(3);
      PF_SILU_ROW(4); PF_SILU_ROW(5); PF_SILU_ROW(6); PF_SILU_ROW(7);
      intel_sub_group_2d_block_write_16b_8r16x1c(
          (__global void*)X, x_w, x_h, x_p,
          (int2)((int)(ng >> 1), (int)(m0 + 32u * sm + 8u * a)), xv);
    }
  }
#undef PF_SILU_ROW
#undef PF_SILU
#elif C_BF16
  // epilogue: the rounded sums of two adjacent atoms (32 columns) packed by two shuffles a row into lane l's
  // column pair (2l, 2l + 1), then one 32-bit block write, 8 rows x 64 B: 8 stores per subgroup, half the fp32
  // form's 16 (the store is bound by the message count, S2(b) below).
  const uint lane = get_sub_group_local_id();
#define PF_B16_ROW(r)                                                                                  \
  do {                                                                                                 \
    const uint v = (uint)rne_bf16(lo.s##r) | ((uint)rne_bf16(hi.s##r) << 16);                          \
    const uint y0 = intel_sub_group_shuffle(v, (2u * lane) & 15u);                                     \
    const uint y1 = intel_sub_group_shuffle(v, (2u * lane + 1u) & 15u);                                \
    cv[r] = lane < 8u ? (y0 & 0xFFFFu) | (y1 << 16) : (y0 >> 16) | (y1 & 0xFFFF0000u);                 \
  } while (0)
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const float8 lo = acc[a][2 * p], hi = acc[a][2 * p + 1];
      uint cv[8];
      PF_B16_ROW(0); PF_B16_ROW(1); PF_B16_ROW(2); PF_B16_ROW(3);
      PF_B16_ROW(4); PF_B16_ROW(5); PF_B16_ROW(6); PF_B16_ROW(7);
      intel_sub_group_2d_block_write_32b_8r16x1c(
          (__global void*)C, c_w, c_h, c_p,
          (int2)((int)((n0 + 64u * sn + 32u * (uint)p) >> 1), (int)(m0 + 32u * sm + 8u * a)), cv);
    }
#undef PF_B16_ROW
#elif HC_FIN
  // epilogue: acc[a][b].sR is stream b of x column c0 + lane, row m0 + 32 sm + 8 a + R
  const uint c0 = (n0 + 64u * sn) >> 2;
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const int row = (int)(m0 + 32u * sm + 8u * (uint)a);
    ushort xv[4][8];
#pragma unroll
    for (int b = 0; b < 4; ++b)
      intel_sub_group_2d_block_read_16b_8r16x1c((__global void*)xn, xn_w, c_h, xn_p,
                                                (int2)((int)((uint)b * HC_FIN + c0), row), xv[b]);
    ushort ov[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float p[4];
#pragma unroll
      for (int b = 0; b < 4; ++b)
#if HC_SIG
        p[b] = rf(bf16f(sig[rne_bf16(acc[a][b][r])]) * bf16f(xv[b][r]));
#else
        p[b] = rf(rf(sigmoid_t(rf(acc[a][b][r]))) * bf16f(xv[b][r]));
#endif
      ov[r] = rne_bf16((((p[0] + p[1]) + p[2]) + p[3]) / 4.0f);
    }
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)C, c_w, c_h, c_p, (int2)((int)c0, row), ov);
  }
#else
#if COL_SCALE
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const float cs = col_scale[n0 + 64u * sn + 16u * b + get_sub_group_local_id()];
#pragma unroll
    for (int a = 0; a < 4; ++a) acc[a][b] *= cs;
  }
#endif
  // epilogue: 16 stores per subgroup, 8 rows x 64 B each, no C read.
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b)
      intel_sub_group_2d_block_write_32b_8r16x1c(
          (__global void*)C, c_w, c_h, c_p,
          (int2)((int)(n0 + 64u * sn + 16u * b), (int)(m0 + 32u * sm + 8u * a)),
          (__private uint*)&acc[a][b]);
#endif
}
