// muse_pf_attn.cl - Muse Glimmer 1.5's prompt-pass flash attention at head_dim 128, 32 q / 2 kv heads (GQA 16):
//
//   muse_pf_flash_attn(q, kv_k, kv_v, [kv_so,] out, pos, C)   grid (ceil(C / RPW), KV_HEADS, 1), WG 16 * 2 * RPW, 256 GRF
//     q      bf16 [PF_C][Q_HEADS][128]   muse_attn_prep's q at M = PF_C
//     kv_k   SLIDING: bf16 [RING][KV_HEADS][128]; GLOBAL: packed 4-bit K, V u32 [rows][KV_HEADS][16],
//     kv_v   plus kv_so u32 [rows][KV_HEADS][8] (4 K + 4 V f16 {s, o})
//     out    bf16 [C][Q_HEADS x 128]     rne(o / l)
//
// Zero-SLM, zero-barrier GQA-16 head folding: each sub-group owns 8 query heads of ONE query row (one 8-row BF16 DPAS
// block), and a work-group holds 2 * RPW sub-groups covering ALL 16 query heads of RPW consecutive rows for one KV
// head so every sub-group in the work-group shares the same K/V tiles in L1 cache. Folding 8 heads of one row into a
// DPAS block makes the causal/sliding mask uniform across all 8 rows of the DPAS tile and trims the causal loop to
// each row's exact end (pos + row + 1). Scores are scaled by 1 / sqrt(128) with exact fp32 exp, and P is split into
// hi + lo bf16 halves with hardware intel_convert_bfloat16_as_ushort.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#ifndef KT
#error "muse_pf_attn: KT (KV positions per tile, a multiple of 32) must be defined"
#endif
#if KT % 32
#error "muse_pf_attn: KT must be a multiple of 32 (the P*V loop takes key atoms in pairs)"
#endif
#if !defined(RPW) || RPW < 1
#error "muse_pf_attn: RPW (rows per work-group) must be defined"
#endif
#if !defined(Q_HEADS) || !defined(KV_HEADS)
#error "muse_pf_attn: Q_HEADS and KV_HEADS must be defined"
#endif
#if Q_HEADS % KV_HEADS != 0 || (Q_HEADS / KV_HEADS) != 16
#error "muse_pf_attn: GQA must be 16"
#endif
#if !defined(WINDOW) || !defined(RING) || !defined(PF_C)
#error "muse_pf_attn: WINDOW, RING and PF_C must be defined (WINDOW 0 / RING 0: a global layer)"
#endif
#define SLIDING (WINDOW > 0)
#if SLIDING && (RING == 0 || (RING & (RING - 1)) != 0 || RING % KT != 0 || RING < PF_C + WINDOW - 1)
#error "muse_pf_attn: the ring is a power of two of whole KT tiles holding a chunk and its window"
#endif
#if !SLIDING && RING != 0
#error "muse_pf_attn: a global layer has no ring (RING 0)"
#endif
#define GQA 16
#define SG 16
#define HD 128
#define NDA (HD / 16)                                  /* 8 dim-atoms */
#define NKA (KT / 16)                                  /* key atoms per tile */
#define SGS (2 * RPW)                                  /* 2 head-halves x RPW rows */
#define SSCALE 0.08838834764831845f                    /* 1 / sqrt(128) */
#define SCORE_SCALE SSCALE

#include "bf16.h"
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)

inline float8 m_safe(float8 m) { return select(m, (float8)(0.0f), isequal(m, (float8)(-INFINITY))); }
#if !SLIDING
inline float f16_lo(uint u) { return (float)as_half((ushort)(u & 0xFFFFu)); }
inline float f16_hi(uint u) { return (float)as_half((ushort)(u >> 16)); }
inline uint dq_pair(uint w, uint sh, float o, float s) {
  const ushort b0 = rne_bf16(((float)((w >> sh) & 0xFu) + o) * s);
  const ushort b1 = rne_bf16(((float)((w >> (sh + 4u)) & 0xFu) + o) * s);
  return (uint)b0 | ((uint)b1 << 16);
}
#endif

__attribute__((reqd_work_group_size(SG * SGS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
#if SLIDING
__kernel void muse_pf_flash_attn(__global const ushort* restrict Q, __global const ushort* restrict Kc,
                                 __global const ushort* restrict Vc, __global ushort* restrict out, uint pos, uint C) {
#else
__kernel void muse_pf_flash_attn(__global const ushort* restrict Q, __global const uint* restrict Kc,
                                 __global const uint* restrict Vc, __global const uint* restrict Kv_so,
                                 __global ushort* restrict out, uint pos, uint C) {
  __local uint smem_k[NKA][NDA][8][16];
  __local uint smem_v[NKA][NDA][8][16];
  __local uint smem_vso[NKA][4][16];
#endif
  const uint s = get_sub_group_id(), l = get_sub_group_local_id();
  const uint j = get_group_id(1);
  const uint row = get_group_id(0) * (uint)RPW + (s >> 1);
#if SLIDING
  if (row >= C) return;                                        // no barriers in the sliding path
#endif
  const uint h0 = j * GQA + (s & 1u) * 8u;
  const uint depth = pos + C;
  const uint p0 = pos + row;
#if SLIDING
  const int rows_h = RING;
  const int kv_w = KV_HEADS * HD * 2, kv_p = KV_HEADS * HD * 2;
  const uint tstart = p0 > (uint)(WINDOW - 1) ? (p0 - (uint)(WINDOW - 1)) / KT * KT : 0u;
#define KROW(t) ((t) & (uint)(RING - 1))
#else
  const int rows_h = (int)depth;
  const int kq_w = KV_HEADS * 16 * 4, kq_p = kq_w;
  const int so_w = KV_HEADS * 8 * 4, so_p = so_w;
  const uint tstart = 0u;
  const uint coop_b = s >> 1;          // 0..3: which 16-key atom this SG dequantizes
  const uint coop_h = s & 1u;          // 0..1: which 64-dim half this SG dequantizes
#define KROW(t) (t)
#endif

  // Q: 8 query heads of `row` x 128 dims -> NDA A operands, qa[kk].s_r = Q[row][h0 + r][16 kk + l].
  short8 qa[NDA];
#pragma unroll
  for (uint kk = 0; kk < NDA; ++kk) {
    ushort t[8];
#pragma unroll
    for (uint r = 0; r < 8u; ++r)
      t[r] = row < C ? Q[((size_t)row * Q_HEADS + h0 + r) * HD + 16u * kk + l] : (ushort)0;
    qa[kk] = as_short8(vload8(0, t));
  }

  float8 o[NDA];
#pragma unroll
  for (uint dd = 0; dd < NDA; ++dd) o[dd] = (float8)(0.0f);
  float8 m = (float8)(-INFINITY), lsum = (float8)(0.0f);
#if SLIDING
  const uint last = p0 + 1u;
#else
  // Uniform loop bound across the work-group so all 8 SGs reach every cooperative SLM barrier together.
  const uint last = min(pos + (uint)get_group_id(0) * (uint)RPW + (uint)RPW, depth);
#endif

  for (uint t0 = tstart; t0 < last; t0 += KT) {
    const uint kr = KROW(t0);
    float8 sacc[NKA];
#pragma unroll
    for (uint b = 0; b < NKA; ++b) sacc[b] = (float8)(0.0f);
#if SLIDING
#pragma unroll
    for (uint kk = 0; kk < NDA; ++kk)
#pragma unroll
      for (uint b = 0; b < NKA; ++b) {
        uint kb[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
            (__global void*)Kc, kv_w, rows_h, kv_p,
            (int2)((int)((j * HD + 16u * kk) / 2u), (int)(kr + 16u * b)), kb);
        sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk], as_int8(vload8(0, kb)), sacc[b]);
      }
#else
    // Cooperative 8-SG dequant of 64 keys into 16 KB smem_k (block_write8 / block_read8: 1 SLM message per DPAS).
    {
      uint so[8], kw[8];
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
          (__global void*)Kv_so, so_w, rows_h, so_p, (int2)((int)(j * 8u), (int)(kr + 16u * coop_b)), so);
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
          (__global void*)Kc, kq_w, rows_h, kq_p, (int2)((int)(j * 16u + coop_h * 8u), (int)(kr + 16u * coop_b)), kw);
      if (coop_h == 0u) {
        intel_sub_group_block_write4(&smem_vso[coop_b][0][0], (uint4)(so[4], so[5], so[6], so[7]));
      }
#pragma unroll
      for (uint kloc = 0; kloc < 4u; ++kloc) {
        const uint kk = coop_h * 4u + kloc;
        const float ks = f16_lo(so[kloc]), ko = f16_hi(so[kloc]);
        const uint w0 = kw[2u * kloc], w1 = kw[2u * kloc + 1u];
        const uint8 kvec = (uint8)(dq_pair(w0, 0u, ko, ks), dq_pair(w0, 8u, ko, ks),
                                   dq_pair(w0, 16u, ko, ks), dq_pair(w0, 24u, ko, ks),
                                   dq_pair(w1, 0u, ko, ks), dq_pair(w1, 8u, ko, ks),
                                   dq_pair(w1, 16u, ko, ks), dq_pair(w1, 24u, ko, ks));
        intel_sub_group_block_write8(&smem_k[coop_b][kk][0][0], kvec);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (uint kk = 0; kk < NDA; ++kk)
#pragma unroll
      for (uint b = 0; b < NKA; ++b) {
        const uint8 kb = intel_sub_group_block_read8((__local const uint*)&smem_k[b][kk][0][0]);
        sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk], as_int8(kb), sacc[b]);
      }
#endif

    float8 tmax = (float8)(-INFINITY);
#pragma unroll
    for (uint b = 0; b < NKA; ++b) {
      const uint key = t0 + 16u * b + l;
#if SLIDING
      const bool vis = (key <= p0 && key + (uint)WINDOW > p0);
#else
      const bool vis = (key <= p0);
#endif
      sacc[b] = vis ? sacc[b] * SCORE_SCALE : (float8)(-INFINITY);
      tmax = fmax(tmax, sacc[b]);
    }

    float8 mnew;
    mnew.s0 = fmax(m.s0, sub_group_reduce_max(tmax.s0));
    mnew.s1 = fmax(m.s1, sub_group_reduce_max(tmax.s1));
    mnew.s2 = fmax(m.s2, sub_group_reduce_max(tmax.s2));
    mnew.s3 = fmax(m.s3, sub_group_reduce_max(tmax.s3));
    mnew.s4 = fmax(m.s4, sub_group_reduce_max(tmax.s4));
    mnew.s5 = fmax(m.s5, sub_group_reduce_max(tmax.s5));
    mnew.s6 = fmax(m.s6, sub_group_reduce_max(tmax.s6));
    mnew.s7 = fmax(m.s7, sub_group_reduce_max(tmax.s7));
    const float8 msafe = m_safe(mnew);
    const float8 corr = exp(m - msafe);

    float8 psum = (float8)(0.0f);
    short8 pa[NKA], pl[NKA];
#define CV_HL(r)                                                                    \
  {                                                                                 \
    const ushort hb = rne_bf16(p.s##r);                                             \
    pa[b].s##r = as_short(hb);                                                      \
    pl[b].s##r = as_short(rne_bf16(p.s##r - bf16f(hb)));                            \
  }
#pragma unroll
    for (uint b = 0; b < NKA; ++b) {
      const float8 p = exp(sacc[b] - msafe);
      psum += p;
      CV_HL(0) CV_HL(1) CV_HL(2) CV_HL(3) CV_HL(4) CV_HL(5) CV_HL(6) CV_HL(7)
    }
#undef CV_HL

    float8 rsum;
    rsum.s0 = sub_group_reduce_add(psum.s0); rsum.s1 = sub_group_reduce_add(psum.s1);
    rsum.s2 = sub_group_reduce_add(psum.s2); rsum.s3 = sub_group_reduce_add(psum.s3);
    rsum.s4 = sub_group_reduce_add(psum.s4); rsum.s5 = sub_group_reduce_add(psum.s5);
    rsum.s6 = sub_group_reduce_add(psum.s6); rsum.s7 = sub_group_reduce_add(psum.s7);
    lsum = lsum * corr + rsum;
    m = mnew;
#pragma unroll
    for (uint dd = 0; dd < NDA; ++dd) o[dd] *= corr;

#if SLIDING
#pragma unroll
    for (uint b = 0; b < NKA; b += 2u)
#pragma unroll
      for (uint dd = 0; dd < NDA; dd += 2u) {
        uint vb[32];
        intel_sub_group_2d_block_read_transform_16b_32r16x2c(
            (__global void*)Vc, kv_w, rows_h, kv_p, (int2)((int)(j * HD + 16u * dd), (int)(kr + 16u * b)), vb);
#pragma unroll
        for (uint c = 0; c < 2u; ++c)
#pragma unroll
          for (uint ks = 0; ks < 2u; ++ks) {
            const int8 vv = as_int8(vload8(0, vb + c * 16u + 8u * ks));
            o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[b + ks], vv, o[dd + c]);
            o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[b + ks], vv, o[dd + c]);
          }
      }
#else
    // Cooperative 8-SG dequant of 64 keys of V into 16 KB smem_v (VNNI-packed via shuffle_xor(1) for block_read8).
    {
      uint vw[8];
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
          (__global void*)Vc, kq_w, rows_h, kq_p, (int2)((int)(j * 16u + coop_h * 8u), (int)(kr + 16u * coop_b)), vw);
      const uint2 vso2 = intel_sub_group_block_read2((__local const uint*)&smem_vso[coop_b][coop_h * 2u][0]);
      const float vs0 = f16_lo(vso2.x), vo0 = f16_hi(vso2.x);
      const float vs1 = f16_lo(vso2.y), vo1 = f16_hi(vso2.y);
      const bool odd = (l & 1u) != 0u;
#pragma unroll
      for (uint dloc = 0; dloc < 4u; ++dloc) {
        const uint dd = coop_h * 4u + dloc;
        const float vs = dloc < 2u ? vs0 : vs1, vo = dloc < 2u ? vo0 : vo1;
        const uint w0 = vw[2u * dloc], w1 = vw[2u * dloc + 1u];
        uint pv[8];
#pragma unroll
        for (uint e = 0; e < 8u; ++e) {
          const ushort a = rne_bf16(((float)((w0 >> (4u * e)) & 0xFu) + vo) * vs);
          const ushort b_ = rne_bf16(((float)((w1 >> (4u * e)) & 0xFu) + vo) * vs);
          const ushort recv = intel_sub_group_shuffle_xor(odd ? a : b_, 1u);
          pv[e] = odd ? ((uint)recv | ((uint)b_ << 16)) : ((uint)a | ((uint)recv << 16));
        }
        vstore8(vload8(0, pv), 0, &smem_v[coop_b][dd][0][0] + l * 8u);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (uint dd = 0; dd < NDA; ++dd)
#pragma unroll
      for (uint b = 0; b < NKA; ++b) {
        const int8 vmat = as_int8(intel_sub_group_block_read8((__local const uint*)&smem_v[b][dd][0][0]));
        o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[b], vmat, o[dd]);
        o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[b], vmat, o[dd]);
      }
#endif
  }
#undef KROW

#if !SLIDING
  if (row >= C) return;
#endif

#pragma unroll
  for (uint dd = 0; dd < NDA; ++dd) {
    float wv[8];
    vstore8(o[dd] / lsum, 0, wv);
#pragma unroll
    for (uint r = 0; r < 8u; ++r)
      out[((size_t)row * Q_HEADS + h0 + r) * HD + 16u * dd + l] = rne_bf16(wv[r]);
  }
}
