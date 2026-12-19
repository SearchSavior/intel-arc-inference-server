// muse_attn.cl - Muse Glimmer 1.5's decode attention (the qat recipe's: fp32 scores, softmax and P V, rounded once)
// at head_dim 128, 32 q / 2 kv heads (GQA 16), over a SLIDING layer's window through the ring or a GLOBAL (NoPE)
// layer's cache:
//
//   muse_attn_decode(ctrl, attn_q, kv_k, kv_v, [kv_so,] attn_acc, attn_ms)  grid (KV_HEADS, TGT), WG 32 (2 SGs), 256 GRF
//   muse_attn_reduce(ctrl, attn_acc, attn_ms, attn_out)                     grid (Q_HEADS, M),    WG 128
//   muse_attn_reduce_gate(ctrl, attn_acc, attn_ms, g, attn_out, amax)       grid (Q_HEADS, M),    WG 128
//     attn_q     bf16 [M][Q_HEADS][128]        muse_attn_prep's q
//     kv_k/kv_v  SLIDING: bf16 [RING][KV_HEADS][128]; GLOBAL: packed 4-bit K, V u32 [max_len][KV_HEADS][16],
//                plus kv_so u32 [max_len][KV_HEADS][8] (4 K + 4 V f16 {s, o})
//     attn_acc   fp32 [Q_HEADS][TGT][M][128]   512-byte-aligned per-block output accumulators
//     attn_ms    float2 [Q_HEADS][TGT][M]      per-block {m, lsum}
//     attn_out   bf16 [M][Q_HEADS x 128]       rne(acc / sm), or gated rne(rne(sigmoid(g)) * rne(acc / sm))
//     amax       fp32 [M][Q_HEADS]             per-head amax of the gated output for muse_quant_row
//
// GQA 16 means even M = 1 decode has 16 query heads per KV head: two 8-row BF16 DPAS blocks. Each work-group holds
// 2 sub-groups (heads 0..7 and 8..15 of one KV head, sharing K and V in L1) and walks 32-key tiles with zero SLM and
// zero barriers: K^T via transposed 32-bit 2D block reads, V via VNNI-transform 2D block reads, fp32 online softmax
// with P split into hi + lo bf16 halves (~16-bit accuracy, within 1 bf16 ulp of fp64).
//
//   * the keys of row m: [lo_m, hi_m], hi_m = pos + m, lo_m = hi_m + 1 - WINDOW (clamped at 0) in a sliding layer
//     (the window includes the query), 0 in a global one; a key outside [lo_m, hi_m] scores -INF (weight exact 0).
//   * GLOBAL: blocks of blk_keys(pos + m + 1) keys (multiples of 32) from 0, rows = positions.
//   * SLIDING: ABSOLUTE 32-key blocks [base + 32 b, + 32) from base = lo_0 rounded down to 32 (65 blocks for the
//     2048-key window); key p is ring row p & (RING - 1). RING is a multiple of 32, so every 32-key tile is contiguous
//     ring rows and no 2D read ever crosses the ring's end.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef M
#define M 1
#endif
#if !defined(CTRL_POS) || !defined(CTRL_NACT)
#error "muse_attn: CTRL_POS / CTRL_NACT must be defined (src/kernels/CMakeLists.txt)"
#endif
#if !defined(TGT) || !defined(Q_HEADS) || !defined(KV_HEADS) || !defined(WINDOW) || !defined(RING)
#error "muse_attn: TGT, Q_HEADS, KV_HEADS, WINDOW and RING must be defined"
#endif
#if Q_HEADS % KV_HEADS != 0 || (Q_HEADS / KV_HEADS) % 8 != 0
#error "muse_attn: GQA must be a multiple of 8 (DPAS rows)"
#endif
#if M < 1 || M > 16
#error "muse_attn: 1 to 16 rows"
#endif
#define SLIDING (WINDOW != 0)
#if SLIDING && ((RING % 64) != 0 || RING < WINDOW + M || (WINDOW + 62) / 64 + 1 > TGT)
#error "muse_attn: the ring is whole 64-key blocks holding the window, and the window's blocks fit TGT"
#endif
#define GQA (Q_HEADS / KV_HEADS)
#define HD 128
#define OUT_N (Q_HEADS * HD)
#define SG 16
#define NDA (HD / 16)          /* 8 dim-atoms */
#define KT 32
#define NKA (KT / 16)          /* 2 key-atoms per tile */
#define DEC_SGS (GQA / 8)      /* 2 sub-groups per work-group */
#define WG HD                  /* 128 for reduce */
#define SSCALE 0.08838834764831845f   /* 1 / sqrt(128) */

#include "bf16.h"
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)

inline float rf(float f) { return bf16f(rne_bf16(f)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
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

inline uint blk_keys(uint len) {
  uint p = (len + TGT - 1) / TGT;
  p = (p + 31u) & ~31u;
  return max(32u, p);
}
inline uint key_lo(uint hi) {
#if SLIDING
  return hi + 1 > WINDOW ? hi + 1 - WINDOW : 0u;
#else
  (void)hi;
  return 0u;
#endif
}
inline uint key_row(uint p) {
#if SLIDING
  return p & (RING - 1);
#else
  return p;
#endif
}

__attribute__((reqd_work_group_size(SG * DEC_SGS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
#if SLIDING
__kernel void muse_attn_decode(__global const uint* restrict ctrl, __global const ushort* restrict attn_q,
                               __global const ushort* restrict kv_k, __global const ushort* restrict kv_v,
                               __global float* restrict attn_acc, __global float2* restrict attn_ms) {
#else
__kernel void muse_attn_decode(__global const uint* restrict ctrl, __global const ushort* restrict attn_q,
                               __global const uint* restrict kv_k, __global const uint* restrict kv_v,
                               __global const uint* restrict kv_so, __global float* restrict attn_acc,
                               __global float2* restrict attn_ms) {
  // Single shared 8 KB SLM buffer for K then V (8,192 B/WG -> 16 WGs/Xe-core = 32/32 thread slots).
  __local uint smem_kv[NKA][NDA][8][16];
#endif
  const uint j = get_group_id(0);
  const uint blk = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();

  const uint pos = ctrl[CTRL_POS];
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (n_act == 0) return;

  const uint h0 = j * GQA + sg * 8u;
#if SLIDING
  const int kv_w = KV_HEADS * HD * 2, kv_p = KV_HEADS * HD * 2;
  const int rows_h = RING;
#else
  const int kq_w = KV_HEADS * 16 * 4, kq_p = kq_w;
  const int so_w = KV_HEADS * 8 * 4, so_p = so_w;
#endif

  for (uint m = 0; m < n_act; ++m) {
    const uint bound = pos + m;
    const uint lo = key_lo(bound);
#if SLIDING
    const uint base = lo & ~63u;
    const uint s = 64u;
    const uint bstart = base + blk * s;
#else
    const uint s = blk_keys(bound + 1u);
    const uint bstart = blk * s;
    const int rows_h = (int)(bound + 1u);
#endif
    if (bstart > bound) continue;
    const uint bend = min(bstart + s, bound + 1u);

    short8 qa[NDA];
#pragma unroll
    for (uint kk = 0; kk < NDA; ++kk) {
      ushort t[8];
#pragma unroll
      for (uint r = 0; r < 8u; ++r)
        t[r] = attn_q[((size_t)m * Q_HEADS + h0 + r) * HD + 16u * kk + l];
      qa[kk] = as_short8(vload8(0, t));
    }

    float8 o[NDA];
#pragma unroll
    for (uint dd = 0; dd < NDA; ++dd) o[dd] = (float8)(0.0f);
    float8 mx = (float8)(-INFINITY), lsum = (float8)(0.0f);

    for (uint t0 = bstart; t0 < bend; t0 += KT) {
      const uint kr = key_row(t0);
      float8 sacc[NKA];
      sacc[0] = (float8)(0.0f);
      sacc[1] = (float8)(0.0f);
#if SLIDING
#pragma unroll
      for (uint kk = 0; kk < NDA; ++kk) {
#pragma unroll
        for (uint b = 0; b < NKA; ++b) {
          uint kb[8];
          intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
              (__global void*)kv_k, kv_w, rows_h, kv_p,
              (int2)((int)((j * HD + 16u * kk) / 2u), (int)(kr + 16u * b)), kb);
          sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk], as_int8(vload8(0, kb)), sacc[b]);
        }
      }
#else
      // Cooperative 2-SG dequant of 32 keys into shared 8 KB smem_kv (block_write8 / block_read8).
      uint vso[4];
      if (m > 0u || t0 > bstart) barrier(CLK_LOCAL_MEM_FENCE);
      {
        uint so[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
            (__global void*)kv_so, so_w, rows_h, so_p, (int2)((int)(j * 8u), (int)(kr + 16u * sg)), so);
        vso[0] = so[4]; vso[1] = so[5]; vso[2] = so[6]; vso[3] = so[7];
        float ks[4], ko[4];
#pragma unroll
        for (uint g = 0; g < 4u; ++g) {
          ks[g] = f16_lo(so[g]);
          ko[g] = f16_hi(so[g]);
        }
        for (uint h = 0; h < 2u; ++h) {
          uint kw[8];
          intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
              (__global void*)kv_k, kq_w, rows_h, kq_p, (int2)((int)(j * 16u + h * 8u), (int)(kr + 16u * sg)), kw);
#pragma unroll
          for (uint g = 0; g < 4u; ++g) {
            const uint kk = h * 4u + g;
            const float s = ks[g], o_ = ko[g];
            const uint w0 = kw[2u * g], w1 = kw[2u * g + 1u];
            const uint8 kvec = (uint8)(dq_pair(w0, 0u, o_, s), dq_pair(w0, 8u, o_, s),
                                       dq_pair(w0, 16u, o_, s), dq_pair(w0, 24u, o_, s),
                                       dq_pair(w1, 0u, o_, s), dq_pair(w1, 8u, o_, s),
                                       dq_pair(w1, 16u, o_, s), dq_pair(w1, 24u, o_, s));
            intel_sub_group_block_write8(&smem_kv[sg][kk][0][0], kvec);
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
      for (uint kk = 0; kk < NDA; ++kk) {
#pragma unroll
        for (uint b = 0; b < NKA; ++b) {
          const uint8 kb = intel_sub_group_block_read8((__local const uint*)&smem_kv[b][kk][0][0]);
          sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk], as_int8(kb), sacc[b]);
        }
      }
#endif
#pragma unroll
      for (uint b = 0; b < NKA; ++b) {
        const uint key = t0 + 16u * b + l;
#if SLIDING
        const bool vis = (key <= bound && key >= lo);
#else
        const bool vis = (key <= bound);
#endif
        sacc[b] = vis ? sacc[b] * SSCALE : (float8)(-INFINITY);
      }

      const float8 tmax = fmax(sacc[0], sacc[1]);
      float8 mnew;
      mnew.s0 = fmax(mx.s0, sub_group_reduce_max(tmax.s0));
      mnew.s1 = fmax(mx.s1, sub_group_reduce_max(tmax.s1));
      mnew.s2 = fmax(mx.s2, sub_group_reduce_max(tmax.s2));
      mnew.s3 = fmax(mx.s3, sub_group_reduce_max(tmax.s3));
      mnew.s4 = fmax(mx.s4, sub_group_reduce_max(tmax.s4));
      mnew.s5 = fmax(mx.s5, sub_group_reduce_max(tmax.s5));
      mnew.s6 = fmax(mx.s6, sub_group_reduce_max(tmax.s6));
      mnew.s7 = fmax(mx.s7, sub_group_reduce_max(tmax.s7));
      const float8 msafe = m_safe(mnew);
      const float8 corr = exp(mx - msafe);

      float8 psum = (float8)(0.0f);
      short8 pa[NKA], pl[NKA];
#define CV_HL(r)                                                            \
  {                                                                         \
    const ushort hb = rne_bf16(p.s##r);                                     \
    pa[b].s##r = as_short(hb);                                              \
    pl[b].s##r = as_short(rne_bf16(p.s##r - bf16f(hb)));                    \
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
      mx = mnew;
#pragma unroll
      for (uint dd = 0; dd < NDA; ++dd) o[dd] *= corr;

#if SLIDING
#pragma unroll
      for (uint dd = 0; dd < NDA; dd += 2) {
        uint vb[32];
        intel_sub_group_2d_block_read_transform_16b_32r16x2c(
            (__global void*)kv_v, kv_w, rows_h, kv_p, (int2)((int)(j * HD + 16u * dd), (int)kr), vb);
#pragma unroll
        for (uint c = 0; c < 2u; ++c)
#pragma unroll
          for (uint ks = 0; ks < 2u; ++ks) {
            const int8 vv = as_int8(vload8(0, vb + c * 16u + 8u * ks));
            o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[ks], vv, o[dd + c]);
            o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[ks], vv, o[dd + c]);
          }
      }
#else
      // Cooperative 2-SG dequant of 32 keys of V into shared 8 KB smem_kv (VNNI-packed via shuffle_xor(1)).
      barrier(CLK_LOCAL_MEM_FENCE);
      {
        const bool odd = (l & 1u) != 0u;
        for (uint h = 0; h < 2u; ++h) {
          uint vw[8];
          intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
              (__global void*)kv_v, kq_w, rows_h, kq_p, (int2)((int)(j * 16u + h * 8u), (int)(kr + 16u * sg)), vw);
          const float vs0 = f16_lo(vso[h * 2u]), vo0 = f16_hi(vso[h * 2u]);
          const float vs1 = f16_lo(vso[h * 2u + 1u]), vo1 = f16_hi(vso[h * 2u + 1u]);
#pragma unroll
          for (uint dloc = 0; dloc < 4u; ++dloc) {
            const uint dd = h * 4u + dloc;
            const float s = dloc < 2u ? vs0 : vs1, o_ = dloc < 2u ? vo0 : vo1;
            const uint w0 = vw[2u * dloc], w1 = vw[2u * dloc + 1u];
            uint pv[8];
#pragma unroll
            for (uint e = 0; e < 8u; ++e) {
              const ushort a = rne_bf16(((float)((w0 >> (4u * e)) & 0xFu) + o_) * s);
              const ushort b_ = rne_bf16(((float)((w1 >> (4u * e)) & 0xFu) + o_) * s);
              const ushort recv = intel_sub_group_shuffle_xor(odd ? a : b_, 1u);
              pv[e] = odd ? ((uint)recv | ((uint)b_ << 16)) : ((uint)a | ((uint)recv << 16));
            }
            vstore8(vload8(0, pv), 0, &smem_kv[sg][dd][0][0] + l * 8u);
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
      for (uint dd = 0; dd < NDA; ++dd) {
#pragma unroll
        for (uint ks = 0; ks < 2u; ++ks) {
          const int8 vmat = as_int8(intel_sub_group_block_read8((__local const uint*)&smem_kv[ks][dd][0][0]));
          o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[ks], vmat, o[dd]);
          o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[ks], vmat, o[dd]);
        }
      }
#endif
    }

#pragma unroll
    for (uint dd = 0; dd < NDA; ++dd) {
      float ov[8];
      vstore8(o[dd], 0, ov);
#pragma unroll
      for (uint r = 0; r < 8u; ++r)
        attn_acc[(((size_t)(h0 + r) * TGT + blk) * M + m) * HD + 16u * dd + l] = ov[r];
    }
    if (l == 0) {
      float mv[8], lv[8];
      vstore8(mx, 0, mv);
      vstore8(lsum, 0, lv);
#pragma unroll
      for (uint r = 0; r < 8u; ++r)
        attn_ms[((size_t)(h0 + r) * TGT + blk) * M + m] = (float2)(mv[r], lv[r]);
    }
  }
}

inline uint reduce_nb(uint pos, uint m) {
#if SLIDING
  const uint bound = pos + m;
  uint nb = (bound - (key_lo(bound) & ~63u)) / 64u + 1u;
#else
  uint nb = (pos + m) / blk_keys(pos + m + 1u) + 1u;
#endif
  return nb > TGT ? TGT : nb;
}

// Common reduction of one head's blocks: loads {m, lsum}, finds global max, computes exp(bmx - gmx) once per block in
// parallel across lanes, then sums weighted lsum and acc with zero branches.
inline float reduce_head(uint h, uint m, uint d, uint nb, __global const float* restrict attn_acc,
                         __global const float2* restrict attn_ms, __local float* hmx, __local float* hsm,
                         __local float* hw) {
  for (uint b = d; b < nb; b += WG) {
    const float2 ms = attn_ms[((size_t)h * TGT + b) * M + m];
    hmx[b] = ms.x;
    hsm[b] = ms.y;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float gmx = -INFINITY;
  for (uint b = 0; b < nb; ++b) gmx = fmax(gmx, hmx[b]);
  for (uint b = d; b < nb; b += WG) hw[b] = hmx[b] > -INFINITY ? exp(hmx[b] - gmx) : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  float sm = 0.0f, acc = 0.0f;
  for (uint b = 0; b < nb; ++b) sm = fma(hsm[b], hw[b], sm);
  __global const float* restrict ap = attn_acc + (((size_t)h * TGT) * M + m) * HD + d;
  const size_t stride = (size_t)M * HD;
  uint b = 0;
  for (; b + 4u <= nb; b += 4u) {
    const float a0 = ap[(size_t)(b + 0u) * stride];
    const float a1 = ap[(size_t)(b + 1u) * stride];
    const float a2 = ap[(size_t)(b + 2u) * stride];
    const float a3 = ap[(size_t)(b + 3u) * stride];
    acc = fma(a0, hw[b + 0u], acc);
    acc = fma(a1, hw[b + 1u], acc);
    acc = fma(a2, hw[b + 2u], acc);
    acc = fma(a3, hw[b + 3u], acc);
  }
  for (; b < nb; ++b) acc = fma(ap[(size_t)b * stride], hw[b], acc);
  return acc / sm;
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_attn_reduce(__global const uint* restrict ctrl, __global const float* restrict attn_acc,
                               __global const float2* restrict attn_ms, __global ushort* restrict attn_out) {
  const uint h = get_group_id(0), m = get_group_id(1), d = get_local_id(0);
  __local float hmx[TGT], hsm[TGT], hw[TGT];
  const uint pos = ctrl[CTRL_POS];
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (m >= n_act) return;
  const float o = reduce_head(h, m, d, reduce_nb(pos, m), attn_acc, attn_ms, hmx, hsm, hw);
  attn_out[(size_t)m * OUT_N + (size_t)h * HD + d] = rne_bf16(o);
}

// Fused attention reduce + output gate + per-head amax (fed into muse_quant_row for the int8 activation).
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void muse_attn_reduce_gate(__global const uint* restrict ctrl, __global const float* restrict attn_acc,
                                    __global const float2* restrict attn_ms, __global const ushort* restrict g,
                                    __global ushort* restrict attn_out, __global float* restrict amax) {
  const uint h = get_group_id(0), m = get_group_id(1), d = get_local_id(0);
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  __local float hmx[TGT], hsm[TGT], hw[TGT], tam[WG / SG];
  const uint pos = ctrl[CTRL_POS];
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (m >= n_act) return;
  const float o = rf(reduce_head(h, m, d, reduce_nb(pos, m), attn_acc, attn_ms, hmx, hsm, hw));
  const size_t idx = (size_t)m * OUT_N + (size_t)h * HD + d;
  const float y = rf(rf(sigmoid_f(bf16f(g[idx]))) * o);
  attn_out[idx] = rne_bf16(y);
  float am = fabs(y);
  for (uint s = SG / 2; s > 0; s >>= 1) am = fmax(am, intel_sub_group_shuffle_down(am, am, s));
  if (lane == 0) tam[sg] = am;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (d == 0) {
    float r = tam[0];
    for (uint i = 1; i < WG / SG; ++i) r = fmax(r, tam[i]);
    amax[(size_t)m * Q_HEADS + h] = r;
  }
}
