// muse_pf_attn.cl - Muse Glimmer 1.5's prompt-pass attention: flash attention at head_dim 128, 32 q / 2 kv heads
// (GQA 16), the two layer kinds, no gate here (muse_prep.cl's muse_gate_q applies it after the rounding):
//
//   muse_pf_flash_attn(q, kv_k, kv_v, out, pos, C)   grid (ceil(C / RPW), KV_HEADS, GQA / HPW), 256 GRF
//     q      fp32 [PF_C][Q_HEADS][128]   muse_attn_prep's q at M = PF_C (bf16 values: the head norm, the query scale,
//                                       RoPE in a sliding layer)
//     kv_k   bf16 [rows][KV_HEADS][128]  this layer's keys: SLIDING the ring (key k at row k & (RING - 1)), else the
//     kv_v                              cache (key k at row k); the chunk's own rows were written by muse_attn_prep
//     out    bf16 [C][Q_HEADS x 128]     rne(o / l)
//
// **The window** (WINDOW keys INCLUDING the query). Row t of a chunk at `pos` sits at p = pos + t and sees keys k with
// k <= p and, SLIDING, k > p - WINDOW - some from the ring (positions before pos, the previous chunks' writes) and some
// from this chunk. A sub-group's 8 rows start at p0 = pos + r0; its key tiles run from KT x floor(max(0, p0 - (WINDOW -
// 1)) / KT) (SLIDING; 0 for a global layer) up to its last row: ABSOLUTE multiples of KT, and RING % KT == 0, so every
// tile is KT contiguous ring rows and no 2D block read crosses the ring's end. A chunk of PF_C rows needs keys
// [pos - (WINDOW - 1), pos + PF_C - 1], which the ring holds when RING >= PF_C + WINDOW - 1: this chunk's writes never
// overwrite a key one of its rows still reads.
//
// **A wholly masked tile adds exact zeros.** Every tile a row walks lies within its group's span, but a row's FIRST
// tile may hold none of ITS keys (the group's first row reaches further back): the online softmax runs with m_safe =
// (m_new == -INF ? 0 : m_new), so such a tile leaves (m, l, o) exactly as they were (corr = exp(-INF) = 0 on zeros,
// p = exp(-INF) = 0); once a key was seen the update is the plain flash update. So a row's result depends on the tiles
// that hold its keys - a function of its ABSOLUTE position alone, whatever chunk or row group it rides in.
//
// **The flash walk:** a sub-group owns 8 query rows of one head; O is NDA float8 (8 rows x 128 dims) in registers; S
// for one KV tile is KT/16 float8 with the row in the component and the key in the lane - the bf16 DPAS A-operand
// layout, so P goes to P·V with no data movement; K^T through the transposed 32-bit 2D read, V through the
// VNNI-transform read; the fp32 online softmax; P as two bf16 halves (hi = rne(p), lo = rne(p - hi): p to ~16 bits)
// for P·V; q read from the prep's fp32 rows once (a row past C reads row C - 1: finite, never written); the scale
// 1 / sqrt(128).
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#ifndef KT
#error "muse_pf_attn: KT (KV positions per tile, a multiple of 32) must be defined"
#endif
#if KT % 32
#error "muse_pf_attn: KT must be a multiple of 32 (the P·V loop takes key atoms in pairs)"
#endif
#if !defined(RPW) || RPW % 8
#error "muse_pf_attn: RPW (rows per work-group per head) must be a multiple of 8"
#endif
#if !defined(Q_HEADS) || !defined(KV_HEADS) || !defined(HPW)
#error "muse_pf_attn: Q_HEADS, KV_HEADS and HPW must be defined"
#endif
#if Q_HEADS % KV_HEADS != 0 || (Q_HEADS / KV_HEADS) % HPW != 0
#error "muse_pf_attn: q-heads must be a multiple of kv-heads, and the GQA group of HPW"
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
#define GQA (Q_HEADS / KV_HEADS)
#define SG 16
#define HD 128
#define NDA (HD / 16)                  /* 8 dim-atoms of O */
#define NKA (KT / 16)                  /* key atoms of S per tile */
#define SGS (HPW * RPW / 8)            /* sub-groups per work-group */
#define SSCALE 0.08838834764831845f    /* 1 / sqrt(128), as fp32 (the reference's d ** -0.5) */
#define SCORE_SCALE SSCALE

#include "bf16.h"
// One score as the walk uses it: the fp32 dot, scaled.
inline float score_of(float dot) { return dot * SCORE_SCALE; }
// The online softmax's reference point: m itself, or 0 while a row has seen no key (m = -INF).
inline float8 m_safe(float8 m) { return select(m, (float8)(0.0f), isequal(m, (float8)(-INFINITY))); }

__attribute__((reqd_work_group_size(SG * SGS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void muse_pf_flash_attn(__global const float* restrict Q, __global const ushort* restrict Kc,
                                 __global const ushort* restrict Vc, __global ushort* restrict out, uint pos, uint C) {
  const uint s = get_sub_group_id(), l = get_sub_group_local_id();
  const uint j = get_group_id(1);                                       // kv head
  const uint h = j * GQA + get_group_id(2) * HPW + s / (RPW / 8u);      // q head
  const uint r0 = get_group_id(0) * RPW + 8u * (s % (RPW / 8u));        // first of 8 rows
  if (r0 >= C) return;                                                  // no barriers below
  const uint depth = pos + C;
  const uint p0 = pos + r0;                                             // the group's first position
#if SLIDING
  const int rows_h = RING;                                              // the ring's rows
  const uint tstart = p0 > (uint)(WINDOW - 1) ? (p0 - (uint)(WINDOW - 1)) / KT * KT : 0u;
#define KROW(t) ((t) & (uint)(RING - 1))
#else
  const int rows_h = (int)depth;                                        // rows past depth read as zero
  const uint tstart = 0u;
#define KROW(t) (t)
#endif
  const int kt_w = KV_HEADS * HD * 2, kt_p = KV_HEADS * HD * 2;
  const int v_w = KV_HEADS * HD * 2, v_p = KV_HEADS * HD * 2;

  // Q, 8 rows x 128 dims as NDA A operands: qa[kk].s_r = q[r0 + r][h][16 kk + lane].
  short8 qa[NDA];
#pragma unroll
  for (uint kk = 0; kk < NDA; ++kk) {
    ushort t[8];
#pragma unroll
    for (uint r = 0; r < 8; ++r) {
      const uint row = min(r0 + r, C - 1u);
      t[r] = rne_bf16(Q[((size_t)row * Q_HEADS + h) * HD + 16u * kk + l]);
    }
    qa[kk] = as_short8(vload8(0, t));
  }

  float8 o[NDA];
#pragma unroll
  for (uint dd = 0; dd < NDA; ++dd) o[dd] = (float8)(0.0f);
  float8 m = (float8)(-INFINITY), lsum = (float8)(0.0f);
  const uint last = min(depth, p0 + 8u);                // keys this SG's rows can see

  // The score tile at absolute key t0: S = Q K^T over KT keys, scored (score_of) and masked. Component
  // r = row r0 + r; lane = key t0 + 16 b + lane; the 2D read at ring row KROW(t0) + 16 b.
#define MUSE_SCORES(t0)                                                                      \
  float8 sacc[NKA];                                                                         \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) sacc[b] = (float8)(0.0f);                \
  _Pragma("unroll") for (uint kk = 0; kk < NDA; ++kk)                                       \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                        \
    uint kb[8];                                                                             \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c(                                    \
        (__global void*)Kc, kt_w, rows_h, kt_p,                                             \
        (int2)((int)((j * HD + 16u * kk) / 2u), (int)(KROW(t0) + 16u * b)), kb);            \
    sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk], as_int8(vload8(0, kb)), sacc[b]); \
  }                                                                                         \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                        \
    const uint key = (t0) + 16u * b + l;                                                    \
    MUSE_MASK(0) MUSE_MASK(1) MUSE_MASK(2) MUSE_MASK(3) MUSE_MASK(4) MUSE_MASK(5) MUSE_MASK(6) MUSE_MASK(7) \
  }
#if SLIDING
#define MUSE_VISIBLE(r) (key <= p0 + r && key < depth && key + (uint)WINDOW > p0 + r)
#else
#define MUSE_VISIBLE(r) (key <= p0 + r && key < depth)
#endif
#define MUSE_MASK(r) sacc[b].s##r = MUSE_VISIBLE(r) ? score_of(sacc[b].s##r) : -INFINITY;

  // The default path's P·V: P = hi + lo, both bf16 (hi = rne(p), lo = rne(p - hi): p to ~16 bits), each V
  // tile read once and multiplied by both halves - fp32 P to within 2^-17 of each p instead of bf16's 2^-9.
#define MUSE_PV_HL(t0)                                                                       \
  _Pragma("unroll") for (uint b = 0; b < NKA; b += 2)                                       \
  _Pragma("unroll") for (uint dd = 0; dd < NDA; dd += 2) {                                  \
    uint vb[32];                                                                            \
    intel_sub_group_2d_block_read_transform_16b_32r16x2c(                                   \
        (__global void*)Vc, v_w, rows_h, v_p, (int2)((int)(j * HD + 16u * dd), (int)(KROW(t0) + 16u * b)), vb); \
    _Pragma("unroll") for (uint c = 0; c < 2u; ++c)                                         \
    _Pragma("unroll") for (uint ks = 0; ks < 2u; ++ks) {                                    \
      const int8 vv = as_int8(vload8(0, vb + c * 16u + 8u * ks));                           \
      o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[b + ks], vv, o[dd + c]);      \
      o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[b + ks], vv, o[dd + c]);      \
    }                                                                                       \
  }

#define MUSE_ROWMAX()                                                                        \
  float8 tmax = (float8)(-INFINITY);                                                        \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) tmax = fmax(tmax, sacc[b]);              \
  float8 mnew;                                                                              \
  mnew.s0 = fmax(m.s0, sub_group_reduce_max(tmax.s0));                                      \
  mnew.s1 = fmax(m.s1, sub_group_reduce_max(tmax.s1));                                      \
  mnew.s2 = fmax(m.s2, sub_group_reduce_max(tmax.s2));                                      \
  mnew.s3 = fmax(m.s3, sub_group_reduce_max(tmax.s3));                                      \
  mnew.s4 = fmax(m.s4, sub_group_reduce_max(tmax.s4));                                      \
  mnew.s5 = fmax(m.s5, sub_group_reduce_max(tmax.s5));                                      \
  mnew.s6 = fmax(m.s6, sub_group_reduce_max(tmax.s6));                                      \
  mnew.s7 = fmax(m.s7, sub_group_reduce_max(tmax.s7));                                      \
  const float8 msafe = m_safe(mnew);
#define MUSE_ROWSUM(psum, rsum)                                                              \
  float8 rsum;                                                                              \
  rsum.s0 = sub_group_reduce_add(psum.s0); rsum.s1 = sub_group_reduce_add(psum.s1);         \
  rsum.s2 = sub_group_reduce_add(psum.s2); rsum.s3 = sub_group_reduce_add(psum.s3);         \
  rsum.s4 = sub_group_reduce_add(psum.s4); rsum.s5 = sub_group_reduce_add(psum.s5);         \
  rsum.s6 = sub_group_reduce_add(psum.s6); rsum.s7 = sub_group_reduce_add(psum.s7);
#define MUSE_CV_HL(r)                                                                        \
  {                                                                                         \
    const ushort hb = rne_bf16(p.s##r);                                                     \
    pa[b].s##r = as_short(hb);                                                              \
    pl[b].s##r = as_short(rne_bf16(p.s##r - bf16f(hb)));                                    \
  }

  // The online softmax, P = exp(s - m) as hi + lo bf16 halves for P·V (MUSE_PV_HL), O / l last. (A single bf16 P,
  // 2^-9 a weight against the fp32 l, measured off the fp32-P decode attention on another model's real checkpoint:
  // its layer-16 attention rows at cosine 0.974; the halves 0.995, for 3 % of the pass.)
  for (uint t0 = tstart; t0 < last; t0 += KT) {
    MUSE_SCORES(t0)
    MUSE_ROWMAX()
    const float8 corr = exp(m - msafe);          // m = -INF before a row's first key: exp(-INF) = 0
    float8 psum = (float8)(0.0f);
    short8 pa[NKA], pl[NKA];
#pragma unroll
    for (uint b = 0; b < NKA; ++b) {
      const float8 p = exp(sacc[b] - msafe);     // masked: exp(-INF) = 0 (hi and lo both 0)
      psum += p;
      MUSE_CV_HL(0) MUSE_CV_HL(1) MUSE_CV_HL(2) MUSE_CV_HL(3) MUSE_CV_HL(4) MUSE_CV_HL(5) MUSE_CV_HL(6) MUSE_CV_HL(7)
    }
    MUSE_ROWSUM(psum, rsum)
    lsum = lsum * corr + rsum;
    m = mnew;
#pragma unroll
    for (uint dd = 0; dd < NDA; ++dd) o[dd] *= corr;
    MUSE_PV_HL(t0)
  }
#undef MUSE_SCORES
#undef MUSE_VISIBLE
#undef MUSE_MASK
#undef MUSE_PV_HL
#undef MUSE_ROWMAX
#undef MUSE_ROWSUM
#undef MUSE_CV_HL
#undef KROW

  // The epilogue: per element (row r0 + r, dim 16 dd + lane), bf16 [C][Q_HEADS x 128].
#pragma unroll
  for (uint dd = 0; dd < NDA; ++dd) {
    const float8 w = o[dd] / lsum;
    float wv[8];
    vstore8(w, 0, wv);
    for (uint r = 0; r < 8; ++r) {
      const uint row = r0 + r;
      if (row >= C) break;
      out[((size_t)row * Q_HEADS + h) * HD + 16u * dd + l] = rne_bf16(wv[r]);
    }
  }
}
