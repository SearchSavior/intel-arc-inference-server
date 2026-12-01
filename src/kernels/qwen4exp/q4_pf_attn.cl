// q4_pf_attn.cl - Qwen3.8-Flash-Next's prefill QSA attention for the rows past the dense range - every row
// at a position p >= 2051 of a chunk attends its OWN selection (q4_qsa_select's list: the top 512 blocks expanded and
// the open block's tail, ascending, 2048..2051 positions), so the dense flash (prefill/pf_flash_attn.cl, which the
// walk binds for the rows p <= 2050) does not apply. flash idioms (DPAS bf16 x bf16 -> fp32, the score
// tile with the row in the component and the key in the lane - the A operand of P.V with no data movement - the fp32
// online softmax) carried to a GATHERED key set. One binary per form (kernels::qwen4exp::pf_sparse_attn_variant):
//
//   q4_pf_sparse_attn(Q, Kc, Vc, lists, O, r0, rows)    grid (C - r0, KV_HEADS), WG 32 (2 sub-groups of 16)
//     Q      bf16 [C][24][256]        pf_attn_prep_q16's q (q / k (1 + w) norms, partial RoPE at p)
//     Kc/Vc  bf16 [max_len][2][256]   this layer's cache, rows by position (the chunk's own rows written first)
//     lists  u32 [C][LIST_ROW]        q4_qsa_select's rows at M = C: positions [0, count), count at COUNT_W
//     O      fp32 [24][rows][256]     pf_o's layout (pf_flash_attn's), so pf_attn's gate (pf_attn_gate, the
//                                     _Q24KV2 binary) applies to the dense and the sparse rows alike
//
// **The tile.** Work-group (row r0 + x, kv head j): the row's 12 q heads of kv head j are the DPAS M, padded to 16:
// sub-group 0 owns heads 12 j .. 12 j + 7, sub-group 1 heads 12 j + 8 .. 12 j + 11 and four zero rows (their output is
// never written). A tile is KT list entries, ascending (the reference's masked-row order); lane l of a 16-key atom
// owns list entry t0 + 16 b + l: its position read from the list (entries past the count read entry count - 1 - a
// valid address - and are masked to -INF), its K row 16 dims at a time as the DPAS B operand (8 dwords = the VNNI
// pairs of one key column), S = Q K^T per atom, scaled by 1/16, masked. P.V: the B operand of an atom's 16 keys x 16
// dims is gathered lane by lane (lane = dim, the key pair's two positions broadcast from their lanes), each a
// coalesced 32-byte row segment.
// **The softmax**: online form at fp32 - m_new = max(m, the tile's max), corr =
// exp(m - m_safe), p = exp(s - m_safe) rounded to bf16 as the P.V operand, l = l corr + sum p, O = O corr + P V;
// O / l at the end - natural `exp` (EXP2 0: q4_qsa_attn's decode form, never native_exp). m_safe is 0 while a row
// has seen no key (a row's first tile always holds one: count >= 2048).
// **KV8** (`--kv-cache int8`; the `_KV8` binaries, unset in every other): Q is the ROTATED q
// (kv8.cl's attn_prep_kv8, PF = 1), Kc / Vc the rotated int8 cache with fp16 scales Ks / Vs [max_len][KV_HEADS] (two
// more arguments, last), O still in the rotated basis (pf_attn_gate_kv8 un-rotates it). A key's 16 codes of a dim atom
// are one 16-byte load, each code exactly its bf16 (kv8.cl's kv8_bf4), so S = Q K^T is the integer dot; the score is
// times the key's scale (lane = key), then 1/16. V's codes likewise (the lane's dim of the atom's keys); the key's V
// scale goes into P before its bf16 rounding (pa = rne(p x sv)), the row sum stays sum p - kv8.cl's flash rule. The
// work-group holds all 12 q heads of its kv head, so each gathered row is read and widened once.
//
// **PV_T** (1: every build): P.V as O^T += V^T P^T - the A operand a gathered key's own 8 dims (lane = key: one
// 32-byte load serves two 8-dim blocks), the B operand P^T from local memory (each sub-group's heads' P rows written
// there, VNNI pairs of keys read back as dwords), the accumulators dims x heads (lane = head). Sub-group s then holds
// dims 128 s .. 128 s + 127 of all 16 (12 live) heads, so each gathered V row is read once a work-group, 32 bytes a
// lane, where the gather above (PV_T 0) read it in both sub-groups 2 bytes a lane. The same products and sums in the
// same order (the corrections, then the tile's atoms ascending).
// tests/kernels/qwen4exp_pf_ref.h sparse_attn_fp64 is the default form's walk in fp64 (the cosine >= 0.99999 bar of
// qwen4exp_pf_kernels_test on the card); sparse_row_eager the eager chain. Card only: DPAS and sub-group
// broadcasts / reductions.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#if !defined(KT) || KT % 16 != 0 || KT < 16 || KT > 64
#error "q4_pf_sparse_attn: KT (list entries per tile) is a multiple of 16 in [16, 64]"
#endif
#if !defined(LIST_ROW) || !defined(COUNT_W)
#error "q4_pf_sparse_attn: LIST_ROW and COUNT_W must be defined (kernels::qwen4exp)"
#endif
// a tensor-parallel card's heads (12 q / 1 kv) come in as -DQ4_Q_HEADS / -DQ4_KV_HEADS; unset, one
// card's.
#ifdef Q4_Q_HEADS
#define Q_HEADS Q4_Q_HEADS
#define KV_HEADS Q4_KV_HEADS
#else
#define Q_HEADS 24
#define KV_HEADS 2
#endif
#define GQA 12
#define HD 256
#define SG 16
#define NDA (HD / 16)          /* 16 dim-atoms of O */
#define NKA (KT / 16)          /* key atoms per tile */
#define SSCALE 0.0625f         /* 1 / sqrt(256) */

#include "bf16.h"
#ifndef KV8
#define KV8 0
#endif
#ifndef PV_T
#define PV_T 0
#endif
// **KV8_I8S** (the int8 prompt pass over the int8 cache, `--prefill-backend l0-int8`; the `_KV8_I8S` binaries): Q is
// int8 with QS [C][Q_HEADS] fp32 beside it (kv8.cl's writer under KV8_I8S: each rotated q row and head over its 256
// dims, s = amax / 127), and the scores are int8 DPAS of Q's and K's codes, 32 dims a step, into an int32 sum, then
// ((float(dot) x s_q) x s_k) x 1/16 - Qwen3.8's KV8_I8S rule (kv8.cl). Softmax, P and P.V are KV8's, unchanged.
#ifndef KV8_I8S
#define KV8_I8S 0
#endif
#if KV8_I8S && !KV8
#error "q4_pf_sparse_attn: KV8_I8S scores the int8 cache (KV8)"
#endif
#if KV8
#include "kv8_scheme.h"
#define KV_T char
#if KV8_I8S
#define Q_T char
#define KV8_SCALE_ARGS , __global const ushort* restrict Ks, __global const ushort* restrict Vs, __global const float* restrict QS
#else
#define KV8_SCALE_ARGS , __global const ushort* restrict Ks, __global const ushort* restrict Vs
#endif
// An int8 as its exact bf16 bits; four codes as two bf16 pairs (kv8.cl's kv8_bf / kv8_bf4).
inline uint kv8_bf(char c) { return as_uint((float)c) >> 16; }
inline uint2 kv8_bf4(uint w) {
  const char4 c = as_char4(w);
  return (uint2)(kv8_bf(c.s0) | (kv8_bf(c.s1) << 16), kv8_bf(c.s2) | (kv8_bf(c.s3) << 16));
}
// 16 codes (one key's dim atom) as the DPAS B operand's 8 bf16 pairs
inline uint8 kv8_atom(__global const char* p) {
  const uint4 w = vload4(0, (__global const uint*)p);
  return (uint8)(kv8_bf4(w.s0), kv8_bf4(w.s1), kv8_bf4(w.s2), kv8_bf4(w.s3));
}
#else
#define KV_T ushort
#define KV8_SCALE_ARGS
#endif
#ifndef Q_T
#define Q_T ushort
#endif
#if KV8
#define V_ROW8(p, d) kv8_atom8(Vc + ((size_t)(p) * KV_HEADS + j) * HD + (d))
// 8 codes as 4 bf16 pairs
inline uint4 kv8_atom8(__global const char* p) {
  const uint2 w = vload2(0, (__global const uint*)p);
  return (uint4)(kv8_bf4(w.s0), kv8_bf4(w.s1));
}
#else
#define V_ROW8(p, d) vload4(0, (__global const uint*)(Vc + ((size_t)(p) * KV_HEADS + j) * HD + (d)))
#endif
// component i of a float8 (i uniform per lane, not per sub-group)
inline float comp8(float8 v, uint i) {
  return i == 0 ? v.s0 : i == 1 ? v.s1 : i == 2 ? v.s2 : i == 3 ? v.s3 : i == 4 ? v.s4 : i == 5 ? v.s5 : i == 6 ? v.s6 : v.s7;
}
inline float score_of(float dot) {
  return dot * SSCALE;
}
inline float8 m_safe(float8 m) { return select(m, (float8)(0.0f), isequal(m, (float8)(-INFINITY))); }

__attribute__((reqd_work_group_size(2 * SG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void q4_pf_sparse_attn(__global const Q_T* restrict Q, __global const KV_T* restrict Kc,
                                __global const KV_T* restrict Vc, __global const uint* restrict lists,
                                __global float* restrict O, uint r0, uint rows KV8_SCALE_ARGS) {
  const uint s = get_sub_group_id(), l = get_sub_group_local_id();
  const uint m = r0 + get_group_id(0);                 // the chunk's row
  const uint j = get_group_id(1);                      // kv head
  const uint hb = j * GQA + 8u * s;                    // the sub-group's first q head
  const uint nh = s == 0 ? 8u : GQA - 8u;              // its live heads (8, 4)
  __global const uint* restrict list = lists + (size_t)m * LIST_ROW;
  const uint count = list[COUNT_W];

#if PV_T
  // o[mb] component r = dim 128 s + 8 mb + r, lane = head j GQA + lane (lanes past GQA: the zero-padded rows)
#define NMB (HD / 2 / 8)
  float8 o[NMB];
#pragma unroll
  for (uint mb = 0; mb < NMB; ++mb) o[mb] = (float8)(0.0f);
  __local ushort Ps[2][16][KT];   // [tile parity][head row 8 s + r][list entry]: P as the B operand's source
  __local float Cs[2][16];        // [tile parity][head row]: the tile's correction
  __local float Ls[16];           // the rows' sums at the end
#else
  float8 o[NDA];
#pragma unroll
  for (uint dd = 0; dd < NDA; ++dd) o[dd] = (float8)(0.0f);
#endif
  float8 mrow = (float8)(-INFINITY), lsum = (float8)(0.0f);

#if KV8
  // a key's dims 16 kk .. 16 kk + 15 as 8 bf16 pairs from one 16-byte load; its K scale into the scores' lane
#define K_ATOM(p, kk) kv8_atom(Kc + ((size_t)(p) * KV_HEADS + j) * HD + 16u * (kk))
#define K_SCALE(b) sacc[b] *= kv8_f16f(Ks[(size_t)kp[b] * KV_HEADS + j]);
#define V_ELT(c) kv8_bf(c)
#else
#define K_ATOM(p, kk) vload8(0, (__global const uint*)(Kc + ((size_t)(p) * KV_HEADS + j) * HD + 16u * (kk)))
#define K_SCALE(b)
#define V_ELT(c) (c)
#endif
  // Q as the DPAS A operand for dims 16 kk .. 16 kk + 15: component r = head hb + r (zero past nh), lane = the dim.
#define Q_ATOM(kk, qa)                                                                       \
  {                                                                                          \
    ushort t_[8];                                                                            \
    _Pragma("unroll") for (uint r = 0; r < 8; ++r)                                           \
      t_[r] = r < nh ? Q[((size_t)m * Q_HEADS + hb + r) * HD + 16u * (kk) + l] : (ushort)0;  \
    qa = as_short8(vload8(0, t_));                                                           \
  }
#if KV8_I8S
  // the sub-group's heads' q scales (component r = head hb + r; 0 past nh, whose rows are never written)
  float8 qsr;
  {
    float t_[8];
#pragma unroll
    for (uint r = 0; r < 8; ++r) t_[r] = r < nh ? QS[(size_t)m * Q_HEADS + hb + r] : 0.0f;
    qsr = vload8(0, t_);
  }
  // Q's int8 A operand for dims 32 kk .. 32 kk + 31: component r = head hb + r, lane l = dims 32 kk + 2 l, + 1; K's B
  // operand a key's 32 codes (lane = key, 8 words of 4 codes, the lowest dim low), one 32-byte load
#define DOTS()                                                                               \
  int8 iacc[NKA];                                                                            \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) iacc[b] = (int8)(0);                      \
  for (uint kk = 0; kk < HD / 32u; ++kk) {                                                   \
    ushort t_[8];                                                                            \
    _Pragma("unroll") for (uint r = 0; r < 8; ++r)                                           \
      t_[r] = r < nh ? ((__global const ushort*)(Q + ((size_t)m * Q_HEADS + hb + r) * HD + 32u * kk))[l] : (ushort)0; \
    const short8 qa = as_short8(vload8(0, t_));                                              \
    _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                       \
      const uint8 kb = vload8(0, (__global const uint*)(Kc + ((size_t)kp[b] * KV_HEADS + j) * HD + 32u * kk)); \
      iacc[b] = intel_sub_group_i8_i8_matrix_mad_k32(qa, as_int8(kb), iacc[b]);              \
    }                                                                                        \
  }                                                                                          \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) sacc[b] = convert_float8(iacc[b]) * qsr;
#else
#define DOTS()                                                                               \
  for (uint kk = 0; kk < NDA; ++kk) {                                                        \
    short8 qa;                                                                               \
    Q_ATOM(kk, qa)                                                                           \
    _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                       \
      const uint8 kb = K_ATOM(kp[b], kk);                                                    \
      sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, as_int8(kb), sacc[b]);          \
    }                                                                                        \
  }
#endif
  // The tile's scores: sacc[b] component r = head r, lane = list entry t0 + 16 b + l (its position kp[b]).
#define SCORES(t0)                                                                           \
  uint kp[NKA];                                                                              \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b)                                           \
    kp[b] = list[min((t0) + 16u * b + l, count - 1u)];                                       \
  float8 sacc[NKA];                                                                          \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) sacc[b] = (float8)(0.0f);                 \
  DOTS()                                                                                     \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                         \
    const bool live = (t0) + 16u * b + l < count;                                            \
    K_SCALE(b)                                                                               \
    sacc[b].s0 = live ? score_of(sacc[b].s0) : -INFINITY;                                    \
    sacc[b].s1 = live ? score_of(sacc[b].s1) : -INFINITY;                                    \
    sacc[b].s2 = live ? score_of(sacc[b].s2) : -INFINITY;                                    \
    sacc[b].s3 = live ? score_of(sacc[b].s3) : -INFINITY;                                    \
    sacc[b].s4 = live ? score_of(sacc[b].s4) : -INFINITY;                                    \
    sacc[b].s5 = live ? score_of(sacc[b].s5) : -INFINITY;                                    \
    sacc[b].s6 = live ? score_of(sacc[b].s6) : -INFINITY;                                    \
    sacc[b].s7 = live ? score_of(sacc[b].s7) : -INFINITY;                                    \
  }
#define ROWMAX()                                                                             \
  float8 tmax = (float8)(-INFINITY);                                                         \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) tmax = fmax(tmax, sacc[b]);               \
  float8 mnew;                                                                               \
  mnew.s0 = fmax(mrow.s0, sub_group_reduce_max(tmax.s0));                                    \
  mnew.s1 = fmax(mrow.s1, sub_group_reduce_max(tmax.s1));                                    \
  mnew.s2 = fmax(mrow.s2, sub_group_reduce_max(tmax.s2));                                    \
  mnew.s3 = fmax(mrow.s3, sub_group_reduce_max(tmax.s3));                                    \
  mnew.s4 = fmax(mrow.s4, sub_group_reduce_max(tmax.s4));                                    \
  mnew.s5 = fmax(mrow.s5, sub_group_reduce_max(tmax.s5));                                    \
  mnew.s6 = fmax(mrow.s6, sub_group_reduce_max(tmax.s6));                                    \
  mnew.s7 = fmax(mrow.s7, sub_group_reduce_max(tmax.s7));                                    \
  const float8 msafe = m_safe(mnew);
#define ROWSUM(psum, rsum)                                                                   \
  float8 rsum;                                                                               \
  rsum.s0 = sub_group_reduce_add(psum.s0); rsum.s1 = sub_group_reduce_add(psum.s1);          \
  rsum.s2 = sub_group_reduce_add(psum.s2); rsum.s3 = sub_group_reduce_add(psum.s3);          \
  rsum.s4 = sub_group_reduce_add(psum.s4); rsum.s5 = sub_group_reduce_add(psum.s5);          \
  rsum.s6 = sub_group_reduce_add(psum.s6); rsum.s7 = sub_group_reduce_add(psum.s7);
#define TO_BF16(pa, p)                                                                       \
  pa.s0 = as_short(rne_bf16(p.s0)); pa.s1 = as_short(rne_bf16(p.s1));                        \
  pa.s2 = as_short(rne_bf16(p.s2)); pa.s3 = as_short(rne_bf16(p.s3));                        \
  pa.s4 = as_short(rne_bf16(p.s4)); pa.s5 = as_short(rne_bf16(p.s5));                        \
  pa.s6 = as_short(rne_bf16(p.s6)); pa.s7 = as_short(rne_bf16(p.s7));
  // O += P V for one tile: A = pa[b] (heads x 16 keys), B = V (16 keys x 16 dims, VNNI) gathered - lane = the dim,
  // dword i = the values of the atom's keys 2i and 2i + 1 (their positions broadcast from lanes 2i, 2i + 1).
#define PV()                                                                                 \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                         \
    uint kq[SG];                                                                             \
    _Pragma("unroll") for (uint i = 0; i < SG; ++i) kq[i] = sub_group_broadcast(kp[b], i);   \
    for (uint dd = 0; dd < NDA; ++dd) {                                                      \
      uint vb[8];                                                                            \
      _Pragma("unroll") for (uint i = 0; i < 8; ++i) {                                       \
        const uint lo = V_ELT(Vc[((size_t)kq[2 * i] * KV_HEADS + j) * HD + 16u * dd + l]);   \
        const uint hi = V_ELT(Vc[((size_t)kq[2 * i + 1] * KV_HEADS + j) * HD + 16u * dd + l]); \
        vb[i] = lo | (hi << 16);                                                             \
      }                                                                                      \
      o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[b], as_int8(vload8(0, vb)), o[dd]); \
    }                                                                                        \
  }

#if PV_T
  // the tile's P rows of this sub-group's heads into Ps[t] (lane = entry), its corrections into Cs[t]; after the
  // barrier each sub-group's half of the dims: o *= corr (lane = head), then o += V^T P^T an atom at a time
#define PV_T_TILE(t)                                                                                    \
  {                                                                                                     \
    _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                                  \
      const ushort8 pw = as_ushort8(pa[b]);                                                             \
      Ps[t][8 * s + 0][16 * b + l] = pw.s0; Ps[t][8 * s + 1][16 * b + l] = pw.s1;                     \
      Ps[t][8 * s + 2][16 * b + l] = pw.s2; Ps[t][8 * s + 3][16 * b + l] = pw.s3;                     \
      Ps[t][8 * s + 4][16 * b + l] = pw.s4; Ps[t][8 * s + 5][16 * b + l] = pw.s5;                     \
      Ps[t][8 * s + 6][16 * b + l] = pw.s6; Ps[t][8 * s + 7][16 * b + l] = pw.s7;                     \
    }                                                                                                   \
    if (l < 8) Cs[t][8 * s + l] = comp8(corr, l);                                                       \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                       \
    const float cl = Cs[t][l];                                                                          \
    _Pragma("unroll") for (uint mb = 0; mb < NMB; ++mb) o[mb] *= cl;                                    \
    _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                                  \
      const int8 pb = as_int8(vload8(0, (__local const uint*)&Ps[t][l][16 * b]));                       \
      _Pragma("unroll") for (uint q = 0; q < NMB / 2; ++q) {                                            \
        const uint4 v0 = V_ROW8(kp[b], 128u * s + 16u * q), v1 = V_ROW8(kp[b], 128u * s + 16u * q + 8u); \
        o[2 * q] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(v0), pb, o[2 * q]);              \
        o[2 * q + 1] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(v1), pb, o[2 * q + 1]);      \
      }                                                                                                 \
    }                                                                                                   \
  }
  uint tp = 0;
#endif
  for (uint t0 = 0; t0 < count; t0 += KT) {
    SCORES(t0)
    ROWMAX()
    const float8 corr = exp(mrow - msafe);       // mrow = -INF before a row's first key: exp(-INF) = 0
    float8 psum = (float8)(0.0f);
    short8 pa[NKA];
#pragma unroll
    for (uint b = 0; b < NKA; ++b) {
      const float8 p = exp(sacc[b] - msafe);     // masked: exp(-INF) = 0
      psum += p;
#if KV8
      const float8 pv = p * kv8_f16f(Vs[(size_t)kp[b] * KV_HEADS + j]);
      TO_BF16(pa[b], pv)
#else
      TO_BF16(pa[b], p)
#endif
    }
    ROWSUM(psum, rsum)
    lsum = lsum * corr + rsum;
    mrow = mnew;
#if PV_T
    PV_T_TILE(tp)
    tp ^= 1u;
#else
#pragma unroll
    for (uint dd = 0; dd < NDA; ++dd) o[dd] *= corr;
    PV()
#endif
  }
#undef Q_ATOM
#undef SCORES
#undef DOTS
#undef ROWMAX
#undef ROWSUM
#undef TO_BF16
#undef PV
#undef K_ATOM
#undef K_SCALE
#undef V_ELT

#if PV_T
#undef PV_T_TILE
  // The epilogue: O[h][m][128 s + 8 mb + r], h = j GQA + lane for the live heads (lane < GQA)
  if (l < 8) Ls[8 * s + l] = comp8(lsum, l);
  barrier(CLK_LOCAL_MEM_FENCE);
  const float L = Ls[l];
  if (l < GQA)
#pragma unroll
    for (uint mb = 0; mb < NMB; ++mb) {
      const float8 w = count != 0u ? o[mb] / L : (float8)(0.0f);
      vstore8(w, 0, O + ((size_t)(j * GQA + l) * rows + m) * HD + 128u * s + 8u * mb);
    }
#else
  // The epilogue: O[h][m][16 dd + lane], h = hb + r for the sub-group's live heads.
#pragma unroll
  for (uint dd = 0; dd < NDA; ++dd) {
    // An empty list (count 0 - q4_qsa_select never writes one: count >= 2048) ran no tile: O 0, not 0 / 0.
    const float8 w = count != 0u ? o[dd] / lsum : (float8)(0.0f);
    float wv[8];
    vstore8(w, 0, wv);
    for (uint r = 0; r < nh; ++r) {
      const float v = wv[r];
      O[((size_t)(hb + r) * rows + m) * HD + 16u * dd + l] = v;
    }
  }
#endif
}
