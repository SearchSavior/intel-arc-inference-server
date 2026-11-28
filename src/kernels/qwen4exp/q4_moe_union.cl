// q4_moe_union.cl - Qwen3.8-Flash-Next's 11-slot MoE block at a verify's M rows
// with each distinct expert read ONCE for every row that chose it, and the shared expert once for all M rows - bitwise
// q4_moe.cl's per-row form at the same M (the same products in the same order per row; only who reads the weights
// changes). Ported from the cancelled Bolt's nb_moe_union.cl (git e7937cec^) to gated SiLU experts. The two entry
// points keep q4_moe.cl's names, arguments and grids (the down's work-group is 16 x 11 at any DN_KS:
// kernels::qwen4exp::moe_down_union_wg), so a list binds this binary in place of the per-row one:
//
//   q4_moe_gate_up(route, x, w_gu, w_sh_gu, h)     grid (11 x NT_UP / 4, M), WG 64 x UP_KS
//   q4_moe_down(route, h, w_dn, w_sh_dn, y [, land, ctr])   grid (HIDDEN / 16, M), WG 16 x 11 (q4_moe.cl's: x DN_KS)
// (MOE_TP_PART: q4_moe.cl's q4_moe_finish is bound from the per-row binary; this file has no finish.)
// (UNION_COUNT, test-only: both entries take a last argument `cnt` u32 [2][MOE_E + 1] and add one per read of an
// expert's tiles - gate||up cnt[e] once a work-group (the shared expert at cnt[MOE_E]), down cnt[MOE_E + 1 + e] once a
// (work-group, K slice); tests/kernels/qwen4exp_moe_union_test.cc proves each chosen expert is read once a verify.)
//
// **The union schedule** (every sub-group derives it alone, in registers, from the M route rows - no host step, no
// extra launch, no SLM): the M x 10 (row, slot) pairs, pair p = row x 10 + slot, their ids clamped as q4_moe.cl does;
// a pair's owner is the first pair with its id; the distinct experts are ranked in the order of their first pairs; an
// expert's pairs are taken in row order. Set 0 is the shared expert (all M rows), set s >= 1 the expert of rank s - 1.
//   gate||up  work-group (set, blk): set = group y x 11 + group x / (NT_UP / 4) (11 M sets >= 10 M + 1), the sets past
//             the union exit at once; the 4 n-tiles of blk over all of K, each weight tile and scale loaded once a
//             k-group and each pair's own tile_dot chain against its row; h[row][slot] as q4_moe_gate_up writes it.
//   down      work-group (n_tile, 0) does the whole n-tile for every row (the work-groups of rows 1.. exit at once):
//             sub-group s takes the sets s, s + 11, ... over every K slice, each pair's partial into SLM, then each
//             row's K-slice tree and q4_moe_down's epilogue (the combine; under MOE_TP_PART each slot's fp32 partial
//             and the send of the M chunks (n_tile, m) of this n-tile to the peer, tp_send's protocol per chunk).
// The weights are found only through Q4_EXPERT_GU / Q4_EXPERT_DN (q4_moe.cl's pair, the _TBL table row form included),
// so an expert in pinned host memory is read once over the link too.
#pragma OPENCL FP_CONTRACT OFF

#ifndef M
#error "q4_moe_union: M (the verify's rows) must be defined"
#endif
#define SG 16
#define GROUP 64
#define TILE_U32 136                /* layout 1: 128 u32 of nibbles + 8 u32 of f16 scales */
#define RW 32                       /* route row words (kernels::qwen4exp::route::kWords) */
#define R_IDS 0
#define R_W 16
#define R_SG 26

#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define Q4_SG16 __attribute__((intel_reqd_sub_group_size(SG)))

#include "bf16.h"
inline float rf(float f) { return bf16f(rne_bf16(f)); }
// q4_moe.cl's exp_torch / silu_t, verbatim.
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
inline float silu_t(float x) { return x / (1.0f + exp_torch(-x)); }

#if !defined(MOE_E) || !defined(MOE_K) || !defined(HIDDEN) || !defined(INTER) || !defined(UP_KS) || !defined(DN_KS) || \
    !defined(SHARED_BF16)
#error "q4_moe_union: MOE_E, MOE_K, HIDDEN, INTER, UP_KS, DN_KS and SHARED_BF16 must be defined"
#endif
#if SHARED_BF16
#error "q4_moe_union: the shared expert is int4 layout-1 blocks (SHARED_BF16 0); the bf16 one is q4_moe.cl's at M = 1"
#endif
#if MOE_K < 1 || MOE_K > 15 || M < 1 || M > 8
#error "q4_moe_union: MOE_K is 1..15 (the route row's ids), M 1..8"
#endif
#define SLOTS (MOE_K + 1)
#define SHARED_SLOT MOE_K
#define NPAIR (M * MOE_K)           /* the routed (row, slot) pairs of one verify */
#define G_UP (HIDDEN / GROUP)
#define NT_UP (2 * INTER / SG)
#define UP_BLK_U32 ((size_t)NT_UP * G_UP * TILE_U32)
#define G_DN (INTER / GROUP)
#define NT_DN (HIDDEN / SG)
#define DN_BLK_U32 ((size_t)NT_DN * G_DN * TILE_U32)
#define WG_UP (4 * SG * UP_KS)
#define WG_DN (SG * SLOTS)        /* the down: a sub-group a set, every K slice (one wave on the card) */
#if HIDDEN % GROUP != 0 || INTER % 32 != 0 || INTER % GROUP != 0 || HIDDEN % SG != 0
#error "q4_moe_union: HIDDEN and INTER must be whole k-groups, INTER whole 32-column gate||up pairs"
#endif
#if (UP_KS & (UP_KS - 1)) != 0 || G_UP % UP_KS != 0 || (DN_KS & (DN_KS - 1)) != 0 || G_DN % DN_KS != 0
#error "q4_moe_union: UP_KS / DN_KS must be powers of two dividing the k-groups"
#endif

// ---- the expert address: q4_moe.cl's pair, repeated (no kernel #includes another .cl) ---------------------------
#if Q4_EXPERT_TABLE
#define Q4_EXPERT_GU(base, id) ((__global const uint*)(intptr_t)((__global const ulong*)(base))[(id)])
#define Q4_EXPERT_DN(base, id) ((__global const uint*)(intptr_t)((__global const ulong*)(base))[(id)])
#else
#define Q4_EXPERT_GU(base, id) ((base) + (size_t)(id) * UP_BLK_U32)
#define Q4_EXPERT_DN(base, id) ((base) + (size_t)(id) * DN_BLK_U32)
#endif

#ifdef UNION_COUNT
#define CNT_ARG , __global volatile uint* restrict cnt
#else
#define CNT_ARG
#endif

// q4_moe.cl's load_tile8, verbatim (its dot8 is unrolled into tile_dot_rows below).
inline void load_tile8(const __global uint* restrict tile, uint lane, uint* wv) {
  (void)lane;
  const uint8 b = intel_sub_group_block_read8(tile);
  wv[0] = b.s0; wv[1] = b.s1; wv[2] = b.s2; wv[3] = b.s3;
  wv[4] = b.s4; wv[5] = b.s5; wv[6] = b.s6; wv[7] = b.s7;
}
// q4_moe.cl's tile_dot over nr rows at once: the tile and its scale loaded once a k-group and each word's 8 weights
// decoded once, then per row r < nr exactly tile_dot's chain (per word dot8's sum from 0 over the 8 products in order,
// gacc from 0 over the 8 words, acc += gacc x scale). Row r's activations start at x + xo[r]. nr is a constant at each
// call (tile_dot_rows below), so the row loops unroll, the row arrays stay in registers and no row is computed masked.
inline void tile_dot_nr(const __global uint* restrict tile, const __global ushort* restrict x, __private const uint* xo,
                        const uint nr, uint g0, uint g1, uint lane, __private float* acc) {
  for (uint g = g0; g < g1; ++g, tile += TILE_U32) {
    uint wv[8];
    load_tile8(tile, lane, wv);
    const float scale = vload_half(lane, (const __global half*)(tile + 128));
    float gacc[M];
    #pragma unroll
    for (uint r = 0; r < nr; ++r) gacc[r] = 0.f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
      float f[8];
      #pragma unroll
      for (uint k = 0; k < 8; ++k) f[k] = (float)((int)((wv[j] >> (4 * k)) & 0xFu) - 8);
      #pragma unroll
      for (uint r = 0; r < nr; ++r) {
        const ushort8 xv = vload8(0, x + xo[r] + g * GROUP + j * 8);
        float a = 0.f;
        a += f[0] * bf16f(xv.s0);
        a += f[1] * bf16f(xv.s1);
        a += f[2] * bf16f(xv.s2);
        a += f[3] * bf16f(xv.s3);
        a += f[4] * bf16f(xv.s4);
        a += f[5] * bf16f(xv.s5);
        a += f[6] * bf16f(xv.s6);
        a += f[7] * bf16f(xv.s7);
        gacc[r] += a;
      }
    }
    #pragma unroll
    for (uint r = 0; r < nr; ++r) acc[r] += gacc[r] * scale;
  }
}
// n <= M rows (rows past n: acc 0).
inline void tile_dot_rows(const __global uint* restrict tile, const __global ushort* restrict x, __private const uint* xo,
                          uint n, uint g0, uint g1, uint lane, __private float* acc) {
  #pragma unroll
  for (uint r = 0; r < M; ++r) acc[r] = 0.f;
  if (n >= M) tile_dot_nr(tile, x, xo, M, g0, g1, lane, acc);
#if M > 1
  else if (n == 1) tile_dot_nr(tile, x, xo, 1, g0, g1, lane, acc);
#endif
#if M > 2
  else if (n == 2) tile_dot_nr(tile, x, xo, 2, g0, g1, lane, acc);
#endif
#if M > 3
  else if (n == 3) tile_dot_nr(tile, x, xo, 3, g0, g1, lane, acc);
#endif
#if M > 4
  else tile_dot_nr(tile, x, xo, n, g0, g1, lane, acc);   // M 5..8: n 4 .. M - 1 not specialised
#endif
}
#define SH_T __global const uint*

// The union schedule in one sub-group's registers (every sub-group derives it alone: no SLM, no barrier): pair
// p = lane + 16 i is held in register i. q4_union_sg: each pair's id and owner (the first pair with its id), whether it
// is a first pair and its rank among them (first-occurrence order); returns the distinct count. q4_union_set: expert of
// rank d - its id, the flag and place of each of its pairs (row order); returns its pair count. q4_pair_at: its k-th pair.
#define PREG ((NPAIR + SG - 1) / SG)
inline uint q4_union_sg(__global const uint* restrict route, uint lane, __private uint* id, __private uint* own,
                        __private uint* fl, __private uint* rk) {
  #pragma unroll
  for (uint i = 0; i < PREG; ++i) {
    const uint p = lane + SG * i;
    id[i] = p < NPAIR ? min(route[(size_t)(p / MOE_K) * RW + R_IDS + p % MOE_K], (uint)(MOE_E - 1)) : 0xFFFFFFFFu;
    own[i] = p;
  }
  #pragma unroll
  for (uint q = 0; q < NPAIR; ++q) {
    const uint idq = sub_group_broadcast(id[q / SG], q % SG);
    #pragma unroll
    for (uint i = 0; i < PREG; ++i) {
      const uint p = lane + SG * i;
      if (q < p && own[i] == p && id[i] == idq) own[i] = q;
    }
  }
  uint carry = 0;
  #pragma unroll
  for (uint i = 0; i < PREG; ++i) {
    const uint p = lane + SG * i;
    fl[i] = (p < NPAIR && own[i] == p) ? 1u : 0u;
    rk[i] = carry + sub_group_scan_exclusive_add(fl[i]);
    carry += sub_group_reduce_add(fl[i]);
  }
  return carry;
}
inline uint q4_union_set(uint lane, uint d, __private const uint* id, __private const uint* own,
                         __private const uint* fl, __private const uint* rk, uint* e, __private uint* mf,
                         __private uint* mpos) {
  uint f0 = 0, x = 0;
  #pragma unroll
  for (uint i = 0; i < PREG; ++i)
    if (fl[i] && rk[i] == d) {
      f0 = lane + SG * i;
      x = id[i];
    }
  f0 = sub_group_reduce_max(f0);
  *e = sub_group_reduce_max(x);
  uint carry = 0;
  #pragma unroll
  for (uint i = 0; i < PREG; ++i) {
    const uint p = lane + SG * i;
    mf[i] = (p < NPAIR && own[i] == f0) ? 1u : 0u;
    mpos[i] = carry + sub_group_scan_exclusive_add(mf[i]);
    carry += sub_group_reduce_add(mf[i]);
  }
  return carry;
}
inline uint q4_pair_at(uint lane, uint k, __private const uint* mf, __private const uint* mpos) {
  uint pk = 0;
  #pragma unroll
  for (uint i = 0; i < PREG; ++i)
    if (mf[i] && mpos[i] == k) pk = lane + SG * i;
  return sub_group_reduce_max(pk);
}

// CPU_ROUTE (_TBL only; q4_moe.cl's CPU_ROUTE at M >= 2): the distinct experts whose gate||up table
// address lies in the layer's host mirror [mlo, mlo + msz), in first-occurrence order (the union's rank order) - the
// first dec[n] of the n such go to the CPU. gate||up skips those sets; the down takes each of their pairs' fp32 down
// sum from cpu_y [M][SLOTS][HIDDEN] (K slice 0; the other slices -0, an exact identity in the tree). Under MOE_TP_PART
// (a tp card's half experts) that sum is the pair's partial, written and sent to the peer as the card's own.
#if CPU_ROUTE
#if !Q4_EXPERT_TABLE || defined(UNION_COUNT)
#error "q4_moe_union CPU_ROUTE: the table form"
#endif
#define CPU_ARGS , ulong mlo, ulong msz, __global const uint* restrict dec
inline bool q4_on_host(__global const uint* restrict w_gu, uint e, ulong mlo, ulong msz) {
  return (ulong)(intptr_t)Q4_EXPERT_GU(w_gu, e) - mlo < msz;
}
// Whether the expert of rank d (q4_union_sg's registers) is a CPU expert; uniform across the sub-group.
inline bool q4_union_cpu(uint lane, uint d, __private const uint* id, __private const uint* fl,
                         __private const uint* rk, __global const uint* restrict w_gu, ulong mlo, ulong msz,
                         __global const uint* restrict dec) {
  uint hf[PREG], hr[PREG], carry = 0;
  #pragma unroll
  for (uint i = 0; i < PREG; ++i) {
    hf[i] = (fl[i] && q4_on_host(w_gu, id[i], mlo, msz)) ? 1u : 0u;
    hr[i] = carry + sub_group_scan_exclusive_add(hf[i]);
    carry += sub_group_reduce_add(hf[i]);
  }
  const uint lim = dec[carry];
  uint c = 0;
  #pragma unroll
  for (uint i = 0; i < PREG; ++i)
    if (fl[i] && rk[i] == d) c = (hf[i] && hr[i] < lim) ? 1u : 0u;
  return sub_group_reduce_max(c) != 0u;
}
#else
#define CPU_ARGS
#endif

// ---------------------------------------------------------------------------------------------------------------
// gate||up: work-group (set, blk) owns n-tiles 4 blk .. 4 blk + 3 of its set's expert; sub-group (tile_idx, q): one
// 16-column tile, K slice q, merged per pair by q4_moe_gate_up's pairwise tree.
__attribute__((reqd_work_group_size(WG_UP, 1, 1)))
Q4_SG16
__kernel void q4_moe_gate_up(__global const uint* restrict route, __global const ushort* restrict x,
                             __global const uint* restrict w, SH_T restrict w_sh, __global ushort* restrict h CNT_ARG
                             CPU_ARGS) {
  __local float red[M][4 * UP_KS][SG];
  const uint lid = get_local_id(0);
  const uint lane = lid % SG;
  const uint sg = lid / SG;
  const uint tile_idx = sg / UP_KS;
  const uint q = sg % UP_KS;
  const uint set = get_group_id(1) * SLOTS + get_group_id(0) / (NT_UP / 4);
  const uint blk = get_group_id(0) % (NT_UP / 4);
  const uint n_tile = blk * 4 + tile_idx;
  __local uint s_nd, s_e, s_n, s_rs[NPAIR > M ? NPAIR : M];   // the set's expert and its pairs' [row][slot] places
#if CPU_ROUTE
  __local uint s_cpu;
#endif
  if (sg == 0) {   // the schedule once a work-group (sub-group 0's registers), shared through SLM
    uint id[PREG], own[PREG], fl[PREG], rk[PREG], mf[PREG], mpos[PREG];
    const uint nd = q4_union_sg(route, lane, id, own, fl, rk);
    uint e = 0, n_all = M;
    if (set == 0) {
      if (lane < M) s_rs[lane] = lane * SLOTS + SHARED_SLOT;
    } else if (set <= nd) {
#if CPU_ROUTE
      const bool cpu = q4_union_cpu(lane, set - 1, id, fl, rk, w, mlo, msz, dec);
      if (lane == 0) s_cpu = cpu ? 1u : 0u;
#endif
      n_all = q4_union_set(lane, set - 1, id, own, fl, rk, &e, mf, mpos);
      #pragma unroll
      for (uint i = 0; i < PREG; ++i) {
        const uint p = lane + SG * i;
        if (mf[i]) s_rs[mpos[i]] = (p / MOE_K) * SLOTS + p % MOE_K;
      }
    }
    if (lane == 0) {
      s_nd = nd;
      s_e = e;
      s_n = n_all;
#if CPU_ROUTE
      if (set == 0 || set > nd) s_cpu = 0u;
#endif
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (set > s_nd) return;   // uniform: fewer distinct experts than set
#if CPU_ROUTE
  if (s_cpu) return;        // uniform: the CPU computes this expert
#endif
  const bool shared = set == 0;
  const uint e = s_e, n_all = s_n;
#ifdef UNION_COUNT
  if (lid == 0) atomic_inc(cnt + (shared ? MOE_E : e));
#endif
  const uint g0 = q * (G_UP / UP_KS);
  const __global uint* restrict tile = Q4_EXPERT_GU(w, e) + ((size_t)n_tile * G_UP + g0) * TILE_U32;
  for (uint base = 0; base < n_all; base += M) {   // more than M pairs only on a row that repeats an id
    const uint n = min((uint)M, n_all - base);
    uint xo[M], rs[M];   // the pair's x row and its [row][slot] place
    #pragma unroll
    for (uint r = 0; r < M; ++r) {
      rs[r] = s_rs[base + min(r, n - 1)];
      xo[r] = (rs[r] / SLOTS) * HIDDEN;
    }
    float acc[M];
    if (!shared) {
      tile_dot_rows(tile, x, xo, n, g0, g0 + G_UP / UP_KS, lane, acc);
    } else {
      tile_dot_rows(w_sh + ((size_t)n_tile * G_UP + g0) * TILE_U32, x, xo, n, g0, g0 + G_UP / UP_KS, lane, acc);
    }
    #pragma unroll
    for (uint r = 0; r < M; ++r) red[r][sg][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = UP_KS / 2; stride > 0; stride >>= 1) {
      if (q < stride)
        #pragma unroll
        for (uint r = 0; r < M; ++r) red[r][sg][lane] += red[r][sg + stride][lane];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (q == 0 && (tile_idx & 1u) == 0) {
      const uint i = blk * 32 + (tile_idx / 2) * SG + lane;
      #pragma unroll
      for (uint r = 0; r < M; ++r)
        if (r < n) {
          const ushort g_b = rne_bf16(red[r][sg][lane]);
          const ushort u_b = rne_bf16(red[r][sg + UP_KS][lane]);
          h[(size_t)rs[r] * INTER + i] = rne_bf16(rf(silu_t(bf16f(g_b))) * bf16f(u_b));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);   // the next pass reuses red
  }
}

// MOE_TP_PART: q4_moe.cl's tensor-parallel half (DN_KS 1) - y fp32 [SLOTS][M][HIDDEN] and the chunks to the peer.
#if MOE_TP_PART
#ifndef RANK
#error "q4_moe_union MOE_TP_PART: RANK (the card)"
#endif
#if DN_KS != 1
#error "q4_moe_union MOE_TP_PART: DN_KS 1 (a card's 5 groups in one partial)"
#endif
#define TP_MROWS 8
#define DATA_WORDS (SLOTS * TP_MROWS * HIDDEN)
#define J_CHUNKS (NT_DN * TP_MROWS)
#include "tp_wire.h"
#define Y_T __global float* restrict
#else
#define Y_T __global ushort* restrict
#endif
// down + the combine, one 16-column n-tile of the hidden row for every row per work-group.
__attribute__((reqd_work_group_size(WG_DN, 1, 1)))
Q4_SG16
__kernel void q4_moe_down(__global const uint* restrict route, __global const ushort* restrict h,
                          __global const uint* restrict w, SH_T restrict w_sh, Y_T y
#if MOE_TP_PART
                          , __global uint* land, __global uint* ctr
#endif
                          CNT_ARG
#if CPU_ROUTE
                          CPU_ARGS, __global const uint* restrict w_gu, __global const float* restrict cpu_y
#endif
                          ) {
#if !MOE_TP_PART
  __local float red[M * SLOTS * DN_KS][SG];   // [row][slot][K slice]
#endif
  if (get_group_id(1) != 0) return;   // uniform: work-group (n_tile, 0) does every row
  const uint lid = get_local_id(0);
  const uint lane = lid % SG;
  const uint sg = lid / SG;
  const uint n_tile = get_group_id(0);
#if MOE_TP_PART
  // tp_send for the chunks (n_tile, m), m < M (q4_moe_down's per-chunk protocol, the M chunks of this n-tile from one
  // work-group): the call numbers first, then each (row, slot)'s 16 words here and in the peer's landing as soon as its
  // set is done (DN_KS 1: no K tree), so the link writes spread over the launch; then the stamp lines and the flags.
  __local uint s_n[M];
  if (lid == 0)
    for (uint m = 0; m < M; ++m) s_n[m] = tp_next(ctr, n_tile, m);
  barrier(CLK_LOCAL_MEM_FENCE);
#endif
  uint id[PREG], own[PREG], fl[PREG], rk[PREG], mf[PREG], mpos[PREG];
  const uint nd = q4_union_sg(route, lane, id, own, fl, rk);
  for (uint set = sg; set <= nd; set += SLOTS) {   // uniform across the sub-group
    const bool shared = set == 0;
    uint e = 0;
    const uint n_all = shared ? M : q4_union_set(lane, set - 1, id, own, fl, rk, &e, mf, mpos);
#if CPU_ROUTE
    if (!shared && q4_union_cpu(lane, set - 1, id, fl, rk, w_gu, mlo, msz, dec)) {   // uniform across the sub-group
      for (uint k = 0; k < n_all; ++k) {
        const uint p = q4_pair_at(lane, k, mf, mpos);
        const uint rs = (p / MOE_K) * SLOTS + p % MOE_K;
#if MOE_TP_PART
        const uint m = p / MOE_K, slot = p % MOE_K;
        const float v = cpu_y[(size_t)rs * HIDDEN + n_tile * SG + lane];
        const size_t ey = ((size_t)slot * M + m) * HIDDEN + n_tile * SG + lane;
        y[ey] = v;
        land[(s_n[m] & 1u) * DATA_WORDS + ey] = as_uint(v);
#else
        red[rs * DN_KS][lane] = cpu_y[(size_t)rs * HIDDEN + n_tile * SG + lane];
        for (uint q = 1; q < DN_KS; ++q) red[rs * DN_KS + q][lane] = -0.0f;
#endif
      }
      continue;
    }
#endif
    for (uint base = 0; base < n_all; base += M) {
      const uint n = min((uint)M, n_all - base);
      uint xo[M], rs[M];   // the pair's h row and its [row][slot] place
      #pragma unroll
      for (uint r = 0; r < M; ++r) {
        const uint i = base + min(r, n - 1);
        const uint p = shared ? 0u : q4_pair_at(lane, i, mf, mpos);
        rs[r] = shared ? i * SLOTS + SHARED_SLOT : (p / MOE_K) * SLOTS + p % MOE_K;
        xo[r] = rs[r] * INTER;
      }
      for (uint q = 0; q < DN_KS; ++q) {   // K slice q: q4_moe_down's sub-group (slot, q) chain
        const uint g0 = q * (G_DN / DN_KS);
#ifdef UNION_COUNT
        if (base == 0 && lane == 0) atomic_inc(cnt + (MOE_E + 1) + (shared ? MOE_E : e));
#endif
        float acc[M];
        if (!shared) {
          tile_dot_rows(Q4_EXPERT_DN(w, e) + ((size_t)n_tile * G_DN + g0) * TILE_U32, h, xo, n, g0, g0 + G_DN / DN_KS,
                        lane, acc);
        } else {
          tile_dot_rows(w_sh + ((size_t)n_tile * G_DN + g0) * TILE_U32, h, xo, n, g0, g0 + G_DN / DN_KS, lane, acc);
        }
#if MOE_TP_PART
        #pragma unroll
        for (uint r = 0; r < M; ++r)   // a constant trip count: acc and rs stay in registers
          if (r < n) {
            const uint m = rs[r] / SLOTS, slot = rs[r] % SLOTS;
            const size_t ey = ((size_t)slot * M + m) * HIDDEN + n_tile * SG + lane;
            y[ey] = acc[r];
            land[(s_n[m] & 1u) * DATA_WORDS + ey] = as_uint(acc[r]);
          }
#else
        #pragma unroll
        for (uint r = 0; r < M; ++r)   // a constant trip count: acc and rs stay in registers
          if (r < n) red[rs[r] * DN_KS + q][lane] = acc[r];
#endif
      }
    }
  }
#if !MOE_TP_PART
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint i = lid; i < M * SLOTS * SG; i += WG_DN) {   // each (row, slot)'s K-slice tree, q4_moe_down's order
    const uint rs = i / SG, ln = i % SG;
    for (uint stride = DN_KS / 2; stride > 0; stride >>= 1)
      for (uint k = 0; k < stride; ++k) red[rs * DN_KS + k][ln] += red[rs * DN_KS + k + stride][ln];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#endif
#if MOE_TP_PART
  for (uint i = lid; i < M * TP_TRAILER_STRIDE; i += WG_DN) {
    const uint m = i / TP_TRAILER_STRIDE;
    const uint n = s_n[m];
    land[TRAILER(n & 1u, n_tile * TP_MROWS + m) + i % TP_TRAILER_STRIDE] = n;
  }
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
  barrier(CLK_GLOBAL_MEM_FENCE);
  if (lid == 0) {
    for (uint m = 0; m < M; ++m) {
      const uint n = s_n[m];
      *(volatile __global uint*)(land + FLAG(n & 1u, n_tile * TP_MROWS + m)) = n;
    }
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
  }
#else
  for (uint i = lid; i < M * SG; i += WG_DN) {
    const uint m = i / SG, ln = i % SG;
    const __global uint* restrict rr = route + (size_t)m * RW;
    float sum = 0.0f;
    for (uint k = 0; k < MOE_K; ++k) {
      const float t = rf(rf(red[(m * SLOTS + k) * DN_KS][ln]) * as_float(rr[R_W + k]));
      sum = sum + t;
    }
    const ushort r_b = rne_bf16(sum);
    const ushort sh_b = rne_bf16(rf(red[(m * SLOTS + SHARED_SLOT) * DN_KS][ln]) * as_float(rr[R_SG]));
    y[(size_t)m * HIDDEN + n_tile * SG + ln] = rne_bf16(bf16f(r_b) + bf16f(sh_b));
  }
#endif
}
