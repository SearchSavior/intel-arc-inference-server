// df_attn_dpas.cl - df_attn_part on DPAS. The drafter's attention over its context ring (spec
// DFlash's df_attn.cl: the window, the ring, the partial layout - read its header first) with the scores and the P V
// products on the card's matrix instruction instead of a scalar fp32 walk. It writes the SAME partials, so the
// reduce is df_attn_rows.cl's df_attn_reduce (the _H1_B4 binary), unchanged:
//
//   df_attn_part(ctrl, dctl, q, ring_k, ring_v, scale, part)   grid (NKV, TGT), WG 16 G (one sub-group a q head)
//     part fp32 [NH][TGT][M][HD + 2] {m, l, acc[HD]} - df_attn.cl's meaning: over the block's PB keys, m = max of
//     the row's live scores, l = sum exp(s - m), acc[d] = sum exp(s - m) v[d]; a row with no live key: -INF, 0, 0
//
// Inside a work-group (kv head kvh, ring block b): sub-group g is q head kvh G + g and its M = 8 rows - one DPAS row
// block. Per key atom (16 keys, lane = key):
//   S (8 rows x 16 keys) = sum over the HD / 16 dim atoms of DPAS(q atom, K atom) with q = hi + mid + lo (split3: an
//     fp32 q's 24 bits in three bf16 terms; hi, mid, lo in that order); K straight from the ring row (a key's
//     16 dims are its lane's 8 packed words, the B operand's layout); s = S * scale, -INF outside the row's window or
//     the block's live positions, or for a row past K - df_attn.cl's masks.
// The scores go to SLM; each row's max over the block; then per key atom p = df_exp(s - m) (0 for a dead score),
// l += p (per lane, summed over the lanes at the end), and O += P V with P = hi + mid + lo of p (split3), P in S's layout as the A operand and V's key pairs packed per lane (lane = output dim).
// Against the scalar form the products are DPAS's (fp32 accumulation of bf16 pairs, q and p carried as three bf16
// terms - two, the target's QSPLIT / PSPLIT, moved more top-16 candidates off the drafter's f32 judge than the scalar
// part: dflash_draft_test) and the sums' order differs: a cosine bar, not bitwise
// (tests/kernels/dflash_kernels_test.cc). A row's result depends only on its own q row (a DPAS output row is its A
// row's): property R.
//
// SEQS (the batched draft of several slots): the M rows are up to SEQS blocks, each its own slot's ring
// and anchor position, read from a row table instead of ctrl / dctl:
//   df_attn_part(seqs, q, ring_k0..3, ring_v0..3, scale, part)   grid (NKV, TGT, blocks)
//   seqs uint [M + 8 SEQS]: per row its block (SEQ_NONE: unused), then per block row0, rows, pos, K (df_prep.cl's table)
// Work-group z is block z: its ring (ring_k<z> / ring_v<z>), its rows at their positions pos + (i - row0), live while
// i - row0 <= K; it writes only its own rows' partials. By property R a block's rows are bitwise the same block drafted
// alone at rows 0.. (the probe probe_df_attn_seqs checks it).
// M 32 (SEQS only): four blocks of up to 8 rows - block z's DPAS row block is the table rows
// row0 .. row0 + 7 (the host aligns row0 to 8), the same arithmetic as at M 8 for each.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF

#if !defined(NH) || !defined(NKV) || !defined(HD) || !defined(RING) || !defined(WIN) || !defined(PB)
#error "NH, NKV, HD, RING, WIN and PB must be defined"
#endif
#ifndef M
#define M 8
#endif
#define G (NH / NKV)
#if FULL_TARGETS
#define TGT FULL_TARGETS
#else
#define TGT (RING / PB)
#endif
#define PART (HD + 2)
#define SG 16
#define DA (HD / 16)   // dim atoms
#define KA (PB / 16)   // key atoms
// KS (occupancy): the sub-groups a q head - its block's key atoms split KS ways for S and P V,
// the row max taken over the whole block, the P V and l partials summed in SLM in sub-group order (KS 1: one
// sub-group a head, nothing merged).
#ifndef KS
#define KS 1
#endif
#if (KA % KS) != 0
#error "df_attn_dpas: KS must divide the block's key atoms"
#endif
#define KPS (KA / KS)
#if defined(SEQS) && M == 32
#define RB 1   // a block's DPAS rows start at its row0
#elif M != 8
#error "df_attn_dpas: M 8 (one DPAS row block), or 32 with SEQS (four)"
#else
#define RB 0
#endif
#if (HD % 16) != 0 || (PB % 16) != 0 || (RING % PB) != 0 || RING < WIN
#error "df_attn_dpas: HD and PB multiples of 16, RING a multiple of PB and >= WIN"
#endif
// BLK2D (the ring form): a key atom's K and V by 2D block reads - K transposed (lane = key, its 16 dims as
// 8 words: the per-lane load's layout), V transformed (key pairs a word, lane = dim: the packed pairs' layout) - in
// place of 16 lanes' loads and the 2 x 16 per-lane V gathers; an atom whose 16 slots wrap the ring keeps the per-lane
// loads. The same operands, so the same DPAS results: bitwise.
#ifndef BLK2D
#define BLK2D 0
#endif
#if BLK2D && FULL_TARGETS
#error "df_attn_dpas: BLK2D is the ring form's"
#endif
#if BLK2D
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable
#define RING_ROW_BYTES (NKV * HD * 2)
#endif

inline ushort f2bf(float f) {
  const uint u = as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)0x7FC0;
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }

// df_attn.cl's exp (bitwise dfref::attn_exp), not the device's.
inline float df_exp(float x) {
  if (x != x) return x;
  if (x < -86.0f) return 0.0f;
  if (x > 88.0f) return INFINITY;
  const float n = rint(x * 1.44269504088896341f);
  const float r = (x - n * 0.693359375f) - n * -2.12194440e-4f;
  float p = 1.9875691500e-4f;
  p = p * r + 1.3981999507e-3f;
  p = p * r + 8.3334519073e-3f;
  p = p * r + 4.1665795894e-2f;
  p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  const float y = p * (r * r) + r + 1.0f;
  return y * as_float((uint)((int)n + 127) << 23);
}

// x = hi + mid + lo in bf16 (each the rne of what the previous left): ~24 significant bits, an fp32 value's.
inline void split3(float x, ushort* hi, ushort* mid, ushort* lo) {
  *hi = f2bf(x);
  const float r1 = x - bf16f(*hi);
  *mid = f2bf(r1);
  *lo = f2bf(r1 - bf16f(*mid));
}
inline void set8(short8* v, int i, ushort x) {
  switch (i) {
    case 0: v->s0 = x; break; case 1: v->s1 = x; break; case 2: v->s2 = x; break; case 3: v->s3 = x; break;
    case 4: v->s4 = x; break; case 5: v->s5 = x; break; case 6: v->s6 = x; break; default: v->s7 = x; break;
  }
}

inline float f8(float8 v, int i) {
  switch (i) {
    case 0: return v.s0; case 1: return v.s1; case 2: return v.s2; case 3: return v.s3;
    case 4: return v.s4; case 5: return v.s5; case 6: return v.s6; default: return v.s7;
  }
}

#ifdef SEQS
#define SEQ_NONE 0xFFFFFFFFu
#if SEQS != 4
#error "df_attn_dpas: SEQS binds four rings"
#endif
#endif

#if FULL_TARGETS
// FULL_TARGETS (Inkling's drafter at depth): df_attn.cl's FULL_TARGETS partition on DPAS - TGT work-groups
// a kv head, each a contiguous span of the context [0, p) (the cache row of position t at t, no ring), walked in
// PB-key tiles: per tile S and P V as above, the row max and l carried over the span's tiles by the online softmax
// (o and l rescaled by exp(m_old - m_new)). The partials are df_attn.cl's FULL ones, so its df_attn_reduce (the
// scalar FULL binary) merges them. A row past K is -INF throughout (df_attn.cl's reduce writes it zero).
__attribute__((reqd_work_group_size(SG * G, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void df_attn_part(__global const uint* restrict ctrl, __global const uint* restrict dctl,
                           __global const float* restrict q, __global const ushort* restrict kv_k,
                           __global const ushort* restrict kv_v, const float scale, __global float* restrict part) {
  __local float s_all[G][M][PB];
  const uint kvh = get_group_id(0), b = get_group_id(1);
  const uint g = get_sub_group_id(), lane = get_sub_group_local_id(), h = kvh * G + g;
  const uint p = ctrl[CTRL_POS], K = dctl[DCTL_K];
  const uint stride = ((p + PB * TGT - 1) / (PB * TGT)) * PB;
  const uint start = min(b * stride, p), end = min(start + stride, p);

  short8 qh[DA], qm[DA], ql[DA];
  for (uint a = 0; a < DA; ++a)
    for (int i = 0; i < 8; ++i) {
      ushort hi, mid, lo;
      split3(q[((size_t)i * NH + h) * HD + a * 16 + lane], &hi, &mid, &lo);
      set8(&qh[a], i, hi);
      set8(&qm[a], i, mid);
      set8(&ql[a], i, lo);
    }

  float8 o[DA];
  for (uint a = 0; a < DA; ++a) o[a] = (float8)0.0f;
  float lsum[8], mrun[8];
  for (int i = 0; i < 8; ++i) {
    lsum[i] = 0.0f;
    mrun[i] = -INFINITY;
  }
  for (uint base = start; base < end; base += PB) {
    const uint atoms = (min(end - base, (uint)PB) + 15) / 16;   // the tile's live key atoms
    // ---- S: lane = key; a key past the span reads the span's last row and scores -INF ----------------------------
    for (uint ka = 0; ka < KA; ++ka) {
      const uint pos = base + ka * 16 + lane;
      float8 acc = (float8)0.0f;
      if (ka < atoms) {
        __global const uint* krow = (__global const uint*)(kv_k + ((size_t)min(pos, end - 1) * NKV + kvh) * HD);
        for (uint a = 0; a < DA; ++a) {
          const int8 kb = as_int8(vload8(0, krow + a * 8));
          acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qh[a], kb, acc);
          acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qm[a], kb, acc);
          acc = intel_sub_group_bf16_bf16_matrix_mad_k16(ql[a], kb, acc);
        }
      }
      for (int i = 0; i < 8; ++i) s_all[g][i][ka * 16 + lane] = pos < end && (uint)i <= K ? f8(acc, i) * scale : -INFINITY;
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    // ---- the running max: o and l rescaled to it -------------------------------------------------------------------
    float alpha[8];
    for (int i = 0; i < 8; ++i) {
      float m = -INFINITY;
      for (uint t = lane; t < PB; t += SG) m = fmax(m, s_all[g][i][t]);
      const float next = fmax(mrun[i], sub_group_reduce_max(m));
      alpha[i] = mrun[i] == -INFINITY ? 0.0f : df_exp(mrun[i] - next);
      mrun[i] = next;
      lsum[i] *= alpha[i];
    }
    const float8 scale8 = (float8)(alpha[0], alpha[1], alpha[2], alpha[3], alpha[4], alpha[5], alpha[6], alpha[7]);
    for (uint a = 0; a < DA; ++a) o[a] *= scale8;

    // ---- P V --------------------------------------------------------------------------------------------------------
    for (uint ka = 0; ka < atoms; ++ka) {
      short8 ph, pm, pl;
      for (int i = 0; i < 8; ++i) {
        const float sc = s_all[g][i][ka * 16 + lane];
        const float e = (mrun[i] == -INFINITY || sc == -INFINITY) ? 0.0f : df_exp(sc - mrun[i]);
        lsum[i] += e;
        ushort hi, mid, lo;
        split3(e, &hi, &mid, &lo);
        set8(&ph, i, hi);
        set8(&pm, i, mid);
        set8(&pl, i, lo);
      }
      const uint first = base + ka * 16;
      for (uint a = 0; a < DA; ++a) {
        int8 vb;
        for (int j = 0; j < 8; ++j) {
          const uint t0 = min(first + 2 * j, end - 1), t1 = min(first + 2 * j + 1, end - 1);
          const ushort v0 = kv_v[((size_t)t0 * NKV + kvh) * HD + a * 16 + lane];
          const ushort v1 = kv_v[((size_t)t1 * NKV + kvh) * HD + a * 16 + lane];
          const int w = (int)((uint)v0 | ((uint)v1 << 16));
          switch (j) {
            case 0: vb.s0 = w; break; case 1: vb.s1 = w; break; case 2: vb.s2 = w; break; case 3: vb.s3 = w; break;
            case 4: vb.s4 = w; break; case 5: vb.s5 = w; break; case 6: vb.s6 = w; break; default: vb.s7 = w; break;
          }
        }
        o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(ph, vb, o[a]);
        o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pm, vb, o[a]);
        o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, vb, o[a]);
      }
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);   // s_all is the next tile's
  }

  for (int i = 0; i < 8; ++i) {
    const float l = sub_group_reduce_add(lsum[i]);
    __global float* dst = part + (((size_t)h * TGT + b) * M + i) * PART;
    if (lane == 0) {
      dst[0] = mrun[i];
      dst[1] = l;
    }
    for (uint a = 0; a < DA; ++a) dst[2 + a * 16 + lane] = f8(o[a], i);
  }
}
#else
__attribute__((reqd_work_group_size(SG * G * KS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
#ifdef SEQS
__kernel void df_attn_part(__global const uint* restrict seqs, __global const float* restrict q,
                           __global const ushort* restrict ring_k0, __global const ushort* restrict ring_k1,
                           __global const ushort* restrict ring_k2, __global const ushort* restrict ring_k3,
                           __global const ushort* restrict ring_v0, __global const ushort* restrict ring_v1,
                           __global const ushort* restrict ring_v2, __global const ushort* restrict ring_v3,
                           const float scale, __global float* restrict part) {
#else
__kernel void df_attn_part(__global const uint* restrict ctrl, __global const uint* restrict dctl,
                           __global const float* restrict q, __global const ushort* restrict ring_k,
                           __global const ushort* restrict ring_v, const float scale, __global float* restrict part) {
#endif
#if RB
  __local float s_all[G][8][PB];   // the scores, then read back by row for the max
#else
  __local float s_all[G][M][PB];   // the scores, then read back by row for the max
#endif
#if KS > 1
  __local float o_x[G][KS - 1][M][HD];   // the other key slices' P V
  __local float l_x[G][KS - 1][M];
#endif
  const uint kvh = get_group_id(0), b = get_group_id(1);
  const uint sgi = get_sub_group_id(), g = sgi % G, kq = sgi / G;
  const uint lane = get_sub_group_local_id(), h = kvh * G + g;
#ifdef SEQS
  const uint z = get_group_id(2);
  const uint row0 = seqs[M + 8 * z], rows = seqs[M + 8 * z + 1], p = seqs[M + 8 * z + 2], K = seqs[M + 8 * z + 3];
  __global const ushort* restrict ring_k = z == 0 ? ring_k0 : z == 1 ? ring_k1 : z == 2 ? ring_k2 : ring_k3;
  __global const ushort* restrict ring_v = z == 0 ? ring_v0 : z == 1 ? ring_v1 : z == 2 ? ring_v2 : ring_v3;
  if (rows == 0) return;   // a slot with no rows this step (uniform: the whole group returns before any barrier)
#if RB
  const uint i0 = row0;   // the DPAS row block's first table row
#endif
#else
  const uint p = ctrl[CTRL_POS], K = dctl[DCTL_K];
#endif

  // ---- q as the A operand, hi and lo, once: row i of dim atom a at lane = the atom's dim -------------------------
  short8 qh[DA], qm[DA], ql[DA];
  for (uint a = 0; a < DA; ++a)
    for (int i = 0; i < 8; ++i) {
      ushort hi, mid, lo;
#if RB
      split3(q[((size_t)(i0 + i) * NH + h) * HD + a * 16 + lane], &hi, &mid, &lo);
#else
      split3(q[((size_t)i * NH + h) * HD + a * 16 + lane], &hi, &mid, &lo);
#endif
      set8(&qh[a], i, hi);
      set8(&qm[a], i, mid);
      set8(&ql[a], i, lo);
    }

  // ---- S: per key atom, the HD / 16 dim atoms, q hi then lo ----------------------------------------------------
  for (uint ka = kq * KPS; ka < (kq + 1) * KPS; ++ka) {
    const uint off = b * PB + ka * 16 + lane;   // this lane's key: ring offset
    const long pos = (long)p - (long)RING + (long)off;
    const uint slot = (uint)(((ulong)p + off) % RING);
    __global const uint* krow = (__global const uint*)(ring_k + ((size_t)slot * NKV + kvh) * HD);
    float8 acc = (float8)0.0f;
#if BLK2D
    const uint slot0 = (uint)(((ulong)p + b * PB + ka * 16) % RING);   // the atom's first slot (uniform)
    if (slot0 + 16 <= RING) {
      for (uint a = 0; a < DA; ++a) {
        uint kw[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)ring_k, RING_ROW_BYTES, RING, RING_ROW_BYTES,
                                                            (int2)((int)((kvh * HD + a * 16) / 2), (int)slot0), kw);
        const int8 kb = as_int8(vload8(0, kw));
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qh[a], kb, acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qm[a], kb, acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(ql[a], kb, acc);
      }
    } else
#endif
    for (uint a = 0; a < DA; ++a) {
      const int8 kb = as_int8(vload8(0, krow + a * 8));
      acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qh[a], kb, acc);
      acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qm[a], kb, acc);
      acc = intel_sub_group_bf16_bf16_matrix_mad_k16(ql[a], kb, acc);
    }
    for (int i = 0; i < 8; ++i) {
#ifdef SEQS
#if RB
      const uint ri = i0 + (uint)i - row0;   // the row's index in its block (huge below row0)
      const long lo = (long)p + (long)ri - (long)(WIN - 1);
      const bool live = i0 + (uint)i >= row0 && ri < rows && pos >= 0 && pos >= lo && ri <= K;
#else
      const uint ri = (uint)i - row0;   // the row's index in its block (huge below row0)
      const long lo = (long)p + (long)ri - (long)(WIN - 1);
      const bool live = (uint)i >= row0 && ri < rows && pos >= 0 && pos >= lo && ri <= K;
#endif
#else
      const long lo = (long)p + (long)i - (long)(WIN - 1);
      const bool live = pos >= 0 && pos >= lo && (uint)i <= K;
#endif
      s_all[g][i][ka * 16 + lane] = live ? f8(acc, i) * scale : -INFINITY;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // ---- each row's max over the block ----------------------------------------------------------------------------
  float mrow[8];
  for (int i = 0; i < 8; ++i) {
    float m = -INFINITY;
    for (uint t = lane; t < PB; t += SG) m = fmax(m, s_all[g][i][t]);
    mrow[i] = sub_group_reduce_max(m);
  }

  // ---- P V: per key atom, p in S's layout (lane = key), V's key pairs per lane (lane = dim) ------------------------
  float8 o[DA];
  for (uint a = 0; a < DA; ++a) o[a] = (float8)0.0f;
  float lsum[8];
  for (int i = 0; i < 8; ++i) lsum[i] = 0.0f;
  for (uint ka = kq * KPS; ka < (kq + 1) * KPS; ++ka) {
    short8 ph, pm, pl;
    for (int i = 0; i < 8; ++i) {
#ifdef SEQS
      // another block's row or one past K (uniform in the sub-group): p = 0 without the exp - the same zeros
#if RB
      if (i0 + (uint)i < row0 || i0 + (uint)i - row0 > K || i0 + (uint)i - row0 >= rows) {
#else
      if ((uint)i < row0 || (uint)i - row0 > K || (uint)i - row0 >= rows) {
#endif
        set8(&ph, i, 0);
        set8(&pm, i, 0);
        set8(&pl, i, 0);
        continue;
      }
#endif
      const float sc = s_all[g][i][ka * 16 + lane];
      const float e = (mrow[i] == -INFINITY || sc == -INFINITY) ? 0.0f : df_exp(sc - mrow[i]);
      lsum[i] += e;
      ushort hi, mid, lo;
      split3(e, &hi, &mid, &lo);
      set8(&ph, i, hi);
      set8(&pm, i, mid);
      set8(&pl, i, lo);
    }
#if BLK2D
    const uint vs0 = (uint)(((ulong)p + b * PB + ka * 16) % RING);
    if (vs0 + 16 <= RING) {
      for (uint a = 0; a < DA; ++a) {
        uint vw[8];
        intel_sub_group_2d_block_read_transform_16b_16r16x1c((__global void*)ring_v, RING_ROW_BYTES, RING, RING_ROW_BYTES,
                                                             (int2)((int)(kvh * HD + a * 16), (int)vs0), vw);
        const int8 vb = as_int8(vload8(0, vw));
        o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(ph, vb, o[a]);
        o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pm, vb, o[a]);
        o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, vb, o[a]);
      }
      continue;
    }
#endif
    uint vslot[16];
    for (int t = 0; t < 16; ++t) vslot[t] = (uint)(((ulong)p + b * PB + ka * 16 + t) % RING);
    for (uint a = 0; a < DA; ++a) {
      int8 vb;
      for (int j = 0; j < 8; ++j) {
        const ushort v0 = ring_v[((size_t)vslot[2 * j] * NKV + kvh) * HD + a * 16 + lane];
        const ushort v1 = ring_v[((size_t)vslot[2 * j + 1] * NKV + kvh) * HD + a * 16 + lane];
        const int w = (int)((uint)v0 | ((uint)v1 << 16));
        switch (j) {
          case 0: vb.s0 = w; break; case 1: vb.s1 = w; break; case 2: vb.s2 = w; break; case 3: vb.s3 = w; break;
          case 4: vb.s4 = w; break; case 5: vb.s5 = w; break; case 6: vb.s6 = w; break; default: vb.s7 = w; break;
        }
      }
      o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(ph, vb, o[a]);
      o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pm, vb, o[a]);
      o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, vb, o[a]);
    }
  }

#if KS > 1
  // ---- the key slices merged: slices 1.. into SLM, slice 0 adds them in order ----------------------------------
  if (kq) {
    for (int i = 0; i < 8; ++i) {
      const float l = sub_group_reduce_add(lsum[i]);
      if (lane == 0) l_x[g][kq - 1][i] = l;
      for (uint a = 0; a < DA; ++a) o_x[g][kq - 1][i][a * 16 + lane] = f8(o[a], i);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (kq) return;
#endif
  // ---- the partials ----------------------------------------------------------------------------------------------
  for (int i = 0; i < 8; ++i) {
#if RB
    if (i0 + (uint)i < row0 || i0 + (uint)i - row0 >= rows) continue;   // another block's row
    __global float* dst = part + (((size_t)h * TGT + b) * M + i0 + i) * PART;
#elif defined(SEQS)
    if ((uint)i < row0 || (uint)i - row0 >= rows) continue;   // another block's row
#endif
    float l = sub_group_reduce_add(lsum[i]);
#if KS > 1
    for (uint k = 0; k < KS - 1; ++k) l += l_x[g][k][i];
#endif
#if !RB
    __global float* dst = part + (((size_t)h * TGT + b) * M + i) * PART;
#endif
    if (lane == 0) {
      dst[0] = mrow[i];
      dst[1] = l;
    }
    for (uint a = 0; a < DA; ++a) {
      float v = f8(o[a], i);
#if KS > 1
      for (uint k = 0; k < KS - 1; ++k) v += o_x[g][k][i][a * 16 + lane];
#endif
      dst[2 + a * 16 + lane] = v;
    }
  }
}
#endif
