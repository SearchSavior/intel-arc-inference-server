// muse_prep.cl - Muse Glimmer 1.5's kernels between the GEMVs (the qat recipe of tools/oracle/muse_ref.py, op for op;
// tests/kernels/muse_prep_test.cc repeats every chain on the host - edit the two together). Grid dimension 1 is the
// row m of M; a linear's split-K partials are gemv.cl's fp32 [nslices][M][N], summed in slice order and rounded to
// bf16 once (the linear's bf16 output).
//
//   muse_embed(ids, codes, scale, offset, h)              grid (1, M), WG 512   row m's int4 embedding row, the
//                                                                               weightless norm (decode: ids is the
//                                                                               control block's current tokens)
//   muse_norm_q(h, gain, xq)                              grid (1, M), WG 512   a centred norm, the int8 activation
//   muse_attn_prep(ctrl, part, ns, rope, q, k, v, g)      grid (68, M), WG 128  q|k|v|g: the head norms, the query
//                                                                               scale, RoPE or the 4-bit K/V
//   muse_gate_q(o, g, xq)                                 grid (1, M), WG 512   o x sigmoid(g), the int8 activation
//   muse_post_add_q(part, ns, post, h, next, xq)          grid (1, M), WG 512   the post norm, the residual add, the
//                                                                               next norm and its int8 activation
//   muse_post_a(part, ns, a, ss)                          grid (HIDDEN / 256, M), WG 256  decode's post-add phase 1:
//                                                                               slice sum to bf16 a and WG sum of squares
//   muse_post_h(a, ss_a, G, post, h, next, ss_h, mh, mn)  grid (HIDDEN / 256, M), WG 256  phase 2: post norm, residual
//                                                                               add, WG sum of squares and max |h * next|
//   muse_post_norm_q(h, next, ss_h, mh, mn, G, xq)        grid (HIDDEN / 256, M), WG 256  phase 3: next norm and int8
//                                                                               activation from phase 2's reductions
//   muse_swiglu_q(part, ns, xq)                           grid (1, M), WG 512   gate|up's SwiGLU, its int8 activation
//   muse_swiglu_h(part, ns, h, amax)                      grid (INTER / 256, M), WG 256   muse_swiglu_q's SwiGLU over
//                                                                               many work-groups: h bf16 [M][INTER]
//                                                                               and each work-group's amax [M][G]
//   muse_quant_row(h, amax, G, n, xq)                     grid (n / 256, M), WG 256  the int8 activation of h [M][n]
//                                                                               from the G amaxes (QUANT_ROW's values)
//   muse_head(part, ns, logits)                           grid (VOCAB / 256, M), WG 256   the soft-capped logits
//   muse_dequant(codes, scale, offset, w, K, N)           grid (N / 256, K / 8), WG 256  a linear's bf16 weights
//                                                                               [K][N] for the prompt pass's GEMM
//
// Roundings (the reference's, bf16 mode):
//   * a norm: rstd = 1 / sqrt(sum(x^2) / n + eps) in fp32, y = rne(x * rstd * gain) - one rounding (F.rms_norm in
//     fp32). The layer norms' gains are bf16(1 + w) and the final norm's w (loader/muse15_repack.h); the embedding's
//     and the q / k head norms have none.
//   * the int8 activation (common/fq4.h's act_int8): s = f16(max(amax * f32(1/127), 2^-24)), c = rint(x / s) in
//     [-127, 127]; the GEMV reads rne(c * s).
//   * q: rne(rne(norm(q)) * f32(QK_SCALE)); RoPE: rne(x1 cos - x2 sin), rne(x1 sin + x2 cos) in fp32 (no fma) from
//     the host's table; the global layers' K and V: common/fq4.h's kv_fq4_qdq_k / _v (K's groups interleaved).
//   * gate: rne(rne(sigmoid(g)) * o); SwiGLU: rne(g * sigmoid(g) * up) in fp32; head: tanh(l * MULT / CAP) * CAP
//     in fp32 on the bf16 logit.
// The transcendental functions (exp, tanh) are OpenCL's, within a few ulp of torch's.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL FP_CONTRACT OFF

#if !defined(HIDDEN) || !defined(INTER) || !defined(Q_HEADS) || !defined(KV_HEADS) || !defined(VOCAB)
#error "muse_prep: HIDDEN, INTER, Q_HEADS, KV_HEADS and VOCAB must be defined"
#endif
#ifndef M
#define M 1
#endif
#ifndef RMS_EPS
#define RMS_EPS 1e-5f
#endif
#ifndef POST_EPS
#define POST_EPS 1e-8f
#endif
#ifndef QK_SCALE
#define QK_SCALE 3.87f
#endif
#ifndef MULT
#define MULT 0.19611613513818404f
#endif
#ifndef CAP
#define CAP 20.0f
#endif
#ifndef WINDOW
#define WINDOW 0   /* 0: a global layer (NoPE, 4-bit K/V, the cache by position); else a sliding layer's ring */
#endif
#ifndef RING
#define RING 0
#endif
#define HD 128
#define Q_N (Q_HEADS * HD)
#define KV_N (KV_HEADS * HD)
#define QKVG_N (2 * Q_N + 2 * KV_N)
#define WG 512

#include "bf16.h"

inline float rf(float f) { return bf16f(rne_bf16(f)); }
// fp32 -> fp16 -> fp32, round to nearest even, subnormals kept (common::f32_to_f16_rne).
inline float f16r(float f) {
  half h;
  vstore_half_rte(f, 0, &h);
  return vload_half(0, &h);
}
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

// The work-group's fixed pairwise tree (ascending strides halve): every caller's sum in the same order.
inline float wg_sum(float v, __local float* t) {
  const uint l = get_local_id(0);
  t[l] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = WG / 2; s > 0; s >>= 1) {
    if (l < s) t[l] += t[l + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float r = t[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return r;
}
inline float wg_max(float v, __local float* t) {
  const uint l = get_local_id(0);
  t[l] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = WG / 2; s > 0; s >>= 1) {
    if (l < s) t[l] = fmax(t[l], t[l + s]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float r = t[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return r;
}

// A linear's output column n of row m: its slices summed in order, rounded once.
inline float lin_out(__global const float* part, uint ns, uint N, uint m, uint n) {
  float a = 0.0f;
  for (uint s = 0; s < ns; ++s) a += part[((size_t)s * M + m) * N + n];
  return rf(a);
}

// The int8 activation of a row held VPT values a work-item (element l + i WG at y[i]), written as rne(c * s).
#define QUANT_ROW(VPT, y, n, out)                                                     \
  do {                                                                                \
    float am = 0.0f;                                                                  \
    for (uint i = 0; i < (VPT); ++i) am = fmax(am, fabs(y[i]));                       \
    am = wg_max(am, tmp);                                                             \
    const float sq = f16r(fmax(am * (1.0f / 127.0f), 0x1p-24f));                      \
    for (uint i = 0; i < (VPT); ++i) {                                                \
      const uint k = l + i * WG;                                                      \
      if (k < (n)) (out)[k] = rne_bf16(clamp(rint(y[i] / sq), -127.0f, 127.0f) * sq); \
    }                                                                                 \
  } while (0)

#define VPT_H ((HIDDEN + WG - 1) / WG)
#define VPT_I ((INTER + WG - 1) / WG)
#define VPT_Q ((Q_N + WG - 1) / WG)

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_embed(__global const uint* restrict ids, __global const uchar* restrict codes,
                         __global const half* restrict scale, __global const half* restrict offset,
                         __global ushort* restrict h) {
  __local float tmp[WG];
  const uint m = get_group_id(1), l = get_local_id(0);
  const size_t row = ids[m];
  float e[VPT_H], ss = 0.0f;
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    e[i] = 0.0f;
    if (k < HIDDEN) {
      const uchar b = codes[row * (HIDDEN / 2) + k / 2];
      const float q = (float)(k % 2 ? b >> 4 : b & 0xF);
      const size_t g = row * (HIDDEN / 256) + k / 256;
      e[i] = rf((q + vload_half(g, offset)) * vload_half(g, scale));
      ss += e[i] * e[i];
    }
  }
  const float rstd = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + RMS_EPS);
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    if (k < HIDDEN) h[(size_t)m * HIDDEN + k] = rne_bf16(e[i] * rstd);
  }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_norm_q(__global const ushort* restrict h, __global const float* restrict gain,
                          __global ushort* restrict xq) {
  __local float tmp[WG];
  const uint m = get_group_id(1), l = get_local_id(0);
  float x[VPT_H], ss = 0.0f;
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    x[i] = k < HIDDEN ? bf16f(h[(size_t)m * HIDDEN + k]) : 0.0f;
    ss += x[i] * x[i];
  }
  const float rstd = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + RMS_EPS);
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    x[i] = k < HIDDEN ? rf(x[i] * rstd * gain[k]) : 0.0f;
  }
  QUANT_ROW(VPT_H, x, HIDDEN, xq + (size_t)m * HIDDEN);
}

// Work-group w: q head w (w < Q_HEADS), k head (w - Q_HEADS) (< KV_HEADS more), v head, then the gate's Q_HEADS
// slices of 128. Work-item d is dim d. q goes to `q` as fp32 [M][Q_HEADS][128] (bf16 values, muse_attn.cl's attn_q), K
// and V to the layer's rows [rows][KV_HEADS][128] at position pos + m (a sliding layer's ring: row & (RING - 1)), the
// gate to `g` bf16 [M][Q_N].
__attribute__((reqd_work_group_size(HD, 1, 1)))
__kernel void muse_attn_prep(__global const uint* restrict ctrl, __global const float* restrict part, uint ns,
                             __global const float* restrict rope, __global float* restrict q,
                             __global ushort* restrict kc, __global ushort* restrict vc, __global ushort* restrict g) {
  __local float t[HD];
  const uint w = get_group_id(0), m = get_group_id(1), d = get_local_id(0);
  if (m >= min(ctrl[CTRL_NACT], (uint)M)) return;
  const uint pos = ctrl[CTRL_POS] + m;
  if (w >= Q_HEADS + 2 * KV_HEADS) {   // the gate
    const uint n = Q_N + 2 * KV_N + (w - Q_HEADS - 2 * KV_HEADS) * HD + d;
    g[(size_t)m * Q_N + n - Q_N - 2 * KV_N] = rne_bf16(lin_out(part, ns, QKVG_N, m, n));
    return;
  }
  const bool is_q = w < Q_HEADS, is_k = !is_q && w < Q_HEADS + KV_HEADS;
  const uint col = is_q ? w * HD : is_k ? Q_N + (w - Q_HEADS) * HD : Q_N + KV_N + (w - Q_HEADS - KV_HEADS) * HD;
  float x = lin_out(part, ns, QKVG_N, m, col + d);
  if (!(is_q || is_k)) {   // v: as the linear gives it
#if WINDOW == 0
    t[d] = x;
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
  } else {
    // the weightless head norm (a work-group tree over the 128 squares, dims ascending pairwise)
    t[d] = x * x;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = HD / 2; s > 0; s >>= 1) {
      if (d < s) t[d] += t[d + s];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float rstd = 1.0f / sqrt(t[0] / (float)HD + RMS_EPS);
    barrier(CLK_LOCAL_MEM_FENCE);
    x = rf(x * rstd);
    if (is_q) x = rf(x * QK_SCALE);
    t[d] = x;
    barrier(CLK_LOCAL_MEM_FENCE);
#if WINDOW != 0
    // RoPE, rotate_half: dims d < 64 pair with d + 64; the table is fp32 [pos][2][64] (cos, then sin)
    const uint i = d % (HD / 2);
    const float c = rope[(size_t)pos * HD + i], sn = rope[(size_t)pos * HD + HD / 2 + i];
    const float x1 = t[i], x2 = t[i + HD / 2];
    x = d < HD / 2 ? rf(x1 * c - x2 * sn) : rf(x1 * sn + x2 * c);
#endif
  }
#if WINDOW == 0
  if (!is_q) {
    // the 4-bit round trip, groups of 32: V's dims 32 j .. 32 j + 31, K's 16 j .. 16 j + 15 and 64 + 16 j .. + 15
    const uint j = is_k ? (d % 64) / 16 : d / 32;
    float lo = INFINITY, hi = -INFINITY;
    for (uint e = 0; e < 32; ++e) {
      const uint dd = is_k ? (e < 16 ? 16 * j + e : 64 + 16 * j + e - 16) : 32 * j + e;
      lo = fmin(lo, t[dd]);
      hi = fmax(hi, t[dd]);
    }
    float span = hi - lo;
    if (!(span > 0.0f)) span = fabs(hi);
    const float s = f16r(fmax(span * (1.0f / 15.0f), 0x1p-24f));
    const float o = f16r(lo / s);
    const float c = clamp(rint(x / s - o), 0.0f, 15.0f);
    x = rf((c + o) * s);
  }
  const size_t row = pos;
#else
  const size_t row = pos & (RING - 1);
#endif
  if (is_q)
    q[((size_t)m * Q_HEADS + w) * HD + d] = x;
  else if (is_k)
    kc[(row * KV_HEADS + (w - Q_HEADS)) * HD + d] = rne_bf16(x);
  else
    vc[(row * KV_HEADS + (w - Q_HEADS - KV_HEADS)) * HD + d] = rne_bf16(x);
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_gate_q(__global const ushort* restrict o, __global const ushort* restrict g,
                          __global ushort* restrict xq) {
  __local float tmp[WG];
  const uint m = get_group_id(1), l = get_local_id(0);
  float y[VPT_Q];
  for (uint i = 0; i < VPT_Q; ++i) {
    const size_t k = (size_t)m * Q_N + l + i * WG;
    y[i] = l + i * WG < Q_N ? rf(rf(sigmoid_f(bf16f(g[k]))) * bf16f(o[k])) : 0.0f;
  }
  QUANT_ROW(VPT_Q, y, Q_N, xq + (size_t)m * Q_N);
}

// The sub-block's output a (o_proj's or down's partials), its post norm (eps POST_EPS), h += it, then the next
// norm (the next layer's input norm, or the final norm before lm_head) and its int8 activation.
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_post_add_q(__global const float* restrict part, uint ns, __global const float* restrict post,
                              __global ushort* restrict h, __global const float* restrict next,
                              __global ushort* restrict xq) {
  __local float tmp[WG];
  const uint m = get_group_id(1), l = get_local_id(0);
  float a[VPT_H], ss = 0.0f;
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    a[i] = k < HIDDEN ? lin_out(part, ns, HIDDEN, m, k) : 0.0f;
    ss += a[i] * a[i];
  }
  const float ra = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + POST_EPS);
  ss = 0.0f;
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    if (k < HIDDEN) {
      const size_t at = (size_t)m * HIDDEN + k;
      a[i] = rf(bf16f(h[at]) + rf(a[i] * ra * post[k]));
      h[at] = rne_bf16(a[i]);
      ss += a[i] * a[i];
    }
  }
  const float rh = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + RMS_EPS);
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    a[i] = k < HIDDEN ? rf(a[i] * rh * next[k]) : 0.0f;
  }
  QUANT_ROW(VPT_H, a, HIDDEN, xq + (size_t)m * HIDDEN);
}

// Decode's post-add + norm split across HIDDEN / 256 work-groups of 256 (16 sub-groups of 16): a 16-lane shuffle tree
// then a 16-sub-group shuffle tree (one barrier per reduction). Phase 2 tracks each work-group's winning (hn, next)
// pair for |hn * next|: since hn and next are bf16, their product is exact in fp32 and distinct products are separated
// by at least 2^-15 relative, so argmax |hn * next| gives the same amax after multiplying by rh and rounding to bf16.
inline float wg256_sum(float v, __local float* s) {
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  for (uint d = 8; d > 0; d >>= 1) v += intel_sub_group_shuffle_down(v, v, d);
  if (lane == 0) s[sg] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float r = 0.0f;
  if (sg == 0) {
    r = s[lane];
    for (uint d = 8; d > 0; d >>= 1) r += intel_sub_group_shuffle_down(r, r, d);
  }
  return r;
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void muse_post_a(__global const float* restrict part, uint ns, __global ushort* restrict a_out,
                          __global float* restrict ss_out) {
  __local float s[16];
  const uint k = get_global_id(0), m = get_group_id(1);
  float a = 0.0f;
  if (k < HIDDEN) {
    a = lin_out(part, ns, HIDDEN, m, k);
    a_out[(size_t)m * HIDDEN + k] = rne_bf16(a);
  }
  const float sum = wg256_sum(a * a, s);
  if (get_local_id(0) == 0) ss_out[(size_t)m * get_num_groups(0) + get_group_id(0)] = sum;
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void muse_post_h(__global const ushort* restrict a_in, __global const float* restrict ss_a, uint G,
                          __global const float* restrict post, __global ushort* restrict h,
                          __global const float* restrict next, __global float* restrict ss_h,
                          __global float* restrict max_hn, __global float* restrict max_next) {
  __local float ts[16], tp[16], th[16], tn[16];
  const uint k = get_global_id(0), m = get_group_id(1);
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  float tot = 0.0f;
  for (uint g = 0; g < G; ++g) tot += ss_a[(size_t)m * G + g];
  const float ra = 1.0f / sqrt(tot / (float)HIDDEN + POST_EPS);
  float hn = 0.0f, nx = 0.0f, p = -1.0f;
  if (k < HIDDEN) {
    const size_t at = (size_t)m * HIDDEN + k;
    hn = rf(bf16f(h[at]) + rf(bf16f(a_in[at]) * ra * post[k]));
    h[at] = rne_bf16(hn);
    nx = next[k];
    p = fabs(hn * nx);
  }
  float ss = hn * hn, bh = hn, bn = nx, bp = p;
  for (uint d = 8; d > 0; d >>= 1) {
    ss += intel_sub_group_shuffle_down(ss, ss, d);
    const float op = intel_sub_group_shuffle_down(bp, bp, d);
    const float oh = intel_sub_group_shuffle_down(bh, bh, d);
    const float on = intel_sub_group_shuffle_down(bn, bn, d);
    if (op > bp) { bp = op; bh = oh; bn = on; }
  }
  if (lane == 0) { ts[sg] = ss; tp[sg] = bp; th[sg] = bh; tn[sg] = bn; }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    ss = ts[lane]; bp = tp[lane]; bh = th[lane]; bn = tn[lane];
    for (uint d = 8; d > 0; d >>= 1) {
      ss += intel_sub_group_shuffle_down(ss, ss, d);
      const float op = intel_sub_group_shuffle_down(bp, bp, d);
      const float oh = intel_sub_group_shuffle_down(bh, bh, d);
      const float on = intel_sub_group_shuffle_down(bn, bn, d);
      if (op > bp) { bp = op; bh = oh; bn = on; }
    }
    if (lane == 0) {
      const size_t idx = (size_t)m * get_num_groups(0) + get_group_id(0);
      ss_h[idx] = ss;
      max_hn[idx] = bh;
      max_next[idx] = bn;
    }
  }
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_post_norm_q(__global const ushort* restrict h, __global const float* restrict next,
                               __global const float* restrict ss_h, __global const float* restrict max_hn,
                               __global const float* restrict max_next, uint G, __global ushort* restrict xq) {
  const uint k = get_global_id(0), m = get_group_id(1);
  float tot = 0.0f;
  for (uint g = 0; g < G; ++g) tot += ss_h[(size_t)m * G + g];
  const float rh = 1.0f / sqrt(tot / (float)HIDDEN + RMS_EPS);
  float am = 0.0f;
  for (uint g = 0; g < G; ++g) {
    const size_t idx = (size_t)m * G + g;
    am = fmax(am, fabs(rf(max_hn[idx] * rh * max_next[idx])));
  }
  const float sq = f16r(fmax(am * (1.0f / 127.0f), 0x1p-24f));
  if (k < HIDDEN) {
    const size_t at = (size_t)m * HIDDEN + k;
    const float y = rf(bf16f(h[at]) * rh * next[k]);
    xq[at] = rne_bf16(clamp(rint(y / sq), -127.0f, 127.0f) * sq);
  }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_swiglu_q(__global const float* restrict part, uint ns, __global ushort* restrict xq) {
  __local float tmp[WG];
  const uint m = get_group_id(1), l = get_local_id(0);
  float y[VPT_I];
  for (uint i = 0; i < VPT_I; ++i) {
    const uint k = l + i * WG;
    y[i] = 0.0f;
    if (k < INTER) {
      const float gt = lin_out(part, ns, 2 * INTER, m, k), up = lin_out(part, ns, 2 * INTER, m, INTER + k);
      y[i] = rf(gt * sigmoid_f(gt) * up);
    }
  }
  QUANT_ROW(VPT_I, y, INTER, xq + (size_t)m * INTER);
}

// muse_swiglu_q's work at decode's one row on one work-group read 640 KB of partials through one Xe core: 103 us a
// layer. Split over INTER / 256 work-groups, then the activation's scale from their amaxes: the same values (the
// max is exact in any order).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_swiglu_h(__global const float* restrict part, uint ns, __global ushort* restrict h,
                            __global float* restrict amax) {
  __local float t[256];
  const uint k = get_global_id(0), m = get_group_id(1), l = get_local_id(0);
  float y = 0.0f;
  if (k < INTER) {
    const float gt = lin_out(part, ns, 2 * INTER, m, k), up = lin_out(part, ns, 2 * INTER, m, INTER + k);
    y = rf(gt * sigmoid_f(gt) * up);
    h[(size_t)m * INTER + k] = rne_bf16(y);
  }
  t[l] = fabs(y);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = 128; s > 0; s >>= 1) {
    if (l < s) t[l] = fmax(t[l], t[l + s]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (l == 0) amax[(size_t)m * get_num_groups(0) + get_group_id(0)] = t[0];
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_quant_row(__global const ushort* restrict h, __global const float* restrict amax, uint G, uint n,
                             __global ushort* restrict xq) {
  const uint k = get_global_id(0), m = get_group_id(1);
  float am = 0.0f;
  for (uint g = 0; g < G; ++g) am = fmax(am, amax[(size_t)m * G + g]);
  const float sq = f16r(fmax(am * (1.0f / 127.0f), 0x1p-24f));
  if (k < n) xq[(size_t)m * n + k] = rne_bf16(clamp(rint(bf16f(h[(size_t)m * n + k]) / sq), -127.0f, 127.0f) * sq);
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_head(__global const float* restrict part, uint ns, __global float* restrict logits) {
  const uint n = get_global_id(0), m = get_group_id(1);
  if (n >= VOCAB) return;
  logits[(size_t)m * VOCAB + n] = tanh(lin_out(part, ns, VOCAB, m, n) * MULT / CAP) * CAP;
}

// One layout-0 word (8 codes of column n) a work-item: w[k][n] = bf16((q + o) * s), gemv.cl's GEMV_FQ4 weight. (Four
// columns a work-item, a 16-byte load and 8-byte stores, measured 211 ms against 192 a 2048-row chunk: not kept.)
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_dequant(__global const uint* restrict codes, __global const half* restrict scale,
                           __global const half* restrict offset, __global ushort* restrict w, uint K, uint N) {
  const uint n = get_global_id(0), r = get_global_id(1);
  const uint word = codes[(size_t)r * N + n];
  const size_t g = (size_t)(r / 32) * N + n;
  const float s = vload_half(g, scale), o = vload_half(g, offset);
  for (uint i = 0; i < 8; ++i) w[(size_t)(8 * r + i) * N + n] = rne_bf16(((float)((word >> (4 * i)) & 0xFu) + o) * s);
}
