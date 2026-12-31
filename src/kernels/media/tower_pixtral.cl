// Helper kernels for Mistral 5 Nano's Pixtral vision tower (hidden 2048, 16 heads of 128, 30 layers, RMSNorm 1e-5,
// interleaved 2D axial RoPE, SwiGLU MLP of 6144, and 2x2 channel-interleaved patch merge to 8192).
#pragma OPENCL FP_CONTRACT OFF
#include "bf16.h"

#define VIS_H 2048
#define VIS_HEADS 16
#define VIS_HD 128
#define VIS_HALF 64
#define VIS_EPS 1e-5f

// RMSNorm over one VIS_H-wide row: bf16 in, bf16 weight, bf16 out.
// Grid: (rows, 1, 1) work-groups of 256 (8 elements per work-item).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void media_pixtral_rms_norm(__global const ushort* restrict x, __global const ushort* restrict w,
                                     __global ushort* restrict y) {
  __local float red[256];
  const uint lid = get_local_id(0);
  const size_t row = (size_t)get_group_id(0) * VIS_H;
  float v[VIS_H / 256];
  float s = 0.0f;
  for (uint i = 0; i < VIS_H / 256; ++i) {
    v[i] = bf16f(x[row + lid + i * 256]);
    s += v[i] * v[i];
  }
  red[lid] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint o = 128; o > 0; o >>= 1) {
    if (lid < o) red[lid] += red[lid + o];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float inv = 1.0f / sqrt(red[0] / (float)VIS_H + VIS_EPS);
  for (uint i = 0; i < VIS_H / 256; ++i) {
    const uint c = lid + i * 256;
    y[row + c] = rne_bf16(v[i] * inv * bf16f(w[c]));
  }
}

// QKV epilogue: round fused wq|wk|wv fp32 sums to bf16, apply 2D axial complex RoPE to interleaved pairs (2j, 2j+1)
// of Q and K (j < 32 uses patch row with inv_freq[0..31], j >= 32 uses patch col with inv_freq[32..63]), and write
// head-major qkv bf16 [3][16][rows_total][128].
// Grid: (rows_chunk, 1, 1) work-groups of 256 (64 pairs x 4 head phases).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void media_pixtral_qkv_rope(__global const float* restrict C, uint ldc,
                                     __global const float* restrict inv_freq, __global ushort* restrict qkv,
                                     uint first, uint rows_total, uint grid_w) {
  const uint lid = get_local_id(0);
  const uint r = get_group_id(0);
  const uint p = first + r;
  const uint j = lid % VIS_HALF;
  const uint phase = lid / VIS_HALF;
  const uint prow = p / grid_w;
  const uint pcol = p % grid_w;
  const float angle = (j < VIS_HALF / 2 ? (float)prow : (float)pcol) * inv_freq[j];
  const float cs = cos(angle), sn = sin(angle);
  __global const float* crow = C + (size_t)r * ldc;

  for (uint h = phase; h < VIS_HEADS; h += 4) {
    for (uint which = 0; which < 2; ++which) {
      const uint c1 = which * VIS_H + h * VIS_HD + 2 * j;
      const uint c2 = c1 + 1;
      const size_t o = (((size_t)which * VIS_HEADS + h) * rows_total + p) * VIS_HD + 2 * j;
      const float a = bf16f(rne_bf16(crow[c1]));
      const float b = bf16f(rne_bf16(crow[c2]));
      qkv[o] = rne_bf16(a * cs + (-b) * sn);
      qkv[o + 1] = rne_bf16(b * cs + a * sn);
    }
  }
  for (uint c = lid; c < VIS_H; c += 256) {
    const uint h = c / VIS_HD, d = c % VIS_HD;
    qkv[(((size_t)2 * VIS_HEADS + h) * rows_total + p) * VIS_HD + d] = rne_bf16(crow[2 * VIS_H + c]);
  }
}

// SwiGLU epilogue over fused w1|w3 fp32 sums C [rows_chunk][ldc]: out[r, c] = bf16(bf16(silu(bf16(w1))) * bf16(w3)).
// Grid: (rows_chunk, 1, 1) work-groups of 256.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void media_pixtral_swiglu(__global const float* restrict C, uint ldc, __global ushort* restrict out,
                                   uint ncols) {
  const uint lid = get_local_id(0);
  const size_t r = get_group_id(0);
  __global const float* crow = C + r * ldc;
  __global ushort* orow = out + r * ncols;
  for (uint c = lid; c < ncols; c += 256) {
    const float g = bf16f(rne_bf16(crow[c]));
    const float u = bf16f(rne_bf16(crow[ncols + c]));
    const float s = bf16f(rne_bf16(g / (1.0f + exp(-g))));
    orow[c] = rne_bf16(s * u);
  }
}

// 2x2 channel-interleaved spatial merge (F.unfold order: [d][4]) from raster [grid_h * grid_w][2048] to
// [(grid_h / 2) * (grid_w / 2)][8192].
// Grid: ((grid_h / 2) * (grid_w / 2), 1, 1) work-groups of 256.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void media_pixtral_patch_merge(__global const ushort* restrict src, __global ushort* restrict dst,
                                        uint grid_w) {
  const uint lid = get_local_id(0);
  const uint tok = get_group_id(0);
  const uint bw_n = grid_w >> 1;
  const uint bh = tok / bw_n;
  const uint bw = tok % bw_n;
  const size_t p0 = ((size_t)(2 * bh) * grid_w + (2 * bw)) * VIS_H;
  const size_t p1 = p0 + VIS_H;
  const size_t p2 = p0 + (size_t)grid_w * VIS_H;
  const size_t p3 = p2 + VIS_H;
  __global ushort* drow = dst + (size_t)tok * (VIS_H * 4);
  for (uint d = lid; d < VIS_H; d += 256) {
    drow[4 * d + 0] = src[p0 + d];
    drow[4 * d + 1] = src[p1 + d];
    drow[4 * d + 2] = src[p2 + d];
    drow[4 * d + 3] = src[p3 + d];
  }
}
