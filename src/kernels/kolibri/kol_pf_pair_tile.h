// kol_pf_pair_tile.h - one KV tile of kol_pf_attn.cl's PAIR walk (the body of its tile loop, included twice):
// PAIR_TILE_BIAS 0 for the full layers' far tiles, where no row of the block lies within the relative bias's 1024 keys
// (the bias is 0 there either way), so that loop carries none of the bias code's registers; 1 for the rest.
#ifdef KV_PAGED
    // the tile's page: its rows' delta from its keys (uint, wrapping) and the surface's end at depth or the page's end
    const uint kpg = t0 / KV_PAGED, kdelta = pages[kpg] * KV_PAGED - kpg * KV_PAGED;
    const int kv_h = (int)(min(depth, kpg * KV_PAGED + KV_PAGED) + kdelta);
#endif
    // S for this sub-group's key atoms b = 2k + bb (lane = key t0 + 16 b + l), both row blocks.
    float8 sacc[2][2];
#pragma unroll
    for (uint rb = 0; rb < RBS; ++rb) sacc[rb][0] = sacc[rb][1] = (float8)(0.0f);
#if KV8_I8S
    int8 iacc[2][2];
#pragma unroll
    for (uint rb = 0; rb < RBS; ++rb) iacc[rb][0] = iacc[rb][1] = (int8)(0);
#pragma unroll
    for (uint c = 0; c < NDA / 2; ++c)
#pragma unroll
      for (uint bb = 0; bb < 2u; ++bb) {
        uint k4[8];   // lane = key, word z = dims 32 c + 4 z .. + 3: the int8 DPAS B operand
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)Kc, KV_HEADS * HD, KDEPTH,
            KV_HEADS * HD, (int2)((int)((j * HD + 32u * c) / 4u), (int)KROW(t0 + 16u * (2u * k + bb))), k4);
#pragma unroll
        for (uint rb = 0; rb < RBS; ++rb)
          iacc[rb][bb] = intel_sub_group_i8_i8_matrix_mad_k32(qi[rb][c], as_int8(vload8(0, k4)), iacc[rb][bb]);
      }
#pragma unroll
    for (uint bb = 0; bb < 2u; ++bb) {
      const float ksc = vload_half((size_t)KSROW(min(t0 + 16u * (2u * k + bb) + l, depth - 1)) * KV_HEADS + j,
                                   (__global const half*)Ks);
      sacc[0][bb] = (convert_float8(iacc[0][bb]) * qsr[0]) * ksc;
      sacc[1][bb] = (convert_float8(iacc[1][bb]) * qsr[1]) * ksc;
    }
#elif KV8_SHARE
    barrier(CLK_LOCAL_MEM_FENCE);                                       // the last tile's V and P reads are done
    for (uint u = s; u < 16u; u += SGS) {
      uint k4[8], kb[16];
      intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)Kc, KV_HEADS * HD, KDEPTH,
          KV_HEADS * HD, (int2)((int)((j * HD + 32u * (u >> 2)) / 4u), (int)KROW(t0 + 16u * (u & 3u))), k4);
#pragma unroll
      for (uint z = 0; z < 8u; ++z) {
        const char4 c4 = as_char4(k4[z]);
        kb[2u * z] = i8_bf16(c4.s0) | i8_bf16(c4.s1) << 16;
        kb[2u * z + 1u] = i8_bf16(c4.s2) | i8_bf16(c4.s3) << 16;
      }
      intel_sub_group_block_write8(KV8_UNIT(u), vload8(0, kb));
      intel_sub_group_block_write8(KV8_UNIT(u) + 128u, vload8(1, kb));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (uint kk = 0; kk < NDA; kk += 2)
#pragma unroll
      for (uint bb = 0; bb < 2u; ++bb) {
        const uint u = 2u * kk + 2u * k + bb;                           // dims 16 kk .., key atom 2 k + bb
        const int8 k0 = as_int8(intel_sub_group_block_read8(KV8_UNIT(u)));
        const int8 k1 = as_int8(intel_sub_group_block_read8(KV8_UNIT(u) + 128u));
#pragma unroll
        for (uint rb = 0; rb < RBS; ++rb) {
          sacc[rb][bb] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[rb][kk], k0, sacc[rb][bb]);
#if QSPLIT
          sacc[rb][bb] = intel_sub_group_bf16_bf16_matrix_mad_k16(ql[rb][kk], k0, sacc[rb][bb]);
#endif
          sacc[rb][bb] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[rb][kk + 1], k1, sacc[rb][bb]);
#if QSPLIT
          sacc[rb][bb] = intel_sub_group_bf16_bf16_matrix_mad_k16(ql[rb][kk + 1], k1, sacc[rb][bb]);
#endif
        }
      }
#pragma unroll
    for (uint bb = 0; bb < 2u; ++bb) {
      const float ksc = vload_half((size_t)KSROW(min(t0 + 16u * (2u * k + bb) + l, depth - 1)) * KV_HEADS + j,
                                   (__global const half*)Ks);
      sacc[0][bb] *= ksc;
      sacc[1][bb] *= ksc;
    }
#elif KV8
#pragma unroll
    for (uint kk = 0; kk < NDA; kk += 2)
#pragma unroll
      for (uint bb = 0; bb < 2u; ++bb) {
        uint k4[8], kb[16];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)Kc, KV_HEADS * HD, KDEPTH,
            KV_HEADS * HD, (int2)((int)((j * HD + 16u * kk) / 4u), (int)KROW(t0 + 16u * (2u * k + bb))), k4);
#pragma unroll
        for (uint z = 0; z < 8u; ++z) {
          const char4 c4 = as_char4(k4[z]);
          kb[2u * z] = i8_bf16(c4.s0) | i8_bf16(c4.s1) << 16;
          kb[2u * z + 1u] = i8_bf16(c4.s2) | i8_bf16(c4.s3) << 16;
        }
#pragma unroll
        for (uint rb = 0; rb < RBS; ++rb) {
          sacc[rb][bb] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[rb][kk], as_int8(vload8(0, kb)), sacc[rb][bb]);
          sacc[rb][bb] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[rb][kk + 1], as_int8(vload8(1, kb)), sacc[rb][bb]);
        }
      }
#pragma unroll
    for (uint bb = 0; bb < 2u; ++bb) {
      const float ksc = vload_half((size_t)KSROW(min(t0 + 16u * (2u * k + bb) + l, depth - 1)) * KV_HEADS + j,
                                   (__global const half*)Ks);
      sacc[0][bb] *= ksc;
      sacc[1][bb] *= ksc;
    }
#else
#pragma unroll
    for (uint kk = 0; kk < NDA; ++kk)
#pragma unroll
      for (uint bb = 0; bb < 2u; ++bb) {
#if PAIR_K2D
        uint kb[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)Kc, KV_HEADS * HD * 2, SLIDING ? RING : KDEPTH,
            KV_HEADS * HD * 2, (int2)((int)((j * HD + 16u * kk) / 2u), (int)KROW(t0 + 16u * (2u * k + bb))), kb);
        const int8 kw = as_int8(vload8(0, kb));
#else
        const uint row = KROW(min(t0 + 16u * (2u * k + bb) + l, depth - 1));
        const __global uint* words = (const __global uint*)(Kc + (size_t)row * KV_HEADS * HD + j * HD + 16u * kk);
        const int8 kw = as_int8(vload8(0, words));
#endif
#pragma unroll
        for (uint rb = 0; rb < RBS; ++rb) {
          sacc[rb][bb] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[rb][kk], kw, sacc[rb][bb]);
#if QSPLIT
          sacc[rb][bb] = intel_sub_group_bf16_bf16_matrix_mad_k16(ql[rb][kk], kw, sacc[rb][bb]);
#endif
        }
      }
#endif
    // The relative bias (the 8-row form's KOL_BIAS for this sub-group's atoms: atom b's previous column is b - 1's),
    // the mask, this half's row maxima. One key atom's bias at a time, folded into its scores before the next: the
    // same fma chain a value (d ascending), 8 bias values live instead of 16.
#pragma unroll
    for (uint rb = 0; rb < RBS; ++rb) {
      const uint q0 = p0 + 8u * rb, rr = r0 + 8u * rb;
      float8 tmax = (float8)(-INFINITY), red;
#pragma unroll
      for (uint bb = 0; bb < 2u; ++bb) {
        float8 bias = (float8)(0.0f);
#if PAIR_TILE_BIAS
        if ((int)q0 - (int)(t0 + KT - 1u) < 1024) {
          const int dcol = (int)q0 - (int)t0 - (int)l - 16 * (int)(2u * k + bb);
#pragma unroll
          for (uint d = 0; d < 16; ++d) {
            const float prev = table[d * 1024 + clamp(dcol + 16, 0, 1023)];
            const float cur = table[d * 1024 + clamp(dcol, 0, 1023)];
#define PAIR_BIAS_ROW(r) \
  bias.s##r = fma(sub_group_broadcast(rqv[rb][r], d), intel_sub_group_shuffle_up(prev, cur, (uint)(r)), bias.s##r);
            PAIR_BIAS_ROW(0) PAIR_BIAS_ROW(1) PAIR_BIAS_ROW(2) PAIR_BIAS_ROW(3)
            PAIR_BIAS_ROW(4) PAIR_BIAS_ROW(5) PAIR_BIAS_ROW(6) PAIR_BIAS_ROW(7)
#undef PAIR_BIAS_ROW
          }
        }
#endif
        const uint key = t0 + 16u * (2u * k + bb) + l;
#if SLIDING
#define PAIR_VISIBLE(r) (key <= q0 + r && key < depth && key + (uint)WINDOW > q0 + r)
#else
#define PAIR_VISIBLE(r) (key <= q0 + r && key < depth)
#endif
#define PAIR_MASK(r)                                                                                        \
  sacc[rb][bb].s##r = PAIR_VISIBLE(r) && rr + r < C                                                         \
      ? score_of(sacc[rb][bb].s##r) + (q0 + r - key < 1024u ? bias.s##r : 0.f) * LOG2_DOMAIN : -INFINITY;
        PAIR_MASK(0) PAIR_MASK(1) PAIR_MASK(2) PAIR_MASK(3) PAIR_MASK(4) PAIR_MASK(5) PAIR_MASK(6) PAIR_MASK(7)
#undef PAIR_MASK
#undef PAIR_VISIBLE
        tmax = fmax(tmax, sacc[rb][bb]);
      }
#define PAIR_RED(r) red.s##r = sub_group_reduce_max(tmax.s##r);
      PAIR_RED(0) PAIR_RED(1) PAIR_RED(2) PAIR_RED(3) PAIR_RED(4) PAIR_RED(5) PAIR_RED(6) PAIR_RED(7)
#undef PAIR_RED
      if (l == 0) vstore8(red, 0, smax + hp * 32u + k * 16u + 8u * rb);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#if KV8_SHARE
    // V's tile widened into kvw: unit 8 hv + da = key atoms 2 hv, 2 hv + 1 x dim atom da, the 8-row form's VNNI words.
#define KV8_SHARE_V()                                                                                       \
  for (uint u = s; u < 2u * NDA; u += SGS) {                                                                \
    uint v4[8], vb[16];                                                                                     \
    intel_sub_group_2d_block_read_transform_8b_32r16x1c((__global void*)Vc, KV_HEADS * HD, KDEPTH,          \
        KV_HEADS * HD, (int2)((int)(j * HD + 16u * (u & 7u)), (int)KROW(t0 + 32u * (u >> 3))), v4);          \
    _Pragma("unroll") for (uint z = 0; z < 8u; ++z) {                                                       \
      const char4 c4 = as_char4(v4[z]);                                                                     \
      vb[2u * z] = i8_bf16(c4.s0) | i8_bf16(c4.s1) << 16;                                                   \
      vb[2u * z + 1u] = i8_bf16(c4.s2) | i8_bf16(c4.s3) << 16;                                              \
    }                                                                                                       \
    intel_sub_group_block_write8(kvw + u * 256u, vload8(0, vb));                                            \
    intel_sub_group_block_write8(kvw + u * 256u + 128u, vload8(1, vb));                                     \
  }
    KV8_SHARE_V()
#endif
    float8 corr[2];
#pragma unroll
    for (uint rb = 0; rb < RBS; ++rb) {
      const float8 mnew =
          fmax(m[rb], fmax(vload8(0, smax + hp * 32u + 8u * rb), vload8(0, smax + hp * 32u + 16u + 8u * rb)));
      const float8 msafe = m_safe(mnew);
      corr[rb] = EXPF(m[rb] - msafe);
      m[rb] = mnew;
      float8 part = (float8)(0.0f);
#pragma unroll
      for (uint bb = 0; bb < 2u; ++bb) {
        const uint b = 2u * k + bb;
        const float8 p = EXPF(sacc[rb][bb] - msafe);
        sacc[rb][bb] = p;                       // kept for sub-group 1's sum
        part += p;
#if KV8
        const float8 pv = p * vload_half((size_t)KSROW(min(t0 + 16u * b + l, depth - 1)) * KV_HEADS + j,
                                         (__global const half*)Vs);
#else
        const float8 pv = p;
#endif
#if PV_ONE
        short8 hi;
#define PAIR_CV(r) hi.s##r = as_short(rne_bf16(pv.s##r));
        PAIR_CV(0) PAIR_CV(1) PAIR_CV(2) PAIR_CV(3) PAIR_CV(4) PAIR_CV(5) PAIR_CV(6) PAIR_CV(7)
#undef PAIR_CV
        intel_sub_group_block_write_us8(sp + (rb * 4u + b) * 128u, as_ushort8(hi));
#else
        short8 hi, lo;
#define PAIR_CV(r)                                                                                          \
  {                                                                                                         \
    const ushort hb = rne_bf16(pv.s##r);                                                                    \
    hi.s##r = as_short(hb);                                                                                 \
    lo.s##r = as_short(rne_bf16(pv.s##r - bf16f(hb)));                                                      \
  }
        PAIR_CV(0) PAIR_CV(1) PAIR_CV(2) PAIR_CV(3) PAIR_CV(4) PAIR_CV(5) PAIR_CV(6) PAIR_CV(7)
#undef PAIR_CV
        intel_sub_group_block_write_us8(sp + (rb * 4u + b) * 128u, as_ushort8(hi));
        intel_sub_group_block_write_us8(sp + 1024u + (rb * 4u + b) * 128u, as_ushort8(lo));
#endif
      }
      if (k == 0) intel_sub_group_block_write8((__local uint*)(sa + rb * 128u), as_uint8(part));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (k == 1) {
#pragma unroll
      for (uint rb = 0; rb < RBS; ++rb) {
        float8 psum = as_float8(intel_sub_group_block_read8((__local const uint*)(sa + rb * 128u)));
        psum += sacc[rb][0];
        psum += sacc[rb][1];
        float8 rsum;
#define PAIR_SUM(r) rsum.s##r = sub_group_reduce_add(psum.s##r);
        PAIR_SUM(0) PAIR_SUM(1) PAIR_SUM(2) PAIR_SUM(3) PAIR_SUM(4) PAIR_SUM(5) PAIR_SUM(6) PAIR_SUM(7)
#undef PAIR_SUM
        lsum[rb] = lsum[rb] * corr[rb] + rsum;
      }
    }
#pragma unroll
    for (uint rb = 0; rb < RBS; ++rb)
#pragma unroll
      for (uint dd = 0; dd < NDA / 2; ++dd) o[rb][dd] *= corr[rb];
    // O += P V over this sub-group's dim atoms 4k + dd, key atoms in order.
#if KV8_SHARE
#pragma unroll
    for (uint b = 0; b < NKA; b += 2) {
      short8 pa[2][2], pl[2][2];
#pragma unroll
      for (uint rb = 0; rb < RBS; ++rb)
#pragma unroll
        for (uint ks = 0; ks < 2u; ++ks) {
          pa[rb][ks] = as_short8(intel_sub_group_block_read_us8(sp + (rb * 4u + b + ks) * 128u));
#if !PV_ONE
          pl[rb][ks] = as_short8(intel_sub_group_block_read_us8(sp + 1024u + (rb * 4u + b + ks) * 128u));
#endif
        }
#pragma unroll
      for (uint dd = 0; dd < NDA / 2; ++dd)
#pragma unroll
        for (uint ks = 0; ks < 2u; ++ks) {
          const int8 vv = as_int8(intel_sub_group_block_read8(kvw + (4u * b + 4u * k + dd) * 256u + 128u * ks));
#pragma unroll
          for (uint rb = 0; rb < RBS; ++rb) {
            o[rb][dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[rb][ks], vv, o[rb][dd]);
#if !PV_ONE
            o[rb][dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[rb][ks], vv, o[rb][dd]);
#endif
          }
        }
    }
#undef KV8_SHARE_V
#elif KV8
#pragma unroll
    for (uint b = 0; b < NKA; b += 2) {
      short8 pa[2][2], pl[2][2];
#pragma unroll
      for (uint rb = 0; rb < RBS; ++rb)
#pragma unroll
        for (uint ks = 0; ks < 2u; ++ks) {
          pa[rb][ks] = as_short8(intel_sub_group_block_read_us8(sp + (rb * 4u + b + ks) * 128u));
#if !PV_ONE
          pl[rb][ks] = as_short8(intel_sub_group_block_read_us8(sp + 1024u + (rb * 4u + b + ks) * 128u));
#endif
        }
#pragma unroll
      for (uint dd = 0; dd < NDA / 2; dd += 2) {
        uint vb[32];
#pragma unroll
        for (uint c = 0; c < 2u; ++c) {
          uint v4[8];
          intel_sub_group_2d_block_read_transform_8b_32r16x1c((__global void*)Vc, KV_HEADS * HD, KDEPTH,
              KV_HEADS * HD, (int2)((int)(j * HD + 16u * (4u * k + dd + c)), (int)KROW(t0 + 16u * b)), v4);
#pragma unroll
          for (uint z = 0; z < 8u; ++z) {
            const char4 c4 = as_char4(v4[z]);
            vb[c * 16u + 2u * z] = i8_bf16(c4.s0) | i8_bf16(c4.s1) << 16;
            vb[c * 16u + 2u * z + 1u] = i8_bf16(c4.s2) | i8_bf16(c4.s3) << 16;
          }
        }
#pragma unroll
        for (uint c = 0; c < 2u; ++c)
#pragma unroll
          for (uint ks = 0; ks < 2u; ++ks) {
            const int8 vv = as_int8(vload8(0, vb + c * 16u + 8u * ks));
#pragma unroll
            for (uint rb = 0; rb < RBS; ++rb) {
              o[rb][dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[rb][ks], vv, o[rb][dd + c]);
#if !PV_ONE
              o[rb][dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[rb][ks], vv, o[rb][dd + c]);
#endif
            }
          }
      }
    }
#elif PAIR_V2D
#pragma unroll
    for (uint b = 0; b < NKA; b += 2) {
      short8 pa[2][2], pl[2][2];
#pragma unroll
      for (uint rb = 0; rb < RBS; ++rb)
#pragma unroll
        for (uint ks = 0; ks < 2u; ++ks) {
          pa[rb][ks] = as_short8(intel_sub_group_block_read_us8(sp + (rb * 4u + b + ks) * 128u));
#if !PV_ONE
          pl[rb][ks] = as_short8(intel_sub_group_block_read_us8(sp + 1024u + (rb * 4u + b + ks) * 128u));
#endif
        }
#pragma unroll
      for (uint dp = 0; dp < 4u; dp += 2) {
        uint vb[32];   // vb[16 c + 8 ks + z]: keys 16 (b + ks) + 2 z, + 1 of dim atom 4 k + dp + c (lane = dim)
#if SLIDING
        const int v_h = t0 + KT > depth ? (int)KROW(depth - 1u) + 1 : RING;
#else
        const int v_h = KDEPTH;
#endif
        intel_sub_group_2d_block_read_transform_16b_32r16x2c((__global void*)Vc, KV_HEADS * HD * 2, v_h,
            KV_HEADS * HD * 2, (int2)((int)(j * HD + 64u * k + 16u * dp), (int)KROW(t0 + 16u * b)), vb);
#pragma unroll
        for (uint ks = 0; ks < 2u; ++ks)
#pragma unroll
          for (uint c = 0; c < 2u; ++c) {
            const int8 vv = as_int8(vload8(0, vb + c * 16u + 8u * ks));
#pragma unroll
            for (uint rb = 0; rb < RBS; ++rb) {
              o[rb][dp + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[rb][ks], vv, o[rb][dp + c]);
#if !PV_ONE
              o[rb][dp + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[rb][ks], vv, o[rb][dp + c]);
#endif
            }
          }
      }
    }
#else
#pragma unroll
    for (uint b = 0; b < NKA; ++b) {
      short8 pa[2], pl[2];
#pragma unroll
      for (uint rb = 0; rb < RBS; ++rb) {
        pa[rb] = as_short8(intel_sub_group_block_read_us8(sp + (rb * 4u + b) * 128u));
#if !PV_ONE
        pl[rb] = as_short8(intel_sub_group_block_read_us8(sp + 1024u + (rb * 4u + b) * 128u));
#endif
      }
      ushort vk[16][4];   // key 16 b + kk's dims 64 k + 16 c + lane
#pragma unroll
      for (uint kk = 0; kk < 16; ++kk) {
        const uint row = KROW(min(t0 + 16u * b + kk, depth - 1));
        vstore4(intel_sub_group_block_read_us4(Vc + (size_t)row * KV_HEADS * HD + j * HD + 64u * k), 0, vk[kk]);
      }
#pragma unroll
      for (uint c = 0; c < 4u; ++c) {
        uint pairs[8];
#pragma unroll
        for (uint kk = 0; kk < 8; ++kk) pairs[kk] = (uint)vk[2 * kk][c] | ((uint)vk[2 * kk + 1][c] << 16);
        const int8 vv = as_int8(vload8(0, pairs));
#pragma unroll
        for (uint rb = 0; rb < RBS; ++rb) {
          o[rb][c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[rb], vv, o[rb][c]);
#if !PV_ONE
          o[rb][c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[rb], vv, o[rb][c]);
#endif
        }
      }
    }
#endif
