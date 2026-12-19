// Muse Glimmer 1.5's decode attention (muse/muse_attn.cl at 32 / 2 heads) against a double softmax on the host: a
// sliding layer at positions where the 2048-key window (the query included) wraps the 8192-row ring and where it has not
// filled yet, and a global layer over every key. Bound: one bf16 ulp of each output, at least 2^-8's (the card's sums
// are fp32 in its own order, the host's double: an output that cancels to ~1e-6 differs by more than its own ulp).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/fq4.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"

namespace {

constexpr uint32_t QH = 32, KVH = 2, HD = 128, RING = 8192, WINDOW = 2048;

struct Case {
  bool sliding;
  uint32_t pos;
};

// Pack bf16 K and V rows into the global layer's 320 B/pos 4-bit layout (and overwrite kc/vc with the exact 4-bit
// round-tripped bf16 values for the fp64 softmax reference).
struct PackedKv {
  std::vector<uint32_t> k;
  std::vector<uint32_t> v;
  std::vector<uint32_t> so;
};
PackedKv pack_global_kv(uint32_t rows, std::vector<uint16_t>& kc, std::vector<uint16_t>& vc) {
  PackedKv p;
  p.k.assign(size_t(rows) * KVH * 16, 0);
  p.v.assign(size_t(rows) * KVH * 16, 0);
  p.so.assign(size_t(rows) * KVH * 8, 0);
  auto quant_grp = [](const float* x, uint32_t* q, uint32_t& so_out, float* dq) {
    float lo = x[0], hi = x[0];
    for (uint32_t i = 1; i < 32; ++i) {
      lo = std::min(lo, x[i]);
      hi = std::max(hi, x[i]);
    }
    float span = hi - lo;
    if (!(span > 0.0f)) span = std::fabs(hi);
    const uint16_t s16 = common::f32_to_f16_rne(std::max(span * float(1.0 / 15.0), 0x1p-24f));
    const float s = common::f16_to_f32(s16);
    const uint16_t o16 = common::f32_to_f16_rne(lo / s);
    const float o = common::f16_to_f32(o16);
    so_out = uint32_t(s16) | (uint32_t(o16) << 16);
    for (uint32_t i = 0; i < 32; ++i) {
      const uint32_t c = uint32_t(std::clamp(std::nearbyint(x[i] / s - o), 0.0f, 15.0f));
      q[i] = c;
      dq[i] = common::bf16_to_f32(common::f32_to_bf16((float(c) + o) * s));
    }
  };
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t j = 0; j < KVH; ++j) {
      uint16_t* kr = kc.data() + (size_t(r) * KVH + j) * HD;
      uint16_t* vr = vc.data() + (size_t(r) * KVH + j) * HD;
      uint32_t* pk = p.k.data() + (size_t(r) * KVH + j) * 16;
      uint32_t* pv = p.v.data() + (size_t(r) * KVH + j) * 16;
      uint32_t* ps = p.so.data() + (size_t(r) * KVH + j) * 8;
      // K: 4 groups, each dims 16*g..+15 and 64+16*g..+15
      uint32_t kq[HD];
      for (uint32_t g = 0; g < 4; ++g) {
        float x[32], dq[32];
        uint32_t q[32];
        for (uint32_t i = 0; i < 16; ++i) {
          x[i] = common::bf16_to_f32(kr[16 * g + i]);
          x[16 + i] = common::bf16_to_f32(kr[64 + 16 * g + i]);
        }
        quant_grp(x, q, ps[g], dq);
        for (uint32_t i = 0; i < 16; ++i) {
          kq[16 * g + i] = q[i];
          kq[64 + 16 * g + i] = q[16 + i];
          kr[16 * g + i] = common::f32_to_bf16(dq[i]);
          kr[64 + 16 * g + i] = common::f32_to_bf16(dq[16 + i]);
        }
      }
      for (uint32_t u = 0; u < 16; ++u) {
        uint32_t w = 0;
        for (uint32_t i = 0; i < 8; ++i) w |= kq[8 * u + i] << (4 * i);
        pk[u] = w;
      }
      // V: 4 groups of 32 consecutive dims, packed linearly 8 nibbles per uint
      uint32_t vq[HD];
      for (uint32_t g = 0; g < 4; ++g) {
        float x[32], dq[32];
        uint32_t q[32];
        for (uint32_t i = 0; i < 32; ++i) x[i] = common::bf16_to_f32(vr[32 * g + i]);
        quant_grp(x, q, ps[4 + g], dq);
        for (uint32_t i = 0; i < 32; ++i) {
          vq[32 * g + i] = q[i];
          vr[32 * g + i] = common::f32_to_bf16(dq[i]);
        }
      }
      for (uint32_t u = 0; u < 16; ++u) {
        uint32_t w = 0;
        for (uint32_t i = 0; i < 8; ++i) w |= vq[8 * u + i] << (4 * i);
        pv[u] = w;
      }
    }
  }
  return p;
}

}  // namespace

int main() {
  l0::Context ctx(0);
  l0::Queue q(ctx);
  l0::Fence fence(q);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  std::mt19937 rng(15);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  size_t bad = 0;
  for (const Case c : {Case{true, 9000}, Case{true, 700}, Case{false, 3000}}) {
    const uint32_t tgt = c.sliding ? 34 : 128;
    const std::string sfx = c.sliding ? "T34_Q32KV2_W2048_R8192" : "T128_Q32KV2_F";
    const uint32_t rows = c.sliding ? RING : c.pos + 1, lo = c.sliding && c.pos + 1 > WINDOW ? c.pos + 1 - WINDOW : 0;
    // q: bf16 (head norm x 3.87 makes them O(4)); K, V: bf16 of unit scale
    std::vector<uint16_t> qv(QH * HD);
    for (auto& x : qv) x = common::f32_to_bf16(4.0f * nd(rng));
    std::vector<uint16_t> kc(size_t(rows) * KVH * HD), vc(kc.size());
    for (auto& x : kc) x = common::f32_to_bf16(nd(rng));
    for (auto& x : vc) x = common::f32_to_bf16(nd(rng));
    if (!c.sliding) {
      // Force row 0 to all-zeros to exercise the 2^-24 f16 subnormal scale floor.
      std::fill(kc.begin(), kc.begin() + KVH * HD, uint16_t(0));
      std::fill(vc.begin(), vc.begin() + KVH * HD, uint16_t(0));
    }
    PackedKv pk;
    if (!c.sliding) pk = pack_global_kv(rows, kc, vc);
    auto row_of = [&](uint32_t p) { return c.sliding ? p & (RING - 1) : p; };

    std::vector<uint32_t> ctrl(32, 0);
    ctrl[0] = c.pos;
    ctrl[1] = 1;
    l0::Mem d_ctrl(ctx, l0::MemKind::Device, ctrl.size() * 4), d_q(ctx, l0::MemKind::Device, qv.size() * 2),
        d_k(ctx, l0::MemKind::Device, c.sliding ? kc.size() * 2 : pk.k.size() * 4),
        d_v(ctx, l0::MemKind::Device, c.sliding ? vc.size() * 2 : pk.v.size() * 4),
        d_so(ctx, l0::MemKind::Device, c.sliding ? 4 : pk.so.size() * 4),
        d_acc(ctx, l0::MemKind::Device, size_t(QH) * tgt * HD * 4),
        d_ms(ctx, l0::MemKind::Device, size_t(QH) * tgt * 8), d_out(ctx, l0::MemKind::Device, QH * HD * 2);
    imm.copy(d_ctrl.ptr(), ctrl.data(), ctrl.size() * 4);
    imm.copy(d_q.ptr(), qv.data(), qv.size() * 2);
    if (c.sliding) {
      imm.copy(d_k.ptr(), kc.data(), kc.size() * 2);
      imm.copy(d_v.ptr(), vc.data(), vc.size() * 2);
    } else {
      imm.copy(d_k.ptr(), pk.k.data(), pk.k.size() * 4);
      imm.copy(d_v.ptr(), pk.v.data(), pk.v.size() * 4);
      imm.copy(d_so.ptr(), pk.so.data(), pk.so.size() * 4);
    }
    l0::Module mod(ctx, kernels::path("muse_attn_M1_" + sfx));
    l0::Kernel dec = mod.kernel("muse_attn_decode"), red = mod.kernel("muse_attn_reduce");
    dec.group_size(32);
    red.group_size(HD);
    dec.arg_ptr(0, d_ctrl.ptr());
    dec.arg_ptr(1, d_q.ptr());
    dec.arg_ptr(2, d_k.ptr());
    dec.arg_ptr(3, d_v.ptr());
    if (c.sliding) {
      dec.arg_ptr(4, d_acc.ptr());
      dec.arg_ptr(5, d_ms.ptr());
    } else {
      dec.arg_ptr(4, d_so.ptr());
      dec.arg_ptr(5, d_acc.ptr());
      dec.arg_ptr(6, d_ms.ptr());
    }
    red.arg_ptr(0, d_ctrl.ptr());
    red.arg_ptr(1, d_acc.ptr());
    red.arg_ptr(2, d_ms.ptr());
    red.arg_ptr(3, d_out.ptr());
    l0::CmdList list = l0::CmdList::regular(ctx);
    list.launch(dec, KVH, tgt);
    list.launch(red, QH, 1);
    list.close();
    q.execute(list, &fence);
    fence.wait();
    std::vector<uint16_t> got(QH * HD);
    imm.copy(got.data(), d_out.ptr(), got.size() * 2);

    size_t n_bad = 0;
    for (uint32_t h = 0; h < QH; ++h) {
      const uint32_t j = h / (QH / KVH);
      std::vector<double> s;
      double mx = -1e300;
      for (uint32_t p = lo; p <= c.pos; ++p) {
        double a = 0;
        for (uint32_t d = 0; d < HD; ++d)
          a += double(common::bf16_to_f32(qv[h * HD + d])) *
               common::bf16_to_f32(kc[(size_t(row_of(p)) * KVH + j) * HD + d]);
        s.push_back(a / std::sqrt(128.0));
        mx = std::max(mx, s.back());
      }
      double z = 0;
      for (auto& x : s) z += (x = std::exp(x - mx));
      for (uint32_t d = 0; d < HD; ++d) {
        double o = 0;
        for (uint32_t p = lo; p <= c.pos; ++p)
          o += s[p - lo] * common::bf16_to_f32(vc[(size_t(row_of(p)) * KVH + j) * HD + d]);
        o /= z;
        const float g = common::bf16_to_f32(got[h * HD + d]);
        const double ulp = std::ldexp(1.0, std::ilogb(std::max(std::fabs(o), 0x1p-8)) - 7);
        if (std::fabs(g - o) > ulp && n_bad++ < 5)
          std::fprintf(stderr, "pos %u head %u dim %u: card %.6g, host %.6g\n", c.pos, h, d, g, o);
      }
    }
    std::printf("%s pos %u (keys %u..%u): %zu of %u outside one bf16 ulp\n", c.sliding ? "sliding" : "global", c.pos,
                lo, c.pos, n_bad, QH * HD);
    bad += n_bad;

    // Also test fused muse_attn_reduce_gate + muse_quant_row against host gate + act_int8 on `got` (exact bf16 o).
    {
      std::vector<uint16_t> gv(QH * HD), want_q(QH * HD);
      for (auto& x : gv) x = common::f32_to_bf16(2.0f * nd(rng));
      std::vector<uint16_t> y_bf16(QH * HD);
      for (uint32_t i = 0; i < QH * HD; ++i) {
        const float gf = common::bf16_to_f32(gv[i]);
        const float sig = common::bf16_to_f32(common::f32_to_bf16(1.0f / (1.0f + std::exp(-gf))));
        y_bf16[i] = common::f32_to_bf16(sig * common::bf16_to_f32(got[i]));
      }
      std::vector<int8_t> codes(QH * HD);
      const uint16_t sq = common::act_int8(y_bf16.data(), QH * HD, codes.data());
      for (uint32_t i = 0; i < QH * HD; ++i) want_q[i] = common::act_int8_value(y_bf16[i], codes[i], sq);

      l0::Mem d_g(ctx, l0::MemKind::Device, gv.size() * 2), d_am(ctx, l0::MemKind::Device, QH * 4),
          d_xq(ctx, l0::MemKind::Device, QH * HD * 2);
      imm.copy(d_g.ptr(), gv.data(), gv.size() * 2);
      l0::Module pmod(ctx, kernels::path("muse_prep_M1_W2048_R8192"));
      l0::Kernel rg = mod.kernel("muse_attn_reduce_gate"), qr = pmod.kernel("muse_quant_row");
      rg.group_size(HD);
      rg.arg_ptr(0, d_ctrl.ptr());
      rg.arg_ptr(1, d_acc.ptr());
      rg.arg_ptr(2, d_ms.ptr());
      rg.arg_ptr(3, d_g.ptr());
      rg.arg_ptr(4, d_out.ptr());
      rg.arg_ptr(5, d_am.ptr());
      qr.group_size(256);
      qr.arg_ptr(0, d_out.ptr());
      qr.arg_ptr(1, d_am.ptr());
      qr.arg(2, QH);
      qr.arg(3, QH * HD);
      qr.arg_ptr(4, d_xq.ptr());
      l0::CmdList gl = l0::CmdList::regular(ctx);
      gl.launch(rg, QH, 1);
      gl.launch(qr, QH * HD / 256, 1);
      gl.close();
      q.execute(gl, &fence);
      fence.wait();
      std::vector<uint16_t> got_q(QH * HD);
      imm.copy(got_q.data(), d_xq.ptr(), got_q.size() * 2);
      float amax = 0;
      for (uint16_t w : want_q) amax = std::max(amax, std::fabs(common::bf16_to_f32(w)));
      const float step = amax / 127.0f * 1.01f;
      size_t gdiff = 0, gfar = 0;
      for (uint32_t i = 0; i < QH * HD; ++i) {
        const float d = std::fabs(common::bf16_to_f32(got_q[i]) - common::bf16_to_f32(want_q[i]));
        gdiff += d != 0;
        gfar += d > step;
      }
      std::printf("  reduce_gate+quant %s pos %u: %zu one step apart, %zu further\n", c.sliding ? "sliding" : "global",
                  c.pos, gdiff, gfar);
      if (gfar || gdiff > (QH * HD) / 100) ++bad;
    }
  }

  // Prompt-pass flash attention (muse/muse_pf_attn.cl): odd C=17 covering pos 0, window edge, ring wrap, and global.
  for (const Case c : {Case{true, 0}, Case{true, 2040}, Case{true, 8180}, Case{false, 1000}}) {
    const uint32_t C = 17;
    const uint32_t rows = c.sliding ? RING : c.pos + C;
    const std::string bin = c.sliding ? "muse_pf_attn_Q32KV2_W2048_R8192" : "muse_pf_attn_Q32KV2_F";
    std::vector<uint16_t> qv(size_t(C) * QH * HD);
    for (auto& x : qv) x = common::f32_to_bf16(4.0f * nd(rng));
    std::vector<uint16_t> kc(size_t(rows) * KVH * HD), vc(kc.size());
    for (auto& x : kc) x = common::f32_to_bf16(nd(rng));
    for (auto& x : vc) x = common::f32_to_bf16(nd(rng));
    if (!c.sliding) {
      std::fill(kc.begin(), kc.begin() + KVH * HD, uint16_t(0));
      std::fill(vc.begin(), vc.begin() + KVH * HD, uint16_t(0));
    }
    PackedKv pk;
    if (!c.sliding) pk = pack_global_kv(rows, kc, vc);
    auto row_of = [&](uint32_t p) { return c.sliding ? p & (RING - 1) : p; };

    l0::Mem d_q(ctx, l0::MemKind::Device, qv.size() * 2),
        d_k(ctx, l0::MemKind::Device, c.sliding ? kc.size() * 2 : pk.k.size() * 4),
        d_v(ctx, l0::MemKind::Device, c.sliding ? vc.size() * 2 : pk.v.size() * 4),
        d_so(ctx, l0::MemKind::Device, c.sliding ? 4 : pk.so.size() * 4),
        d_out(ctx, l0::MemKind::Device, size_t(C) * QH * HD * 2);
    imm.copy(d_q.ptr(), qv.data(), qv.size() * 2);
    if (c.sliding) {
      imm.copy(d_k.ptr(), kc.data(), kc.size() * 2);
      imm.copy(d_v.ptr(), vc.data(), vc.size() * 2);
    } else {
      imm.copy(d_k.ptr(), pk.k.data(), pk.k.size() * 4);
      imm.copy(d_v.ptr(), pk.v.data(), pk.v.size() * 4);
      imm.copy(d_so.ptr(), pk.so.data(), pk.so.size() * 4);
    }
    l0::Module mod(ctx, kernels::path(bin));
    l0::Kernel fa = mod.kernel("muse_pf_flash_attn");
    fa.group_size(128);
    fa.arg_ptr(0, d_q.ptr());
    fa.arg_ptr(1, d_k.ptr());
    fa.arg_ptr(2, d_v.ptr());
    if (c.sliding) {
      fa.arg_ptr(3, d_out.ptr());
      fa.arg(4, c.pos);
      fa.arg(5, C);
    } else {
      fa.arg_ptr(3, d_so.ptr());
      fa.arg_ptr(4, d_out.ptr());
      fa.arg(5, c.pos);
      fa.arg(6, C);
    }
    l0::CmdList list = l0::CmdList::regular(ctx);
    list.launch(fa, (C + 3) / 4, KVH, 1);
    list.close();
    q.execute(list, &fence);
    fence.wait();
    std::vector<uint16_t> got(size_t(C) * QH * HD);
    imm.copy(got.data(), d_out.ptr(), got.size() * 2);

    size_t n_bad = 0;
    for (uint32_t r = 0; r < C; ++r) {
      const uint32_t pos_r = c.pos + r;
      const uint32_t lo = c.sliding && pos_r + 1 > WINDOW ? pos_r + 1 - WINDOW : 0;
      for (uint32_t h = 0; h < QH; ++h) {
        const uint32_t j = h / (QH / KVH);
        std::vector<double> s;
        double mx = -1e300;
        for (uint32_t p = lo; p <= pos_r; ++p) {
          double a = 0;
          for (uint32_t d = 0; d < HD; ++d)
            a += double(common::bf16_to_f32(qv[(size_t(r) * QH + h) * HD + d])) *
                 common::bf16_to_f32(kc[(size_t(row_of(p)) * KVH + j) * HD + d]);
          s.push_back(a / std::sqrt(128.0));
          mx = std::max(mx, s.back());
        }
        double z = 0;
        for (auto& x : s) z += (x = std::exp(x - mx));
        for (uint32_t d = 0; d < HD; ++d) {
          double o = 0;
          for (uint32_t p = lo; p <= pos_r; ++p)
            o += s[p - lo] * common::bf16_to_f32(vc[(size_t(row_of(p)) * KVH + j) * HD + d]);
          o /= z;
          const float g = common::bf16_to_f32(got[(size_t(r) * QH + h) * HD + d]);
          const double ulp = std::ldexp(1.0, std::ilogb(std::max(std::fabs(o), 0x1p-8)) - 7);
          if (std::fabs(g - o) > ulp && n_bad++ < 5)
            std::fprintf(stderr, "pf %s pos %u row %u head %u dim %u: card %.6g, host %.6g\n",
                         c.sliding ? "sliding" : "global", c.pos, r, h, d, g, o);
        }
      }
    }
    std::printf("pf %s pos %u C %u: %zu of %u outside one bf16 ulp\n", c.sliding ? "sliding" : "global", c.pos, C,
                n_bad, C * QH * HD);
    bad += n_bad;
  }
  CHECK_EQ(bad, size_t(0));
  std::puts("muse_attn_test OK");
  return 0;
}
