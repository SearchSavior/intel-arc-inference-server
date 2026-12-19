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
    const uint32_t tgt = c.sliding ? 34 : 32;
    const std::string sfx = c.sliding ? "T34_Q32KV2_W2048_R8192" : "T32_Q32KV2_F";
    const uint32_t rows = c.sliding ? RING : c.pos + 1, lo = c.sliding && c.pos + 1 > WINDOW ? c.pos + 1 - WINDOW : 0;
    // q: bf16 values as fp32 (head norm x 3.87 makes them O(4)); K, V: bf16 of unit scale
    std::vector<float> qv(QH * HD);
    for (auto& x : qv) x = common::bf16_to_f32(common::f32_to_bf16(4.0f * nd(rng)));
    std::vector<uint16_t> kc(size_t(rows) * KVH * HD), vc(kc.size());
    for (auto& x : kc) x = common::f32_to_bf16(nd(rng));
    for (auto& x : vc) x = common::f32_to_bf16(nd(rng));
    auto row_of = [&](uint32_t p) { return c.sliding ? p & (RING - 1) : p; };

    std::vector<uint32_t> ctrl(32, 0);
    ctrl[0] = c.pos;
    ctrl[1] = 1;
    l0::Mem d_ctrl(ctx, l0::MemKind::Device, ctrl.size() * 4), d_q(ctx, l0::MemKind::Device, qv.size() * 4),
        d_k(ctx, l0::MemKind::Device, kc.size() * 2), d_v(ctx, l0::MemKind::Device, vc.size() * 2),
        d_acc(ctx, l0::MemKind::Device, size_t(QH) * tgt * HD * 4),
        d_ms(ctx, l0::MemKind::Device, size_t(QH) * tgt * 8), d_out(ctx, l0::MemKind::Device, QH * HD * 2);
    imm.copy(d_ctrl.ptr(), ctrl.data(), ctrl.size() * 4);
    imm.copy(d_q.ptr(), qv.data(), qv.size() * 4);
    imm.copy(d_k.ptr(), kc.data(), kc.size() * 2);
    imm.copy(d_v.ptr(), vc.data(), vc.size() * 2);
    l0::Module mod(ctx, kernels::path("muse_attn_M1_" + sfx));
    l0::Kernel dec = mod.kernel("muse_attn_decode"), red = mod.kernel("muse_attn_reduce");
    dec.group_size(32);
    red.group_size(HD);
    dec.arg_ptr(0, d_ctrl.ptr());
    dec.arg_ptr(1, d_q.ptr());
    dec.arg_ptr(2, d_k.ptr());
    dec.arg_ptr(3, d_v.ptr());
    dec.arg_ptr(4, d_acc.ptr());
    dec.arg_ptr(5, d_ms.ptr());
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
          a += double(qv[h * HD + d]) * common::bf16_to_f32(kc[(size_t(row_of(p)) * KVH + j) * HD + d]);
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
  }
  CHECK_EQ(bad, size_t(0));
  std::puts("muse_attn_test OK");
  return 0;
}
