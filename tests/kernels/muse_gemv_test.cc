// gemv.cl's GEMV_FQ4 forms (Muse Glimmer 1.5's decode linears, loader/muse15_layout.h) on the card: every built
// variant (CMake's B70_MUSE_GEMV_SHAPES, both forms, each split S) against a host reference, then timed.
//
// The weights are a random packed fractional_q4 linear repacked by loader::muse_repack_rows; the activation row is the
// qat recipe's: a bf16 row through common::act_int8, the GEMV reading act_int8_value's bf16(c x s). The reference is
// double: the table and exact forms sum the trained bf16 weights (Fq4Packed::bf16_at), the s4-bias form the fp32
// (q + o) x s it multiplies by. Bound: 1e-4 of the row's sum of |w x| (fp32 accumulation over up to 19,968 k).
//
// Timing as gemv_harness.h's: one list of launches cycling through enough copies of the weights to miss L2, the
// median of five replays. GB/s counts the weight form's bytes (codes + its side arrays).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/fq4.h"
#include "gemv_harness.h"
#include "loader/muse15_layout.h"
#include "loader/muse15_repack.h"

namespace {

using loader::MuseWeightForm;

struct Src {
  uint32_t K, N;
  std::vector<uint8_t> codes;
  std::vector<uint16_t> scale, offset;
  common::Fq4Packed view() const { return {K, N, codes.data(), scale.data(), offset.data()}; }
};

Src random_src(uint32_t K, uint32_t N, uint32_t seed) {
  Src s{K, N, std::vector<uint8_t>(size_t(N) * K / 2), {}, {}};
  std::mt19937_64 rng(seed);
  for (size_t i = 0; i < s.codes.size(); i += 8) {
    const uint64_t r = rng();
    std::memcpy(&s.codes[i], &r, std::min<size_t>(8, s.codes.size() - i));
  }
  std::uniform_real_distribution<float> sc(2e-3f, 2e-2f), of(-15.0f, 0.0f);
  s.scale.resize(size_t(N) * K / 256);
  s.offset.resize(s.scale.size());
  for (size_t i = 0; i < s.scale.size(); ++i) {
    s.scale[i] = common::f32_to_f16_rne(sc(rng));
    s.offset[i] = common::f32_to_f16_rne(of(rng));
  }
  return s;
}

// x: K bf16 values through the qat int8 activation, as the GEMV reads them.
std::vector<uint16_t> act_row(uint32_t K) {
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> raw(K), x(K);
  for (auto& v : raw) v = common::f32_to_bf16(nd(rng));
  std::vector<int8_t> c(K);
  const uint16_t s = common::act_int8(raw.data(), K, c.data());
  for (uint32_t k = 0; k < K; ++k) x[k] = common::act_int8_value(raw[k], c[k], s);
  return x;
}

// ref[n] and the row's sum of |w x|, on every core.
void reference(const common::Fq4Packed& w, const std::vector<uint16_t>& x, MuseWeightForm f, std::vector<double>& ref,
               std::vector<double>& mag) {
  ref.assign(w.N, 0);
  mag.assign(w.N, 0);
  const unsigned T = std::max(1u, std::thread::hardware_concurrency());
  std::vector<std::thread> th;
  for (unsigned t = 0; t < T; ++t)
    th.emplace_back([&, t] {
      for (uint32_t n = t; n < w.N; n += T) {
        double a = 0, m = 0;
        for (uint32_t k = 0; k < w.K; ++k) {
          const double wv = f == MuseWeightForm::S4Bias ? w.at(n, k) : common::bf16_to_f32(w.bf16_at(n, k));
          const double p = wv * common::bf16_to_f32(x[k]);
          a += p;
          m += std::fabs(p);
        }
        ref[n] = a;
        mag[n] = m;
      }
    });
  for (auto& t : th) t.join();
}

struct Shape {
  uint32_t K, N;
  const char* name;
};

}  // namespace

int main() {
  const Shape shapes[] = {{6656, 8704, "q|k|v|g"},
                          {4096, 6656, "o_proj"},
                          {6656, 39936, "gate|up"},
                          {19968, 6656, "down"},
                          {6656, 202048, "lm_head"}};
  l0::Context ctx(0);
  l0::Queue q(ctx);
  l0::Fence fence(q);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  std::printf("%-8s %-7s %2s %9s %8s %10s\n", "linear", "form", "S", "us", "GB/s", "max err/bound");
  for (const Shape& sh : shapes) {
    const Src src = random_src(sh.K, sh.N, sh.K * 7919u + sh.N);
    const std::vector<uint16_t> x = act_row(sh.K);
    for (MuseWeightForm f : {MuseWeightForm::Table, MuseWeightForm::S4Bias, MuseWeightForm::Exact}) {
      loader::MuseHostLinear lin;
      loader::muse_linear_init(f, sh.K, sh.N, lin);
      loader::muse_repack_rows(f, src.view(), sh.N, 0, lin);
      std::vector<double> ref, mag;
      reference(src.view(), x, f, ref, mag);
      const size_t wbytes = lin.bytes();
      const int NB = std::max(2, int((72u << 20) / wbytes) + 1);
      const void* side = f == MuseWeightForm::Table ? static_cast<const void*>(lin.table.data())
                                                    : static_cast<const void*>(lin.scale.data());
      const size_t side_bytes = f == MuseWeightForm::Table ? lin.table.size() * 2 : lin.scale.size() * 2;
      std::vector<l0::Mem> wb, sb, bb;
      for (int i = 0; i < NB; ++i) {
        wb.emplace_back(ctx, l0::MemKind::Device, lin.codes.size() * 4);
        imm.copy(wb.back().ptr(), lin.codes.data(), lin.codes.size() * 4);
        sb.emplace_back(ctx, l0::MemKind::Device, side_bytes);
        imm.copy(sb.back().ptr(), side, side_bytes);
        if (f == MuseWeightForm::S4Bias) {
          bb.emplace_back(ctx, l0::MemKind::Device, lin.bias.size() * 4);
          imm.copy(bb.back().ptr(), lin.bias.data(), lin.bias.size() * 4);
        } else if (f == MuseWeightForm::Exact) {
          bb.emplace_back(ctx, l0::MemKind::Device, lin.offset.size() * 2);
          imm.copy(bb.back().ptr(), lin.offset.data(), lin.offset.size() * 2);
        }
      }
      l0::Mem xb(ctx, l0::MemKind::Device, x.size() * 2);
      imm.copy(xb.ptr(), x.data(), x.size() * 2);
      for (uint32_t S : {1u, 2u, 4u, 8u}) {
        if ((sh.K / 64) % S) continue;
        const std::string var = "gemv_fq4_F" + std::to_string(int(f) + 1) + "_M1_K" +
                                std::to_string(sh.K) + "_N" + std::to_string(sh.N) + "_S" + std::to_string(S);
        l0::Mem ob(ctx, l0::MemKind::Device, size_t(S) * sh.N * 4);
        l0::Module mod(ctx, kernels::path(var));
        l0::Kernel k = mod.kernel("gemv");
        k.group_size(64);
        auto bind = [&](int i) {
          int a = 0;
          k.arg_ptr(a++, wb[i].ptr());
          k.arg_ptr(a++, sb[i].ptr());
          if (f != MuseWeightForm::Table) k.arg_ptr(a++, bb[i].ptr());
          k.arg_ptr(a++, xb.ptr());
          k.arg_ptr(a++, ob.ptr());
        };
        {
          l0::CmdList list = l0::CmdList::regular(ctx);
          bind(0);
          list.launch(k, sh.N / 64, S);
          list.close();
          q.execute(list, &fence);
          fence.wait();
        }
        std::vector<float> part(size_t(S) * sh.N);
        imm.copy(part.data(), ob.ptr(), part.size() * 4);
        double worst = 0;
        for (uint32_t n = 0; n < sh.N; ++n) {
          double got = 0;
          for (uint32_t s = 0; s < S; ++s) got += part[size_t(s) * sh.N + n];
          worst = std::max(worst, std::fabs(got - ref[n]) / (1e-4 * mag[n] + 1e-30));
        }
        const int launches = 40;
        l0::CmdList list = l0::CmdList::regular(ctx);
        for (int i = 0; i < launches; ++i) {
          bind(i % NB);
          list.launch(k, sh.N / 64, S);
        }
        list.close();
        const double us = time_list(q, fence, list, launches);
        std::printf("%-8s %-7s %2u %9.1f %8.1f %10.2e\n", sh.name, loader::muse_weight_form_name(f), S, us,
                    double(wbytes) / us / 1e3, worst);
        CHECK(worst <= 1.0);
      }
    }
  }
  std::puts("muse_gemv_test OK");
  return 0;
}
