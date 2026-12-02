// probe_hc_fin - Qwen3.8-Flash-Next's prompt up-mix GEMM with the fin in its epilogue (pf_gemm.cl HC_FIN: K 640 hi||lo
// slab x N 10240, x bf16 [M][2560] out): the production binary (pf_gemm_T0_HCFIN, or _R with --raster) against builds
// with other defines (tools/probe/CMakeLists.txt PHF_ARMS), on synthetic activations, slab and xn at the walk's shapes
// (sums ~N(0, 2.5), the range the gate sees). Production and every HC_SIG arm read the loader's gate table
// (loader::q4_hc_sig_table), first held word for word to the device's own (pf_hc_sig_table: sigmoid_t on the card) at
// every non-NaN input; `inl` is the inline sigmoid form (HC_SIG 0). Gate before any time: every arm's x equals
// production's as raw words. Timing: one launch a sample, `rounds` rounds over the arms in a rotating order after a
// warm-up of each; medians. `one`: production on the hi slab alone (K 320, the a_j once) - not bitwise; it and production
// are held to an fp64 reference of the exact weights (q x s) on 64 sampled rows: x words that differ, the error's RMS
// and its largest value against x's RMS.
//
// --silu: the same question for the SiLU epilogue (pf_gemm_T0_SILU[_R], Qwen3.8-27B's MLP gate||up: K 5120, a
// 1024-column slab; the SiLU read from the table KernelCache::silu_table writes) against `inl` (phf_silu[_R], SILU_SIG
// 0: the inline SiLU); bitwise gate.
//
//   probe_hc_fin [--M 4096,8192,16384] [--raster] [--silu] [--rounds 9]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/bf16.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "loader/qwen4exp_repack.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"

namespace {

using runtime::prefill::arg_val;
using runtime::prefill::PtrArg;
constexpr uint32_t kLow = 320, kK = 2 * kLow, kHidden = 2560, kN = 4 * kHidden, kWgM = 128;
// tools/probe/CMakeLists.txt PHF_ARMS: tag, raster, the gate table
struct Arm {
  const char* tag;
  bool raster, sig;
};
const Arm kArms[] = {{"inl", false, false}, {"inl_R", true, false}};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
void copy(l0::Context& ctx, void* dst, const void* src, size_t bytes) {
  l0::CmdList c = l0::CmdList::immediate(ctx);
  c.copy(dst, src, bytes);
}

int run(uint32_t M, bool raster, int rounds) {
  l0::Context ctx(0);
  runtime::prefill::Context cx(ctx);
  runtime::prefill::KernelCache kc(ctx);
  std::printf("# probe_hc_fin: M %u, K %u, N %u, %s, device %s\n", M, kK, kN, raster ? "raster" : "plain",
              ctx.name().c_str());
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_int_distribution<int> qd(-127, 127);
  std::vector<uint16_t> a(size_t(M) * kK), slab(size_t(kK) * kN), xn(size_t(M) * kN);
  for (uint32_t m = 0; m < M; ++m)
    for (uint32_t j = 0; j < kLow; ++j)
      a[size_t(m) * kK + j] = a[size_t(m) * kK + kLow + j] = common::f32_to_bf16(0.5f * nd(rng));
  for (uint32_t k = 0; k < kLow; ++k)
    for (uint32_t n = 0; n < kN; ++n) {
      const float v = float(qd(rng)) * 0.0045f;
      const uint16_t hi = common::f32_to_bf16(v);
      slab[size_t(k) * kN + n] = hi;
      slab[size_t(kLow + k) * kN + n] = common::f32_to_bf16(v - common::bf16_to_f32(hi));
    }
  for (auto& v : xn) v = common::f32_to_bf16(nd(rng));
  l0::Mem da(ctx, l0::MemKind::Device, a.size() * 2), db(ctx, l0::MemKind::Device, slab.size() * 2),
      dxn(ctx, l0::MemKind::Device, xn.size() * 2), dx(ctx, l0::MemKind::Device, size_t(M) * kHidden * 2),
      sig(ctx, l0::MemKind::Device, 65536 * 2), ts(ctx, l0::MemKind::Host, 64);
  copy(ctx, da.ptr(), a.data(), a.size() * 2);
  copy(ctx, db.ptr(), slab.data(), slab.size() * 2);
  copy(ctx, dxn.ptr(), xn.data(), xn.size() * 2);
  uint64_t* stamp = ts.as<uint64_t>();

  struct Built {
    std::string tag;
    l0::Kernel* k;
    bool sig;
    uint32_t K = kK;
    bool exact = true;   // gated: x equals production's word for word
  };
  const char* prod = raster ? "pf_gemm_T0_HCFIN_R" : "pf_gemm_T0_HCFIN";
  const std::vector<uint16_t> host = loader::q4_hc_sig_table();
  {
    // the device's own table (sigmoid_t on the card) against the loader's: words that differ, NaN inputs apart
    cx.launch(kc(prod, "pf_hc_sig_table"), 65536 / 256, 1, 1, {PtrArg(sig.ptr())});
    cx.wait();
    std::vector<uint16_t> t(65536);
    copy(ctx, t.data(), sig.ptr(), t.size() * 2);
    size_t bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
      if (std::isnan(common::bf16_to_f32(uint16_t(h)))) continue;
      if (host[h] != t[h] && bad++ < 8) std::printf("# table %04x: device %04x loader %04x\n", h, t[h], host[h]);
    }
    std::printf("| table | %zu of 65536 words differ from the loader's |\n", bad);
    if (bad) return 1;
    copy(ctx, sig.ptr(), host.data(), host.size() * 2);
  }
  std::vector<Built> arms = {{"prod", &kc(prod, "pf_gemm"), true}, {"one", &kc(prod, "pf_gemm"), true, kLow, false}};
  for (const Arm& r : kArms)
    if (r.raster == raster) arms.push_back({r.tag, &kc(std::string("phf_") + r.tag, "pf_gemm"), r.sig});
  auto launch = [&](const Built& b) {
    const uint64_t z = 0;
    if (b.sig)
      cx.launch(*b.k, M / kWgM, kN / 256, 1,
                {PtrArg(da.ptr()), PtrArg(db.ptr()), PtrArg(dx.ptr()), arg_val(M), arg_val(b.K), arg_val(kN),
                 arg_val(kK), arg_val(kN), arg_val(kHidden), arg_val(z), arg_val(z), arg_val(z), PtrArg(dxn.ptr()),
                 PtrArg(sig.ptr())});
    else
      cx.launch(*b.k, M / kWgM, kN / 256, 1,
                {PtrArg(da.ptr()), PtrArg(db.ptr()), PtrArg(dx.ptr()), arg_val(M), arg_val(b.K), arg_val(kN),
                 arg_val(kK), arg_val(kN), arg_val(kHidden), arg_val(z), arg_val(z), arg_val(z), PtrArg(dxn.ptr())});
  };
  // the fp64 reference on 64 sampled rows: slab column j of stream b, output column c is j = 64 (c / 16) + 16 b + c % 16
  const uint32_t step = M / 64;
  std::vector<uint16_t> ref(size_t(64) * kHidden);
  for (uint32_t r = 0; r < 64; ++r)
    for (uint32_t c = 0; c < kHidden; ++c) {
      const size_t m = size_t(r) * step;
      float p[4];
      for (uint32_t b = 0; b < 4; ++b) {
        const uint32_t j = 64 * (c / 16) + 16 * b + c % 16;
        double sum = 0;
        for (uint32_t k = 0; k < kLow; ++k)
          sum += double(common::bf16_to_f32(a[m * kK + k])) *
                 (double(common::bf16_to_f32(slab[size_t(k) * kN + j])) +
                  double(common::bf16_to_f32(slab[size_t(kLow + k) * kN + j])));
        const float g = common::bf16_to_f32(host[common::f32_to_bf16(float(sum))]);
        p[b] = common::bf16_to_f32(common::f32_to_bf16(g * common::bf16_to_f32(xn[m * kN + size_t(b) * kHidden + c])));
      }
      ref[size_t(r) * kHidden + c] = common::f32_to_bf16((((p[0] + p[1]) + p[2]) + p[3]) / 4.0f);
    }
  double rms = 0;
  for (uint16_t e : ref) rms += double(common::bf16_to_f32(e)) * common::bf16_to_f32(e);
  rms = std::sqrt(rms / double(ref.size()));
  const auto against_ref = [&](const std::string& tag, const std::vector<uint16_t>& x) {
    size_t diff = 0;
    double worst = 0, se = 0;
    for (uint32_t r = 0; r < 64; ++r)
      for (uint32_t c = 0; c < kHidden; ++c) {
        const uint16_t w = x[size_t(r) * step * kHidden + c], e = ref[size_t(r) * kHidden + c];
        const double d = double(common::bf16_to_f32(w)) - common::bf16_to_f32(e);
        diff += w != e;
        se += d * d;
        worst = std::max(worst, std::fabs(d));
      }
    std::printf("| fp64 ref | %s | %zu of %u words differ, error RMS %.2e / largest %.2e of x's RMS %.3f |\n", tag.c_str(),
                diff, 64 * kHidden, std::sqrt(se / double(ref.size())) / rms, worst / rms, rms);
  };
  std::vector<uint16_t> x0(size_t(M) * kHidden), x1(x0.size());
  std::vector<bool> ok(arms.size(), true);
  for (size_t i = 0; i < arms.size(); ++i) {
    std::vector<uint16_t> poison(x0.size(), 0xA5A5);
    copy(ctx, dx.ptr(), poison.data(), poison.size() * 2);
    launch(arms[i]);
    cx.wait();
    copy(ctx, (i ? x1 : x0).data(), dx.ptr(), x0.size() * 2);
    if (!i || !arms[i].exact) against_ref(arms[i].tag, i ? x1 : x0);
    if (!i || !arms[i].exact) continue;
    size_t bad = 0;
    for (size_t e = 0; e < x0.size(); ++e) bad += x0[e] != x1[e];
    std::printf("| check | %s | %zu of %zu words differ |\n", arms[i].tag.c_str(), bad, x0.size());
    ok[i] = bad == 0;
  }
  auto timed = [&](const Built& b) {
    cx.timestamp(stamp);
    launch(b);
    cx.timestamp(stamp + 1);
    cx.wait();
    return cx.timestamp_ms(stamp[0], stamp[1]);
  };
  for (const Built& b : arms) timed(b);
  std::vector<std::vector<double>> ms(arms.size());
  for (int r = 0; r < rounds; ++r)
    for (size_t j = 0; j < arms.size(); ++j) {
      const size_t i = (j + size_t(r)) % arms.size();
      if (ok[i]) ms[i].push_back(timed(arms[i]));
    }
  std::printf("| arm | ms a launch | TFLOPS on the slab | x prod |\n|---|---:|---:|---:|\n");
  const double base = median(ms[0]);
  for (size_t i = 0; i < arms.size(); ++i)
    if (ok[i])
      std::printf("| %s | %.3f | %.1f | %.3f |\n", arms[i].tag.c_str(), median(ms[i]),
                  2.0 * M * arms[i].K * kN / median(ms[i]) * 1e-9, median(ms[i]) / base);
  std::fflush(stdout);
  return std::all_of(ok.begin(), ok.end(), [](bool b) { return b; }) ? 0 : 1;
}

// pf_gemm_T0_SILU against the inline arm (phf_silu / phf_silu_R) at M x 5120 x one 1024-column slab
int run_silu(uint32_t M, bool raster, int rounds) {
  constexpr uint32_t K = 5120, N = 1024, ldx = N / 2;
  l0::Context ctx(0);
  runtime::prefill::Context cx(ctx);
  runtime::prefill::KernelCache kc(ctx);
  std::printf("# probe_hc_fin --silu: M %u, K %u, N %u, %s, device %s\n", M, K, N, raster ? "raster" : "plain",
              ctx.name().c_str());
  std::mt19937 rng(13);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<uint16_t> a(size_t(M) * K), b(size_t(K) * N);
  for (auto& v : a) v = common::f32_to_bf16(nd(rng));
  for (auto& v : b) v = common::f32_to_bf16(0.02f * nd(rng));
  l0::Mem da(ctx, l0::MemKind::Device, a.size() * 2), db(ctx, l0::MemKind::Device, b.size() * 2),
      dx(ctx, l0::MemKind::Device, size_t(M) * ldx * 2), ts(ctx, l0::MemKind::Host, 64);
  copy(ctx, da.ptr(), a.data(), a.size() * 2);
  copy(ctx, db.ptr(), b.data(), b.size() * 2);
  uint64_t* stamp = ts.as<uint64_t>();
  l0::Kernel& prod = kc(raster ? "pf_gemm_T0_SILU_R" : "pf_gemm_T0_SILU", "pf_gemm");
  l0::Kernel& inl = kc(raster ? "phf_silu_R" : "phf_silu", "pf_gemm");
  const uint16_t* sig = kc.silu_table(cx);
  cx.wait();
  const uint64_t z = 0;
  auto launch = [&](bool t) {
    if (t)
      cx.launch(inl, M / 256, N / 256, 1,
                {PtrArg(da.ptr()), PtrArg(db.ptr()), PtrArg(dx.ptr()), arg_val(M), arg_val(K), arg_val(N), arg_val(K),
                 arg_val(N), arg_val(ldx), arg_val(z), arg_val(z), arg_val(z)});
    else
      cx.launch(prod, M / 256, N / 256, 1,
                {PtrArg(da.ptr()), PtrArg(db.ptr()), PtrArg(dx.ptr()), arg_val(M), arg_val(K), arg_val(N), arg_val(K),
                 arg_val(N), arg_val(ldx), arg_val(z), arg_val(z), arg_val(z), PtrArg(sig)});
  };
  std::vector<uint16_t> x[2];
  for (int t = 0; t < 2; ++t) {
    std::vector<uint16_t> poison(size_t(M) * ldx, 0xA5A5);
    copy(ctx, dx.ptr(), poison.data(), poison.size() * 2);
    launch(t);
    cx.wait();
    x[t].resize(poison.size());
    copy(ctx, x[t].data(), dx.ptr(), x[t].size() * 2);
  }
  size_t bad = 0;
  for (size_t e = 0; e < x[0].size(); ++e) bad += x[0][e] != x[1][e];
  std::printf("| check | inl | %zu of %zu words differ |\n", bad, x[0].size());
  if (bad) return 1;
  auto timed = [&](bool t) {
    cx.timestamp(stamp);
    launch(t);
    cx.timestamp(stamp + 1);
    cx.wait();
    return cx.timestamp_ms(stamp[0], stamp[1]);
  };
  timed(false);
  timed(true);
  std::vector<double> ms[2];
  for (int r = 0; r < rounds; ++r)
    for (int j = 0; j < 2; ++j) {
      const bool t = (j + r) % 2;
      ms[t].push_back(timed(t));
    }
  std::printf("| arm | ms a launch | TFLOPS | x prod |\n|---|---:|---:|---:|\n");
  for (int t = 0; t < 2; ++t)
    std::printf("| %s | %.3f | %.1f | %.3f |\n", t ? "inl" : "prod", median(ms[t]),
                2.0 * M * K * N / median(ms[t]) * 1e-9, median(ms[t]) / median(ms[0]));
  std::fflush(stdout);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string ms = "4096,8192,16384";
    bool raster = false, silu = false;
    int rounds = 9;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--M" && i + 1 < argc) ms = argv[++i];
      else if (a == "--raster") raster = true;
      else if (a == "--silu") silu = true;
      else if (a == "--rounds" && i + 1 < argc) rounds = std::max(1, std::atoi(argv[++i]));
      else {
        std::fprintf(stderr, "usage: probe_hc_fin [--M 4096,8192,16384] [--raster] [--silu] [--rounds 9]\n");
        return 2;
      }
    }
    int rc = 0;
    std::stringstream ss(ms);
    std::string t;
    while (std::getline(ss, t, ','))
      if (!t.empty()) rc |= (silu ? run_silu : run)(uint32_t(std::atoi(t.c_str())), raster, rounds);
    return rc;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "probe_hc_fin FAILED: %s\n", e.what());
    return 2;
  }
}
