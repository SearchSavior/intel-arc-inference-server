// q4_pf_attn.cl's sparse flash (q4_pf_sparse_attn_Q<q>KV<kv>, its _KV8 and _KV8_I8SQ builds) at every head form whose
// binaries are built (Flash-Next's 24 / 2, a shape set's, a tensor-parallel card's) - synthetic inputs, no
// checkpoint; exits 77 (SKIP) without a GPU. Rows at positions 2051 and 30000, each over its own q4ref::qsa_select list:
//   R   the bf16 build against the walk in fp64 (s = q.k / 16, softmax, P V), cosine >= 0.99999 per row and head;
//   P   the paged twin (_PG<page>) behind a reversed page table BITWISE the contiguous build;
//   A   with --against <kernel dir>: every build BITWISE the same-named binary of that directory (another tree's).
// --bench [--against <dir>]: one engine launch at 4k (2048 rows at pos 2051, ~2050 listed) of each build, lists of
// 20 launches, a warm-up, then 3 rounds (interleaved with the other directory's binary when given); median us a launch.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "common/bf16.h"
#include "common/kv8.h"
#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "kernels/qwen4exp_ref.h"
#include "kernels/shape_suffix.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/error.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"

namespace {
namespace qk = kernels::qwen4exp;
namespace qr = q4ref;
namespace kv8 = common::kv8;
constexpr uint32_t HD = 256;
int failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    ++failures;
  }
}

std::vector<float> rnd(size_t n, float lo, float hi, uint32_t seed) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<float> v(n);
  for (float& x : v) x = u(g);
  return v;
}

struct Dev {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence f{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  template <class T>
  l0::Mem up(const std::vector<T>& v) {
    l0::Mem m(ctx, l0::MemKind::Device, std::max<size_t>(v.size() * sizeof(T), 64));
    imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  l0::Mem zeros(size_t bytes) {
    l0::Mem m(ctx, l0::MemKind::Device, std::max<size_t>(bytes, 64));
    imm.fill(m.ptr(), 0u, std::max<size_t>(bytes, 64));
    return m;
  }
  template <class T>
  std::vector<T> rd(const l0::Mem& m, size_t n) {
    std::vector<T> v(n);
    imm.copy(v.data(), m.ptr(), n * sizeof(T));
    return v;
  }
};

l0::Kernel bound(l0::Module& m, uint32_t wg, const std::vector<const l0::Mem*>& ptrs, uint32_t C,
                 const std::vector<const l0::Mem*>& tail) {
  l0::Kernel k = m.kernel("q4_pf_sparse_attn");
  k.group_size(wg);
  uint32_t i = 0;
  for (const l0::Mem* p : ptrs) k.arg_ptr(i++, p->ptr());   // Q, Kc, Vc, lists, O
  k.arg<uint32_t>(i++, 0u);                                 // r0
  k.arg<uint32_t>(i++, C);                                  // rows
  for (const l0::Mem* p : tail) k.arg_ptr(i++, p->ptr());   // [Ks, Vs][, pages]
  return k;
}
// another tree's binary at its own work-group: 32 (kPfSparseWg), or 16 where it ran one sub-group a row at GQA <= 8
l0::Kernel bound_other(l0::Module& m, const std::vector<const l0::Mem*>& ptrs, uint32_t C,
                       const std::vector<const l0::Mem*>& tail) {
  try {
    return bound(m, qk::kPfSparseWg, ptrs, C, tail);
  } catch (const l0::Error&) {
    return bound(m, 16, ptrs, C, tail);
  }
}
double timed(Dev& dv, l0::Kernel& k, std::array<uint32_t, 3> g, uint32_t reps) {
  l0::CmdList list = l0::CmdList::regular(dv.ctx);
  for (uint32_t r = 0; r < reps; ++r) list.launch(k, g[0], g[1], g[2]);
  list.close();
  const auto t0 = std::chrono::steady_clock::now();
  dv.q.execute(list, &dv.f);
  dv.f.wait();
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}
void run(Dev& dv, l0::Kernel& k, std::array<uint32_t, 3> g) {
  l0::CmdList list = l0::CmdList::regular(dv.ctx);
  list.launch(k, g[0], g[1], g[2]);
  list.close();
  dv.q.execute(list, &dv.f);
  dv.f.wait();
}
bool exists(const std::string& p) { return std::ifstream(p).good(); }

struct Form { std::string tag; uint32_t qh, kvh; };
// the builds: bf16 cache, int8 cache (bf16 scores), int8 cache with int8 scores on the bf16 q (the same arguments)
const char* const kKinds[] = {"", "_KV8", "_KV8_I8SQ"};

// One case: rows [0, C) at positions pos .. pos + C - 1 (all sparse), the cache's rows [0, depth) at kv heads kvh,
// in whole pages.
struct Case {
  uint32_t qh, kvh, pos, C, depth, cache_rows;
  std::vector<uint16_t> qb;    // bf16 q [C][qh][256]
  std::vector<uint16_t> kb, vb;  // bf16 cache [cache_rows][kvh][256]
  std::vector<int8_t> k8, v8;  // its int8 rows (kv8::encode) and fp16 scales
  std::vector<uint16_t> ks, vs;
  std::vector<uint32_t> lists;
  Case(uint32_t qh_, uint32_t kvh_, uint32_t pos_, uint32_t C_, uint32_t seed, bool own = false)
      : qh(qh_), kvh(kvh_), pos(pos_), C(C_), depth(pos_ + C_),
        cache_rows((pos_ + C_ + kernels::kKvPage - 1) / kernels::kKvPage * kernels::kKvPage) {
    const std::vector<float> qf = rnd(size_t(C) * qh * HD, -2.f, 2.f, seed);
    qb.resize(qf.size());
    for (size_t i = 0; i < qf.size(); ++i) qb[i] = common::f32_to_bf16(qf[i]);
    kb.assign(size_t(cache_rows) * kvh * HD, 0);
    vb = kb;
    k8.assign(kb.size(), 0);
    v8 = k8;
    ks.assign(size_t(cache_rows) * kvh, 0);
    vs = ks;
    const std::vector<float> kf = rnd(size_t(depth) * kvh * HD, -1.f, 1.f, seed + 1),
                             vf = rnd(size_t(depth) * kvh * HD, -1.f, 1.f, seed + 2);
    for (size_t r = 0; r < size_t(depth) * kvh; ++r) {
      float xk[HD], xv[HD];
      for (uint32_t i = 0; i < HD; ++i) {
        kb[r * HD + i] = common::f32_to_bf16(kf[r * HD + i]);
        vb[r * HD + i] = common::f32_to_bf16(vf[r * HD + i]);
        xk[i] = common::bf16_to_f32(kb[r * HD + i]);
        xv[i] = common::bf16_to_f32(vb[r * HD + i]);
      }
      ks[r] = kv8::encode(xk, &k8[r * HD]);
      vs[r] = kv8::encode(xv, &v8[r * HD]);
    }
    lists.assign(size_t(C) * qk::kListRow, 0);
    std::mt19937 g(seed + 3);
    std::uniform_real_distribution<float> u(0.f, 4.f);
    std::vector<float> s(depth / qk::kBlock + 1);
    for (float& x : s) x = u(g);
    for (uint32_t m = 0; m < C; ++m) {
      if (own)
        for (float& x : s) x = u(g);
      const qr::Selection sel = qr::qsa_select(s.data(), pos + m);
      std::copy(sel.list.begin(), sel.list.end(), lists.begin() + size_t(m) * qk::kListRow);
      lists[size_t(m) * qk::kListRow + qk::kCountWord] = sel.count();
    }
  }
};

// The device buffers of one case for one build kind.
struct Bufs {
  l0::Mem q, k, v, ks, vs, lists, o;
  Bufs(Dev& dv, const Case& c, bool kv8)
      : q(dv.up(c.qb)), k(kv8 ? dv.up(c.k8) : dv.up(c.kb)), v(kv8 ? dv.up(c.v8) : dv.up(c.vb)), ks(dv.up(c.ks)),
        vs(dv.up(c.vs)), lists(dv.up(c.lists)), o(dv.zeros(size_t(c.qh) * c.C * HD * 4)) {}
  std::vector<const l0::Mem*> ptrs() const { return {&q, &k, &v, &lists, &o}; }
};

// O of row m, head h in fp64 over the row's list (bf16 cache)
std::vector<double> row_fp64(const Case& c, uint32_t m, uint32_t h) {
  const uint32_t j = h / (c.qh / c.kvh);
  const uint32_t* list = &c.lists[size_t(m) * qk::kListRow];
  const uint32_t n = list[qk::kCountWord];
  const uint16_t* q = &c.qb[(size_t(m) * c.qh + h) * HD];
  std::vector<double> s(n), o(HD, 0.0);
  double mx = -INFINITY, sum = 0.0;
  for (uint32_t i = 0; i < n; ++i) {
    const uint16_t* k = &c.kb[(size_t(list[i]) * c.kvh + j) * HD];
    double d = 0.0;
    for (uint32_t e = 0; e < HD; ++e) d += double(common::bf16_to_f32(q[e])) * common::bf16_to_f32(k[e]);
    s[i] = d / 16.0;
    mx = std::max(mx, s[i]);
  }
  for (uint32_t i = 0; i < n; ++i) {
    const double p = std::exp(s[i] - mx);
    sum += p;
    const uint16_t* v = &c.vb[(size_t(list[i]) * c.kvh + j) * HD];
    for (uint32_t e = 0; e < HD; ++e) o[e] += p * common::bf16_to_f32(v[e]);
  }
  for (double& x : o) x /= sum;
  return o;
}
double cosine(const std::vector<double>& a, const float* b) {
  double ab = 0, aa = 0, bb = 0;
  for (uint32_t i = 0; i < HD; ++i) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += double(b[i]) * b[i];
  }
  return aa == 0 && bb == 0 ? 1.0 : ab / std::sqrt(aa * bb);
}

void correctness(Dev& dv, const Form& f, const std::string& against) {
  const uint32_t wg = qk::kPfSparseWg;
  for (const char* kind : kKinds) {
    const std::string v = "q4_pf_sparse_attn_" + f.tag + kind;
    if (!exists(kernels::path(v))) continue;
    const bool kv8 = kind[0] != '\0', paged = exists(kernels::path(kernels::kv_paged(v)));
    const bool other = !against.empty() && exists(against + "/" + v + ".bin");
    double worst = 1.0;
    size_t pdiff = 0, adiff = 0, words = 0;
    for (const auto [pos, C, seed] : {std::array<uint32_t, 3>{2051, 64, 11}, std::array<uint32_t, 3>{30000, 64, 21}}) {
      const Case c(f.qh, f.kvh, pos, C, seed);
      const size_t on = size_t(f.qh) * C * HD;
      words += on;
      Bufs b(dv, c, kv8);
      const std::vector<const l0::Mem*> sc = kv8 ? std::vector<const l0::Mem*>{&b.ks, &b.vs}
                                                 : std::vector<const l0::Mem*>{};
      const std::array<uint32_t, 3> g{C, f.kvh, 1};
      l0::Module mm(dv.ctx, kernels::path(v));
      l0::Kernel k = bound(mm, wg, b.ptrs(), C, sc);
      run(dv, k, g);
      const std::vector<float> o = dv.rd<float>(b.o, on);
      if (!kv8)
        for (uint32_t h = 0; h < f.qh; ++h)
          for (uint32_t m = 0; m < C; ++m) worst = std::min(worst, cosine(row_fp64(c, m, h), &o[(size_t(h) * C + m) * HD]));
      if (other) {
        l0::Module ma(dv.ctx, against + "/" + v + ".bin");
        l0::Kernel ka = bound_other(ma, b.ptrs(), C, sc);
        run(dv, ka, g);
        const std::vector<float> oa = dv.rd<float>(b.o, on);
        for (size_t i = 0; i < on; ++i) adiff += std::memcmp(&oa[i], &o[i], 4) != 0;
      }
      if (paged) {   // the cache's pages reversed: page p of the sequence at table[p] = n - 1 - p
        const uint32_t np = c.cache_rows / kernels::kKvPage;
        std::vector<uint32_t> table(np);
        for (uint32_t p = 0; p < np; ++p) table[p] = np - 1 - p;
        const size_t pr = size_t(kernels::kKvPage) * f.kvh;   // a page's cache rows of kv heads
        Case pc = c;
        for (uint32_t p = 0; p < np; ++p) {
          std::copy_n(c.kb.begin() + p * pr * HD, pr * HD, pc.kb.begin() + table[p] * pr * HD);
          std::copy_n(c.vb.begin() + p * pr * HD, pr * HD, pc.vb.begin() + table[p] * pr * HD);
          std::copy_n(c.k8.begin() + p * pr * HD, pr * HD, pc.k8.begin() + table[p] * pr * HD);
          std::copy_n(c.v8.begin() + p * pr * HD, pr * HD, pc.v8.begin() + table[p] * pr * HD);
          std::copy_n(c.ks.begin() + p * pr, pr, pc.ks.begin() + table[p] * pr);
          std::copy_n(c.vs.begin() + p * pr, pr, pc.vs.begin() + table[p] * pr);
        }
        Bufs pb(dv, pc, kv8);
        l0::Mem tm = dv.up(table);
        std::vector<const l0::Mem*> pt = kv8 ? std::vector<const l0::Mem*>{&pb.ks, &pb.vs}
                                             : std::vector<const l0::Mem*>{};
        pt.push_back(&tm);
        l0::Module mp(dv.ctx, kernels::path(kernels::kv_paged(v)));
        l0::Kernel kp = bound(mp, wg, pb.ptrs(), C, pt);
        run(dv, kp, g);
        const std::vector<float> op = dv.rd<float>(pb.o, on);
        for (size_t i = 0; i < on; ++i) pdiff += std::memcmp(&op[i], &o[i], 4) != 0;
      }
    }
    std::printf("%s:", v.c_str());
    if (!kv8) std::printf(" R cosine vs fp64 worst %.7f;", worst);
    std::printf(" P paged twin %s %zu of %zu words differ;", paged ? "built," : "not built,", pdiff, words);
    if (other) std::printf(" A against %s: %zu differ", against.c_str(), adiff);
    std::printf("\n");
    if (!kv8) check(worst >= 0.99999, v + " below cosine 0.99999 against fp64");
    check(pdiff == 0, v + ": the paged twin is not bitwise the contiguous build");
    check(adiff == 0, v + " is not bitwise " + against + "'s");
  }
}

void bench(Dev& dv, const Form& f, const std::string& against) {
  const uint32_t wg = qk::kPfSparseWg, C = 2048;
  const std::array<uint32_t, 3> g{C, f.kvh, 1};
  for (const bool own : {false, true}) {
    const Case c(f.qh, f.kvh, 2051, C, 31, own);
    for (const char* kind : kKinds) {
      const std::string v = "q4_pf_sparse_attn_" + f.tag + kind;
      if (!exists(kernels::path(v))) continue;
      const bool kv8 = kind[0] != '\0', other = !against.empty() && exists(against + "/" + v + ".bin");
      Bufs b(dv, c, kv8);
      const std::vector<const l0::Mem*> sc = kv8 ? std::vector<const l0::Mem*>{&b.ks, &b.vs}
                                                 : std::vector<const l0::Mem*>{};
      l0::Module mm(dv.ctx, kernels::path(v));
      l0::Kernel k = bound(mm, wg, b.ptrs(), C, sc);
      const char* sel = own ? "own selection a row" : "one selection";
      if (!other) {
        timed(dv, k, g, 20);
        std::vector<double> t;
        for (int r = 0; r < 3; ++r) t.push_back(timed(dv, k, g, 20));
        std::sort(t.begin(), t.end());
        std::printf("bench %s: %u rows at pos 2051 (~2050 listed, %s): %.1f us\n", v.c_str(), C, sel, t[1]);
        continue;
      }
      const std::array<uint32_t, 3> ga{C, f.kvh, 1};
      l0::Module ma(dv.ctx, against + "/" + v + ".bin");
      l0::Kernel ka = bound_other(ma, b.ptrs(), C, sc);
      timed(dv, ka, ga, 20);
      timed(dv, k, g, 20);
      std::vector<double> ta, tb;
      for (int r = 0; r < 3; ++r) {
        ta.push_back(timed(dv, ka, ga, 20));
        tb.push_back(timed(dv, k, g, 20));
      }
      std::sort(ta.begin(), ta.end());
      std::sort(tb.begin(), tb.end());
      std::printf("bench %s: %u rows at pos 2051 (~2050 listed, %s): against %.1f us, this build %.1f us (%.3fx)\n",
                  v.c_str(), C, sel, ta[1], tb[1], tb[1] / ta[1]);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (l0::Context::gpu_count() == 0) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  bool do_bench = false;
  std::string against;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--bench") do_bench = true;
    else if (a == "--against" && i + 1 < argc) against = argv[++i];
  }
  std::vector<Form> forms;
  for (const qk::Q4Shapes* sh : {&qk::kFlashNext, &qk::kQwen4Moe}) {
    forms.push_back({"Q" + std::to_string(sh->q_heads) + "KV" + std::to_string(sh->kv_heads), sh->q_heads, sh->kv_heads});
    forms.push_back({"Q" + std::to_string(sh->q_heads / 2) + "KV" + std::to_string(sh->kv_heads / 2), sh->q_heads / 2,
                     sh->kv_heads / 2});
  }
  Dev dv;
  uint32_t ran = 0;
  for (const Form& f : forms) {
    if (!exists(kernels::path("q4_pf_sparse_attn_" + f.tag))) {
      std::printf("%s: not built, skipped\n", f.tag.c_str());
      continue;
    }
    ++ran;
    if (do_bench) bench(dv, f, against);
    else correctness(dv, f, against);
  }
  if (ran == 0) {
    std::printf("SKIP: no q4_pf_sparse_attn binary built\n");
    return 77;
  }
  if (failures) {
    std::printf("qwen4exp_pf_sparse_test: %d FAIL(s)\n", failures);
    return 1;
  }
  std::printf("qwen4exp_pf_sparse_test OK (%u head forms)\n", ran);
  return 0;
}
