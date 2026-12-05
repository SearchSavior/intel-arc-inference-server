// q4_pf_attn.cl's KV8_I8S_QIN builds (q4_pf_sparse_attn_Q<q>KV<kv>_KV8_I8SQ): the prompt pass's sparse rows over the
// int8 cache, scored by int8 DPAS on q quantised in the kernel from the bf16 rotated q - no checkpoint, synthetic
// inputs; exits 77 (SKIP) without a GPU. For every head form whose binaries are built (Flash-Next's 24 / 2, a shape
// set's, a tensor-parallel card's):
//   Q   BITWISE the _KV8_I8S build (every pf_o word) fed common::kv8::quantise_q of the same bf16 q and its scale -
//       the writer's q8 (kv8.cl KV8_I8S, kv8_i8s_test W) - on rows at 2051 and 30000;
//   P   the paged twin (_PG<page>) behind a reversed page table BITWISE the contiguous build;
//   C   the cosine against the bf16-score _KV8 build printed (what int8 q costs), bar 0.999 per row and head.
// qwen4exp_kv8_i8sq_test --bench: one engine launch at 4k (2048 sparse rows at pos 2051, ~2050 listed), _KV8 against
// _KV8_I8SQ (and _KV8_I8S) - lists of 20 launches, a warm-up, then 3 rounds interleaved; the median in us a launch.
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

void check(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAIL %s\n", what);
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

struct A {
  bool ptr;
  const void* p;
  uint32_t u;
  A(const l0::Mem& m) : ptr(true), p(m.ptr()), u(0) {}
  A(uint32_t v) : ptr(false), p(nullptr), u(v) {}
};
l0::Kernel bound(l0::Module& m, uint32_t wg, std::initializer_list<A> args) {
  l0::Kernel k = m.kernel("q4_pf_sparse_attn");
  k.group_size(wg);
  uint32_t i = 0;
  for (const A& a : args) {
    if (a.ptr) k.arg_ptr(i, a.p);
    else k.arg<uint32_t>(i, a.u);
    ++i;
  }
  return k;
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
bool built(const std::string& v) { return std::ifstream(kernels::path(v)).good(); }

struct Form { std::string tag; uint32_t qh, kvh; };

// One case: rows [0, C) at positions pos .. pos + C - 1 (all sparse), the cache's rows [0, depth) at kv heads kvh,
// in whole pages (the paged twin's identity of rows behind a reversed table).
struct Case {
  uint32_t qh, kvh, pos, C, depth, cache_rows;
  std::vector<uint16_t> qb;    // bf16 rotated-like q [C][qh][256]
  std::vector<int8_t> q8;      // quantise_q of it, the writer's
  std::vector<float> qs;       // [C][qh]
  std::vector<int8_t> k8, v8;  // [cache_rows][kvh][256]
  std::vector<uint16_t> ks, vs;
  std::vector<uint32_t> lists;
  Case(uint32_t qh_, uint32_t kvh_, uint32_t pos_, uint32_t C_, uint32_t seed)
      : qh(qh_), kvh(kvh_), pos(pos_), C(C_), depth(pos_ + C_),
        cache_rows((pos_ + C_ + kernels::kKvPage - 1) / kernels::kKvPage * kernels::kKvPage) {
    const std::vector<float> qf = rnd(size_t(C) * qh * HD, -2.f, 2.f, seed);
    qb.resize(qf.size());
    q8.resize(qf.size());
    qs.resize(size_t(C) * qh);
    for (size_t r = 0; r < size_t(C) * qh; ++r) {
      float y[HD];
      kv8::rotate(&qf[r * HD], y);
      float yb[HD];
      for (uint32_t i = 0; i < HD; ++i) {
        qb[r * HD + i] = common::f32_to_bf16(y[i]);
        yb[i] = common::bf16_to_f32(qb[r * HD + i]);
      }
      qs[r] = kv8::quantise_q(yb, &q8[r * HD]);
    }
    k8.assign(size_t(cache_rows) * kvh * HD, 0);
    v8 = k8;
    ks.assign(size_t(cache_rows) * kvh, 0);
    vs = ks;
    const std::vector<float> kf = rnd(size_t(depth) * kvh * HD, -1.f, 1.f, seed + 1),
                             vf = rnd(size_t(depth) * kvh * HD, -1.f, 1.f, seed + 2);
    for (size_t r = 0; r < size_t(depth) * kvh; ++r) {
      float xk[HD], xv[HD];
      for (uint32_t i = 0; i < HD; ++i) {
        xk[i] = common::bf16_to_f32(common::f32_to_bf16(kf[r * HD + i]));
        xv[i] = common::bf16_to_f32(common::f32_to_bf16(vf[r * HD + i]));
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
      const qr::Selection sel = qr::qsa_select(s.data(), pos + m);
      std::copy(sel.list.begin(), sel.list.end(), lists.begin() + size_t(m) * qk::kListRow);
      lists[size_t(m) * qk::kListRow + qk::kCountWord] = sel.count();
    }
  }
};

double cosine(const float* a, const float* b, uint32_t n) {
  double ab = 0, aa = 0, bb = 0;
  for (uint32_t i = 0; i < n; ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  return aa == 0 && bb == 0 ? 1.0 : ab / std::sqrt(aa * bb);
}

void correctness(Dev& dv, const Form& f) {
  const std::string v8 = "q4_pf_sparse_attn_" + f.tag + "_KV8", vi = v8 + "_I8S", vq = v8 + "_I8SQ";
  const uint32_t wg = qk::kPfSparseWg;
  const bool paged = built(kernels::kv_paged(vq));
  double worst = 1.0;
  size_t diff = 0, pdiff = 0;
  for (const auto [pos, C, seed] : {std::array<uint32_t, 3>{2051, 64, 11}, std::array<uint32_t, 3>{30000, 64, 21}}) {
    const Case c(f.qh, f.kvh, pos, C, seed);
    const size_t on = size_t(f.qh) * C * HD;
    l0::Mem qb = dv.up(c.qb), q8 = dv.up(c.q8), qs = dv.up(c.qs), k8 = dv.up(c.k8), vv = dv.up(c.v8), ks = dv.up(c.ks),
            vs = dv.up(c.vs), lists = dv.up(c.lists), O = dv.zeros(on * 4);
    l0::Module mb(dv.ctx, kernels::path(v8)), mi(dv.ctx, kernels::path(vi)), mq(dv.ctx, kernels::path(vq));
    const std::array<uint32_t, 3> g{C, f.kvh, 1};
    l0::Kernel kb = bound(mb, wg, {qb, k8, vv, lists, O, 0u, C, ks, vs});
    run(dv, kb, g);
    const std::vector<float> ob = dv.rd<float>(O, on);
    l0::Kernel ki = bound(mi, wg, {q8, k8, vv, lists, O, 0u, C, ks, vs, qs});
    run(dv, ki, g);
    const std::vector<float> oi = dv.rd<float>(O, on);
    l0::Kernel kq = bound(mq, wg, {qb, k8, vv, lists, O, 0u, C, ks, vs});
    run(dv, kq, g);
    const std::vector<float> oq = dv.rd<float>(O, on);
    for (size_t i = 0; i < on; ++i) diff += std::memcmp(&oi[i], &oq[i], 4) != 0;
    for (uint32_t h = 0; h < f.qh; ++h)
      for (uint32_t m = 0; m < C; ++m)
        worst = std::min(worst, cosine(&ob[(size_t(h) * C + m) * HD], &oq[(size_t(h) * C + m) * HD], HD));
    if (paged) {   // the cache's pages reversed: page p of the sequence at table[p] = n - 1 - p
      const uint32_t np = c.cache_rows / kernels::kKvPage;
      std::vector<uint32_t> table(np);
      for (uint32_t p = 0; p < np; ++p) table[p] = np - 1 - p;
      const size_t pr = size_t(kernels::kKvPage) * f.kvh;   // a page's cache rows of kv heads
      std::vector<int8_t> pk(c.k8.size()), pv(c.v8.size());
      std::vector<uint16_t> pks(c.ks.size()), pvs(c.vs.size());
      for (uint32_t p = 0; p < np; ++p) {
        std::copy_n(c.k8.begin() + p * pr * HD, pr * HD, pk.begin() + table[p] * pr * HD);
        std::copy_n(c.v8.begin() + p * pr * HD, pr * HD, pv.begin() + table[p] * pr * HD);
        std::copy_n(c.ks.begin() + p * pr, pr, pks.begin() + table[p] * pr);
        std::copy_n(c.vs.begin() + p * pr, pr, pvs.begin() + table[p] * pr);
      }
      l0::Mem pkm = dv.up(pk), pvm = dv.up(pv), pksm = dv.up(pks), pvsm = dv.up(pvs), tm = dv.up(table);
      l0::Module mp(dv.ctx, kernels::path(kernels::kv_paged(vq)));
      l0::Kernel kp = bound(mp, wg, {qb, pkm, pvm, lists, O, 0u, C, pksm, pvsm, tm});
      run(dv, kp, g);
      const std::vector<float> op = dv.rd<float>(O, on);
      for (size_t i = 0; i < on; ++i) pdiff += std::memcmp(&op[i], &oq[i], 4) != 0;
    }
  }
  std::printf("%s: _I8SQ vs _I8S on the writer's q8: %zu of %zu words differ; paged twin %s %zu differ; cosine against "
              "the bf16-score _KV8 worst %.7f (bar 0.999)\n",
              f.tag.c_str(), diff, size_t(2) * f.qh * 64 * HD, paged ? "built," : "not built,", pdiff, worst);
  check(diff == 0, "_KV8_I8SQ is not bitwise _KV8_I8S on the writer's q8");
  check(pdiff == 0, "the paged _KV8_I8SQ is not bitwise the contiguous one");
  check(worst >= 0.999, "_KV8_I8SQ below cosine 0.999 against _KV8");
}

void bench(Dev& dv, const Form& f) {
  const std::string v8 = "q4_pf_sparse_attn_" + f.tag + "_KV8", vi = v8 + "_I8S", vq = v8 + "_I8SQ";
  const uint32_t wg = qk::kPfSparseWg, C = 2048;
  const Case c(f.qh, f.kvh, 2051, C, 31);
  l0::Mem qb = dv.up(c.qb), q8 = dv.up(c.q8), qs = dv.up(c.qs), k8 = dv.up(c.k8), vv = dv.up(c.v8), ks = dv.up(c.ks),
          vs = dv.up(c.vs), lists = dv.up(c.lists), O = dv.zeros(size_t(f.qh) * C * HD * 4);
  l0::Module mb(dv.ctx, kernels::path(v8)), mi(dv.ctx, kernels::path(vi)), mq(dv.ctx, kernels::path(vq));
  l0::Kernel kb = bound(mb, wg, {qb, k8, vv, lists, O, 0u, C, ks, vs}),
             ki = bound(mi, wg, {q8, k8, vv, lists, O, 0u, C, ks, vs, qs}),
             kq = bound(mq, wg, {qb, k8, vv, lists, O, 0u, C, ks, vs});
  const std::array<uint32_t, 3> g{C, f.kvh, 1};
  for (int w = 0; w < 2; ++w)
    for (l0::Kernel* k : {&kb, &kq, &ki}) timed(dv, *k, g, 20);
  std::vector<double> tb, tq, ti;
  for (int r = 0; r < 3; ++r) {
    tb.push_back(timed(dv, kb, g, 20));
    tq.push_back(timed(dv, kq, g, 20));
    ti.push_back(timed(dv, ki, g, 20));
  }
  for (auto* t : {&tb, &tq, &ti}) std::sort(t->begin(), t->end());
  std::printf("bench %s: sparse flash, %u rows at pos 2051 (~2050 listed): _KV8 %.1f us, _KV8_I8SQ %.1f us (%.3fx), "
              "_KV8_I8S %.1f us (%.3fx)\n", f.tag.c_str(), C, tb[1], tq[1], tq[1] / tb[1], ti[1], ti[1] / tb[1]);
}

}  // namespace

int main(int argc, char** argv) {
  if (l0::Context::gpu_count() == 0) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  const bool do_bench = argc > 1 && std::string(argv[1]) == "--bench";
  std::vector<Form> forms;
  for (const qk::Q4Shapes* sh : {&qk::kFlashNext, &qk::kQwen4Moe}) {
    forms.push_back({"Q" + std::to_string(sh->q_heads) + "KV" + std::to_string(sh->kv_heads), sh->q_heads, sh->kv_heads});
    forms.push_back({"Q" + std::to_string(sh->q_heads / 2) + "KV" + std::to_string(sh->kv_heads / 2), sh->q_heads / 2,
                     sh->kv_heads / 2});
  }
  Dev dv;
  uint32_t ran = 0;
  for (const Form& f : forms) {
    const std::string v8 = "q4_pf_sparse_attn_" + f.tag + "_KV8";
    if (!built(v8) || !built(v8 + "_I8S") || !built(v8 + "_I8SQ")) {
      std::printf("%s: not built, skipped\n", f.tag.c_str());
      continue;
    }
    ++ran;
    if (do_bench) bench(dv, f);
    else correctness(dv, f);
  }
  if (ran == 0) {
    std::printf("SKIP: no _KV8_I8SQ binary built\n");
    return 77;
  }
  if (failures) {
    std::printf("qwen4exp_kv8_i8sq_test: %d FAIL(s)\n", failures);
    return 1;
  }
  std::printf("qwen4exp_kv8_i8sq_test OK (%u head forms)\n", ran);
  return 0;
}
