// Host misses of a row step across requests under tp: how many routed experts a step reads from host memory when
// several requests' rows share one MoE pass (each distinct expert read once a step), against each request stepping
// alone. Each request decodes its own prompt greedily on one tp engine; its routes are recorded a row at a time. The
// misses are counted against two tiers - the experts each card keeps resident as b70-serve plans them at
// --max-num-seqs 1 and at <seqs> (every request's KV at the cap), <max_len>, MTP and the prompt pass planned (the
// prefill scratch's lent experts not counted). Then for every step s and run width R (a request's rows of a step: 1 plain, 4 MTP, 8 DFlash) the
// union over requests 0..N-1 of rows [s R, s R + R) a layer is counted: distinct experts, and those not resident on
// card 0 / card 1 (a card reads its half of each). Printed: the means a step, and the host read time at kTierHostGbps.
// checkpoint weights-cache-dir max_len seqs gen prompt.ids...   (up to 4 prompts, each its own request)
#include <algorithm>
#include <array>
#include <cstdio>
#include <set>

#include "check.h"
#include "runtime/qwen4exp_rig.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"

namespace rq = runtime::qwen4exp;

int main(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr, "usage: %s checkpoint weights-cache-dir max_len seqs gen prompt.ids...\n", argv[0]);
    return 2;
  }
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1]);
  if (snap.empty()) return 77;
  const std::string wcache = argv[2];
  const uint32_t max_len = uint32_t(std::stoul(argv[3])), seqs = uint32_t(std::stoul(argv[4]));
  const uint32_t gen = uint32_t(std::stoul(argv[5]));
  std::vector<std::vector<uint32_t>> prompts;
  for (int i = 6; i < argc && prompts.size() < 4; ++i) {
    prompts.push_back(qwen4exp_rig::read_ids(argv[i], 248320));
    CHECK(!prompts.back().empty() && prompts.back().size() + gen <= max_len);
  }
  const uint32_t reqs = uint32_t(prompts.size());

  qwen4exp_rig::Rig rig;
  qwen4exp_rig::open(rig, 2);
  model::Qwen4ExpDesc dd = loader::qwen4exp_checkpoint_desc(snap, 0);
  const model::Q4Placement pl = model::Q4Placement::tp2(dd, model::Q4TpEnds::Split);
  const std::array<size_t, runtime::kPpDevices> caps = {rig.c0->memory_bytes(), rig.c1->memory_bytes()};
  const std::vector<uint32_t> prof = loader::load_q4_profile(snap, dd);
  struct Tier {
    uint32_t seqs;
    rq::ExpertBudget b;
    rq::ExpertTier t0, t1;
  };
  std::vector<Tier> tiers;
  for (const uint32_t s : {1u, seqs}) {
    dd.seqs = s;   // the KV page pool and every request's state at `s`: the cache b70-serve leaves the experts
    const rq::ExpertBudget b = rq::tp_expert_budget(dd, pl, max_len, true, true, true, caps,
                                                    size_t(runtime::kDefaultReserveGb * 1e9));
    dd.seqs = 1;
    tiers.push_back({s, b, rq::tp_fill_tier(dd, b, 0, prof.empty() ? nullptr : &prof),
                     rq::tp_fill_tier(dd, b, 1, prof.empty() ? nullptr : &prof)});
    std::printf("tier at %u requests, max_len %u: resident a layer card 0 %u, card 1 %u of %u (f %.3f)\n", s, max_len,
                tiers.back().t0.n_vram(0), tiers.back().t1.n_vram(0), dd.experts, tiers.back().b.f());
  }
  std::fflush(stdout);
  const rq::ExpertTier& t0 = tiers[0].t0;
  const rq::ExpertTier& t1 = tiers[0].t1;
  rq::Qwen4ExpTpEngine eng(*rig.c0, *rig.c1,
                           loader::load_qwen4exp(rig.ctx, snap, max_len, pl, loader::LmHeadForm::Int8, 0, false, &t0,
                                                 &t1, rq::kPfC, false, /*ple_ssd=*/true, false, wcache),
                           max_len);
  const auto& d = eng.model().desc;

  // routes[r][t][l][k]: request r's t-th generated row
  std::vector<std::vector<uint32_t>> routes(reqs);
  for (uint32_t r = 0; r < reqs; ++r) {
    eng.reset();
    const auto& p = prompts[r];
    for (size_t i = 0; i < p.size(); i += rq::kPfC)
      eng.prefill(std::vector<uint32_t>(p.begin() + i, p.begin() + std::min(p.size(), i + rq::kPfC)));
    std::string text_ids;
    for (uint32_t j = 0; j < gen; ++j) {
      const std::vector<float> lg = eng.read_logits();
      const uint32_t id = uint32_t(std::max_element(lg.begin(), lg.begin() + d.vocab_used) - lg.begin());
      eng.ingest({id});
      const std::vector<uint32_t> w = eng.read_routes(0);
      for (uint32_t l = 0; l < d.layers; ++l)
        for (uint32_t k = 0; k < d.top_k; ++k) routes[r].push_back(w[size_t(l) * rq::kRouteWords + k]);
      if (j < 24) text_ids += " " + std::to_string(id);
    }
    std::printf("request %u: prompt %zu ids, first ids%s\n", r, p.size(), text_ids.c_str());
    std::fflush(stdout);
  }

  const auto at = [&](uint32_t r, uint32_t t, uint32_t l, uint32_t k) {
    return routes[r][(size_t(t) * d.layers + l) * d.top_k + k];
  };
  std::printf("R = a request's rows a step; N = requests in the step. 'union' = one MoE pass over every run's rows, "
              "'apart' = each request its own step (N x one). Means a step, over every layer: distinct experts read, "
              "host misses card 0 / card 1, host read ms (the slower card, %.1f GB/s, %zu B a half expert)\n",
              rq::kTierHostGbps, tiers[0].b.expert_bytes);
  for (const Tier& T : tiers)
    for (uint32_t R : {1u, 4u, 8u}) {
      const uint32_t steps = gen / R;
      for (uint32_t N = 1; N <= reqs; N *= 2) {
        double u_dist = 0, u_m0 = 0, u_m1 = 0, a_dist = 0, a_m0 = 0, a_m1 = 0;
        for (uint32_t s = 0; s < steps; ++s)
          for (uint32_t l = 0; l < d.layers; ++l) {
            std::set<uint32_t> uni;
            for (uint32_t r = 0; r < N; ++r) {
              std::set<uint32_t> own;
              for (uint32_t t = s * R; t < s * R + R; ++t)
                for (uint32_t k = 0; k < d.top_k; ++k) own.insert(at(r, t, l, k));
              for (uint32_t e : own) {
                a_dist += 1;
                a_m0 += !T.t0.resident(l, e);
                a_m1 += !T.t1.resident(l, e);
              }
              uni.insert(own.begin(), own.end());
            }
            for (uint32_t e : uni) {
              u_dist += 1;
              u_m0 += !T.t0.resident(l, e);
              u_m1 += !T.t1.resident(l, e);
            }
          }
        const auto ms = [&](double m) { return m * double(T.b.expert_bytes) / (rq::kTierHostGbps * 1e6); };
        std::printf("tier %u: R %u N %u (%u steps): union distinct %.1f miss %.1f / %.1f = %.2f ms | apart distinct "
                    "%.1f miss %.1f / %.1f = %.2f ms\n", T.seqs, R, N, steps, u_dist / steps, u_m0 / steps,
                    u_m1 / steps, ms(std::max(u_m0, u_m1) / steps), a_dist / steps, a_m0 / steps, a_m1 / steps,
                    ms(std::max(a_m0, a_m1) / steps));
      }
    }
  return 0;
}
