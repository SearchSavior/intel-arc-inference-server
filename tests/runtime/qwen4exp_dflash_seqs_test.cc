// DFlash 2 beside several Qwen3.8-Flash-Next or Qwen4-35B-A3B requests on the KV page pool (pp or tp, and one card for
// Qwen4-35B-A3B; two requests): each request
// drafts with its own drafter session (its ring, taps, control block and lists; the weights and scratch shared), so a
// request's greedy rounds beside the other's - interleaved on one thread, and in flight on two threads - are bitwise
// its rounds alone: the same ids AND the same drafts a round (greedy verify keeps the ids whatever the drafts are, so
// the drafts are what shows a session's ring or taps written by the other request). Request 1 starts from a snapshot
// of request 0's (the prefix cache's hit: the state and the drafter's ring moved between sessions), restored while
// request 0 decodes. The drafter's sessions take the plan's bytes (dflash_seqs_bytes).
//   qwen4exp_dflash_seqs_test <checkpoint> <drafter> <prompt.ids> one|pp|tp [weights-cache-dir]
// The real checkpoint and drafter (the drafter taps target layers 5..45, so no synthetic checkpoint carries it), planned
// and loaded as b70-serve does (cli::qwen4exp::settle with the drafter, max_len 16384, --host-experts gpu). One card
// runs the same engine as pp (Qwen4ExpEngine; Flash-Next does not fit one card, Qwen4-35B-A3B does). SKIP 77 without
// the files.
#include <algorithm>
#include <array>
#include <barrier>
#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "check.h"
#include "cli/hardware_gate.h"
#include "cli/qwen4exp_decode.h"
#include "cli/qwen4exp_dflash.h"
#include "loader/flash_next_dflash.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/qwen4exp_rig.h"

namespace {
namespace rq = runtime::qwen4exp;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kRounds = 24;

// a request's run: every id it generated, and every round's drafts
struct Run {
  Ids ids, drafts;
};

// a greedy round at the deepest K: draft, verify, the accepted prefix, the deferred commit (b70-serve's adapter's order)
template <class E>
void round(E& e, Run& run) {
  const uint32_t k = std::min(e.max_draft(), e.max_verify_k());
  const runtime::dflash::DFlashDraftOut& o = e.draft_tap(k, 0.0f, 0);
  e.verify(k);
  const uint32_t* v = e.verify_ids();
  run.drafts.insert(run.drafts.end(), o.ids, o.ids + k);
  uint32_t j = 0;
  while (j < k && o.ids[j] == v[j]) ++j;
  run.ids.insert(run.ids.end(), v, v + j + 1);
  e.commit(j, v[j], true);
}

template <class E>
void rounds(E& e, Run& run) {
  run.ids.push_back(e.pending());
  for (uint32_t i = 0; i < kRounds; ++i) round(e, run);
}

struct Snapshot {
  uint32_t at = 0;
  std::vector<uint8_t> state, kv;
};

// request 1's start: the snapshot (request 0's), then the rest of its prompt
template <class E>
void restore(E& e, const Snapshot& s, const Ids& prompt) {
  e.load_kv(0, s.at, s.kv.data());
  e.load_state(s.state.data(), s.at);
  e.prefill(Ids(prompt.begin() + s.at, prompt.end()));
}

const char* differs(const Run& a, const Run& b) {
  return a.ids != b.ids ? "ids" : a.drafts != b.drafts ? "drafts" : nullptr;
}

template <class E>
int run(E& e, runtime::dflash::DFlashDrafter& d, const model::DFlashDesc& dd, loader::DraftFormat f, const Ids& base) {
  int bad = 0;
  const size_t more = d.buffers().bytes() - d.buffers().sz.total();
  const size_t plan = rq::dflash_seqs_bytes(dd, e.model().desc.hidden, e.model().desc.vocab, e.max_len(), f, e.seqs());
  std::printf("dflash seqs: the drafter's further sessions %zu B, planned %zu B\n", more, plan);
  if (more != plan) {
    std::fprintf(stderr, "dflash seqs: the drafter's sessions are not their plan\n");
    ++bad;
  }
  const Ids p0(base.begin(), base.begin() + 1500);
  const Ids p1(base.end() - 3000, base.end());
  Snapshot s;
  s.at = E::kBlock;
  e.select(0);
  e.reset();
  e.prefill(Ids(p1.begin(), p1.begin() + s.at));
  s.state.resize(e.state_bytes());
  s.kv.resize(e.kv_bytes(s.at));
  e.save_state(s.state.data());
  e.save_kv(0, s.at, s.kv.data());
  const auto start = [&](uint32_t r) {
    if (r == 0)
      e.prefill(p0);
    else
      restore(e, s, p1);
  };
  const auto reset_both = [&] {
    for (uint32_t r = 0; r < 2; ++r) {
      e.select(r);
      e.reset();
    }
  };
  Run alone[2], both[2], flight[2];
  reset_both();
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    start(r);
    rounds(e, alone[r]);
    e.reset();
  }
  // interleaved on one thread: a round of each in turn
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    start(r);
    both[r].ids.push_back(e.pending());
  }
  for (uint32_t i = 0; i < kRounds; ++i)
    for (uint32_t r = 0; r < 2; ++r) {
      e.select(r);
      round(e, both[r]);
    }
  reset_both();
  // in flight: each on its own thread, request 1 restoring and prefilling while request 0 decodes
  {
    std::exception_ptr err[2];
    std::barrier go(2);
    std::vector<std::thread> th;
    for (uint32_t r = 0; r < 2; ++r)
      th.emplace_back([&, r] {
        try {
          e.bind(r);
          if (r == 0) start(0);
          go.arrive_and_wait();
          if (r == 1) start(1);
          rounds(e, flight[r]);
        } catch (...) {
          err[r] = std::current_exception();
          go.arrive_and_drop();
        }
      });
    for (std::thread& t : th) t.join();
    for (const std::exception_ptr& x : err)
      if (x) std::rethrow_exception(x);
  }
  reset_both();
  e.select(0);
  for (uint32_t r = 0; r < 2; ++r) {
    std::printf("dflash seqs: request %u (%zu ids, %zu drafts alone)\n", r, alone[r].ids.size(), alone[r].drafts.size());
    for (const auto& [what, x] : {std::pair{"interleaved with the other", &both[r]},
                                  std::pair{"in flight beside the other", &flight[r]}}) {
      const char* w = differs(*x, alone[r]);
      std::printf("dflash seqs: request %u %s: %s\n", r, what, w ? "DIFFERS from itself alone" : "bitwise itself alone");
      if (w) {
        std::fprintf(stderr, "dflash seqs: request %u %s: its %s differ\n", r, what, w);
        ++bad;
      }
    }
  }
  std::printf("dflash seqs %s\n", bad ? "FAILED" : "OK");
  return bad;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s <checkpoint> <drafter> <prompt.ids> one|pp|tp [weights-cache-dir]\n", argv[0]);
    return 2;
  }
  namespace cq = cli::qwen4exp;
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  const std::string mode = argv[4];
  CHECK(mode == "one" || mode == "pp" || mode == "tp");
  loader::DraftFormat f{};
  std::optional<loader::DFlashCheckpoint> ck;
  try {
    ck.emplace(loader::flash_next::open(argv[2], f));
  } catch (const std::exception& e) {
    std::printf("SKIP: the drafter: %s\n", e.what());
    return 77;
  }
  cq::DecodeArgs a;
  a.path = snap;
  a.pipe.mode = mode == "tp" ? cli::Parallel::Tp : mode == "pp" ? cli::Parallel::Pp : cli::Parallel::One;
  a.pipe.devices = mode == "pp" ? 2 : 1;
  a.pp_given = mode == "pp";
  a.lm_head = loader::LmHeadForm::Int8;
  a.prefill = true;
  a.seqs = 2;
  a.max_len = cli::MaxLenArg{false, 16384};
  a.host_experts = rq::CpuExperts::Mode::Off;
  if (argc > 5) a.weights_cache = argv[5];
  const model::Qwen4ExpDesc full = cq::checkpoint_desc(a.path, a.kv8, a.pf_int8());
  loader::flash_next::check(*ck, {full.name, full.layers, full.hidden, full.vocab});
  a.dflash = ck->desc();
  a.df_format = f;
  const Ids base = qwen4exp_rig::read_ids(argv[3], full.vocab);
  CHECK(base.size() >= 3000);
  const loader::Q4PleHost ple(loader::q4_ple_dir(snap));
  a.cards = mode == "one" ? 1 : cli::hardware_gate().cards;
  if (a.cards < 2 && mode != "one") {
    std::printf("SKIP: two cards\n");
    return 77;
  }
  auto c0 = std::make_unique<l0::Context>(0u);
  auto c1 = mode == "one" ? nullptr : std::make_unique<l0::Context>(*c0, 1u);
  std::vector<l0::Context*> ctx = {c0.get()};
  if (c1) ctx.push_back(c1.get());
  const std::array<size_t, runtime::kPpDevices> dev{c0->memory_bytes(), (c1 ? c1 : c0)->memory_bytes()};
  const cq::Settled s = cq::settle(full, a, dev, a.path, &ple);
  loader::Q4LoadedModel model = loader::load_qwen4exp(
      ctx, a.path, s.max_len, s.placement, a.lm_head, 0, false, s.tier ? &*s.tier : nullptr,
      s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(), a.weights_cache);
  model.desc.seqs = s.desc.seqs;
  CHECK(model.desc.seqs == 2);
  const model::DFlashTargetShape shape{full.name, full.layers, full.hidden, full.vocab};
  cq::Q4Drafter drafter(ctx, model, a.pipe.tp(),
                        loader::load_drafter(cq::Q4Drafter::card(ctx, a.pipe.tp()), argv[2], shape,
                                             *model.parts[0].embed, f),
                        s.max_len, ck->desc().max_k());
  std::printf("dflash seqs: %s, max_len %u, the drafter %s\n", mode.c_str(), s.max_len,
              loader::draft_format_name(f));
  if (mode == "tp") {
    rq::Qwen4ExpTpEngine e(*c0, *c1, std::move(model), s.max_len, {}, a.host_experts, &drafter.d);
    drafter.attach(e, ctx, s.max_len);
    e.prepare_prefill();
    return run(e, drafter.d, ck->desc(), f, base) ? 1 : 0;
  }
  runtime::PipelineOptions opt;
  rq::Qwen4ExpEngine e(ctx, std::move(model), s.max_len, false, opt, {}, a.host_experts, &drafter.d);
  drafter.attach(e, ctx, s.max_len);
  e.prepare_prefill();
  return run(e, drafter.d, ck->desc(), f, base) ? 1 : 0;
}
