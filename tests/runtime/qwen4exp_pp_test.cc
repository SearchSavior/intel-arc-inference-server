// Qwen3.8-Flash-Next across two cards on pieces (GPU only; label checkpoint;qwen4exp;pp).
//   qwen4exp_pp_test <synthetic checkpoint> <our export> <ids> [prompt length]
//
//   (a) the synthetic checkpoint (4 layers): --pp 1 against --pp 2 --pipeline-split 2: the prompt + 32 greedy tokens - the tokens and, after every phase, the logits, every route row,
//       every QSA layer's selection and diagnostic, every layer's persistent bytes (KV, the compressed keys and tail
//       rings, the GDN state and conv rings, the PLE rings) and the PLE ids BITWISE equal (
//       the cut is invisible - the materialised H crosses); both Control blocks equal after every phase; and
//       --pipeline-split 1 (the cut AT the PLE layer: device 1's PLE prologue folds nothing) likewise
//   (b) our export at the planner's N for two cards (runtime::qwen4exp::layers_that_fit), split s against s + 1
//       (both fit): the same, bitwise (SKIPs alone without it)
//   (c) P4: drop_next_handoff() - the step throws within the bounds (never hangs), every later step throws until
//       reset(), and after reset() the run is again bitwise (a)'s
//   (d) the hand-off layout: pp_landing_layout(20480, 0) - the norm-sum region empty
// The peer-access refusal (zeDeviceCanAccessPeer false -> refused naming it, Qwen4ExpEngine's constructor) cannot
// be provoked on a P2P-capable pair; it is read, not run. Exit 77 (SKIP) with one GPU or without the synthetic
// checkpoint.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "runtime/control.h"
#include "runtime/pipeline_plan.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp_rig.h"

namespace {
namespace rq = runtime::qwen4exp;
constexpr uint32_t kGen = 32;

void controls_equal(rq::Qwen4ExpEngine& e, const char* phase) {
  if (e.devices() < 2) return;
  const runtime::Control a = e.control(0), b = e.control(1);
  if (std::memcmp(&a, &b, sizeof a) != 0) {
    std::fprintf(stderr, "the two Control blocks differ after %s (pos %u / %u)\n", phase, a.pos, b.pos);
    std::exit(1);
  }
}

struct Run {
  std::vector<uint32_t> tokens;
  std::vector<qwen4exp_rig::State> marks;   // after the prompt, after the generation
};

Run run(rq::Qwen4ExpEngine& e, const std::vector<uint32_t>& ids) {
  Run r;
  e.reset();
  controls_equal(e, "reset");
  e.ingest(ids);
  controls_equal(e, "ingest");
  r.marks.push_back(qwen4exp_rig::read_state(e));
  r.tokens = e.generate(kGen);
  controls_equal(e, "generate");
  r.marks.push_back(qwen4exp_rig::read_state(e));
  return r;
}

void same(const Run& a, const Run& b, const std::string& what) {
  if (a.tokens != b.tokens) {
    std::fprintf(stderr, "%s: the tokens differ\n", what.c_str());
    std::exit(1);
  }
  for (size_t i = 0; i < a.marks.size(); ++i) {
    const std::string diff = qwen4exp_rig::first_difference(a.marks[i], b.marks[i]);
    if (!diff.empty()) {
      std::fprintf(stderr, "%s: %s differs %s\n", what.c_str(), diff.c_str(), i == 0 ? "after the prompt" : "after 32 tokens");
      std::exit(1);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  // (d) the layout, host arithmetic
  {
    const runtime::PpLandingLayout l = runtime::pp_landing_layout(20480, 0);
    CHECK_EQ(l.resid_bytes, size_t(20480));
    CHECK_EQ(l.sumsq_bytes, size_t(0));
    CHECK_EQ(l.sumsq_off % runtime::kPpPage, size_t(0));
    CHECK(l.sumsq_off >= l.resid_bytes);
    CHECK_EQ(l.total, l.sumsq_off);
    const runtime::PpLandingLayout q = rq::landing_layout(model::qwen4exp());
    CHECK(q.resid_bytes == l.resid_bytes && q.sumsq_bytes == 0 && q.total == l.total);
    std::printf("(d) the landing layout: H %zu B, no norm sums (%zu B)\n", l.resid_bytes, l.total);
  }
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <synthetic checkpoint> <our export> <ids> [prompt length]\n", argv[0]);
    return 2;
  }
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: two GPUs needed, Level Zero shows %u\n", l0::Context::gpu_count());
    return 77;
  }
  std::string why;
  const std::string synth = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (synth.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  std::vector<uint32_t> ids = qwen4exp_rig::read_ids(argv[3], 248320);
  if (argc > 4) ids.resize(std::min<size_t>(ids.size(), std::strtoul(argv[4], nullptr, 10)));
  CHECK(!ids.empty());
  qwen4exp_rig::Rig rig;
  qwen4exp_rig::Options o;
  o.max_len = 16384;
  o.timeout_ms = 10000;   // a 4-layer step is milliseconds; (c)'s lost hand-off waits this long

  // (a) the synthetic checkpoint
  qwen4exp_rig::build(rig, synth, o);
  const Run one = run(*rig.eng, ids);
  std::printf("(a) --pp 1: %zu launches, tokens", rig.eng->launches());
  for (uint32_t j = 0; j < 8; ++j) std::printf(" %u", one.tokens[j]);
  std::printf(" ...\n");
  for (uint32_t split : {2u, 1u}) {
    o.devices = 2;
    o.split = split;
    qwen4exp_rig::build(rig, synth, o);
    CHECK_EQ(rig.eng->launches(), rq::decode_launches(rig.eng->model().desc, rig.eng->model().placement));
    const Run two = run(*rig.eng, ids);
    same(one, two, "--pp 2 split " + std::to_string(split));
    std::printf("(a) --pp 2 --pipeline-split %u: %zu launches, bitwise --pp 1\n", split, rig.eng->launches());
    if (split == 2) {
      // (c) P4: a lost hand-off throws within the bounds; every later step throws until reset()
      rq::Qwen4ExpEngine& e = *rig.eng;
      e.reset();
      e.ingest({ids[0]});
      e.drop_next_handoff();
      bool threw = false;
      try {
        e.ingest({ids[1]});
      } catch (const std::exception& ex) {
        threw = true;
        std::printf("(c) the lost hand-off: %s\n", ex.what());
      }
      CHECK(threw);
      threw = false;
      try {
        e.ingest({ids[1]});
      } catch (const std::exception&) {
        threw = true;
      }
      CHECK(threw);
      same(one, run(e, ids), "--pp 2 after a lost hand-off and reset()");
      std::printf("(c) later steps refused until reset(); after it the run is bitwise again\n");
    }
  }

  // (b) our export at the planner's N for two cards, split s against s + 1
  const std::string real = qwen4exp_rig::qwen4exp_snapshot(argv[2], &why);
  if (real.empty()) {
    std::printf("(b) SKIP: %s\n", why.c_str());
  } else {
    // The loader's own check (require_fits: these cards, the default reserve, the int8 head, max_len): the largest
    // N layers_that_fit allows, down to the first whose planned split and a neighbour both fit - (b) compares two.
    const model::Qwen4ExpDesc full = loader::qwen4exp_checkpoint_desc(real);
    const std::array<size_t, runtime::kPpDevices> caps = {rig.c0->memory_bytes(), rig.c1->memory_bytes()};
    const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
    const auto fit = [&](const model::Qwen4ExpDesc& t, uint32_t s) {
      return s >= 1 && s < t.layers &&
             rq::fits(rq::plan(t, model::Q4Placement::two(t, s), o.max_len, true, false), caps, reserve);
    };
    uint32_t n = rq::layers_that_fit(full, 2, o.max_len, true, false, std::min(caps[0], caps[1]), reserve), lo = 0;
    for (; n >= std::max<uint32_t>(2, full.ple_layer + 1); --n) {
      const model::Qwen4ExpDesc t = rq::truncated(full, n);
      const uint32_t s = rq::placement_for(t, 2, o.max_len, true, false, std::min(caps[0], caps[1]), reserve).split;
      if (fit(t, s) && (fit(t, s + 1) || fit(t, s - 1))) {
        lo = fit(t, s + 1) ? s : s - 1;
        break;
      }
    }
    if (!lo) {
      std::fprintf(stderr, "(b) no --layers N of the export has two neighbouring splits that fit these cards\n");
      return 1;
    }
    o.layers = n;
    o.int8_head = true;
    const std::string tag = "--layers " + std::to_string(n) + " of " + std::to_string(full.layers);
    std::printf("(b) %s (the planner's N for two cards at max_len %u), splits %u and %u\n", tag.c_str(), o.max_len,
                lo, lo + 1);
    std::vector<Run> runs;
    for (uint32_t split : {lo, lo + 1}) {
      o.split = split;
      qwen4exp_rig::build(rig, real, o);
      runs.push_back(run(*rig.eng, ids));
      std::printf("(b) %s split %u: %zu launches\n", tag.c_str(), split, rig.eng->launches());
    }
    for (size_t i = 1; i < runs.size(); ++i) {
      // the persistent bytes live on different cards per split but read back in layer order: bitwise
      same(runs[0], runs[i], tag + " run " + std::to_string(i));
    }
    std::printf("(b) splits %u / %u bitwise\n", lo, lo + 1);
  }
  std::puts("qwen4exp_pp_test OK");
  return 0;
}
