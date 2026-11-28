// MTP across the split is BITWISE the single-card MTP
// on device 0, and M2 holds across the split. Every comparison is memcmp: PP changes
// where the layers and the head run, not what they compute (the same kernels in the same order
// on the same data, plus the hand-off's copies).
//
//   reference  one card (runtime::Engine on device 0, the head loaded): the prose prompt
//              through Engine::prefill (which fills the head's KV); then a greedy speculative
//              run of 64 iterations with K cycling 3, 1, 2, 0 - every draft's logits row,
//              every verify's k + 1 rows, the ids; the session at the end (save_state: the
//              live verify slot, the conv rings, the head's hidden row; save_kv over [0, pos)
//              with the head's layer; the Control block). M2: from a snapshot, 4 plain steps'
//              logits rows against ONE verify at M = 4 over the same ids (teacher-forced) - since
//              (gemm_sm at M >= 2) not bitwise on one card: recorded, mtp_verify_test grades it.
//              A restore with MTP: a 4103-id hooked prefill (block hooks at 2048 and 4096, the
//              state and KV saved inside each hook, then at the end).
//   each configuration  --pp 2 at the auto split, and the cuts at 5 and 62: the
//              same three runs on runtime::PipelineEngine, everything above bitwise one card's;
//              both Control blocks equal after every call; M2's rows on the
//              pipeline bitwise the one card's (not plain == verify any more); the one card's snapshot after the prefill restored into the pipeline and
//              the speculative run continued from it, bitwise.
//
// argv: [1] the checkpoint, [2] `int8` for the int8 lm_head. B70_KV_CACHE selects the KV form
// (pp_mtp_kv8_test). Exits 77 (SKIP) with fewer than two GPUs or without peer access.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "check.h"
#include "golden_common.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "model/qwen35.h"
#include "runtime/control.h"
#include "runtime/engine.h"
#include "runtime/pipeline_engine.h"
#include "runtime/pipeline_place.h"
#include "runtime/pipeline_plan.h"

namespace {
using model::Qwen35;
using Bytes = std::vector<uint8_t>;
constexpr uint32_t kMaxLen = 16384;
constexpr uint32_t kIters = 64;
constexpr uint32_t kHooked = 4103;   // 2048 + 2048 + 7: two mid-prompt block ends
// A device-1 chunk of 2048 rows is well under a second at these lengths (one card's whole chunk
// is ~1 s at 4k, the benchmark record); the hook waits longer than that.
constexpr uint32_t kHookSleepMs = 1500;

// What a run leaves, compared bitwise across the engines.
struct Record {
  std::vector<uint32_t> ids;
  std::vector<float> rows;   // every draft row, then every verify's rows, in order
  Bytes state, kv;
  runtime::Control ctl{};
  bool deferred = false;   // verify-cost-m8: the one-card engine commits by replay (its live slot stays 0)
  std::vector<float> m2_plain, m2_verify;   // M2: 4 plain rows / one M = 4 verify's rows
  std::vector<Bytes> hooked;                // state + KV at 2048, 4096, 4103
};

// The engines' calls, one shape (runtime::Engine on device 0, or the pipeline).
struct OneCard {
  runtime::Engine& e;
  l0::CmdList imm;
  runtime::Control* c() { return e.buffers().control.as<runtime::Control>(); }
  uint32_t pending() { return c()->cur_token[0]; }
  void set_pending(uint32_t id) { c()->cur_token[0] = id; }
  void set_draft(uint32_t i, uint32_t id) { c()->cur_token[1 + i] = id; }
  void rows(std::vector<float>& out, uint32_t n) {
    const size_t at = out.size();
    out.resize(at + size_t(n) * Qwen35::kVocab);
    imm.copy(out.data() + at, e.verify_logits_device(), size_t(n) * Qwen35::kVocab * 4);
  }
  void qrow(std::vector<float>& out, uint32_t i) {
    const size_t at = out.size();
    out.resize(at + Qwen35::kVocab);
    imm.copy(out.data() + at, e.mtp_logits_device() + size_t(i) * Qwen35::kVocab, Qwen35::kVocab * 4);
  }
  runtime::Control control() { return *c(); }
  bool deferred() { return e.gdn_deferred(); }
  void check_in_step(const char*) {}
};
struct TwoCards {
  runtime::PipelineEngine& e;
  uint32_t pending() { return e.pending(); }
  void set_pending(uint32_t id) { e.set_token(id); }
  void set_draft(uint32_t i, uint32_t id) { e.set_draft_input(i, id); }
  void rows(std::vector<float>& out, uint32_t n) {
    const size_t at = out.size();
    out.resize(at + size_t(n) * Qwen35::kVocab);
    e.read_logits_into(out.data() + at, n);
  }
  void qrow(std::vector<float>& out, uint32_t i) {
    const size_t at = out.size();
    out.resize(at + Qwen35::kVocab);
    e.read_draft_logits_into(out.data() + at, i);
  }
  runtime::Control control() { return e.control(1); }
  bool deferred() { return false; }
  void check_in_step(const char* where) {
    if (std::memcmp(&e.control(0), &e.control(1), sizeof(runtime::Control)) != 0) {
      std::fprintf(stderr, "%s: the two Control blocks differ (pos %u / %u, live %u / %u)\n", where,
                   e.control(0).pos, e.control(1).pos, e.control(0).gdn_live, e.control(1).gdn_live);
      CHECK(false);
    }
  }
};

template <class E>
Bytes state_of(E& e) {
  Bytes s(e.state_bytes());
  e.save_state(s.data());
  return s;
}
template <class E>
Bytes kv_of(E& e, uint32_t end) {
  Bytes s(e.kv_bytes(end));
  e.save_kv(0, end, s.data());
  return s;
}

// The speculative run: K cycles 3, 1, 2, 0; greedy acceptance (b70-decode --mtp's loop).
template <class E, class W>
void spec_run(E& e, W& w, Record& r) {
  static constexpr uint32_t kCycle[4] = {3, 1, 2, 0};
  for (uint32_t it = 0; it < kIters; ++it) {
    const uint32_t k = std::min(kCycle[it % 4], e.max_verify_k());
    const uint32_t x = w.pending();
    r.ids.push_back(x);
    if (k == 0) {
      e.verify(0);
      w.rows(r.rows, 1);
      e.commit(0, e.verify_ids()[0]);
    } else {
      e.draft(k);
      for (uint32_t i = 0; i < k; ++i) w.qrow(r.rows, i);
      e.verify(k);
      w.rows(r.rows, k + 1);
      uint32_t j = 0;
      while (j < k && e.draft_ids()[j] == e.verify_ids()[j]) ++j;
      for (uint32_t i = 0; i < j; ++i) r.ids.push_back(e.draft_ids()[i]);
      e.commit(j, e.verify_ids()[j]);
    }
    w.check_in_step("spec run");
  }
  r.state = state_of(e);
  r.kv = kv_of(e, e.pos());
  r.ctl = w.control();
  r.deferred = w.deferred();
}

// M2 at the session's pos: 4 plain steps, then (restored) one verify at M = 4 of those ids.
template <class E, class W>
void m2(E& e, W& w, Record& r) {
  const uint32_t at = e.pos();
  const Bytes st = state_of(e), kv = kv_of(e, at);
  const uint32_t x0 = w.pending();
  std::vector<uint32_t> ids{x0};
  for (uint32_t i = 0; i < 4; ++i) {
    e.verify(0);
    w.rows(r.m2_plain, 1);
    ids.push_back(e.verify_ids()[0]);
    e.commit(0, e.verify_ids()[0]);
  }
  e.load_state(st.data(), at);
  e.load_kv(0, at, kv.data());
  w.set_pending(x0);
  for (uint32_t i = 0; i < 3; ++i) w.set_draft(i, ids[1 + i]);
  e.verify(3);
  w.rows(r.m2_verify, 4);
  e.commit(3, e.verify_ids()[3]);
  w.check_in_step("M2");
}

// A restore with MTP: a hooked prefill; the hook saves the state and the KV (the head's layer too),
// compared WHOLE. The head's KV row at `end - 1` of a mid-prompt snapshot is not written yet on
// one card (the next chunk's step_mtp_kv writes it, from the pair (h_{end-1}, x_end)); under
// --pp 2 that chunk may run on device 1 while the hook reads the KV, so the pipeline reads the
// row from a shadow taken before it (PipelineEngine::snap_head_kv_). The row is not always
// rewritten after a restore: a block below a deeper snapshot keeps it (pp_prefix_gpu_mtp_test's
// sequences e and f, whose sessions differed there). A mid-prompt hook sleeps first, so the
// next chunk has finished on device 1 before the KV is read - the race made certain, not timed.
template <class E>
void hooked(E& e, const std::vector<uint32_t>& ids, Record& r) {
  e.set_block_hook([&](uint32_t end, bool) {
    if (end < ids.size()) std::this_thread::sleep_for(std::chrono::milliseconds(kHookSleepMs));
    Bytes b = state_of(e);
    Bytes kv = kv_of(e, end);
    b.insert(b.end(), kv.begin(), kv.end());
    r.hooked.push_back(std::move(b));
  });
  e.prefill(ids);
  e.set_block_hook({});
}

void same(const std::vector<float>& a, const std::vector<float>& b, const std::string& what) {
  CHECK_EQ(a.size(), b.size());
  if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) {
    size_t i = 0;
    while (i < a.size() && std::memcmp(&a[i], &b[i], 4) == 0) ++i;
    std::fprintf(stderr, "%s: differs at float %zu (row %zu)\n", what.c_str(), i, i / Qwen35::kVocab);
    CHECK(false);
  }
}
void same(const Bytes& a, const Bytes& b, const std::string& what) {
  CHECK_EQ(a.size(), b.size());
  if (a != b) {
    size_t i = 0;
    while (a[i] == b[i]) ++i;
    std::fprintf(stderr, "%s: differs at byte %zu of %zu\n", what.c_str(), i, a.size());
    CHECK(false);
  }
}
void compare(const Record& ref, const Record& got, const std::string& what) {
  if (ref.ids != got.ids) {
    size_t i = 0;
    while (i < ref.ids.size() && i < got.ids.size() && ref.ids[i] == got.ids[i]) ++i;
    std::fprintf(stderr, "%s: ids differ at %zu\n", what.c_str(), i);
    CHECK(false);
  }
  same(ref.rows, got.rows, what + ": draft / verify logits");
  same(ref.state, got.state, what + ": state (live slot, conv rings, head hidden)");
  same(ref.kv, got.kv, what + ": KV with the head's layer");
  CHECK_EQ(ref.ctl.pos, got.ctl.pos);
  CHECK_EQ(ref.ctl.cur_token[0], got.ctl.cur_token[0]);
  if (!ref.deferred) CHECK_EQ(ref.ctl.gdn_live, got.ctl.gdn_live);
  same(ref.m2_plain, got.m2_plain, what + ": M2 plain rows");
  same(ref.m2_verify, got.m2_verify, what + ": M2 verify rows");
  CHECK_EQ(ref.hooked.size(), got.hooked.size());
  for (size_t i = 0; i < ref.hooked.size(); ++i)
    same(ref.hooked[i], got.hooked[i], what + ": hooked snapshot " + std::to_string(i));
  std::printf("%s: %zu ids, %zu logits rows, state, KV + head layer, M2 and %zu hooked snapshots "
              "bitwise one card; pos %u, live slot %u\n",
              what.c_str(), got.ids.size(), got.rows.size() / Qwen35::kVocab, got.hooked.size(),
              got.ctl.pos, got.ctl.gdn_live);
  std::fflush(stdout);
}

std::vector<uint32_t> repeat_to(const std::vector<uint32_t>& src, size_t n) {
  std::vector<uint32_t> out;
  while (out.size() < n) out.insert(out.end(), src.begin(), src.end());
  out.resize(n);
  return out;
}

struct Config {
  uint32_t split;   // 0 = auto
};
}  // namespace

int main(int argc, char** argv) {
  const std::string checkpoint = argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ";
  const loader::LmHeadForm head = argc > 2 && std::string(argv[2]) == "int8" ? loader::LmHeadForm::Int8
                                                                             : loader::LmHeadForm::Checkpoint;
  const runtime::KvCache kv = runtime::default_kv_cache();
  const uint32_t gpus = l0::Context::gpu_count();
  if (gpus < 2) {
    std::printf("SKIP: --pp 2 needs two GPUs, Level Zero shows %u\n", gpus);
    return 77;
  }
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);
  if (!d0.can_access_peer(d1)) {
    std::printf("SKIP: device 0 cannot access device 1's memory (zeDeviceCanAccessPeer)\n");
    return 77;
  }
  const std::vector<uint32_t> prompt = golden::read_ids("tests/golden/prompts/prose.ids");
  const std::vector<uint32_t> longp = repeat_to(golden::read_ids("tests/golden/prompts/long32k.ids"), kHooked);

  // --- the single-card reference on device 0 -------------------------------------------------
  Record ref;
  Bytes snap_state, snap_kv;
  uint32_t snap_at = 0, snap_pending = 0;
  {
    runtime::Engine e(d0, loader::load(d0, checkpoint, kMaxLen, /*mtp=*/true, head), kMaxLen, false, kv);
    OneCard w{e, l0::CmdList::immediate(d0)};
    e.prepare_prefill();
    hooked(e, longp, ref);
    e.reset();
    e.prefill(prompt);
    snap_at = e.pos();
    snap_pending = w.pending();
    snap_state = state_of(e);
    snap_kv = kv_of(e, snap_at);
    spec_run(e, w, ref);
    m2(e, w, ref);
    // One card's own M2. The verify rows used to be the plain rows; now the verify
    // list's linears run gemm_sm (M >= 2) and its rows are graded against M = 1 by mtp_verify_test (N4, the f32 judge) -
    // here the worst row cosine is printed, and the gate stays what this test is about: the pipeline's M2 rows (plain
    // and verify) bitwise the one card's, below.
    {
      const size_t V = ref.m2_plain.size() / 4;
      double worst = 1;
      for (size_t r = 0; r < 4; ++r) {
        double ab = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < V; ++i) {
          const double x = ref.m2_plain[r * V + i], y = ref.m2_verify[r * V + i];
          ab += x * y;
          aa += x * x;
          bb += y * y;
        }
        worst = std::min(worst, ab / std::sqrt(aa * bb));
      }
      std::printf("reference (one card, device 0): %zu ids in %u iterations, M2 verify rows against the plain rows: "
                  "%s, worst cosine %.9f (recorded)\n", ref.ids.size(), kIters,
                  ref.m2_plain == ref.m2_verify ? "bitwise" : "not bitwise", worst);
    }
  }

  bool first = true;
  for (const Config c : {Config{0}, Config{5}, Config{62}}) {
    loader::LoadedModel full = loader::load(d0, checkpoint, kMaxLen, /*mtp=*/true, head);
    const runtime::PpWeights wts = runtime::pp_weights(full);
    runtime::PpExtras x;
    x.mtp = true;
    const uint32_t split = c.split ? c.split
                                   : runtime::pp_auto_split(*full.desc, wts, kMaxLen, kv,
                                                            runtime::PrefillPath{}, x);
    runtime::PipelineEngine e(d0, d1, runtime::place_stages(d0, d1, std::move(full), split), kMaxLen, {}, kv);
    CHECK(e.mtp());
    TwoCards w{e};
    const std::string what = std::string("--pp 2 --mtp, split ") + std::to_string(split);
    // The lists: the stages' verify launches add up to one card's at every M (capture asserts
    // it too), the draft lists are one card's.
    for (uint32_t M = 1; M <= 4; ++M)
      CHECK_EQ(e.verify_step(0, M).kernel_count + e.verify_step(1, M).kernel_count,
               runtime::pp_stage_verify_launches(*e.model(0).desc, e.stage(0)) +
                   runtime::pp_stage_verify_launches(*e.model(0).desc, e.stage(1)));
    for (uint32_t d = 0; d < 2; ++d) std::printf("  %s\n", e.memory_line(d).c_str());
    Record got;
    e.prepare_prefill();
    hooked(e, longp, got);
    w.check_in_step("hooked prefill");
    e.reset();
    e.prefill(prompt);
    w.check_in_step("prefill");
    CHECK_EQ(e.pos(), snap_at);
    same(state_of(e), snap_state, what + ": the state after the prefill");
    same(kv_of(e, snap_at), snap_kv, what + ": the KV after the prefill (the head's prefill fill)");
    spec_run(e, w, got);
    m2(e, w, got);
    // the pipeline's verify rows are not bitwise its plain rows (gemm_sm at M >= 2), as on one card;
    // compare() below holds both - plain and verify - bitwise the one card's.
    compare(ref, got, what);
    // A one-card snapshot continued on two cards (the layouts are one).
    if (first) {
      e.reset();
      e.load_state(snap_state.data(), snap_at);
      e.load_kv(0, snap_at, snap_kv.data());
      w.set_pending(snap_pending);
      Record cont;
      spec_run(e, w, cont);
      CHECK(cont.ids == ref.ids);
      same(cont.rows, ref.rows, what + ": continued from one card's snapshot");
      std::printf("%s: one card's snapshot at %u continued on two cards, bitwise\n", what.c_str(), snap_at);
      first = false;
    }
  }
  std::printf("pp_mtp_test: OK\n");
  return 0;
}
