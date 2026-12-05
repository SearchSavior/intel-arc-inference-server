// Several requests on --parallel tp: runtime::TpEngine's sequence slots over both B70s (one model copy split over the
// cards, the requests on one KV page pool split by heads over the cards).
//
// The engine: Qwen3.8 with its MTP head and the int8 lm_head (the served form), 8 sequences sharing a pool of 16 pages
// (32768 positions; a request up to 8192), the KV form B70_KV_CACHE's (tp_slots_kv8_test: int8). Prompts: prose / code
// (their first kPrompt ids, fed one replay at a time). Every row list keeps its runs' delta-net rows pending (the
// deferred row build beside the 16- and 32-row lists).
//
//   L1  a slot alone is today's tp engine: the session (the prompt, 16 plain steps, 6 MTP iterations at K = 2) in a
//       one-sequence TpEngine (loaded, run and freed first) and in slot 2 of the pool's engine gives the same ids and
//       the last verify's full logits row bitwise (a slot's lists are today's kernels over its own state and pages).
//   L2  the page table: after every pool operation (takes, a shared page, a private copy, a reset) both cards'
//       device tables equal the host's.
//   L3  the row lists, bitwise: slots 0 and 1 at K = 1 in ONE verify_rows step (4 rows) against each run alone
//       (verify_rows of its own 2 rows) from the same state - every row's id and full logits row; and the commit after
//       the batched step leaves each slot as after its run alone (the next lone step's ids equal).
//   L4  the crossings' counters across the list widths: 8-row, 3-row, plain and 5-row steps in alternation, every step
//       completing (a counter mismatch throws at its bound); then 8-, 32-, 3-, 16-, plain, 20- (on the 32-row list)
//       and 8-row steps the same, both landings in turn.
//   W1  the 16- and 32-row lists, bitwise: slots 0..2 at K 3 (12 rows, padded to 16) against the same beside slot 3
//       at K 3 (16 rows), and slots 0..5 at K 3 (24 rows, padded to 32) against all eight (32 rows) - every row of the
//       shared slots' ids and full logits equal (the padding and a neighbour change no row's bits).
//   W2  the 32-row step against each slot's own 4-row step from the same state: the ids printed (the DPAS attention
//       rounds apart from the narrow lists' v2), and after its commit every slot's lone steps run on its flushed
//       pending rows.
//   L5  the batched drafts (draft_rows: one head pass per draft index for slots 0..2) against each slot's own draft
//       lists from the same state: the drafts printed (equal unless a near-tie: the small-batch lm_head rounds
//       differently from the M = 1 GEMV).
//   P1  the prompt pass into a slot's pages: long32k's first kLong ids (three pages) prefilled and 16 greedy ids in
//       slot 1, then in slot 0, give the one-sequence engine's ids (the paged writers and flash forms are bitwise their
//       twins).
//   S1  a snapshot per slot: slot 2's state and KV (save_state / save_kv through its pages, the one-card host layout)
//       at the prompt's last position but one, restored into slot 0 (load_kv / load_state through slot 0's pages) and
//       the last id prefilled, decodes slot 2's 16 ids.
// `dflash [drafter]` (tp_slots_dflash_test; z-lab/Qwen3.8-27B-DFlash2 by default): the engine with the DFlash drafter split over the cards, 2 slots, no MTP head:
//   D1  a slot alone is today's tp DFlash engine: the prose prompt and 6 greedy rounds at K 7 in a one-sequence
//       engine and in slot 1 give the same ids;
//   D2  two slots' rounds at K 3 together (draft_tap_rows, then one 8-row verify_rows) give each slot the ids of its
//       rounds alone (its own 4-row steps), bitwise - the int4 drafter's batched draft (every slot its block of the
//       32-row list) alone or beside another.
//   D4  four slots' rounds at K 7 together (the batched draft of four blocks, one 32-row verify_rows) against each
//       alone (its block alone, its 8-row step): the ids printed (the 32-row list's DPAS attention rounds apart from
//       the 8-row v2), every round completing.
// `runs [int8] [dflash]` (tp_slots_runs_test, _runs_int8_, _runs_dflash_): several slots' prompt rows in one call of two
// passes (TpEngine::prefill_runs), the pool's engine (MTP head, or the drafter without it), the KV form B70_KV_CACHE's:
//   P-R1  one run is TpEngine::prefill: 1,200 ids (one pair), and a 300-id run after 1,500 ids - the slot's state and
//         KV (save_state / save_kv), its pending id and the logits row, bitwise;
//   P-R2  four runs of 700 (two passes: one run split between them on the 64-grid) and eight of 256 (one pass each):
//         each request's 32 greedy ids against the same rows alone (one run, prefill()'s pair) - identical, or the f32
//         judge where they part (a part without its reference awaits it: 77);
//   P-R3  isolation: a slot outside the call keeps its state and KV bytes.
// argv: [1] the checkpoint; [2] "int8" - the prompt pass on l0-int8 (tp_slots_int8_test), else l0; or "dflash"; or "runs".
// Exits 77 (SKIP) with fewer than two GPUs or without peer access both ways.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "golden_common.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "model/qwen35.h"
#include "loader/dflash_loader.h"
#include "loader/dflash_repack.h"
#include "runtime/dflash/tp_dflash_drafter.h"
#include "runtime/tp_engine.h"
#include "spec_judge.h"
#include "greedy_tie.h"

namespace {
using runtime::TpEngine;
constexpr size_t V = model::Qwen35::kVocab;
constexpr uint32_t kPages = 16, kSlots = 8, kCap = 8192, kPrompt = 96, kPlain = 16, kIters = 6, kK = 2,
                   kLong = 5000;
constexpr loader::LmHeadForm kHead = loader::LmHeadForm::Int8;

struct Session {
  std::vector<uint32_t> ids;
  std::vector<float> last;   // the last verify's full logits row 0
};

// The prompt one replay at a time, kPlain plain steps, kIters greedy MTP iterations at K = kK.
Session session(TpEngine& e, const std::vector<uint32_t>& prompt) {
  Session s;
  e.reset();
  e.ingest(prompt);
  s.ids = e.generate(kPlain);
  for (uint32_t i = 0; i < kIters; ++i) {
    const uint32_t k = std::min(kK, e.max_verify_k());
    e.draft(k);
    const std::vector<uint32_t> d = e.draft_ids();
    e.verify(k);
    uint32_t j = 0;
    while (j < k && e.verify_ids()[j] == d[j]) ++j;
    for (uint32_t t = 0; t < j; ++t) s.ids.push_back(d[t]);
    s.ids.push_back(e.verify_ids()[j]);
    s.last.assign(V, 0.0f);
    e.read_logits_into(s.last.data(), 1);
    e.commit(j, e.verify_ids()[j]);
  }
  return s;
}

TpEngine make(l0::Context& d0, l0::Context& d1, const std::string& ckpt, runtime::KvCache kv, uint32_t max_len,
              std::vector<uint32_t> lens = {}, uint32_t pages = 0) {
  const model::TpCrossing c = runtime::kTpDefaultCrossing;
  return TpEngine(d0, d1,
                  {loader::load_tp(d0, ckpt, {0, c}, max_len, kHead, true),
                   loader::load_tp(d1, ckpt, {1, c}, max_len, kHead, true)},
                  max_len, {}, kv, nullptr, std::move(lens), pages);
}

void tables_equal(const TpEngine& e, const char* after) {
  for (uint32_t r = 0; r < 2; ++r)
    if (e.device_page_table(r) != e.kv_page_table()) {
      std::fprintf(stderr, "L2: card %u's page table differs from the host's after %s\n", r, after);
      CHECK(false);
    }
}

// The rows' ids and full logits of the last row step (rows r0 .. r0 + n - 1).
std::vector<float> rows_logits(const TpEngine& e, uint32_t r0, uint32_t n) {
  std::vector<float> out(size_t(n) * V);
  e.read_rows_logits_into(out.data(), r0, n);
  return out;
}

// The engine with the split DFlash drafter (the drafter first: the engine borrows it), no MTP head.
struct WithDrafter {
  std::unique_ptr<runtime::dflash::TpDFlashDrafter> drafter;
  std::unique_ptr<TpEngine> e;
  WithDrafter(l0::Context& d0, l0::Context& d1, const std::string& ckpt, const std::string& path, uint32_t max_len,
              std::vector<uint32_t> lens = {}, uint32_t pages = 0) {
    const model::TpCrossing c = runtime::kTpDefaultCrossing;
    std::array<loader::LoadedModel, 2> cards{loader::load_tp(d0, ckpt, {0, c}, max_len, kHead, false),
                                             loader::load_tp(d1, ckpt, {1, c}, max_len, kHead, false)};
    const loader::DraftFormat f =
        loader::DFlashCheckpoint(path).packed() ? loader::DraftFormat::Int4G64 : loader::DraftFormat::Int8;
    std::array<loader::DFlashWeights, 2> halves{loader::load_drafter(d0, path, cards[0], f, 0, true, 2, 80, 0),
                                                loader::load_drafter(d1, path, cards[1], f, 0, true, 2, 80, 1)};
    const uint32_t seqs = std::max<uint32_t>(1, uint32_t(lens.size()));
    drafter = std::make_unique<runtime::dflash::TpDFlashDrafter>(std::array<l0::Context*, 2>{&d0, &d1},
                                                                  std::move(halves), max_len, 7,
                                                                  runtime::CaptureOptions{}, seqs);
    e = std::make_unique<TpEngine>(d0, d1, std::move(cards), max_len, runtime::TpOptions{}, runtime::KvCache::Bf16,
                                   drafter.get(), std::move(lens), pages);
    drafter->attach(*e);
  }
};

// Greedy DFlash rounds at K `k` for `slots` together (one slot: its own lists when `lone`, else its 1-run row steps):
// the drafts, the verify, the accepted prefix and the target's next id per round; each slot's ids appended.
void dflash_rounds(TpEngine& e, const std::vector<uint32_t>& slots, uint32_t rounds, uint32_t k, bool lone,
                   std::vector<std::vector<uint32_t>>& ids) {
  for (uint32_t i = 0; i < rounds; ++i) {
    std::vector<TpEngine::Run> runs;
    std::vector<TpEngine::DraftRun> draft;
    for (uint32_t s : slots) {
      e.select(s);
      const uint32_t kk = std::min(k, e.max_verify_k());
      runs.push_back({s, kk});
      draft.push_back({s, kk, 0.0f, 0});
    }
    if (lone) {
      e.select(slots[0]);
      e.draft_tap(runs[0].k, 0.0f, 0);
      e.verify(runs[0].k);
    } else {
      e.draft_tap_rows(draft);
      e.verify_rows(runs);
    }
    uint32_t r0 = 0;
    for (const TpEngine::Run& r : runs) {
      e.select(r.slot);
      const uint32_t* got = lone ? e.verify_ids() : e.rows_ids() + r0;
      const runtime::Control& c = *e.slot_control(0);
      uint32_t j = 0;
      while (j < r.k && got[j] == c.cur_token[1 + j]) ++j;
      for (uint32_t t = 0; t <= j; ++t) ids[r.slot].push_back(t < j ? c.cur_token[1 + t] : got[j]);
      e.commit(j, got[j]);
      r0 += r.k + 1;
    }
  }
}

int dflash_mode(l0::Context& d0, l0::Context& d1, const std::string& ckpt, const std::string& path,
                const std::vector<uint32_t>& prose, const std::vector<uint32_t>& code) {
  std::vector<std::vector<uint32_t>> ref(2);
  {
    WithDrafter one(d0, d1, ckpt, path, kCap);
    one.e->ingest(prose);
    dflash_rounds(*one.e, {0}, 6, 7, true, ref);
  }
  WithDrafter pool(d0, d1, ckpt, path, kPages * runtime::kKvPage,
                   std::vector<uint32_t>(runtime::SlotDims::kMaxTpDflashSeqs, kCap), kPages);
  TpEngine& e = *pool.e;
  std::vector<std::vector<uint32_t>> got(2);
  e.select(1);
  e.reset();
  e.ingest(prose);
  dflash_rounds(e, {1}, 6, 7, true, got);
  CHECK(got[1] == ref[0]);
  std::printf("D1 ok: slot 1's DFlash session = the one-sequence engine's (%zu ids)\n", got[1].size());
  // D2: each slot alone (its 4-row steps), then both together (8 rows), from the same prompts.
  const auto prepare = [&] {
    for (uint32_t s : {0u, 1u}) {
      e.select(s);
      e.reset();
      e.ingest(s == 0 ? prose : code);
    }
  };
  std::vector<std::vector<uint32_t>> alone(2), together(2);
  for (uint32_t s : {0u, 1u}) {
    prepare();
    dflash_rounds(e, {s}, 4, 3, false, alone);
  }
  prepare();
  dflash_rounds(e, {0, 1}, 4, 3, false, together);
  CHECK(together == alone);
  std::printf("D2 ok: two slots' rounds together = each alone (%zu / %zu ids)\n", together[0].size(),
              together[1].size());
  // D3: a row step whose crossing fails (card 1's list dropped) with a slot's projection deferred: the step throws
  // within its bounds, and reset() recovers every slot.
  {
    prepare();
    e.select(0);
    e.draft_tap(3, 0.0f, 0);
    e.verify(3);
    e.commit(0, e.verify_ids()[0], /*defer_projection=*/true);
    e.drop_next(1);
    bool threw = false;
    try {
      e.verify_rows({{0, 0}, {1, 0}});
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
    for (uint32_t q : {0u, 1u}) {
      e.select(q);
      e.reset();
    }
    std::vector<std::vector<uint32_t>> again(2);
    for (uint32_t q : {0u, 1u}) {
      e.select(q);
      e.ingest(q == 0 ? prose : code);
    }
    dflash_rounds(e, {0, 1}, 4, 3, false, again);
    CHECK(again == alone);
    std::printf("D3 ok: a failed row step with a deferred projection; reset() recovers both slots\n");
  }
  // D4
  {
    const auto prepare4 = [&] {
      for (uint32_t s = 0; s < 4; ++s) {
        e.select(s);
        e.reset();
        e.ingest(s % 2 ? code : prose);
      }
    };
    std::vector<std::vector<uint32_t>> alone4(4), together4(4);
    for (uint32_t s = 0; s < 4; ++s) {
      prepare4();
      dflash_rounds(e, {s}, 3, 7, false, alone4);
    }
    prepare4();
    dflash_rounds(e, {0, 1, 2, 3}, 3, 7, false, together4);
    std::printf("D4: four slots at K 7 together (32 rows) against each alone:");
    for (uint32_t s = 0; s < 4; ++s) {
      CHECK(!together4[s].empty());
      size_t same = 0;
      while (same < std::min(alone4[s].size(), together4[s].size()) && alone4[s][same] == together4[s][same]) ++same;
      std::printf(" slot %u %zu / %zu ids equal before parting;", s, same, together4[s].size());
    }
    std::printf("\n");
  }
  std::printf("tp_slots_test dflash OK\n");
  return 0;
}

// Slot `slot`'s pending id and its K drafts from its own draft lists.
void drafts_of(TpEngine& e, uint32_t slot, uint32_t k) {
  e.select(slot);
  e.draft(k);
}
}  // namespace

// `runs` mode (the header's P-R1..P-R3).
struct RunsRecord {
  uint32_t pos = 0, pending = 0;
  uint64_t state = 0, logits = 0;
  bool operator==(const RunsRecord&) const = default;
};
uint64_t fnv64(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}
RunsRecord runs_record(TpEngine& e, uint32_t slot, bool logits = true) {
  e.select(slot);
  RunsRecord r;
  r.pos = e.pos();
  r.pending = e.pending();
  std::vector<uint8_t> st(e.state_bytes()), kv(e.kv_bytes(r.pos));
  e.save_state(st.data());
  e.save_kv(0, r.pos, kv.data());
  r.state = fnv64(kv.data(), kv.size(), fnv64(st.data(), st.size()));
  if (logits) {
    std::vector<float> row(V);
    e.read_logits_into(row.data(), 1);
    r.logits = fnv64(row.data(), row.size() * 4);
  }
  return r;
}
// One call over (slot, ids) runs, every one ending its prompt; each ending run's head after it.
std::vector<RunsRecord> runs_pass(TpEngine& e, const std::vector<std::pair<uint32_t, const std::vector<uint32_t>*>>& rs,
                                  std::vector<bool> last = {}) {
  if (last.empty()) last.assign(rs.size(), true);
  std::vector<TpEngine::PrefillRunIn> in;
  for (size_t k = 0; k < rs.size(); ++k)
    in.push_back({rs[k].first, rs[k].second->data(), uint32_t(rs[k].second->size()), bool(last[k])});
  e.prefill_runs(in);
  std::vector<RunsRecord> out;
  for (size_t k = 0; k < rs.size(); ++k) {
    if (last[k]) e.prefill_head(rs[k].first);
    out.push_back(runs_record(e, rs[k].first, last[k]));
  }
  return out;
}
// 32 plain greedy steps of the selected slot after its prompt: the ids (the pending one first) and each step's row.
void runs_plain(TpEngine& e, std::vector<uint32_t>& ids, std::vector<greedy_tie::RefStep>& steps, uint32_t VU) {
  ids.push_back(e.pending());
  std::vector<float> row(V);
  for (int i = 0; i < 32; ++i) {
    e.generate(1);
    e.read_logits_into(row.data(), 1);
    steps.push_back(greedy_tie::ref_step(row.data(), VU));
    ids.push_back(e.pending());
  }
}

int runs_mode(l0::Context& d0, l0::Context& d1, const std::string& ckpt, runtime::KvCache kv,
              runtime::PrefillBackend backend, const char* drafter) {
  const std::vector<uint32_t> code = golden::read_ids("tests/golden/prompts/code.ids"),
                              prose = golden::read_ids("tests/golden/prompts/prose.ids"),
                              lng = golden::read_ids("tests/golden/prompts/long32k.ids");
  auto cut = [](const std::vector<uint32_t>& src, size_t from, size_t n) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < n; ++i) out.push_back(src[(from + i) % src.size()]);
    return out;
  };
  std::unique_ptr<WithDrafter> wd;
  std::unique_ptr<TpEngine> own;
  const uint32_t slots = drafter ? runtime::SlotDims::kMaxTpDflashSeqs : kSlots;
  if (drafter)
    wd = std::make_unique<WithDrafter>(d0, d1, ckpt, drafter, kPages * runtime::kKvPage,
                                       std::vector<uint32_t>(slots, kCap), kPages);
  else
    own = std::make_unique<TpEngine>(
        d0, d1,
        std::array<loader::LoadedModel, 2>{
            loader::load_tp(d0, ckpt, {0, runtime::kTpDefaultCrossing}, kPages * runtime::kKvPage, kHead, true),
            loader::load_tp(d1, ckpt, {1, runtime::kTpDefaultCrossing}, kPages * runtime::kKvPage, kHead, true)},
        kPages * runtime::kKvPage, runtime::TpOptions{}, kv, nullptr, std::vector<uint32_t>(slots, kCap), kPages);
  TpEngine& e = drafter ? *wd->e : *own;
  e.set_prefill_backend(backend);
  const uint32_t VU = model::qwen38().vocab_used;
  const std::string tag = std::string("tp_prefill_runs_") + runtime::kv_cache_name(kv) + "_" +
                          runtime::prefill_backend_name(backend) + (drafter ? "_dflash" : "");
  std::printf("runs mode: %u slots, %s KV, %s pass, %s\n", e.slots(), runtime::kv_cache_name(kv),
              runtime::prefill_backend_name(backend), drafter ? "DFlash" : "MTP");
  bool ok = true;
  // P-R1
  {
    const std::vector<uint32_t> p = cut(code, 0, 1200), head = cut(code, 0, 1500), turn = cut(code, 1500, 300);
    e.select(0);
    e.reset();
    e.prefill(p);
    const RunsRecord a = runs_record(e, 0);
    e.select(1);
    e.reset();
    const RunsRecord b = runs_pass(e, {{1, &p}})[0];
    e.select(0);
    e.reset();
    e.prefill(head);
    e.prefill(turn);
    const RunsRecord c = runs_record(e, 0);
    e.select(1);
    e.reset();
    e.prefill(head);
    const RunsRecord d = runs_pass(e, {{1, &turn}})[0];
    std::printf("P-R1 one run of 1,200 ids against prefill(): %s; a 300-id run after 1,500: %s\n",
                a == b ? "bitwise (PASS)" : "DIFFERS - FAIL", c == d ? "bitwise (PASS)" : "DIFFERS - FAIL");
    ok &= a == b && c == d;
  }
  // P-R2: each request alone (one run), then the runs together
  const golden::ForcedJudge fj;
  const std::vector<std::vector<uint32_t>> srcs = {code, prose, lng, cut(lng, 9000, 2000)};
  for (const auto& [n, rows] : {std::pair<uint32_t, uint32_t>{std::min<uint32_t>(4, slots), 700},
                               std::pair<uint32_t, uint32_t>{slots, 256}}) {
    std::vector<std::vector<uint32_t>> ps(n), a(n), b(n);
    std::vector<std::vector<greedy_tie::RefStep>> sa(n), sb(n);
    for (uint32_t q = 0; q < n; ++q) {
      ps[q] = cut(srcs[q % srcs.size()], 37 * q, rows);
      e.select(q);
      e.reset();
      runs_pass(e, {{q, &ps[q]}});
      e.select(q);
      runs_plain(e, a[q], sa[q], VU);
    }
    std::vector<std::pair<uint32_t, const std::vector<uint32_t>*>> rs;
    for (uint32_t q = 0; q < n; ++q) {
      e.select(q);
      e.reset();
      rs.push_back({q, &ps[q]});
    }
    runs_pass(e, rs);
    for (uint32_t q = 0; q < n; ++q) {
      e.select(q);
      runs_plain(e, b[q], sb[q], VU);
      std::vector<uint32_t> ctx = ps[q];
      ctx.push_back(a[q][0]);
      const std::vector<uint32_t> pa(a[q].begin() + 1, a[q].end()), pb(b[q].begin() + 1, b[q].end());
      bool pass = a[q][0] == b[q][0];
      std::string line = "the first ids part - FAIL";
      if (pass) {
        const spec_judge::StreamVerdict v = spec_judge::streams(
            fj, tag + "_" + std::to_string(n) + "x" + std::to_string(rows) + "_" + std::to_string(q), ctx, pa, sa[q],
            pb, uint32_t(V), VU);
        pass = v.pass;
        line = v.line();
      }
      std::printf("P-R2 %u runs of %u, slot %u: %s\n", n, rows, q, line.c_str());
      ok &= pass;
    }
  }
  // P-R3
  {
    const std::vector<uint32_t> p3 = cut(prose, 0, 900), p0 = cut(code, 0, 600), p1 = cut(lng, 0, 600);
    const uint32_t keep = slots - 1;
    e.select(keep);
    e.reset();
    e.prefill(p3);
    const RunsRecord before = runs_record(e, keep, false);
    for (uint32_t q : {0u, 1u}) {
      e.select(q);
      e.reset();
    }
    runs_pass(e, {{0, &p0}, {1, &p1}}, {true, false});
    const bool same = runs_record(e, keep, false) == before;
    std::printf("P-R3 a call of slots 0 and 1: slot %u %s\n", keep, same ? "byte-identical (PASS)" : "MOVED - FAIL");
    ok &= same;
  }
  std::printf("tp_slots_test runs: %s\n", ok ? "PASS" : "FAIL");
  return spec_judge::exit_code(ok, "tp_slots_test runs");
}

int main(int argc, char** argv) {
  const std::string ckpt = argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ";
  const runtime::KvCache kv = runtime::default_kv_cache();
  const runtime::PrefillBackend backend =
      argc > 2 && std::string(argv[2]) == "int8" ? runtime::PrefillBackend::L0Int8 : runtime::PrefillBackend::L0;
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: --parallel tp needs two GPUs\n");
    return 77;
  }
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);
  if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0)) {
    std::printf("SKIP: the cards cannot access each other's memory (zeDeviceCanAccessPeer)\n");
    return 77;
  }
  std::vector<uint32_t> prose = golden::read_ids("tests/golden/prompts/prose.ids");
  std::vector<uint32_t> code = golden::read_ids("tests/golden/prompts/code.ids");
  std::vector<uint32_t> long_ids = golden::read_ids("tests/golden/prompts/long32k.ids");
  long_ids.resize(kLong);
  prose.resize(std::min<size_t>(prose.size(), kPrompt));
  code.resize(std::min<size_t>(code.size(), kPrompt));
  std::printf("tp_slots_test: %s KV, prompts %zu / %zu ids\n", runtime::kv_cache_name(kv), prose.size(), code.size());
  if (argc > 2 && std::string(argv[2]) == "runs") {
    bool int8 = false;
    const char* df = nullptr;
    for (int i = 3; i < argc; ++i) {
      if (std::string(argv[i]) == "int8") int8 = true;
      else if (std::string(argv[i]) == "dflash") df = i + 1 < argc ? argv[i + 1] : "z-lab/Qwen3.8-27B-DFlash2";
    }
    return runs_mode(d0, d1, ckpt, kv, int8 ? runtime::PrefillBackend::L0Int8 : runtime::PrefillBackend::L0, df);
  }
  if (argc > 2 && std::string(argv[2]) == "dflash")
    return dflash_mode(d0, d1, ckpt, argc > 3 ? argv[3] : "z-lab/Qwen3.8-27B-DFlash2", prose, code);

  // L1's reference: today's one-sequence engine.
  Session ref;
  std::vector<uint32_t> ref_pf;   // P1's: the long prompt prefilled, 16 greedy ids
  {
    TpEngine one = make(d0, d1, ckpt, kv, kCap);
    one.set_prefill_backend(backend);
    ref = session(one, prose);
    one.reset();
    one.prefill(long_ids);
    ref_pf = one.generate(16);
  }
  TpEngine e = make(d0, d1, ckpt, kv, kPages * runtime::kKvPage, std::vector<uint32_t>(kSlots, kCap), kPages);
  CHECK_EQ(e.max_rows(), TpEngine::kMaxWideRows);
  e.set_prefill_backend(backend);
  std::printf("pool engine: %u slots, %u pages; the lists captured in %.0f ms\n", e.slots(), e.kv_pool_pages(),
              e.capture_ms());
  for (uint32_t r = 0; r < 2; ++r) std::printf("  %s\n", e.memory_line(r).c_str());
  tables_equal(e, "construction");

  // L1
  e.select(2);
  const Session got = session(e, prose);
  CHECK(got.ids == ref.ids);
  CHECK(std::memcmp(got.last.data(), ref.last.data(), V * sizeof(float)) == 0);
  std::printf("L1 ok: slot 2's session = the one-sequence engine's (%zu ids, the last row bitwise)\n", got.ids.size());
  tables_equal(e, "slot 2's session");

  // L3: slots 0 and 1 from the same state, batched against alone.
  const auto prepare = [&] {
    for (uint32_t s : {0u, 1u}) {
      e.select(s);
      e.reset();
      e.ingest(s == 0 ? prose : code);
      e.generate(4);
    }
    tables_equal(e, "two prompts");
  };
  const auto set_drafts = [&](uint32_t slot, uint32_t d) {   // a fixed draft: the rows' ids, both cards
    e.select(slot);
    e.set_draft_input(0, d);
  };
  std::vector<uint32_t> alone_ids[2];
  std::vector<float> alone_logits[2];
  uint32_t alone_next[2] = {0, 0};
  for (uint32_t s : {0u, 1u}) {
    prepare();
    set_drafts(s, 220);
    e.verify_rows({{s, 1}});
    alone_ids[s].assign(e.rows_ids(), e.rows_ids() + 2);
    alone_logits[s] = rows_logits(e, 0, 2);
    e.select(s);
    e.commit(1, alone_ids[s][1]);
    alone_next[s] = e.generate(2).back();
  }
  prepare();
  set_drafts(0, 220);
  set_drafts(1, 220);
  e.verify_rows({{0, 1}, {1, 1}});
  for (uint32_t s : {0u, 1u}) {
    const std::vector<uint32_t> ids(e.rows_ids() + 2 * s, e.rows_ids() + 2 * s + 2);
    CHECK(ids == alone_ids[s]);
    CHECK(rows_logits(e, 2 * s, 2) == alone_logits[s]);
  }
  for (uint32_t s : {0u, 1u}) {
    e.select(s);
    e.commit(1, alone_ids[s][1]);
    CHECK_EQ(e.generate(2).back(), alone_next[s]);
  }
  std::printf("L3 ok: a 4-row step = each run's 2-row step, ids and logits bitwise; the commits continue alike\n");

  // L2: a shared page and its private copy, a reset.
  {
    e.select(3);
    e.reset();
    CHECK(e.share_page(3, 0, 0));
    tables_equal(e, "share_page");
    e.select(3);
    CHECK(e.take_pages(10));   // a write into the shared page: the slot's own copy
    tables_equal(e, "the private copy");
    e.reset();
    tables_equal(e, "reset");
    std::printf("L2 ok: both cards' page tables equal the host's after every operation\n");
  }

  // L4: the lists' widths in alternation.
  {
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      e.reset();
      e.ingest(s % 2 ? code : prose);
    }
    const auto step = [&](std::vector<TpEngine::Run> runs) {
      for (const TpEngine::Run& r : runs) {
        e.select(r.slot);
        for (uint32_t t = 0; t < r.k; ++t) e.set_draft_input(t, 220 + t);
      }
      e.verify_rows(runs);
      uint32_t r0 = 0;
      for (const TpEngine::Run& r : runs) {
        e.select(r.slot);
        e.commit(0, e.rows_ids()[r0]);
        r0 += r.k + 1;
      }
    };
    step({{0, 1}, {1, 1}, {2, 1}, {3, 1}});   // 8 rows
    step({{1, 2}});                           // 3 rows
    e.select(2);
    e.generate(1);                            // plain
    step({{0, 2}, {3, 1}});                   // 5 rows
    step({{0, 1}, {1, 1}, {2, 1}, {3, 1}});   // 8 rows
    std::printf("L4 ok: 8-, 3-, 1-, 5- and 8-row steps in turn\n");
    for (uint32_t s = 4; s < kSlots; ++s) {
      e.select(s);
      e.reset();
      e.ingest(s % 2 ? code : prose);
    }
    std::vector<TpEngine::Run> all;
    for (uint32_t s = 0; s < kSlots; ++s) all.push_back({s, 3});
    step({{0, 1}, {1, 1}, {2, 1}, {3, 1}});                    // 8 rows
    step(all);                                                 // 32 rows
    step({{1, 2}});                                            // 3 rows
    step({{0, 3}, {1, 3}, {2, 3}, {3, 3}});                    // 16 rows
    e.select(2);
    e.generate(1);                                             // plain (its pending rows flushed first)
    step({{0, 3}, {1, 3}, {2, 3}, {3, 3}, {4, 1}, {5, 1}});    // 20 rows: the 32-row list
    step({{4, 1}, {5, 1}, {6, 1}, {7, 1}});                    // 8 rows
    std::printf("L4 ok: 8-, 32-, 3-, 16-, 1-, 20- and 8-row steps in turn\n");
  }

  // W1 / W2: every slot from its prompt (prefilled) and two greedy ids, then one row step at K 3 from there.
  {
    const auto prepare_all = [&] {
      for (uint32_t s = 0; s < kSlots; ++s) {
        e.select(s);
        e.reset();
        e.prefill(s % 2 ? code : prose);
        e.generate(2);
      }
    };
    const auto runs_of = [](uint32_t n) {
      std::vector<TpEngine::Run> r;
      for (uint32_t s = 0; s < n; ++s) r.push_back({s, 3});
      return r;
    };
    const auto row_step = [&](uint32_t n, std::vector<uint32_t>& ids, std::vector<float>& logits, uint32_t shared) {
      prepare_all();
      for (uint32_t s = 0; s < n; ++s) {
        e.select(s);
        for (uint32_t t = 0; t < 3; ++t) e.set_draft_input(t, 220 + t);
      }
      e.verify_rows(runs_of(n));
      ids.assign(e.rows_ids(), e.rows_ids() + 4 * shared);
      logits = rows_logits(e, 0, 4 * shared);
    };
    std::vector<uint32_t> ids_a, ids_b;
    std::vector<float> lg_a, lg_b;
    row_step(3, ids_a, lg_a, 3);
    row_step(4, ids_b, lg_b, 3);
    CHECK(ids_a == ids_b);
    CHECK(lg_a == lg_b);
    row_step(6, ids_a, lg_a, 6);
    row_step(8, ids_b, lg_b, 6);
    CHECK(ids_a == ids_b);
    CHECK(lg_a == lg_b);
    std::printf("W1 ok: 12 rows (16) = 16 rows' and 24 rows (32) = 32 rows' shared rows, ids and logits bitwise\n");
    // W2: the 32-row step above (ids_b: slots 0..5) against each slot's own 4-row step from the same state.
    uint32_t agree = 0;
    std::vector<uint32_t> wide(e.rows_ids(), e.rows_ids() + 4 * kSlots);
    for (uint32_t s = 0; s < kSlots; ++s) {
      e.select(s);
      e.commit(3, wide[4 * s + 3]);
      CHECK_EQ(e.generate(2).size(), 2u);   // a lone step over the flushed pending rows
    }
    for (uint32_t s = 0; s < kSlots; ++s) {
      prepare_all();
      e.select(s);
      for (uint32_t t = 0; t < 3; ++t) e.set_draft_input(t, 220 + t);
      e.verify_rows({{s, 3}});
      for (uint32_t j = 0; j < 4; ++j) agree += e.rows_ids()[j] == wide[4 * s + j];
    }
    std::printf("W2: the 32-row step's ids equal the slots' own 4-row steps' at %u of %u rows\n", agree, 4 * kSlots);
  }

  // L5: draft_rows against each slot's own drafts.
  {
    std::vector<uint32_t> own[3];
    for (uint32_t s = 0; s < 3; ++s) {
      drafts_of(e, s, 3 - s);
      own[s] = e.draft_ids();
    }
    e.draft_rows({{0, 3}, {1, 2}, {2, 1}});
    for (uint32_t s = 0; s < 3; ++s) {
      e.select(s);
      std::printf("L5 slot %u: own drafts", s);
      for (uint32_t d : own[s]) std::printf(" %u", d);
      std::printf(" | batched");
      for (uint32_t d : e.draft_ids()) std::printf(" %u", d);
      std::printf("%s\n", e.draft_ids() == own[s] ? "" : "  (a near-tie)");
      CHECK_EQ(e.draft_ids().size(), own[s].size());
    }
  }
  // P1
  for (uint32_t s : {1u, 0u}) {
    e.select(s);
    e.reset();
    e.prefill(long_ids);
    CHECK(e.generate(16) == ref_pf);
  }
  tables_equal(e, "the prompt passes");
  std::printf("P1 ok: a %zu-id prompt prefilled into slots 1 and 0 decodes as the one-sequence engine (%s)\n",
              long_ids.size(), runtime::prefill_backend_name(backend));
  // S1
  {
    const std::vector<uint32_t> head(long_ids.begin(), long_ids.end() - 1), last{long_ids.back()};
    const uint32_t at = uint32_t(head.size());
    for (uint32_t q = 0; q < e.slots(); ++q) {   // the earlier cases' pages back to the pool
      e.select(q);
      e.reset();
    }
    e.select(2);
    e.reset();
    e.prefill(head);
    std::vector<uint8_t> state(e.state_bytes()), kvb(e.kv_bytes(at));
    e.save_state(state.data());
    e.save_kv(0, at, kvb.data());
    e.prefill(last);
    const std::vector<uint32_t> want = e.generate(16);
    e.select(0);
    e.reset();
    e.load_kv(0, at, kvb.data());
    e.load_state(state.data(), at);
    e.prefill(last);
    CHECK(e.generate(16) == want);
    tables_equal(e, "the restore");
    std::printf("S1 ok: slot 2's snapshot at %u restored into slot 0 decodes slot 2's ids\n", at);
  }
  std::printf("tp_slots_test OK\n");
  return 0;
}
