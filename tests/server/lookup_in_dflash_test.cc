// server::LookupInDFlash - the ENTER / STAY / EXIT transitions on scripted acceptances,
// the window filter (a match whose source is inside the drafter's window never enters), the full-depth K and its caps
// (max_k, the engine's cap, a boundary); wide runs (HOT) and confirmed candidates; earned
// width; the head's round as the price of a lookup verify (lookup inside MTP). Host only.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "check.h"
#include "server/lookup_in_dflash.h"
#include "server/prompt_lookup.h"

namespace {

using server::LookupInDFlash;
using server::LookupInDFlashOptions;
using server::PromptLookup;

// `far` fresh ids, then a gap of `gap` other fresh ids, then the first `copied` ids of `far` again: the context's
// tail matches the far span with length `copied` (source at 0 .. copied - 1, continuation at `copied`).
PromptLookup context(uint32_t far, uint32_t gap, uint32_t copied) {
  PromptLookup m;
  for (uint32_t i = 0; i < far; ++i) m.append(1000 + i);
  for (uint32_t i = 0; i < gap; ++i) m.append(100000 + i);
  for (uint32_t i = 0; i < copied; ++i) m.append(1000 + i);
  return m;
}

LookupInDFlashOptions opts(uint32_t window, uint32_t max_k) {
  LookupInDFlashOptions o;
  o.window = window;
  o.max_k = max_k;
  return o;
}

void enter_needs_eight_beyond_the_window() {
  // 8 copied ids, the source 64 + 8 back: beyond a window of 16 - enters, K 7 drafts = the far span's continuation.
  {
    LookupInDFlash p(opts(16, 7));
    const PromptLookup m = context(64, 64, 8);
    const std::vector<uint32_t> d = p.propose(m);
    CHECK_EQ(d.size(), size_t(7));
    for (uint32_t i = 0; i < 7; ++i) CHECK_EQ(d[i], 1008 + i);
    CHECK(p.in_lookup());
    CHECK_EQ(p.enters, uint64_t(1));
  }
  // 7 copied ids: below ENTER's 8.
  {
    LookupInDFlash p(opts(16, 7));
    CHECK(p.propose(context(64, 64, 7)).empty());
    CHECK(!p.in_lookup());
  }
  // The source inside the window: the far span starts at 0, the context is 64 + 4 + 8 = 76 long, a window of 2048
  // covers it all - DFlash sees the text itself, no lookup.
  {
    LookupInDFlash p(opts(2048, 7));
    CHECK(p.propose(context(64, 4, 8)).empty());
    CHECK(!p.in_lookup());
  }
  // The boundary of the window: the continuation's source is position 8 (e = 7); the pending id is the last one, at
  // pos = size() - 1. It enters iff 8 < pos - window.
  for (uint32_t gap : {0u, 1u, 2u, 40u}) {
    const PromptLookup m = context(64, gap, 8);
    const uint32_t window = uint32_t(m.size()) - 1 - 9;   // pos - window = 9: 8 < 9 enters
    LookupInDFlash in(opts(window, 7)), out(opts(window + 1, 7));
    CHECK(!in.propose(m).empty());
    CHECK(out.propose(m).empty());
  }
  std::printf("ENTER: >= 8 ids, the source beyond the window (boundary exact)\n");
}

void stay_and_exit() {
  LookupInDFlash p(opts(16, 7));
  const PromptLookup m = context(200, 64, 8);
  CHECK(!p.propose(m).empty());
  p.observe(7, 7);
  CHECK(p.in_lookup());
  p.observe(7, 3);   // >= 3 stays
  CHECK(p.in_lookup());
  p.observe(2, 2);   // fewer than 3 verified, all kept: stays
  CHECK(p.in_lookup());
  p.observe(7, 2);   // below 3: exit
  CHECK(!p.in_lookup());
  CHECK_EQ(p.exits, uint64_t(1));
  // Re-entry on the next proposal when the match still holds.
  CHECK(!p.propose(m).empty());
  CHECK_EQ(p.enters, uint64_t(2));
  p.observe(1, 0);   // the only draft rejected: exit
  CHECK(!p.in_lookup());
  // In lookup but the match is gone (the context diverged): exit at the proposal, no drafts.
  LookupInDFlash q(opts(16, 7));
  PromptLookup mm = context(200, 64, 8);
  CHECK(!q.propose(mm).empty());
  q.observe(7, 7);
  mm.append(424242);   // a fresh id: no match at all
  CHECK(q.propose(mm).empty());
  CHECK(!q.in_lookup());
  CHECK_EQ(q.exits, uint64_t(1));
  CHECK_EQ(q.iterations, uint64_t(1));
  CHECK_EQ(q.drafted, uint64_t(7));
  CHECK_EQ(q.accepted, uint64_t(7));
  // STAY's match bar is 3, ENTER's 8: a 4-id far match continues a hot lookup but does not start one.
  {
    LookupInDFlash hot(opts(16, 7)), cold(opts(16, 7));
    CHECK(!hot.propose(context(200, 64, 8)).empty());
    hot.observe(7, 7);
    const PromptLookup four = context(200, 64, 4);
    CHECK_EQ(hot.propose(four).size(), size_t(7));
    CHECK(hot.in_lookup());
    CHECK(cold.propose(four).empty());
    hot.observe(7, 1);   // exit
    CHECK(hot.propose(four).empty());   // re-entry needs 8 again
    CHECK(!hot.in_lookup());
    const PromptLookup two = context(200, 64, 2);
    LookupInDFlash hot2(opts(16, 7));
    CHECK(!hot2.propose(context(200, 64, 8)).empty());
    hot2.observe(7, 7);
    CHECK(hot2.propose(two).empty());   // below STAY's 3: exit
    CHECK(!hot2.in_lookup());
  }
  std::printf("STAY >= 3 kept (or every draft of fewer) and a match >= 3, EXIT otherwise; re-entry needs 8\n");
}

void k_caps() {
  // max_k 3, then the engine's cap 2, then a boundary 4 ids after the source.
  {
    LookupInDFlash p(opts(16, 3));
    CHECK_EQ(p.propose(context(200, 64, 8)).size(), size_t(3));
  }
  {
    LookupInDFlash p(opts(16, 7));
    CHECK_EQ(p.propose(context(200, 64, 8), 2).size(), size_t(2));
  }
  {
    LookupInDFlash p(opts(16, 7));
    PromptLookup m;
    for (uint32_t i = 0; i < 12; ++i) m.append(1000 + i);
    m.boundary();
    for (uint32_t i = 0; i < 64; ++i) m.append(100000 + i);
    for (uint32_t i = 0; i < 8; ++i) m.append(1000 + i);
    const std::vector<uint32_t> d = p.propose(m);
    CHECK_EQ(d.size(), size_t(4));   // 1008..1011, then the boundary
    CHECK_EQ(d[3], 1011u);
  }
  // A short context (size() <= window): nothing is beyond the window.
  {
    LookupInDFlash p(opts(2048, 7));
    CHECK(p.propose(context(8, 0, 8)).empty());
  }
  std::printf("K: max_k, the engine's cap, a boundary; a context inside the window never enters\n");
}

// no window (lookup inside MTP), max_k 3, wide_k 15.
void wide_runs() {
  LookupInDFlashOptions o = opts(0, 3);
  o.wide_k = 15;
  {
    LookupInDFlash p(o);
    const PromptLookup m = context(200, 64, 8);
    CHECK_EQ(p.propose(m).size(), size_t(3));   // enters at max_k
    p.observe(3, 3);                            // every draft kept: hot
    const std::vector<uint32_t> d = p.propose(m);
    CHECK_EQ(d.size(), size_t(15));             // a long source: wide
    CHECK_EQ(d[14], 1008u + 14);
    p.observe(15, 9);                           // >= 8 kept: stays hot
    CHECK_EQ(p.propose(m).size(), size_t(15));
    p.observe(15, 5);                           // < 8 kept: lookup, not hot
    CHECK_EQ(p.propose(m).size(), size_t(3));
    p.observe(3, 2);                            // < 3 kept: exit
    CHECK(!p.in_lookup());
    CHECK_EQ(p.wide, uint64_t(2));
  }
  {
    // Hot, but the source has fewer than 8 ids before a boundary: the usual max_k.
    LookupInDFlash p(o);
    PromptLookup m;
    for (uint32_t i = 0; i < 14; ++i) m.append(1000 + i);
    m.boundary();
    for (uint32_t i = 0; i < 64; ++i) m.append(100000 + i);
    for (uint32_t i = 0; i < 8; ++i) m.append(1000 + i);
    CHECK_EQ(p.propose(m).size(), size_t(3));
    p.observe(3, 3);
    CHECK_EQ(p.propose(m).size(), size_t(3));   // 6 ids left: not wide
  }
  {
    // Without wide_k the policy is the old one: max_k after every full keep.
    LookupInDFlash p(opts(0, 3));
    const PromptLookup m = context(200, 64, 8);
    CHECK_EQ(p.propose(m).size(), size_t(3));
    p.observe(3, 3);
    CHECK_EQ(p.propose(m).size(), size_t(3));
    CHECK(p.candidate(context(200, 64, 2)).empty());
  }
  {
    // A candidate: a match of 2 (below ENTER) with >= 8 ids to copy; confirmed enters hot.
    LookupInDFlash p(o);
    const PromptLookup m = context(200, 64, 2);
    CHECK(p.propose(m).empty());
    const std::vector<uint32_t> c = p.candidate(m);
    CHECK_EQ(c.size(), size_t(15));
    CHECK_EQ(c[0], 1002u);
    p.confirmed();
    CHECK(p.in_lookup());
    p.observe(15, 15);
    CHECK_EQ(p.confirms, uint64_t(1));
    CHECK(p.candidate(m).empty());   // in lookup: no candidate
  }
  std::printf("wide: hot after a full keep, wide while >= 8 kept and the source holds >= 8; confirmed enters hot\n");
}

// deep_k 31 beside wide_k 15 - a run earns its width.
void deep_runs() {
  LookupInDFlashOptions o = opts(0, 3);
  o.wide_k = 15;
  o.deep_k = 31;
  LookupInDFlash p(o);
  const PromptLookup m = context(200, 64, 8);
  CHECK_EQ(p.propose(m).size(), size_t(3));
  p.observe(3, 3);                             // hot
  CHECK_EQ(p.propose(m).size(), size_t(15));   // the first wide verify: wide_k
  p.observe(15, 15);                           // kept whole: the next asks for deep_k
  const std::vector<uint32_t> d = p.propose(m);
  CHECK_EQ(d.size(), size_t(31));
  CHECK_EQ(d[30], 1008u + 30);
  p.observe(31, 20);                           // a partial keep (>= 8: still hot) drops back to wide_k
  CHECK_EQ(p.propose(m).size(), size_t(15));
  p.observe(15, 15);
  CHECK_EQ(p.propose(m).size(), size_t(31));
  p.observe(31, 31);                           // whole again: stays deep
  CHECK_EQ(p.propose(m).size(), size_t(31));
  p.observe(31, 2);                            // exit: the next run starts again at wide_k
  CHECK(!p.in_lookup());
  CHECK_EQ(p.propose(m).size(), size_t(3));
  p.observe(3, 3);
  CHECK_EQ(p.propose(m).size(), size_t(15));
  CHECK_EQ(p.deep, uint64_t(3));
  std::printf("deep: a wide verify kept whole earns 31 drafts, a partial keep or an exit goes back to 15\n");
}

// deep_k 63 - a 15-draft verify kept whole asks for 63 next; a keep of at least half drops a width, less
// goes back to 15; two wide misses in a row keep the request at 15 until reset().
void deep64_runs() {
  LookupInDFlashOptions o = opts(0, 3);
  o.wide_k = 15;
  o.deep_k = 63;
  LookupInDFlash p(o);
  const PromptLookup m = context(400, 64, 8);
  const auto hot = [&] {
    CHECK_EQ(p.propose(m).size(), size_t(3));
    p.observe(3, 3);
  };
  hot();
  CHECK_EQ(p.propose(m).size(), size_t(15));
  p.observe(15, 15);
  CHECK_EQ(p.propose(m).size(), size_t(63));
  p.observe(63, 63);
  CHECK_EQ(p.propose(m).size(), size_t(63));   // stays at the top
  p.observe(63, 40);                           // at least half: down a width
  CHECK_EQ(p.propose(m).size(), size_t(31));
  p.observe(31, 31);                           // whole: the miss count starts again
  CHECK_EQ(p.propose(m).size(), size_t(63));
  p.observe(63, 20);                           // under half (>= 8: still hot): back to 15
  CHECK_EQ(p.propose(m).size(), size_t(15));
  p.observe(15, 10);                           // the second wide miss in a row: the request stays at 15
  CHECK_EQ(p.narrowed, uint64_t(1));
  CHECK_EQ(p.propose(m).size(), size_t(15));
  p.observe(15, 15);
  CHECK_EQ(p.propose(m).size(), size_t(15));   // kept whole, still 15
  p.observe(15, 15);
  p.reset();                                   // the next request earns again
  hot();
  CHECK_EQ(p.propose(m).size(), size_t(15));
  p.observe(15, 15);
  CHECK_EQ(p.propose(m).size(), size_t(63));
  std::printf("deep64: 15 -> 63 on a whole keep, down a width at >= half, two wide misses keep the request at 15\n");
}

// lookup inside MTP priced against the head's round: a narrow verify 1.2 plain steps, the 16-row one 4.2.
void head_round() {
  LookupInDFlashOptions o = opts(0, 3);
  o.wide_k = 15;
  server::HeadRound head;
  head.k = 3;
  head.cost = 1.6;
  head.verify = [](uint32_t rows) { return rows <= 4 ? 1.2 : 4.2; };
  const PromptLookup m = context(200, 64, 8);
  {
    // a copy: lookup's prior is near-certain - narrow first, then wide once hot
    LookupInDFlash p(o);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(3));
    p.observe(3, 3);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(15));
    p.observe(15, 15);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(15));
    CHECK_EQ(p.yielded, uint64_t(0));
  }
  {
    // a head that keeps every draft in a cheap round: no lookup verify can beat it
    LookupInDFlash p(o);
    for (int i = 0; i < 30; ++i) p.observe_head(3, 3);
    server::HeadRound cheap = head;
    cheap.cost = 1.0;
    CHECK(p.propose(m, 0, &cheap).empty());
    CHECK(!p.in_lookup());
    CHECK_EQ(p.yielded, uint64_t(1));
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(3));   // at 1.6 plain steps the narrow verify wins
    // lookup's misses lower its acceptance until the head's round wins ...
    p.observe(3, 0);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(3));
    p.observe(3, 0);
    CHECK(p.propose(m, 0, &head).empty());
    CHECK_EQ(p.yielded, uint64_t(2));
    // ... and fade back toward the prior while the head runs
    for (int i = 0; i < 60; ++i) p.observe_head(3, 3);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(3));
    // without a measured cost the gate is off
    LookupInDFlash q(o);
    for (int i = 0; i < 30; ++i) q.observe_head(3, 3);
    server::HeadRound unpriced = cheap;
    unpriced.cost = 0;
    CHECK_EQ(q.propose(m, 0, &unpriced).size(), size_t(3));
  }
  {
    // hot, but kept short wide runs make the 16-row verify the worse one: narrow
    LookupInDFlashOptions ow = o;
    ow.wide_keep = 4;
    LookupInDFlash p(ow);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(3));
    p.observe(3, 3);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(15));
    p.observe(15, 5);   // >= wide_keep: still hot
    p.observe_head(0, 0);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(3));
  }
  std::printf("head round: lookup verifies only where they expect more ids a plain step than the head's round\n");
}

}  // namespace

int main() {
  enter_needs_eight_beyond_the_window();
  stay_and_exit();
  k_caps();
  wide_runs();
  deep_runs();
  deep64_runs();
  head_round();
  std::printf("lookup_in_dflash_test: ok\n");
  return 0;
}
