// Inkling 2 Mini's --max-num-seqs plans (host, the checkpoint's headers; no device): every prompt pass (l0, l0-int8)
// x KV form (bf16, int8; l0-int8 runs on int8) x mode (one card N 1..4, replica N 2..8, tp N 1..8, pp N 1) x drafter
// (DFlash 2, off; DSpark at N = 1) x --max-len auto / 1,048,576, on two 32 GB cards:
//   inkling2_pool_plan_test <snapshot> <DFlash 2 drafter folder>
// --max-len auto starts in every combination; 1,048,576 starts under tp and pp with the int8 cache and is refused
// elsewhere with its reason; a pool's every request reaches its cap and the pool fits with the reserve while one more
// page does not; N above a mode's limit, DSpark beside N > 1 and the DFlash 2 drafter beside tp N > 4 are refused.
// Prints the pools (the docs' table).
#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>

#include "check.h"
#include "cli/inkling2_decode.h"
#include "runtime/inkling2/inkling2_tp_split.h"

namespace {
namespace ri = runtime::inkling2;
using D = model::Inkling2Desc;
constexpr size_t kCapacity = 32'000'000'000ull;
constexpr size_t kReserve = size_t(runtime::kDefaultReserveGb * 1e9);
constexpr uint32_t kChunk = ri::kPrefillRows, kMillion = D::trained_max_len;

std::string refusal(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

// A pool (one card's, each card's under replica, or both tp cards'): fits, one more page does not unless the pool
// already holds `seqs` requests at the cap (the limit `top`).
void check_pool(const loader::Inkling2Checkpoint& c, const runtime::PoolShape& s, bool draft, bool kv8, bool int8_pass,
                bool tp, uint32_t top = kMillion) {
  CHECK(s.pages > 0 && s.cap > 0 && s.cap <= s.positions() && s.cap % runtime::kMaxLenQuantum == 0);
  for (uint32_t r = 0; r < (tp ? 2u : 1u); ++r) {
    const auto& w = tp ? ri::tp_weights(c.desc(), c.layout(), r).layout : c.layout();
    const ri::Tp part = tp ? ri::Tp{r, 2} : ri::Tp{};
    CHECK(ri::pool_sizes(c.desc(), w, s, draft, kChunk, kv8, int8_pass, part).memory().total() <= kCapacity - kReserve);
  }
  bool more_fits = true;
  for (uint32_t r = 0; r < (tp ? 2u : 1u); ++r) {
    const auto& w = tp ? ri::tp_weights(c.desc(), c.layout(), r).layout : c.layout();
    const ri::Tp part = tp ? ri::Tp{r, 2} : ri::Tp{};
    runtime::PoolShape more = s;
    ++more.pages;
    more.cap = std::min<uint32_t>(more.pages * runtime::kKvPage, top);
    more_fits = more_fits &&
                ri::pool_sizes(c.desc(), w, more, draft, kChunk, kv8, int8_pass, part).memory().total() <=
                    kCapacity - kReserve;
  }
  CHECK(!more_fits || s.pages == s.seqs * runtime::kv_pages(top));
}
}  // namespace

int main(int argc, char** argv) {
  CHECK_EQ(argc, 3);
  const loader::Inkling2Checkpoint dspark(argv[1]);
  const loader::Inkling2Checkpoint dflash(argv[1], argv[2]);
  const cli::MaxLenArg automatic{true, 0}, million{false, kMillion};
  uint32_t combos = 0;
  // the pools the docs quote: [kv8][seqs] one card, [kv8][seqs] tp (l0, DFlash 2)
  uint32_t one[2][ri::kMaxSeqs + 1] = {}, two[2][ri::kMaxTpSeqs + 1] = {};
  for (const bool int8_pass : {false, true})
    for (const bool kv8 : {false, true}) {
      if (int8_pass && !kv8) continue;
      for (const int drafter : {0, 1, 2}) {   // off, DFlash 2, DSpark (N = 1)
        const loader::Inkling2Checkpoint& c = drafter == 2 ? dspark : dflash;
        const bool draft = drafter != 0;
        const auto& w = c.layout();
        const auto& cd = c.desc();
        const char* form = kv8 ? "int8" : "bf16";
        const char* pass = int8_pass ? "l0-int8" : "l0";
        const char* who = drafter == 0 ? "off" : drafter == 1 ? "DFlash 2" : "DSpark";
        uint32_t tp_cap[ri::kMaxTpSeqs + 1] = {};   // the auto pools' caps, which the 1,048,576 run reads
        for (const bool full : {false, true}) {
          const cli::MaxLenArg length = full ? million : automatic;
          // one card, N 1..4 (N = 1: today's planner)
          for (uint32_t n = 1; n <= ri::kMaxSeqs; ++n) {
            if (drafter == 2 && n > 1) continue;
            ++combos;
            const auto run = [&] {
              if (n == 1) {
                const uint32_t len = cli::inkling2::served_max_len(cd, w, kCapacity, kReserve, length, draft, kChunk,
                                                                   kv8, int8_pass);
                if (!full) std::printf("one card N 1, %s %s, drafter %s: %u positions\n", pass, form, who, len);
                return;
              }
              const auto s = cli::inkling2::served_pool(cd, w, kCapacity, kReserve, length, n, draft, kChunk, kv8,
                                                        int8_pass);
              check_pool(c, s, draft, kv8, int8_pass, false);
              CHECK(!full || s.cap == kMillion);
              if (!full) {
                std::printf("one card N %u, %s %s, drafter %s: %u pages (%llu positions), one request up to %u\n", n,
                            pass, form, who, s.pages, (unsigned long long)s.positions(), s.cap);
                if (!int8_pass && drafter == 1) one[kv8][n] = s.pages;
              }
            };
            const std::string why = refusal(run);
            CHECK(full ? !why.empty() : why.empty());   // one card never holds 1,048,576
            if (full) {
              if (n > 1) CHECK(why.find(kv8 ? "--parallel tp --kv-cache int8" : "--kv-cache int8") != std::string::npos);
              if (n == 2 && !int8_pass && drafter == 1) std::printf("one card N 2 refusal (%s): %s\n", form, why.c_str());
            }
          }
          // replica N 2..8: N = 2 one request a card (today's engines), else card 0 the odd request's pool
          for (uint32_t n = 2; n <= 2 * ri::kMaxSeqs; ++n) {
            if (drafter == 2 && n > 2) continue;
            ++combos;
            const uint32_t card0 = (n + 1) / 2, card1 = n / 2;
            const std::string why = refusal([&] {
              for (const uint32_t k : {card0, card1}) {
                if (k == 1)
                  (void)cli::inkling2::served_max_len(cd, w, kCapacity, kReserve, length, draft, kChunk, kv8, int8_pass);
                else
                  check_pool(c, cli::inkling2::served_pool(cd, w, kCapacity, kReserve, length, k, draft, kChunk, kv8,
                                                           int8_pass),
                             draft, kv8, int8_pass, false);
              }
            });
            CHECK(full ? !why.empty() : why.empty());
          }
          // tp N 1..8
          for (uint32_t n = 1; n <= ri::kMaxTpSeqs; ++n) {
            if (drafter == 2 && n > 1) continue;
            ++combos;
            const std::string why = refusal([&] {
              if (n == 1) {
                const uint32_t fits =
                    ri::tp_max_len_that_fits(cd, w, kCapacity, kReserve, draft, kChunk, kv8, int8_pass);
                if (fits == 0 || (full && fits < kMillion)) throw std::runtime_error("tp N 1 does not fit");
                if (!full) std::printf("tp N 1, %s %s, drafter %s: %u positions\n", pass, form, who, fits);
                return;
              }
              const auto s = cli::inkling2::served_tp_pool(cd, w, kCapacity, kReserve, length, n, draft, kChunk, kv8,
                                                           int8_pass);
              check_pool(c, s, draft, kv8, int8_pass, true);
              if (!full) {
                std::printf("tp N %u, %s %s, drafter %s: %u pages (%llu positions), one request up to %u\n", n, pass,
                            form, who, s.pages, (unsigned long long)s.positions(), s.cap);
                if (!int8_pass && drafter == 1) two[kv8][n] = s.pages;
              }
            });
            // 1,048,576 on tp needs the int8 cache; beside the int8 prompt pass's s4 experts (3.6 GB a card) it holds
            // while the pool's every request still reaches it at auto
            if (!full) {
              CHECK(why.empty());
              if (n > 1) tp_cap[n] = cli::inkling2::served_tp_pool(cd, w, kCapacity, kReserve, length, n, draft,
                                                                   kChunk, kv8, int8_pass).cap;
            } else if (!kv8) {
              CHECK(!why.empty() && (n == 1 || why.find("--kv-cache int8") != std::string::npos));
            } else if (n == 1) {   // today's planner, unchanged
              std::printf("tp N 1, %s int8, drafter %s, --max-len 1048576: %s\n", pass, who, why.empty() ? "starts" : why.c_str());
            } else if (!int8_pass) {
              CHECK(why.empty());
            } else {
              CHECK(why.empty() == (tp_cap[n] == kMillion));
              if (!why.empty()) std::printf("tp N %u, l0-int8, drafter %s, --max-len 1048576: %s\n", n, who, why.c_str());
            }
          }
          // pp N 1
          ++combos;
          const uint32_t pp = ri::pp_max_len_that_fits(cd, w, kCapacity, kReserve, draft, 2048, kv8, int8_pass);
          CHECK(pp > 0);
          // pp's one request (today's planner): 1,048,576 with the int8 cache; beside the int8 pass's s4 experts (6.5 /
          // 5.1 GB) without the drafter only
          CHECK(!full || !kv8 || int8_pass || pp >= kMillion);
          if (!full) std::printf("pp N 1, %s %s, drafter %s: %u positions\n", pass, form, who, pp);
        }
      }
    }
  // N above the modes' limits, pp above 1 and DSpark beside N > 1 are refused before the device
  CHECK(!refusal([] { cli::inkling2::check_seqs("1", 5, "auto"); }).empty());
  CHECK(refusal([] { cli::inkling2::check_seqs("1", 4, "auto"); }).empty());
  CHECK(!refusal([] { cli::inkling2::check_seqs("replica", 9, "auto"); }).empty());
  CHECK(refusal([] { cli::inkling2::check_seqs("replica", 8, "dflash"); }).empty());
  CHECK(!refusal([] { cli::inkling2::check_seqs("tp", 9, "auto"); }).empty());
  CHECK(refusal([] { cli::inkling2::check_seqs("tp", 8, "off"); }).empty());
  // the DFlash 2 drafter's commit under tp holds four requests' tables
  CHECK(!refusal([] { cli::inkling2::check_seqs("tp", 5, "dflash"); }).empty());
  CHECK(refusal([] { cli::inkling2::check_seqs("tp", 4, "dflash"); }).empty());
  CHECK(refusal([] { cli::inkling2::check_seqs("tp", 8, "auto"); }).empty());   // auto: the drafter off above four
  CHECK(!refusal([] { cli::inkling2::check_seqs("pp", 2, "auto"); }).empty());
  CHECK(refusal([] { cli::inkling2::check_seqs("pp", 1, "mtp"); }).empty());
  CHECK(!refusal([] { cli::inkling2::check_seqs("tp", 2, "mtp"); }).empty());
  std::printf("one card N 4: %u pages bf16 / %u int8; tp N 4: %u / %u (l0, DFlash 2)\n", one[0][4], one[1][4], two[0][4],
              two[1][4]);
  std::printf("inkling2_pool_plan_test OK (%u combinations)\n", combos);
  return 0;
}
