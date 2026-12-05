// The --parallel tp pool planner (runtime::tp_plan_pool / tp_pool_that_fits): several requests on one KV page pool
// split over both cards. Host arithmetic only.
//
// Every combination the CLI can ask - --prefill-backend l0 / l0-int8 x --kv-cache bf16 / int8 x MTP / DFlash / no
// proposer x N 1..8 x --max-len auto (the trained 262144) / explicit 32768 - on two 32.5 GB cards holding a card's
// weights (10.56 GB) and the serve reserve:
//   N = 1      today's tp plan: tp_plan_pool refuses one sequence (tp_card_plan / tp_max_len_that_fits plan it);
//              b70-serve plans its prefill at 4096 rows a card: --max-len auto sized at 4096 fits both cards, and the
//              limit asked explicitly (where 2048-row chunks reach it) plans at tp_chunk_cap_that_fits' cap and fits;
//   N >= 2     a pool that fits both cards (each card's plan + the reserve), one request reaching at least
//              min(4096, the limit), the cap on the quantum grid and at most the limit, and the pool maximal (a page
//              more does not fit, or N requests at the cap could not use it);
//   DFlash     N above 4 refused by name (--spec mtp);
//   a proposer the 16- and 32-row lists' terms (tp_wide_rows_bytes) in the sequences' state;
// and the pool beats replica's: at N = 4 (MTP, bf16 KV, l0, auto) the tp pool holds more positions than two one-card
// pools of the same request count would at the cards' whole KV share (each card holds half of every position).
#include <array>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "check.h"
#include "common/json.h"
#include "model/dflash.h"
#include "model/model_desc.h"
#include "model/qwen35.h"
#include "runtime/buffer_sizes.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/memory_plan.h"
#include "runtime/prefill_backend.h"
#include "runtime/tp_plan.h"

namespace {
constexpr std::array<size_t, 2> kWeights{size_t(10.56e9), size_t(10.56e9)}, kDevice{size_t(32.53e9), size_t(32.53e9)};
constexpr size_t kReserve = size_t(1.5e9);
}  // namespace

int main(int argc, char** argv) {
  const model::ModelDesc& card = model::tp_card_desc(model::qwen38(), model::TpCrossing::Folded);
  const model::TpCrossing c = model::TpCrossing::Folded;
  model::DFlashDesc dd;
  {
    const std::string path = argc > 1 ? argv[1] : "tests/model/dflash/qwen38_dflash2_config.json";
    std::ifstream f(path);
    std::stringstream text;
    text << f.rdbuf();
    dd = model::dflash_tp_card_desc(model::dflash_desc_from_config(common::json::parse(text.str())));
  }
  const runtime::DrafterPlan dflash =
      runtime::dflash::drafter_plan(dd, card.hidden, card.lm_int8.shape.N, loader::DraftFormat::Int8, true);
  int combos = 0;
  for (const runtime::PrefillBackend backend : {runtime::PrefillBackend::L0, runtime::PrefillBackend::L0Int8})
    for (const runtime::KvCache kv : {runtime::KvCache::Bf16, runtime::KvCache::Int8})
      for (const int proposer : {0, 1, 2})   // none, MTP, DFlash
        for (const uint32_t limit : {262144u, 32768u})
          for (uint32_t n = 1; n <= runtime::SlotDims::kMaxTpSeqs; ++n) {
            const bool mtp = proposer == 1;
            const runtime::DrafterPlan drafter = proposer == 2 ? dflash : runtime::DrafterPlan{};
            runtime::PrefillPath path;
            path.backend = backend;
            ++combos;
            if (n == 1) {   // one sequence: today's plan, the pool planner refuses it
              bool refused = false;
              try {
                runtime::tp_plan_pool(card, c, {1, 16, 32768}, kWeights[0], kv, path, mtp, drafter);
              } catch (const std::invalid_argument&) {
                refused = true;
              }
              CHECK(refused);
              const uint32_t L2 =
                  runtime::tp_max_len_that_fits(card, c, kWeights, kDevice, kReserve, limit, kv, path, mtp, drafter);
              CHECK(L2 >= std::min(runtime::kMinAutoMaxLen, limit));
              runtime::PrefillPath wide = path;
              wide.chunk_cap = runtime::PrefillScratchDims::kCMax;
              const uint32_t L4 =
                  runtime::tp_max_len_that_fits(card, c, kWeights, kDevice, kReserve, limit, kv, wide, mtp, drafter);
              CHECK(L4 >= std::min(runtime::kMinAutoMaxLen, limit) && L4 <= L2);
              for (uint32_t r = 0; r < 2; ++r)
                CHECK(runtime::tp_card_plan(card, c, L4, kWeights[r], kv, wide, mtp, drafter).total() + kReserve <=
                      kDevice[r]);
              uint32_t cap = 0;
              if (L2 == limit) {
                cap = runtime::tp_chunk_cap_that_fits(card, c, limit, kWeights, kDevice, kReserve, kv, path, mtp,
                                                      drafter);
                runtime::PrefillPath at = path;
                at.chunk_cap = cap;
                for (uint32_t r = 0; r < 2; ++r)
                  CHECK(runtime::tp_card_plan(card, c, limit, kWeights[r], kv, at, mtp, drafter).total() + kReserve <=
                        kDevice[r]);
              }
              if (limit == 262144)
                std::printf("tp one request %-7s %-4s %-7s auto at 4096 %6u (at 2048 %6u); --max-len %u at chunk %u\n",
                            runtime::prefill_backend_name(backend), runtime::kv_cache_name(kv),
                            proposer == 0 ? "-" : proposer == 1 ? "MTP" : "drafter", L4, L2, limit, cap);
              continue;
            }
            if (proposer == 2 && n > runtime::SlotDims::kMaxTpDflashSeqs) {
              bool named = false;
              try {
                runtime::tp_pool_that_fits(card, c, n, kWeights, kDevice, kReserve, limit, kv, path, mtp, drafter);
              } catch (const std::invalid_argument& e) {
                named = std::string(e.what()).find("--spec mtp") != std::string::npos;
              }
              CHECK(named);
              continue;
            }
            const runtime::PoolShape s =
                runtime::tp_pool_that_fits(card, c, n, kWeights, kDevice, kReserve, limit, kv, path, mtp, drafter);
            if (s.pages == 0) {
              std::fprintf(stderr, "no pool fits: %s %s proposer %d limit %u N %u\n",
                           runtime::prefill_backend_name(backend), runtime::kv_cache_name(kv), proposer, limit, n);
              CHECK(false);
            }
            CHECK(s.cap >= std::min(runtime::kMinAutoMaxLen, limit) && s.cap <= limit &&
                  s.cap % runtime::kMaxLenQuantum == 0 && s.cap <= s.positions());
            for (uint32_t r = 0; r < 2; ++r)
              CHECK(runtime::tp_plan_pool(card, c, s, kWeights[r], kv, path, mtp, drafter).total() + kReserve <=
                    kDevice[r]);
            // with the MTP head the 16- and 32-row lists' terms (their landing, pending rows, scratch) are planned
            CHECK(proposer == 0 || runtime::tp_plan_pool(card, c, s, kWeights[0], kv, path, mtp, drafter).slot_state >=
                                       runtime::tp_wide_rows_bytes(card, c, n));
            const runtime::PoolShape more{n, s.pages + 1, std::min<uint32_t>((s.pages + 1) * runtime::kKvPage,
                                                                               limit / runtime::kMaxLenQuantum *
                                                                                   runtime::kMaxLenQuantum)};
            CHECK(s.pages >= n * runtime::kv_pages(s.cap) ||
                  runtime::tp_plan_pool(card, c, more, kWeights[0], kv, path, mtp, drafter).total() + kReserve >
                      kDevice[0]);
          }
  // the pool's reach against replica's: a one-card engine holds the whole KV of its positions.
  {
    runtime::PrefillPath path;
    const runtime::PoolShape tp = runtime::tp_pool_that_fits(card, c, 4, kWeights, kDevice, kReserve, 262144,
                                                              runtime::KvCache::Bf16, path, true);
    const runtime::PoolShape one = runtime::pool_that_fits(model::qwen38(), 4, true, size_t(19.95e9), kDevice[0],
                                                           kReserve, 262144, path, runtime::KvCache::Bf16);
    std::printf("tp pool at N = 4 (MTP, bf16 KV): %u pages (%llu positions, a request up to %u); one card's: %u pages\n",
                tp.pages, static_cast<unsigned long long>(tp.positions()), tp.cap, one.pages);
    CHECK(tp.positions() > 2 * one.positions());
  }
  std::printf("tp_plan_test OK: %d combinations\n", combos);
  return 0;
}
