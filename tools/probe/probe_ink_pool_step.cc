// one card: a lone request's decode on Inkling's one-request engine against the same request alone in the KV page
// pool engine (4 requests), the DFlash 2 drafter on.
//   probe_ink_pool_step SNAPSHOT DRAFTER PROMPT_IDS [rounds=64] [kv8]
// Each engine in turn (loaded, measured, freed; the one-request engine at the planner's auto length, the pool at the
// served pool's shape): the prompt, then `rounds` plain steps (append) and `rounds` drafted rounds at K 3
// (step_drafted), their mean wall times, then the per-kernel profiles of a 4-row target step and of a draft pass.
// The timings only (the ids are the engines' tests').
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "l0/context.h"
#include "runtime/inkling2/inkling2_engine.h"
#include "runtime/inkling2/inkling2_sizes.h"

namespace {
namespace ri = runtime::inkling2;
using Clock = std::chrono::steady_clock;

std::vector<uint32_t> read_ids(const char* path) {
  std::ifstream file(path);
  std::vector<uint32_t> ids;
  for (uint32_t id; file >> id;) ids.push_back(id);
  return ids;
}

void measure(const char* name, ri::Engine& e, const std::vector<uint32_t>& prompt, uint32_t rounds) {
  uint32_t next = e.prefill(prompt, ri::kPrefillRows);
  for (uint32_t i = 0; i < 8; ++i) next = e.append(next);   // warm the lists
  auto t = Clock::now();
  for (uint32_t i = 0; i < rounds; ++i) next = e.append(next);
  const double plain = std::chrono::duration<double, std::milli>(Clock::now() - t).count() / rounds;
  std::vector<uint32_t> out;
  for (uint32_t i = 0; i < 4; ++i) next = e.step_drafted(next, 3, out);
  t = Clock::now();
  for (uint32_t i = 0; i < rounds; ++i) next = e.step_drafted(next, 3, out);
  const double drafted = std::chrono::duration<double, std::milli>(Clock::now() - t).count() / rounds;
  std::printf("%s: plain step %.3f ms, drafted round at K 3 %.3f ms (at position %u)\n", name, plain, drafted, e.pos());
  const std::vector<uint32_t> rows{next, next, next, next};
  e.profile_target(rows);
  e.profile_draft(next);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: probe_ink_pool_step SNAPSHOT DRAFTER PROMPT_IDS [rounds] [kv8]\n");
    return 2;
  }
  const uint32_t rounds = argc > 4 ? uint32_t(std::atoi(argv[4])) : 64;
  const bool kv8 = argc > 5 && std::string_view(argv[5]) == "kv8";
  const loader::Inkling2Checkpoint checkpoint(argv[1], argv[2]);
  const auto prompt = read_ids(argv[3]);
  l0::Context ctx(0);
  const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  const auto& d = checkpoint.desc();
  const auto& w = checkpoint.layout();
  {
    const uint32_t len = std::min(model::Inkling2Desc::trained_max_len,
                                  ri::max_len_that_fits(d, w, ctx.memory_bytes(), reserve, true, ri::kPrefillRows, kv8, false));
    ri::Engine e(ctx, checkpoint, len, true, ri::kPrefillRows, kv8);
    std::printf("one request, max_len %u\n", len);
    measure("one request", e, prompt, rounds);
  }
  const auto pool = ri::pool_that_fits(d, w, 4, ctx.memory_bytes(), reserve, model::Inkling2Desc::trained_max_len, true,
                                       ri::kPrefillRows, kv8, false);
  ri::Engine e(ctx, checkpoint, pool, true, ri::kPrefillRows, kv8);
  std::printf("pool: %u pages, one request up to %u\n", pool.pages, pool.cap);
  measure("pool, request 0 alone", e, prompt, rounds);
  return 0;
}
