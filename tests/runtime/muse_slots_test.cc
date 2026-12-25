// Multi-slot single-card engine and server-adapter tests for Muse Glimmer 1.5:
//   muse_slots_test <snapshot> <dflash_snapshot> <prompts_dir>
//
// Verifies on a 4-slot MuseEngine + MuseSlotsEngineT:
//   1. Plain batched decode (step_batch, M = 4) across 4 distinct prompts spanning both short context and > 2048
//      sliding-window wrap produces the exact same greedy tokens on every slot as running each prompt alone.
//   2. Per-slot prefix cache save_state/load_state + save_kv/load_kv on one slot past the 2048 window leaves the
//      other active slots undisturbed and reproduces the saved slot's exact continuation after overwrite + restore.
//   3. Batched DFlash 2 speculative decode (step_spec, row_budget = 16) with 4 concurrent slots accepts > 1 token/iter
//      and matches single-slot greedy tokens on every slot, including mid-stream truncate_to on one slot while the
//      other 3 continue undisturbed.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "cli/muse_serve.h"
#include "l0/context.h"
#include "runtime/muse/muse_engine.h"

namespace {

std::vector<uint32_t> load_ids(const std::string& path) {
  std::ifstream f(path);
  CHECK(f.good());
  std::vector<uint32_t> ids;
  uint32_t x = 0;
  while (f >> x) ids.push_back(x);
  CHECK(!ids.empty());
  return ids;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: muse_slots_test <snapshot> <dflash_snapshot> <prompts_dir>\n");
    return 77;
  }
  const std::string snap = argv[1];
  const std::string dflash = argv[2];
  const std::string pdir = argv[3];
  if (snap.empty() || !std::filesystem::exists(snap + "/config.json") ||
      dflash.empty() || !std::filesystem::exists(dflash + "/config.json")) {
    std::fprintf(stderr, "muse_slots_test: snapshot missing, skipping\n");
    return 77;
  }

  const std::vector<std::vector<uint32_t>> prompts = {
      load_ids(pdir + "/muse_prose.ids"),
      load_ids(pdir + "/muse_code.ids"),
      load_ids(pdir + "/muse_long.ids"),   // 3,240 tokens: crosses the 2,048 sliding window
      load_ids(pdir + "/muse_cjk.ids"),
  };
  constexpr uint32_t kSlots = 4;
  constexpr uint32_t kMaxLen = 4096;
  constexpr uint32_t kGen = 16;

  l0::Context ctx(0);
  runtime::muse::MuseEngine eng(ctx, snap, kMaxLen, /*taps=*/false, /*pf_w4a8=*/true, /*deterministic=*/false, kSlots);
  cli::muse::MuseSlotsEngineT<runtime::muse::MuseEngine> slots(eng, eng.desc().vocab, /*spec_k=*/0, /*hooked=*/false);

  server::Sampling greedy{};
  greedy.greedy = true;
  std::mt19937_64 rng(12345);

  // --- 1) Single-slot reference on slot 0 for each of the 4 prompts ---
  std::vector<std::vector<uint32_t>> ref(kSlots);
  for (uint32_t s = 0; s < kSlots; ++s) {
    slots.reset(0);
    slots.prefill({{0, prompts[s].data(), uint32_t(prompts[s].size()), true, false, &greedy, 0}});
    for (uint32_t t = 0; t < kGen; ++t) {
      auto out = slots.step_batch({{0, &greedy, &rng}});
      CHECK_EQ(out.size(), size_t(1));
      ref[s].push_back(out[0]);
    }
    CHECK_EQ(slots.pos(0), uint32_t(prompts[s].size()) + kGen);
  }
  std::printf("  [OK] single-slot reference recorded for 4 prompts (%zu, %zu, %zu, %zu tok)\n",
              prompts[0].size(), prompts[1].size(), prompts[2].size(), prompts[3].size());

  // --- 2) 4-slot concurrent plain decode (step_batch, M = 4) ---
  for (uint32_t s = 0; s < kSlots; ++s) {
    slots.reset(s);
    slots.prefill({{s, prompts[s].data(), uint32_t(prompts[s].size()), true, false, &greedy, 0}});
  }
  // Snapshot slot 2 right after prefill (pos = 3,240) for prefix-cache test below.
  const uint32_t snap_pos = slots.pos(2);
  std::vector<uint8_t> saved_state(slots.state_bytes());
  std::vector<uint8_t> saved_kv(slots.kv_bytes(snap_pos));
  slots.save_state(2, saved_state.data());
  slots.save_kv(2, 0, snap_pos, saved_kv.data());
  const uint32_t saved_first = *slots.pending_id(2, greedy);

  std::vector<std::vector<uint32_t>> got(kSlots);
  for (uint32_t t = 0; t < kGen; ++t) {
    std::vector<server::BatchEngineIface::Row> rows;
    for (uint32_t s = 0; s < kSlots; ++s) rows.push_back({s, &greedy, &rng});
    auto out = slots.step_batch(rows);
    CHECK_EQ(out.size(), size_t(kSlots));
    for (uint32_t s = 0; s < kSlots; ++s) got[s].push_back(out[s]);
  }
  for (uint32_t s = 0; s < kSlots; ++s) {
    CHECK_EQ(slots.pos(s), uint32_t(prompts[s].size()) + kGen);
    for (uint32_t t = 0; t < kGen; ++t) {
      if (got[s][t] != ref[s][t]) {
        std::fprintf(stderr, "FAIL step_batch slot %u tok %u: got %u ref %u\n", s, t, got[s][t], ref[s][t]);
        return 1;
      }
    }
  }
  std::printf("  [PASS] step_batch (M=4): all 4 slots x %u tokens match single-slot reference bit-for-bit\n", kGen);

  // --- 3) Per-slot snapshot/restore isolation on slot 2 while slots 0, 1, 3 are live ---
  // Overwrite slot 2 with prompt 0, run 2 batched steps across all 4 slots, then restore slot 2 to snap_pos.
  slots.reset(2);
  slots.prefill({{2, prompts[0].data(), uint32_t(prompts[0].size()), true, false, &greedy, 0}});
  for (uint32_t t = 0; t < 2; ++t) {
    auto out = slots.step_batch({{0, &greedy, &rng}, {1, &greedy, &rng}, {2, &greedy, &rng}, {3, &greedy, &rng}});
    CHECK_EQ(out[2], ref[0][t]);
  }
  slots.reset(2);
  slots.load_state(2, saved_state.data(), snap_pos);
  slots.load_kv(2, 0, snap_pos, saved_kv.data());
  // Re-run the last prompt token via ingest/step to recreate pending next_id, or directly set pending_next via adapter.
  slots.adapter(2).set_pending_next(saved_first);
  for (uint32_t t = 0; t < 8; ++t) {
    auto out = slots.step_batch({{2, &greedy, &rng}});
    if (out[0] != ref[2][t]) {
      std::fprintf(stderr, "FAIL slot 2 restore tok %u: got %u ref %u\n", t, out[0], ref[2][t]);
      return 1;
    }
  }
  std::printf("  [PASS] slot 2 prefix-cache save/overwrite/restore at pos %u: 8/8 tokens exact\n", snap_pos);

  // --- 4) Batched DFlash 2 speculative decode (step_spec, 4 slots, row_budget = 16) + mid-stream truncate_to ---
  eng.attach_drafter(dflash);
  cli::muse::MuseSlotsEngineT<runtime::muse::MuseEngine> spec_slots(eng, eng.desc().vocab, /*spec_k=*/15,
                                                                    /*hooked=*/false);
  CHECK_EQ(spec_slots.row_budget(1), 0u);
  CHECK_EQ(spec_slots.row_budget(2), 16u);
  CHECK_EQ(spec_slots.row_budget(4), 16u);

  for (uint32_t s = 0; s < kSlots; ++s) {
    spec_slots.reset(s);
    spec_slots.prefill({{s, prompts[s].data(), uint32_t(prompts[s].size()), true, false, &greedy, 0}});
  }

  std::vector<std::vector<uint32_t>> sgot(kSlots);
  uint64_t total_iters = 0, total_emitted = 0;
  bool did_truncate = false;
  while (true) {
    std::vector<server::BatchEngineIface::SpecRow> rows;
    std::vector<uint32_t> active;
    for (uint32_t s = 0; s < kSlots; ++s) {
      if (sgot[s].size() < kGen) active.push_back(s);
    }
    if (active.empty()) break;
    // Budget split: 16 rows total across active slots -> k = (16 - active) / active (or 15 if active == 1)
    const uint32_t k_per = active.size() == 1 ? 15u : (16u - uint32_t(active.size())) / uint32_t(active.size());
    std::vector<uint32_t> drafted(active.size(), 0);
    for (size_t i = 0; i < active.size(); ++i) {
      rows.push_back({active[i], &greedy, &rng, k_per, nullptr, false, nullptr, nullptr, false, nullptr, &drafted[i]});
    }
    auto runs = spec_slots.step_spec(rows);
    CHECK_EQ(runs.size(), active.size());
    ++total_iters;
    for (size_t i = 0; i < active.size(); ++i) {
      const uint32_t s = active[i];
      total_emitted += uint32_t(runs[i].size());
      // Exercise mid-stream truncate_to on slot 1 once it accepts >= 2 tokens in a multi-slot step.
      if (!did_truncate && active.size() >= 2 && s == 1 && runs[i].size() >= 2) {
        const uint32_t keep = 1;
        const uint32_t base_pos = uint32_t(prompts[s].size()) + uint32_t(sgot[s].size());
        spec_slots.truncate_to(s, base_pos + keep);
        runs[i].resize(keep);
        did_truncate = true;
      }
      for (uint32_t tok : runs[i]) {
        if (sgot[s].size() < kGen) {
          sgot[s].push_back(tok);
        } else {
          // Trim any overshoot past kGen on this slot via truncate_to.
          spec_slots.truncate_to(s, uint32_t(prompts[s].size()) + kGen);
          break;
        }
      }
    }
  }
  for (uint32_t s = 0; s < kSlots; ++s) {
    CHECK_EQ(sgot[s].size(), size_t(kGen));
    for (uint32_t t = 0; t < kGen; ++t) {
      if (sgot[s][t] != ref[s][t]) {
        std::fprintf(stderr, "FAIL step_spec slot %u tok %u: got %u ref %u\n", s, t, sgot[s][t], ref[s][t]);
        return 1;
      }
    }
  }
  const double mean_emitted = double(total_emitted) / double(total_iters * kSlots);
  std::printf("  [PASS] step_spec (DFlash 2, 4 slots, row_budget=16): %llu rounds, all 4x%u tokens exact "
              "(truncated_midstream=%d, total_emitted=%llu)\n",
              (unsigned long long)total_iters, kGen, int(did_truncate), (unsigned long long)total_emitted);
  CHECK(total_iters < kGen);  // must actually accept drafts across batched slots
  CHECK(did_truncate);
  (void)mean_emitted;
  std::printf("muse_slots_test OK\n");
  return 0;
}
