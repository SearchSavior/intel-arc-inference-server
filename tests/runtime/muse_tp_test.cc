// Two-card Tensor Parallel (`--parallel tp`) end-to-end test for Muse Glimmer 1.5 (runtime::muse::MuseTpEngine):
//   1. Card 0 == Card 1 bitwise tap equality across all 53 residual tap points (embed + 52 layers).
//   2. Replay determinism + scratch poison invariance on decode and generate.
//   3. Multi-row verify (M = 2, 4, 8, 16) bitwise identical to M = 1 decode, plus multi-slot verify_rows.
//   4. 2-chunk-in-flight TP prefill consistency (single-chunk vs multi-chunk) + prefix-cache block-hook
//      snapshot/restore across the 2048-token sliding window boundary (bit-identical to cold prefill).
//   5. DFlash 2 TP drafter: greedy speculative decode is bit-identical to plain decode + snapshot/restore.
//   6. Crossing timeout detection (drop_next) and clean recovery after reset().
//
// Usage: muse_tp_test <muse_snapshot> [dflash_snapshot] [--l0|--l0-int8]
// Exits 77 (CTest skip) when < 2 P2P-capable GPUs or checkpoint is absent.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "runtime/muse/muse_tp_engine.h"
#include "server/spec_accept.h"

namespace {

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  CHECK_EQ(a.size(), b.size());
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return dot / std::sqrt(na * nb);
}

std::vector<uint32_t> make_prompt(uint32_t bos, uint32_t n) {
  static constexpr uint32_t kSeed[] = {200000, 128, 3842, 421, 9012, 55, 1984, 7731, 1024, 512, 333, 4444, 8192, 65};
  std::vector<uint32_t> ids(n);
  ids[0] = bos;
  for (uint32_t i = 1; i < n; ++i) ids[i] = kSeed[(i - 1) % (sizeof(kSeed) / sizeof(kSeed[0]))];
  return ids;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || !argv[1][0] || !std::filesystem::exists(std::string(argv[1]) + "/config.json")) {
    std::fprintf(stderr, "muse_tp_test: skipped (no Muse snapshot)\n");
    return 77;
  }
  const std::string snap = argv[1];
  std::string dflash_snap;
  bool pf_w4a8 = true;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--l0")
      pf_w4a8 = false;
    else if (a == "--l0-int8")
      pf_w4a8 = true;
    else if (!a.empty() && std::filesystem::exists(a + "/config.json"))
      dflash_snap = a;
  }

  const uint32_t ndev = l0::Context::gpu_count();
  if (ndev < 2) {
    std::fprintf(stderr, "muse_tp_test: skipped (only %u GPU visible, need 2)\n", ndev);
    return 77;
  }
  l0::Context d0(0);
  l0::Context d1(d0, 1);
  if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0)) {
    std::fprintf(stderr, "muse_tp_test: skipped (no P2P access between card 0 and card 1)\n");
    return 77;
  }

  constexpr uint32_t kMaxLen = 4096;
  constexpr uint32_t kSeqs = 2;
  runtime::muse::MuseTpEngine eng(d0, d1, snap, kMaxLen, /*taps=*/true, pf_w4a8, /*deterministic=*/true, kSeqs);
  const uint32_t bos = eng.desc().bos;
  const uint32_t V = eng.desc().vocab;
  std::printf("loaded MuseTpEngine (%s, %.2f s, %.2f GB/card)\n", pf_w4a8 ? "l0-int8" : "l0", eng.load_seconds(),
              double(eng.weight_bytes()) / 1e9);

  // 1. Card 0 == Card 1 bitwise residual taps across all 53 tap points + replay/poison determinism.
  {
    const std::vector<uint32_t> p = make_prompt(bos, 8);
    std::vector<uint32_t> out0;
    for (uint32_t i = 0; i < p.size(); ++i) out0.push_back(eng.step(p[i], i));
    const std::vector<uint16_t> t0 = eng.card(0).taps();
    const std::vector<uint16_t> t1 = eng.card(1).taps();
    CHECK_EQ(t0.size(), size_t(eng.desc().layers + 1) * eng.desc().hidden);
    CHECK(t0 == t1);
    const std::vector<float> l0 = eng.logits();
    std::vector<uint8_t> st0;
    eng.read_persistent_state(st0);

    eng.reset();
    eng.poison_scratch();
    std::vector<uint32_t> out1;
    for (uint32_t i = 0; i < p.size(); ++i) out1.push_back(eng.step(p[i], i));
    CHECK(out0 == out1);
    CHECK(eng.logits() == l0);
    std::vector<uint8_t> st1;
    eng.read_persistent_state(st1);
    CHECK(st0 == st1);
    std::printf("  [1] card0==card1 bitwise taps (%zu bf16s) + poison/replay determinism OK\n", t0.size());
  }

  // 2. Multi-row verify (M = 2, 4, 8, 16) bitwise identical to M = 1 decode + multi-slot verify_rows.
  {
    const std::vector<uint32_t> seq = make_prompt(bos, 20);
    eng.reset();
    std::vector<uint32_t> ref_ids;
    std::vector<std::vector<float>> ref_logits;
    for (uint32_t i = 0; i < seq.size(); ++i) {
      ref_ids.push_back(eng.step(seq[i], i));
      ref_logits.push_back(eng.logits());
    }
    for (uint32_t n : {2u, 4u, 8u, 16u}) {
      eng.reset();
      for (uint32_t i = 0; i < 4; ++i) (void)eng.step(seq[i], i);
      std::vector<uint32_t> batch(seq.begin() + 4, seq.begin() + 4 + n);
      const std::vector<uint32_t> gpred = eng.verify_spec_greedy(batch);
      CHECK_EQ(gpred.size(), size_t(n));
      for (uint32_t j = 0; j < n; ++j) CHECK_EQ(gpred[j], ref_ids[4 + j]);
      std::vector<float> vlog;
      eng.verify_spec(batch, vlog);
      for (uint32_t j = 0; j < n; ++j) {
        const float* row = vlog.data() + size_t(j) * V;
        CHECK(std::memcmp(row, ref_logits[4 + j].data(), size_t(V) * sizeof(float)) == 0);
      }
      eng.commit_spec(n);
      CHECK_EQ(eng.position(), 4u + n);
    }
    // Multi-slot verify_rows: slot 0 and slot 1 run in one pass and match their solo M=1 predictions bitwise.
    const std::vector<uint32_t> p1 = {bos, 777, 888, 999, 111};
    eng.select_slot(1);
    eng.reset();
    std::vector<uint32_t> ref1;
    for (uint32_t i = 0; i < p1.size(); ++i) ref1.push_back(eng.step(p1[i], i));

    eng.select_slot(0);
    eng.reset();
    for (uint32_t i = 0; i < 4; ++i) (void)eng.step(seq[i], i);
    eng.select_slot(1);
    eng.reset();
    for (uint32_t i = 0; i < 3; ++i) (void)eng.step(p1[i], i);

    const std::vector<uint32_t> mixed = eng.verify_rows({{0, {seq[4], seq[5]}}, {1, {p1[3], p1[4]}}});
    CHECK_EQ(mixed.size(), size_t(4));
    CHECK_EQ(mixed[0], ref_ids[4]);
    CHECK_EQ(mixed[1], ref_ids[5]);
    CHECK_EQ(mixed[2], ref1[3]);
    CHECK_EQ(mixed[3], ref1[4]);
    eng.commit_slot(0, 2, 0);
    eng.commit_slot(1, 2, 2);
    eng.select_slot(0);
    std::printf("  [2] multi-row verify (M=2,4,8,16) + multi-slot verify_rows bitwise M=1 OK\n");
  }

  // 3. 2-chunk-in-flight TP prefill consistency + block_hook snapshot/restore across 2048-token sliding window.
  {
    const std::vector<uint32_t> p_short = make_prompt(bos, 256);
    eng.reset();
    const uint32_t id_1ch = eng.prefill(p_short, nullptr, nullptr, /*chunk_rows=*/256);
    const std::vector<float> log_1ch = eng.logits();
    const std::vector<uint32_t> gen_1ch = eng.generate(4);

    eng.reset();
    eng.poison_scratch();
    const uint32_t id_4ch = eng.prefill(p_short, nullptr, nullptr, /*chunk_rows=*/64);
    const std::vector<float> log_4ch = eng.logits();
    const std::vector<uint32_t> gen_4ch = eng.generate(4);
    const double cos_ch = cosine(log_1ch, log_4ch);
    CHECK(cos_ch > 0.99999);
    CHECK_EQ(id_1ch, id_4ch);
    CHECK(gen_1ch == gen_4ch);

    // 2,304 tokens (2048 + 256): capture mid-prompt hook at 2048, restore, prefill tail, assert bit-identical!
    const std::vector<uint32_t> p_long = make_prompt(bos, 2304);
    std::vector<uint8_t> snap_state(eng.state_bytes());
    std::vector<uint8_t> snap_kv(eng.kv_bytes(2048));
    bool got_2048 = false;
    eng.reset();
    eng.set_block_hook([&](uint32_t end_pos, bool is_block) {
      if (end_pos == 2048 && is_block) {
        eng.save_state(snap_state.data());
        eng.save_kv(0, 2048, snap_kv.data());
        got_2048 = true;
      }
    });
    const uint32_t id_cold = eng.prefill(p_long, nullptr, nullptr, /*chunk_rows=*/1024);
    eng.set_block_hook(nullptr);
    CHECK(got_2048);
    const std::vector<float> log_cold = eng.logits();
    const std::vector<uint32_t> gen_cold = eng.generate(4);

    eng.reset();
    eng.poison_scratch();
    eng.load_state(snap_state.data(), 2048);
    eng.load_kv(0, 2048, snap_kv.data());
    const std::vector<uint32_t> tail(p_long.begin() + 2048, p_long.end());
    const uint32_t id_warm = eng.prefill(tail, nullptr, nullptr, /*chunk_rows=*/1024);
    const std::vector<float> log_warm = eng.logits();
    const std::vector<uint32_t> gen_warm = eng.generate(4);
    CHECK_EQ(id_cold, id_warm);
    CHECK(log_cold == log_warm);
    CHECK(gen_cold == gen_warm);

    // Mid-prompt hook cancellation: saving at 2048 then throwing must recover directly via load_state() without reset().
    eng.reset();
    bool hook_cancelled = false;
    eng.set_block_hook([&](uint32_t end_pos, bool is_block) {
      if (end_pos == 2048 && is_block) {
        eng.save_state(snap_state.data());
        eng.save_kv(0, 2048, snap_kv.data());
        throw std::runtime_error("simulated mid-prompt cancel");
      }
    });
    try {
      (void)eng.prefill(p_long, nullptr, nullptr, /*chunk_rows=*/1024);
    } catch (const std::runtime_error&) {
      hook_cancelled = true;
    }
    eng.set_block_hook(nullptr);
    CHECK(hook_cancelled);
    eng.load_state(snap_state.data(), 2048);
    eng.load_kv(0, 2048, snap_kv.data());
    const uint32_t id_rec = eng.prefill(tail, nullptr, nullptr, /*chunk_rows=*/1024);
    CHECK_EQ(id_rec, id_cold);
    CHECK(eng.logits() == log_cold);
    CHECK(eng.generate(4) == gen_cold);
    std::printf("  [3] 2-chunk-in-flight prefill (cos=%.6f) + 2048-block hook snapshot/restore & cancel recovery OK\n",
                cos_ch);
  }

  // 4. DFlash 2 TP drafter: greedy speculative decode == plain decode bit-for-bit + snapshot/restore.
  if (!dflash_snap.empty()) {
    eng.attach_drafter(dflash_snap);
    const std::vector<uint32_t> p = make_prompt(bos, 128);
    eng.reset();
    const uint32_t first_plain = eng.prefill(p);
    std::vector<uint32_t> plain = {first_plain};
    for (uint32_t i = 0; i < 15; ++i) plain.push_back(eng.step(plain.back(), eng.position()));

    eng.reset();
    const uint32_t first_spec = eng.prefill(p);
    CHECK_EQ(first_spec, first_plain);
    std::vector<uint32_t> spec = {first_spec};
    uint32_t cur = first_spec;
    uint64_t proposed = 0, accepted = 0, rounds = 0;
    while (spec.size() < plain.size()) {
      const uint32_t remain = uint32_t(plain.size() - spec.size());
      const uint32_t k = std::min<uint32_t>(15u, remain);
      const auto& d_out = eng.propose(cur, k, 0.f, 0);
      std::vector<uint32_t> drafts(k), rows;
      rows.push_back(cur);
      for (uint32_t j = 0; j < k; ++j) {
        drafts[j] = d_out.id(j);
        rows.push_back(drafts[j]);
      }
      const std::vector<uint32_t> pred = eng.verify_spec_greedy(rows);
      const server::AcceptResult a = server::accept_greedy(pred.data(), drafts.data(), k);
      const uint32_t take = std::min<uint32_t>(a.accepted, remain - 1);
      eng.commit_spec(take + 1);
      for (uint32_t j = 0; j < take; ++j) spec.push_back(drafts[j]);
      cur = (take < a.accepted) ? drafts[take] : a.next_token;
      if (spec.size() < plain.size()) spec.push_back(cur);
      proposed += k;
      accepted += a.accepted;
      ++rounds;
    }
    CHECK(spec == plain);
    // Snapshot/restore of TP-sharded DFlash 2 KV rings must yield bit-identical draft proposals.
    std::vector<uint8_t> df_state(eng.state_bytes()), df_kv(eng.kv_bytes(eng.position()));
    const uint32_t df_pos = eng.position();
    eng.save_state(df_state.data());
    eng.save_kv(0, df_pos, df_kv.data());
    const auto d_before = eng.propose(cur, 15, 0.f, 0);
    std::vector<uint32_t> ids_before(15);
    for (uint32_t j = 0; j < 15; ++j) ids_before[j] = d_before.id(j);
    eng.reset();
    eng.poison_scratch();
    eng.load_state(df_state.data(), df_pos);
    eng.load_kv(0, df_pos, df_kv.data());
    const auto d_after = eng.propose(cur, 15, 0.f, 0);
    for (uint32_t j = 0; j < 15; ++j) CHECK_EQ(d_after.id(j), ids_before[j]);
    std::printf("  [4] DFlash 2 TP speculative decode == plain decode bitwise + ring snapshot/restore (%llu rounds, "
                "%llu/%llu accepted)\n",
                (unsigned long long)rounds, (unsigned long long)accepted, (unsigned long long)proposed);
  }

  // 5. Crossing timeout detection (drop_next) and clean recovery after reset().
  {
    eng.reset();
    const uint32_t ok_id = eng.step(bos, 0);
    eng.reset();
    eng.drop_next(1);
    bool caught = false;
    try {
      (void)eng.step(bos, 0);
    } catch (const std::runtime_error& e) {
      caught = std::string(e.what()).find("card 0") != std::string::npos;
    }
    CHECK(caught);
    // Must stay broken until every slot is reset.
    bool still_broken = false;
    try {
      (void)eng.step(bos, 0);
    } catch (const std::runtime_error&) {
      still_broken = true;
    }
    CHECK(still_broken);
    for (uint32_t s = 0; s < eng.slots(); ++s) {
      eng.select_slot(s);
      eng.reset();
    }
    eng.select_slot(0);
    CHECK_EQ(eng.step(bos, 0), ok_id);
    std::printf("  [5] crossing timeout detection + broken-session latch + reset recovery OK\n");
  }

  std::printf("muse_tp_test OK\n");
  return 0;
}
