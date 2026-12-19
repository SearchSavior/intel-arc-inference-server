// Byte-exact engine tests for Muse Glimmer 1.5 (runtime::muse::MuseEngine):
//   muse_byte_test <snapshot> [load|replay|prefill|consistency|snapshot|all] [--w4a8]
//
// Compares internal engine paths that must give identical bytes (zero tolerances):
//   load         reads repacked codes, scales and offsets back off GPU VRAM for layers 0 and L-1, lm_head and
//                embed_tokens against loader::MuseCheckpoint and checks bf16((q + off) * s) equality;
//   replay       runs prose + 8 decode steps across reset() and poison_scratch() + reset(): ids, logits, taps and
//                every persistent buffer (ctrl, 39 sliding rings, 13 global KV + kv_so) byte for byte;
//   prefill      runs prompt pass twice + once after poison_scratch(): output id, logits and every persistent buffer
//                byte for byte (no kernel reads uninitialized scratch);
//   consistency  runs a 2,400-id prompt (crossing the 2,048 sliding window and chunk boundaries) at chunk widths
//                4096, 1536 and 1024 (plus 256 under --w4a8 --deterministic): every persistent buffer and final
//                logits row byte for byte;
//   snapshot     snapshots sliding rings + global KV at pos 2,112 (past the 2,048 window), resets + poisons scratch,
//                restores, prefills the remaining 288 ids and generates 8 ids: byte for byte equal to a straight run.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/fq4.h"
#include "common/json.h"
#include "l0/context.h"
#include "loader/muse15_repack.h"
#include "loader/safetensors.h"
#include "model/muse15.h"
#include "runtime/muse/muse_engine.h"

namespace {

uint16_t fq4_bf16(uint32_t q, uint16_t sc, uint16_t off) {
  return common::f32_to_bf16((float(q) + common::f16_to_f32(off)) * common::f16_to_f32(sc));
}

std::vector<uint32_t> make_prompt(uint32_t bos, uint32_t vocab, uint32_t n) {
  std::vector<uint32_t> ids(n);
  ids[0] = bos;
  uint32_t x = 0x12345678u;
  for (uint32_t i = 1; i < n; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    ids[i] = 100u + (x % (vocab - 200u));
  }
  return ids;
}

void test_load_readback(runtime::muse::MuseEngine& eng, const std::string& snap) {
  const std::string dir = snap.ends_with("/") ? snap : snap + "/";
  const model::Muse15Desc& d = eng.desc();
  const std::function<bool(const std::string&)> is_vis = [](const std::string& n) {
    return loader::muse_is_vision_name(n);
  };
  const loader::SafetensorsSet set(dir, is_vis);
  loader::MuseCheckpoint ck(d, set);

  std::vector<uint32_t> check_layers = {0};
  if (d.layers > 1) check_layers.push_back(d.layers - 1);
  for (uint32_t l : check_layers) {
    loader::MuseHostLayer host_layer;
    ck.repack_layer(l, host_layer);
    for (size_t idx = 0; idx < 4; ++idx) {
      const model::MuseLinearId id = d.layer_linears()[idx];
      const model::MuseLinear lin = d.linear(id);
      const loader::MuseHostLinear& host = host_layer.lin[idx];
      std::vector<uint32_t> dev_c;
      std::vector<uint16_t> dev_s, dev_o;
      eng.read_linear_device(l, id, dev_c, dev_s, dev_o);
      CHECK_EQ(dev_c.size(), host.codes.size());
      CHECK_EQ(dev_s.size(), host.scale.size());
      CHECK_EQ(dev_o.size(), host.offset.size());
      CHECK(std::memcmp(dev_c.data(), host.codes.data(), dev_c.size() * 4) == 0);
      CHECK(std::memcmp(dev_s.data(), host.scale.data(), dev_s.size() * 2) == 0);
      CHECK(std::memcmp(dev_o.data(), host.offset.data(), dev_o.size() * 2) == 0);
      // Spot-check dequantised bf16((q + off) * s) from device words against checkpoint's raw packed values.
      const uint32_t N = lin.N, K = lin.K;
      for (uint32_t row : {0u, N / 2, N - 1}) {
        for (uint32_t k : {0u, 7u, 255u, 256u, K - 1}) {
          const uint32_t word = dev_c[size_t(k / 8) * N + row] ^ 0x88888888u;
          const uint32_t q = (word >> ((k % 8) * 4)) & 0xFu;
          const uint16_t sc = dev_s[size_t(k / d.group) * N + row];
          const uint16_t off = dev_o[size_t(k / d.group) * N + row];
          const uint16_t got = fq4_bf16(q, sc, off);
          const uint32_t hword = host.codes[size_t(k / 8) * N + row] ^ 0x88888888u;
          const uint32_t hq = (hword >> ((k % 8) * 4)) & 0xFu;
          const uint16_t want = fq4_bf16(hq, host.scale[size_t(k / d.group) * N + row],
                                         host.offset[size_t(k / d.group) * N + row]);
          CHECK_EQ(got, want);
        }
      }
    }
  }
  // lm_head
  {
    loader::MuseHostLinear host;
    ck.lm_head(host);
    std::vector<uint32_t> dev_c;
    std::vector<uint16_t> dev_s, dev_o;
    eng.read_linear_device(0, model::MuseLinearId::LmHead, dev_c, dev_s, dev_o);
    CHECK(dev_c == host.codes);
    CHECK(dev_s == host.scale);
    CHECK(dev_o == host.offset);
  }
  // embed_tokens
  {
    const loader::MuseEmbedSrc emb = ck.embed();
    std::vector<uint8_t> dev_c;
    std::vector<uint16_t> dev_s, dev_o;
    eng.read_embed_device(dev_c, dev_s, dev_o);
    CHECK(std::memcmp(dev_c.data(), emb.codes, dev_c.size()) == 0);
    CHECK(std::memcmp(dev_s.data(), emb.scale, dev_s.size() * 2) == 0);
    CHECK(std::memcmp(dev_o.data(), emb.offset, dev_o.size() * 2) == 0);
  }
  std::printf("  [PASS] load readback (layers 0 & %u, lm_head, embed_tokens: every byte equal)\n", d.layers - 1);
}

void test_replay_determinism(runtime::muse::MuseEngine& eng) {
  const auto prompt = make_prompt(eng.desc().bos, eng.desc().vocab, 43);
  auto run_once = [&](bool poison) {
    if (poison) eng.poison_scratch();
    eng.reset();
    uint32_t nxt = 0;
    for (uint32_t i = 0; i < prompt.size(); ++i) nxt = eng.step(prompt[i], i);
    std::vector<uint32_t> ids = {nxt};
    auto rest = eng.generate(7);
    ids.insert(ids.end(), rest.begin(), rest.end());
    std::vector<float> lg = eng.logits();
    std::vector<uint16_t> tp = eng.taps();
    std::vector<uint8_t> st;
    eng.read_persistent_state(st);
    return std::tuple{std::move(ids), std::move(lg), std::move(tp), std::move(st)};
  };
  const auto [ids0, lg0, tp0, st0] = run_once(false);
  const auto [ids1, lg1, tp1, st1] = run_once(false);
  const auto [ids2, lg2, tp2, st2] = run_once(true);
  CHECK(ids0 == ids1 && ids0 == ids2);
  CHECK(std::memcmp(lg0.data(), lg1.data(), lg0.size() * 4) == 0);
  CHECK(std::memcmp(lg0.data(), lg2.data(), lg0.size() * 4) == 0);
  CHECK(tp0 == tp1 && tp0 == tp2);
  CHECK(st0 == st1 && st0 == st2);
  std::printf("  [PASS] replay determinism (3 runs incl. poisoned scratch: ids, logits, taps, %zu state bytes identical)\n",
              st0.size());
}

void test_prefill_determinism(runtime::muse::MuseEngine& eng) {
  const auto prompt = make_prompt(eng.desc().bos, eng.desc().vocab, 512);
  auto run_once = [&](bool poison) {
    if (poison) eng.poison_scratch();
    eng.reset();
    const uint32_t id = eng.prefill(prompt);
    std::vector<float> lg = eng.logits();
    std::vector<uint8_t> st;
    eng.read_persistent_state(st);
    return std::tuple{id, std::move(lg), std::move(st)};
  };
  const auto [id0, lg0, st0] = run_once(false);
  const auto [id1, lg1, st1] = run_once(false);
  const auto [id2, lg2, st2] = run_once(true);
  CHECK_EQ(id0, id1);
  CHECK_EQ(id0, id2);
  CHECK(std::memcmp(lg0.data(), lg1.data(), lg0.size() * 4) == 0);
  CHECK(std::memcmp(lg0.data(), lg2.data(), lg0.size() * 4) == 0);
  CHECK(st0 == st1 && st0 == st2);
  std::printf("  [PASS] prefill determinism (%s, 512 ids, incl. poisoned scratch: id=%u, logits & %zu state bytes identical)\n",
              eng.pf_w4a8() ? "l0-int8" : "l0", id0, st0.size());
}

void test_prefill_consistency(runtime::muse::MuseEngine& eng) {
  // 2,400 ids crosses the 2,048 sliding window and multiple chunk boundaries.
  const auto prompt = make_prompt(eng.desc().bos, eng.desc().vocab, 2400);
  auto run_chunk = [&](uint32_t cw) {
    eng.reset();
    const uint32_t id = eng.prefill(prompt, nullptr, nullptr, cw);
    std::vector<float> lg = eng.logits();
    std::vector<uint8_t> st;
    eng.read_persistent_state(st);
    return std::tuple{id, std::move(lg), std::move(st)};
  };
  const auto [id0, lg0, st0] = run_chunk(4096);
  std::vector<uint32_t> widths = {1536, 1024};
  if (!eng.pf_w4a8() || eng.deterministic()) widths.push_back(256);
  for (uint32_t cw : widths) {
    const auto [id1, lg1, st1] = run_chunk(cw);
    CHECK_EQ(id0, id1);
    CHECK(std::memcmp(lg0.data(), lg1.data(), lg0.size() * 4) == 0);
    CHECK(st0 == st1);
  }
  std::printf("  [PASS] chunked == unchunked (%s%s, 2400 ids past 2048 window, chunks 4096/1536/1024%s: bitwise)\n",
              eng.pf_w4a8() ? "l0-int8" : "l0", eng.deterministic() ? " --deterministic" : "",
              (!eng.pf_w4a8() || eng.deterministic()) ? "/256" : "");
}

void test_snapshot_restore(runtime::muse::MuseEngine& eng) {
  const auto prompt = make_prompt(eng.desc().bos, eng.desc().vocab, 2400);
  const uint32_t split = 2112;   // past 2048 window and on the 64-position restore grid
  // Straight run
  eng.reset();
  const uint32_t straight_first = eng.prefill(prompt);
  std::vector<uint32_t> straight_ids = {straight_first};
  {
    auto rest = eng.generate(7);
    straight_ids.insert(straight_ids.end(), rest.begin(), rest.end());
  }
  const std::vector<float> straight_lg = eng.logits();
  std::vector<uint8_t> straight_st;
  eng.read_persistent_state(straight_st);

  // Prefix -> snapshot -> reset + poison -> restore -> prefill tail -> generate
  eng.reset();
  const std::vector<uint32_t> head(prompt.begin(), prompt.begin() + split);
  const std::vector<uint32_t> tail(prompt.begin() + split, prompt.end());
  (void)eng.prefill(head);
  std::vector<uint8_t> snap_state(eng.state_bytes());
  std::vector<uint8_t> snap_kv(eng.kv_bytes(split));
  eng.save_state(snap_state.data());
  eng.save_kv(0, split, snap_kv.data());

  eng.poison_scratch();
  eng.reset();
  eng.load_state(snap_state.data(), split);
  eng.load_kv(0, split, snap_kv.data());
  const uint32_t restored_first = eng.prefill(tail);
  std::vector<uint32_t> restored_ids = {restored_first};
  {
    auto rest = eng.generate(7);
    restored_ids.insert(restored_ids.end(), rest.begin(), rest.end());
  }
  const std::vector<float> restored_lg = eng.logits();
  std::vector<uint8_t> restored_st;
  eng.read_persistent_state(restored_st);

  CHECK(straight_ids == restored_ids);
  if (std::memcmp(straight_lg.data(), restored_lg.data(), straight_lg.size() * 4) != 0) {
    float max_abs = 0.0f;
    size_t n_diff = 0, first_i = 0;
    for (size_t i = 0; i < straight_lg.size(); ++i) {
      if (std::memcmp(&straight_lg[i], &restored_lg[i], 4) != 0) {
        if (n_diff == 0) first_i = i;
        ++n_diff;
        max_abs = std::max(max_abs, std::fabs(straight_lg[i] - restored_lg[i]));
      }
    }
    std::fprintf(stderr, "snapshot logit diff: %zu/%zu entries differ (first=%zu: %.9g vs %.9g, max_abs=%.9g), st_eq=%d\n",
                 n_diff, straight_lg.size(), first_i, straight_lg[first_i], restored_lg[first_i], max_abs,
                 int(straight_st == restored_st));
  }
  CHECK(std::memcmp(straight_lg.data(), restored_lg.data(), straight_lg.size() * 4) == 0);
  CHECK(straight_st == restored_st);

  // Resident-KV restore (PrefixCache same-session hit: load_state without reset() or load_kv() while global KV stays
  // on the card after the previous prompt + decode advanced past split).
  eng.load_state(snap_state.data(), split);
  const uint32_t res_first = eng.prefill(tail);
  std::vector<uint32_t> res_ids = {res_first};
  {
    auto rest = eng.generate(7);
    res_ids.insert(res_ids.end(), rest.begin(), rest.end());
  }
  const std::vector<float> res_lg = eng.logits();
  std::vector<uint8_t> res_st;
  eng.read_persistent_state(res_st);
  CHECK(straight_ids == res_ids);
  CHECK(std::memcmp(straight_lg.data(), res_lg.data(), straight_lg.size() * 4) == 0);
  CHECK(straight_st == res_st);

  std::printf("  [PASS] snapshot/restore (%s%s, split %u/%zu past 2048 window: full & resident-KV restore, 8 continuation ids, logits & %zu state bytes identical)\n",
              eng.pf_w4a8() ? "l0-int8" : "l0", eng.deterministic() ? " --deterministic" : "", split, prompt.size(),
              restored_st.size());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: muse_byte_test <snapshot> [load|replay|prefill|consistency|snapshot|all] [--w4a8]\n");
    return 2;
  }
  const std::string snap = argv[1];
  if (!std::filesystem::exists(snap + "/config.json")) {
    std::printf("muse_byte_test: SKIP (no %s/config.json)\n", snap.c_str());
    return 77;
  }
  std::string mode = "all";
  bool w4a8 = false;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--w4a8") w4a8 = true;
    else mode = arg;
  }
  l0::Context ctx(0);
  const bool deterministic = w4a8;
  runtime::muse::MuseEngine eng(ctx, snap, /*max_len=*/4096, /*taps=*/true, /*pf_w4a8=*/w4a8, deterministic);
  std::printf("muse_byte_test (%s, mode=%s, %s%s):\n", snap.c_str(), mode.c_str(), w4a8 ? "l0-int8" : "l0",
              deterministic ? " --deterministic" : "");
  if (mode == "all" || mode == "load") test_load_readback(eng, snap);
  if (mode == "all" || mode == "replay") test_replay_determinism(eng);
  if (mode == "all" || mode == "prefill") test_prefill_determinism(eng);
  if (mode == "all" || mode == "consistency") test_prefill_consistency(eng);
  if (mode == "all" || mode == "snapshot") test_snapshot_restore(eng);
  std::printf("muse_byte_test OK\n");
  return 0;
}
