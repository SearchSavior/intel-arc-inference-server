// Bitwise verify-rows test for Muse Glimmer 1.5 (runtime::muse::MuseEngine::verify):
//   muse_verify_rows_bitwise_test <snapshot> <prompts-dir>
//
// Compares every row's soft-capped fp32 logits from multi-row verify lists (M = 2, 4, 8, 16) against the plain
// one-row step() over 256 positions of each golden prompt (prose, code, cjk) plus 64 positions straddling the
// 2,048-position sliding-window boundary (positions 2,032..2,095). Every row must match bit for bit (memcmp == 0),
// and persistent state after the walk must match byte for byte. Exits 77 (SKIP) when the snapshot is absent.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "l0/context.h"
#include "runtime/muse/muse_engine.h"
#include "check.h"

namespace {

std::vector<uint32_t> read_ids(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::vector<uint32_t> ids;
  uint32_t id = 0;
  while (f >> id) ids.push_back(id);
  return ids;
}

void check_prompt(runtime::muse::MuseEngine& eng, const std::string& name, const std::vector<uint32_t>& seq,
                  uint32_t prefix_len = 0) {
  const uint32_t vocab = eng.desc().vocab;
  const uint32_t total = uint32_t(seq.size());
  CHECK(total > prefix_len);
  const uint32_t n_check = total - prefix_len;
  const std::vector<uint32_t> prefix(seq.begin(), seq.begin() + prefix_len);

  // Reference: optional prefix via prefill, then plain 1-row step() for every checked position.
  eng.reset();
  if (!prefix.empty()) (void)eng.prefill(prefix);
  std::vector<float> ref_logits(size_t(n_check) * vocab);
  for (uint32_t i = 0; i < n_check; ++i) {
    (void)eng.step(seq[prefix_len + i], prefix_len + i);
    eng.read_logits({ref_logits.data() + size_t(i) * vocab, vocab});
  }
  std::vector<uint8_t> ref_state(eng.state_bytes());
  std::vector<uint8_t> ref_kv(eng.kv_bytes(eng.position()));
  eng.save_state(ref_state.data());
  eng.save_kv(0, eng.position(), ref_kv.data());

  // Compare M = 2, 4, 8, 16 row lists against the 1-row reference bit for bit.
  for (uint32_t M : {2u, 4u, 8u, 16u}) {
    eng.reset();
    if (!prefix.empty()) (void)eng.prefill(prefix);
    std::vector<float> got_logits;
    for (uint32_t off = 0; off < n_check; off += M) {
      const uint32_t chunk = std::min(M, n_check - off);
      std::vector<uint32_t> batch(seq.begin() + prefix_len + off, seq.begin() + prefix_len + off + chunk);
      eng.verify(batch, got_logits);
      for (uint32_t r = 0; r < chunk; ++r) {
        const float* ref_row = ref_logits.data() + size_t(off + r) * vocab;
        const float* got_row = got_logits.data() + size_t(r) * vocab;
        if (std::memcmp(ref_row, got_row, size_t(vocab) * sizeof(float)) != 0) {
          float max_abs = 0.0f;
          size_t n_diff = 0, first_i = 0;
          for (uint32_t j = 0; j < vocab; ++j) {
            if (std::memcmp(&ref_row[j], &got_row[j], sizeof(float)) != 0) {
              if (n_diff == 0) first_i = j;
              ++n_diff;
              max_abs = std::max(max_abs, std::fabs(ref_row[j] - got_row[j]));
            }
          }
          std::fprintf(stderr,
                       "FAIL %s M=%u pos=%u: %zu/%u logits differ (first=%zu: %.9g vs %.9g, max_abs=%.9g)\n",
                       name.c_str(), M, prefix_len + off + r, n_diff, vocab, first_i, ref_row[first_i],
                       got_row[first_i], max_abs);
          CHECK(false);
        }
      }
    }
    CHECK_EQ(eng.position(), total);
    std::vector<uint8_t> got_state(eng.state_bytes());
    std::vector<uint8_t> got_kv(eng.kv_bytes(eng.position()));
    eng.save_state(got_state.data());
    eng.save_kv(0, eng.position(), got_kv.data());
    CHECK(ref_state == got_state);
    CHECK(ref_kv == got_kv);
  }
  std::printf("  [PASS] %-12s (%u checked rows from pos %u: M=2/4/8/16 == M=1 bitwise, state equal)\n", name.c_str(),
              n_check, prefix_len);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: muse_verify_rows_bitwise_test <snapshot> <prompts-dir>\n");
    return 2;
  }
  const std::string snap = argv[1];
  const std::string pdir = argv[2];
  if (!std::filesystem::exists(snap + "/config.json")) {
    std::printf("muse_verify_rows_bitwise_test: SKIP (no %s/config.json)\n", snap.c_str());
    return 77;
  }
  l0::Context ctx(0);
  runtime::muse::MuseEngine eng(ctx, snap, /*max_len=*/4096, /*taps=*/false);
  std::printf("muse_verify_rows_bitwise_test (%s):\n", snap.c_str());

  // 256 positions of each golden prompt (prompt ids followed by deterministic extension up to 256 ids).
  for (const char* name : {"prose", "code", "cjk"}) {
    std::vector<uint32_t> seq = read_ids(pdir + "/muse_" + name + ".ids");
    const size_t base_n = seq.size();
    while (seq.size() < 256) seq.push_back(seq[seq.size() % base_n]);
    seq.resize(256);
    check_prompt(eng, name, seq, 0);
  }

  // 64 positions straddling the 2,048-position sliding-window boundary (positions 2,032..2,095).
  {
    std::vector<uint32_t> seq = read_ids(pdir + "/muse_long.ids");
    CHECK(seq.size() >= 2096);
    seq.resize(2096);
    check_prompt(eng, "window_2048", seq, 2032);
  }
  std::printf("muse_verify_rows_bitwise_test OK\n");
  return 0;
}
