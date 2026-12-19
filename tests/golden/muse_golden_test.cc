// Golden gate for Muse Glimmer 1.5 (runtime::muse::MuseEngine against tools/oracle/muse_ref.py dumps):
//   muse_golden_test <snapshot> <f32-golden.safetensors> [baseline:<bf16-golden.safetensors>]
//                    [--prompt <ids-file>] [--prefill] [--w4a8] [--deterministic]
//
// Grades generated ids against the reference's logits using golden::NearMiss (determined vs undetermined rows,
// teacher-forced before advancing on any divergence), prints per-layer residual tap and logits cosines (diagnostic,
// marked **LOW** below 0.999), and reads back + asserts every kernel binary:entry launched during the walk
// (docs/14-golden-gate.md). Exits 77 (SKIP) when the snapshot or golden file is absent.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "golden/forced_judge.h"
#include "l0/context.h"
#include "model/muse15.h"
#include "runtime/muse/muse_engine.h"

namespace {

std::vector<uint32_t> read_ids(const std::string& path) {
  std::ifstream f(path);
  CHECK(f.good());
  std::vector<uint32_t> ids;
  for (uint32_t x; f >> x;) ids.push_back(x);
  CHECK(!ids.empty());
  return ids;
}

double f32_bf16_cos(const float* a, const uint16_t* b, size_t n) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < n; ++i) {
    const double x = a[i], y = common::bf16_to_f32(b[i]);
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

double bf16_cos(const uint16_t* a, const uint16_t* b, size_t n) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < n; ++i) {
    const double x = common::bf16_to_f32(a[i]), y = common::bf16_to_f32(b[i]);
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: muse_golden_test <snapshot> <f32-golden.safetensors> [baseline:<bf16-golden.safetensors>]"
                 " --prompt <ids-file> [--prefill] [--w4a8] [--deterministic]\n");
    return 2;
  }
  const std::string snap = argv[1];
  const std::string f32_path = argv[2];
  std::string bf16_path, prompt_path;
  bool prefill = false, w4a8 = false, deterministic = false;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.starts_with("baseline:")) bf16_path = a.substr(9);
    else if (a == "--prompt" && i + 1 < argc) prompt_path = argv[++i];
    else if (a == "--prefill") prefill = true;
    else if (a == "--w4a8") w4a8 = true;
    else if (a == "--deterministic") deterministic = true;
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  if (!std::filesystem::exists(snap + "/config.json") || !std::filesystem::exists(f32_path) ||
      (!bf16_path.empty() && !std::filesystem::exists(bf16_path)) || prompt_path.empty()) {
    std::printf("muse_golden_test: SKIP (missing snapshot, golden or --prompt)\n");
    return 77;
  }

  const golden::Golden ref(f32_path);
  std::unique_ptr<golden::Golden> twin;
  if (!bf16_path.empty()) twin = std::make_unique<golden::Golden>(bf16_path);
  const std::vector<uint32_t> prompt = read_ids(prompt_path);
  const uint32_t gen = uint32_t(ref.dim("tokens", 1, 0));
  const uint32_t rows = uint32_t(ref.dim("logits", 2, 0));
  const uint32_t vocab = uint32_t(ref.dim("logits", 2, 1));
  CHECK_EQ(rows, prompt.size() + gen);

  l0::Context ctx(0);
  const uint32_t max_len = std::max<uint32_t>(4096, uint32_t(prompt.size()) + gen + 64);
  runtime::muse::MuseEngine eng(ctx, snap, max_len, /*taps=*/!prefill, w4a8, deterministic);
  CHECK_EQ(vocab, eng.desc().vocab);

  uint32_t got = 0;
  std::vector<uint16_t> last_prompt_taps;
  if (prefill) {
    got = eng.prefill(prompt);
  } else {
    for (uint32_t i = 0; i < prompt.size(); ++i) got = eng.step(prompt[i], i);
    last_prompt_taps = eng.taps();
  }

  // Diagnostic: per-layer residual tap cosine at the last prompt row (decode path).
  if (!last_prompt_taps.empty() && ref.has("resid.L0")) {
    const uint32_t H = eng.desc().hidden;
    uint32_t low = 0;
    double min_cos = 1.0;
    uint32_t min_l = 0;
    for (uint32_t l = 0; l < eng.desc().layers; ++l) {
      const std::string key = "resid.L" + std::to_string(l);
      if (!ref.has(key)) continue;
      const uint16_t* e_row = last_prompt_taps.data() + size_t(l + 1) * H;
      const double c = (ref.info(key).dtype == "F32")
                           ? f32_bf16_cos(ref.f32(key, size_t(prompt.size()) * H) + size_t(prompt.size() - 1) * H,
                                          e_row, H)
                           : bf16_cos(ref.bf16(key, size_t(prompt.size()) * H) + size_t(prompt.size() - 1) * H,
                                      e_row, H);
      if (c < min_cos) {
        min_cos = c;
        min_l = l;
      }
      if (c < golden::kBar) {
        ++low;
        std::printf("  tap %s cos=%.6f **LOW**\n", key.c_str(), c);
      }
    }
    std::printf("  residual taps: %u layers, min cos=%.6f (L%u), %u below %.3f\n", eng.desc().layers, min_cos, min_l,
                low, golden::kBar);
  }

  const float* ref_lg = ref.f32("logits", size_t(rows) * vocab);
  const float* twin_lg = twin ? twin->f32("logits", size_t(rows) * vocab) : ref_lg;
  const int32_t* ref_tok = ref.i32("tokens", gen);
  golden::NearMiss rule;
  uint32_t exact = 0;
  double min_lcos = 1.0;
  std::vector<float> eng_row(vocab);
  for (uint32_t step = 0; step < gen; ++step) {
    eng.read_logits(eng_row);
    const size_t off = size_t(prompt.size() - 1 + step) * vocab;
    const float* j_row = ref_lg + off;
    const float* t_row = twin_lg + off;
    const double lcos = golden::row_cos(j_row, eng_row.data(), vocab);
    min_lcos = std::min(min_lcos, lcos);
    if (got == uint32_t(ref_tok[step])) ++exact;
    rule.add(step, j_row, got, eng_row.data(), t_row, vocab, vocab, "Muse");
    // Teacher-force the reference's token BEFORE advancing so later rows stay in the reference context.
    const uint32_t feed = uint32_t(ref_tok[step]);
    if (step + 1 < gen) got = eng.step(feed, uint32_t(prompt.size()) + step);
    if (feed == 200001u || feed == 200008u) break;
  }

  // Read back and assert launched kernels (docs/14-golden-gate.md).
  const auto& launched = eng.launched_kernels();
  std::printf("  launched kernels (%zu entries):", launched.size());
  for (const std::string& k : launched) std::printf(" %s", k.c_str());
  std::printf("\n");
  CHECK(!launched.empty());
  CHECK(launched.count("muse_argmax_stage1_M1:argmax_stage1") == 1);
  CHECK(launched.count("muse_argmax_stage2:argmax_stage2") == 1);
  if (prefill) {
    const bool ran_pf = launched.count("muse_pf_gemm_fq4_A8_B1_S4:muse_pf_gemm_fq4") ||
                        launched.count("pf_gemm_T0_B16_RG8:pf_gemm") ||
                        launched.count("muse_pf_gemm_w4a8_RG8:muse_pf_gemm_w4a8");
    CHECK(ran_pf);
    if (w4a8 && (prompt.size() > 320 || deterministic))
      CHECK(launched.count("muse_pf_gemm_w4a8_RG8:muse_pf_gemm_w4a8") == 1);
  } else {
    CHECK(launched.count("muse_attn_M1_T256_Q32KV2_F:muse_attn_decode") == 1);
  }

  std::printf("  exact=%u/%u, min logit cos=%.6f (%s)\n", exact, gen, min_lcos,
              prefill ? (w4a8 ? "prefill l0-int8" : "prefill l0") : "decode");
  CHECK(rule.verdict("Muse", prefill ? (w4a8 ? "prefill l0-int8" : "prefill l0") : "decode"));
  std::printf("muse_golden_test OK\n");
  return 0;
}
