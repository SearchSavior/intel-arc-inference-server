// Every binary Qwen3.8's tensor-parallel lists bind (runtime::tp_decode_names: decode, MTP verify and draft, tap
// verify; runtime::tp_prefill_names: the prompt pass) is compiled, and every row of the tp kernel table
// (kernels::tp::kVariants) is bound by them or is a named exception. Host only (names, no device).
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <string>

#include "check.h"
#include "kernels/kernels.h"
#include "kernels/tp_kernels.h"
#include "kernels/tp_variants.h"
#include "runtime/tp_names.h"

int main() {
  std::set<std::string> built;
  for (const kernels::Variant& v : kernels::tp::kVariants) built.emplace(v.name);
  // Rows no tp list binds, and why.
  const std::map<std::string, const char*> unbound = [] {
    std::map<std::string, const char*> u;
    for (unsigned M = 1; M <= 8; ++M)
      for (unsigned rank = 0; rank < 2; ++rank)
        u.emplace("tp_cross_M" + std::to_string(M) + "_K5120_G20_S4_F_T1_R" + std::to_string(rank),
                  "tp_kernels_test's stress: the trailer layout before 2026-11-14, against the production crossing");
    for (const char* k : {"3072", "8704"})
      u.emplace(std::string("gemv_M1_K") + k + "_N5120_S4_L0",
                "tp_fold_send_test's control: the folded lists bind the linear with tp_send as its tail");
    for (const char* kv : {"", "_KV8"})
      u.emplace(std::string("attn_verify_dpas_M8_T32_Q12KV2") + kv,
                "a probe's: 32 key blocks at 8 rows (CaptureOptions::probe_attn_tgt); the lists bind 8 there");
    u.emplace("pf_gdn_scan_GK8V24", "qwen4exp_pf_gdn_bundle_test's plain walk, the bitwise reference of the _OB scans");
    return u;
  }();

  const std::set<std::string>& decode = runtime::tp_decode_names();
  const std::set<std::string>& prefill = runtime::tp_prefill_names();
  int bad = 0;
  for (const std::set<std::string>* names : {&decode, &prefill})
    for (const std::string& n : *names)
      if (!std::ifstream(kernels::path(n)).good()) {
        std::fprintf(stderr, "the tp lists bind %s, which is missing from the kernel directory\n", n.c_str());
        ++bad;
      }
  for (const std::string& b : built)
    if (!decode.contains(b) && !prefill.contains(b) && !unbound.contains(b)) {
      std::fprintf(stderr, "%s is a row of the tp kernel table but no tp list binds it\n", b.c_str());
      ++bad;
    }
  for (const auto& [n, why] : unbound)
    if (decode.contains(n) || prefill.contains(n)) {
      std::fprintf(stderr, "%s is listed as unbound (%s) but a tp list binds it\n", n.c_str(), why);
      ++bad;
    }
  CHECK_EQ(bad, 0);
  // A few names spelled out, so a change in a helper is seen here and not only as a missing file on the cards.
  for (const char* n : {"tp_cross_M1_K5120_G20_S2_X_R1", "tp_cross_M4_K5120_G20_S4_F_R0", "gdn_step_M1_GK8V24",
                        "gdn_step_slots_M3_GK8V24", "gdn_step_slots_M8_N8_GK8V24", "attn_v2_M8_T8_Q12KV2_KV8",
                        "attn_verify_dpas_M8_T8_Q12KV2", "tp_argmax_M1_N124160_U123917_B124160",
                        "draft_prob_N124160_U123917", "gemv_M1_K8704_N5120_S4_L0_TF", "prep_silu_mul_M1_I8704",
                        "attn_prep_M1_Q12KV2_PG2048", "attn_verify_dpas_M8_T8_Q12KV2_KV8_PG2048", "gdn_step_rows_M8_GK8V24",
                        "attn_v2_M5_T32_Q12KV2_KV8_ROWS_PG2048", "attn_prep_M3_S1_ROWS_PG2048"})
    CHECK(decode.contains(n));
  for (const char* n : {"pf_tp_res_fold_K5120_G20", "pf_gdn_scan_GK8V24_OB_V16", "pf_flash_attn_kv8_raw_split_own_Q12KV2",
                        "pf_dequant_slab_K8704_N5120_L0_BS"})
    CHECK(prefill.contains(n));
  std::printf("qwen38_tp_names_test OK: %zu decode and %zu prompt-pass names bound, %zu tp table rows (%zu unbound by "
              "name)\n",
              decode.size(), prefill.size(), built.size(), unbound.size());
  return 0;
}
