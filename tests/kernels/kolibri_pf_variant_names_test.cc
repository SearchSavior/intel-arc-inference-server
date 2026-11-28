// The names a Kolibri prefill chunk binds for both attention arms and forms, against the generated table's rows.
// Host only. Also pins the prefill constants the walk and planner share with the kernels.
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/kolibri_kernels.h"
#include "model/kolibri1.h"

int main() {
  namespace kk = kernels::kolibri;
  std::set<std::string> built;
  for (const auto& v : kk::kPrefillVariants) built.emplace(v.name);
  CHECK_EQ(kk::kPfC, 2048u);
  CHECK_EQ(kk::pf_hdr::words(), 400u);
  CHECK(model::Kolibri1Desc::kRing >= kk::kPfC + kk::kWindow - 1 && model::Kolibri1Desc::kRing % kk::kPfKt == 0);
  CHECK_EQ(kk::pf_moe_variant(), std::string("kol_pf_moe_E384_T6_D2560_I512_L256"));
  CHECK_EQ(kk::pf_flash_variant(true), std::string("kol_pf_flash_attn_Q48KV4_W513_R4096"));
  CHECK_EQ(kk::pf_flash_variant(false), std::string("kol_pf_flash_attn_Q48KV4_F"));
  CHECK_EQ(kk::pf_bf16_slab_variant(6144, 2560), std::string("kol_pf_bf16_slab_K6144_N2560"));
  std::set<std::string> bound;
  for (model::KolAttnForm a : {model::KolAttnForm::Int4, model::KolAttnForm::Bf16})
    for (const std::string& v : kk::prefill_variants(a)) bound.insert(v);
  for (const std::string& v : bound)
    if (!built.count(v)) {
      std::fprintf(stderr, "the Kolibri prefill walk binds %s, which the prefill table does not list\n",
                   v.c_str());
      return 1;
    }
  for (const std::string& b : built)
    if (!bound.count(b)) {
      std::fprintf(stderr, "%s is listed in the prefill table but the prefill walk does not bind it\n",
                   b.c_str());
      return 1;
    }
  std::printf("kolibri_pf_variant_names_test OK: %zu bound names, %zu binaries\n", bound.size(), built.size());
  return 0;
}
