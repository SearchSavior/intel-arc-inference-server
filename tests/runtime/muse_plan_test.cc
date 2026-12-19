// Host-only planner test for Muse Glimmer 1.5 (runtime/muse/muse_sizes.h):
// covers every supported prefill backend (l0 bf16, l0-int8 W4A8), default (--max-len auto) and largest context
// (trained_max_len = 1,048,576), tight-VRAM capacities, refusal messages, and vision headroom.
#include <cstdio>
#include <stdexcept>
#include <string>

#include "check.h"
#include "model/muse15.h"
#include "runtime/muse/muse_sizes.h"

int main() {
  namespace rm = runtime::muse;
  const model::Muse15Desc& d = model::muse15();
  const size_t reserve = size_t(2500) << 20;      // 2.5 GiB
  const size_t card_32g = size_t(32650) << 20;    // Arc Pro B70 usable VRAM
  const size_t vision_2g = size_t(2200) << 20;    // vision tower + scratch headroom

  // Per-position cost: 13 * 320 (global 4-bit KV) + 1024 (widened bf16 K/V) + 512 (RoPE) = 5,696 B/pos.
  CHECK_EQ(rm::bytes_per_pos(d), size_t(5696));

  // Both prefill backends (l0 bf16 and l0-int8 W4A8) must fit default auto and trained_max_len on a 32 GB B70,
  // with and without vision headroom.
  for (bool pf_w4a8 : {false, true}) {
    for (size_t vbytes : {size_t(0), vision_2g}) {
      const uint32_t auto_len = rm::served_max_len(d, card_32g, reserve, true, 0, pf_w4a8, vbytes);
      CHECK_EQ(auto_len, d.trained_max_len);
      const uint32_t max_len = rm::served_max_len(d, card_32g, reserve, false, d.trained_max_len, pf_w4a8, vbytes);
      CHECK_EQ(max_len, d.trained_max_len);
      const rm::MuseSizes s = rm::sizes(d, max_len, pf_w4a8);
      CHECK(s.total() <= card_32g - reserve - vbytes);
    }
    // l0-int8 uses less prefill scratch than l0 (no 531 MB pf_w_).
    CHECK(rm::sizes(d, 8192, true).prefill < rm::sizes(d, 8192, false).prefill);
  }

  // Tight card (~19.5 GiB): auto scales down below trained_max_len cleanly; explicit above fit refuses cleanly.
  const size_t tight = size_t(19500) << 20;
  for (bool pf_w4a8 : {false, true}) {
    const uint32_t fit = rm::served_max_len(d, tight, reserve, true, 0, pf_w4a8, 0);
    CHECK(fit >= 65536u && fit < d.trained_max_len);
    CHECK_EQ(fit % rm::kMaxLenQuantum, 0u);
    bool refused = false;
    try {
      (void)rm::served_max_len(d, tight, reserve, false, fit + 256, pf_w4a8, 0);
    } catch (const std::runtime_error& e) {
      refused = std::string(e.what()).find(std::to_string(fit)) != std::string::npos;
    }
    CHECK(refused);
  }

  // Card too small even for fixed weights: fit == 0 and auto refuses cleanly.
  CHECK_EQ(rm::max_len_that_fits(d, size_t(16000) << 20, reserve, false), 0u);
  bool refused_small = false;
  try {
    (void)rm::served_max_len(d, size_t(16000) << 20, reserve, true, 0, true);
  } catch (const std::runtime_error&) {
    refused_small = true;
  }
  CHECK(refused_small);

  std::printf("muse_plan_test OK (1M total: l0 %.2f GB, l0-int8 %.2f GB)\n",
              double(rm::sizes(d, d.trained_max_len, false).total()) / 1e9,
              double(rm::sizes(d, d.trained_max_len, true).total()) / 1e9);
  return 0;
}
