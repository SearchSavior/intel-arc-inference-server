// Host-only planner test for Muse Glimmer 1.5 (runtime/muse/muse_sizes.h):
// covers every supported prefill backend (l0 bf16, l0-int8 W4A8), default (--max-len auto) and largest context
// (trained_max_len = 1,048,576), tight-VRAM capacities, refusal messages, and vision headroom.
#include <cstdio>
#include <stdexcept>
#include <string>

#include "check.h"
#include "common/json.h"
#include "model/dflash.h"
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
  // with and without vision headroom, and cleanly size down when the DFlash 2 drafter is also loaded.
  const size_t dflash_bytes = rm::muse_dflash_bytes(d);
  CHECK(dflash_bytes > size_t(1800) << 20 && dflash_bytes < size_t(2600) << 20);
  for (bool pf_w4a8 : {false, true}) {
    for (size_t vbytes : {size_t(0), vision_2g}) {
      const uint32_t auto_len = rm::served_max_len(d, card_32g, reserve, true, 0, pf_w4a8, vbytes);
      CHECK_EQ(auto_len, d.trained_max_len);
      const uint32_t max_len = rm::served_max_len(d, card_32g, reserve, false, d.trained_max_len, pf_w4a8, vbytes);
      CHECK_EQ(max_len, d.trained_max_len);
      const rm::Sizes s = rm::sizes(d, max_len, pf_w4a8);
      CHECK(s.total() <= card_32g - reserve - vbytes);
      // With DFlash 2 drafter (+ optional vision) on one 32 GB B70: auto still fits > 1M (or >= 800k with vision).
      const uint32_t df_len = rm::served_max_len(d, card_32g, reserve, true, 0, pf_w4a8, vbytes, dflash_bytes);
      CHECK(df_len >= 800000u && df_len <= d.trained_max_len);
      CHECK(rm::sizes(d, df_len, pf_w4a8).total() <= card_32g - reserve - vbytes - dflash_bytes);
    }
    // l0-int8 uses less prefill scratch than l0 (no 531 MB pf_w_).
    CHECK(rm::sizes(d, 8192, true).prefill < rm::sizes(d, 8192, false).prefill);
  }

  // Muse DFlash 2 descriptor validation (fractional_q4 g256).
  {
    const std::string cfg = R"({
      "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
      "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 5,
      "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
      "rms_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
      "vocab_size": 202048, "hidden_act": "silu", "attention_bias": false,
      "is_causal": false, "num_target_layers": 52, "sliding_window": 2048,
      "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
      "dflash_config": {"block_size": 16, "mask_token_id": 201818, "target_layer_ids": [1,13,25,37,49],
                        "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16},
      "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256}
    })";
    const model::DFlashDesc df = model::dflash_desc_from_config(common::json::parse(cfg));
    model::check_muse_dflash2(df);
    bool refused = false;
    try {
      model::DFlashDesc bad = df;
      bad.block = 8;
      model::check_muse_dflash2(bad);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    CHECK(refused);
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

  // Multi-slot single-card batching (--max-num-seqs 2, 4, 8) across l0 and l0-int8 with optional vision + DFlash 2.
  for (uint32_t seqs : {2u, 4u, 8u}) {
    const size_t df_s = rm::muse_dflash_bytes(d, seqs);
    for (bool pf_w4a8 : {false, true}) {
      for (size_t vbytes : {size_t(0), vision_2g}) {
        const uint32_t len_plain = rm::served_max_len(d, card_32g, reserve, true, 0, pf_w4a8, vbytes, 0, seqs);
        CHECK(len_plain >= 200000u && len_plain <= d.trained_max_len);
        CHECK(rm::sizes(d, len_plain, pf_w4a8, seqs).total() <= card_32g - reserve - vbytes);
        const uint32_t len_df = rm::served_max_len(d, card_32g, reserve, true, 0, pf_w4a8, vbytes, df_s, seqs);
        CHECK(len_df >= 150000u && len_df <= d.trained_max_len);
        CHECK(rm::sizes(d, len_df, pf_w4a8, seqs).total() <= card_32g - reserve - vbytes - df_s);
      }
    }
  }

  // Two-card tensor parallel (--parallel tp, tp_world = 2): per-position cost is 13*160 + 512 + 512 = 3,104 B/pos.
  CHECK_EQ(rm::bytes_per_pos(d, 1, 2), size_t(3104));
  // Linearity check: sizes(len) == sizes(0) + len * bytes_per_pos for both l0 and l0-int8 and seqs = 1..8.
  for (uint32_t seqs : {1u, 2u, 4u, 8u}) {
    const size_t df_tp = rm::muse_dflash_bytes(d, seqs, 2);
    for (bool pf_w4a8 : {false, true}) {
      CHECK_EQ(rm::sizes(d, 65536, pf_w4a8, seqs, 2).total(),
               rm::sizes(d, 0, pf_w4a8, seqs, 2).total() + size_t(65536) * rm::bytes_per_pos(d, seqs, 2));
      for (size_t vbytes : {size_t(0), vision_2g}) {
        const uint32_t len_plain = rm::served_max_len(d, card_32g, reserve, true, 0, pf_w4a8, vbytes, 0, seqs, 2);
        CHECK(len_plain >= 500000u && len_plain <= d.trained_max_len);
        if (seqs <= 4u) CHECK_EQ(len_plain, d.trained_max_len);
        CHECK(rm::sizes(d, len_plain, pf_w4a8, seqs, 2).total() <= card_32g - reserve - vbytes);
        const uint32_t len_df = rm::served_max_len(d, card_32g, reserve, true, 0, pf_w4a8, vbytes, df_tp, seqs, 2);
        CHECK(len_df >= 500000u && len_df <= d.trained_max_len);
        if (seqs <= 4u) CHECK_EQ(len_df, d.trained_max_len);
        CHECK(rm::sizes(d, len_df, pf_w4a8, seqs, 2).total() <= card_32g - reserve - vbytes - df_tp);
        // Explicit max_len at trained_max_len when seqs <= 4 must succeed.
        if (seqs <= 4u) {
          CHECK_EQ(rm::served_max_len(d, card_32g, reserve, false, d.trained_max_len, pf_w4a8, vbytes, df_tp, seqs, 2),
                   d.trained_max_len);
        }
      }
    }
  }
  // Tight card under TP=2 (~13 GiB): auto scales cleanly and explicit above fit refuses naming the fit limit.
  const size_t tight_tp = size_t(13000) << 20;
  for (bool pf_w4a8 : {false, true}) {
    const uint32_t fit = rm::served_max_len(d, tight_tp, reserve, true, 0, pf_w4a8, 0, 0, 1, 2);
    CHECK(fit >= 65536u && fit < d.trained_max_len);
    bool refused = false;
    try {
      (void)rm::served_max_len(d, tight_tp, reserve, false, fit + 256, pf_w4a8, 0, 0, 1, 2);
    } catch (const std::runtime_error& e) {
      const std::string msg = e.what();
      refused = msg.find("TP=2") != std::string::npos && msg.find(std::to_string(fit)) != std::string::npos;
    }
    CHECK(refused);
  }

  std::printf("muse_plan_test OK (1M total: 1-card l0 %.2f / l0-int8 %.2f GB, TP=2 l0 %.2f / l0-int8 %.2f GB/card)\n",
              double(rm::sizes(d, d.trained_max_len, false).total()) / 1e9,
              double(rm::sizes(d, d.trained_max_len, true).total()) / 1e9,
              double(rm::sizes(d, d.trained_max_len, false, 1, 2).total()) / 1e9,
              double(rm::sizes(d, d.trained_max_len, true, 1, 2).total()) / 1e9);
  return 0;
}
