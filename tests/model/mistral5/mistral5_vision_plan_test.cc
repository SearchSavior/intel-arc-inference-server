// mistral5_vision_plan_test - Mistral 5 Nano's Pixtral vision tower's sizes, preprocessing and description, host only
// (no card, no checkpoint):
//
//   1. tower_desc reads params.json's vision_encoder, dim and norm_eps as Mistral 5 Nano ships them and refuses, naming
//      the field, each value the Pixtral vision kernels are not built for
//   2. mistral5_patch_grid and preprocess_mistral5 match mistral-common's ImageEncoder grid rounding, float32 INTER_AREA
//      resize, CLIP normalization and raster bf16 patch layout, and refuse images over --vision-max-pixels
//   3. weight_bytes and scratch_bytes match the exact sum of the 30-layer bf16 ViT, pre-projector norm, 2x2 merger,
//      two-layer adapter and scratch across representative patch counts
//   4. media_units over a checkpoint's headers: its memory matches those sums at the largest picture asked, its info
//      names the limits, ids ([IMG], [IMG_BREAK], [IMG_END]) and rows, and a cap below one 28 x 28 token is refused
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#include "check.h"
#include "common/bf16.h"
#include "model/mistral5/media.h"
#include "model/mistral5/picture.h"
#include "model/mistral5/tower.h"
#include "model/settings.h"
#include "mqb/media_tower/image/resize.h"

namespace {
namespace tower_of = model::mistral5;
constexpr mqb::media_tower::ImageTower kTower = *model::kMistral5.media.image;

size_t weight_bytes(const tower_of::TowerDesc& d) { return tower_of::tower_memory(d, 4).weights; }
size_t scratch_bytes(const tower_of::TowerDesc& d, uint32_t patches) { return tower_of::tower_memory(d, patches).scratch; }

std::string write_params(const std::string& vision_encoder, const std::string& top_extra = "") {
  const auto dir = std::filesystem::temp_directory_path() / ("mistral5_vision_plan_" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "params.json") << "{\"dim\": 3072, \"norm_eps\": 1e-05," << top_extra
                                     << " \"vision_encoder\": " << vision_encoder << "}";
  return dir.string() + "/";
}

std::string refusal(const std::string& vision_encoder, const std::string& top_extra = "") {
  try {
    (void)tower_of::tower_desc(write_params(vision_encoder, top_extra), kTower);
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

size_t up256(size_t v) { return (v + 255) / 256 * 256; }
size_t pad32(size_t v) { return (v + 31) / 32 * 32; }
}  // namespace

int main() {
  const std::string shipped =
      "{\"image_token_id\": 10, \"image_break_token_id\": 12, \"image_end_token_id\": 13,"
      " \"intermediate_size\": 6144, \"num_hidden_layers\": 30, \"num_attention_heads\": 16,"
      " \"mm_projector_id\": \"patch_merge\", \"spatial_merge_size\": 2, \"hidden_size\": 2048,"
      " \"num_channels\": 3, \"image_size\": 1540, \"max_image_size\": 1540, \"patch_size\": 14,"
      " \"rope_theta\": 10000.0, \"add_pre_mm_projector_layer_norm\": true,"
      " \"adapter_bias\": false, \"projector_gelu_tanh_approximate\": true}";

  tower_of::TowerDesc built;
  built.tower = kTower;
  built.out = 3072;
  built.image_token_id = 10;
  built.image_break_token_id = 12;
  built.image_end_token_id = 13;
  built.max_image_size = 1540;
  built.gelu_tanh = true;
  CHECK(tower_of::tower_desc(write_params(shipped), kTower) == built);
  CHECK(built.patch_dim() == 588 && built.tile() == 28 && built.merged() == 8192);

  auto with = [&](const std::string& key, const std::string& value) {
    std::string s = shipped;
    const size_t at = s.find("\"" + key + "\":");
    CHECK(at != std::string::npos);
    const size_t from = s.find(':', at) + 1, to = s.find_first_of(",}", from);
    return s.replace(from, to - from, " " + value);
  };
  for (const auto& [key, value] : {std::pair<const char*, const char*>{"num_hidden_layers", "24"},
                                   {"hidden_size", "1024"}, {"num_attention_heads", "8"},
                                   {"intermediate_size", "4096"}, {"patch_size", "16"}, {"spatial_merge_size", "3"},
                                   {"num_channels", "4"}, {"rope_theta", "100000.0"},
                                   {"mm_projector_id", "\"mlp\""}, {"add_pre_mm_projector_layer_norm", "false"},
                                   {"adapter_bias", "true"}, {"projector_gelu_tanh_approximate", "\"yes\""}}) {
    const std::string what = refusal(with(key, value));
    std::printf("  %-34s -> %s\n", key, what.c_str());
    CHECK(what.find(key) != std::string::npos);
  }
  CHECK(refusal(shipped, " \"norm_eps\": 1e-06,").find("norm_eps") != std::string::npos);
  {
    const auto dir =
        std::filesystem::temp_directory_path() / ("mistral5_vision_plan_none_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "params.json") << "{\"dim\": 3072, \"norm_eps\": 1e-05}";
    std::string what;
    try {
      (void)tower_of::tower_desc(dir.string(), kTower);
    } catch (const std::exception& e) {
      what = e.what();
    }
    CHECK(what.find("no vision_encoder") != std::string::npos);
    CHECK(!tower_of::has_tower(dir.string()));
    std::filesystem::remove_all(dir);
  }

  // Image processor grid sizing and preprocessing.
  {
    const tower_of::Mistral5ProcessorConfig cfg = tower_of::mistral5_processor_config(write_params(shipped));
    CHECK_EQ(cfg.patch_size, 14u);
    CHECK_EQ(cfg.merge_size, 2u);
    CHECK_EQ(cfg.max_image_size, 1540u);
    CHECK_EQ(cfg.max_tokens(), 3025u);

    auto grid = [&](uint32_t h, uint32_t w) { return tower_of::mistral5_patch_grid(h, w, cfg); };
    CHECK((grid(1, 1) == mqb::media_tower::image::PatchGrid{1, 2, 2}));
    CHECK((grid(28, 28) == mqb::media_tower::image::PatchGrid{1, 2, 2}));
    CHECK((grid(29, 28) == mqb::media_tower::image::PatchGrid{1, 4, 2}));
    CHECK((grid(1080, 1920) == mqb::media_tower::image::PatchGrid{1, 62, 110}));   // 31 x 55 = 1705 tokens
    CHECK_EQ(grid(1080, 1920).tokens(2), 1705u);
    CHECK((grid(4000, 4000) == mqb::media_tower::image::PatchGrid{1, 110, 110}));  // 55 x 55 = 3025 tokens
    CHECK((grid(10000, 1) == mqb::media_tower::image::PatchGrid{1, 110, 2}));      // extreme aspect ratio clamped to >= 1 px
    bool refused = false;
    try {
      (void)tower_of::mistral5_patch_grid(1080, 1920, cfg, 100);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    CHECK(refused);

    // Uniform-color image: exact CLIP normalization after float32 INTER_AREA resize (both upscale and downscale).
    for (const auto& [h, w] : {std::pair{10u, 10u}, std::pair{56u, 56u}, std::pair{37u, 61u}}) {
      mqb::media_tower::image::Image im{.width = w, .height = h, .rgb = std::vector<uint8_t>(size_t(h) * w * 3)};
      for (size_t i = 0; i < size_t(h) * w; ++i) {
        im.rgb[3 * i + 0] = 64;
        im.rgb[3 * i + 1] = 128;
        im.rgb[3 * i + 2] = 192;
      }
      const mqb::media_tower::image::Patches p = tower_of::preprocess_mistral5(im, cfg);
      const uint16_t want[3] = {common::f32_to_bf16((64.0f / 255.0f - cfg.mean[0]) / cfg.std[0]),
                                common::f32_to_bf16((128.0f / 255.0f - cfg.mean[1]) / cfg.std[1]),
                                common::f32_to_bf16((192.0f / 255.0f - cfg.mean[2]) / cfg.std[2])};
      CHECK_EQ(p.bf16.size(), size_t(p.grid_h) * p.grid_w * 588);
      for (size_t patch = 0; patch < size_t(p.grid_h) * p.grid_w; ++patch)
        for (int c = 0; c < 3; ++c)
          for (size_t k = 0; k < 196; ++k) CHECK_EQ(p.bf16[patch * 588 + size_t(c) * 196 + k], want[c]);
    }
    // Exact 2x2 box average on a 2x downscale via resize_area_f32.
    mqb::media_tower::image::Image box{.width = 4, .height = 4, .rgb = std::vector<uint8_t>(4 * 4 * 3, 0)};
    for (uint32_t y = 0; y < 4; ++y)
      for (uint32_t x = 0; x < 4; ++x)
        box.rgb[3 * (y * 4 + x)] = uint8_t((y < 2 && x < 2) ? 40 : (y < 2) ? 80 : (x < 2) ? 120 : 200);
    const std::vector<float> down = mqb::media_tower::image::resize_area_f32(box, 2, 2);
    CHECK(std::abs(down[0] - 40.0f) < 1e-4f && std::abs(down[3] - 80.0f) < 1e-4f &&
          std::abs(down[6] - 120.0f) < 1e-4f && std::abs(down[9] - 200.0f) < 1e-4f);
  }

  // Exact weight_bytes formula.
  const tower_of::TowerDesc& d = built;
  const size_t H = 2048, qkv = 3 * H, mlp = 6144, mw = 8192, out = 3072, pdk = pad32(588);
  size_t w = 0;
  auto take = [&](size_t bytes) { w += bytes; };
  take(pdk * H * 2);                      // patch_conv
  take(H * 2);                            // ln_pre
  take(64 * 4);                           // inv_freq (head_dim / 2)
  take(std::max({H, out}) * 2);           // zero bias
  take(H * 2);                            // pre_mm_projector_norm
  take(mw * H * 2);                       // patch_merger.merging_layer
  take(H * out * 2);                      // vision_language_adapter.w_in
  take(out * out * 2);                    // vision_language_adapter.w_out
  for (uint32_t l = 0; l < 30; ++l) {
    take(H * 2);                          // attention_norm
    take(H * qkv * 2);                    // wq|wk|wv
    take(H * H * 2);                      // wo
    take(H * 2);                          // ffn_norm
    take(H * (2 * mlp) * 2);              // w1|w3
    take(mlp * H * 2);                    // w2
  }
  CHECK_EQ(weight_bytes(d), w);
  std::printf("weight_bytes %zu (%.1f MiB)\n", weight_bytes(d), double(w) / (1 << 20));

  // Exact scratch_bytes formula across representative patch counts.
  for (uint32_t n : {4u, 6820u, 12100u}) {
    const size_t rows = up256(n), chunk = rows < 2048 ? rows : 2048;
    const size_t merged = up256(n / 4);
    size_t s = 0;
    auto add = [&](size_t bytes) { s += up256(bytes); };
    add(std::max(rows * H, merged * mw) * 2);          // x
    add(rows * H * 2);                                 // xn
    add(size_t(3) * 16 * rows * 128 * 2);              // qkv
    add(0);                                            // slab
    add(chunk * std::max({qkv, 2 * mlp, out}) * 4);    // sums
    add(chunk * std::max(mlp, out) * 2);               // act
    add(chunk * out * 2);                              // out
    add(chunk * pdk * 2);                              // in
    CHECK_EQ(scratch_bytes(d, n), s);
    std::printf("scratch_bytes(%u) %zu (%.1f MiB)\n", n, scratch_bytes(d, n), double(s) / (1 << 20));
  }

  // The units over a checkpoint's params.json + consolidated.safetensors.index.json.
  {
    const std::string dir = write_params(shipped);
    std::ofstream(dir + "consolidated.safetensors.index.json")
        << R"({"weight_map": {"vision_encoder.patch_conv.weight": "consolidated-00003-of-00005.safetensors"}})";
    CHECK(tower_of::has_tower(dir));
    const auto units = [&](uint64_t most) {
      return model::mistral5::media_units({.dir = dir, .served = dir, .bounds = {0, most}}, kTower);
    };
    const auto refused = [&](uint64_t most) {
      try {
        (void)units(most);
      } catch (const std::exception& e) {
        return std::string(e.what());
      }
      return std::string();
    };
    const auto bytes = [&](uint64_t most) {
      const mqb::media_tower::Tower::Memory m = units(most)->memory();
      return m.weights + m.scratch;
    };
    CHECK_EQ(bytes(0), weight_bytes(d) + scratch_bytes(d, 4 * 3025));
    CHECK_EQ(bytes(3025 * 784), bytes(0));
    CHECK_EQ(bytes(784), weight_bytes(d) + scratch_bytes(d, 4));
    const auto u = units(0);
    const mqb::media_tower::Info& info = u->info();
    CHECK(info.kind == mqb::media_tower::Kind::Image && info.width == 3072 && info.run_files == 1 && !info.scales);
    CHECK(info.layout.pad == 10 && info.layout.wrap == std::pair(0u, 13u) && info.layout.row_break == 12);
    CHECK(info.most_rows == 3025 && info.usual_rows == 1705 && info.bounds.most == 3025 * 784);
    CHECK(refused(783).find("--vision-max-pixels 783 is below one image token's 28 x 28 pixels") != std::string::npos);
    std::printf("the units: 1540x1540 %zu B (%.1f MiB)\n", bytes(0), double(bytes(0)) / (1 << 20));
  }

  std::filesystem::remove_all(std::filesystem::temp_directory_path() /
                              ("mistral5_vision_plan_" + std::to_string(::getpid())));
  std::printf("PASS\n");
  return 0;
}
