#include "model/mistral5/picture.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "common/bf16.h"
#include "common/parallel_for.h"
#include "mqb/media_tower/config.h"
#include "mqb/media_tower/image/resize.h"
#include "mqb/media_tower/image/units.h"

namespace model::mistral5 {
namespace {

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument(what); }

}  // namespace

Mistral5ProcessorConfig mistral5_processor_config(const std::string& snapshot_dir) {
  const mqb::media_tower::Config v = mqb::media_tower::Config::of(snapshot_dir, "vision_encoder");
  v.number("num_channels", 3);
  Mistral5ProcessorConfig cfg;
  cfg.patch_size = v.width("patch_size", cfg.patch_size);
  cfg.merge_size = v.width("spatial_merge_size", cfg.merge_size);
  const uint32_t fallback = v.width("image_size", cfg.max_image_size);
  cfg.max_image_size = v.width("max_image_size", fallback);
  return cfg;
}

img::PatchGrid mistral5_patch_grid(uint32_t height, uint32_t width, const Mistral5ProcessorConfig& cfg,
                                   uint32_t max_tokens) {
  if (height == 0 || width == 0) refuse("image has no pixels");
  const uint32_t tile = cfg.tile();
  if (tile == 0 || cfg.max_image_size == 0) refuse("invalid resize parameters");
  uint32_t h = height, w = width;
  const double ratio =
      std::max(double(height) / double(cfg.max_image_size), double(width) / double(cfg.max_image_size));
  if (ratio > 1.0) {
    // Round-half-to-even matches Python's round() in mistral-common's ImageEncoder; clamp to 1 for extreme aspect ratios.
    w = std::max<uint32_t>(1, uint32_t(std::nearbyint(double(width) / ratio)));
    h = std::max<uint32_t>(1, uint32_t(std::nearbyint(double(height) / ratio)));
  }
  const uint32_t rows = (h - 1) / tile + 1;
  const uint32_t cols = (w - 1) / tile + 1;
  const uint32_t cap = std::min(cfg.max_tokens(), max_tokens);
  img::tiles_within(height, width, rows, cols, tile, cap, "a smaller image or raise --vision-max-pixels");
  return {1, rows * cfg.merge_size, cols * cfg.merge_size};
}

img::Patches preprocess_mistral5(const img::Image& image, const Mistral5ProcessorConfig& cfg, uint32_t max_tokens) {
  const img::PatchGrid grid = mistral5_patch_grid(image.height, image.width, cfg, max_tokens);
  const uint32_t p = cfg.patch_size;
  const uint32_t out_h = grid.h * p, out_w = grid.w * p;
  const std::vector<float> rgb = img::resize_area_f32(image, out_h, out_w);

  const size_t plane = size_t(p) * p, dim = 3 * plane;
  img::Patches out;
  out.grid_t = grid.t;
  out.grid_h = grid.h;
  out.grid_w = grid.w;
  out.bf16.resize(size_t(grid.h) * grid.w * dim);

  common::parallel_for(size_t(grid.h) * grid.w, 0, [&](size_t patch) {
    const uint32_t ph = uint32_t(patch / grid.w), pw = uint32_t(patch % grid.w);
    uint16_t* dst = &out.bf16[patch * dim];
    const float* base = &rgb[3 * (size_t(ph) * p * out_w + size_t(pw) * p)];
    for (int c = 0; c < 3; ++c) {
      const float mean = cfg.mean[c], std = cfg.std[c];
      for (uint32_t y = 0; y < p; ++y) {
        uint16_t* row_dst = dst + size_t(c) * plane + size_t(y) * p;
        const float* row_src = base + 3 * size_t(y) * out_w + c;
        for (uint32_t x = 0; x < p; ++x) row_dst[x] = common::f32_to_bf16((row_src[3 * x] / 255.0f - mean) / std);
      }
    }
  }, &img::image_threads());
  out.digest = img::patches_digest(out.grid_t, out.grid_h, out.grid_w, out.bf16);
  return out;
}

uint64_t mistral5_preprocess_bytes(uint32_t height, uint32_t width, const img::PatchGrid& grid,
                                   const Mistral5ProcessorConfig& cfg) {
  const uint64_t in = uint64_t(height) * width;
  const uint64_t out_h = uint64_t(grid.h) * cfg.patch_size, out_w = uint64_t(grid.w) * cfg.patch_size;
  const uint64_t out = out_h * out_w;
  const uint64_t mid = (out_h == height && out_w == width) ? 0 : 12 * uint64_t(height) * out_w;
  const uint64_t resized = 12 * out;   // RGB float32
  const uint64_t patches = 6 * out;    // bf16 [patches][3 * patch * patch]
  return 3 * in + std::max(mid + resized, resized + patches) + (1 << 20);
}

}  // namespace model::mistral5
