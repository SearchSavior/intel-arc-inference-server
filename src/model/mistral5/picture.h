#pragma once
// Host-side image preprocessing for Mistral 5 Nano's Pixtral vision tower (mistral-common's ImageEncoder): downscale the
// longest side to max_image_size (1540) if larger, round each side up to a multiple of patch_size * merge_size (28),
// resize RGB float32 with area interpolation (cv2.INTER_AREA), rescale by 1/255 and normalize with CLIP statistics, then
// cut into raster (grid_h, grid_w) patches of [3][patch_size][patch_size] bf16 (588 values a patch).
#include <climits>
#include <cstdint>
#include <string>

#include "mqb/media_tower/image/decode.h"

namespace model::mistral5 {

namespace img = mqb::media_tower::image;

struct Mistral5ProcessorConfig {
  uint32_t patch_size = 14;
  uint32_t merge_size = 2;
  uint32_t max_image_size = 1540;
  float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  float std[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  uint32_t tile() const { return patch_size * merge_size; }
  uint32_t max_tokens() const {
    const uint32_t side = (max_image_size - 1) / tile() + 1;
    return side * side;
  }
};

// Reads <snapshot_dir>/params.json's vision_encoder block. Throws std::runtime_error on missing or unsupported fields.
Mistral5ProcessorConfig mistral5_processor_config(const std::string& snapshot_dir);

// Patch grid {1, rows * merge_size, cols * merge_size} for a height x width image, capped by
// min(cfg.max_tokens(), max_tokens). Throws std::invalid_argument, naming the size and the tokens, for a picture over
// the cap.
img::PatchGrid mistral5_patch_grid(uint32_t height, uint32_t width, const Mistral5ProcessorConfig& cfg,
                                   uint32_t max_tokens = UINT32_MAX);

// Resizes (area in float32), rescales by 1/255, normalizes and patchifies `image` into bf16
// [grid_h * grid_w][3 * patch_size * patch_size] in raster patch order. Throws as mistral5_patch_grid does, before
// anything is resized, and std::bad_alloc.
img::Patches preprocess_mistral5(const img::Image& image, const Mistral5ProcessorConfig& cfg,
                                 uint32_t max_tokens = UINT32_MAX);

// The host memory preprocess_mistral5 holds at its peak for a height x width picture cut into `grid`, the picture included.
uint64_t mistral5_preprocess_bytes(uint32_t height, uint32_t width, const img::PatchGrid& grid,
                                   const Mistral5ProcessorConfig& cfg);

}  // namespace model::mistral5
