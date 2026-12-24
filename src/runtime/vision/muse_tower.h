#pragma once
// Muse Glimmer 1.5's vision tower on one card: 50-layer ViT (hidden 1536, 16 heads of 96, LayerNorm 1e-5, exact GELU,
// half-split axial 2D RoPE on (w+1, h+1), 32x32 window / full attention per vision_config.layer_types, bilinear
// zero-padded 32x32 position table), 2x2 channel-interleaved pixel shuffle (6144), 2-layer GELU vision_adapter
// (6144 -> 4096 -> 4096), vision_projection (4096 -> 6656), and weightless perception_emb_norm (RMSNorm eps 1e-5).
// Quantized layer weights stay in their shard-4 int4_affine (gs=32) and int8_symmetric (gs=32) layouts in VRAM
// (~1.66 GB) and dequantize per linear into one reusable 27.5 MB bf16 slab.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kernels/vision/vision_kernels.h"
#include "l0/context.h"

namespace runtime::vision {

struct MuseDesc {
  uint32_t depth = 50, hidden = 1536, heads = kernels::vision::kHeads, head_dim = 96, mlp = 8960;
  uint32_t patch = 14, patch_temporal = 2, merge = kernels::vision::kMerge, in_channels = 3, pos_side = 32;
  uint32_t out_hidden = 6144, proj_hidden = 4096, text_hidden = 6656;
  float rope_theta = 10000.f, eps = 1e-5f, text_rms_eps = 1e-5f;
  std::vector<bool> full_attn;  // length == depth; true = full_attention, false = window_attention
  uint32_t patch_dim() const { return patch_temporal * in_channels * patch * patch; }  // 1176
  uint32_t tile() const { return patch * merge; }                                      // 28
  bool operator==(const MuseDesc&) const = default;
};

// Parses config.json's vision_config + projector/text widths. Throws on missing or incompatible fields.
MuseDesc muse_vision_desc(const std::string& snapshot_dir);

// True if config.json has vision_config.model_type == "muse_glimmer_vision" and shard index holds model.vision_tower.*.
bool has_muse_vision(const std::string& snapshot_dir);

// Exact byte sizes of the two device allocations (weights and scratch for up to max_patches patches).
size_t weight_bytes(const MuseDesc& d);
size_t scratch_bytes(const MuseDesc& d, uint32_t max_patches);

class MuseTower {
 public:
  MuseTower(l0::Context& ctx, const std::string& snapshot_dir, const MuseDesc& d, uint32_t max_patches);
  ~MuseTower();
  MuseTower(const MuseTower&) = delete;
  MuseTower& operator=(const MuseTower&) = delete;

  // Encodes one image: `patches` bf16 [grid_h * grid_w][1176] (from vision::preprocess_muse), grid_t == 1,
  // grid_h and grid_w even (in patches) -> `out` bf16 [(grid_h / 2) * (grid_w / 2)][6656] in host memory.
  void encode(const uint16_t* patches, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, uint16_t* out);

  uint32_t max_patches() const { return max_patches_; }
  double last_ms() const { return last_ms_; }
  size_t device_bytes() const;

 private:
  struct Device;
  std::unique_ptr<Device> dev_;
  uint32_t max_patches_;
  double last_ms_ = 0;
};

}  // namespace runtime::vision
