#pragma once
// Mistral 5 Nano's Pixtral vision tower on one card: a bf16 ViT of 30 layers (hidden 2048, 16 heads of 128, RMSNorm
// 1e-5, interleaved 2D axial RoPE, full bidirectional attention over the image, SwiGLU MLP of 6144), pre-projector
// RMSNorm, 2 x 2 channel-interleaved patch merge (8192 -> 2048) and a two-layer GELU adapter to the text model's width
// (2048 -> 3072 -> 3072), with no biases anywhere.
#include <cstdint>
#include <memory>
#include <string>

#include "kernels/media/kernels.h"
#include "mqb/media_tower/image/desc.h"
#include "mqb/media_tower/units.h"

namespace model::mistral5 {

namespace img = mqb::media_tower::image;

struct TowerDesc : img::Desc {
  uint32_t image_token_id = 10;
  uint32_t image_break_token_id = 12;
  uint32_t image_end_token_id = 13;
  uint32_t max_image_size = 1540;
  bool gelu_tanh = true;
  bool operator==(const TowerDesc&) const = default;
};
// What its kernels (media_tower_pixtral, media_flash_attn_hd128) are compiled for.
inline constexpr mqb::media_tower::ImageBuilt kBuilt{.width = 2048, .heads = kernels::media::kHeads, .merge = kernels::media::kMerge};

// The settings' tower with what only the checkpoint says; throws naming a field of params.json that is another tower's.
TowerDesc tower_desc(const std::string& dir, const mqb::media_tower::ImageTower& tower);
// The checkpoint holds this tower: params.json's vision_encoder and the tensors' names.
bool has_tower(const std::string& dir);

// The card memory for pictures of up to `patches` patches, and the tower that makes them.
mqb::media_tower::Tower::Memory tower_memory(const TowerDesc& d, uint32_t patches);
std::unique_ptr<mqb::media_tower::Tower> make_tower(l0::Context& card, const std::string& dir, const TowerDesc& d,
                                                    uint32_t patches);

}  // namespace model::mistral5
