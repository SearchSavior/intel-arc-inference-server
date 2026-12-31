#pragma once
// Mistral 5 Nano's side of pictures (mqb/media_tower/units.h): its processor's sizes and patches (picture.h) and its
// Pixtral vision tower (tower.h). The chat format writes one [IMG] a picture; its rows stand in h strips of w [IMG]
// parted by [IMG_BREAK] and followed by [IMG_END].
#include <memory>

#include "mqb/media_tower/settings.h"
#include "mqb/media_tower/units.h"

namespace model::mistral5 {

// `tower`: the model's settings of it. Null: another kind of file, or a checkpoint without this tower.
std::unique_ptr<mqb::media_tower::Units> media_units(const mqb::media_tower::Ask& ask,
                                                     const mqb::media_tower::ImageTower& tower);

}  // namespace model::mistral5
