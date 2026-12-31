#pragma once
// What Mistral 5's plug-in takes of its settings (model/limits.h).
#include <array>

#include "model/limits.h"
#include "model/mistral5/tower.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::mistral5 {

// The widest prompt chunk the scratch is planned for: a launch of the experts' second product writes under 4 GiB.
inline constexpr uint32_t kPromptRowsMost = 8192;

inline constexpr std::array kDrafters{mqb::speculation::kDFlash2, mqb::speculation::kMtp};

inline constexpr Limits kLimits = limits_of({
    .least_cards = 2,
    .rows = kPromptRowsMost,
    .joined = true,
    .trees = true,
    .activation = Forms<Ending>(Ending::Behind, Ending::Within),
    .sum = Forms<Ending>(Ending::Behind, Ending::Within),
    .reads = Forms<Read>(Read::ChoiceRows, Read::ChoiceTops, Read::DeltaBlocks, Read::LaidRows),
    .drafters = kDrafters,
    .towers = {.image = kBuilt},
    .experts = {.ahead = mqb::experts::kAheadBuffers, .cpu = true},
});

}  // namespace model::mistral5
