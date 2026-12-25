#pragma once
// Measured 15-position x 9-bin calibration prior for Muse Glimmer 1.5's DFlash 2 drafter
// (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) over 1,902 real coding, reasoning and tool-call anchor positions
// across 30k..474k context depth. Each cell holds {accepted / tested, tested} for draft position i (0..14) and
// selector probability bin b (0..8); cells with fewer than DraftCalib::kSeedMinN (20) samples fall back to the
// drafter's stated probability. Leave-one-turn-out cross-validated with weight 30.0: +6.9% aggregate decode t/s on
// TP=2 (+10.4% at 260k reasoning, +19.9% at 474k reasoning, +2.0% on 131k tool calls) and +5.4% on 1-card.
#include "server/step_k.h"

namespace server {

inline constexpr DraftCalib::WideSeedTable kMuseDflash2CalibSeed{{
    // position 0
    {0.108108f, 37u}, {0.427419f, 124u}, {0.555556f, 171u}, {0.727273f, 99u}, {0.756303f, 119u}, {0.828947f, 76u}, {0.936709f, 79u}, {0.896552f, 87u}, {0.996396f, 1110u},
    // position 1
    {0.027027f, 37u}, {0.302752f, 109u}, {0.485915f, 142u}, {0.531250f, 64u}, {0.709677f, 93u}, {0.857143f, 70u}, {0.847222f, 72u}, {0.939024f, 82u}, {0.994824f, 966u},
    // position 2
    {0.107143f, 28u}, {0.313953f, 86u}, {0.431579f, 95u}, {0.642857f, 42u}, {0.741379f, 58u}, {0.791667f, 48u}, {0.816327f, 49u}, {0.907692f, 65u}, {0.993266f, 891u},
    // position 3
    {0.200000f, 15u}, {0.183673f, 49u}, {0.525424f, 59u}, {0.592593f, 27u}, {0.725806f, 62u}, {0.785714f, 28u}, {0.851064f, 47u}, {0.981481f, 54u}, {0.991484f, 822u},
    // position 4
    {0.076923f, 13u}, {0.333333f, 33u}, {0.525000f, 40u}, {0.571429f, 21u}, {0.609756f, 41u}, {0.812500f, 32u}, {0.900000f, 30u}, {0.960784f, 51u}, {0.989651f, 773u},
    // position 5
    {0.222222f, 9u}, {0.263158f, 19u}, {0.487805f, 41u}, {0.578947f, 19u}, {0.629630f, 27u}, {0.782609f, 23u}, {0.888889f, 27u}, {0.888889f, 45u}, {0.994498f, 727u},
    // position 6
    {0.250000f, 4u}, {0.363636f, 22u}, {0.423077f, 26u}, {0.615385f, 13u}, {0.684211f, 19u}, {0.761905f, 21u}, {0.958333f, 24u}, {0.882353f, 34u}, {0.992826f, 697u},
    // position 7
    {0.000000f, 2u}, {0.461538f, 13u}, {0.500000f, 24u}, {0.545455f, 11u}, {1.000000f, 11u}, {0.714286f, 21u}, {0.909091f, 22u}, {0.903226f, 31u}, {0.989505f, 667u},
    // position 8
    {0.000000f, 2u}, {0.416667f, 12u}, {0.529412f, 17u}, {0.800000f, 10u}, {0.687500f, 16u}, {0.823529f, 17u}, {0.857143f, 21u}, {0.956522f, 23u}, {0.987500f, 640u},
    // position 9
    {0.000000f, 0u}, {0.416667f, 12u}, {0.470588f, 17u}, {0.500000f, 6u}, {0.714286f, 14u}, {0.727273f, 11u}, {0.965517f, 29u}, {0.863636f, 22u}, {0.986842f, 608u},
    // position 10
    {0.000000f, 1u}, {0.200000f, 10u}, {0.647059f, 17u}, {0.700000f, 10u}, {0.800000f, 10u}, {0.666667f, 15u}, {0.944444f, 18u}, {0.857143f, 21u}, {0.987910f, 579u},
    // position 11
    {0.000000f, 0u}, {0.300000f, 10u}, {0.642857f, 14u}, {0.777778f, 9u}, {0.750000f, 8u}, {0.916667f, 12u}, {0.800000f, 20u}, {0.909091f, 22u}, {0.989091f, 550u},
    // position 12
    {0.000000f, 2u}, {0.285714f, 7u}, {0.666667f, 12u}, {0.615385f, 13u}, {0.545455f, 11u}, {0.888889f, 9u}, {1.000000f, 13u}, {0.920000f, 25u}, {0.988550f, 524u},
    // position 13
    {0.000000f, 1u}, {0.333333f, 6u}, {0.666667f, 12u}, {0.750000f, 12u}, {0.812500f, 16u}, {0.750000f, 8u}, {0.888889f, 18u}, {0.923077f, 26u}, {0.989733f, 487u},
    // position 14
    {0.000000f, 1u}, {0.200000f, 5u}, {0.640000f, 25u}, {0.500000f, 6u}, {0.777778f, 9u}, {1.000000f, 16u}, {0.941176f, 17u}, {1.000000f, 22u}, {0.986928f, 459u},
}};

}  // namespace server
