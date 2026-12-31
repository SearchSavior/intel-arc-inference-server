// Every weight a model computes while it loads (a line's `made`, mqb/loader/line.h), computed once from zeros of the
// tensors' shapes: each reads only tensors its line names, and none that its table skips. Every model's table on one card
// and on two, with its own drafter, and every tower's; no checkpoint and no card. argv: Mistral 5's params.json. The block drafters' tables compute none.
#include <cstdio>
#include <exception>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "model/inkling2/tensors.h"
#include "model/inkling2/tower.h"
#include "model/mistral5/tensors.h"
#include "model/mistral5/tower.h"
#include "model/muse15/tensors.h"
#include "model/muse15/tower.h"
#include "model/qwen38/tensors.h"
#include "model/qwen4/tensors.h"
#include "model/qwen_vision/tower.h"
#include "model/settings.h"
#include "mqb/loader/snapshot.h"
#include "mqb/loader/table.h"
#ifdef B70_LFM3
#include "model/d1/audio.h"
#include "common/json.h"
#include "d1/d1_config.h"
#include "model/d1/card.h"
#include "model/d1/lfm3.h"
#endif

namespace {
using mqb::loader::Fill, mqb::loader::Share, mqb::loader::Table;

std::string at;   // what is planned, for a line of the output
uint32_t tables = 0, computed = 0, failed = 0;

void compute(Table& t) {
  ++tables;
  for (const Fill& f : t.fills()) {
    if (!f.made) continue;
    ++computed;
    std::vector<std::byte> to(f.bytes[0]);
    try {
      f.made(to);
    } catch (const std::exception& e) {
      ++failed;
      std::printf("%s: %s\n", at.c_str(), e.what());
    }
  }
}

// `plan` makes at least one table, and each of them computes something.
template <class F>
void held(const std::string& name, F&& plan) {
  at = name;
  const uint32_t tables_before = tables, computed_before = computed;
  try {
    plan();
  } catch (const std::exception& e) {
    ++failed;
    std::printf("%s: %s\n", name.c_str(), e.what());
    return;
  }
  std::printf("%s: %u tables, %u computed\n", name.c_str(), tables - tables_before, computed - computed_before);
  CHECK(tables > tables_before && computed > computed_before);
}
}  // namespace

int main(int argc, char** argv) {
  CHECK_EQ(argc, 2);
  const model::mistral5::Mistral5Desc mistral5 = model::mistral5::mistral5_desc(mqb::loader::read_json(argv[1]));
  Table::closed = compute;
  constexpr uint32_t kLen = 4096;
  for (const uint32_t cards : {1u, 2u})
    for (uint32_t rank = 0; rank < cards; ++rank) {
      const Share share{rank, cards};
      const std::string on = ", card " + std::to_string(rank) + " of " + std::to_string(cards);
      held("Qwen3.8-27B" + on, [&] {
        model::q38::Weights w;
        (void)model::q38::table_of(w, model::qwen38(), kLen, true, true, share, nullptr);
      });
      for (const model::Qwen4ExpDesc* const d : {&model::qwen4exp(), &model::qwen4_moe()})
        held((d == &model::qwen4exp() ? "Qwen3.8-Flash-Next" : "Qwen4-35B-A3B") + on, [&] {
          model::qwen4::Q4DevicePart w;
          (void)model::qwen4::table_of(w, *d, {.max_len = kLen, .head = true}, mqb::experts::whole(d->layers, d->experts), share, nullptr);
        });
      held("Muse Glimmer 1.5" + on, [&] {
        model::muse::Weights w;
        (void)model::muse::table_of(w, {.d = model::muse15(), .at = {rank, cards}, .max_len = kLen}, nullptr);
      });
      held("Mistral 5" + on, [&] {
        model::mistral5::Weights w;
        (void)model::mistral5::table_of(w, mistral5, true, mqb::experts::whole(mistral5.expert_blocks(), mistral5.experts.count), share, nullptr);
      });
      held("Inkling 2 Mini with its drafter" + on, [&] {
        model::inkling2::Weights w;
        (void)model::inkling2::table_of(w, model::Inkling2Desc{}, true, share, nullptr);
      });
    }
  held("Qwen's image tower", [] { (void)model::qwen_vision::tower_memory({.tower = *model::kQwen38.media.image, .out = 5120}, 4); });
  held("Inkling's image tower", [] { (void)model::inkling2::tower_memory({.tower = *model::kInkling2.media.image, .out = 2304}, 4); });
  held("Muse's image tower", [] {
    model::muse::TowerDesc d;
    d.tower = *model::kMuse15.media.image;
    d.out = 6656;
    d.full_attn.assign(d.tower.layers, true);
    (void)model::muse::tower_memory(d, 4);
  });
  held("Mistral 5's image tower", [] {
    model::mistral5::TowerDesc d;
    d.tower = *model::kMistral5.media.image;
    d.out = 3072;
    (void)model::mistral5::tower_memory(d, 4);
  });
#ifdef B70_LFM3
  for (const bool int8 : {false, true})
    held(int8 ? "d1, the int8 pass" : "d1", [&] {
      (void)model::d1::Card::plan(model::lfm3_desc(common::json::parse(kD1OmniConfig)), int8, 4096);
    });
  held("d1's sound tower", [] {
    model::d1::snd::Desc d{.tower = *model::kD1.media.audio, .out = 2048, .attends = {}};
    for (uint32_t l = 0; l < d.tower.layers; ++l) d.attends.push_back(l % 2 == 1);
    (void)model::d1::sound_memory(d, 7500);
  });
#endif
  CHECK_EQ(failed, 0u);
  std::printf("computed_weights_test OK: %u tables, %u weights\n", tables, computed);
  return 0;
}
