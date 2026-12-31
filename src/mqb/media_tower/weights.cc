#include "mqb/media_tower/weights.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "mqb/loader/load.h"

namespace mqb::media_tower {

loader::Table table_over(std::shared_ptr<const loader::Checkpoint> checkpoint, std::initializer_list<std::string_view> prefixes) {
  constexpr std::string_view kModel = "model.", kOther = "other/";
  loader::Table t(std::move(checkpoint), {});
  t.rename([&](std::string_view name) {
    const bool own = std::ranges::any_of(prefixes, [&](std::string_view p) { return name.starts_with(p); });
    if (!own) return std::string(kOther) + std::string(name);
    return std::string(name.starts_with(kModel) ? name.substr(kModel.size()) : name);
  });
  t.skip(std::string(kOther) + "*", "not this tower's");
  return t;
}

void fill(loader::Table& table, l0::Context& card, std::string_view name) {
  loader::Table* const tables[] = {&table};
  l0::Context* const cards[] = {&card};
  loader::load(tables, cards, {.name = std::string(name), .cache = {}});
}

}  // namespace mqb::media_tower
