#include "mqb/prefill/ids.h"

#include <algorithm>
#include <array>
#include <format>
#include <stdexcept>
#include <vector>

namespace mqb::prefill {

std::string refused(std::span<const uint32_t> ids, uint32_t pos, bool last, const media_tower::Placed* media,
                    const Embedding& embedding) {
  if (const auto it = std::ranges::find_if(ids, [&](uint32_t id) { return id >= embedding.vocab; }); it != ids.end())
    return std::format("the prompt's id {} at position {} is outside the vocabulary of {} ids", *it,
                       pos + uint32_t(it - ids.begin()), embedding.vocab);
  if (!last || !media) return {};
  constexpr uint32_t kGroup = 4;
  const uint32_t end = pos + uint32_t(ids.size());
  bool text = true;
  for (const media_tower::Placed::At& r : media->files) {
    if (embedding.hidden == 0) throw std::logic_error("xmx: image rows, and nobody said how many values one has");
    if (r.at < end && end <= r.at + r.span(embedding.hidden)) text = false;
  }
  for (uint32_t t = end / kGroup * kGroup; t < std::min<size_t>(end, media->pos.size()); ++t) {
    const uint32_t p = t + uint32_t(media->shift);
    if (media->pos[t] != std::array<uint32_t, 3>{p, p, p}) text = false;
  }
  return text ? std::string() : "the prompt ends inside an image or right behind it: end it with text";
}

std::string refused(const Run& run, const Room& room, uint32_t vocab) {
  const uint32_t n = uint32_t(run.ids.size());
  if (!run.sets.empty()) {
    if (!room.sets) return "the model reads no rows in sets";
    if (run.sets.size() != n) return std::format("{} rows and the sets of {}", n, run.sets.size());
    // the state's rows, then each set's as one run of rows
    std::vector<int32_t> seen;
    for (uint32_t i = 0; i < n; ++i) {
      const int32_t set = run.sets[i];
      if (set < -1) return std::format("row {} has no set: {}", i, set);
      if (i != 0 && set == run.sets[i - 1]) continue;
      if (set == -1 && i != 0) return std::format("row {} of the state lies behind a set's rows", i);
      if (set != -1) seen.push_back(set);
    }
    std::ranges::sort(seen);
    if (const auto twice = std::ranges::adjacent_find(seen); twice != seen.end())
      return std::format("the rows of set {} are not one run of rows", *twice);
  }
  const Reads& r = run.reads;
  if (!r.any()) return {};
  if (!room.reads) return "the model hands no rows back";
  for (const std::span<const uint32_t> rows : {r.hidden, r.head})
    if (const auto it = std::ranges::find_if(rows, [&](uint32_t row) { return row >= n; }); it != rows.end())
      return std::format("row {} is asked of {} rows", *it, n);
  if (r.prefix > n) return std::format("the first {} rows are asked of {} rows", r.prefix, n);
  if (!r.head_ids.empty() && r.head_ids.size() != r.head.size())
    return std::format("{} rows through the head and the ids of {}", r.head.size(), r.head_ids.size());
  for (const std::span<const uint32_t> ids : r.head_ids)
    if (const auto it = std::ranges::find_if(ids, [&](uint32_t id) { return id >= vocab; }); it != ids.end())
      return std::format("the logit of id {} is asked, outside the vocabulary of {} ids", *it, vocab);
  return {};
}

}  // namespace mqb::prefill
