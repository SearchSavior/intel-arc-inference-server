// A prompt with its files' rows in place (mqb/media_tower/media.h).
#include <algorithm>
#include <format>
#include <stdexcept>

#include "mqb/media_tower/media.h"
#include "server/sha256.h"

namespace mqb::media_tower {
namespace {

// Row j of a file as the prefix cache matches it: the digest's 32-bit word j % 8 with bit 31 set (outside every
// vocabulary).
uint32_t row_key(const Digest& digest, uint32_t j) {
  const uint8_t* w = digest.data() + 4 * (j % 8);
  return 0x80000000u | ((uint32_t(w[0]) << 24 | uint32_t(w[1]) << 16 | uint32_t(w[2]) << 8 | w[3]) & 0x7fffffffu);
}

// The 8 keys before the file's first row at `at` (the prompt's first 8 when it starts sooner) XORed with the words of
// the sha256 of its digest, bit 31 set: a restore past the file's first row, 8 or more positions into the prompt,
// compares 8 keys that each hold 31 bits of it, whatever the file's rows. A fixed mask a key keeps the keys of
// different text apart.
void key_window(std::vector<uint32_t>& keys, uint32_t at, const Digest& digest) {
  const Digest mask = server::sha256(digest.data(), digest.size());
  const size_t from = at >= 8 ? at - 8 : 0, to = std::min(keys.size(), from + 8);
  for (size_t p = from; p < to; ++p) keys[p] ^= row_key(mask, uint32_t(p - from));
}

// text(id) for each id that is no pad, file(k) at the k-th pad, in order. The pads are one a file, each of its kind.
template <class Files, class Text, class File>
void walk(std::span<const uint32_t> ids, const Files& files, const Layouts& layouts, Text&& text, File&& file) {
  const auto pad = [&](uint32_t id) {
    return std::ranges::any_of(layouts, [&](const Layout& l) { return l.pad != 0 && l.pad == id; });
  };
  if (const size_t pads = size_t(std::ranges::count_if(ids, pad)); pads != files.size())
    throw std::invalid_argument(std::format("the prompt holds {} {} pads for {} files", pads,
                                            files.empty() ? "file" : word(files.front().kind), files.size()));
  size_t k = 0;
  for (const uint32_t id : ids) {
    if (!pad(id)) {
      text(id);
      continue;
    }
    if (const Layout& l = layouts[size_t(files[k].kind)]; id != l.pad)
      throw std::invalid_argument(std::format("the prompt's pad {} is not of its file's kind, {}", k + 1, word(files[k].kind)));
    file(k++);
  }
}

}  // namespace

Placed place(std::span<const uint32_t> ids, std::span<const Rows> files, const Layouts& layouts) {
  const bool grid = std::ranges::any_of(layouts, [](const Layout& l) { return l.positions == Positions::Grid; });
  Placed out;
  uint32_t c = 0, top = 0;   // the running position, the largest given
  const auto row = [&](uint32_t id, uint32_t key, std::array<uint32_t, 3> p) {
    out.ids.push_back(id);
    out.keys.push_back(key);
    if (!grid) return;
    out.pos.push_back(p);
    top = std::max({top, p[0], p[1], p[2]});
  };
  const auto text = [&](uint32_t id) { row(id, id, {c, c, c}), ++c; };
  walk(ids, files, layouts, text, [&](size_t k) {
    const Rows& f = files[k];
    const Layout& l = layouts[size_t(f.kind)];
    if (l.wrap.first != 0) text(l.wrap.first);
    const uint32_t row_width = l.row_break != 0 ? f.grid.w : 0;
    out.files.push_back({uint32_t(out.ids.size()), f, row_width});
    if (l.positions == Positions::Grid) {
      uint32_t j = 0;
      for (uint32_t t = 0; t < f.grid.t; ++t)
        for (uint32_t h = 0; h < f.grid.h; ++h)
          for (uint32_t w = 0; w < f.grid.w; ++w, ++j) row(l.pad, row_key(f.digest, j), {c + t, c + h, c + w});
      c += std::max(f.grid.h, f.grid.w);
    } else if (l.row_break != 0) {
      uint32_t j = 0;
      for (uint32_t h = 0; h < f.grid.h; ++h) {
        for (uint32_t w = 0; w < f.grid.w; ++w, ++j, ++c) row(l.pad, row_key(f.digest, j), {c, c, c});
        if (h + 1 < f.grid.h) text(l.row_break);
      }
    } else {
      for (uint32_t j = 0; j < f.grid.rows(); ++j, ++c) row(l.pad, row_key(f.digest, j), {c, c, c});
    }
    if (l.wrap.second != 0) text(l.wrap.second);
  });
  if (grid && !out.ids.empty()) out.shift = int32_t(int64_t(top) + 1 - int64_t(out.ids.size()));
  for (const Placed::At& f : out.files) key_window(out.keys, f.at, f.rows.digest);
  return out;
}

std::vector<uint32_t> place_ids(std::span<const uint32_t> ids, std::span<const Probed> files, const Layouts& layouts) {
  std::vector<uint32_t> out;
  walk(ids, files, layouts, [&](uint32_t id) { out.push_back(id); }, [&](size_t k) {
    const Layout& l = layouts[size_t(files[k].kind)];
    const Grid& g = files[k].grid;
    if (l.wrap.first != 0) out.push_back(l.wrap.first);
    if (l.row_break != 0) {
      for (uint32_t h = 0; h < g.h; ++h) {
        out.insert(out.end(), g.w, l.pad);
        if (h + 1 < g.h) out.push_back(l.row_break);
      }
    } else {
      out.insert(out.end(), g.rows(), l.pad);
    }
    if (l.wrap.second != 0) out.push_back(l.wrap.second);
  });
  return out;
}

}  // namespace mqb::media_tower
