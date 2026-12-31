// host only: mqb::media_tower::place - an encoded prompt with its files' rows in place, against transformers' own layout. The cases
// of tests/server/qwen4_mrope_cases.json (tools/oracle/qwen4_mrope_fixture.py: Qwen4MoeModel.get_rope_index over
// prompts with no image, one, a tall one, two, one first and a screenshot-sized one) give the ids, the three positions of
// every token and the rope delta; the axis each of the 32 rotary frequencies takes is the fixture's too (checked here
// against the rule the kernels follow: H at i % 3 == 1 below 33, W at i % 3 == 2 below 30, else T).
// Then: the keys (each file's rows ids from its digest, bit 31 set; the text as it is; the 8 keys before each file
// XORed with 31 bits each of the sha256 of its digest), the rows (each file's at its first token, shared), the same file
// in the same place keyed alike and another apart from 8 positions before it, two one-row files whose digests differ only
// in the last byte keyed apart at each of those 8 positions, a prompt whose pads are not one a file refused; positions
// that are the index, without wrapper ids and with them; the ids alone from the headers; and a prompt with a picture and
// a clip of sound, each at the pad of its kind.
//
// usage: media_place_test <repo root>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "mqb/media_tower/media.h"
#include "server/sha256.h"

namespace {

constexpr uint32_t kPad = 248056, kStart = 248053, kEnd = 248054;

// a made-up image of a grid of patches, 2 x 2 of them a row: rows [n][4] filled with the image's number, the digest its
// number too
mqb::media_tower::Rows image(uint32_t t, uint32_t h, uint32_t w, uint8_t n) {
  mqb::media_tower::Rows im{.grid = {t, h / 2, w / 2}};
  im.digest.fill(n);
  im.bf16 = std::make_shared<const std::vector<uint16_t>>(size_t(im.grid.rows()) * 4, uint16_t(n));
  return im;
}
using Files = std::vector<mqb::media_tower::Rows>;
// `pad` once an image, its rows' positions in the image's grid, or their index between two wrapper ids
mqb::media_tower::Placed grid(const std::vector<uint32_t>& ids, const Files& files, uint32_t pad) {
  return mqb::media_tower::place(ids, files, {mqb::media_tower::Layout{.pad = pad, .positions = mqb::media_tower::Positions::Grid}});
}
mqb::media_tower::Placed by_index(const std::vector<uint32_t>& ids, const Files& files, uint32_t pad,
                    std::pair<uint32_t, uint32_t> wrap = {0, 0}) {
  return mqb::media_tower::place(ids, files, {mqb::media_tower::Layout{.pad = pad, .wrap = wrap}});
}

// `keys` with the window of each image (its first token, its digest) applied: the 8 keys before it (the first 8 when
// it starts sooner) XORed with the words of the sha256 of its digest, bit 31 set
std::vector<uint32_t> windowed(std::vector<uint32_t> keys,
                               const std::vector<std::pair<uint32_t, std::array<uint8_t, 32>>>& images) {
  for (const auto& [at, digest] : images) {
    const std::array<uint8_t, 32> m = server::sha256(digest.data(), digest.size());
    const size_t from = at >= 8 ? at - 8 : 0;
    for (size_t p = from; p < std::min(keys.size(), from + 8); ++p) {
      const uint8_t* w = m.data() + 4 * (p - from);
      const uint32_t word = uint32_t(w[0]) << 24 | uint32_t(w[1]) << 16 | uint32_t(w[2]) << 8 | w[3];
      keys[p] ^= 0x80000000u | (word & 0x7fffffffu);
    }
  }
  return keys;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: media_place_test <repo root>\n");
    return 2;
  }
  std::ifstream file(std::string(argv[1]) + "/tests/server/qwen4_mrope_cases.json");
  CHECK(file.good());
  std::stringstream text;
  text << file.rdbuf();
  const nlohmann::json fixture = nlohmann::json::parse(text.str());
  const uint32_t merge = fixture.at("merge").get<uint32_t>();
  CHECK_EQ(merge, 2U);

  // the frequency axes
  const std::vector<int> axes = fixture.at("axes").get<std::vector<int>>();
  CHECK_EQ(axes.size(), size_t(32));
  for (int i = 0; i < 32; ++i) CHECK_EQ(axes[i], i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0);

  size_t checked = 0;
  for (const nlohmann::json& c : fixture.at("cases")) {
    const std::vector<uint32_t> expanded = c.at("ids").get<std::vector<uint32_t>>();
    std::vector<mqb::media_tower::Rows> images;
    for (const nlohmann::json& g : c.at("grids"))
      images.push_back(image(g[0], g[1], g[2], uint8_t(images.size() + 1)));
    // the prompt as the chat format writes it: one pad an image
    std::vector<uint32_t> ids;
    for (size_t i = 0; i < expanded.size(); ++i)
      if (expanded[i] != kPad || i == 0 || expanded[i - 1] != kPad) ids.push_back(expanded[i]);
    const mqb::media_tower::Placed p = grid(ids, images, kPad);
    CHECK(p.ids == expanded);
    const auto pos = c.at("pos").get<std::vector<std::vector<uint32_t>>>();
    CHECK_EQ(p.pos.size(), expanded.size());
    for (size_t i = 0; i < expanded.size(); ++i)
      for (int a = 0; a < 3; ++a)
        if (p.pos[i][a] != pos[a][i]) {
          std::fprintf(stderr, "%s: token %zu axis %d at %u, transformers' %u\n",
                       c.at("name").get<std::string>().c_str(), i, a, p.pos[i][a], pos[a][i]);
          return 1;
        }
    CHECK_EQ(p.shift, c.at("delta").get<int32_t>());
    // keys and rows
    CHECK_EQ(p.files.size(), images.size());
    std::vector<uint32_t> keys;
    std::vector<std::pair<uint32_t, std::array<uint8_t, 32>>> at;
    for (size_t i = 0; i < p.ids.size(); ++i) {
      if (p.ids[i] != kPad) {
        keys.push_back(p.ids[i]);
        continue;
      }
      if (i == 0 || p.ids[i - 1] != kPad) {
        const size_t k = at.size();
        CHECK_EQ(p.files[k].at, uint32_t(i));
        CHECK(p.files[k].rows.bf16 == images[k].bf16);   // shared, not copied
        at.push_back({uint32_t(i), images[k].digest});
      }
      const uint32_t n = uint32_t(at.size());   // the image's number fills its digest
      keys.push_back(0x80000000u | (n << 24 | n << 16 | n << 8 | n));
    }
    CHECK_EQ(at.size(), images.size());
    CHECK(p.keys == windowed(keys, at));
    ++checked;
  }

  // the same image in the same place: keyed alike; another one apart from the 8 positions before it on
  {
    const std::vector<uint32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, kStart, kPad, kEnd, 11};
    const mqb::media_tower::Placed a = grid(ids, {image(1, 4, 4, 7)}, kPad);
    const mqb::media_tower::Placed same = grid(ids, {image(1, 4, 4, 7)}, kPad);
    const mqb::media_tower::Placed other = grid(ids, {image(1, 4, 4, 9)}, kPad);
    CHECK(a.keys == same.keys);
    CHECK(std::equal(a.keys.begin(), a.keys.begin() + 3, other.keys.begin()));
    for (size_t i = 3; i < a.keys.size() - 2; ++i) CHECK(a.keys[i] != other.keys[i]);
  }
  // one-token images whose digests are equal but for their last byte: the image's own key (its digest's first word)
  // is the same, and each of the 8 keys before it tells them apart
  {
    mqb::media_tower::Rows b = image(1, 2, 2, 7);
    b.digest[31] = 8;
    const std::vector<uint32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, kStart, kPad, kEnd, 11};
    const mqb::media_tower::Placed pa = grid(ids, {image(1, 2, 2, 7)}, kPad);
    const mqb::media_tower::Placed pb = grid(ids, {b}, kPad);
    CHECK(std::equal(pa.keys.begin(), pa.keys.begin() + 3, pb.keys.begin()));
    for (size_t i = 3; i < 11; ++i) CHECK(pa.keys[i] != pb.keys[i] && (pa.keys[i] & 0x80000000u) != 0);
    CHECK(pa.keys[11] == pb.keys[11] && pa.keys[12] == pb.keys[12]);
  }
  // pads and images that do not pair up
  for (const size_t n : {size_t(0), size_t(2)}) {
    bool refused = false;
    try {
      (void)grid({1, kStart, kPad, kEnd},
                                  Files(n, image(1, 2, 2, 1)), kPad);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    CHECK(refused);
  }
  // Inkling 2 Mini: <|content_image|><|unused_200054|><|end_message|> an image part; the pad becomes the image's
  // t * h * w / merge^2 tokens in the ordinary positions - no positions, rows at the first token, keys as above
  {
    constexpr uint32_t kInkPad = 200054, kInkImage = 200005, kInkEnd = 200010, kUser = 200000;
    const std::vector<uint32_t> ids = {7, kUser, kInkImage, kInkPad, kInkEnd, 8, kUser, kInkImage, kInkPad, kInkEnd, 9};
    const mqb::media_tower::Placed p =
        by_index(ids, {image(1, 6, 4, 3), image(1, 4, 4, 5)}, kInkPad);
    // 6 x 4 merged by 2: 3 x 2 = 6 tokens; 4 x 4: 4
    CHECK_EQ(p.ids.size(), ids.size() - 2 + 6 + 4);
    CHECK_EQ(p.keys.size(), p.ids.size());
    CHECK(p.pos.empty());
    CHECK_EQ(p.shift, 0);
    CHECK_EQ(p.files.size(), size_t(2));
    CHECK_EQ(p.files[0].at, 3u);
    CHECK_EQ(p.files[1].at, 13u);   // after the first image's tokens, its end, text, a user token, the marker
    CHECK(*p.files[0].rows.bf16 == *image(1, 6, 4, 3).bf16);
    std::vector<uint32_t> keys;
    for (size_t i = 0; i < p.ids.size(); ++i) {
      const uint32_t n = i < 3 + 6 ? 3 : 5;   // the image's number fills its digest
      keys.push_back(p.ids[i] != kInkPad ? p.ids[i] : 0x80000000u | (n << 24 | n << 16 | n << 8 | n));
    }
    CHECK(p.keys == windowed(keys, {{3, image(1, 6, 4, 3).digest}, {13, image(1, 4, 4, 5).digest}}));
    CHECK(p.ids[3 + 6] == kInkEnd && p.ids[p.files[1].at - 1] == kInkImage);
    // the same digest keys alike (a cache restore past an unchanged image); another digest apart
    const std::vector<uint32_t> text = {1, 2, 3, 4, 5, 6, 7, 8, 9, kInkPad, 10};
    const mqb::media_tower::Placed same = by_index(text, {image(1, 4, 4, 3)}, kInkPad);
    const mqb::media_tower::Placed again = by_index(text, {image(1, 4, 4, 3)}, kInkPad);
    const mqb::media_tower::Placed other = by_index(text, {image(1, 4, 4, 4)}, kInkPad);
    CHECK(same.keys == again.keys);
    CHECK(same.keys[0] == other.keys[0] && same.keys[1] != other.keys[1] && same.keys.back() == other.keys.back());
    // an image of 8 tokens or more carries every word of its digest: token j's key is the word j % 8 (tokens 8 to 15,
    // past the window over the prompt's first 8)
    mqb::media_tower::Rows wide = image(1, 8, 8, 1);
    for (uint8_t i = 0; i < 32; ++i) wide.digest[i] = i;
    const mqb::media_tower::Placed w = by_index({kInkPad}, {wide}, kInkPad);
    CHECK_EQ(w.ids.size(), size_t(16));
    CHECK_EQ(w.keys[8], 0x80000000u | 0x00010203u);
    CHECK_EQ(w.keys[15], 0x80000000u | 0x1c1d1e1fu);
    std::vector<uint32_t> words;
    for (uint32_t j = 0; j < 16; ++j) words.push_back(w.keys[8 + j % 8]);
    CHECK(w.keys == windowed(words, {{0, wide.digest}}));
    for (const size_t n : {size_t(0), size_t(2)}) {
      bool refused = false;
      try {
        (void)by_index({1, kInkImage, kInkPad, kInkEnd},
                                            Files(n, image(1, 2, 2, 1)), kInkPad);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      CHECK(refused);
    }
    ++checked;
  }
  // Muse Glimmer 1.5: one <|patch|> an image part; the pad becomes <|image_start|>, the image's t * h * w / merge^2
  // tokens and <|image_end|> (MuseGlimmerProcessor.replace_image_token) - the markers text ids and keys, the rows at
  // the first token after the start marker, the key window over the 8 keys before it (the start marker's among them)
  {
    constexpr uint32_t kPatch = 200092, kImageStart = 200080, kImageEnd = 200081;
    const std::pair<uint32_t, uint32_t> wrap{kImageStart, kImageEnd};
    const std::vector<uint32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, kPatch, 10, kPatch, 11};
    const std::vector<mqb::media_tower::Rows> images = {image(1, 6, 4, 3), image(1, 4, 4, 5)};
    const mqb::media_tower::Placed p = by_index(ids, images, kPatch, wrap);
    std::vector<uint32_t> want = {1, 2, 3, 4, 5, 6, 7, 8, 9, kImageStart};
    want.insert(want.end(), 6, kPatch);
    want.insert(want.end(), {kImageEnd, 10, kImageStart});
    want.insert(want.end(), 4, kPatch);
    want.insert(want.end(), {kImageEnd, 11});
    CHECK(p.ids == want);
    const std::vector<mqb::media_tower::Probed> headers = {{.grid = {1, 3, 2}}, {.grid = {1, 2, 2}}};
    CHECK(p.ids == mqb::media_tower::place_ids(ids, headers, {mqb::media_tower::Layout{.pad = kPatch, .wrap = wrap}}));   // /tokenize's, from the headers
    CHECK(p.pos.empty());
    CHECK_EQ(p.shift, 0);
    CHECK_EQ(p.files.size(), size_t(2));
    CHECK_EQ(p.files[0].at, 10u);
    CHECK_EQ(p.files[1].at, 19u);
    CHECK(*p.files[0].rows.bf16 == *images[0].bf16);
    CHECK(*p.files[1].rows.bf16 == *images[1].bf16);
    std::vector<uint32_t> keys;
    for (size_t i = 0; i < p.ids.size(); ++i) {
      const uint32_t n = i < 16 ? 3 : 5;
      keys.push_back(p.ids[i] != kPatch ? p.ids[i] : 0x80000000u | (n << 24 | n << 16 | n << 8 | n));
    }
    CHECK(p.keys == windowed(keys, {{10, images[0].digest}, {19, images[1].digest}}));
    // two pictures of one size in the same place: the same ids, keys apart from 8 positions before the first token
    const mqb::media_tower::Placed a = by_index(ids, {image(1, 6, 4, 3), image(1, 4, 4, 5)}, kPatch, wrap);
    const mqb::media_tower::Placed b = by_index(ids, {image(1, 6, 4, 4), image(1, 4, 4, 5)}, kPatch, wrap);
    CHECK(a.ids == b.ids && a.keys == p.keys);
    CHECK(a.keys[0] == b.keys[0] && a.keys[1] == b.keys[1]);
    for (size_t i = 2; i < 16; ++i) CHECK(a.keys[i] != b.keys[i]);   // the window (2 to 9) and the image's 6 tokens
    CHECK(a.keys[16] == b.keys[16]);                                  // <|image_end|>
    ++checked;
  }
  // a picture and a clip in one prompt: the picture's rows in its grid, the clip's behind it one after another between its
  // wrapper ids; the pads in the other order are refused
  {
    constexpr uint32_t kClip = 77, kOpen = 78, kClose = 79;
    mqb::media_tower::Rows clip{.kind = mqb::media_tower::Kind::Audio, .grid = {1, 1, 3}};
    clip.digest.fill(9);
    clip.bf16 = std::make_shared<const std::vector<uint16_t>>(3 * 4, uint16_t(9));
    const mqb::media_tower::Layouts both = {mqb::media_tower::Layout{.pad = kPad, .positions = mqb::media_tower::Positions::Grid},
                                 mqb::media_tower::Layout{.pad = kClip, .wrap = {kOpen, kClose}}};
    const Files files = {image(1, 4, 4, 7), clip};
    const mqb::media_tower::Placed p = mqb::media_tower::place(std::vector<uint32_t>{5, kPad, 6, kClip, 8}, files, both);
    CHECK((p.ids == std::vector<uint32_t>{5, kPad, kPad, kPad, kPad, 6, kOpen, kClip, kClip, kClip, kClose, 8}));
    CHECK((p.pos == std::vector<std::array<uint32_t, 3>>{{0, 0, 0}, {1, 1, 1}, {1, 1, 2}, {1, 2, 1}, {1, 2, 2}, {3, 3, 3},
                                                         {4, 4, 4}, {5, 5, 5}, {6, 6, 6}, {7, 7, 7}, {8, 8, 8}, {9, 9, 9}}));
    CHECK_EQ(p.shift, -2);
    CHECK(p.files.size() == 2 && p.files[0].at == 1 && p.files[1].at == 7);
    bool refused = false;
    try {
      (void)mqb::media_tower::place(std::vector<uint32_t>{5, kClip, 6, kPad, 8}, files, both);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    CHECK(refused);
    // a chunk of positions 2 to 8 takes the picture's last 3 rows and the clip's first 2
    std::vector<std::array<uint32_t, 2>> runs;
    mqb::media_tower::rows_in(&p, 2, 7, 4, [&](uint32_t first, uint32_t rows, std::span<const uint16_t> values) {
      runs.push_back({first, rows});
      CHECK(values.size() == size_t(rows) * 4 && values[0] == (runs.size() == 1 ? 7 : 9));
    });
    CHECK((runs == std::vector<std::array<uint32_t, 2>>{{0, 3}, {5, 2}}));
    ++checked;
  }
  // Mistral 5 Nano: one [IMG] per image expands to h strips of w [IMG] parted by [IMG_BREAK] and followed by [IMG_END];
  // check_rows, span, rows_in across chunk cuts and key_window all account for the break tokens between strips.
  {
    constexpr uint32_t kImg = 10, kBreak = 12, kImgEnd = 13;
    const mqb::media_tower::Layout layout{.pad = kImg, .wrap = {0, kImgEnd}, .row_break = kBreak};
    CHECK_EQ(layout.extra({1, 1, 1}), 1ull);
    CHECK_EQ(layout.extra({1, 3, 2}), 3ull);
    const std::vector<uint32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, kImg, 20, kImg, 21};
    // 6 x 4 patches merged by 2 -> 3 x 2 = 6 tokens; 2 x 2 merged by 2 -> 1 x 1 = 1 token
    const Files images = {image(1, 6, 4, 3), image(1, 2, 2, 5)};
    const mqb::media_tower::Placed p = mqb::media_tower::place(ids, images, {layout});
    const std::vector<uint32_t> want = {
        1, 2, 3, 4, 5, 6, 7, 8, 9,
        kImg, kImg, kBreak, kImg, kImg, kBreak, kImg, kImg, kImgEnd,
        20, kImg, kImgEnd, 21,
    };
    CHECK(p.ids == want);
    const std::vector<mqb::media_tower::Probed> headers = {{.grid = {1, 3, 2}}, {.grid = {1, 1, 1}}};
    CHECK(p.ids == mqb::media_tower::place_ids(ids, headers, {layout}));
    CHECK(p.pos.empty());
    CHECK_EQ(p.shift, 0);
    CHECK_EQ(p.files.size(), size_t(2));
    CHECK_EQ(p.files[0].at, 9u);
    CHECK_EQ(p.files[0].row_width, 2u);
    CHECK_EQ(p.files[0].span(4), 8ull);   // 6 image rows + 2 [IMG_BREAK]
    CHECK_EQ(p.files[1].at, 19u);
    CHECK_EQ(p.files[1].row_width, 1u);
    CHECK_EQ(p.files[1].span(4), 1ull);
    mqb::media_tower::check_indexed(p, 4, "mistral5: ");
    std::vector<uint32_t> keys;
    for (size_t i = 0; i < p.ids.size(); ++i) {
      const uint32_t n = i < 18 ? 3 : 5;
      keys.push_back(p.ids[i] != kImg ? p.ids[i] : 0x80000000u | (n << 24 | n << 16 | n << 8 | n));
    }
    CHECK(p.keys == windowed(keys, {{9, images[0].digest}, {19, images[1].digest}}));
    // a chunk from pos 10 to 16 skips the two [IMG_BREAK] positions (11 and 14) and delivers the right row slices
    std::vector<std::array<uint32_t, 3>> runs;
    mqb::media_tower::rows_in(&p, 10, 7, 4, [&](uint32_t first, uint32_t rows, std::span<const uint16_t> values) {
      runs.push_back({first, rows, uint32_t(values.size())});
      CHECK_EQ(values[0], uint16_t(3));
    });
    // pos 10: strip 0 row 1 (1 row); pos 11: break; pos 12..13: strip 1 (2 rows); pos 14: break; pos 15..16: strip 2 (2 rows)
    CHECK((runs == std::vector<std::array<uint32_t, 3>>{{0, 1, 4}, {2, 2, 8}, {5, 2, 8}}));
    // rows_in across both images
    runs.clear();
    mqb::media_tower::rows_in(&p, 16, 5, 4, [&](uint32_t first, uint32_t rows, std::span<const uint16_t> values) {
      runs.push_back({first, rows, uint32_t(values[0])});
    });
    CHECK((runs == std::vector<std::array<uint32_t, 3>>{{0, 1, 3}, {3, 1, 5}}));
    // check_rows refuses a malformed row_width or overlap across the strip span
    {
      mqb::media_tower::Placed bad = p;
      bad.files[0].row_width = 4;   // 6 rows not divisible by 4
      bool refused = false;
      try {
        (void)mqb::media_tower::check_rows(bad, 4, "mistral5: ");
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      CHECK(refused);
    }
    {
      mqb::media_tower::Placed overlap = p;
      overlap.files[1].at = 16;   // inside files[0]'s span [9, 17)
      bool refused = false;
      try {
        (void)mqb::media_tower::check_rows(overlap, 4, "mistral5: ");
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      CHECK(refused);
    }
    ++checked;
  }
  std::printf("media_place_test: %zu prompts laid out as transformers lays them out\n", checked);
  return 0;
}
