#include "vision/muse_image.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "common/bf16.h"

namespace {

int fail(const char* msg) {
  std::fprintf(stderr, "FAIL: %s\n", msg);
  return 1;
}

#define CHECK(cond)                                    \
  do {                                                 \
    if (!(cond)) return fail("assertion failed: " #cond); \
  } while (0)

}  // namespace

int main() {
  using namespace vision;

  // 1. smart_resize matches MuseGlimmerImageProcessor across aspect ratios and caps.
  struct ResizeCase {
    uint32_t h, w, cap, want_h, want_w;
  };
  const ResizeCase cases[] = {
      {28, 28, 4096, 28, 28},
      {10, 10, 4096, 28, 28},
      {1080, 1920, 4096, 1092, 1932},
      {4000, 3000, 4096, 2044, 1540},
      {4000, 3000, 256, 504, 392},
      {50, 2000, 4096, 56, 2016},
      {512, 208, 4096, 532, 224},
  };
  for (const auto& c : cases) {
    const auto [rh, rw] = muse_smart_resize(c.h, c.w, 28, c.cap);
    if (rh != c.want_h || rw != c.want_w) {
      std::fprintf(stderr, "FAIL: smart_resize(%u,%u,%u) = (%u,%u), want (%u,%u)\n", c.h, c.w, c.cap, rh, rw,
                   c.want_h, c.want_w);
      return 1;
    }
  }

  // 2. Zero-dimension refusal.
  bool threw = false;
  try {
    (void)muse_smart_resize(0, 100, 28, 4096);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  // 3. Exact patch layout (raster order, inner (temporal, channel, py, px)) on an already-sized 28x56 image.
  MuseProcessorConfig cfg;
  Image im;
  im.height = 28;
  im.width = 56;
  im.rgb.resize(size_t(im.height) * im.width * 3);
  for (uint32_t y = 0; y < im.height; ++y) {
    for (uint32_t x = 0; x < im.width; ++x) {
      im.rgb[(size_t(y) * im.width + x) * 3 + 0] = uint8_t((x * 3 + y) & 255);
      im.rgb[(size_t(y) * im.width + x) * 3 + 1] = uint8_t((y * 5 + 17) & 255);
      im.rgb[(size_t(y) * im.width + x) * 3 + 2] = uint8_t((x * 7 + y * 2) & 255);
    }
  }
  const Patches p = preprocess_muse(im, cfg);
  CHECK(p.grid_t == 1);
  CHECK(p.grid_h == 2);
  CHECK(p.grid_w == 4);
  CHECK(p.bf16.size() == 8 * 1176);

  // Check patch (gh=1, gw=2) -> index 1*4 + 2 = 6, pixel origin (y=14, x=28).
  const uint16_t* row6 = &p.bf16[6 * 1176];
  for (int t = 0; t < 2; ++t) {
    for (int c = 0; c < 3; ++c) {
      for (uint32_t py = 0; py < 14; ++py) {
        for (uint32_t px = 0; px < 14; ++px) {
          const uint8_t v = im.rgb[(size_t(14 + py) * 56 + (28 + px)) * 3 + c];
          const uint16_t want = common::f32_to_bf16((float(v) - 127.5f) / 127.5f);
          const uint16_t got = row6[((t * 3 + c) * 14 + py) * 14 + px];
          CHECK(got == want);
        }
      }
    }
  }

  // 4. Lanczos downscale of a constant-color image stays exact constant.
  Image flat;
  flat.height = 100;
  flat.width = 150;
  flat.rgb.resize(size_t(flat.height) * flat.width * 3);
  for (size_t i = 0; i < size_t(flat.height) * flat.width; ++i) {
    flat.rgb[3 * i + 0] = 64;
    flat.rgb[3 * i + 1] = 128;
    flat.rgb[3 * i + 2] = 200;
  }
  const Patches pf = preprocess_muse(flat, cfg);
  CHECK(pf.grid_h == 8 && pf.grid_w == 12);
  for (size_t patch = 0; patch < 96; ++patch) {
    const uint16_t* r = &pf.bf16[patch * 1176];
    const uint8_t cols[3] = {64, 128, 200};
    for (int c = 0; c < 3; ++c) {
      const uint16_t want = common::f32_to_bf16((float(cols[c]) - 127.5f) / 127.5f);
      CHECK(r[c * 196] == want);
      CHECK(r[588 + c * 196 + 195] == want);
    }
  }

  // 5. processor_config.json parser.
  const auto tmp = std::filesystem::temp_directory_path() / "b70_muse_img_test";
  std::filesystem::create_directories(tmp);
  {
    std::ofstream f(tmp / "processor_config.json");
    f << R"({
      "image_processor": {
        "do_convert_rgb": true,
        "do_normalize": true,
        "do_rescale": true,
        "do_resize": true,
        "image_mean": [0.5, 0.5, 0.5],
        "image_processor_type": "MuseGlimmerImageProcessor",
        "image_std": [0.5, 0.5, 0.5],
        "max_image_tokens": 4096,
        "merge_size": 2,
        "patch_size": 14,
        "resample": 1,
        "rescale_factor": 0.00392156862745098,
        "temporal_patch_size": 2
      }
    })";
  }
  const MuseProcessorConfig parsed = muse_processor_config(tmp.string());
  CHECK(parsed.patch_size == 14 && parsed.merge_size == 2 && parsed.temporal_patch_size == 2 &&
        parsed.max_image_tokens == 4096);
  std::filesystem::remove_all(tmp);

  std::printf("muse_image_test: PASS\n");
  return 0;
}
