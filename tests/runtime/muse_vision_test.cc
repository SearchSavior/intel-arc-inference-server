#include "runtime/vision/muse_vision_tower.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/bf16.h"
#include "l0/context.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: muse_vision_test <snapshot> [grid_h grid_w patches.bin out.bin]\n");
    return 77;
  }
  const std::string snap = argv[1];
  if (!runtime::vision::has_muse_vision(snap)) {
    std::fprintf(stderr, "muse_vision_test: snapshot has no muse vision tower, skipping\n");
    return 77;
  }
  const runtime::vision::MuseVisionDesc d = runtime::vision::muse_vision_desc(snap);
  const uint32_t grid_h = argc >= 4 ? uint32_t(std::stoul(argv[2])) : 6;
  const uint32_t grid_w = argc >= 4 ? uint32_t(std::stoul(argv[3])) : 8;
  const uint32_t n = grid_h * grid_w;
  const uint32_t tokens = n / (d.merge * d.merge);
  const uint32_t max_patches = std::max<uint32_t>(n, 2048);

  std::printf("muse_vision_test: weights %.2f MB, scratch(%u) %.2f MB\n",
              double(runtime::vision::weight_bytes(d)) / (1024.0 * 1024.0), max_patches,
              double(runtime::vision::scratch_bytes(d, max_patches)) / (1024.0 * 1024.0));

  l0::Context ctx;
  runtime::vision::MuseVisionTower tower(ctx, snap, d, max_patches);

  std::vector<uint16_t> patches(size_t(n) * d.patch_dim());
  if (argc >= 5) {
    std::ifstream in(argv[4], std::ios::binary);
    if (!in) throw std::runtime_error(std::string("cannot open ") + argv[4]);
    in.read(reinterpret_cast<char*>(patches.data()), std::streamsize(patches.size() * 2));
    if (size_t(in.gcount()) != patches.size() * 2) throw std::runtime_error("short read on patches.bin");
  } else {
    for (size_t i = 0; i < patches.size(); ++i) {
      const float v = float(int((i * 1315423911ull) % 256) - 128) / 128.0f;
      patches[i] = common::f32_to_bf16(v);
    }
  }

  std::vector<uint16_t> out(size_t(tokens) * d.text_hidden);
  tower.encode(patches.data(), 1, grid_h, grid_w, out.data());
  std::printf("muse_vision_test: encoded %ux%u (%u tokens) in %.2f ms (device %.2f MB)\n", grid_h, grid_w, tokens,
              tower.last_ms(), double(tower.device_bytes()) / (1024.0 * 1024.0));

  // Verify no NaN/Inf and unit-scale RMS (perception_emb_norm normalizes each 6656-wide row to RMS ~ 1.0).
  for (uint32_t t = 0; t < tokens; ++t) {
    double ss = 0.0;
    for (uint32_t c = 0; c < d.text_hidden; ++c) {
      const float v = common::bf16_to_f32(out[size_t(t) * d.text_hidden + c]);
      if (!std::isfinite(v)) {
        std::fprintf(stderr, "FAIL: non-finite output at token %u col %u\n", t, c);
        return 1;
      }
      ss += double(v) * double(v);
    }
    const double rms = std::sqrt(ss / double(d.text_hidden));
    if (std::fabs(rms - 1.0) > 0.02) {
      std::fprintf(stderr, "FAIL: token %u RMS %.6f not near 1.0\n", t, rms);
      return 1;
    }
  }

  if (argc >= 6) {
    std::ofstream f(argv[5], std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size() * 2));
  }
  std::printf("muse_vision_test: PASS\n");
  return 0;
}
