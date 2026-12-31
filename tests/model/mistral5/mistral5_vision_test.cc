// mistral5_vision_test - Mistral 5 Nano's image path (model::mistral5::preprocess_mistral5 on the host,
// model::mistral5's Pixtral vision tower on the card) against tools/oracle/mistral5_vision_ref.py (fp32 reference and
// bf16 twin over the checkpoint's BF16 weights):
//
//   mistral5_vision_test <snapshot dir | repo id> <oracle dir> [--write] [case ...]
//
//   1. bytes: the tower's weights and scratch allocations match tower_memory
//   2. refusals: an image over max_patches, more than one frame and an odd grid throw
//   3. pixels: preprocess_mistral5 matches the oracle's patch grid and bf16 patches
//   4. features: every stage (embed, block0, block10, block20, last, merged, out) matches the fp32 reference within
//      the bf16 twin's bars
//   5. determinism: the second encode is bitwise identical to the first
//
// Exit 77 (SKIP) without a card, a snapshot with Mistral 5's vision tower or the oracle directory.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "l0/context.h"
#include "model/mistral5/picture.h"
#include "model/mistral5/tower.h"
#include "model/settings.h"
#include "mqb/loader/snapshot.h"
#include "tower_run.h"

namespace {
namespace fs = std::filesystem;
namespace tower_of = model::mistral5;

template <class T>
std::vector<T> read_raw(const fs::path& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  CHECK(f.good());
  std::vector<T> v(size_t(f.tellg()) / sizeof(T));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
  return v;
}

struct Case {
  std::string name;
  uint32_t width = 0, height = 0, t = 0, h = 0, w = 0;
  bool computed = false;
  fs::path dir;
  uint32_t patches() const { return t * h * w; }
  uint32_t tokens() const { return patches() / 4; }
};

Case load_case(const fs::path& dir) {
  Case c;
  c.name = dir.filename().string();
  c.dir = dir;
  const common::json::Value j = mqb::loader::read_json((dir / "case.json").string());
  const auto& image = j.at("image").arr();
  const auto& grid = j.at("grid").arr();
  CHECK_EQ(image.size(), size_t(2));
  CHECK_EQ(grid.size(), size_t(3));
  c.width = uint32_t(image[0].num());
  c.height = uint32_t(image[1].num());
  c.t = uint32_t(grid[0].num());
  c.h = uint32_t(grid[1].num());
  c.w = uint32_t(grid[2].num());
  c.computed = j.at("source").str() == "synthetic";
  return c;
}

struct Gap {
  double mean_cos = 0, min_cos = 1, max_abs = 0, max_ref = 0;
  uint32_t worst = 0;
  bool finite = true;
};

Gap gap(const std::vector<float>& a, const std::vector<float>& ref, size_t rows, size_t cols) {
  CHECK_EQ(a.size(), rows * cols);
  CHECK_EQ(ref.size(), rows * cols);
  Gap g;
  for (size_t r = 0; r < rows; ++r) {
    double dot = 0, na = 0, nb = 0;
    for (size_t c = 0; c < cols; ++c) {
      const double x = a[r * cols + c], y = ref[r * cols + c];
      g.finite &= std::isfinite(x);
      dot += x * y;
      na += x * x;
      nb += y * y;
      g.max_abs = std::max(g.max_abs, std::fabs(x - y));
      g.max_ref = std::max(g.max_ref, std::fabs(y));
    }
    const double cos = na > 0 && nb > 0 ? dot / std::sqrt(na * nb) : 0.0;
    g.mean_cos += cos;
    if (cos < g.min_cos) {
      g.min_cos = cos;
      g.worst = uint32_t(r);
    }
  }
  g.mean_cos /= double(rows);
  return g;
}

std::vector<float> widen(const std::vector<uint16_t>& v) {
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); ++i) f[i] = common::bf16_to_f32(v[i]);
  return f;
}

struct Bar {
  double mean, worst;
  bool scale_by_bf16 = false;
};

bool judge(const fs::path& dir, const std::string& stage, const std::vector<uint16_t>& ours, size_t rows, size_t cols,
           const Bar& bar) {
  const fs::path f32 = dir / (stage + ".f32"), bf16 = dir / (stage + ".bf16");
  if (!fs::exists(f32)) return true;
  const std::vector<float> ref = read_raw<float>(f32);
  const Gap g = gap(widen(ours), ref, rows, cols);
  const double mean = 1.0 - g.mean_cos, worst = 1.0 - g.min_cos;
  double mean_bar = bar.mean, worst_bar = bar.worst;
  std::string twin = "no bf16 run";
  if (fs::exists(bf16)) {
    const Gap b = gap(widen(read_raw<uint16_t>(bf16)), ref, rows, cols);
    if (bar.scale_by_bf16) {
      mean_bar = std::max(mean_bar, 3.0 * (1.0 - b.mean_cos));
      worst_bar = std::max(worst_bar, 3.0 * (1.0 - b.min_cos));
    }
    char text[120];
    std::snprintf(text, sizeof text, "bf16 run %.2e / %.2e / %.4g", 1.0 - b.mean_cos, 1.0 - b.min_cos, b.max_abs);
    twin = text;
  }
  const bool ok = g.finite && mean <= mean_bar && worst <= worst_bar;
  std::printf("  %-7s 1 - cos to fp32: mean %.2e, worst row %.2e (row %u), max|d| %.4g of %.4g | %s  %s\n", stage.c_str(),
              mean, worst, g.worst, g.max_abs, g.max_ref, twin.c_str(),
              ok ? "ok" : "**OUTSIDE THE BARS**");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <snapshot dir | repo id> <oracle dir> [--write] [case ...]\n", argv[0]);
    return 2;
  }
  std::string snap;
  try {
    snap = mqb::loader::resolve_snapshot(argv[1]);
  } catch (const std::exception& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  if (!tower_of::has_tower(snap)) {
    std::printf("SKIP: %s holds no Mistral 5 vision tower\n", snap.c_str());
    return 77;
  }
  const fs::path root = argv[2];
  std::vector<Case> cases;
  bool write = false;
  for (int i = 3; i < argc; ++i) {
    if (std::string(argv[i]) == "--write") write = true;
    else cases.push_back(load_case(root / argv[i]));
  }
  if (cases.empty() && fs::is_directory(root)) {
    std::vector<fs::path> dirs;
    for (const auto& e : fs::directory_iterator(root))
      if (fs::exists(e.path() / "case.json")) dirs.push_back(e.path());
    std::sort(dirs.begin(), dirs.end());
    for (const auto& d : dirs) cases.push_back(load_case(d));
  }
  if (cases.empty()) {
    std::printf("SKIP: no oracle cases under %s (tools/oracle/mistral5_vision_ref.py writes them)\n", root.c_str());
    return 77;
  }
  uint32_t gpus = 0;
  try {
    gpus = l0::Context::gpu_count();
  } catch (const std::exception&) {
  }
  if (gpus == 0) {
    std::printf("SKIP: no Level Zero GPU\n");
    return 77;
  }

  const tower_of::TowerDesc d = tower_of::tower_desc(snap, *model::kMistral5.media.image);
  const tower_of::Mistral5ProcessorConfig cfg = tower_of::mistral5_processor_config(snap);
  uint32_t max_patches = 0;
  for (const Case& c : cases) max_patches = std::max(max_patches, c.patches());
  l0::Context ctx(0);
  const mqb::media_tower::Tower::Memory plan = tower_of::tower_memory(d, max_patches);
  std::printf("vision tower: weights %zu B, scratch %zu B for %u patches\n", plan.weights, plan.scratch, max_patches);
  const auto tower = tower_of::make_tower(ctx, snap, d, max_patches);
  CHECK(tower->memory().weights == plan.weights && tower->memory().scratch == plan.scratch);
  TowerRun encode(ctx, *tower, d.patch_dim(), d.out);
  CHECK(encode.refuses(2, 2, 2));
  CHECK(encode.refuses(1, 2, max_patches / 2 + 2));
  CHECK(encode.refuses(1, 3, 2));

  bool ok = true;
  for (const Case& c : cases) {
    const uint32_t n = c.patches(), tokens = c.tokens();
    std::printf("%s: %u x %u pixels, grid %u x %u patches, %u tokens\n", c.name.c_str(), c.width, c.height, c.h, c.w,
                tokens);
    const std::vector<uint16_t> patches = read_raw<uint16_t>(c.dir / "patches.bf16");
    CHECK_EQ(patches.size(), size_t(n) * d.patch_dim());
    CHECK((tower_of::mistral5_patch_grid(c.height, c.width, cfg) == mqb::media_tower::image::PatchGrid{c.t, c.h, c.w}));
    if (c.computed) {
      mqb::media_tower::image::Image im{c.width, c.height, read_raw<uint8_t>(c.dir / "rgb.u8")};
      CHECK_EQ(im.rgb.size(), size_t(c.width) * c.height * 3);
      const mqb::media_tower::image::Patches mine = tower_of::preprocess_mistral5(im, cfg);
      size_t differ = 0;
      const bool grid_ok = mine.grid_t == c.t && mine.grid_h == c.h && mine.grid_w == c.w;
      if (grid_ok)
        for (size_t i = 0; i < patches.size(); ++i) differ += mine.bf16[i] != patches[i];
      const bool pixels_ok = grid_ok && differ == 0;
      std::printf("  pixels: grid %u x %u, %zu of %zu patch values differ from the processor's  %s\n", mine.grid_h,
                  mine.grid_w, differ, patches.size(), pixels_ok ? "ok" : "**DIFFERENT**");
      ok &= pixels_ok;
    }

    TowerRun::Stages stages;
    const std::vector<uint16_t> out = encode(patches, c.t, c.h, c.w, &stages);
    const double first_ms = encode.ms;
    const std::vector<uint16_t> again = encode(patches, c.t, c.h, c.w);
    std::printf("  encode %.1f ms with its stages read back, %.1f ms second\n", first_ms, encode.ms);
    const std::pair<const char*, Bar> bars[] = {
        {"embed", {5e-5, 2e-4, true}},   {"block0", {1e-4, 5e-4, true}},
        {"block10", {5e-4, 2e-3, true}}, {"block20", {1e-3, 5e-3, true}},
        {"last", {2e-3, 2e-2, true}},
    };
    for (const auto& [name, bar] : bars) ok &= judge(c.dir, name, stage(stages, name), n, d.tower.width, bar);
    ok &= judge(c.dir, "merged", stage(stages, "merged"), tokens, d.tower.width, {2e-3, 1e-2, true});
    CHECK(fs::exists(c.dir / "out.f32"));
    ok &= judge(c.dir, "out", out, tokens, d.out, {2e-3, 1e-2, true});
    if (write) {
      std::ofstream f(c.dir / "out.card", std::ios::binary);
      f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size() * 2));
      CHECK(f.good());
    }
    const bool same = std::memcmp(out.data(), again.data(), out.size() * 2) == 0;
    std::printf("  second encode bitwise the first: %s\n", same ? "yes" : "**NO**");
    ok &= same;
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
