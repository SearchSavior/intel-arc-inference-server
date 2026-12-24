#include "vision/muse_image.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "common/bf16.h"
#include "common/json.h"
#include "common/parallel_for.h"

namespace vision {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr uint32_t kRowsPerTask = 16;

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument(what); }

const common::json::Value& field(const common::json::Value& obj, const char* key, const std::string& path) {
  const auto* v = obj.find(key);
  if (!v) throw std::runtime_error(path + ": field \"" + key + "\" is missing");
  return *v;
}

uint32_t uint_field(const common::json::Value& obj, const char* key, const std::string& path) {
  const common::json::Value& v = field(obj, key, path);
  if (!v.is_number() || v.num() < 1 || v.num() > 4294967295.0 || v.num() != std::floor(v.num()))
    throw std::runtime_error(path + ": field \"" + key + "\" must be a positive integer");
  return uint32_t(v.num());
}

void require_true(const common::json::Value& obj, const char* key, const std::string& path) {
  const auto* v = obj.find(key);
  if (v && (!v->is_bool() || !v->boolean()))
    throw std::runtime_error(path + ": field \"" + key + "\" must be true");
}

void read_triple(const common::json::Value& obj, const char* key, const std::string& path, float out[3]) {
  const common::json::Value& v = field(obj, key, path);
  if (!v.is_array() || v.arr().size() != 3)
    throw std::runtime_error(path + ": field \"" + key + "\" must be a 3-element array");
  for (int i = 0; i < 3; ++i) {
    if (!v.arr()[i].is_number())
      throw std::runtime_error(path + ": field \"" + key + "\" must hold numbers");
    out[i] = float(v.arr()[i].num());
  }
}

// PIL ImagingResample Lanczos-3 filter (support 3.0) with int16 fixed-point weights, matching PIL.Image.resize(...,
// Resampling.LANCZOS).
struct Axis {
  std::vector<int32_t> first, count;
  std::vector<int16_t> weight;
  int taps = 0;
  unsigned precision = 0;
};

double sinc_filter(double x) {
  if (x == 0.0) return 1.0;
  x *= kPi;
  return std::sin(x) / x;
}

double lanczos3(double x) {
  x = std::abs(x);
  if (x < 3.0) return sinc_filter(x) * sinc_filter(x / 3.0);
  return 0.0;
}

Axis axis_weights_lanczos(int64_t in, int64_t out) {
  Axis ax;
  const double scale = double(in) / double(out);
  const double support = scale >= 1.0 ? 3.0 * scale : 3.0;
  ax.taps = int(std::ceil(support)) * 2 + 1;
  const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
  std::vector<double> wt(size_t(out) * ax.taps);
  ax.first.resize(out);
  ax.count.resize(out);
  double wt_max = 0.0;
  for (int64_t i = 0; i < out; ++i) {
    const double center = scale * (double(i) + 0.5);
    const int64_t xmin = std::max<int64_t>(int64_t(center - support + 0.5), 0);
    int64_t xsize = std::min<int64_t>(int64_t(center + support + 0.5), in) - xmin;
    xsize = std::clamp<int64_t>(xsize, 0, ax.taps);
    double* w = &wt[size_t(i) * ax.taps];
    double total = 0.0;
    for (int64_t j = 0; j < xsize; ++j) {
      w[j] = lanczos3((double(j + xmin) - center + 0.5) * invscale);
      total += w[j];
    }
    if (total != 0.0)
      for (int64_t j = 0; j < xsize; ++j) {
        w[j] /= total;
        wt_max = std::max(wt_max, std::abs(w[j]));
      }
    ax.first[i] = int32_t(xmin);
    ax.count[i] = int32_t(xsize);
  }
  for (ax.precision = 0; ax.precision < 22; ++ax.precision)
    if (int(0.5 + wt_max * double(1 << (ax.precision + 1))) >= (1 << 15)) break;
  ax.weight.resize(wt.size());
  for (size_t k = 0; k < wt.size(); ++k) {
    const double v = wt[k] * double(1 << ax.precision);
    ax.weight[k] = int16_t(v < 0 ? int(-0.5 + v) : int(0.5 + v));
  }
  return ax;
}

std::vector<uint8_t> resize_lanczos_u8(const Image& im, uint32_t out_h, uint32_t out_w) {
  const uint32_t in_h = im.height, in_w = im.width;
  if (in_h == out_h && in_w == out_w) return im.rgb;
  const uint8_t* src = im.rgb.data();
  std::vector<uint8_t> mid;
  if (in_w != out_w) {
    const Axis ax = axis_weights_lanczos(in_w, out_w);
    mid.resize(size_t(in_h) * out_w * 3);
    const int32_t round = 1 << (ax.precision - 1);
    common::parallel_for((in_h + kRowsPerTask - 1) / kRowsPerTask, 0, [&](size_t task) {
      for (uint32_t y = uint32_t(task * kRowsPerTask);
           y < std::min<uint32_t>(in_h, uint32_t((task + 1) * kRowsPerTask)); ++y) {
        const uint8_t* row = src + size_t(y) * in_w * 3;
        uint8_t* dst = &mid[size_t(y) * out_w * 3];
        for (uint32_t x = 0; x < out_w; ++x) {
          const int16_t* w = &ax.weight[size_t(x) * ax.taps];
          const uint8_t* p = row + 3 * size_t(ax.first[x]);
          int32_t acc[3] = {round, round, round};
          for (int j = 0; j < ax.count[x]; ++j)
            for (int c = 0; c < 3; ++c) acc[c] += int32_t(p[3 * j + c]) * w[j];
          for (int c = 0; c < 3; ++c) dst[3 * x + c] = uint8_t(std::clamp(acc[c] >> ax.precision, 0, 255));
        }
      }
    });
    src = mid.data();
  }
  if (in_h == out_h) return mid;
  const Axis ay = axis_weights_lanczos(in_h, out_h);
  const int32_t round = 1 << (ay.precision - 1);
  const size_t row_bytes = size_t(out_w) * 3;
  std::vector<uint8_t> out(size_t(out_h) * row_bytes);
  common::parallel_for((out_h + kRowsPerTask - 1) / kRowsPerTask, 0, [&](size_t task) {
    std::vector<int32_t> acc(row_bytes);
    for (uint32_t y = uint32_t(task * kRowsPerTask);
         y < std::min<uint32_t>(out_h, uint32_t((task + 1) * kRowsPerTask)); ++y) {
      const int16_t* w = &ay.weight[size_t(y) * ay.taps];
      std::fill(acc.begin(), acc.end(), round);
      for (int j = 0; j < ay.count[y]; ++j) {
        const uint8_t* p = src + size_t(ay.first[y] + j) * row_bytes;
        const int32_t wj = w[j];
        for (size_t i = 0; i < row_bytes; ++i) acc[i] += int32_t(p[i]) * wj;
      }
      uint8_t* dst = &out[size_t(y) * row_bytes];
      for (size_t i = 0; i < row_bytes; ++i) dst[i] = uint8_t(std::clamp(acc[i] >> ay.precision, 0, 255));
    }
  });
  return out;
}

}  // namespace

MuseProcessorConfig muse_processor_config(const std::string& snapshot_dir) {
  std::string path = snapshot_dir;
  if (!path.empty() && path.back() != '/') path.push_back('/');
  path += "processor_config.json";
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  const common::json::Value root = common::json::parse(ss.str());
  if (!root.is_object()) throw std::runtime_error(path + ": root is not a JSON object");
  const common::json::Value& ip = field(root, "image_processor", path);
  if (!ip.is_object()) throw std::runtime_error(path + ": field \"image_processor\" is not an object");
  const common::json::Value& type = field(ip, "image_processor_type", path);
  if (!type.is_string() || type.str() != "MuseGlimmerImageProcessor")
    throw std::runtime_error(path + ": unsupported image_processor_type (expected MuseGlimmerImageProcessor)");
  require_true(ip, "do_resize", path);
  require_true(ip, "do_rescale", path);
  require_true(ip, "do_normalize", path);
  MuseProcessorConfig cfg;
  cfg.patch_size = uint_field(ip, "patch_size", path);
  cfg.merge_size = uint_field(ip, "merge_size", path);
  cfg.temporal_patch_size = uint_field(ip, "temporal_patch_size", path);
  cfg.max_image_tokens = uint_field(ip, "max_image_tokens", path);
  if (const auto* rf = ip.find("rescale_factor"); rf != nullptr) {
    if (!rf->is_number() || rf->num() <= 0)
      throw std::runtime_error(path + ": field \"rescale_factor\" must be positive");
    cfg.rescale_factor = float(rf->num());
  }
  read_triple(ip, "image_mean", path, cfg.mean);
  read_triple(ip, "image_std", path, cfg.std);
  for (int i = 0; i < 3; ++i)
    if (cfg.std[i] <= 0.0f) throw std::runtime_error(path + ": image_std must be positive");
  return cfg;
}

std::pair<uint32_t, uint32_t> muse_smart_resize(uint32_t height, uint32_t width, uint32_t tile, uint32_t max_tokens) {
  if (height == 0 || width == 0) refuse("image has no pixels");
  if (tile == 0 || max_tokens == 0) refuse("invalid resize parameters");
  double ideal_h = double(height) / double(tile);
  double ideal_w = double(width) / double(tile);
  const double ratio = ideal_h > 0.0 ? ideal_w / ideal_h : 1.0;
  if (ideal_h * ideal_w > double(max_tokens)) {
    ideal_h = std::sqrt(double(max_tokens) / ratio);
    ideal_w = ideal_h * ratio;
  }
  const int64_t hs[2] = {int64_t(std::floor(ideal_h)), int64_t(std::ceil(ideal_h))};
  const int64_t ws[2] = {int64_t(std::floor(ideal_w)), int64_t(std::ceil(ideal_w))};
  std::vector<std::pair<uint32_t, uint32_t>> cand;
  for (int64_t h : hs) {
    for (int64_t w : ws) {
      if (h >= 1 && w >= 1 && uint64_t(h) * uint64_t(w) <= max_tokens) {
        const std::pair<uint32_t, uint32_t> p{uint32_t(h), uint32_t(w)};
        if (std::find(cand.begin(), cand.end(), p) == cand.end()) cand.push_back(p);
      }
    }
  }
  if (cand.empty()) {
    const uint32_t rh = uint32_t(std::max<int64_t>(1, int64_t(std::nearbyint(ideal_h))));
    const uint32_t rw = uint32_t(std::max<int64_t>(1, int64_t(std::nearbyint(ideal_w))));
    cand.push_back({rh, rw});
  }
  const double target_ar = double(height) / double(width);
  auto best = cand.front();
  double best_err = std::numeric_limits<double>::infinity();
  for (const auto& p : cand) {
    const double err = std::abs(double(p.first) / double(p.second) - target_ar);
    if (err < best_err) {
      best_err = err;
      best = p;
    }
  }
  return {best.first * tile, best.second * tile};
}

PatchGrid muse_patch_grid(uint32_t height, uint32_t width, const MuseProcessorConfig& cfg, uint32_t max_tokens) {
  const uint32_t cap = std::min(cfg.max_image_tokens, max_tokens);
  const auto [rh, rw] = muse_smart_resize(height, width, cfg.tile(), cap);
  return {1, rh / cfg.patch_size, rw / cfg.patch_size};
}

Patches preprocess_muse(const Image& image, const MuseProcessorConfig& cfg, uint32_t max_tokens) try {
  const uint32_t p = cfg.patch_size, t = cfg.temporal_patch_size;
  const PatchGrid grid = muse_patch_grid(image.height, image.width, cfg, max_tokens);
  const uint32_t rh = grid.h * p, rw = grid.w * p;
  const std::vector<uint8_t> px = resize_lanczos_u8(image, rh, rw);

  // Match TorchvisionBackend.rescale_and_normalize: fold 1/rescale_factor into mean and std in float32.
  const float fold = float(1.0 / double(cfg.rescale_factor));
  uint16_t lut[3][256];
  for (int c = 0; c < 3; ++c) {
    const float mean = cfg.mean[c] * fold, std = cfg.std[c] * fold;
    for (int v = 0; v < 256; ++v) lut[c][v] = common::f32_to_bf16((float(v) - mean) / std);
  }

  Patches out;
  out.grid_t = grid.t;
  out.grid_h = grid.h;
  out.grid_w = grid.w;
  const size_t single_frame_dim = size_t(3) * p * p;
  const size_t dim = size_t(t) * single_frame_dim;
  out.bf16.resize(size_t(out.grid_h) * out.grid_w * dim);

  // Raster patch order (gh, gw); inside each patch: (temporal, channel, py, px).
  common::parallel_for(out.grid_h, 0, [&](size_t gh) {
    for (uint32_t gw = 0; gw < out.grid_w; ++gw) {
      uint16_t* dst = &out.bf16[(gh * out.grid_w + gw) * dim];
      const uint8_t* src = &px[3 * (size_t(gh) * p * rw + size_t(gw) * p)];
      for (int c = 0; c < 3; ++c) {
        uint16_t* ch_dst = dst + size_t(c) * p * p;
        for (uint32_t py = 0; py < p; ++py) {
          const uint8_t* srow = src + 3 * size_t(py) * rw;
          for (uint32_t px_i = 0; px_i < p; ++px_i) ch_dst[py * p + px_i] = lut[c][srow[3 * px_i + c]];
        }
      }
      for (uint32_t tt = 1; tt < t; ++tt)
        std::memcpy(dst + size_t(tt) * single_frame_dim, dst, single_frame_dim * sizeof(uint16_t));
    }
  });

  out.digest = patches_digest(out.grid_t, out.grid_h, out.grid_w, out.bf16);
  return out;
} catch (const std::bad_alloc&) {
  refuse("image needs more host memory to preprocess than the server can allocate: send a smaller image");
}

}  // namespace vision
