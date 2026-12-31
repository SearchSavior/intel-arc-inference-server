#include "mqb/media_tower/image/resize.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "common/parallel_for.h"

namespace mqb::media_tower::image {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr uint32_t kRowsPerTask = 16;

// One axis: for each output index the first input index, the number of taps, and the taps as fixed-point int16 weights
// of `precision` bits. This is PIL's ImagingResample coefficient computation, with the double arithmetic of torch's
// HelperInterpBase.
struct Axis {
  std::vector<int32_t> first, count;
  std::vector<int16_t> weight;  // [out][taps]
  int taps = 0;
  unsigned precision = 0;
};

// Keys' cubic with a = -0.5 (cubic_convolution1 / 2 of torch's UpSample.h).
double cubic(double x) {
  constexpr double a = -0.5;
  x = std::abs(x);
  if (x < 1.0) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2.0) return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
  return 0.0;
}

double sinc(double x) {
  if (x == 0.0) return 1.0;
  x *= kPi;
  return std::sin(x) / x;
}

double lanczos3(double x) {
  x = std::abs(x);
  return x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0;
}

Axis axis_weights(int64_t in, int64_t out, Filter filter) {
  const auto value = filter == Filter::Bicubic ? cubic : lanczos3;
  const double reach = filter == Filter::Bicubic ? 2.0 : 3.0;
  Axis ax;
  const double scale = double(in) / double(out);
  const double support = scale >= 1.0 ? reach * scale : reach;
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
      w[j] = value((double(j + xmin) - center + 0.5) * invscale);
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
  // The most fractional bits that keep the largest weight below 2^15.
  for (ax.precision = 0; ax.precision < 22; ++ax.precision)
    if (int(0.5 + wt_max * double(1 << (ax.precision + 1))) >= (1 << 15)) break;
  ax.weight.resize(wt.size());
  for (size_t k = 0; k < wt.size(); ++k) {
    const double v = wt[k] * double(1 << ax.precision);
    ax.weight[k] = int16_t(v < 0 ? int(-0.5 + v) : int(0.5 + v));
  }
  return ax;
}

// f(y) for every row of [0, rows), some rows a task, on the threads the requests' image work shares
template <class F>
void each_row(uint32_t rows, F&& f) {
  common::parallel_for((rows + kRowsPerTask - 1) / kRowsPerTask, 0, [&](size_t task) {
    const uint32_t first = uint32_t(task) * kRowsPerTask;
    for (uint32_t y = first; y < std::min(rows, first + kRowsPerTask); ++y) f(y);
  }, &image_threads());
}

}  // namespace

std::vector<uint8_t> resize_u8(const Image& image, uint32_t out_h, uint32_t out_w, Filter filter) {
  const uint32_t in_h = image.height, in_w = image.width;
  if (in_h == out_h && in_w == out_w) return image.rgb;
  const uint8_t* src = image.rgb.data();
  std::vector<uint8_t> mid;
  if (in_w != out_w) {
    const Axis ax = axis_weights(in_w, out_w, filter);
    mid.resize(size_t(in_h) * out_w * 3);
    const int32_t round = 1 << (ax.precision - 1);
    each_row(in_h, [&](uint32_t y) {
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
    });
    src = mid.data();
  }
  if (in_h == out_h) return mid;
  const Axis ay = axis_weights(in_h, out_h, filter);
  const int32_t round = 1 << (ay.precision - 1);
  const size_t row_bytes = size_t(out_w) * 3;
  std::vector<uint8_t> out(size_t(out_h) * row_bytes);
  each_row(out_h, [&](uint32_t y) {
    std::vector<int32_t> acc(row_bytes, round);
    const int16_t* w = &ay.weight[size_t(y) * ay.taps];
    for (int j = 0; j < ay.count[y]; ++j) {
      const uint8_t* p = src + size_t(ay.first[y] + j) * row_bytes;
      const int32_t wj = w[j];
      for (size_t i = 0; i < row_bytes; ++i) acc[i] += int32_t(p[i]) * wj;
    }
    uint8_t* dst = &out[size_t(y) * row_bytes];
    for (size_t i = 0; i < row_bytes; ++i) dst[i] = uint8_t(std::clamp(acc[i] >> ay.precision, 0, 255));
  });
  return out;
}

namespace {

// One axis of OpenCV's INTER_AREA resample on float32 pixels: area-weighted average on a shrinking axis (in >= out)
// and OpenCV's two-tap area-upscale linear mapping on an enlarging axis (in < out).
struct AreaAxis {
  std::vector<uint32_t> offset;   // [out + 1]: range in idx/alpha for each output index
  std::vector<uint32_t> idx;
  std::vector<float> alpha;
};

AreaAxis area_axis(uint32_t in, uint32_t out) {
  AreaAxis ax;
  ax.offset.resize(size_t(out) + 1);
  const double scale = double(in) / double(out);
  if (in >= out) {
    for (uint32_t dx = 0; dx < out; ++dx) {
      ax.offset[dx] = uint32_t(ax.idx.size());
      const double fsx1 = double(dx) * scale;
      const double fsx2 = fsx1 + scale;
      const double cell = std::min(scale, double(in) - fsx1);
      int64_t sx1 = int64_t(std::ceil(fsx1));
      int64_t sx2 = int64_t(std::floor(fsx2));
      sx2 = std::min<int64_t>(sx2, int64_t(in) - 1);
      sx1 = std::min<int64_t>(sx1, sx2);
      if (sx1 - fsx1 > 1e-3) {
        ax.idx.push_back(uint32_t(std::max<int64_t>(0, sx1 - 1)));
        ax.alpha.push_back(float(std::min(std::min(double(sx1) - fsx1, 1.0), cell) / cell));
      }
      for (int64_t sx = sx1; sx < sx2; ++sx) {
        ax.idx.push_back(uint32_t(sx));
        ax.alpha.push_back(float(1.0 / cell));
      }
      if (fsx2 - double(sx2) > 1e-3) {
        ax.idx.push_back(uint32_t(sx2));
        ax.alpha.push_back(float(std::min(std::min(fsx2 - double(sx2), 1.0), cell) / cell));
      }
    }
  } else {
    const double inv_scale = double(out) / double(in);
    for (uint32_t dx = 0; dx < out; ++dx) {
      ax.offset[dx] = uint32_t(ax.idx.size());
      int64_t sx = int64_t(std::floor(double(dx) * scale));
      double fx = double(dx + 1) - double(sx + 1) * inv_scale;
      fx = fx <= 0.0 ? 0.0 : fx - std::floor(fx);
      if (sx < 0) {
        fx = 0.0;
        sx = 0;
      }
      if (sx >= int64_t(in) - 1) {
        fx = 0.0;
        sx = int64_t(in) - 1;
      }
      const uint32_t s0 = uint32_t(sx);
      const uint32_t s1 = uint32_t(std::min<int64_t>(sx + 1, int64_t(in) - 1));
      ax.idx.push_back(s0);
      ax.alpha.push_back(float(1.0 - fx));
      if (fx != 0.0) {
        ax.idx.push_back(s1);
        ax.alpha.push_back(float(fx));
      }
    }
  }
  ax.offset[out] = uint32_t(ax.idx.size());
  return ax;
}

}  // namespace

std::vector<float> resize_area_f32(const Image& image, uint32_t out_h, uint32_t out_w) {
  const uint32_t in_h = image.height, in_w = image.width;
  if (in_h == out_h && in_w == out_w) {
    std::vector<float> out(image.rgb.size());
    for (size_t i = 0; i < image.rgb.size(); ++i) out[i] = float(image.rgb[i]);
    return out;
  }
  std::vector<float> mid(size_t(in_h) * out_w * 3);
  if (in_w == out_w) {
    for (size_t i = 0; i < image.rgb.size(); ++i) mid[i] = float(image.rgb[i]);
  } else {
    const AreaAxis ax = area_axis(in_w, out_w);
    each_row(in_h, [&](uint32_t y) {
      const uint8_t* row = image.rgb.data() + size_t(y) * in_w * 3;
      float* dst = &mid[size_t(y) * out_w * 3];
      for (uint32_t x = 0; x < out_w; ++x) {
        float acc[3] = {0.0f, 0.0f, 0.0f};
        for (uint32_t k = ax.offset[x]; k < ax.offset[x + 1]; ++k) {
          const float a = ax.alpha[k];
          const uint8_t* p = row + size_t(ax.idx[k]) * 3;
          for (int c = 0; c < 3; ++c) acc[c] += float(p[c]) * a;
        }
        for (int c = 0; c < 3; ++c) dst[3 * x + c] = acc[c];
      }
    });
  }
  if (in_h == out_h) return mid;
  const AreaAxis ay = area_axis(in_h, out_h);
  const size_t row_vals = size_t(out_w) * 3;
  std::vector<float> out(size_t(out_h) * row_vals);
  each_row(out_h, [&](uint32_t y) {
    float* dst = &out[size_t(y) * row_vals];
    std::fill_n(dst, row_vals, 0.0f);
    for (uint32_t k = ay.offset[y]; k < ay.offset[y + 1]; ++k) {
      const float a = ay.alpha[k];
      const float* p = mid.data() + size_t(ay.idx[k]) * row_vals;
      for (size_t i = 0; i < row_vals; ++i) dst[i] += p[i] * a;
    }
  });
  return out;
}

}  // namespace mqb::media_tower::image
