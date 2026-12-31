#pragma once
// The resize of the image processors, once for every filter: a uint8 separable resample with antialiasing in fixed
// point, as PIL's ImagingResample and torch's byte kernels compute it.
#include <cstdint>
#include <vector>

#include "mqb/media_tower/image/decode.h"

namespace mqb::media_tower::image {

enum class Filter { Bicubic, Lanczos3 };   // Keys' cubic with a = -0.5; PIL's windowed sinc of support 3

// The picture's pixels at out_h x out_w, RGB8: the horizontal pass first, into a byte buffer, then the vertical one,
// each rounding half up in fixed point and clamping to 0..255. An axis whose size is unchanged is not resampled.
// Throws std::bad_alloc when the host memory cannot be allocated.
std::vector<uint8_t> resize_u8(const Image& image, uint32_t out_h, uint32_t out_w, Filter filter);

// Area resample in float32 (OpenCV's cv2.resize(..., INTER_AREA) on float32 pixels): exact box average on a shrinking
// axis and OpenCV's two-tap linear mapping on an enlarging axis. Output is RGB float32 in [0, 255]. Throws
// std::bad_alloc when the host memory cannot be allocated.
std::vector<float> resize_area_f32(const Image& image, uint32_t out_h, uint32_t out_w);

}  // namespace mqb::media_tower::image
