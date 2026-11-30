#pragma once
// The B70's 32 Xe-cores are the count the gemv_bf16 tilings were measured at. The grids keep that tuning on every card.
namespace kernels {
inline constexpr unsigned kBuiltXeCores = 32;
}  // namespace kernels
