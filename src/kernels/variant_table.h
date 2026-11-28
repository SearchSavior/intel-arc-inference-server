#pragma once
#include <array>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>

namespace kernels {

// One row of a model's kernel table (cmake/kernel_table.cmake): the role and numbers the engine binds a variant by,
// and its binary's name. A row without a role is bound through a shared name function or composed by the engine.
struct Variant {
  std::string_view role;
  std::array<unsigned, 4> key;
  std::string_view name;
};

[[noreturn]] inline void missing_variant(std::string_view role, const std::array<unsigned, 4>& key) {
  std::fprintf(stderr, "kernels: no variant %.*s(%u, %u, %u, %u) is built\n", int(role.size()), role.data(), key[0],
               key[1], key[2], key[3]);
  std::abort();
}

// The variant a role binds at these numbers. A constant's lookup runs at compile time, so a removed row fails the
// build; a lookup at run time stops the process on a missing row (the names tests reach every one first).
constexpr std::string_view variant(std::span<const Variant> table, std::string_view role,
                                   std::array<unsigned, 4> key = {}) {
  for (const Variant& v : table)
    if (v.role == role && v.key == key) return v.name;
  missing_variant(role, key);
}

}  // namespace kernels
