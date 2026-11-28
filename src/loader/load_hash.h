#pragma once
// B70_Q4_LOAD_HASH=1: a hash of every loaded buffer, in a fixed order (device memory read back, host memory as it is) -
// for comparing two loader versions byte for byte (Flash-Next's load, Qwen3.8's and Ornith's).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <string_view>
#include <vector>

#include "common/copy_chunks.h"
#include "l0/cmdlist.h"
#include "l0/memory.h"
#include "loader/loader.h"

namespace loader {

inline bool load_hash_on() {
  const char* e = std::getenv("B70_Q4_LOAD_HASH");
  return e && std::string_view(e) == "1";
}

class LoadHash {
 public:
  void mem(l0::CmdList& imm, const l0::Mem* m) {
    if (!m) return;
    ++buffers_;
    bytes_ += m->size();
    if (m->kind() != l0::MemKind::Device) return add(m->as<uint8_t>(), m->size());
    std::vector<uint8_t> buf(std::min(m->size(), common::kMaxCopyChunk));
    for (size_t off = 0; off < m->size(); off += buf.size()) {
      const size_t n = std::min(buf.size(), m->size() - off);
      imm.copy(buf.data(), m->as<uint8_t>() + off, n);
      add(buf.data(), n);
    }
  }
  void weight(l0::CmdList& imm, const DeviceWeight* w) {
    if (!w) return;
    mem(imm, &w->mem);
    mem(imm, w->scales.get());
  }
  std::string done() {
    const std::string r = std::format("{:016x} ({:d} buffers, {:d} B)", h_, buffers_, bytes_);
    h_ = 0xcbf29ce484222325ull;
    buffers_ = bytes_ = 0;
    return r;
  }

 private:
  void add(const uint8_t* p, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      uint64_t w;
      std::memcpy(&w, p + i, 8);
      h_ = (h_ ^ w) * 0x100000001b3ull;
    }
    for (; i < n; ++i) h_ = (h_ ^ p[i]) * 0x100000001b3ull;
  }
  uint64_t h_ = 0xcbf29ce484222325ull;
  size_t buffers_ = 0, bytes_ = 0;
};

}  // namespace loader
