#pragma once
// The CLIs run on one or two Intel Arc Pro B70 or B65 cards. Two visible cards must be the same model
// and have peer access in both directions. All cards use the B70's kernels and grid shapes.
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

#include "l0/gpu_info.h"

namespace cli {

enum class CardSupport { Tested, Untested, Unsupported };

struct CardModel {
  uint32_t device_id;
  const char* name;
  CardSupport support;
};
inline constexpr uint32_t kIntelVendor = 0x8086;
inline constexpr CardModel kCardModels[] = {
    {0xE223, "Intel Arc Pro B70", CardSupport::Tested},
    {0xE222, "Intel Arc Pro B65", CardSupport::Untested},
    {0xE211, "Intel Arc Pro B60", CardSupport::Unsupported},
};

struct Hardware {
  uint32_t cards = 0;       // visible supported cards: 1 or 2
  size_t card_bytes = 0;    // the smallest visible card's memory (zeDeviceGetMemoryProperties)
  bool untested = false;
  std::vector<l0::GpuInfo> gpus;
};

inline std::string hex4(uint32_t v) {
  std::string b;
  b = std::format("0x{:04X}", v);
  return b;
}

inline const CardModel* card_model(uint32_t id) {
  for (const CardModel& model : kCardModels)
    if (model.device_id == id) return &model;
  return nullptr;
}

inline std::string card_line(const l0::GpuInfo& gpu, uint32_t index) {
  const CardModel* model = card_model(gpu.device_id);
  return std::format("card {}: {} ({}), {} Xe-cores, {} EUs, {} MHz, {:.1f} GB", index,
                     model ? model->name : gpu.name, hex4(gpu.device_id), gpu.xe_cores, gpu.eus,
                     gpu.max_clock_mhz, gpu.memory_bytes / 1e9);
}

// The rule, on what the driver reported (pure: the host test drives it). `peer` is the peer access both ways
// between GPUs 0 and 1, read only when two are visible.
inline Hardware check_hardware(const std::vector<l0::GpuInfo>& gpus, bool peer) {
  if (gpus.empty())
    throw std::runtime_error("no GPU: Level Zero shows none (is ZE_AFFINITY_MASK hiding the cards?) - b70 supports "
                             "the Intel Arc Pro B70 and B65");
  if (gpus.size() > 2)
    throw std::runtime_error(std::to_string(gpus.size()) + " GPUs visible: b70 supports the Intel Arc Pro B70 and B65 "
                             "and can use up to two cards - pick them with ZE_AFFINITY_MASK (e.g. ZE_AFFINITY_MASK=0,1)");
  Hardware hw;
  hw.cards = uint32_t(gpus.size());
  for (size_t i = 0; i < gpus.size(); ++i) {
    const l0::GpuInfo& g = gpus[i];
    const std::string which = "GPU " + std::to_string(i) + " (" + g.name + ", device id " + hex4(g.device_id) + ")";
    if (g.vendor_id != kIntelVendor)
      throw std::runtime_error(which + " is not an Intel GPU (vendor " + hex4(g.vendor_id) +
                               "): b70 supports the Intel Arc Pro B70 and B65");
    const CardModel* m = card_model(g.device_id);
    if (m == nullptr)
      throw std::runtime_error(which + " is not a supported card: b70 supports the Intel Arc Pro B70 and B65");
    if (m->support == CardSupport::Unsupported)
      throw std::runtime_error(which + " is an " + m->name + ": not yet tested on this machine - b70 supports "
                               "the Intel Arc Pro B70 and B65");
    if (i != 0 && g.device_id != gpus[0].device_id)
      throw std::runtime_error(std::string("cannot use an ") + card_model(gpus[0].device_id)->name + " with an " +
                               m->name + ": use one visible card (ZE_AFFINITY_MASK=0 or 1) or two of the same model");
    hw.untested |= m->support == CardSupport::Untested;
    if (hw.card_bytes == 0 || g.memory_bytes < hw.card_bytes) hw.card_bytes = g.memory_bytes;
  }
  if (gpus.size() == 2 && !peer)
    throw std::runtime_error("two GPUs visible but they cannot access each other's memory (zeDeviceCanAccessPeer is "
                             "false; docs/01-hardware.md) - b70 needs peer access between its two cards; run on one "
                             "with ZE_AFFINITY_MASK=0");
  hw.gpus = gpus;
  return hw;
}

}  // namespace cli
