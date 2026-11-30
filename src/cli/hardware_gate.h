#pragma once
// The hardware gate on the devices the driver shows (cli/hardware_check.h holds the rule and its reasons).
#include <cstdio>
#include <print>
#include <vector>

#include "cli/hardware_check.h"
#include "l0/context.h"

namespace cli {

// The gate on the devices the driver shows. Opens no context and reads no model file.
inline Hardware hardware_gate() {
  const std::vector<l0::GpuInfo> gpus = l0::Context::gpu_infos();
  const CardModel* model = gpus.size() == 2 ? card_model(gpus[0].device_id) : nullptr;
  const bool peer = model && model->support != CardSupport::Unsupported &&
                    gpus[0].vendor_id == kIntelVendor && gpus[1].vendor_id == kIntelVendor &&
                    gpus[0].device_id == gpus[1].device_id &&
                    l0::Context::peer_access(0, 1) && l0::Context::peer_access(1, 0);
  Hardware hw = check_hardware(gpus, peer);
  for (uint32_t i = 0; i < hw.cards; ++i) std::println(stderr, "{}", card_line(hw.gpus[i], i));
  if (hw.untested)
    std::println(stderr, "note: this engine is tuned and tested on the Intel Arc Pro B70; the B65 runs the same "
                         "kernels but has not been tested");
  return hw;
}

}  // namespace cli
