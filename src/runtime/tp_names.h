#pragma once
// Every kernel Qwen3.8's tensor-parallel lists bind, by name, from the shapes a card's lists are captured at
// (model::tp_card_desc, the MTP head at model::qwen38()'s): one place for what runtime/capture.cc's TP walks and the
// prompt pass (runtime/prefill/tp_prefill.cc) load. capture.cc binds a TP list's kernels only from tp_decode_names();
// tests/kernels/qwen38_tp_names_test.cc holds both sets to the binaries the tp kernel table builds.
#include <set>
#include <string>

namespace runtime {

// The union over every list a TpEngine captures on either card: the decode list (both crossings), the MTP verify lists
// at M = 1..MtpBuffers::kSlots, the draft lists (with and without the draft probability) and the tap verify lists at
// M = 1..TapVerifyDims::kSlots, bf16 and int8 KV, each verify width's attention as v2 and as DPAS where it is built.
const std::set<std::string>& tp_decode_names();

// The prompt pass's kernels at the card's heads and shapes (step_tp_unit's units on both backends, the tp fold, the
// head's KV, the card's head and argmax), bf16 and int8 KV. The shared pf_gemm forms the linears tile with carry no
// shape and are not listed.
const std::set<std::string>& tp_prefill_names();

}  // namespace runtime
