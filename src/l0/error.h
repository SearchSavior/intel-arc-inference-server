#pragma once
#include <level_zero/ze_api.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/card_fault.h"

namespace l0 {
const char* result_name(ze_result_t r);
struct Error : std::runtime_error {
  ze_result_t result;
  Error(const char* call, ze_result_t r)
      : std::runtime_error(std::string(call) + " -> " + result_name(r)), result(r) {
    if (r == ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY) common::count_refused();
  }
};
// `call` returned ZE_RESULT_ERROR_DEVICE_LOST: the driver has reset a card and nothing in this process can use it again.
// The card and the remedy on stderr, then the end of the process (common/card_fault.h): in a server it throws CardFault.
[[noreturn]] void device_lost(const char* call);
// Work that will not end (`call` still returned `r`): its list can be neither destroyed nor its memory freed - the
// driver waits for it without a bound. The reason on stderr, then the end of the process; in a server work_stuck throws
// CardFault, and end_process, for destructors, never returns.
[[noreturn]] void work_stuck(const char* call, ze_result_t r);
[[noreturn]] void end_process(const char* call, ze_result_t r);

// `wait(timeout_ns)`, a driver's host wait, in pieces of a second: a wait for one card ends with CardFault soon after
// another thread met a fault, however long its own bound is.
template <class F>
ze_result_t wait_in_pieces(uint64_t timeout_ns, F wait) {
  constexpr uint64_t kPiece = 1'000'000'000;
  for (uint64_t left = timeout_ns;;) {
    const uint64_t t = std::min(left, kPiece);
    const ze_result_t r = wait(t);
    if (r != ZE_RESULT_NOT_READY) return r;
    if (left != UINT64_MAX) left -= t;
    if (left == 0) return r;
    common::throw_if_faulted();
  }
}

// Work that outlasted two long waits in a row will not end: the engines bound a step at 30 s and a prompt pass at
// 120 s, a step takes milliseconds and the longest prompt chunk 17 s.
struct Overdue {
  static constexpr uint64_t kLong = 20'000'000'000;
  bool once = false;
  void waited(const char* call, uint64_t timeout_ns, ze_result_t r) {
    if (r != ZE_RESULT_NOT_READY) once = false;
    else if (timeout_ns >= kLong && std::exchange(once, true)) work_stuck(call, r);
  }
};
inline void check(ze_result_t r, const char* call) {
  if (r == ZE_RESULT_SUCCESS) return;
  if (r == ZE_RESULT_ERROR_DEVICE_LOST) device_lost(call);
  throw Error(call, r);
}
}  // namespace l0

// Every Level Zero call goes through this.
#define ZE_CHECK(call) ::l0::check((call), #call)
