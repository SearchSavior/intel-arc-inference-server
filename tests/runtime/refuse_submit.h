// A submit the driver refuses, for the tests of what a half-started pair of cards leaves behind (include it in the
// test's one source file): the definition below stands before the loader's in the program. refuse_main = n: the n-th
// zeCommandQueueExecuteCommandLists from now on the arming thread returns out of device memory (once); refuse_side the
// same on every other thread (the two-card engines submit card 1's list there).
#pragma once
#include <dlfcn.h>
#include <level_zero/ze_api.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <string>
#include <thread>

inline std::atomic<int> refuse_main{0}, refuse_side{0};
inline std::thread::id refuse_thread;

extern "C" ze_result_t zeCommandQueueExecuteCommandLists(ze_command_queue_handle_t q, uint32_t n,
                                                         ze_command_list_handle_t* l, ze_fence_handle_t f) {
  static const auto real = reinterpret_cast<decltype(&zeCommandQueueExecuteCommandLists)>(
      dlsym(RTLD_NEXT, "zeCommandQueueExecuteCommandLists"));
  std::atomic<int>& left = std::this_thread::get_id() == refuse_thread ? refuse_main : refuse_side;
  if (left > 0 && --left == 0) return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
  return real(q, n, l, f);
}

// `call` with that submit refused: true when it was reached and `call` threw its error within 10 s.
inline bool submit_refused(const char* what, int main, int side, const std::function<void()>& call) {
  refuse_thread = std::this_thread::get_id();
  refuse_main = main;
  refuse_side = side;
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  try {
    call();
  } catch (const std::exception& x) {
    err = x.what();
  }
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const bool ok = refuse_main == 0 && refuse_side == 0 &&
                  err.find("ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY") != std::string::npos && s < 10.0;
  refuse_main = refuse_side = 0;
  std::printf("refused: %s: %s after %.2f s%s\n", what, err.empty() ? "NO ERROR" : err.c_str(), s, ok ? "" : " WRONG");
  return ok;
}
