#pragma once
#include <string>

// Which backend Engine::prefill() runs a chunk on. Header-only and
// dependency-free so runtime/engine.h (the decode library) can name it without linking the
// prefill host library. Both run every GEMM on the Level Zero list; L0Int8 is L0 for
// everything but the int4 linears (attention, GDN, norms, the head, replay and the launch
// accounting of everything else are the same walk).
namespace runtime {

enum class PrefillBackend {
  L0,        // every GEMM on the Level Zero list, no host waits (the default)
  L0Int8,    // L0, with the int4 linears on the h8 int8 path (opt-in); on a dense model every prompt linear
             // (since 2026-11-21 the mixer linears too); a MoE model: W4A8 routed experts
             // only, its mixer linears bf16 (runtime::l0_int8_bf16_linear)
};

inline const char* prefill_backend_name(PrefillBackend b) {
  return b == PrefillBackend::L0 ? "l0" : "l0-int8";
}

// The two spellings the CLIs accept. Returns false on anything else.
inline bool parse_prefill_backend(const std::string& s, PrefillBackend& out) {
  if (s == "l0") { out = PrefillBackend::L0; return true; }
  if (s == "l0-int8") { out = PrefillBackend::L0Int8; return true; }
  return false;
}

}  // namespace runtime
