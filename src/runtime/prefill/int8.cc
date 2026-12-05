#include "runtime/prefill/int8.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/prefill/pf_kernels.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/int8_signs.h"
#include "runtime/prefill/profile.h"

namespace runtime::prefill {
namespace {
constexpr uint32_t kNs = kernels::kPfSlabWidth;
constexpr uint32_t kRotBlock = 1024;
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::prefill::linear_i8: " + what);
}

// What pf_colmax_rot / pf_requant_rot need of the weight: int4, either layout,
// zero-extended 1024-k rotation blocks up to the largest K the scratch holds.
void check_weight(const loader::DeviceWeight& w, uint32_t max_k) {
  const model::GemvShape& sh = w.shape;
  require(w.kind == model::WeightKind::Int4, "the h8 path's linears are all int4; this one is not");
  require(sh.K % 64 == 0, "K is not a whole number of int4 scale groups");
  require(int8_padded_k(sh.K) <= max_k, "rotated K = " + std::to_string(int8_padded_k(sh.K)) + " exceeds the int8 scratch's " +
                             std::to_string(max_k));
  require(sh.layout == 0 || sh.layout == 1, "layout " + std::to_string(sh.layout) + " is neither 0 nor 1");
  require(sh.layout != 0 || w.scales != nullptr, "layout 0 weight has no independent scales allocation");
}

// The walk's slab: the whole 1024-column slabs w8_slab ([max_k / 4][1024] u32, max_k x 1024 bytes)
// holds at this rotated K, at most N.
uint32_t slab_cols(const model::GemvShape& sh, uint32_t max_k) {
  return std::min(sh.N, max_k / int8_padded_k(sh.K) * kNs);
}

// Everything linear_l0's walks require, on the h8 path. `rows`: the fewer of the two
// scratches' chunk caps (PrefillScratch's partials, Int8State's xq / xs).
void check_walk(const loader::DeviceWeight& w, uint32_t M, uint32_t max_k, uint32_t rows) {
  check_weight(w, max_k);
  const model::GemvShape& sh = w.shape;
  require(sh.N % kNs == 0, "N = " + std::to_string(sh.N) + " is not a whole number of 1024-column slabs");
  require(M > 0 && pad256(M) <= rows,
          "M = " + std::to_string(M) + " padded to 256 exceeds the " + std::to_string(rows) +
              "-row scratch (the chunk cap)");
}

// The shared walk: quantise x once, then per slab requant into w8_slab and one
// GEMM whose output pointer and pitch `c_at(n0)` / `ldc` choose the epilogue.
// A slab is as many 1024-column slabs as w8_slab holds at this K (gate||up's K 5120:
// 3072 columns, down's 17408: 1024) - fewer, larger launches, the same bytes.
// All on cx's in-order list; no host wait except the instrument's.
template <class COut>
void walk(Context& cx, KernelCache& kc, Int8State& q, const loader::DeviceWeight& w,
          const uint16_t* x, uint32_t M, bool silu, COut c_at, uint32_t ldc, bool resid = false,
          bool bf16_out = false) {
  const model::GemvShape& sh = w.shape;
  const std::pair<l0::Mem, l0::Mem>& sc = q.scales(cx, kc, w);   // cached after the first call
  const uint32_t Mp = pad256(M);
  const uint32_t Kq = int8_padded_k(sh.K);
  const uint32_t ldxq = Kq / 2;
  const l0::Mem& sgn = q.signs_f32(Kq);
  const l0::Mem& bits = q.sign_bits(Kq);
  l0::Kernel& quant = kc(kernels::pf_quant_had_variant(sh.K), "pf_quant_had");
  l0::Kernel& requant = kc(kernels::pf_requant_rot_variant(sh.layout, sh.K != int8_padded_k(sh.K)), "pf_requant_rot");
  l0::Kernel& gemm =
      kc(bf16_out ? std::string("pf_gemm_i8_B16") : kernels::pf_gemm_i8_variant(silu, resid), "pf_gemm_i8");
  const uint16_t* sig = silu ? kc.silu_table(cx) : nullptr;   // the SiLU epilogue's table (SILU_SIG)
  const void* scales = sh.layout == 0 ? w.scales->ptr() : nullptr;
  const float* ws = sc.first.as<float>();
  l0::Mem& w8 = q.w8_slab();
  const uint32_t ns = slab_cols(sh, q.max_k());

  // x [pad256(M)][K] at pitch K -> xq [pad256(M)][Kq] int8, xs [pad256(M)].
  cx.launch(quant, Mp, 1, 1,
            {PtrArg(x), PtrArg(sgn.ptr()), PtrArg(q.xq().ptr()), PtrArg(q.xs().ptr()),
             arg_val(sh.K)});
  profile_wait(cx, Phase::kI8Quant);
  for (uint32_t n0 = 0; n0 < sh.N; n0 += ns) {
    const uint32_t wn = std::min(ns, sh.N - n0);
    cx.launch(requant, wn / 16, int8_padded_k(sh.K) / kRotBlock, 1,
              {PtrArg(w.mem.ptr()), PtrArg(scales), PtrArg(bits.ptr()), PtrArg(sc.second.ptr()),
               PtrArg(w8.ptr()), arg_val(n0), arg_val(sh.N), arg_val(sh.K), arg_val(wn)});
    profile_wait(cx, Phase::kI8Requant);
    if (silu)
      cx.launch(gemm, Mp / 256, wn / kernels::kPfGemmI8WgN, 1,
                {PtrArg(q.xq().ptr()), PtrArg(q.xs().ptr()), PtrArg(w8.ptr()), PtrArg(ws + n0),
                 PtrArg(c_at(n0)), arg_val(Mp), arg_val(Kq), arg_val(wn), arg_val(ldxq), arg_val(wn),
                 arg_val(ldc), PtrArg(sig)});
    else
      cx.launch(gemm, Mp / 256, wn / kernels::kPfGemmI8WgN, 1,
                {PtrArg(q.xq().ptr()), PtrArg(q.xs().ptr()), PtrArg(w8.ptr()), PtrArg(ws + n0),
                 PtrArg(c_at(n0)), arg_val(resid ? M : Mp), arg_val(Kq), arg_val(wn), arg_val(ldxq),
                 arg_val(wn), arg_val(ldc)});
    profile_wait(cx, Phase::kI8Gemm);
  }
}
}  // namespace

Int8State::Int8State(l0::Context& ctx, uint32_t max_k, uint32_t chunk_cap)
    : ctx_(ctx),
      max_k_(max_k),
      chunk_cap_(chunk_cap),
      imm_(l0::CmdList::immediate(ctx)),
      // runtime/buffer_sizes.h: int8 [chunk_cap][max_k], fp32
      // [chunk_cap], u32 [max_k / 4][kNs] - the sizes the memory planner adds up.
      xq_(ctx, l0::MemKind::Device, int8_scratch_sizes(max_k, chunk_cap).xq),
      xs_(ctx, l0::MemKind::Device, int8_scratch_sizes(max_k, chunk_cap).xs),
      w8_(ctx, l0::MemKind::Device, int8_scratch_sizes(max_k, chunk_cap).w8) {}

const l0::Mem& Int8State::signs_f32(uint32_t K) {
  auto it = signs_.find(K);
  if (it == signs_.end()) {
    const std::vector<float> d = int8_signs(K);
    it = signs_.emplace(K, l0::Mem(ctx_, l0::MemKind::Device, d.size() * 4)).first;
    imm_.copy(it->second.ptr(), d.data(), d.size() * 4);
  }
  return it->second;
}

const l0::Mem& Int8State::sign_bits(uint32_t K) {
  auto it = bits_.find(K);
  if (it == bits_.end()) {
    const std::vector<uint32_t> b = int8_sign_bits(K);
    it = bits_.emplace(K, l0::Mem(ctx_, l0::MemKind::Device, b.size() * 4)).first;
    imm_.copy(it->second.ptr(), b.data(), b.size() * 4);
  }
  return it->second;
}

const std::pair<l0::Mem, l0::Mem>& Int8State::scales(Context& cx, KernelCache& kc,
                                                     const loader::DeviceWeight& w) {
  auto it = scales_.find(w.mem.ptr());
  if (it != scales_.end()) return it->second;
  check_weight(w, max_k_);
  return compute_scales(cx, kc, w.mem.ptr(), w.shape.layout == 0 ? w.scales->ptr() : nullptr,
                        w.shape);
}

const std::pair<l0::Mem, l0::Mem>& Int8State::compute_scales(Context& cx, KernelCache& kc,
                                                             const void* qw, const void* scales,
                                                             const model::GemvShape& sh) {
  require(sh.N % 16 == 0, "N = " + std::to_string(sh.N) + " is not a whole number of 16-column tiles");
  // colmax[n] = float bits of max_k |(W R_K)[k, n]|, by atomic_max over blocks
  // from zero, then ws = max / 127 (1 for an all-zero column), inv = 1 / ws.
  const std::vector<uint32_t> zero(sh.N, 0u);
  l0::Mem colmax(ctx_, l0::MemKind::Device, size_t{sh.N} * 4);
  imm_.copy(colmax.ptr(), zero.data(), zero.size() * 4);
  const l0::Mem& bits = sign_bits(int8_padded_k(sh.K));
  cx.launch(kc(kernels::pf_requant_rot_variant(sh.layout, sh.K != int8_padded_k(sh.K)), "pf_colmax_rot"), sh.N / 16,
            int8_padded_k(sh.K) / kRotBlock, 1,
            {PtrArg(qw), PtrArg(scales), PtrArg(bits.ptr()), PtrArg(colmax.ptr()),
             arg_val(0u), arg_val(sh.N), arg_val(sh.K)});
  // Profiled, its own bucket: a bare wait left these launches to the walk's first phase wait
  // (73.9 of the 114.3 ms "norm" row at 4k l0-int8, trace). Unprofiled, cx.wait().
  timed_wait(cx, Phase::kSetup);
  std::vector<uint32_t> mx(sh.N);
  imm_.copy(mx.data(), colmax.ptr(), mx.size() * 4);
  std::vector<float> ws(sh.N), inv(sh.N);
  for (uint32_t n = 0; n < sh.N; ++n) {
    float m;
    std::memcpy(&m, &mx[n], 4);
    ws[n] = m > 0.0f ? m / 127.0f : 1.0f;
    inv[n] = 1.0f / ws[n];
  }
  l0::Mem dws(ctx_, l0::MemKind::Device, ws.size() * 4);
  l0::Mem dinv(ctx_, l0::MemKind::Device, inv.size() * 4);
  imm_.copy(dws.ptr(), ws.data(), ws.size() * 4);
  imm_.copy(dinv.ptr(), inv.data(), inv.size() * 4);
  return scales_.emplace(qw, std::pair<l0::Mem, l0::Mem>(std::move(dws), std::move(dinv)))
      .first->second;
}

l0::Mem& Int8State::xq() { return xq_; }
l0::Mem& Int8State::xs() { return xs_; }
l0::Mem& Int8State::w8_slab() { return w8_; }

size_t Int8State::bytes() const {
  size_t b = xq_.size() + xs_.size() + w8_.size();
  for (const auto& [ptr, p] : scales_) b += p.first.size() + p.second.size();
  return b;
}

size_t linear_i8_launches(const model::GemvShape& sh, uint32_t max_k) {
  const uint32_t ns = slab_cols(sh, max_k);
  return 1 + 2 * size_t((sh.N + ns - 1) / ns);
}

void linear_i8(Context& cx, KernelCache& kc, PrefillScratch& s, Int8State& q,
               const loader::DeviceWeight& w, const uint16_t* x, uint32_t M, float* out, uint16_t* resid,
               bool bf16_out) {
  check_walk(w, M, q.max_k(), std::min(q.chunk_cap(), s.chunk_cap()));
  const model::GemvShape& sh = w.shape;
  if (resid) {   // the sums folded into the bf16 residual in the store, `partials` untouched
    require(!out && !bf16_out, "the residual fold replaces partials, not a tensor-parallel or bf16 output");
    walk(cx, kc, q, w, x, M, /*silu=*/false, [resid](uint32_t n0) { return resid + n0; }, sh.N, /*resid=*/true);
    return;
  }
  require(out != nullptr || s.partials.size() >= size_t(pad256(M)) * sh.N * 4,
          "`partials` is smaller than the [pad256(M)][N] fp32 this linear writes");
  if (!out) out = s.partials.as<float>();
  if (bf16_out) {   // the B16 epilogue's pitch is in bf16 elements
    uint16_t* ob = reinterpret_cast<uint16_t*>(out);
    walk(cx, kc, q, w, x, M, /*silu=*/false, [ob](uint32_t n0) { return reinterpret_cast<float*>(ob + n0); }, sh.N,
         /*resid=*/false, /*bf16_out=*/true);
    return;
  }
  walk(cx, kc, q, w, x, M, /*silu=*/false, [out](uint32_t n0) { return out + n0; }, sh.N);
}

void linear_i8_silu(Context& cx, KernelCache& kc, PrefillScratch& s, Int8State& q,
                    const loader::DeviceWeight& w, const uint16_t* x, uint32_t M,
                    uint16_t* out, uint32_t ldx) {
  // partials untouched: the epilogue writes bf16 x straight into `out` (pad256(M) rows of
  // it, inside the scratch's x, which has chunk_cap rows)
  check_walk(w, M, q.max_k(), std::min(q.chunk_cap(), s.chunk_cap()));
  const model::GemvShape& sh = w.shape;
  require(size_t(ldx) * 2 == size_t(sh.N),
          "ldx = " + std::to_string(ldx) + " is not N/2 for N = " + std::to_string(sh.N));
  // Every slab base is a multiple of 1024 and hence of 32, which keeps the
  // kernel's "atom 0 is gate" true of the global column too.
  static_assert(kNs % 32 == 0, "the slab width must keep the gate||up 32-column phase");
  walk(cx, kc, q, w, x, M, /*silu=*/true, [out](uint32_t n0) { return out + n0 / 2; }, ldx);
}

}  // namespace runtime::prefill
