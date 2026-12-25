#include "runtime/muse/muse_dflash.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/bf16.h"
#include "common/fq4.h"
#include "kernels/kernels.h"
#include "loader/muse15_repack.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "runtime/control.h"

namespace runtime::muse {
namespace {

constexpr uint32_t kM = kDflashM;          // 16
constexpr uint32_t kR = kM - 1;            // 15
constexpr uint32_t kAttnPb = 64;
constexpr uint32_t kPfBatch = 64;          // prefill context projection tile (multiple of 64 for muse_pf_gemm_fq4)

uint64_t fnv1a_add(uint64_t h, const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

std::vector<float> bf16_to_f32_vec(const uint16_t* src, size_t n) {
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = common::bf16_to_f32(src[i]);
  return out;
}

std::vector<uint16_t> transpose_bf16(const uint16_t* src, uint32_t N, uint32_t K) {
  // src is [N][K] -> dst is [K][N]
  std::vector<uint16_t> dst(size_t(K) * N);
  for (uint32_t n = 0; n < N; ++n) {
    const uint16_t* row = src + size_t(n) * K;
    for (uint32_t k = 0; k < K; ++k) dst[size_t(k) * N + n] = row[k];
  }
  return dst;
}

}  // namespace

l0::Kernel& MuseDFlash::kernel(const std::string& bin, const std::string& entry) {
  auto key = std::make_pair(bin, entry);
  auto it = kerns_.find(key);
  if (it != kerns_.end()) return *it->second;
  auto mit = mods_.find(bin);
  if (mit == mods_.end())
    mit = mods_.emplace(bin, std::make_unique<l0::Module>(ctx_, kernels::path(bin))).first;
  return *kerns_.emplace(std::move(key), std::make_unique<l0::Kernel>(mit->second->kernel(entry.c_str()))).first->second;
}

std::unique_ptr<l0::Mem> MuseDFlash::alloc_dev(const void* src, size_t bytes) {
  auto m = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, bytes);
  device_bytes_ += bytes;
  if (src) imm_.copy(m->ptr(), src, bytes);
  return m;
}

void MuseDFlash::upload_fq4(const std::string&, const std::vector<uint32_t>& codes,
                            const std::vector<uint16_t>& scale, const std::vector<uint16_t>& offset, uint32_t K,
                            uint32_t N, Fq4Linear& dst) {
  dst.K = K;
  dst.N = N;
  dst.codes = alloc_dev(codes.data(), codes.size() * 4);
  dst.scale = alloc_dev(scale.data(), scale.size() * 2);
  dst.offset = alloc_dev(offset.data(), offset.size() * 2);
}

MuseDFlash::MuseDFlash(l0::Context& ctx, l0::Queue& q, l0::CmdList& imm, const std::string& draft_snapshot,
                       const TargetView& target, uint32_t seqs)
    : ctx_(ctx),
      q_(q),
      imm_(imm),
      target_(target),
      seqs_(seqs),
      fence_(q) {
  if (seqs_ == 0 || seqs_ > kMaxSeqs)
    throw std::invalid_argument("muse dflash: seqs must be in 1.." + std::to_string(kMaxSeqs));
  const auto t0 = std::chrono::steady_clock::now();
  const std::string dir = loader::resolve_snapshot(draft_snapshot);
  const common::json::Value cfg = loader::read_json(dir + "config.json");
  d_ = model::dflash_desc_from_config(cfg);
  model::check_muse_dflash2(d_);
  if (target_.mask_row.size() != d_.hidden)
    throw std::invalid_argument("muse dflash: target mask_row width mismatch");
  if ((target_.tp_world != 1u && target_.tp_world != 2u) || target_.tp_rank >= target_.tp_world)
    throw std::invalid_argument("muse dflash: invalid tp_rank/tp_world");
  if (!target_.ctrl || !target_.emb_codes || !target_.head_codes || target_.head_K != d_.hidden ||
      target_.head_N != d_.vocab / target_.tp_world)
    throw std::invalid_argument("muse dflash: incomplete target view");

  const loader::SafetensorsSet set(dir, /*single_file_ok=*/true);
  auto req_fq4 = [&](const std::string& base, uint32_t K, uint32_t N) -> common::Fq4Packed {
    const auto& pc = set.tensors().at(base + ".weight_packed");
    const auto& sc = set.tensors().at(base + ".weight_scale");
    const auto& of = set.tensors().at(base + ".weight_offset");
    if (pc.dtype != "U8" || sc.dtype != "F16" || of.dtype != "F16")
      throw std::runtime_error("muse dflash: unexpected dtype on " + base);
    if (pc.shape != std::vector<uint64_t>{N, K / 2} || sc.shape != std::vector<uint64_t>{N, K / 256} ||
        of.shape != std::vector<uint64_t>{N, K / 256})
      throw std::runtime_error("muse dflash: unexpected shape on " + base);
    return {K, N, set.data(pc), reinterpret_cast<const uint16_t*>(set.data(sc)),
            reinterpret_cast<const uint16_t*>(set.data(of))};
  };
  auto req_bf16 = [&](const std::string& name, const std::vector<uint64_t>& shape) -> const uint16_t* {
    const auto& info = set.tensors().at(name);
    if (info.dtype != "BF16" || info.shape != shape)
      throw std::runtime_error("muse dflash: unexpected dtype/shape on " + name);
    return reinterpret_cast<const uint16_t*>(set.data(info));
  };

  const uint32_t tw = target_.tp_world, tr = target_.tp_rank;
  const uint32_t H = d_.hidden, I = d_.inter, q_n = d_.q_n(), kv_n = d_.kv_n();
  const uint32_t q_heads_loc = d_.q_heads / tw;
  const uint32_t q_n_loc = q_n / tw, kv_n_loc = kv_n / tw, qkv_n_loc = q_n_loc + 2 * kv_n_loc, I_loc = I / tw;
  const uint32_t kproj_n = d_.kproj_n(), rank = d_.sel_rank, fc_k = d_.fc_k(H);

  // fc: [H, 5 * H] fractional_q4 -> layout-0 (replicated)
  {
    loader::MuseHostLinear hl;
    loader::muse_linear_init(fc_k, H, hl);
    loader::muse_repack_rows(req_fq4("fc", fc_k, H), H, 0, hl);
    upload_fq4("fc", hl.codes, hl.scale, hl.offset, fc_k, H, fc_);
  }

  // Top-level norms (plain w, NOT 1 + w)
  const std::vector<float> hn = bf16_to_f32_vec(req_bf16("hidden_norm.weight", {H}), H);
  const std::vector<float> fn = bf16_to_f32_vec(req_bf16("norm.weight", {H}), H);
  hidden_norm_ = alloc_dev(hn.data(), hn.size() * 4);
  final_norm_ = alloc_dev(fn.data(), fn.size() * 4);

  // Content fingerprint for PrefixCache key
  key_ = 14695981039346656037ull;
  key_ = fnv1a_add(key_, &d_.layers, sizeof(d_.layers));
  key_ = fnv1a_add(key_, &d_.hidden, sizeof(d_.hidden));
  key_ = fnv1a_add(key_, &d_.block, sizeof(d_.block));
  key_ = fnv1a_add(key_, hn.data(), hn.size() * 4);
  key_ = fnv1a_add(key_, fn.data(), fn.size() * 4);

  // Layers (TP-sharded: QKV & Gate|Up column-split, O & Down row-split along K/group-256 boundaries; conv/norms replicated)
  layers_.resize(d_.layers);
  std::vector<float> qk_all(size_t(d_.layers) * 2 * d_.head_dim);
  for (uint32_t l = 0; l < d_.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    Layer& ly = layers_[l];
    {
      loader::MuseHostLinear hl;
      loader::muse_linear_init(H, qkv_n_loc, hl);
      loader::muse_repack_slice_into(req_fq4(p + "self_attn.q_proj", H, q_n), tr * q_n_loc, q_n_loc, qkv_n_loc, 0, 0,
                                     H / 8, 0, H / 256, hl.codes.data(), hl.scale.data(), hl.offset.data());
      loader::muse_repack_slice_into(req_fq4(p + "self_attn.k_proj", H, kv_n), tr * kv_n_loc, kv_n_loc, qkv_n_loc,
                                     q_n_loc, 0, H / 8, 0, H / 256, hl.codes.data(), hl.scale.data(), hl.offset.data());
      loader::muse_repack_slice_into(req_fq4(p + "self_attn.v_proj", H, kv_n), tr * kv_n_loc, kv_n_loc, qkv_n_loc,
                                     q_n_loc + kv_n_loc, 0, H / 8, 0, H / 256, hl.codes.data(), hl.scale.data(),
                                     hl.offset.data());
      upload_fq4(p + "qkv", hl.codes, hl.scale, hl.offset, H, qkv_n_loc, ly.qkv);
    }
    {
      loader::MuseHostLinear hl;
      loader::muse_linear_init(q_n_loc, H, hl);
      loader::muse_repack_slice_into(req_fq4(p + "self_attn.o_proj", q_n, H), 0, H, H, 0, tr * (q_n_loc / 8),
                                     (tr + 1) * (q_n_loc / 8), tr * (q_n_loc / 256), (tr + 1) * (q_n_loc / 256),
                                     hl.codes.data(), hl.scale.data(), hl.offset.data());
      upload_fq4(p + "o", hl.codes, hl.scale, hl.offset, q_n_loc, H, ly.o);
    }
    {
      loader::MuseHostLinear hl;
      loader::muse_linear_init(H, 2 * I_loc, hl);
      loader::muse_repack_slice_into(req_fq4(p + "mlp.gate_proj", H, I), tr * I_loc, I_loc, 2 * I_loc, 0, 0, H / 8, 0,
                                     H / 256, hl.codes.data(), hl.scale.data(), hl.offset.data());
      loader::muse_repack_slice_into(req_fq4(p + "mlp.up_proj", H, I), tr * I_loc, I_loc, 2 * I_loc, I_loc, 0, H / 8, 0,
                                     H / 256, hl.codes.data(), hl.scale.data(), hl.offset.data());
      upload_fq4(p + "gate_up", hl.codes, hl.scale, hl.offset, H, 2 * I_loc, ly.gate_up);
    }
    {
      loader::MuseHostLinear hl;
      loader::muse_linear_init(I_loc, H, hl);
      loader::muse_repack_slice_into(req_fq4(p + "mlp.down_proj", I, H), 0, H, H, 0, tr * (I_loc / 8),
                                     (tr + 1) * (I_loc / 8), tr * (I_loc / 256), (tr + 1) * (I_loc / 256),
                                     hl.codes.data(), hl.scale.data(), hl.offset.data());
      upload_fq4(p + "down", hl.codes, hl.scale, hl.offset, I_loc, H, ly.down);
    }

    auto akp = transpose_bf16(req_bf16(p + "attention_conv.kernel_projection.weight", {kproj_n, H}), kproj_n, H);
    auto mkp = transpose_bf16(req_bf16(p + "mlp_conv.kernel_projection.weight", {kproj_n, H}), kproj_n, H);
    ly.attn_kproj = alloc_dev(akp.data(), akp.size() * 2);
    ly.mlp_kproj = alloc_dev(mkp.data(), mkp.size() * 2);

    auto ab = bf16_to_f32_vec(req_bf16(p + "attention_conv.base_kernel", {2, 2, H}), size_t(4) * H);
    auto mb = bf16_to_f32_vec(req_bf16(p + "mlp_conv.base_kernel", {2, 2, H}), size_t(4) * H);
    ly.attn_base = alloc_dev(ab.data(), ab.size() * 4);
    ly.mlp_base = alloc_dev(mb.data(), mb.size() * 4);

    auto in_n = bf16_to_f32_vec(req_bf16(p + "input_layernorm.weight", {H}), H);
    auto po_n = bf16_to_f32_vec(req_bf16(p + "post_attention_layernorm.weight", {H}), H);
    ly.in_norm = alloc_dev(in_n.data(), in_n.size() * 4);
    ly.post_norm = alloc_dev(po_n.data(), po_n.size() * 4);

    auto qn = bf16_to_f32_vec(req_bf16(p + "self_attn.q_norm.weight", {d_.head_dim}), d_.head_dim);
    auto kn = bf16_to_f32_vec(req_bf16(p + "self_attn.k_norm.weight", {d_.head_dim}), d_.head_dim);
    std::memcpy(qk_all.data() + size_t(l) * 2 * d_.head_dim, qn.data(), d_.head_dim * 4);
    std::memcpy(qk_all.data() + (size_t(l) * 2 + 1) * d_.head_dim, kn.data(), d_.head_dim * 4);
  }
  qk_norm_ = alloc_dev(qk_all.data(), qk_all.size() * 4);

  // Selector weights: only rank 0 runs df_select (saves 210 MB VRAM and one GEMM on Card 1 under TP=2).
  if (tr == 0u) {
    auto sp = transpose_bf16(req_bf16("candidate_selector.hidden_projection.weight", {rank, H}), rank, H);
    sel_proj_ = alloc_dev(sp.data(), sp.size() * 2);
    const uint16_t* pred_src = req_bf16("candidate_selector.predecessor_codebook", {d_.vocab, rank});
    const uint16_t* succ_src = req_bf16("candidate_selector.successor_codebook", {d_.vocab, rank});
    pred_ = alloc_dev(pred_src, size_t(d_.vocab) * rank * 2);
    succ_ = alloc_dev(succ_src, size_t(d_.vocab) * rank * 2);
  }
  mask_row_ = alloc_dev(target_.mask_row.data(), size_t(H) * 4);

  // RoPE inv_freq [head_dim / 2] fp32 (ROPE_INV=1 in df_prep / df_proj_wide)
  const uint32_t half = d_.head_dim / 2;
  std::vector<float> inv(half);
  for (uint32_t j = 0; j < half; ++j) inv[j] = float(1.0 / std::pow(d_.theta, double(2 * j) / double(d_.head_dim)));
  inv_freq_ = alloc_dev(inv.data(), inv.size() * 4);

  // Shared control & readback
  dctl_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Shared, sizeof(dflash::DFlashCtl));
  device_bytes_ += dctl_->size();
  std::memset(dctl_->ptr(), 0, dctl_->size());
  if (tr == 0u) {
    out_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Shared, sizeof(dflash::DFlashDraftOut));
    device_bytes_ += out_->size();
    std::memset(out_->ptr(), 0, out_->size());
  }

  // Persistent KV rings (one pair per slot, sharded along KV heads) & tap staging
  ring_k_.reserve(seqs_);
  ring_v_.reserve(seqs_);
  for (uint32_t s = 0; s < seqs_; ++s) {
    ring_k_.push_back(alloc_dev(nullptr, size_t(d_.layers) * kDflashRing * kv_n_loc * 2));
    ring_v_.push_back(alloc_dev(nullptr, size_t(d_.layers) * kDflashRing * kv_n_loc * 2));
  }
  step_taps_ = alloc_dev(nullptr, size_t(kM) * fc_k * 2);
  if (seqs_ > 1) commit_taps_ = alloc_dev(nullptr, size_t(kM) * fc_k * 2);
  const uint32_t tap_lanes = tw > 1u ? 2u : 1u;
  pf_taps_ = alloc_dev(nullptr, size_t(tap_lanes) * kDflashRing * fc_k * 2);

  // Scratch (M = 16, local TP widths)
  resid_ = alloc_dev(nullptr, size_t(kM) * H * 4);
  h_ = alloc_dev(nullptr, size_t(kM) * H * 4);
  x_ = alloc_dev(nullptr, size_t(kM) * H * 2);
  xa_ = alloc_dev(nullptr, size_t(kM) * std::max({H, q_n_loc, I_loc}) * 2);
  gout_ = alloc_dev(nullptr, size_t(kM) * std::max({H, qkv_n_loc, 2 * I_loc}) * 4);
  co_ = alloc_dev(nullptr, size_t(kM) * kproj_n * 4);
  qbuf_ = alloc_dev(nullptr, size_t(kM) * q_n_loc * (4 + 6));  // fp32 + split3 bf16
  kb_ = alloc_dev(nullptr, size_t(kM) * kv_n_loc * 4);
  vb_ = alloc_dev(nullptr, size_t(kM) * kv_n_loc * 4);
  part_ = alloc_dev(nullptr, size_t(q_heads_loc) * (kDflashRing / kAttnPb) * kM * (d_.head_dim + 2) * 4);
  kv_ = alloc_dev(nullptr, size_t(d_.layers) * kM * 2 * kv_n_loc * 4);
  const uint32_t head_n = target_.head_N;
  logits_ = alloc_dev(nullptr, size_t(kR) * head_n * 4);
  const uint32_t topk_chunks = (head_n + 4095u) / 4096u;
  tpart_ = alloc_dev(nullptr, size_t(kR) * topk_chunks * 16 * 8);
  cand_ = alloc_dev(nullptr, size_t(kR) * 16 * 4);
  unary_ = alloc_dev(nullptr, size_t(kR) * 16 * 4);
  if (tr == 0u) hid_ = alloc_dev(nullptr, size_t(kM) * rank * 4);
  if (tw > 1u) {
    tp_landing_ = alloc_dev(nullptr, size_t(2) * kM * (H / 2) * 4);
    tp_ctr_ = alloc_dev(nullptr, size_t(H / 256) * kM * 4);
    topk_ctr_ = alloc_dev(nullptr, size_t(kR) * 4);
    if (tr == 0u) topk_box_ = alloc_dev(nullptr, size_t(2) * kR * 32 * 4);
    reset_tp_crossings();
  }

  // Prefill context projection scratch (kPfBatch = 64 rows at a time, using muse_pf_gemm_fq4_A8_B1_S4)
  pf_bf16_ = alloc_dev(nullptr, size_t(kPfBatch) * std::max(H, qkv_n_loc) * 2);
  pf_f32_ = alloc_dev(nullptr, size_t(kPfBatch) * std::max(H, 2 * kv_n_loc) * 4);
  pf_x_ = alloc_dev(nullptr, size_t(kPfBatch) * H * 2);

  project_lists_.reserve(seqs_);
  for (uint32_t s = 0; s < seqs_; ++s) {
    slot_ = s;
    reset();
    project_lists_.push_back(l0::CmdList::regular(ctx_));
    record_project_list(s);
  }
  if (tw == 1u) {
    draft_lists_.reserve(seqs_);
    for (uint32_t s = 0; s < seqs_; ++s) {
      draft_lists_.push_back(l0::CmdList::regular(ctx_));
      record_draft_list(s);
    }
  }
  slot_ = 0;
  load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void MuseDFlash::reset_tp_crossings() {
  if (target_.tp_world <= 1u) return;
  imm_.fill(tp_landing_->ptr(), 0u, tp_landing_->size());
  imm_.fill(tp_ctr_->ptr(), 0u, tp_ctr_->size());
  imm_.fill(topk_ctr_->ptr(), 0u, topk_ctr_->size());
  if (topk_box_) imm_.fill(topk_box_->ptr(), 0u, topk_box_->size());
}

void MuseDFlash::finish_tp_init(void* peer_tp_landing, void* peer_topk_box, uint32_t spin_limit) {
  peer_tp_landing_ = peer_tp_landing;
  peer_topk_box_ = peer_topk_box;
  spin_limit_ = spin_limit;
  reset_tp_crossings();
  draft_lists_.clear();
  draft_lists_.reserve(seqs_);
  for (uint32_t s = 0; s < seqs_; ++s) {
    draft_lists_.push_back(l0::CmdList::regular(ctx_));
    record_draft_list(s);
  }
}

void MuseDFlash::select_slot(uint32_t slot) {
  if (slot >= seqs_) throw std::out_of_range("muse dflash: slot out of range");
  slot_ = slot;
}

void MuseDFlash::launch_sm_fq4_raw(l0::CmdList& L, const void* codes, const void* scale, const void* offset,
                                   uint32_t K, uint32_t ld_n, const void* A, void* C, uint32_t M, uint32_t N,
                                   uint32_t n_off) {
  const bool ks3 = (K == 9984u && ld_n == 6656u);
  const char* bin = ks3 ? (M <= 8 ? "muse_sm_fq4_KS3_M8" : "muse_sm_fq4_KS3_M16")
                        : (M <= 8 ? "muse_sm_fq4_M8" : "muse_sm_fq4");
  l0::Kernel& k = kernel(bin, "muse_sm_fq4");
  k.group_size(ks3 ? 48u : 64u);
  k.arg_ptr(0, A);
  k.arg_ptr(1, codes);
  k.arg_ptr(2, scale);
  k.arg_ptr(3, offset);
  k.arg_ptr(4, C);
  k.arg(5, M);
  k.arg(6, K);
  k.arg(7, N);
  k.arg(8, n_off);
  k.arg(9, ld_n);
  L.launch(k, N / 16, 1, 1);
}

void MuseDFlash::launch_sm_fq4(l0::CmdList& L, const Fq4Linear& w, const void* A, void* C, uint32_t M, uint32_t N,
                               uint32_t n_off) {
  launch_sm_fq4_raw(L, w.codes->ptr(), w.scale->ptr(), w.offset->ptr(), w.K, w.N, A, C, M, N, n_off);
}

void MuseDFlash::launch_sm_bf16(l0::CmdList& L, const void* B, const void* A, void* C, uint32_t M, uint32_t K,
                                uint32_t N) {
  l0::Kernel& k = kernel("muse_sm_fq4", "muse_sm_bf16");
  k.group_size(64);
  k.arg_ptr(0, A);
  k.arg_ptr(1, B);
  k.arg_ptr(2, C);
  k.arg(3, M);
  k.arg(4, K);
  k.arg(5, N);
  L.launch(k, N / 16, 1, 1);
}

void MuseDFlash::record_draft_list(uint32_t slot) {
  l0::CmdList& L = draft_lists_[slot];
  const uint32_t tw = target_.tp_world, tr = target_.tp_rank;
  const bool tp = tw > 1u;
  const uint32_t H = d_.hidden, I_loc = d_.inter / tw;
  const uint32_t q_heads_loc = d_.q_heads / tw, kv_heads_loc = d_.kv_heads / tw;
  const uint32_t kv_n_loc = d_.kv_n() / tw, qkv_n_loc = d_.q_n() / tw + 2 * kv_n_loc;
  const uint32_t kproj_n = d_.kproj_n(), rank = d_.sel_rank;
  const uint32_t h_groups = (H + 255u) / 256u;
  const size_t ring_layer_bytes = size_t(kDflashRing) * kv_n_loc * 2;
  const float attn_scale = float(1.0 / std::sqrt(double(d_.head_dim)));
  const char* prep_bin = tp ? "muse_df_prep_M16_TP" : "muse_df_prep_M16";
  const char* attn_part_bin = tp ? "muse_df_attn_part_M16_TP" : "muse_df_attn_part_M16";
  const char* attn_red_bin = tp ? "muse_df_attn_reduce_M16_TP" : "muse_df_attn_reduce_M16";

  if (tp) L.copy(target_.ctrl, target_.ctrl_in_host, sizeof(Control));

  // 1. Anchor raw FQ4 embed + mask row copies -> resid [16][6656] fp32
  {
    l0::Kernel& k = kernel("muse_df_embed", "muse_df_embed");
    k.group_size(256);
    k.arg_ptr(0, target_.ctrl);
    k.arg_ptr(1, target_.emb_codes);
    k.arg_ptr(2, target_.emb_scale);
    k.arg_ptr(3, target_.emb_offset);
    k.arg_ptr(4, mask_row_->ptr());
    k.arg_ptr(5, resid_->ptr());
    L.launch(k, 1, kM, 1);
  }

  auto launch_norm = [&](const void* src, const void* w, void* h_out, void* x_out) {
    l0::Kernel& k = kernel(prep_bin, "df_norm");
    k.group_size(256);
    k.arg_ptr(0, src);
    k.arg_ptr(1, w);
    k.arg_ptr(2, h_out);
    k.arg_ptr(3, x_out);
    L.launch(k, 1, kM, 1);
  };
  auto launch_conv_add = [&](const void* base) {
    if (tp) {
      l0::Kernel& km = kernel("muse_df_embed_TP", "muse_df_mail_sum");
      km.group_size(128);
      km.arg_ptr(0, gout_->ptr());
      km.arg_ptr(1, peer_tp_landing_);
      km.arg_ptr(2, tp_landing_->ptr());
      km.arg_ptr(3, tp_ctr_->ptr());
      km.arg_ptr(4, target_.tp_state);
      km.arg(5, spin_limit_);
      km.arg(6, tr);
      L.launch(km, H / 256u, kM, 1);
    }
    l0::Kernel& k = kernel(prep_bin, "df_conv_add");
    k.group_size(256);
    k.arg_ptr(0, gout_->ptr());
    k.arg_ptr(1, co_->ptr());
    k.arg_ptr(2, base);
    k.arg_ptr(3, resid_->ptr());
    L.launch(k, h_groups, kM, 1);
  };

  // 2. 5 DFlash 2 layers
  for (uint32_t l = 0; l < d_.layers; ++l) {
    const Layer& ly = layers_[l];
    // Attention pre-norm + conv_prep
    launch_norm(resid_->ptr(), ly.in_norm->ptr(), h_->ptr(), x_->ptr());
    launch_sm_bf16(L, ly.attn_kproj->ptr(), x_->ptr(), co_->ptr(), kM, H, kproj_n);
    {
      l0::Kernel& k = kernel(prep_bin, "df_conv_prep");
      k.group_size(256);
      k.arg_ptr(0, h_->ptr());
      k.arg_ptr(1, co_->ptr());
      k.arg_ptr(2, ly.attn_base->ptr());
      k.arg_ptr(3, xa_->ptr());
      L.launch(k, h_groups, kM, 1);
    }
    // qkv -> qkv_prep -> DPAS ring attn part (RB2) -> attn reduce -> o_proj -> (TP mail +) conv_add
    launch_sm_fq4(L, ly.qkv, xa_->ptr(), gout_->ptr(), kM, qkv_n_loc, 0);
    {
      l0::Kernel& k = kernel(prep_bin, "df_qkv_prep");
      k.group_size(d_.head_dim);
      k.arg_ptr(0, target_.ctrl);
      k.arg_ptr(1, gout_->ptr());
      k.arg_ptr(2, static_cast<const char*>(qk_norm_->ptr()) + size_t(l) * 2 * d_.head_dim * 4);
      k.arg_ptr(3, inv_freq_->ptr());
      k.arg_ptr(4, qbuf_->ptr());
      k.arg_ptr(5, kb_->ptr());
      k.arg_ptr(6, vb_->ptr());
      L.launch(k, q_heads_loc + 2 * kv_heads_loc, kM, 1);
    }
    {
      l0::Kernel& k = kernel(attn_part_bin, "df_attn_part");
      k.group_size(2 * 16 * (q_heads_loc / kv_heads_loc));  // 128 (RB2)
      k.arg_ptr(0, target_.ctrl);
      k.arg_ptr(1, dctl_->ptr());
      k.arg_ptr(2, qbuf_->ptr());
      k.arg_ptr(3, static_cast<const char*>(ring_k_[slot]->ptr()) + size_t(l) * ring_layer_bytes);
      k.arg_ptr(4, static_cast<const char*>(ring_v_[slot]->ptr()) + size_t(l) * ring_layer_bytes);
      k.arg(5, attn_scale);
      k.arg_ptr(6, part_->ptr());
      L.launch(k, kv_heads_loc, kDflashRing / kAttnPb, 1);
    }
    {
      l0::Kernel& k = kernel(attn_red_bin, "df_attn_reduce");
      k.group_size(d_.head_dim);
      k.arg_ptr(0, target_.ctrl);
      k.arg_ptr(1, dctl_->ptr());
      k.arg_ptr(2, part_->ptr());
      k.arg_ptr(3, qbuf_->ptr());
      k.arg_ptr(4, kb_->ptr());
      k.arg_ptr(5, vb_->ptr());
      k.arg(6, attn_scale);
      k.arg_ptr(7, xa_->ptr());
      L.launch(k, q_heads_loc, kM, 1);
    }
    launch_sm_fq4(L, ly.o, xa_->ptr(), gout_->ptr(), kM, H, 0);
    launch_conv_add(ly.attn_base->ptr());

    // MLP pre-norm + conv_prep + gate_up + silu_mul + down + (TP mail +) conv_add
    launch_norm(resid_->ptr(), ly.post_norm->ptr(), h_->ptr(), x_->ptr());
    launch_sm_bf16(L, ly.mlp_kproj->ptr(), x_->ptr(), co_->ptr(), kM, H, kproj_n);
    {
      l0::Kernel& k = kernel(prep_bin, "df_conv_prep");
      k.group_size(256);
      k.arg_ptr(0, h_->ptr());
      k.arg_ptr(1, co_->ptr());
      k.arg_ptr(2, ly.mlp_base->ptr());
      k.arg_ptr(3, xa_->ptr());
      L.launch(k, h_groups, kM, 1);
    }
    launch_sm_fq4(L, ly.gate_up, xa_->ptr(), gout_->ptr(), kM, 2 * I_loc, 0);
    {
      l0::Kernel& k = kernel(prep_bin, "df_silu_mul");
      k.group_size(256);
      k.arg_ptr(0, gout_->ptr());
      k.arg_ptr(1, xa_->ptr());
      L.launch(k, (I_loc + 255u) / 256u, kM, 1);
    }
    launch_sm_fq4(L, ly.down, xa_->ptr(), gout_->ptr(), kM, H, 0);
    launch_conv_add(ly.mlp_base->ptr());
  }

  // 3. Final norm -> shared target FQ4 lm_head over mask rows 1..15 (raw logits: mult=1.0, cap=0.0) -> top-16 -> selector
  launch_norm(resid_->ptr(), final_norm_->ptr(), h_->ptr(), x_->ptr());
  const void* mask_rows_x = static_cast<const char*>(x_->ptr()) + size_t(H) * 2;
  launch_sm_fq4_raw(L, target_.head_codes, target_.head_scale, target_.head_offset, target_.head_K, target_.head_N,
                    mask_rows_x, logits_->ptr(), kR, target_.head_N, 0);
  const std::string topk_bin = tp ? ("muse_df_topk_B" + std::to_string(tr * target_.head_N)) : "muse_df_topk";
  {
    l0::Kernel& k1 = kernel(topk_bin, "df_topk_stage1");
    k1.group_size(256);
    k1.arg_ptr(0, logits_->ptr());
    k1.arg_ptr(1, tpart_->ptr());
    L.launch(k1, (target_.head_N + 4095u) / 4096u, kR, 1);

    l0::Kernel& k2 = kernel(topk_bin, "df_topk_stage2");
    k2.group_size(256);
    k2.arg_ptr(0, tpart_->ptr());
    k2.arg(1, d_.out_mult);   // 1.0f
    k2.arg(2, d_.softcap);    // 0.0f
    k2.arg_ptr(3, cand_->ptr());
    k2.arg_ptr(4, unary_->ptr());
    L.launch(k2, kR, 1, 1);
  }
  if (tp && tr == 1u) {
    l0::Kernel& ks = kernel("muse_df_embed_TP", "muse_df_topk_send");
    ks.group_size(16);
    ks.arg_ptr(0, cand_->ptr());
    ks.arg_ptr(1, unary_->ptr());
    ks.arg_ptr(2, peer_topk_box_);
    ks.arg_ptr(3, topk_ctr_->ptr());
    L.launch(ks, kR, 1, 1);
    L.copy(target_.tp_state_host, target_.tp_state, target_.tp_state_bytes);
    L.close();
    return;
  }
  launch_sm_bf16(L, sel_proj_->ptr(), x_->ptr(), hid_->ptr(), kM, H, rank);
  if (tp) {
    l0::Kernel& km = kernel("muse_df_embed_TP", "muse_df_topk_merge");
    km.group_size(16);
    km.arg_ptr(0, cand_->ptr());
    km.arg_ptr(1, unary_->ptr());
    km.arg_ptr(2, topk_box_->ptr());
    km.arg_ptr(3, topk_ctr_->ptr());
    km.arg_ptr(4, target_.tp_state);
    km.arg(5, spin_limit_);
    L.launch(km, kR, 1, 1);
  }
  {
    l0::Kernel& ks = kernel("muse_df_select_M16", "df_select");
    ks.group_size(256);
    ks.arg_ptr(0, target_.ctrl);
    ks.arg_ptr(1, dctl_->ptr());
    ks.arg_ptr(2, cand_->ptr());
    ks.arg_ptr(3, unary_->ptr());
    ks.arg_ptr(4, hid_->ptr());
    ks.arg_ptr(5, pred_->ptr());
    ks.arg_ptr(6, succ_->ptr());
    ks.arg_ptr(7, out_->ptr());
    L.launch(ks, 1, 1, 1);
  }
  if (tp) L.copy(target_.tp_state_host, target_.tp_state, target_.tp_state_bytes);
  L.close();
}

void MuseDFlash::record_project_list(uint32_t slot) {
  l0::CmdList& L = project_lists_[slot];
  const uint32_t tw = target_.tp_world;
  const char* prep_bin = tw > 1u ? "muse_df_prep_M16_TP" : "muse_df_prep_M16";
  const uint32_t H = d_.hidden, q_n_loc = d_.q_n() / tw, kv_n_loc = d_.kv_n() / tw;
  const uint32_t kv_heads_loc = d_.kv_heads / tw;
  // 1. fc over step_taps (or commit_taps_ for seqs > 1) [16][5 * 6656] -> gout [16][6656] fp32 -> hidden_norm -> x [16][6656] bf16
  launch_sm_fq4(L, fc_, commit_taps_ ? commit_taps_->ptr() : step_taps_->ptr(), gout_->ptr(), kM, H);
  {
    l0::Kernel& k = kernel(prep_bin, "df_norm");
    k.group_size(256);
    k.arg_ptr(0, gout_->ptr());
    k.arg_ptr(1, hidden_norm_->ptr());
    k.arg_ptr(2, h_->ptr());
    k.arg_ptr(3, x_->ptr());
    L.launch(k, 1, kM, 1);
  }
  // 2. Per-layer k||v slice of sharded qkv_proj -> kv[l][16][2 * kv_n_loc] fp32
  const size_t kv_layer_bytes = size_t(kM) * 2 * kv_n_loc * 4;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    void* kv_l = static_cast<char*>(kv_->ptr()) + size_t(l) * kv_layer_bytes;
    launch_sm_fq4(L, layers_[l].qkv, x_->ptr(), kv_l, kM, 2 * kv_n_loc, q_n_loc);
  }
  // 3. df_ctx_store: k_norm + RoPE + store rows < proj_n into ring slot (proj_pos + r) % 2048
  {
    l0::Kernel& k = kernel(prep_bin, "df_ctx_store");
    k.group_size(d_.head_dim);
    k.arg_ptr(0, dctl_->ptr());
    k.arg_ptr(1, kv_->ptr());
    k.arg_ptr(2, qk_norm_->ptr());
    k.arg_ptr(3, inv_freq_->ptr());
    k.arg_ptr(4, ring_k_[slot]->ptr());
    k.arg_ptr(5, ring_v_[slot]->ptr());
    L.launch(k, d_.layers * 2 * kv_heads_loc, kM, 1);
  }
  L.close();
}

l0::CmdList& MuseDFlash::prepare_draft(uint32_t anchor, uint32_t pos, uint32_t k, float temperature, uint64_t seed) {
  if (k == 0 || k > kR) throw std::invalid_argument("muse dflash: k must be in 1..15");
  // Set anchor & pos in Control (both wide_cur[0] and cur_token[0]), and draft params in DFlashCtl.
  Control c{};
  c.pos = pos;
  c.cur_token[0] = anchor;
  c.wide_cur[0] = anchor;
  if (target_.tp_world > 1u)
    std::memcpy(target_.ctrl_in_host, &c, sizeof(Control));
  else
    imm_.copy(target_.ctrl, &c, sizeof(Control));
  auto* dc = static_cast<dflash::DFlashCtl*>(dctl_->ptr());
  dc->k = k;
  dc->temperature = temperature;
  dc->seed_lo = uint32_t(seed);
  dc->seed_hi = uint32_t(seed >> 32);
  return draft_lists_[slot_];
}

const dflash::DFlashDraftOut& MuseDFlash::draft(uint32_t anchor, uint32_t pos, uint32_t k, float temperature,
                                                uint64_t seed) {
  l0::CmdList& L = prepare_draft(anchor, pos, k, temperature, seed);
  q_.execute(L, &fence_);
  fence_.wait();
  return *static_cast<const dflash::DFlashDraftOut*>(out_->ptr());
}

l0::CmdList& MuseDFlash::prepare_project_commit(uint32_t pos, uint32_t n, uint32_t row_off) {
  if (n == 0 || n > kM || row_off + n > kM) throw std::invalid_argument("muse dflash: project_commit range > 16");
  if (commit_taps_) {
    const size_t row_bytes = size_t(d_.fc_k(d_.hidden)) * 2;
    imm_.copy(commit_taps_->ptr(), static_cast<const char*>(step_taps_->ptr()) + size_t(row_off) * row_bytes,
              size_t(n) * row_bytes);
  }
  auto* dc = static_cast<dflash::DFlashCtl*>(dctl_->ptr());
  dc->proj_pos = pos;
  dc->proj_n = n;
  return project_lists_[slot_];
}

void MuseDFlash::project_commit(uint32_t pos, uint32_t n, uint32_t row_off) {
  if (n == 0) return;
  l0::CmdList& L = prepare_project_commit(pos, n, row_off);
  q_.execute(L, &fence_);
  fence_.wait();
}

void* MuseDFlash::pf_taps_ptr(uint32_t lane) const {
  const size_t stride = size_t(kDflashRing) * d_.fc_k(d_.hidden) * 2;
  return static_cast<uint8_t*>(pf_taps_->ptr()) + size_t(lane) * stride;
}

void MuseDFlash::project_prefill(uint32_t pos0, uint32_t n, uint32_t lane) {
  if (n == 0) return;
  if (n > kDflashRing) throw std::invalid_argument("muse dflash: project_prefill n > 2048");
  const uint32_t tw = target_.tp_world;
  const char* wide_bin = tw > 1u ? "muse_df_proj_wide_TP" : "muse_df_proj_wide";
  const uint32_t H = d_.hidden, q_n_loc = d_.q_n() / tw, kv_n_loc = d_.kv_n() / tw;
  const uint32_t qkv_n_loc = q_n_loc + 2 * kv_n_loc, kv_heads_loc = d_.kv_heads / tw, fc_k = d_.fc_k(H);
  const size_t ring_layer_bytes = size_t(kDflashRing) * kv_n_loc * 2;
  const void* null_ptr = nullptr;
  const uint32_t unscaled = 0u;

  l0::CmdList L = l0::CmdList::regular(ctx_);
  for (uint32_t off = 0; off < n; off += kPfBatch) {
    const uint32_t rows = std::min(kPfBatch, n - off);
    const void* taps_off = static_cast<const char*>(pf_taps_ptr(lane)) + size_t(off) * fc_k * 2;
    if (rows <= kM) {
      // Short tail (<= 16 rows): muse_sm_fq4 writes fp32 directly.
      launch_sm_fq4(L, fc_, taps_off, pf_f32_->ptr(), rows, H);
    } else {
      // Wide batch (17..64 rows): muse_pf_gemm_fq4_A8_B1_S4 (64-row XMX DPAS tile) + bf16->f32 widen.
      l0::Kernel& gm = kernel("muse_pf_gemm_fq4_A8_B1_S4", "muse_pf_gemm_fq4");
      gm.group_size(64);
      gm.arg_ptr(0, taps_off);
      gm.arg_ptr(1, fc_.codes->ptr());
      gm.arg_ptr(2, fc_.scale->ptr());
      gm.arg_ptr(3, fc_.offset->ptr());
      gm.arg_ptr(4, pf_bf16_->ptr());
      gm.arg(5, rows);
      gm.arg(6, fc_k);
      gm.arg(7, H);
      gm.arg(8, fc_k);
      gm.arg(9, H);
      L.launch(gm, 1, H / 64, 1);

      l0::Kernel& w = kernel("muse_df_embed", "muse_df_bf16_to_f32");
      w.group_size(256);
      w.arg_ptr(0, pf_bf16_->ptr());
      w.arg_ptr(1, pf_f32_->ptr());
      w.arg(2, H);
      w.arg(3, 0u);
      w.arg(4, H);
      L.launch(w, (H + 255u) / 256u, rows, 1);
    }
    // hidden_norm -> pf_x_ [rows][H] bf16
    {
      l0::Kernel& wn = kernel(wide_bin, "df_w_norm");
      wn.group_size(256);
      wn.arg_ptr(0, pf_f32_->ptr());
      wn.arg_ptr(1, null_ptr);
      wn.arg_ptr(2, hidden_norm_->ptr());
      wn.arg_ptr(3, pf_x_->ptr());
      wn.arg(4, unscaled);
      L.launch(wn, 1, rows, 1);
    }
    // 5 layers: sharded k||v projection + df_w_ctx_store
    for (uint32_t l = 0; l < d_.layers; ++l) {
      if (rows <= kM) {
        launch_sm_fq4(L, layers_[l].qkv, pf_x_->ptr(), pf_f32_->ptr(), rows, 2 * kv_n_loc, q_n_loc);
      } else {
        l0::Kernel& gm = kernel("muse_pf_gemm_fq4_A8_B1_S4", "muse_pf_gemm_fq4");
        gm.group_size(64);
        gm.arg_ptr(0, pf_x_->ptr());
        gm.arg_ptr(1, layers_[l].qkv.codes->ptr());
        gm.arg_ptr(2, layers_[l].qkv.scale->ptr());
        gm.arg_ptr(3, layers_[l].qkv.offset->ptr());
        gm.arg_ptr(4, pf_bf16_->ptr());
        gm.arg(5, rows);
        gm.arg(6, H);
        gm.arg(7, qkv_n_loc);
        gm.arg(8, H);
        gm.arg(9, qkv_n_loc);
        L.launch(gm, 1, qkv_n_loc / 64, 1);

        l0::Kernel& w = kernel("muse_df_embed", "muse_df_bf16_to_f32");
        w.group_size(256);
        w.arg_ptr(0, pf_bf16_->ptr());
        w.arg_ptr(1, pf_f32_->ptr());
        w.arg(2, 2 * kv_n_loc);
        w.arg(3, q_n_loc);
        w.arg(4, qkv_n_loc);
        L.launch(w, (2 * kv_n_loc + 255u) / 256u, rows, 1);
      }
      l0::Kernel& cs = kernel(wide_bin, "df_w_ctx_store");
      cs.group_size(d_.head_dim);
      cs.arg_ptr(0, pf_f32_->ptr());
      cs.arg_ptr(1, null_ptr);
      cs.arg_ptr(2, static_cast<const char*>(qk_norm_->ptr()) + (size_t(l) * 2 + 1) * d_.head_dim * 4);
      cs.arg_ptr(3, inv_freq_->ptr());
      cs.arg_ptr(4, static_cast<char*>(ring_k_[slot_]->ptr()) + size_t(l) * ring_layer_bytes);
      cs.arg_ptr(5, static_cast<char*>(ring_v_[slot_]->ptr()) + size_t(l) * ring_layer_bytes);
      cs.arg(6, pos0 + off);
      cs.arg(7, unscaled);
      L.launch(cs, 2 * kv_heads_loc, rows, 1);
    }
  }
  L.close();
  q_.execute(L, &fence_);
  fence_.wait();
}

void MuseDFlash::reset() {
  imm_.fill(ring_k_[slot_]->ptr(), 0u, ring_k_[slot_]->size());
  imm_.fill(ring_v_[slot_]->ptr(), 0u, ring_v_[slot_]->size());
}

void MuseDFlash::save_ring(void* host, l0::CmdList* copy_list) {
  l0::CmdList& c = copy_list ? *copy_list : imm_;
  auto* dst = static_cast<uint8_t*>(host);
  c.copy(dst, ring_k_[slot_]->ptr(), ring_k_[slot_]->size());
  c.copy(dst + ring_k_[slot_]->size(), ring_v_[slot_]->ptr(), ring_v_[slot_]->size());
}

void MuseDFlash::load_ring(const void* host, l0::CmdList* copy_list) {
  l0::CmdList& c = copy_list ? *copy_list : imm_;
  const auto* src = static_cast<const uint8_t*>(host);
  c.copy(ring_k_[slot_]->ptr(), src, ring_k_[slot_]->size());
  c.copy(ring_v_[slot_]->ptr(), src + ring_k_[slot_]->size(), ring_v_[slot_]->size());
}

}  // namespace runtime::muse
