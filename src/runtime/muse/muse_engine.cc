#include "runtime/muse/muse_engine.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>

#include "common/json.h"
#include "kernels/kernels.h"
#include "loader/safetensors.h"
#include "runtime/control.h"

namespace runtime::muse {
namespace {

using model::MuseLinearId;

// Each linear's split-K slices and column-unroll mode: the fastest of muse_gemv_test's on the card (us):
// q|k|v|g 55.5 at S=2 (b2da4), o_proj 26.0 at S=4 (b2da2), gate|up 239.6 at S=1 (nc2a2), down 119.6 at S=4 (b2da2),
// lm_head 1260.2 at S=4 (nc2a2).
struct LinearCfg {
  uint32_t S;
  bool nc2;
};
LinearCfg linear_cfg(MuseLinearId id) {
  if (id == MuseLinearId::QkvG) return {2, false};
  if (id == MuseLinearId::GateUp) return {1, true};
  if (id == MuseLinearId::LmHead) return {4, true};
  return {4, false};
}

constexpr uint32_t kRing = 8192, kSlidingTgt = 34, kFullTgt = 128, kArgmaxGroups = (202048 + 1023) / 1024;

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("muse: cannot read " + path);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

}  // namespace

std::unique_ptr<l0::Mem> MuseEngine::up(const void* p, size_t bytes) {
  auto m = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, std::max<size_t>(bytes, 64));
  if (p && bytes) imm_.copy(m->ptr(), p, bytes);
  return m;
}

MuseEngine::Linear MuseEngine::upload(const loader::MuseHostLinear& h, uint32_t K, uint32_t N, uint32_t S,
                                      bool nc2) {
  Linear w;
  w.K = K;
  w.N = N;
  w.S = S;
  w.nc2 = nc2;
  w.codes = up(h.codes.data(), h.codes.size() * 4);
  w.scale = up(h.scale.data(), h.scale.size() * 2);
  w.offset = up(h.offset.data(), h.offset.size() * 2);
  weight_bytes_ += h.bytes();
  return w;
}

l0::Kernel& MuseEngine::kernel(const std::string& bin, const char* entry) {
  const std::string key = bin + ":" + entry;
  auto it = kers_.find(key);
  if (it != kers_.end()) return it->second;
  auto& mod = mods_[bin];
  if (!mod) mod = std::make_unique<l0::Module>(ctx_, kernels::path(bin));
  return kers_.emplace(key, mod->kernel(entry)).first->second;
}

MuseEngine::MuseEngine(l0::Context& ctx, const std::string& snapshot, uint32_t max_len, bool taps)
    : ctx_(ctx),
      q_(ctx),
      fence_(q_),
      imm_(l0::CmdList::immediate(ctx)),
      d_(model::muse15_desc(common::json::parse(slurp(snapshot + "/config.json")))),
      max_len_(max_len),
      list_(l0::CmdList::regular(ctx)) {
  const std::string dir = snapshot.ends_with("/") ? snapshot : snapshot + "/";
  if (std::filesystem::exists(dir + "qat_quantization_spec.json"))
    model::check_muse15_qat_spec(d_, common::json::parse(slurp(dir + "qat_quantization_spec.json")));
  const std::function<bool(const std::string&)> vision = [](const std::string& n) {
    return loader::muse_is_vision_name(n);
  };
  const loader::SafetensorsSet set(dir, vision);   // the vision shard is not opened
  loader::MuseCheckpoint ck(d_, set);
  ck.check_names();
  const std::vector<MuseLinearId> ids = d_.layer_linears();
  layers_.resize(d_.layers);
  for (uint32_t l = 0; l < d_.layers; ++l) {
    loader::MuseHostLayer h;
    ck.repack_layer(l, h);
    Layer& L = layers_[l];
    for (size_t i = 0; i < ids.size(); ++i) {
      const model::MuseLinear w = d_.linear(ids[i]);
      const LinearCfg cfg = linear_cfg(ids[i]);
      L.lin[i] = upload(h.lin[i], w.K, w.N, cfg.S, cfg.nc2);
    }
    L.norms = up(h.norms.data(), h.norms.size() * 4);
    if (d_.is_sliding(l)) {
      L.k = up(nullptr, size_t(kRing) * d_.kv_n() * 2);
      L.v = up(nullptr, size_t(kRing) * d_.kv_n() * 2);
    } else {
      // Packed 4-bit global K/V (320 B/pos): K, V u32 [max_len][kv_heads][16],
      // kv_so u32 [max_len][kv_heads][8] (4 K + 4 V packed f16 {scale, offset}).
      L.k = up(nullptr, size_t(max_len) * d_.kv_heads * 16 * 4);
      L.v = up(nullptr, size_t(max_len) * d_.kv_heads * 16 * 4);
      L.kv_so = up(nullptr, size_t(max_len) * d_.kv_heads * 8 * 4);
    }
  }
  {
    loader::MuseHostLinear h;
    ck.lm_head(h);
    const LinearCfg cfg = linear_cfg(MuseLinearId::LmHead);
    head_ = upload(h, d_.hidden, d_.vocab, cfg.S, cfg.nc2);
  }
  const loader::MuseEmbedSrc e = ck.embed();
  emb_codes_ = up(e.codes, size_t(d_.vocab) * d_.hidden / 2);
  emb_scale_ = up(e.scale, size_t(d_.vocab) * (d_.hidden / 256) * 2);
  emb_offset_ = up(e.offset, size_t(d_.vocab) * (d_.hidden / 256) * 2);
  const std::vector<float> fn = ck.final_norm();
  final_norm_ = up(fn.data(), fn.size() * 4);
  const std::vector<float> rope = loader::muse_rope_table(d_, max_len);
  rope_ = up(rope.data(), rope.size() * 4);
  std::string left;
  if (ck.unconsumed(&left) != 0) throw std::runtime_error("load_muse15: tensors nothing read: " + left);

  // scratch
  Control c{};
  ctrl_ = up(&c, sizeof(Control));
  h_ = up(nullptr, size_t(d_.hidden) * 2);
  xq_ = up(nullptr, size_t(d_.inter) * 2);
  size_t part = 0;
  for (MuseLinearId id : {MuseLinearId::QkvG, MuseLinearId::OProj, MuseLinearId::GateUp, MuseLinearId::Down,
                          MuseLinearId::LmHead})
    part = std::max(part, size_t(linear_cfg(id).S) * d_.linear(id).N);
  part_ = up(nullptr, part * 4);
  qv_ = up(nullptr, size_t(d_.q_n()) * 2);
  g_ = up(nullptr, size_t(d_.q_n()) * 2);
  attn_acc_ = up(nullptr, size_t(d_.q_heads) * std::max(kSlidingTgt, kFullTgt) * d_.head_dim * 4);
  attn_ms_ = up(nullptr, size_t(d_.q_heads) * std::max(kSlidingTgt, kFullTgt) * 8);
  attn_out_ = up(nullptr, size_t(d_.q_n()) * 2);
  logits_ = up(nullptr, size_t(d_.vocab) * 4);
  argmax_part_ = up(nullptr, size_t(kArgmaxGroups) * 2 * 4);
  sw_h_ = up(nullptr, size_t(d_.inter) * 2);
  sw_amax_ = up(nullptr, size_t(d_.inter / 256) * 4);
  post_a_ = up(nullptr, size_t(d_.hidden) * 2);
  post_ssa_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_ssh_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_mh_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_mn_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  if (taps) taps_ = up(nullptr, size_t(d_.layers + 1) * d_.hidden * 2);
  record(list_, nullptr);
}

// A profiled list: one timestamp event a launch and its family's name.
struct MuseEngine::Prof {
  uint32_t cap;
  l0::EventPool pool;
  std::vector<l0::Event> ev;
  std::vector<std::string> fam;
  explicit Prof(l0::Context& ctx, uint32_t max_events = 2048) : cap(max_events), pool(ctx, max_events) {
    ev.reserve(max_events);
  }
  l0::Event* next(const std::string& f) {
    if (ev.size() >= cap) throw std::overflow_error("muse: profile event pool exceeded (" + std::to_string(cap) + ")");
    ev.emplace_back(pool, uint32_t(ev.size()));
    fam.push_back(f);
    return &ev.back();
  }
};

void MuseEngine::gemv(l0::CmdList& list, Linear& w, const void* x, Prof* prof, const char* fam) {
  const std::string bin = std::string(w.nc2 ? "gemv_fq4_nc2_M1_K" : "gemv_fq4_M1_K") + std::to_string(w.K) + "_N" +
                          std::to_string(w.N) + "_S" + std::to_string(w.S);
  l0::Kernel& k = kernel(bin, "gemv");
  k.group_size(w.nc2 ? 32 : 64);
  k.arg_ptr(0, w.codes->ptr());
  k.arg_ptr(1, w.scale->ptr());
  k.arg_ptr(2, w.offset->ptr());
  k.arg_ptr(3, x);
  k.arg_ptr(4, part_->ptr());
  list.launch(k, w.N / 64, w.S, 1, prof ? prof->next(fam) : nullptr);
}

void MuseEngine::record(l0::CmdList& L, Prof* prof) {
  auto launch = [&](l0::Kernel& k, const char* fam, uint32_t gx, uint32_t gy) {
    L.launch(k, gx, gy, 1, prof ? prof->next(fam) : nullptr);
  };
  const std::string prep_s = "muse_prep_M1_W2048_R8192", prep_g = "muse_prep_M1_W0";
  const std::string attn_s = "muse_attn_M1_T34_Q32KV2_W2048_R8192", attn_g = "muse_attn_M1_T128_Q32KV2_F";
  const size_t H = d_.hidden;
  auto norm_at = [&](uint32_t l, int j) { return static_cast<char*>(layers_[l].norms->ptr()) + size_t(j) * H * 4; };
  auto tap = [&](uint32_t i) {
    if (taps_) L.copy(static_cast<char*>(taps_->ptr()) + size_t(i) * H * 2, h_->ptr(), H * 2);
  };

  const uint32_t pg = d_.hidden / 256;
  auto post_add = [&](uint32_t ns, const void* post_w, const void* next_w) {
    l0::Kernel& ka = kernel(prep_s, "muse_post_a");
    ka.group_size(256);
    ka.arg_ptr(0, part_->ptr());
    ka.arg(1, ns);
    ka.arg_ptr(2, post_a_->ptr());
    ka.arg_ptr(3, post_ssa_->ptr());
    launch(ka, "post-add + norm", pg, 1);
    l0::Kernel& kh = kernel(prep_s, "muse_post_h");
    kh.group_size(256);
    kh.arg_ptr(0, post_a_->ptr());
    kh.arg_ptr(1, post_ssa_->ptr());
    kh.arg(2, pg);
    kh.arg_ptr(3, post_w);
    kh.arg_ptr(4, h_->ptr());
    kh.arg_ptr(5, next_w);
    kh.arg_ptr(6, post_ssh_->ptr());
    kh.arg_ptr(7, post_mh_->ptr());
    kh.arg_ptr(8, post_mn_->ptr());
    launch(kh, "post-add + norm", pg, 1);
    l0::Kernel& kn = kernel(prep_s, "muse_post_norm_q");
    kn.group_size(256);
    kn.arg_ptr(0, h_->ptr());
    kn.arg_ptr(1, next_w);
    kn.arg_ptr(2, post_ssh_->ptr());
    kn.arg_ptr(3, post_mh_->ptr());
    kn.arg_ptr(4, post_mn_->ptr());
    kn.arg(5, pg);
    kn.arg_ptr(6, xq_->ptr());
    launch(kn, "post-add + norm", pg, 1);
  };

  l0::Kernel& emb = kernel(prep_s, "muse_embed");
  emb.group_size(512);
  emb.arg_ptr(0, static_cast<char*>(ctrl_->ptr()) + offsetof(Control, cur_token));
  emb.arg_ptr(1, emb_codes_->ptr());
  emb.arg_ptr(2, emb_scale_->ptr());
  emb.arg_ptr(3, emb_offset_->ptr());
  emb.arg_ptr(4, h_->ptr());
  launch(emb, "embed + norm", 1, 1);
  tap(0);
  l0::Kernel& nq = kernel(prep_s, "muse_norm_q");
  nq.group_size(512);
  nq.arg_ptr(0, h_->ptr());
  nq.arg_ptr(1, norm_at(0, 0));
  nq.arg_ptr(2, xq_->ptr());
  launch(nq, "embed + norm", 1, 1);

  for (uint32_t l = 0; l < d_.layers; ++l) {
    Layer& ly = layers_[l];
    const bool sl = d_.is_sliding(l);
    gemv(L, ly.lin[0], xq_->ptr(), prof, "gemv q|k|v|g");
    l0::Kernel& ap = kernel(sl ? prep_s : prep_g, "muse_attn_prep");
    ap.group_size(128);
    ap.arg_ptr(0, ctrl_->ptr());
    ap.arg_ptr(1, part_->ptr());
    ap.arg(2, ly.lin[0].S);
    ap.arg_ptr(3, sl ? rope_->ptr() : ly.kv_so->ptr());
    ap.arg_ptr(4, qv_->ptr());
    ap.arg_ptr(5, ly.k->ptr());
    ap.arg_ptr(6, ly.v->ptr());
    ap.arg_ptr(7, g_->ptr());
    launch(ap, "attn prep", 2 * d_.q_heads + 2 * d_.kv_heads, 1);
    l0::Kernel& dec = kernel(sl ? attn_s : attn_g, "muse_attn_decode");
    dec.group_size(32);
    dec.arg_ptr(0, ctrl_->ptr());
    dec.arg_ptr(1, qv_->ptr());
    dec.arg_ptr(2, ly.k->ptr());
    dec.arg_ptr(3, ly.v->ptr());
    if (sl) {
      dec.arg_ptr(4, attn_acc_->ptr());
      dec.arg_ptr(5, attn_ms_->ptr());
    } else {
      dec.arg_ptr(4, ly.kv_so->ptr());
      dec.arg_ptr(5, attn_acc_->ptr());
      dec.arg_ptr(6, attn_ms_->ptr());
    }
    launch(dec, sl ? "attn sliding" : "attn global", d_.kv_heads, sl ? kSlidingTgt : kFullTgt);
    l0::Kernel& red = kernel(sl ? attn_s : attn_g, "muse_attn_reduce_gate");
    red.group_size(128);
    red.arg_ptr(0, ctrl_->ptr());
    red.arg_ptr(1, attn_acc_->ptr());
    red.arg_ptr(2, attn_ms_->ptr());
    red.arg_ptr(3, g_->ptr());
    red.arg_ptr(4, attn_out_->ptr());
    red.arg_ptr(5, sw_amax_->ptr());
    launch(red, "attn reduce + gate", d_.q_heads, 1);
    l0::Kernel& qr_g = kernel(prep_s, "muse_quant_row");
    qr_g.group_size(256);
    qr_g.arg_ptr(0, attn_out_->ptr());
    qr_g.arg_ptr(1, sw_amax_->ptr());
    qr_g.arg(2, d_.q_heads);
    qr_g.arg(3, d_.q_n());
    qr_g.arg_ptr(4, xq_->ptr());
    launch(qr_g, "gate quant", d_.q_n() / 256, 1);
    gemv(L, ly.lin[1], xq_->ptr(), prof, "gemv o_proj");
    post_add(ly.lin[1].S, norm_at(l, 1), norm_at(l, 2));
    gemv(L, ly.lin[2], xq_->ptr(), prof, "gemv gate|up");
    // SwiGLU over INTER / 256 work-groups, then the activation from their amaxes (muse_swiglu_h, muse_quant_row)
    const uint32_t sg = d_.inter / 256;
    l0::Kernel& sw = kernel(prep_s, "muse_swiglu_h");
    sw.group_size(256);
    sw.arg_ptr(0, part_->ptr());
    sw.arg(1, ly.lin[2].S);
    sw.arg_ptr(2, sw_h_->ptr());
    sw.arg_ptr(3, sw_amax_->ptr());
    launch(sw, "swiglu", sg, 1);
    l0::Kernel& qr = kernel(prep_s, "muse_quant_row");
    qr.group_size(256);
    qr.arg_ptr(0, sw_h_->ptr());
    qr.arg_ptr(1, sw_amax_->ptr());
    qr.arg(2, sg);
    qr.arg(3, d_.inter);
    qr.arg_ptr(4, xq_->ptr());
    launch(qr, "swiglu", sg, 1);
    gemv(L, ly.lin[3], xq_->ptr(), prof, "gemv down");
    post_add(ly.lin[3].S, norm_at(l, 3), l + 1 < d_.layers ? norm_at(l + 1, 0) : final_norm_->ptr());
    tap(l + 1);
  }
  gemv(L, head_, xq_->ptr(), prof, "gemv lm_head");
  l0::Kernel& hd = kernel(prep_s, "muse_head");
  hd.group_size(256);
  hd.arg_ptr(0, part_->ptr());
  hd.arg(1, head_.S);
  hd.arg_ptr(2, logits_->ptr());
  launch(hd, "head + argmax", (d_.vocab + 255) / 256, 1);
  l0::Kernel& a1 = kernel("muse_argmax_stage1_M1", "argmax_stage1");
  a1.group_size(256);
  a1.arg_ptr(0, logits_->ptr());
  a1.arg_ptr(1, argmax_part_->ptr());
  launch(a1, "head + argmax", kArgmaxGroups, 1);
  l0::Kernel& a2 = kernel("muse_argmax_stage2", "argmax_stage2");
  a2.group_size(256);
  a2.arg_ptr(0, ctrl_->ptr());
  a2.arg_ptr(1, argmax_part_->ptr());
  launch(a2, "head + argmax", 1, 1);
  L.close();
}

void MuseEngine::record_chunk(l0::CmdList& L, uint32_t pos, uint32_t C, Prof* prof) {
  auto launch = [&](l0::Kernel& k, const std::string& fam, uint32_t gx, uint32_t gy, uint32_t gz = 1) {
    L.launch(k, gx, gy, gz, prof ? prof->next(fam) : nullptr);
  };
  const std::string prep_s = "muse_prep_M4096_W2048_R8192", prep_g = "muse_prep_M4096_W0";
  const std::string flash_s = "muse_pf_attn_Q32KV2_W2048_R8192", flash_g = "muse_pf_attn_Q32KV2_F";
  const uint32_t H = d_.hidden, Mp = (C + 255) / 256 * 256, Mp64 = (C + 63) / 64 * 64;
  // Short chunks (C <= 320): direct on-the-fly FQ4 GEMM (3.7x faster at 43 ids, zero dequant, zero pf_w_).
  // Long chunks (C > 320): muse_dequant once per linear + pf_gemm_T0_B16 (bitwise identical).
  const bool direct_fq4 = (C <= 320);
  auto norm_at = [&](uint32_t l, int j) { return static_cast<char*>(layers_[l].norms->ptr()) + size_t(j) * H * 4; };
  auto linear = [&](Linear& w, uint32_t lda, const std::string& name) {
    if (direct_fq4) {
      l0::Kernel& gm = kernel("muse_pf_gemm_fq4_A8_B1_S4", "muse_pf_gemm_fq4");
      gm.group_size(64);
      gm.arg_ptr(0, pf_xq_->ptr());
      gm.arg_ptr(1, w.codes->ptr());
      gm.arg_ptr(2, w.scale->ptr());
      gm.arg_ptr(3, w.offset->ptr());
      gm.arg_ptr(4, pf_part_->ptr());
      gm.arg(5, Mp64);
      gm.arg(6, w.K);
      gm.arg(7, w.N);
      gm.arg(8, lda);
      gm.arg(9, w.N);
      launch(gm, "gemm " + name, Mp64 / 64, w.N / 64);
      return;
    }
    l0::Kernel& dq = kernel(prep_s, "muse_dequant");
    dq.group_size(256);
    dq.arg_ptr(0, w.codes->ptr());
    dq.arg_ptr(1, w.scale->ptr());
    dq.arg_ptr(2, w.offset->ptr());
    dq.arg_ptr(3, pf_w_->ptr());
    dq.arg(4, w.K);
    dq.arg(5, w.N);
    launch(dq, "dequant " + name, w.N / 256, w.K / 8);
    l0::Kernel& gm = kernel("pf_gemm_T0_B16", "pf_gemm");
    gm.group_size(512);
    gm.arg_ptr(0, pf_xq_->ptr());
    gm.arg_ptr(1, pf_w_->ptr());
    gm.arg_ptr(2, pf_part_->ptr());
    gm.arg(3, Mp);
    gm.arg(4, w.K);
    gm.arg(5, w.N);
    gm.arg(6, lda);
    gm.arg(7, w.N);
    gm.arg(8, w.N);
    gm.arg(9, uint64_t(0));
    gm.arg(10, uint64_t(0));
    gm.arg(11, uint64_t(0));
    launch(gm, "gemm " + name, Mp / 256, w.N / 256);
  };
  l0::Kernel& emb = kernel(prep_s, "muse_embed");
  emb.group_size(512);
  emb.arg_ptr(0, pf_ids_->ptr());
  emb.arg_ptr(1, emb_codes_->ptr());
  emb.arg_ptr(2, emb_scale_->ptr());
  emb.arg_ptr(3, emb_offset_->ptr());
  emb.arg_ptr(4, pf_h_->ptr());
  launch(emb, "embed + norm", 1, C);
  l0::Kernel& nq = kernel(prep_s, "muse_norm_q");
  nq.group_size(512);
  nq.arg_ptr(0, pf_h_->ptr());
  nq.arg_ptr(1, norm_at(0, 0));
  nq.arg_ptr(2, pf_xq_->ptr());
  launch(nq, "embed + norm", 1, C);
  const uint32_t one = 1;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    Layer& ly = layers_[l];
    const bool sl = d_.is_sliding(l);
    linear(ly.lin[0], H, "q|k|v|g");
    l0::Kernel& ap = kernel(sl ? prep_s : prep_g, "muse_attn_prep");
    ap.group_size(128);
    ap.arg_ptr(0, ctrl_->ptr());
    ap.arg_ptr(1, pf_part_->ptr());
    ap.arg(2, one);
    ap.arg_ptr(3, sl ? rope_->ptr() : ly.kv_so->ptr());
    ap.arg_ptr(4, pf_q_->ptr());
    ap.arg_ptr(5, ly.k->ptr());
    ap.arg_ptr(6, ly.v->ptr());
    ap.arg_ptr(7, pf_g_->ptr());
    launch(ap, "attn prep", 2 * d_.q_heads + 2 * d_.kv_heads, C);
    // muse_pf_flash_attn(q, kv_k, kv_v, [kv_so,] out, pos, C): grid (ceil(C / 4), kv heads, 1), 128 work-items (8 SGs)
    l0::Kernel& fa = kernel(sl ? flash_s : flash_g, "muse_pf_flash_attn");
    fa.group_size(128);
    fa.arg_ptr(0, pf_q_->ptr());
    fa.arg_ptr(1, ly.k->ptr());
    fa.arg_ptr(2, ly.v->ptr());
    if (sl) {
      fa.arg_ptr(3, pf_attn_->ptr());
      fa.arg(4, pos);
      fa.arg(5, C);
    } else {
      fa.arg_ptr(3, ly.kv_so->ptr());
      fa.arg_ptr(4, pf_attn_->ptr());
      fa.arg(5, pos);
      fa.arg(6, C);
    }
    launch(fa, sl ? "flash sliding" : "flash global", (C + 3) / 4, d_.kv_heads, 1);
    l0::Kernel& gq = kernel(prep_s, "muse_gate_q_tab");
    gq.group_size(512);
    gq.arg_ptr(0, pf_attn_->ptr());
    gq.arg_ptr(1, pf_g_->ptr());
    gq.arg_ptr(2, pf_sig_tab_->ptr());
    gq.arg_ptr(3, pf_xq_->ptr());
    launch(gq, "gate", 1, C);
    linear(ly.lin[1], d_.q_n(), "o_proj");
    l0::Kernel& pa = kernel(prep_s, "muse_post_add_q");
    pa.group_size(512);
    pa.arg_ptr(0, pf_part_->ptr());
    pa.arg(1, one);
    pa.arg_ptr(2, norm_at(l, 1));
    pa.arg_ptr(3, pf_h_->ptr());
    pa.arg_ptr(4, norm_at(l, 2));
    pa.arg_ptr(5, pf_xq_->ptr());
    launch(pa, "post-add + norm", 1, C);
    linear(ly.lin[2], H, "gate|up");
    l0::Kernel& sw = kernel(prep_s, "muse_swiglu_q_tab");
    sw.group_size(512);
    sw.arg_ptr(0, pf_part_->ptr());
    sw.arg_ptr(1, pf_silu_tab_->ptr());
    sw.arg_ptr(2, pf_xq_->ptr());
    launch(sw, "swiglu", 1, C);
    linear(ly.lin[3], d_.inter, "down");
    pa.arg_ptr(2, norm_at(l, 3));
    pa.arg_ptr(4, l + 1 < d_.layers ? norm_at(l + 1, 0) : final_norm_->ptr());
    launch(pa, "post-add + norm", 1, C);
  }
}

uint32_t MuseEngine::prefill(const std::vector<uint32_t>& ids, double* seconds, std::map<std::string, double>* profile) {
  const uint32_t P = uint32_t(ids.size());
  if (P == 0 || P > max_len_) throw std::out_of_range("muse: a prompt of " + std::to_string(P) + " ids");
  if (!pf_ids_) {
    pf_ids_ = up(nullptr, size_t(kPfC) * 4);
    pf_h_ = up(nullptr, size_t(kPfC) * d_.hidden * 2);
    pf_xq_ = up(nullptr, size_t(kPfC) * d_.inter * 2);
    imm_.fill(pf_xq_->ptr(), 0u, size_t(kPfC) * d_.inter * 2);
    pf_part_ = up(nullptr, size_t(kPfC) * 2 * d_.inter * 2);
    pf_q_ = up(nullptr, size_t(kPfC) * d_.q_n() * 2);
    pf_g_ = up(nullptr, size_t(kPfC) * d_.q_n() * 2);
    pf_attn_ = up(nullptr, size_t(kPfC) * d_.q_n() * 2);
    pf_silu_tab_ = up(nullptr, 65536 * 4);
    pf_sig_tab_ = up(nullptr, 65536 * 2);
    {
      l0::CmdList tab_l = l0::CmdList::regular(ctx_);
      l0::Kernel& st = kernel("muse_prep_M4096_W2048_R8192", "muse_silu_table");
      st.group_size(256);
      st.arg_ptr(0, pf_silu_tab_->ptr());
      tab_l.launch(st, 256, 1);
      l0::Kernel& gt = kernel("muse_prep_M4096_W2048_R8192", "muse_sig_table");
      gt.group_size(256);
      gt.arg_ptr(0, pf_sig_tab_->ptr());
      tab_l.launch(gt, 256, 1);
      tab_l.close();
      q_.execute(tab_l, &fence_);
      fence_.wait();
    }
  }
  if (!pf_w_ && P > 320) {
    size_t wmax = 0;
    for (const Linear& w : layers_[0].lin) wmax = std::max(wmax, size_t(w.K) * w.N);
    pf_w_ = up(nullptr, wmax * 2);
  }
  const auto t0 = std::chrono::steady_clock::now();
  uint32_t C = 0;
  for (uint32_t c0 = 0; c0 < P; c0 += C) {
    C = std::min(kPfC, P - c0);
    imm_.copy(pf_ids_->ptr(), ids.data() + c0, size_t(C) * 4);
    Control c{};
    c.pos = c0;
    c.n_active = C;
    imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
    l0::CmdList L = l0::CmdList::regular(ctx_);
    std::unique_ptr<Prof> prof = profile ? std::make_unique<Prof>(ctx_, 8192) : nullptr;
    record_chunk(L, c0, C, prof.get());
    L.close();
    q_.execute(L, &fence_);
    fence_.wait();
    if (prof)
      for (size_t i = 0; i < prof->ev.size(); ++i) (*profile)[prof->fam[i]] += prof->ev[i].duration_us();
  }
  // the last row's head: its activation row through lm_head, the cap and argmax (which leaves pos = P and the id)
  Control c{};
  c.pos = P - 1;
  c.n_active = 1;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  l0::CmdList L = l0::CmdList::regular(ctx_);
  gemv(L, head_, static_cast<char*>(pf_xq_->ptr()) + size_t(C - 1) * d_.hidden * 2, nullptr, "");
  l0::Kernel& hd = kernel("muse_prep_M1_W2048_R8192", "muse_head");
  hd.group_size(256);
  hd.arg_ptr(0, part_->ptr());
  hd.arg(1, head_.S);
  hd.arg_ptr(2, logits_->ptr());
  L.launch(hd, (d_.vocab + 255) / 256, 1);
  l0::Kernel& a1 = kernel("muse_argmax_stage1_M1", "argmax_stage1");
  a1.group_size(256);
  a1.arg_ptr(0, logits_->ptr());
  a1.arg_ptr(1, argmax_part_->ptr());
  L.launch(a1, kArgmaxGroups, 1);
  l0::Kernel& a2 = kernel("muse_argmax_stage2", "argmax_stage2");
  a2.group_size(256);
  a2.arg_ptr(0, ctrl_->ptr());
  a2.arg_ptr(1, argmax_part_->ptr());
  L.launch(a2, 1, 1);
  L.close();
  q_.execute(L, &fence_);
  fence_.wait();
  if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  return c.out_token[0];
}

uint32_t MuseEngine::step(uint32_t id, uint32_t pos) {
  if (pos >= max_len_) throw std::out_of_range("muse: position " + std::to_string(pos) + " past max_len");
  Control c{};
  c.pos = pos;
  c.n_active = 1;
  c.cur_token[0] = id;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  q_.execute(list_, &fence_);
  fence_.wait();
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  return c.out_token[0];
}

std::vector<uint32_t> MuseEngine::generate(uint32_t n, double* seconds) {
  Control c{};
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  if (c.pos + n > max_len_) throw std::out_of_range("muse: generating past max_len");
  std::vector<uint32_t> out;
  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    q_.execute(list_, &fence_);
    fence_.wait();
    imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
    out.push_back(c.out_token[0]);
  }
  if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

std::vector<uint16_t> MuseEngine::taps() {
  if (!taps_) return {};
  std::vector<uint16_t> v(size_t(d_.layers + 1) * d_.hidden);
  imm_.copy(v.data(), taps_->ptr(), v.size() * 2);
  return v;
}

std::vector<float> MuseEngine::logits() {
  std::vector<float> v(d_.vocab);
  imm_.copy(v.data(), logits_->ptr(), v.size() * 4);
  return v;
}

}  // namespace runtime::muse

namespace runtime::muse {

void MuseEngine::profile_step(std::map<std::string, double>& profile) {
  l0::CmdList L = l0::CmdList::regular(ctx_);
  Prof prof(ctx_);
  record(L, &prof);
  q_.execute(L, &fence_);
  fence_.wait();
  for (size_t i = 0; i < prof.ev.size(); ++i) profile[prof.fam[i]] += prof.ev[i].duration_us();
}

}  // namespace runtime::muse
