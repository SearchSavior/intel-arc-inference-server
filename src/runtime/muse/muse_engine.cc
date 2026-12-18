#include "runtime/muse/muse_engine.h"

#include <chrono>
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

using loader::MuseWeightForm;
using model::MuseLinearId;

// Each linear's split-K slices: the fastest of muse_gemv_test's on the card (exact form, us): q|k|v|g 73.6 at 8,
// o_proj 33.7 at 4, gate|up 322.2 at 4, down 164.6 at 4, lm_head 1791.1 at 4.
uint32_t slices(MuseLinearId id) { return id == MuseLinearId::QkvG ? 8 : 4; }

constexpr uint32_t kRing = 4096, kSlidingTgt = 34, kFullTgt = 32, kPart = 130, kArgmaxGroups = (202048 + 1023) / 1024;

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

MuseEngine::Linear MuseEngine::upload(const loader::MuseHostLinear& h, uint32_t K, uint32_t N, uint32_t S) {
  Linear w;
  w.K = K;
  w.N = N;
  w.S = S;
  w.codes = up(h.codes.data(), h.codes.size() * 4);
  w.scale = up(h.scale.data(), h.scale.size() * 2);
  w.side = form_ == MuseWeightForm::S4Bias ? up(h.bias.data(), h.bias.size() * 4)
                                           : up(h.offset.data(), h.offset.size() * 2);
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

MuseEngine::MuseEngine(l0::Context& ctx, const std::string& snapshot, MuseWeightForm form, uint32_t max_len,
                       bool taps)
    : ctx_(ctx),
      q_(ctx),
      fence_(q_),
      imm_(l0::CmdList::immediate(ctx)),
      d_(model::muse15_desc(common::json::parse(slurp(snapshot + "/config.json")))),
      form_(form),
      max_len_(max_len),
      list_(l0::CmdList::regular(ctx)) {
  const std::string dir = snapshot.ends_with("/") ? snapshot : snapshot + "/";
  const std::function<bool(const std::string&)> vision = [](const std::string& n) {
    return loader::muse_is_vision_name(n);
  };
  const loader::SafetensorsSet set(dir, vision);   // the vision shard is not opened
  loader::MuseCheckpoint ck(d_, set, form);
  ck.check_names();
  const std::vector<MuseLinearId> ids = d_.layer_linears();
  layers_.resize(d_.layers);
  for (uint32_t l = 0; l < d_.layers; ++l) {
    loader::MuseHostLayer h;
    ck.repack_layer(l, h);
    Layer& L = layers_[l];
    for (size_t i = 0; i < ids.size(); ++i) {
      const model::MuseLinear w = d_.linear(ids[i]);
      L.lin[i] = upload(h.lin[i], w.K, w.N, slices(ids[i]));
    }
    L.norms = up(h.norms.data(), h.norms.size() * 4);
    const size_t rows = d_.is_sliding(l) ? kRing : max_len;
    L.k = up(nullptr, rows * d_.kv_n() * 2);
    L.v = up(nullptr, rows * d_.kv_n() * 2);
  }
  {
    loader::MuseHostLinear h;
    ck.lm_head(h);
    head_ = upload(h, d_.hidden, d_.vocab, slices(MuseLinearId::LmHead));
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
    part = std::max(part, size_t(slices(id)) * d_.linear(id).N);
  part_ = up(nullptr, part * 4);
  qv_ = up(nullptr, size_t(d_.q_n()) * 4);
  g_ = up(nullptr, size_t(d_.q_n()) * 2);
  attn_part_ = up(nullptr, size_t(d_.q_heads) * kSlidingTgt * kPart * 4);
  attn_out_ = up(nullptr, size_t(d_.q_n()) * 2);
  logits_ = up(nullptr, size_t(d_.vocab) * 4);
  argmax_part_ = up(nullptr, size_t(kArgmaxGroups) * 2 * 4);
  if (taps) taps_ = up(nullptr, size_t(d_.layers + 1) * d_.hidden * 2);
  record();
}

void MuseEngine::gemv(l0::CmdList& list, Linear& w, const void* x) {
  const std::string bin = "gemv_fq4_F" + std::to_string(int(form_) + 1) + "_M1_K" + std::to_string(w.K) + "_N" +
                          std::to_string(w.N) + "_S" + std::to_string(w.S);
  l0::Kernel& k = kernel(bin, "gemv");
  k.group_size(64);
  k.arg_ptr(0, w.codes->ptr());
  k.arg_ptr(1, w.scale->ptr());
  k.arg_ptr(2, w.side->ptr());
  k.arg_ptr(3, x);
  k.arg_ptr(4, part_->ptr());
  list.launch(k, w.N / 64, w.S);
}

void MuseEngine::record() {
  l0::CmdList& L = list_;
  const std::string prep_s = "muse_prep_M1_W2048", prep_g = "muse_prep_M1_W0";
  const std::string attn_s = "muse_attn_M1_T34_Q32KV2_W2048_R4096", attn_g = "muse_attn_M1_T32_Q32KV2_F";
  const size_t H = d_.hidden;
  auto norm_at = [&](uint32_t l, int j) { return static_cast<char*>(layers_[l].norms->ptr()) + size_t(j) * H * 4; };
  auto tap = [&](uint32_t i) {
    if (taps_) L.copy(static_cast<char*>(taps_->ptr()) + size_t(i) * H * 2, h_->ptr(), H * 2);
  };

  l0::Kernel& emb = kernel(prep_s, "muse_embed");
  emb.group_size(512);
  emb.arg_ptr(0, ctrl_->ptr());
  emb.arg_ptr(1, emb_codes_->ptr());
  emb.arg_ptr(2, emb_scale_->ptr());
  emb.arg_ptr(3, emb_offset_->ptr());
  emb.arg_ptr(4, h_->ptr());
  L.launch(emb, 1, 1);
  tap(0);
  l0::Kernel& nq = kernel(prep_s, "muse_norm_q");
  nq.group_size(512);
  nq.arg_ptr(0, h_->ptr());
  nq.arg_ptr(1, norm_at(0, 0));
  nq.arg_ptr(2, xq_->ptr());
  L.launch(nq, 1, 1);

  for (uint32_t l = 0; l < d_.layers; ++l) {
    Layer& ly = layers_[l];
    const bool sl = d_.is_sliding(l);
    gemv(L, ly.lin[0], xq_->ptr());
    l0::Kernel& ap = kernel(sl ? prep_s : prep_g, "muse_attn_prep");
    ap.group_size(128);
    ap.arg_ptr(0, ctrl_->ptr());
    ap.arg_ptr(1, part_->ptr());
    ap.arg(2, ly.lin[0].S);
    ap.arg_ptr(3, rope_->ptr());
    ap.arg_ptr(4, qv_->ptr());
    ap.arg_ptr(5, ly.k->ptr());
    ap.arg_ptr(6, ly.v->ptr());
    ap.arg_ptr(7, g_->ptr());
    L.launch(ap, 2 * d_.q_heads + 2 * d_.kv_heads, 1);
    l0::Kernel& dec = kernel(sl ? attn_s : attn_g, "kol_attn_decode");
    dec.group_size(128);
    dec.arg_ptr(0, ctrl_->ptr());
    dec.arg_ptr(1, qv_->ptr());
    dec.arg_ptr(2, ly.k->ptr());
    dec.arg_ptr(3, ly.v->ptr());
    dec.arg_ptr(4, attn_part_->ptr());
    L.launch(dec, d_.kv_heads, sl ? kSlidingTgt : kFullTgt);
    l0::Kernel& red = kernel(sl ? attn_s : attn_g, "kol_attn_reduce");
    red.group_size(128);
    red.arg_ptr(0, ctrl_->ptr());
    red.arg_ptr(1, attn_part_->ptr());
    red.arg_ptr(2, attn_out_->ptr());
    L.launch(red, d_.q_heads, 1);
    l0::Kernel& gq = kernel(prep_s, "muse_gate_q");
    gq.group_size(512);
    gq.arg_ptr(0, attn_out_->ptr());
    gq.arg_ptr(1, g_->ptr());
    gq.arg_ptr(2, xq_->ptr());
    L.launch(gq, 1, 1);
    gemv(L, ly.lin[1], xq_->ptr());
    l0::Kernel& pa = kernel(prep_s, "muse_post_add_q");
    pa.group_size(512);
    pa.arg_ptr(0, part_->ptr());
    pa.arg(1, ly.lin[1].S);
    pa.arg_ptr(2, norm_at(l, 1));
    pa.arg_ptr(3, h_->ptr());
    pa.arg_ptr(4, norm_at(l, 2));
    pa.arg_ptr(5, xq_->ptr());
    L.launch(pa, 1, 1);
    gemv(L, ly.lin[2], xq_->ptr());
    l0::Kernel& sw = kernel(prep_s, "muse_swiglu_q");
    sw.group_size(512);
    sw.arg_ptr(0, part_->ptr());
    sw.arg(1, ly.lin[2].S);
    sw.arg_ptr(2, xq_->ptr());
    L.launch(sw, 1, 1);
    gemv(L, ly.lin[3], xq_->ptr());
    pa.arg_ptr(0, part_->ptr());
    pa.arg(1, ly.lin[3].S);
    pa.arg_ptr(2, norm_at(l, 3));
    pa.arg_ptr(3, h_->ptr());
    pa.arg_ptr(4, l + 1 < d_.layers ? norm_at(l + 1, 0) : final_norm_->ptr());
    pa.arg_ptr(5, xq_->ptr());
    L.launch(pa, 1, 1);
    tap(l + 1);
  }
  gemv(L, head_, xq_->ptr());
  l0::Kernel& hd = kernel(prep_s, "muse_head");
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
