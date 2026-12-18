#include "loader/muse15_repack.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "common/bf16.h"
#include "loader/quant.h"

namespace loader {
namespace {

using model::Muse15Desc;
using model::MuseLinear;
using model::MuseLinearId;

const char* const kText = "model.language_model.";
const char* const kNorms[] = {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                              "post_feedforward_layernorm"};
const char* const kPacked[] = {".weight_packed", ".weight_scale", ".weight_offset"};

void add_packed(std::vector<std::string>& v, const std::string& base) {
  for (const char* s : kPacked) v.push_back(base + s);
}

}  // namespace

std::vector<std::string> muse_expected_names(const Muse15Desc& d) {
  std::vector<std::string> v;
  add_packed(v, std::string(kText) + "embed_tokens");
  add_packed(v, "lm_head");
  v.push_back(std::string(kText) + "norm.weight");
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string p = Muse15Desc::layer_prefix(l);
    for (MuseLinearId id : d.layer_linears())
      for (const std::string& part : d.linear(id).parts) add_packed(v, p + part);
    for (const char* n : kNorms) v.push_back(p + n + ".weight");
  }
  return v;
}

bool muse_is_vision_name(const std::string& name) { return name.starts_with("model.vision_"); }

std::vector<float> muse_rope_table(const Muse15Desc& d, uint32_t max_len) {
  const uint32_t half = d.head_dim / 2;
  std::vector<float> inv(half), t(size_t(max_len) * 2 * half);
  for (uint32_t i = 0; i < half; ++i)
    inv[i] = 1.0f / std::pow(float(d.rope_theta), float(2 * i) / float(d.head_dim));
  for (uint32_t p = 0; p < max_len; ++p)
    for (uint32_t i = 0; i < half; ++i) {
      const float ang = float(p) * inv[i];
      t[(size_t(p) * 2 + 0) * half + i] = float(std::cos(double(ang)));
      t[(size_t(p) * 2 + 1) * half + i] = float(std::sin(double(ang)));
    }
  return t;
}

MuseCheckpoint::MuseCheckpoint(const Muse15Desc& d, const SafetensorsSet& set, MuseWeightForm form)
    : d_(d), set_(set), form_(form) {}

void MuseCheckpoint::check_names() const {
  const std::vector<std::string> exp = muse_expected_names(d_);
  const std::set<std::string> all(exp.begin(), exp.end());
  std::string bad;
  size_t n_bad = 0;
  for (const auto& [name, info] : set_.tensors()) {
    (void)info;
    if (all.contains(name) || muse_is_vision_name(name)) continue;
    if (n_bad++ < 5) bad += (bad.empty() ? "" : ", ") + name;
  }
  if (n_bad != 0)
    throw std::runtime_error("load_muse15: the checkpoint has " + std::to_string(n_bad) + " text tensor(s) " +
                             d_.name + " (model/muse15.h) does not describe: " + bad + (n_bad > 5 ? ", ..." : "") +
                             " - the loader reads the packed fractional_q4 release only");
  for (const std::string& name : exp)
    if (!set_.tensors().contains(name))
      throw std::runtime_error("load_muse15: the checkpoint has no tensor '" + name + "', which " + d_.name +
                               " needs");
}

MuseCheckpoint::Packed MuseCheckpoint::packed(const std::string& base, uint32_t K, uint32_t N) {
  const std::vector<uint64_t> want[] = {{N, K / 2}, {N, K / d_.group}, {N, K / d_.group}};
  const char* const dtype[] = {"U8", "F16", "F16"};
  const void* p[3];
  for (int i = 0; i < 3; ++i) {
    const std::string name = base + kPacked[i];
    auto it = set_.tensors().find(name);
    if (it == set_.tensors().end()) throw std::runtime_error("load_muse15: no tensor '" + name + "'");
    const TensorInfo t = it->second;   // a copy (loader.cc's -Wdangling-reference note)
    if (t.dtype != dtype[i] || t.shape != want[i])
      throw std::runtime_error("load_muse15: '" + name + "' is " + t.dtype + " [" + std::to_string(t.shape.at(0)) +
                               "][" + std::to_string(t.shape.size() > 1 ? t.shape[1] : 0) + "], expected " +
                               dtype[i] + " [" + std::to_string(want[i][0]) + "][" + std::to_string(want[i][1]) +
                               "]");
    p[i] = set_.data(t);
    if (i) check_align(p[i], 2, "an f16 tensor");
    consumed_.insert(name);
  }
  return {static_cast<const uint8_t*>(p[0]), static_cast<const uint16_t*>(p[1]),
          static_cast<const uint16_t*>(p[2])};
}

const uint16_t* MuseCheckpoint::bf16(const std::string& name, uint64_t elems) {
  auto it = set_.tensors().find(name);
  if (it == set_.tensors().end()) throw std::runtime_error("load_muse15: no tensor '" + name + "'");
  const TensorInfo t = it->second;
  uint64_t n = 1;
  for (uint64_t x : t.shape) n *= x;
  if (t.dtype != "BF16" || n != elems)
    throw std::runtime_error("load_muse15: '" + name + "' is " + t.dtype + " of " + std::to_string(n) +
                             " elements, expected BF16 of " + std::to_string(elems));
  const uint8_t* p = set_.data(t);
  check_align(p, 2, "a bf16 tensor");
  consumed_.insert(name);
  return reinterpret_cast<const uint16_t*>(p);
}

void muse_linear_init(MuseWeightForm f, uint32_t K, uint32_t N, MuseHostLinear& out) {
  const size_t G = K / 256;
  out.codes.assign(size_t(K / 8) * N, 0);
  out.scale.assign(G * N, 0);
  out.bias.assign(f == MuseWeightForm::S4Bias ? G * N : 0, 0);
  out.offset.assign(f == MuseWeightForm::Exact ? G * N : 0, 0);
}

void muse_repack_rows(MuseWeightForm f, const common::Fq4Packed& part, uint32_t N, uint32_t n0, MuseHostLinear& out) {
  const uint32_t K = part.K, G = K / 256;
  for (uint32_t n = 0; n < part.N; ++n) {
    const uint8_t* row = part.codes + size_t(n) * (K / 2);
    for (uint32_t r = 0; r < K / 8; ++r) std::memcpy(&out.codes[size_t(r) * N + n0 + n], row + 4 * r, 4);
    for (uint32_t g = 0; g < G; ++g) {
      const size_t src = size_t(n) * G + g, dst = size_t(g) * N + n0 + n;
      const float s = common::f16_to_f32(part.scale[src]), o = common::f16_to_f32(part.offset[src]);
      out.scale[dst] = part.scale[src];
      if (f == MuseWeightForm::S4Bias)
        out.bias[dst] = (o + 8.0f) * s;
      else
        out.offset[dst] = part.offset[src];
    }
  }
}

// The parts' rows stacked in MuseLinear::parts order (q | k | v | g, gate | up), each part's N its share of w.N:
// q and g q_n, k and v kv_n; a single-part linear all of it.
void MuseCheckpoint::linear(const std::string& prefix, const MuseLinear& w, MuseHostLinear& out) {
  const uint32_t K = w.K, N = w.N;
  muse_linear_init(form_, K, N, out);
  uint32_t n0 = 0;
  for (size_t i = 0; i < w.parts.size(); ++i) {
    uint32_t pn = N;
    if (w.id == MuseLinearId::QkvG) pn = (i == 1 || i == 2) ? d_.kv_n() : d_.q_n();
    if (w.id == MuseLinearId::GateUp) pn = d_.inter;
    const Packed p = packed(prefix + w.parts[i], K, pn);
    muse_repack_rows(form_, common::Fq4Packed{K, pn, p.codes, p.scale, p.offset}, N, n0, out);
    n0 += pn;
  }
  if (n0 != N)
    throw std::logic_error("load_muse15: '" + prefix + w.parts[0] + "...' parts hold " + std::to_string(n0) +
                           " rows, the linear " + std::to_string(N));
}

void MuseCheckpoint::repack_layer(uint32_t layer, MuseHostLayer& out) {
  if (layer >= d_.layers)
    throw std::out_of_range("load_muse15: layer " + std::to_string(layer) + " of " + std::to_string(d_.layers));
  const std::string lp = Muse15Desc::layer_prefix(layer);
  const std::vector<MuseLinearId> ids = d_.layer_linears();
  for (size_t i = 0; i < ids.size(); ++i) linear(lp, d_.linear(ids[i]), out.lin[i]);
  out.norms.resize(size_t(4) * d_.hidden);
  for (int j = 0; j < 4; ++j) {
    const uint16_t* w = bf16(lp + kNorms[j] + ".weight", d_.hidden);
    for (uint32_t i = 0; i < d_.hidden; ++i)
      out.norms[size_t(j) * d_.hidden + i] = common::bf16_to_f32(common::f32_to_bf16(common::bf16_to_f32(w[i]) + 1.0f));
  }
}

MuseEmbedSrc MuseCheckpoint::embed() {
  const Packed p = packed(std::string(kText) + "embed_tokens", d_.hidden, d_.vocab);
  return {p.codes, p.scale, p.offset};
}

std::vector<float> MuseCheckpoint::final_norm() {
  const uint16_t* w = bf16(std::string(kText) + "norm.weight", d_.hidden);
  std::vector<float> out(d_.hidden);
  for (uint32_t i = 0; i < d_.hidden; ++i) out[i] = common::bf16_to_f32(w[i]);
  return out;
}

void MuseCheckpoint::lm_head(MuseHostLinear& out) { linear("", d_.linear(MuseLinearId::LmHead), out); }

size_t MuseCheckpoint::unconsumed(std::string* names) const {
  size_t n = 0;
  for (const auto& [name, info] : set_.tensors()) {
    (void)info;
    if (consumed_.contains(name) || muse_is_vision_name(name)) continue;
    if (names && n < 5) *names += (names->empty() ? "" : ", ") + name;
    ++n;
  }
  return n;
}

}  // namespace loader
