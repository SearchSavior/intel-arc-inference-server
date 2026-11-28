#include "loader/kolibri1_loader.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <print>
#include <sstream>
#include <stdexcept>

#include "common/json.h"
#include "common/repack.h"
#include "l0/cmdlist.h"
#include "loader/kolibri1_repack.h"
#include "loader/quant.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "loader/trained_context.h"

namespace loader {
namespace {

void check_len(const model::Kolibri1Desc& d, uint32_t max_len, uint32_t trained) {
  if (max_len == 0) throw std::runtime_error(d.name + ": max_len 0 is not a model length");
  const uint32_t cap = trained ? trained : d.trained_max_len;
  if (max_len > cap)
    throw std::runtime_error(d.name + ": max_len " + std::to_string(max_len) + " exceeds the trained context " +
                             std::to_string(cap) +
                             " - a longer context is not supported yet (undecided: 262144, or more on the NoPE "
                             "full layers' published 1M validation)");
}

// The descriptor from config.json at the checkpoint's layer count, the arm given; then the
// development-mode truncation.
model::Kolibri1Desc desc_of(const common::json::Value& cfg, model::KolAttnForm a, uint32_t layers_limit) {
  model::Kolibri1Desc d = model::kolibri1_desc(cfg, a);
  if (layers_limit != 0) {
    if (layers_limit > d.layers)
      throw std::runtime_error("--layers " + std::to_string(layers_limit) + ": the checkpoint has " +
                               std::to_string(d.layers) + " layers");
    d.layers = layers_limit;
  }
  return d;
}

}  // namespace

size_t KolLoadedModel::total_bytes() const {
  size_t t = 0;
  for (const KolDevicePart& p : parts) t += p.bytes + p.rope_bytes;
  return t;
}

bool is_kolibri1_checkpoint(const std::string& snapshot_dir) {
  return model::is_kolibri1_model_type(model_type_of(read_json(snapshot_dir + "config.json")));
}

model::Kolibri1Desc kolibri1_checkpoint_desc(const std::string& snapshot_or_repo, uint32_t layers_limit) {
  const std::string snap = resolve_snapshot(snapshot_or_repo);
  const common::json::Value cfg = read_json(snap + "config.json");
  // The arm from the index's names (no shard is opened); none shipped: int4, the lighter arm.
  model::KolAttnForm a = model::KolAttnForm::Int4;
  if (std::ifstream ix(snap + "model.safetensors.index.json"); ix) {
    std::stringstream s;
    s << ix.rdbuf();
    const common::json::Value idx = common::json::parse(s.str());
    if (const common::json::Value* wm = idx.find("weight_map"); wm && wm->is_object()) {
      if (wm->find("model.layers.0.self_attn.q_proj.weight")) a = model::KolAttnForm::Bf16;
    }
  }
  return desc_of(cfg, a, layers_limit);
}

KolLoadedModel load_kolibri1(const std::vector<l0::Context*>& devices, const std::string& snapshot_or_repo,
                             uint32_t max_len, const model::KolPlacement& placement, LmHeadForm lm_form,
                             uint32_t layers_limit) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::string snap = resolve_snapshot(snapshot_or_repo);
  const common::json::Value cfg = read_json(snap + "config.json");
  const std::string mt = model_type_of(cfg);
  if (!model::is_kolibri1_model_type(mt))
    throw std::runtime_error("load_kolibri1: " + snap + " is model_type '" + mt + "', not kolibri1");
  const QuantConfig qc = QuantConfig::parse(cfg);
  const uint32_t trained = trained_context(cfg);

  SafetensorsSet set(snap);
  // The checkpoint's own descriptor (every layer), then its arm from the names.
  model::Kolibri1Desc full = model::kolibri1_desc(cfg, model::KolAttnForm::Int4);
  full.attn = kol_attn_form(set, full);
  check_len(full, max_len, trained);
  const QuantScan scan = assert_quant_invariants(set);
  if (!qc.desc_act_declared && scan.g_idx_tensors != 0)
    throw std::runtime_error("load_kolibri1: config.json declares no desc_act but the checkpoint ships " +
                             std::to_string(scan.g_idx_tensors) + " g_idx tensors");
  check_quant_scan(qc, scan);
  if (scan.ct_linears != 0)
    throw std::runtime_error("load_kolibri1: compressed-tensors linears in a Kolibri-1 checkpoint - this engine "
                             "serves its own AutoRound auto_round:auto_gptq export only");
  KolCheckpoint ck(full, set);
  ck.check_names();   // by name, both ways, before a byte is repacked

  const model::Kolibri1Desc d = desc_of(cfg, full.attn, layers_limit);
  model::validate(placement, d);
  if (devices.size() != placement.devices)
    throw std::invalid_argument("load_kolibri1: " + std::to_string(devices.size()) + " device(s) for a " +
                                std::to_string(placement.devices) + "-device placement");
  const bool int8 = lm_form == LmHeadForm::Int8;

  KolLoadedModel m;
  m.desc = d;
  m.placement = placement;
  m.max_len = max_len;
  m.trained_max_len = trained ? trained : d.trained_max_len;
  m.int8_head = int8;
  m.checkpoint_layers = full.layers;
  m.subnormal_scales = scan.subnormal_scales;
  size_t skipped = 0;
  if (d.layers < full.layers) skipped = ck.skip_layers_from(d.layers);

  const std::vector<float> rope = kol_rope_table(d, max_len);
  KolHostLayer host;
  m.parts.resize(placement.devices);
  for (uint32_t dev = 0; dev < placement.devices; ++dev) {
    l0::Context& ctx = *devices[dev];
    l0::CmdList imm = l0::CmdList::immediate(ctx);
    KolDevicePart& P = m.parts[dev];
    P.device = dev;
    P.first = placement.first(dev);
    P.end = placement.end(dev);
    if (dev == 0) {
      P.embed = upload_u(ctx, imm, ck.embed(), kol_embed_bytes(d));
      P.bytes += kol_embed_bytes(d);
    }
    if (kol_device_has_sliding(d, placement, dev)) {
      P.rope = upload_u(ctx, imm, rope.data(), rope.size() * 4);
      P.rope_bytes = rope.size() * 4;
      if (P.rope_bytes != d.rope_table_bytes(max_len))
        throw std::logic_error("load_kolibri1: the RoPE table is not Kolibri1Desc::rope_table_bytes");
    }
    for (uint32_t l = P.first; l < P.end; ++l) {
      ck.repack_layer(l, host);
      KolLayer L;
      // An attention linear: int4 layout-0 words + f16 scales, or bf16 tiles.
      const auto attn_weight = [&](model::KolLinearId id, const std::vector<uint32_t>& words,
                                   const std::vector<uint16_t>& scales, const std::vector<uint16_t>& tiles) {
        const model::GemvShape sh = d.linear(id).shape;
        if (d.attn == model::KolAttnForm::Int4) {
          P.bytes += words.size() * 4 + scales.size() * 2;
          return std::make_unique<DeviceWeight>(DeviceWeight{upload(ctx, imm, words.data(), words.size() * 4),
                                                             upload_u(ctx, imm, scales.data(), scales.size() * 2), sh,
                                                             model::WeightKind::Int4});
        }
        P.bytes += tiles.size() * 2;
        return std::make_unique<DeviceWeight>(
            DeviceWeight{upload(ctx, imm, tiles.data(), tiles.size() * 2), nullptr, sh, model::WeightKind::Bf16});
      };
      L.qkv = attn_weight(model::KolLinearId::Qkv, host.qkv_words, host.qkv_scales, host.qkv_bf16);
      L.oproj = attn_weight(model::KolLinearId::OProj, host.oproj_words, host.oproj_scales, host.oproj_bf16);
      L.norms = upload_u(ctx, imm, host.norms.data(), host.norms.size() * 4);
      L.router = std::make_unique<DeviceWeight>(
          DeviceWeight{upload(ctx, imm, host.router.data(), host.router.size() * 2), nullptr,
                       model::GemvShape{d.hidden, d.router_n(), 1, 0}, model::WeightKind::Bf16});
      L.bias = upload_u(ctx, imm, host.bias.data(), host.bias.size() * 4);
      L.gate_up = upload_u(ctx, imm, host.gate_up.data(), host.gate_up.size() * 4);
      L.down = upload_u(ctx, imm, host.down.data(), host.down.size() * 4);
      L.shared_gate_up = upload_u(ctx, imm, host.shared_gate_up.data(), host.shared_gate_up.size() * 4);
      L.shared_down = upload_u(ctx, imm, host.shared_down.data(), host.shared_down.size() * 4);
      P.bytes += host.norms.size() * 4 + host.router.size() * 2 + host.bias.size() * 4 +
                 (host.gate_up.size() + host.down.size()) * 4 +
                 (host.shared_gate_up.size() + host.shared_down.size()) * 4;
      P.layers.push_back(std::move(L));
    }
    if (dev + 1 == placement.devices) {
      const std::vector<float> fn = ck.final_norm();
      P.final_norm = upload_u(ctx, imm, fn.data(), fn.size() * 4);
      P.bytes += fn.size() * 4;
      // lm_head: bf16 tiled for gemv_bf16, or int8 rows + fp32 scales for gemv_i8w.
      P.lm_head = upload_lm_head(ctx, imm, ck.lm_head(), d.hidden, d.vocab, int8, m.lm_head_quant_seconds, P.bytes);
    }
    const size_t want = kol_device_weight_bytes(d, placement, dev, int8);
    if (P.bytes != want)
      throw std::logic_error("load_kolibri1: device " + std::to_string(dev) + " allocated " + std::to_string(P.bytes) +
                             " B of weights, loader::kol_device_weight_bytes says " + std::to_string(want));
  }

  std::string names;
  m.unconsumed = ck.unconsumed(&names);
  if (m.unconsumed != 0)
    throw std::runtime_error("load_kolibri1: " + std::to_string(m.unconsumed) +
                             " checkpoint tensors were not loaded: " + names);
  m.read_per_token = size_t(d.layers) * kol_layer_read_per_token(d) + kol_final_norm_bytes(d) +
                     kol_lm_head_bytes(d, int8);
  m.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const double gb = 1e9;
  std::print("load_kolibri1: {}\n  model       {} ({}): {:d} of {:d} layers ({:d} full / NoPE), {} attention, "
             "int4 g{:d} sym, {:d} subnormal f16 scales; {:d} tensors, every name accounted for, 0 unconsumed\n",
             snap.c_str(), d.name.c_str(), d.architecture.c_str(), d.layers, full.layers, d.full_before(d.layers),
             model::kol_attn_form_name(d.attn), qc.group_size, scan.subnormal_scales, set.tensors().size());
  if (skipped)
    std::print("  note        development mode (--layers {:d}): layers {:d}..{:d} not loaded ({:d} tensors consumed by "
               "design); the head reads layer {:d}'s residual\n",
               d.layers, d.layers, full.layers - 1, skipped, d.layers - 1);
  for (const KolDevicePart& P : m.parts)
    std::print("  device {:d}    layers [{:d}, {:d}): weights {:13d} B {:7.3f} GB{}{}, RoPE {:d} B (max_len {:d})\n", P.device,
               P.first, P.end, P.bytes, P.bytes / gb, P.embed ? " + embed" : "",
               P.lm_head ? (int8 ? " + int8 head" : " + bf16 head") : "", P.rope_bytes, max_len);
  std::print("  read/token  {:13d} B {:7.3f} GB   (top-{:d} + shared experts, attention, routers, head; derived)\n"
             "  load        {:.1f} s\n",
             m.read_per_token, m.read_per_token / gb, d.top_k, m.seconds);
  return m;
}

}  // namespace loader
