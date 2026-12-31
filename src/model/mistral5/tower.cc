#include "kernels/media/kernels.h"
#include "model/mistral5/tower.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mqb/media_tower/config.h"
#include "mqb/media_tower/image/tower.h"
#include "mqb/media_tower/image/weights.h"

namespace model::mistral5 {
namespace {

namespace loader = mqb::loader;
using kernels::media::Epi;
using loader::Slot;
using mqb::media_tower::Config;
using mqb::media_tower::kAsStored, mqb::media_tower::kTurned, mqb::media_tower::pad_k, mqb::media_tower::pad_n,
    mqb::media_tower::turned;
using mqb::prefill::arg_val;
using mqb::prefill::PtrArg;

constexpr const char* kConfig = "vision_encoder";
constexpr const char* kPixtral = "media_tower_pixtral";

struct LayerWeights {
  Slot norm1, qkv, out, norm2, up, down;
};
struct Weights {
  Slot embed, ln_pre, inv_freq, zero, pre_norm, merger, adapter_in, adapter_out;
  std::vector<LayerWeights> layers;
};
using L = img::Line<Weights>;
using LL = img::Line<LayerWeights>;

constexpr std::array kModel = std::to_array<L>({
    img::patches_line(&Weights::embed, "vision_encoder.patch_conv"),
    img::width_line(&Weights::ln_pre, "vision_encoder.ln_pre"),
    // Interleaved 2D axial frequencies: [0..head/4) height (even frequencies), [head/4..head/2) width (odd frequencies).
    {.to = &Weights::inv_freq, .bytes_of = [](const img::Desc& d) { return size_t(d.head() / 2) * 4; },
     .made = [](const img::Desc& d, const loader::Named&, std::span<std::byte> to) {
       auto* const inv = reinterpret_cast<float*>(to.data());
       const uint32_t quarter = d.head() / 4;
       for (uint32_t i = 0; i < quarter; ++i) {
         inv[i] = float(1.0 / std::pow(d.tower.theta, double(4 * i) / double(d.head())));
         inv[quarter + i] = float(1.0 / std::pow(d.tower.theta, double(4 * i + 2) / double(d.head())));
       }
     }},
    img::zeros_line(&Weights::zero),
    img::width_line(&Weights::pre_norm, "pre_mm_projector_norm"),
    {.to = &Weights::merger, .from = "patch_merger.merging_layer", .ways = kTurned,
     .dims = [](const img::Desc& d) { return turned(d.merged(), {d.tower.width}); }},
    {.to = &Weights::adapter_in, .from = "vision_language_adapter.w_in", .ways = kTurned,
     .dims = [](const img::Desc& d) { return turned(d.tower.width, {d.out}); }},
    {.to = &Weights::adapter_out, .from = "vision_language_adapter.w_out", .ways = kTurned,
     .dims = [](const img::Desc& d) { return turned(d.out, {d.out}); }},
});

constexpr std::array kLayer = std::to_array<LL>({
    img::width_line(&LayerWeights::norm1, "vision_encoder.transformer.layers.{l}.attention_norm"),
    {.to = &LayerWeights::qkv, .from = "vision_encoder.transformer.layers.{l}.attention.wq|wk|wv", .ways = kTurned,
     .dims = [](const img::Desc& d) { return turned(d.tower.width, {d.tower.width, d.tower.width, d.tower.width}); }},
    {.to = &LayerWeights::out, .from = "vision_encoder.transformer.layers.{l}.attention.wo", .ways = kTurned,
     .dims = [](const img::Desc& d) { return turned(d.tower.width, {d.tower.width}); }},
    img::width_line(&LayerWeights::norm2, "vision_encoder.transformer.layers.{l}.ffn_norm"),
    {.to = &LayerWeights::up, .from = "vision_encoder.transformer.layers.{l}.feed_forward.w1|w3", .ways = kTurned,
     .dims = [](const img::Desc& d) { return turned(d.tower.width, {d.tower.mlp, d.tower.mlp}); }},
    {.to = &LayerWeights::down, .from = "vision_encoder.transformer.layers.{l}.feed_forward.w2", .ways = kTurned,
     .dims = [](const img::Desc& d) { return turned(d.tower.mlp, {d.tower.width}); }},
});

constexpr model::Check kModelFilled = loader::filled(kModel, "src/model/mistral5/tower.cc");
static_assert(kModelFilled.ok, kModelFilled.error);
constexpr model::Check kLayerFilled = loader::filled(kLayer, "src/model/mistral5/tower.cc");
static_assert(kLayerFilled.ok, kLayerFilled.error);

loader::Table table_of(Weights& w, const img::Desc& d, std::shared_ptr<const loader::Checkpoint> checkpoint) {
  loader::Table t = mqb::media_tower::table_over(
      std::move(checkpoint), {"vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter."});
  w.layers.resize(d.tower.layers);
  t.add(w, kModel, d);
  for (uint32_t l = 0; l < d.tower.layers; ++l) t.add(w.layers[l], kLayer, d, l);
  t.close();
  return t;
}

img::Scratch room(const TowerDesc& d, uint32_t patches) {
  const mqb::media_tower::ImageTower& t = d.tower;
  mqb::media_tower::Cut c;
  // After patch_merge, x() holds [tokens][8192] up to the 256-row tile past the last.
  return img::scratch(c, {.rows = patches, .hidden = t.width, .heads = t.heads, .head_dim = d.head(),
                          .x_least = size_t(pad_n(patches / (t.merge * t.merge))) * d.merged(),
                          .sums = std::max({pad_n(3 * t.width), pad_n(2 * t.mlp), pad_n(d.out)}),
                          .act = std::max(t.mlp, d.out), .out = d.out, .in = pad_k(d.patch_dim())});
}

class Tower final : public img::Vit {
 public:
  Tower(l0::Context& card, const std::string& dir, const TowerDesc& d, uint32_t patches)
      : Vit(card, room(d, patches), patches), d_(d) {
    load(table_of(w_, d_, loader::Checkpoint::open(dir)));
  }

 private:
  void rms_norm(img::Walk& w, const uint16_t* from, const Slot& weight, uint16_t* to, uint32_t rows) const {
    w.cx.launch(w.kernel(kPixtral, "media_pixtral_rms_norm"), rows, 1, 1,
                {PtrArg(from), PtrArg(weight.as<uint16_t>()), PtrArg(to)});
  }

  void picture(const mqb::media_tower::Input& in, uint16_t* out, img::Walk& w, std::vector<Stage>* stages) override {
    if (in.grid.t != 1) throw std::invalid_argument("vision tower: a picture is one frame");
    const uint32_t n = in.grid.rows(), H = d_.tower.width, I = d_.tower.mlp;
    const uint32_t tokens = in.out.rows(), mw = d_.merged(), text = d_.out;
    const uint16_t* const zero = w_.zero.as<uint16_t>();

    // Patch embedding -> pre-norm -> x() [n][H].
    w.patches(in, w_.embed.as<uint16_t>(), H, [&](uint32_t r0, uint32_t r) {
      w.finish(Epi::Bias, r, H, zero, w.xn() + size_t(r0) * H);
    });
    rms_norm(w, w.xn(), w_.ln_pre, w.x(), n);
    w.keep(stages, "embed", w.x(), n, H);

    // 30 full-attention SwiGLU layers.
    const img::Body body{.hidden = H, .heads = d_.tower.heads, .head_dim = d_.head(), .mlp = I,
                         .attention = "media_flash_attn_hd128", .queries = 32};
    const img::Segment whole{0, n};
    for (uint32_t l = 0; l < d_.tower.layers; ++l) {
      const LayerWeights& a = w_.layers[l];
      rms_norm(w, w.x(), a.norm1, w.xn(), n);
      w.chunks(n, [&](uint32_t r0, uint32_t r) {
        w.product(w.xn() + size_t(r0) * H, r, H, a.qkv.as<uint16_t>(), 3 * H);
        w.cx.launch(w.kernel(kPixtral, "media_pixtral_qkv_rope"), r, 1, 1,
                    {PtrArg(w.sums()), arg_val(pad_n(3 * H)), PtrArg(w_.inv_freq.as<float>()), PtrArg(w.qkv()),
                     arg_val(r0), arg_val(w.rows()), arg_val(in.grid.w)});
      });
      w.attend(body, whole);
      w.chunks(n, [&](uint32_t r0, uint32_t r) {
        w.linear(w.xn() + size_t(r0) * H, r, H, a.out.as<uint16_t>(), H, zero, Epi::Resid, w.x() + size_t(r0) * H);
      });
      rms_norm(w, w.x(), a.norm2, w.xn(), n);
      w.chunks(n, [&](uint32_t r0, uint32_t r) {
        w.product(w.xn() + size_t(r0) * H, r, H, a.up.as<uint16_t>(), 2 * I);
        w.cx.launch(w.kernel(kPixtral, "media_pixtral_swiglu"), r, 1, 1,
                    {PtrArg(w.sums()), arg_val(pad_n(2 * I)), PtrArg(w.act()), arg_val(I)});
        w.linear(w.act(), r, I, a.down.as<uint16_t>(), H, zero, Epi::Resid, w.x() + size_t(r0) * H);
      });
      if (l == 0 || l == 10 || l == 20) w.keep(stages, "block" + std::to_string(l), w.x(), n, H);
      if (l + 1 == d_.tower.layers) w.keep(stages, "last", w.x(), n, H);
    }

    // Pre-projector norm -> 2 x 2 channel-interleaved merge -> merging_layer -> two-layer GELU adapter.
    rms_norm(w, w.x(), w_.pre_norm, w.xn(), n);
    w.cx.launch(w.kernel(kPixtral, "media_pixtral_patch_merge"), tokens, 1, 1,
                {PtrArg(w.xn()), PtrArg(w.x()), arg_val(in.grid.w)});
    w.chunks(tokens, [&](uint32_t r0, uint32_t r) {
      w.linear(w.x() + size_t(r0) * mw, r, mw, w_.merger.as<uint16_t>(), H, zero, Epi::Bias, w.xn() + size_t(r0) * H);
    });
    w.keep(stages, "merged", w.xn(), tokens, H);
    const Epi gelu = d_.gelu_tanh ? Epi::GeluTanh : Epi::GeluErf;
    w.chunks(tokens, [&](uint32_t r0, uint32_t r) {
      w.linear(w.xn() + size_t(r0) * H, r, H, w_.adapter_in.as<uint16_t>(), text, zero, gelu, w.act());
      w.linear(w.act(), r, text, w_.adapter_out.as<uint16_t>(), text, zero, Epi::Bias, w.out());
      w.deliver(out, r0, r, text);
    });
  }

  TowerDesc d_;
  Weights w_;
};

}  // namespace

TowerDesc tower_desc(const std::string& dir, const mqb::media_tower::ImageTower& t) {
  const Config v = Config::of(dir, kConfig), root = Config::root(dir);
  TowerDesc d;
  d.tower = t;
  v.number("num_hidden_layers", t.layers);
  v.number("hidden_size", t.width);
  v.number("num_attention_heads", t.heads);
  v.number("intermediate_size", t.mlp);
  v.number("patch_size", t.patch);
  v.number("spatial_merge_size", t.merge);
  v.number("num_channels", TowerDesc::kChannels);
  v.number("rope_theta", t.theta);
  v.text("mm_projector_id", "patch_merge");
  v.flag("add_pre_mm_projector_layer_norm", true);
  v.flag("adapter_bias", false);
  root.number("norm_eps", t.norm);
  d.out = root.width("dim", t.projector);
  d.image_token_id = v.width("image_token_id", d.image_token_id);
  d.image_break_token_id = v.width("image_break_token_id", d.image_break_token_id);
  d.image_end_token_id = v.width("image_end_token_id", d.image_end_token_id);
  d.max_image_size = v.width("max_image_size", v.width("image_size", t.positions * t.patch));
  if (const common::json::Value* a = v.find("projector_gelu_tanh_approximate"); a != nullptr) {
    if (!a->is_bool()) v.refuse("projector_gelu_tanh_approximate", "is no bool");
    d.gelu_tanh = a->boolean();
  } else {
    d.gelu_tanh = false;
  }
  return d;
}

bool has_tower(const std::string& dir) { return mqb::media_tower::holds_tower(dir, kConfig, "vision_encoder."); }

mqb::media_tower::Tower::Memory tower_memory(const TowerDesc& d, uint32_t patches) {
  Weights w;
  return {.weights = table_of(w, d, nullptr).bytes(loader::Place::Card), .scratch = room(d, patches).bytes};
}

std::unique_ptr<mqb::media_tower::Tower> make_tower(l0::Context& card, const std::string& dir, const TowerDesc& d,
                                                    uint32_t patches) {
  return std::make_unique<Tower>(card, dir, d, patches);
}

}  // namespace model::mistral5
