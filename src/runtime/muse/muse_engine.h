#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "loader/muse15_layout.h"
#include "loader/muse15_repack.h"
#include "model/muse15.h"

// Muse Glimmer 1.5's decode on one card, one token a step: the release's checkpoint uploaded in one weight form
// (loader/muse15_layout.h), and ONE captured list a step replays -
//
//   muse_embed (ctrl's current token) -> muse_norm_q
//   each layer: q|k|v|g GEMV -> muse_attn_prep (RoPE + ring | 4-bit K/V + cache) -> kol_attn decode + reduce
//               -> muse_gate_q -> o_proj GEMV -> muse_post_add_q -> gate|up GEMV -> muse_swiglu_q -> down GEMV
//               -> muse_post_add_q (the next layer's input norm, or the final norm)
//   lm_head GEMV -> muse_head (soft cap) -> argmax (ctrl.out_token[0]; it also sets the next current token and
//   advances ctrl.pos)
//
// The prompt goes through the same list a token at a time (no prompt pass yet). K/V: a sliding layer's 4096-row
// ring, a global layer's cache of max_len positions holding the 4-bit round-tripped values as bf16.
namespace runtime::muse {

class MuseEngine {
 public:
  // Loads `snapshot` (config.json read by model::muse15_desc: its layer count may be a prefix of the 52) onto
  // `ctx`'s card. `taps`: the list also copies the residual stream after the embedding and after each layer (the
  // reference's `embed` and `resid.L<i>`), read by taps().
  MuseEngine(l0::Context& ctx, const std::string& snapshot, loader::MuseWeightForm form, uint32_t max_len,
             bool taps = false);

  // Runs `id` at position `pos` through the model; returns the greedy next id.
  uint32_t step(uint32_t id, uint32_t pos);
  // Replays `n` steps from the device's own control block (each step's argmax feeding the next); returns their ids
  // and the replay's wall time in `seconds`.
  std::vector<uint32_t> generate(uint32_t n, double* seconds = nullptr);
  // The last step's soft-capped fp32 logits.
  std::vector<float> logits();
  // The last step's taps: bf16 [layers + 1][hidden], the embedding's row first (empty unless built with taps).
  std::vector<uint16_t> taps();
  const model::Muse15Desc& desc() const { return d_; }
  size_t weight_bytes() const { return weight_bytes_; }

 private:
  struct Linear {
    std::unique_ptr<l0::Mem> codes, scale, side;   // side: the fp32 bias (S4Bias) or the f16 offset (Exact)
    uint32_t K = 0, N = 0, S = 1;
  };
  struct Layer {
    Linear lin[4];                       // QkvG, OProj, GateUp, Down
    std::unique_ptr<l0::Mem> norms;      // fp32 [4][hidden]
    std::unique_ptr<l0::Mem> k, v;       // bf16 [rows][kv_heads][128]
  };
  std::unique_ptr<l0::Mem> up(const void* p, size_t bytes);
  Linear upload(const loader::MuseHostLinear& h, uint32_t K, uint32_t N, uint32_t S);
  l0::Kernel& kernel(const std::string& bin, const char* entry);
  void gemv(l0::CmdList& list, Linear& w, const void* x);
  void record();

  l0::Context& ctx_;
  l0::Queue q_;
  l0::Fence fence_;
  l0::CmdList imm_;
  model::Muse15Desc d_;
  loader::MuseWeightForm form_;
  uint32_t max_len_;
  size_t weight_bytes_ = 0;

  std::vector<Layer> layers_;
  Linear head_;
  std::unique_ptr<l0::Mem> emb_codes_, emb_scale_, emb_offset_, final_norm_, rope_;
  std::unique_ptr<l0::Mem> ctrl_, h_, xq_, part_, qv_, g_, attn_part_, attn_out_, logits_, argmax_part_, taps_;
  std::map<std::string, std::unique_ptr<l0::Module>> mods_;
  std::map<std::string, l0::Kernel> kers_;
  l0::CmdList list_;
};

}  // namespace runtime::muse
