#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/event.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "loader/muse15_layout.h"
#include "loader/muse15_repack.h"
#include "model/muse15.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/muse/muse_dflash.h"
#include "runtime/muse/muse_sizes.h"
#include "runtime/prompt_media.h"

// Muse Glimmer 1.5's decode on one card, one token a step: the release's checkpoint uploaded in its card layout
// (loader/muse15_layout.h), and ONE captured list a step replays -
//
//   muse_embed (ctrl's current token) -> muse_norm_q
//   each layer: q|k|v|g GEMV -> muse_attn_prep (RoPE + ring | 4-bit K/V + cache) -> muse_attn decode + reduce
//               -> muse_gate_q -> o_proj GEMV -> muse_post_add_q -> gate|up GEMV -> muse_swiglu_q -> down GEMV
//               -> muse_post_add_q (the next layer's input norm, or the final norm)
//   lm_head GEMV -> muse_head (soft cap) -> argmax (ctrl.out_token[0]; it also sets the next current token and
//   advances ctrl.pos)
//
// The prompt pass (prefill) runs chunks of up to 4096 rows through the same layers: short chunks (C <= 320) use
// direct on-the-fly FQ4 GEMM (muse_pf_gemm_fq4); longer chunks use exact muse_dequant + pf_gemm_T0_B16_RG8 by default,
// or opt-in native group-256 W4A8 (muse_pf_gemm_w4a8_RG8 + fused OUT_I8 muse_prep_M4096_I8, zero dequant) when
// pf_w4a8 or MUSE_W4A8=1 is set; muse_pf_attn.cl's PAIR RB=2 flash attention; then the last row's head and argmax.
// K/V: a sliding layer's 8192-row bf16 ring (a chunk and the window before it), a global layer's packed 4-bit cache
// of max_len positions (320 B a position, widened once per layer into reusable bf16 scratch during prefill).
namespace runtime::muse {

class MuseTpEngine;

class MuseEngine {
 public:
  struct Tp {
    uint32_t rank = 0;
    uint32_t world = 1;
  };
  // Loads `snapshot` (config.json read by model::muse15_desc: its layer count may be a prefix of the 52) onto
  // `ctx`'s card. `taps`: the list also copies the residual stream after the embedding and after each layer (the
  // reference's `embed` and `resid.L<i>`), read by taps(). `deterministic`: under l0-int8 (pf_w4a8), keep W4A8 at
  // every chunk width instead of switching to direct FQ4 bf16 on short chunks (<= 320 rows) so prefix-cache tail
  // chunks match cold runs bit for bit.
  MuseEngine(l0::Context& ctx, const std::string& snapshot, uint32_t max_len, bool taps = false, bool pf_w4a8 = false,
             bool deterministic = false, uint32_t max_num_seqs = 1);

  void select_slot(uint32_t slot);
  uint32_t slots() const { return seqs_; }
  uint32_t active_slot() const { return cur_slot_; }
  uint32_t position_of(uint32_t slot) const { return slots_.at(slot).pos; }

  // Multi-slot batched decode/verify: packs arbitrary slots and per-slot token runs (total 1..16 rows) into ONE
  // forward pass (M in {2, 4, 8, 16}), returning GPU argmax per row and optionally copying fp32 logits.
  struct RowRun {
    uint32_t slot = 0;
    std::vector<uint32_t> ids;
  };
  std::vector<uint32_t> verify_rows(const std::vector<RowRun>& runs, std::vector<float>* logits_out = nullptr);
  void commit_slot(uint32_t slot, uint32_t keep_n, uint32_t row_off = 0);

  // Runs `id` at position `pos` through the model; returns the greedy next id.
  uint32_t step(uint32_t id, uint32_t pos);
  // The prompt pass: appends `ids` at positions [pos_, pos_ + ids.size()) in chunks of up to `chunk_rows` (default
  // kPfC); returns the greedy next id, the control block left for generate(), the pass's wall time in `seconds`.
  // `profile`: every chunk launch's device time added to its family's row (us), the sum of every chunk.
  uint32_t prefill(const std::vector<uint32_t>& ids, double* seconds = nullptr,
                   std::map<std::string, double>* profile = nullptr, uint32_t chunk_rows = kPfC);
  static constexpr uint32_t kPfC = kPrefillChunk;
  static constexpr uint32_t kBlock = runtime::muse::kBlock;
  // Replays `n` steps from the device's own control block (each step's argmax feeding the next); returns their ids
  // and the replay's wall time in `seconds`.
  std::vector<uint32_t> generate(uint32_t n, double* seconds = nullptr);
  // One decode step from the device's control block (as generate's), every launch's device time added to its
  // family's row (us).
  void profile_step(std::map<std::string, double>& profile);
  // Verifies 1..16 contiguous tokens starting at pos_ in one multi-row list (M in {2, 4, 8, 16}, same per-row
  // arithmetic and split-K order as M = 1), writes every row's soft-capped fp32 logits to logits_out ([n][vocab]),
  // and advances pos_ by ids.size().
  void verify(const std::vector<uint32_t>& ids, std::vector<float>& logits_out);
  // Attaches a DFlash 2 drafter (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) sharing this engine's Control,
  // embedding and lm_head, and enables residual tap capture in step, verify and prefill.
  void attach_drafter(const std::string& draft_snapshot);
  bool has_drafter() const { return drafter_ != nullptr; }
  const MuseDFlash* drafter() const { return drafter_.get(); }
  uint64_t drafter_key() const { return drafter_ ? drafter_->key() : 0ull; }
  // Speculative round: propose k (1..15) drafts from anchor at pos_, verify [anchor, drafts...] without advancing
  // pos_, then commit_spec(keep_n) to advance pos_ by keep_n (1..n) and project only those committed tap rows.
  const dflash::DFlashDraftOut& propose(uint32_t anchor, uint32_t k, float temperature = 0.0f, uint64_t seed = 0);
  void verify_spec(const std::vector<uint32_t>& ids, std::vector<float>& logits_out);
  // GPU-argmax speculative verify for greedy rounds: reads back only Control (256 B) instead of M x vocab fp32 logits.
  std::vector<uint32_t> verify_spec_greedy(const std::vector<uint32_t>& ids);
  void commit_spec(uint32_t keep_n);
  // Resets logical position to 0 and zeroes all per-sequence device state (control block, sliding rings, global KV).
  // Keeps media_ (cleared by set_media(nullptr)).
  void reset();
  void set_media(std::shared_ptr<const PromptMedia> m);
  void set_deterministic(bool on) { deterministic_ = on; }
  bool deterministic() const { return deterministic_; }
  bool pf_w4a8() const { return pf_w4a8_; }
  bool is_tp() const { return tp_.world > 1u; }
  // True when a hooked prefill cuts at kRestoreGrid (64) before the prompt end: always on l0, and on l0-int8 under
  // --deterministic (matching Qwen3.8's rule in runtime/prefill_chunks.h).
  bool restore_grid_on() const { return !pf_w4a8_ || deterministic_; }
  uint32_t position() const { return cur().pos; }
  uint32_t max_len() const { return max_len_; }
  // Prefix-cache snapshot/restore hooks (sliding rings' last kRingKeep rows + global 4-bit KV [begin, end)).
  using BlockHook = std::function<void(uint32_t end_pos, bool is_block_end)>;
  void set_block_hook(BlockHook hook) { block_hook_ = std::move(hook); }
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t positions) const;
  void save_state(void* host);
  void load_state(const void* host, uint32_t pos);
  void save_kv(uint32_t begin, uint32_t end, void* host);
  void load_kv(uint32_t begin, uint32_t end, const void* host);
  // The last step's soft-capped fp32 logits.
  std::vector<float> logits();
  void read_logits(std::span<float> dst);
  // Per-card local logits readback (equals vocab on 1-card, vocab/2 on TP=2).
  void read_logits_local(std::span<float> dst);
  uint32_t vocab_local() const { return vocab_loc(); }
  // The last step's taps: bf16 [layers + 1][hidden], the embedding's row first (empty unless built with taps).
  std::vector<uint16_t> taps();
  // Diagnostics and byte-test helpers: launched kernel entries, device weight readback, persistent state dump, scratch
  // poison (verifies no kernel reads uninitialized scratch).
  const std::set<std::string>& launched_kernels() const { return launched_kernels_; }
  void clear_launched_kernels() { launched_kernels_.clear(); }
  void read_linear_device(uint32_t layer, model::MuseLinearId id, std::vector<uint32_t>& codes,
                          std::vector<uint16_t>& scale, std::vector<uint16_t>& offset);
  void read_embed_device(std::vector<uint8_t>& codes, std::vector<uint16_t>& scale, std::vector<uint16_t>& offset);
  void read_persistent_state(std::vector<uint8_t>& out);
  void poison_scratch();
  const model::Muse15Desc& desc() const { return d_; }
  uint32_t head_id() const { return cur().head_id; }
  size_t weight_bytes() const { return weight_bytes_; }
  size_t vision_skipped() const { return vision_skipped_; }
  double load_seconds() const { return load_seconds_; }
  const std::string& load_profile() const { return load_profile_; }

 private:
  friend class MuseTpEngine;
  // TP=2 per-card constructor: allocates weight/KV/scratch/mailbox buffers without opening the checkpoint
  // (MuseTpEngine streams both cards from a single disk read and then calls finish_tp_init()).
  MuseEngine(l0::Context& ctx, const model::Muse15Desc& d, uint32_t max_len, bool taps, bool pf_w4a8,
             bool deterministic, uint32_t max_num_seqs, Tp tp);
  void finish_tp_init(void* peer_tp_landing, uint32_t spin_limit);
  void reset_tp_crossings();
  void ensure_tp_prefill_scratch();
  struct MediaSlice {
    uint32_t chunk_row;
    size_t stage_off;
    size_t bytes;
  };
  struct Prof {
    uint32_t cap;
    l0::EventPool pool;
    std::vector<l0::Event> ev;
    std::vector<std::string> fam;
    explicit Prof(l0::Context& ctx, uint32_t max_events = 2048) : cap(max_events), pool(ctx, max_events) {
      ev.reserve(max_events);
    }
    l0::Event* next(const std::string& f) {
      if (ev.size() >= cap)
        throw std::overflow_error("muse: profile event pool exceeded (" + std::to_string(cap) + ")");
      ev.emplace_back(pool, uint32_t(ev.size()));
      fam.push_back(f);
      return &ev.back();
    }
  };
  // Records one unit of a 2-chunk-in-flight TP prefill chunk on `lane_idx` (0 or 1):
  //   unit 0: embed + norm + layer 0 attention + o_proj -> lane.part
  //   unit 2*l + 1: o_proj post_add_q_tp + layer l MLP + down -> lane.part
  //   unit 2*l + 2: down post_add_q_tp (+ optional tap copy) + layer l+1 attention + o_proj -> lane.part
  //   unit 2*layers: final down post_add_q_tp (bf16 -> lane.xq) (+ optional tap copy)
  // Returns lane.part when a crossing follows (unit < 2*layers), else nullptr.
  void* record_tp_prefill_unit(l0::CmdList& L, uint32_t lane_idx, uint32_t unit_idx, uint32_t pos, uint32_t C,
                               const void* ids_src, const void* ctrl_src, const std::vector<MediaSlice>& media_slices,
                               uint32_t tap_row0, uint32_t tap_rows, Prof* prof);
  void record_tp_prefill_head(l0::CmdList& L, uint32_t lane_idx, uint32_t last_row, const void* ctrl_src);
  size_t rings_state_bytes() const;
  void save_rings(void* host, uint32_t pos, l0::CmdList* copy_list = nullptr);
  void load_rings(const void* host, uint32_t pos, l0::CmdList* copy_list = nullptr);
  void save_global_kv(uint32_t begin, uint32_t end, void* host, l0::CmdList* copy_list = nullptr);
  void load_global_kv(uint32_t begin, uint32_t end, const void* host, l0::CmdList* copy_list = nullptr);

  uint32_t q_heads_loc() const { return d_.q_heads / tp_.world; }
  uint32_t kv_heads_loc() const { return d_.kv_heads / tp_.world; }
  uint32_t q_n_loc() const { return q_heads_loc() * d_.head_dim; }
  uint32_t kv_n_loc() const { return kv_heads_loc() * d_.head_dim; }
  uint32_t qkvg_n_loc() const { return 2 * q_n_loc() + 2 * kv_n_loc(); }
  uint32_t inter_loc() const { return d_.inter / tp_.world; }
  uint32_t vocab_loc() const { return d_.vocab / tp_.world; }
  uint32_t argmax_groups() const { return (vocab_loc() + 1023u) / 1024u; }
  uint32_t full_tgt(uint32_t M = 1) const {
    if (M >= 4u) return (512u / M) / kv_heads_loc();
    return is_tp() ? 512u : kFullTgt;
  }
  size_t global_kv_bytes_loc() const { return size_t(2) * (kv_n_loc() / 2 + kv_n_loc() / d_.kv_group * 4); }

  struct Linear {
    std::unique_ptr<l0::Mem> codes, scale, offset;
    std::unique_ptr<l0::Mem> bf16_w;   // optional resident unpacked bf16 [K][N] in spare VRAM for prefill
    bool bf16_ready = false;
    uint32_t K = 0, N = 0, S = 1;
    bool nc2 = false;
  };
  struct Layer {
    Linear lin[4];                       // QkvG, OProj, GateUp, Down
    std::unique_ptr<l0::Mem> norms;      // fp32 [4][hidden]
    std::unique_ptr<l0::Mem> k, v;       // sliding: bf16 [ring][kv_heads_loc][128]; global: packed 4-bit K / V
    std::unique_ptr<l0::Mem> kv_so;      // global only: packed f16 {scale, offset} [max_len][kv_heads_loc][8 u32]
  };
  std::unique_ptr<l0::Mem> up(const void* p, size_t bytes);
  l0::Kernel& kernel(const std::string& bin, const char* entry);
  struct RowBufs {
    void *h, *xq, *part, *qv, *g, *attn_acc, *attn_ms, *attn_out, *logits, *argmax_part, *sw_h, *sw_amax, *post_a,
        *post_ssa, *post_ssh, *post_mh, *post_mn;
  };
  void gemv(l0::CmdList& list, Linear& w, const void* x, Prof* prof, const char* fam, uint32_t M = 1,
            void* part_out = nullptr);
  void record(l0::CmdList& L, Prof* prof);
  void record_rows(l0::CmdList& L, uint32_t M, const RowBufs& b, Prof* prof, uint32_t shared_rg = 0);
  void record_chunk(l0::CmdList& L, uint32_t pos, uint32_t C, Prof* prof, const std::vector<MediaSlice>& media_slices,
                    uint32_t tap_row0 = 0, uint32_t tap_rows = 0);
  void ensure_verify_scratch();

  struct SlotState {
    uint32_t pos = 0;
    uint32_t head_id = 0;
    uint32_t kv_dirty_pos = 0;
    uint32_t spec_verified_n = 0;
    std::shared_ptr<const PromptMedia> media;
  };
  SlotState& cur() { return slots_[cur_slot_]; }
  const SlotState& cur() const { return slots_[cur_slot_]; }
  void* slot_k(uint32_t l, uint32_t s) const;
  void* slot_v(uint32_t l, uint32_t s) const;
  void* slot_kv_so(uint32_t l, uint32_t s) const;
  static uint32_t shared_rg_for(uint32_t M) { return M >= 16u ? 16u : (M >= 8u ? 8u : (M >= 4u ? 4u : 0u)); }
  l0::CmdList& ensure_verify_list(uint32_t M, bool shared = true);

  l0::Context& ctx_;
  l0::Queue q_;
  l0::Fence fence_;
  l0::CmdList imm_;
  model::Muse15Desc d_;
  Tp tp_{};
  uint32_t max_len_;
  uint32_t seqs_ = 1;
  uint32_t cur_slot_ = 0;
  std::vector<SlotState> slots_;
  size_t weight_bytes_ = 0;
  size_t vision_skipped_ = 0;
  size_t vram_used_ = 0;
  double load_seconds_ = 0.0;
  std::string load_profile_;

  std::vector<Layer> layers_;
  Linear head_;
  std::unique_ptr<l0::Mem> emb_codes_, emb_scale_, emb_offset_, final_norm_, rope_;
  std::unique_ptr<l0::Mem> ctrl_, h_, xq_, part_, qv_, g_, attn_acc_, attn_ms_, attn_out_, logits_, argmax_part_, taps_;
  std::unique_ptr<l0::Mem> sw_h_, sw_amax_;   // decode's SwiGLU: h bf16 [inter_loc] and its work-groups' amaxes
  std::unique_ptr<l0::Mem> post_a_, post_ssa_, post_ssh_, post_mh_, post_mn_;   // decode's 3-phase post-add + norm scratches
  // TP=2 decode/verify mailbox state and pinned host Control mirrors (allocated only when tp_.world > 1).
  std::unique_ptr<l0::Mem> tp_landing_, tp_ctr_, tp_state_, tp_state_host_, ctrl_in_host_, ctrl_out_host_;
  void* peer_tp_landing_ = nullptr;
  uint32_t spin_limit_ = 1u << 22;
  // the prompt pass's (allocated by its first call): ids, h, the activations, a linear's fp32 output, q, the gate, the
  // attention's output - each kPfC rows - and one linear's bf16 weights
  std::unique_ptr<l0::Mem> pf_ids_, pf_h_, pf_xq_, pf_part_, pf_q_, pf_g_, pf_attn_, pf_w_, pf_wk_, pf_wv_, pf_silu_tab_,
      pf_sig_tab_, pf_xq_i8_, pf_xs_, pf_xsum_;
  struct PfLane {
    std::unique_ptr<l0::Mem> ctrl, ids, h, xq, part, q, g, attn, peer, xq_i8, xs, xsum;
  };
  PfLane pf_lanes_[2];
  std::unique_ptr<l0::Mem> media_stage_;
  BlockHook block_hook_;
  bool pf_w4a8_ = false;
  bool deterministic_ = false;
  std::set<std::string> launched_kernels_;
  std::map<std::string, std::unique_ptr<l0::Module>> mods_;
  std::map<std::string, l0::Kernel> kers_;
  l0::CmdList list_;
  struct VerifyBufs {
    std::unique_ptr<l0::Mem> h, xq, part, qv, g, attn_acc, attn_ms, attn_out, logits, argmax_part, sw_h, sw_amax,
        post_a, post_ssa, post_ssh, post_mh, post_mn;
  };
  std::unique_ptr<VerifyBufs> verify_bufs_;
  std::map<uint32_t, l0::CmdList> verify_lists_;
  std::map<uint32_t, l0::CmdList> batch_verify_lists_;
  std::unique_ptr<MuseDFlash> drafter_;
  std::unique_ptr<l0::CmdList> tap_list_;
};

}  // namespace runtime::muse
