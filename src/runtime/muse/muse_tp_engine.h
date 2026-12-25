#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/sync_event.h"
#include "model/muse15.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/muse/muse_engine.h"
#include "runtime/muse/muse_sizes.h"
#include "runtime/prompt_media.h"
#include "runtime/side_thread.h"

// Two-card Tensor Parallel (`--parallel tp`) engine for Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B-INT4):
//   - Column-parallel Q|K|V|G (16 q / 1 kv head/card), Gate|Up (9984 inter/card) and lm_head (101,024 rows/card);
//     row-parallel OProj (K=2048/card) and Down (K=9984/card); replicated embed_tokens, sandwich norms and RoPE.
//   - Decode / verify (M in {1, 2, 4, 8, 16}): fused P2P mailbox all-reduce inside muse_post_a_tp (tp_mail.h) before
//     every sandwich post-norm so both cards hold bit-identical residuals; vocab-sharded tp_argmax merged on host.
//   - Prompt pass (prefill): 2 chunks in flight over dual per-card lanes with BCS copy-engine P2P DMA + SyncEventPool
//     events hiding o_proj / down_proj transfers behind the paired chunk's compute, plus prefix-cache hooks.
//   - DFlash 2 drafter: TP-sharded 5-layer body (Q=16, KV=4, inter=9984/card) with parallel bf16-packed P2P mailbox
//     all-reduce and GPU top-16 merge -> df_select in one submit.
namespace runtime::muse {

class MuseTpEngine {
 public:
  static constexpr uint32_t kPfC = kPrefillChunk;
  static constexpr uint32_t kBlock = runtime::muse::kBlock;
  using RowRun = MuseEngine::RowRun;
  using BlockHook = MuseEngine::BlockHook;

  // `card1` must be a view of `card0`'s Level Zero context with symmetric P2P access.
  MuseTpEngine(l0::Context& card0, l0::Context& card1, const std::string& snapshot, uint32_t max_len,
               bool taps = false, bool pf_w4a8 = false, bool deterministic = false, uint32_t max_num_seqs = 1,
               uint32_t timeout_ms = 30000, uint32_t prefill_timeout_ms = 120000);
  ~MuseTpEngine();

  void select_slot(uint32_t slot);
  uint32_t slots() const { return lead().slots(); }
  uint32_t active_slot() const { return lead().active_slot(); }
  uint32_t position_of(uint32_t slot) const { return lead().position_of(slot); }

  std::vector<uint32_t> verify_rows(const std::vector<RowRun>& runs, std::vector<float>* logits_out = nullptr);
  void commit_slot(uint32_t slot, uint32_t keep_n, uint32_t row_off = 0);

  uint32_t step(uint32_t id, uint32_t pos);
  uint32_t prefill(const std::vector<uint32_t>& ids, double* seconds = nullptr,
                   std::map<std::string, double>* profile = nullptr, uint32_t chunk_rows = 0);
  std::vector<uint32_t> generate(uint32_t n, double* seconds = nullptr);
  void profile_step(std::map<std::string, double>& profile);
  void verify(const std::vector<uint32_t>& ids, std::vector<float>& logits_out);

  void attach_drafter(const std::string& draft_snapshot);
  bool has_drafter() const { return lead().has_drafter(); }
  const MuseDFlash* drafter() const { return lead().drafter(); }
  uint64_t drafter_key() const { return lead().drafter_key(); }

  const dflash::DFlashDraftOut& propose(uint32_t anchor, uint32_t k, float temperature = 0.0f, uint64_t seed = 0);
  void verify_spec(const std::vector<uint32_t>& ids, std::vector<float>& logits_out);
  std::vector<uint32_t> verify_spec_greedy(const std::vector<uint32_t>& ids);
  void commit_spec(uint32_t keep_n);

  void reset();
  void set_media(std::shared_ptr<const PromptMedia> m);
  void set_deterministic(bool on);
  bool deterministic() const { return lead().deterministic(); }
  bool pf_w4a8() const { return lead().pf_w4a8(); }
  bool restore_grid_on() const { return lead().restore_grid_on(); }
  bool is_tp() const { return true; }
  uint32_t position() const { return lead().position(); }
  uint32_t max_len() const { return lead().max_len(); }

  void set_block_hook(BlockHook hook) { block_hook_ = std::move(hook); }
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t positions) const;
  void save_state(void* host);
  void load_state(const void* host, uint32_t pos);
  void save_kv(uint32_t begin, uint32_t end, void* host);
  void load_kv(uint32_t begin, uint32_t end, const void* host);

  std::vector<float> logits();
  void read_logits(std::span<float> dst);
  std::vector<uint16_t> taps();

  const model::Muse15Desc& desc() const { return lead().desc(); }
  uint32_t head_id() const { return lead().head_id(); }
  size_t weight_bytes() const { return lead().weight_bytes(); }
  size_t vision_skipped() const { return vision_skipped_; }
  double load_seconds() const { return load_seconds_; }
  const std::string& load_profile() const { return load_profile_; }

  // Diagnostics & testing helpers.
  MuseEngine& card(uint32_t r) { return *cards_.at(r); }
  const MuseEngine& card(uint32_t r) const { return *cards_.at(r); }
  void drop_next(uint32_t card_idx) { drop_ = int(card_idx); }
  void poison_scratch();
  void read_persistent_state(std::vector<uint8_t>& out);

 private:
  MuseEngine& lead() { return *cards_[0]; }
  const MuseEngine& lead() const { return *cards_[0]; }
  void run_lists(std::array<l0::CmdList*, 2> lists, const char* what, bool check_crossings = true);
  void check_crossings(const char* what);
  [[noreturn]] void fail(const std::string& what);
  void project_prefill_both(uint32_t pos0, uint32_t n, uint32_t lane);
  void invoke_mid_hook(uint32_t hook_pos);
  void read_verify_logits_merged(uint32_t rows, std::vector<float>& dst);

  std::array<std::unique_ptr<MuseEngine>, 2> cards_;
  const uint64_t timeout_ns_, prefill_timeout_ns_;
  SideThread side_;
  bool broken_ = false;
  int drop_ = -1;
  std::vector<bool> lost_;
  BlockHook block_hook_;
  bool in_mid_hook_ = false;
  uint32_t mid_hook_pos_ = 0;
  size_t vision_skipped_ = 0;
  double load_seconds_ = 0.0;
  std::string load_profile_;

  // Persistent TP prefill async compute/copy lists, cross-device event pool, and host staging.
  std::array<std::unique_ptr<l0::CmdList>, 2> compute_, copy_, kv_copy_;
  std::unique_ptr<l0::SyncEventPool> chunk_events_;
  std::array<std::unique_ptr<l0::Mem>, 2> pf_ids_host_, pf_ctrl_host_;
};

}  // namespace runtime::muse
