#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "l0/context.h"
#include "loader/dflash_loader.h"
#include "runtime/capture.h"
#include "runtime/dflash/dflash_buffers.h"
#include "runtime/dflash/dflash_capture.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/engine.h"
#include "runtime/tap_drafter.h"

// the DFlash drafter in the decode loop - DFlash's weights, buffers and two
// captured lists behind runtime::TapDrafter, so runtime::Engine verifies its drafts, writes its taps and fills its
// ring (runtime/tap_drafter.h has the Engine's side).
//
// Lifetime and order (the Engine borrows the drafter; the drafter's draft list binds the Engine's Control):
//   1. loader::load_drafter(ctx, path, target model, format)            the weights, beside the loaded target
//   2. DFlashDrafter d(ctx, std::move(weights), head rows, max_len)     buffers at the engine's max_len, the
//                                                                       projection list
//   3. runtime::Engine e(ctx, std::move(target), max_len, false, kv, &d)  verify lists with the taps; reset()
//   4. d.attach(e)                                         the draft list over e's model and Control
// then per iteration: d.draft(e, k, T, seed) -> e.verify(k) -> host acceptance -> e.commit(j, next) (which replays
// the projection of rows 0..j). The drafter must outlive the Engine.
namespace runtime::dflash {

class DFlashDrafter final : public TapDrafter {
 public:
  // `head_rows`: the rows of the target head the draft list reads (vocab_size). `max_len`: the engine's (the RoPE rows). `max_k`: the deepest
  // block the engine verifies, 1 .. desc.max_k() (7 for DFlash 2's block of 8; `--spec-max`).
  // `seqs`: the engine's sequence slots - beside several, the scratch holds the batched pass's rows.
  DFlashDrafter(l0::Context& ctx, loader::DFlashWeights w, uint32_t head_rows, uint32_t max_len, uint32_t max_k,
                uint32_t seqs = 1);

  // Captures the draft list against the engine's target model (embedding and head) and its Control block.
  // `e` must have been built with this drafter. Once. One draft list per engine slot, each over its slot's Control and session.
  void attach(Engine& e);
  bool attached() const { return draft_ != nullptr; }

  // One block at the engine's pos: the anchor cur_token[0], K = k drafts into cur_token[1..k] (what e.verify(k)
  // reads), the walk greedy at temperature 0 or Gumbel at `temperature` with `seed` (set_draft_params' rules: a v1
  // drafter drafts greedily only). k must be 1 .. min(max_k(), e.max_verify_k()). Returns the readback: per draft
  // row its id, its 16 candidates (real ids), their head logits and the selector's realized scores - the draft
  // distribution q of row j is softmax(scores[j] / temperature) over cand[j] (server::dflash_q).
  const DFlashDraftOut& draft(Engine& e, uint32_t k, float temperature, uint64_t seed) override;
  bool samples() const override { return w_.desc.v2(); }
  bool project_wide(prefill::Context& cx, prefill::KernelCache& kc, PrefillScratch& s, const void* taps, uint32_t pos,
                    uint32_t n) override;
  bool project_wide(prefill::Context& cx, prefill::KernelCache& kc, const WideScratch& s, const void* taps, uint32_t pos,
                    uint32_t n) override;
  // the same beside any target (runtime::PipelineEngine's device 1) - runtime/tap_drafter.h.
  void attach_target(l0::Context& ctx, const loader::LoadedModel& target, const l0::Mem& control, uint32_t max_len) override;
  // the same beside a target given by its parts (Qwen3.8-Flash-Next: device 0's embedding, the last device's head)
  void attach_target(l0::Context& ctx, const DFlashTarget& target, const l0::Mem& control, uint32_t max_len);
  // after attach_target, beside a target of several requests (add_turn_sessions): sessions 1.. draft lists, session s's
  // over its request's Control `controls[s - 1]` on attach_target's device. Once.
  void attach_sessions(l0::Context& ctx, const DFlashTarget& target, const std::vector<const l0::Mem*>& controls);
  const DFlashDraftOut& draft_with(const std::function<void(l0::CmdList&)>& replay, uint32_t k, float temperature,
                                   uint64_t seed) override;
  // the draft split over two cards (Qwen3.8-Flash-Next tp): the drafter built on `layers`' card (its weights, ring,
  // taps and projection there), the selector's codebooks and projection moved to `head`'s card beside the target's
  // int8 head (`target.head`, read by the rerank); the layers' list over `layers_control`, the head's over
  // `head_control` (its drafts land there). Once, in place of attach_target. A pair of lists a session: session s's
  // over its request's Controls `layers_control[s]` / `head_control[s]` (one each without add_turn_sessions).
  void attach_split(l0::Context& layers, l0::Context& head, const DFlashTarget& target,
                    const std::vector<const l0::Mem*>& layers_control, const std::vector<const l0::Mem*>& head_control,
                    uint32_t max_len);
  // the split draft: `layers` runs the layers' list on its card, then `head` the head's list on the other - each
  // waits for its list
  const DFlashDraftOut& draft_with(const std::function<void(l0::CmdList&)>& layers,
                                   const std::function<void(l0::CmdList&)>& head, uint32_t k, float temperature,
                                   uint64_t seed) override;
  bool split() const override { return head_ != nullptr; }
  void add_sessions(l0::Context& ctx, uint32_t n) override;
  void add_turn_sessions(l0::Context& ctx, uint32_t n) override;
  void select(uint32_t slot) override;
  uint32_t sessions() const { return uint32_t(b_.sessions.size()) + 1; }

  // the batched draft and the row steps (runtime/tap_drafter.h): the lists over DFlashBuffers' tables.
  void draft_rows(Engine& e, const std::vector<DraftRun>& runs) override;
  // beside several slots, the scratch's rows (the wide lists: rows projection at add_sessions, the draft at attach)
  uint32_t draft_rows_max() const override { return b_.sessions.empty() ? kernels::dflash::kM : b_.draft_rows; }
  const DFlashDraftOut& readback(uint32_t slot) override { return *b_.session(slot).readback(); }
  l0::Mem& rows_taps() override { return *b_.rows_taps; }
  std::shared_ptr<const loader::DeviceWeight> candidate_head2() const override {
    return w_.candidate_bits == 2 ? w_.candidate_head : nullptr;
  }
  l0::CmdList& rows_projection(const std::vector<RowsCommit>& commits) override;
  const CapturedStep* draft_rows_step() const { return seqs_draft_.get(); }

  const model::DFlashDesc& desc() const { return w_.desc; }
  const loader::DFlashWeights& weights() const { return w_; }
  DFlashBuffers& buffers() { return b_; }
  const CapturedStep& project_step() const { return project_; }
  const CapturedStep* draft_step() const { return draft_.get(); }
  // The projection's last replay arguments (tests): its first position and its row count - the selected session's.
  uint32_t projected_pos() const { return ses().ctl()->proj_pos; }
  uint32_t projected_n() const { return ses().ctl()->proj_n; }

  // --- TapDrafter ---
  uint32_t max_k() const override { return max_k_; }
  const std::vector<uint32_t>& tap_layers() const override { return w_.desc.taps; }
  l0::Mem& taps() override { return *ses().taps; }
  uint32_t window() const override;
  l0::CmdList& projection(uint32_t pos, uint32_t n) override;
  void reset(l0::CmdList& imm) override;
  size_t bytes() const override { return w_.bytes + b_.bytes(); }
  // the ring in a snapshot - ring_k's bytes then ring_v's, as the device holds them (every layer, every
  // slot): 41,943,040 B for Qwen3.8's drafter. The key: FNV-1a over the descriptor's shapes, the format and the
  // hidden / final norm weights' bytes (read once at construction).
  size_t ring_bytes() const override { return b_.ring_k.size() + b_.ring_v.size(); }   // every session's size
  void save_ring(l0::CmdList& imm, void* host) const override;
  void load_ring(l0::CmdList& imm, const void* host) override;
  uint64_t key() const override { return key_; }

 private:
  loader::DFlashWeights w_;
  DFlashBuffers b_;
  uint32_t max_k_;
  uint64_t key_ = 0;
  CapturedStep project_;
  std::unique_ptr<CapturedStep> draft_;
  // the split form: the head card's rows and its list
  std::vector<std::unique_ptr<l0::Mem>> head_mem_;
  DFlashHeadSide hs_;
  std::unique_ptr<CapturedStep> head_;
  std::vector<CapturedStep> heads_;   // the further sessions' head lists
  Engine* engine_ = nullptr;
  // the selected session, the further sessions' projection lists and the further slots' draft lists (split: their
  // layers' lists).
  uint32_t cur_ = 0;
  std::vector<CapturedStep> projects_;
  std::vector<CapturedStep> drafts_;
  std::unique_ptr<CapturedStep> seqs_draft_;   // the batched draft list (several slots)
  std::unique_ptr<CapturedStep> rows_project_;   // the rows projection (several slots)
  // the batched draft at four blocks and the rows projection at kSeqsRows rows (seqs_rows' forms).
  std::unique_ptr<CapturedStep> seqs_draft_w_, rows_project_w_;
  DFlashBuffers::Session ses() const { return const_cast<DFlashBuffers&>(b_).session(cur_); }
};

}  // namespace runtime::dflash
