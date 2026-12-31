#pragma once
// Mistral 5 on card r of N, as the card engine asks it (model/model_family.h). What the model is to these questions:
//   - a list is a number of rows of any requests, chains and draft trees (mqb/blocks/row_lists.h); a run of one row is kept
//     by its step, a longer one by the Keep list behind it
//   - a request's state is the delta net's and the rows its convolution reads next, a tensor of each a block with a row a
//     request, and the target's hidden row its drafting layer reads next
//   - K, V and keys of a sparse attention lie on the pool's pages, whole on the one card that has the layer
//   - the experts that do not fit lie in host memory: read by the card, computed on the CPU, or held by card memory that
//     nobody else uses
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "model/mistral5/plan.h"
#include "model/mistral5/prompt.h"
#include "model/mistral5/share.h"
#include "model/model_family.h"
#include "mqb/blocks/row_lists.h"
#include "mqb/blocks/top_logits.h"
#include "mqb/experts/experts.h"
#include "mqb/experts/host.h"
#include "mqb/blocks/path_mover.h"
#include "mqb/loader/table.h"
#include "mqb/mnemosyne/growing_pool.h"

namespace model::mistral5 {

class Tapped;

// What the cards of a copy have in common.
struct Common {
  Model model;
  Settled settled;
  mqb::prefill::StateImages::Memory images;   // a prompt call's at its snapshot points
  std::unique_ptr<mqb::experts::Host> host;   // the CPU's side of the experts in host memory; null: the cards read them
};

// Memory the host writes a list's words into, and its place on the card.
struct Staged {
  Staged(l0::Context& ctx, void* card, size_t bytes) : card(card), host(ctx, l0::MemKind::Host, bytes) {}
  ListWords range() const { return {card, host.ptr(), host.size()}; }
  void* card;
  l0::Mem host;
};

class Card final : public FamilyCard {
 public:
  // Buffers alone; the weights are still to be filled (to_load), then loaded().
  Card(l0::Context& ctx, std::shared_ptr<Common> common, const CardSeat& seat);
  ~Card() override;
  mqb::loader::Table& to_load() { return *to_load_; }
  // Its weights lie where they stay. `embed`: the embedding in host memory, card 0's.
  void loaded(const void* embed);
  const mqb::experts::Part& experts() const { return part_; }
  // The CPU's side of the experts is there (Common::host): the lists it takes a part in have a second form.
  void with_host();

  std::span<const ListRow> lists() const override { return table_; }
  std::vector<ListWords> words(const ListKey& key) override;
  uint32_t record(const ListKey& key, uint32_t reach, l0::CmdList& into) override;
  PageTable page_table() override;
  uint32_t set_step(const ListKey& key, std::span<const StepRun> runs) override;
  StepRows step_rows(const ListKey& key, uint32_t run) override;
  void stepped(const ListKey& key, bool ended) override;
  void keep(std::span<const Kept> kept, std::vector<ListKey>& run) override;

  void state_pieces(uint32_t request, uint32_t pos, bool load, bool snapshot, std::vector<mqb::mnemosyne::CopyPiece>& out) override;
  std::vector<mqb::speculation::CardRows> kv_tensors() const override;
  size_t state_bytes() const override { return c_.state_bytes(); }
  uint64_t kv_key() const override;
  // A step's words name every row's position and request, so nothing on the card says where a request stands.
  void placed(uint32_t request, uint32_t pos, uint32_t) override {
    if (pos == 0 && experts_) experts_->left(request);
  }
  void media(uint32_t request, std::shared_ptr<const mqb::media_tower::Placed> rows) override;

  Lends lends() const override { return {pool_->most_lent(), "the expert cache"}; }
  uint32_t lend_pages(uint32_t pages) override;
  void take_back(uint32_t pages) override;
  bool wants_idle() const override { return experts_ && experts_->waits(); }
  void idle() override { experts_->settle(); }

  mqb::prefill::PromptUnits& prompt_units(const PromptLists& prompt) override;
  mqb::speculation::Taps& taps() override;
  Memory memory() const override;

  // --- what the drafting layer reads of the share (taps.h) ---
  Share& share() { return c_; }
  mqb::speculation::PositionRows position_rows() const {
    return {.rows = pool_->beside(), .pages = c_.pages->ptr(), .table_bytes = size_t(c_.s.table_pages()) * kU32,
            .row_bytes = c_.s.tap_kept, .page_rows = mqb::mnemosyne::kKvPage};
  }
  void* event(uint32_t n) const { return n < events_.size() ? events_[n] : nullptr; }
  uint32_t most_step_rows() const { return c_.rows; }

 private:
  // Where a request's rows lay in its last step.
  struct Stepped {
    uint64_t step = 0;
    uint32_t list = 0, at = 0;   // the run's place among the step's
  };
  void make_pool();

  std::shared_ptr<Common> common_;
  std::vector<std::vector<void*>> ends_;   // the landings' pointers, which the seat only lends
  std::vector<void*> events_;
  std::vector<ListRow> table_;
  Share c_;
  std::optional<mqb::loader::Table> to_load_;
  size_t weight_bytes_ = 0;
  std::optional<mqb::mnemosyne::GrowingPool> pool_;
  l0::Mem pages_host_;
  Staged words_, keep_, best_;
  std::optional<Staged> behind_;
  std::unique_ptr<mqb::blocks::TopLogits> top_;   // a row's best ids on this card's columns, for a sampler
  l0::Mem top_host_;
  std::unique_ptr<l0::Mem> expert_table_;
  mqb::experts::Part part_;
  std::unique_ptr<mqb::experts::Experts> experts_;
  std::unique_ptr<mqb::blocks::PathMover> paths_;   // of the tapped rows, with draft trees
  uint64_t steps_ = 0, kept_of_ = 0;   // the steps so far; the one the keep's words are of
  std::vector<Stepped> stepped_;
  std::unique_ptr<Prompt> prompt_;
  std::unique_ptr<Tapped> tapped_;
};

}  // namespace model::mistral5
