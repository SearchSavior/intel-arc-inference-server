#include "model/mistral5/card.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "model/mistral5/record.h"
#include "model/mistral5/taps.h"
#include "mqb/blocks/expert_layer.h"
#include "mqb/experts/addresses.h"
#include "mqb/speculation/chat_pieces.h"

namespace model::mistral5 {

using mqb::mnemosyne::CopyPiece;
using mqb::mnemosyne::kKvPage;

// A row's best ids with their logits, for a sampler, over a card's columns.
static std::string top_binary(uint32_t vocab) {
  return "drafter_candidate_R7_N" + std::to_string(vocab) + "_U" + std::to_string(vocab) + "_K" + std::to_string(mqb::blocks::kTopLogits);
}

Card::Card(l0::Context& ctx, std::shared_ptr<Common> common, const CardSeat& seat)
    : common_(std::move(common)), events_(seat.events.begin(), seat.events.end()),
      table_(mqb::blocks::row_lists(common_->model.dims.requests, common_->model.dims.trees, common_->model.dims.step_rows)),
      c_(ctx, common_->model.of(seat.rank), model::most_rows(table_)),
      pages_host_(ctx, l0::MemKind::Host, size_t(c_.s.requests) * c_.s.table_pages() * kU32),
      words_(ctx, at(c_.step.words), sizeof(mqb::blocks::StepWords)), keep_(ctx, at(c_.step.keep), sizeof(KeepRows)),
      best_(ctx, at(c_.step.best), size_t(c_.rows) * 16),
      top_host_(ctx, l0::MemKind::Host, size_t(c_.rows) * mqb::blocks::kTopLogits * 8), stepped_(c_.s.requests) {
  const Dims& s = c_.s;
  for (const CardSeat::Landing& l : seat.landings) {
    c_.landings.push_back(l);
    for (auto end : {&CardSeat::Landing::out, &CardSeat::Landing::in}) {
      ends_.emplace_back((l.*end).begin(), (l.*end).end());
      c_.landings.back().*end = ends_.back();
    }
  }
  if (c_.step.behind) behind_.emplace(ctx, at(c_.step.behind), sizeof(mqb::blocks::BehindWords));

  to_load_.emplace(table_of(c_.w, s.d, s.draft, common_->settled.tier.at(s.at.rank), {s.at.rank, s.at.cards}, common_->model.checkpoint));
  weight_bytes_ = to_load_->bytes(mqb::loader::Place::Card);
  make_pool();
  std::memset(pages_host_.ptr(), 0, pages_host_.size());

  const size_t scratch = mqb::blocks::TopLogits::scratch_bytes(s.vocab(), c_.rows);
  if (scratch > c_.step.expert_parts->size()) throw std::logic_error("mistral5: the experts' parts hold no best ids of a step's rows");
  top_ = std::make_unique<mqb::blocks::TopLogits>(ctx, top_binary(s.vocab()), s.vocab());
  top_->warm(c_.now, at(c_.step.logits), at(c_.step.expert_parts), scratch);
  if (c_.taps && s.trees && (paths_ = mqb::blocks::PathMover::make(ctx))) {
    c_.taps.moved_by(*paths_);
    (void)paths_->tables();
  }
}

Card::~Card() = default;

void Card::make_pool() {
  const Dims& s = c_.s;
  const Settled& to = common_->settled;
  pool_.emplace(c_.ctx, common_->model.pool_pages, to.pool.segment, to.pool.borrow, s.tap_kept);
  const auto tensors = [&](const TokenAttention& a, bool here) {
    PoolRows& r = c_.pool.emplace_back();
    const auto make = [&](std::unique_ptr<l0::Mem>& m, size_t row) {
      if (here && row) m = pool_->tensor(row);
    };
    make(r.kv, a.kv_row());
    make(r.kv_scales, a.scales_row());
    make(r.keys, s.d.index.dim);
    make(r.key_scales, 1);
  };
  for (const Block& b : s.d.blocks)
    if (b.mixer == Mixer::Sparse) tensors(Dims::kLayer, s.sparse_here(b));
  if (s.draft) tensors(Dims::kDraftLayer, s.draft_here());
  pool_->start(c_.paged(), c_.now);
  c_.pages = std::make_unique<l0::Mem>(c_.ctx, l0::MemKind::Device, pages_host_.size());
  c_.now.fill(c_.pages->ptr(), 0u, c_.pages->size());
}

void Card::loaded(const void* embed) {
  const Dims& s = c_.s;
  const uint32_t E = s.d.experts.count;
  to_load_.reset();
  c_.embed = embed;

  // where every expert lies, for the lists: layer after layer, then the drafting layer's, which are all on the card
  const mqb::experts::Tier& tier = common_->settled.tier[s.at.rank];
  std::vector<uint64_t> rows;
  const auto blocks = [&](const BlockWeights& w, const mqb::blocks::ExpertWidths& widths) {
    const auto b = mqb::blocks::LatentExperts().bytes(widths);
    return mqb::experts::Blocks{.gate_up = w.expert_up.ptr(), .down = w.expert_down.ptr(), .host = w.expert_host.ptr(),
                                .gate_up_bytes = b.up, .down_bytes = b.down};
  };
  for (const Block& b : s.d.blocks)
    if (b.feed == Feed::Experts)
      mqb::experts::add_layer(part_, rows, tier, b.feed_at, blocks(c_.w.blocks[&b - s.d.blocks.data()], s.experts()));
  mqb::experts::Part drafts;
  if (c_.w.draft) mqb::experts::add_layer(drafts, rows, mqb::experts::whole(1, E), 0, blocks(c_.w.draft->block, s.draft_experts()));
  expert_table_ = std::make_unique<l0::Mem>(c_.ctx, l0::MemKind::Device, rows.size() * 8);
  c_.now.copy(expert_table_->ptr(), rows.data(), rows.size() * 8);
  const auto row = [&](uint32_t layer) { return expert_table_->as<uint64_t>() + size_t(layer) * 2 * E; };
  for (const Block& b : s.d.blocks)
    if (b.feed == Feed::Experts) c_.w.blocks[&b - s.d.blocks.data()].expert_row = row(b.feed_at);
  if (c_.w.draft) c_.w.draft->block.expert_row = row(s.d.expert_blocks());

  part_.shape = {.experts = E, .per_row = s.d.experts.top, .hidden = s.d.experts.hidden, .inter = s.experts().inter,
                 .route_words = mqb::blocks::ExpertStep::kRouteWords, .slots = s.d.experts.top};
  part_.table = expert_table_->ptr();
  experts_ = std::make_unique<mqb::experts::Experts>(c_.ctx, part_, *kMistral5.experts, [this](const std::vector<uint64_t>& now) {
    if (common_->host) common_->host->set_rows(c_.s.at.rank, now);
  });
}

void Card::with_host() {
  for (ListRow& l : table_)
    if ((l.role == ListRole::Step || l.role == ListRole::Tree) && mqb::experts::host_takes(l.rows)) l.variants = 2;
}

// --- the lists -------------------------------------------------------------------------------------------------------

std::vector<ListWords> Card::words(const ListKey& key) {
  const ListRow& l = table_.at(key.list);
  if (l.role == ListRole::Best) return {};   // its launches bring the ids to the host
  if (l.role == ListRole::Keep) {
    std::vector<ListWords> w{keep_.range()};
    if (paths_)
      if (const mqb::blocks::RowMover::Tables t = paths_->tables(); t.bytes != 0) w.push_back({t.card, t.host, t.bytes});
    return w;
  }
  std::vector<ListWords> w{words_.range(), {best_.card, best_.host.ptr(), size_t(l.rows) * 16}};
  if (behind_) w.push_back(behind_->range());
  return w;
}

uint32_t Card::record(const ListKey& key, uint32_t reach, l0::CmdList& into) {
  const ListRow& l = table_.at(key.list);
  if (l.role == ListRole::Best) top_->record(into, at(c_.step.logits), l.rows, at(c_.step.expert_parts), top_host_.ptr());
  else if (l.role == ListRole::Keep) {
    record_keep(c_, l.rows, into);
    if (paths_) paths_->record(into);
  }
  else return record_step(c_, l.rows, reach, key.variant ? common_->host.get() : nullptr, into);
  return UINT32_MAX;
}

PageTable Card::page_table() { return {c_.pages->ptr(), pages_host_.as<uint32_t>(), c_.s.table_pages()}; }

uint32_t Card::set_step(const ListKey& key, std::span<const StepRun> runs) {
  const ListRow& l = table_.at(key.list);
  const Dims& s = c_.s;
  const mqb::blocks::StepWords w = mqb::blocks::step_words(l, runs, s.table_pages(), s.requests, s.max_len);
  for (const StepRun& r : runs) {
    if (r.pos + r.ids.size() > uint64_t(r.pages.size()) * kKvPage)
      throw std::out_of_range("mistral5: a step of request " + std::to_string(r.request) + " past its pages");
    if (std::ranges::any_of(r.ids, [&](uint32_t id) { return id >= s.d.vocab; }))
      throw std::invalid_argument("mistral5: a step reads an id outside the vocabulary");
  }
  *words_.host.as<mqb::blocks::StepWords>() = w;
  if (behind_) *behind_->host.as<mqb::blocks::BehindWords>() = mqb::blocks::behind_words(w, l.rows, s.requests);
  ++steps_;
  for (uint32_t i = 0; i < runs.size(); ++i) stepped_[runs[i].request] = {.step = steps_, .list = key.list, .at = i};
  if (l.variants < 2) return 0;
  if (s.at.rank == 0) common_->host->before_step(l.rows);   // there is one for the copy: the first card's call
  return common_->host->on(l.rows) ? 1 : 0;
}

StepRows Card::step_rows(const ListKey& key, uint32_t) {
  const ListRow& l = table_.at(key.list);
  const Dims& s = c_.s;
  const uint32_t first = s.at.rank * s.vocab();
  if (l.role == ListRole::Best) {
    auto* const ids = top_host_.as<uint32_t>();
    return {.rows = l.rows, .width = top_->c(), .ids = ids, .values = ids + size_t(l.rows) * top_->c(), .real = 0x7FFFFFFFu, .first = first};
  }
  if (l.role == ListRole::Keep) return {};
  auto* const ids = best_.host.as<uint32_t>();
  return {.rows = l.rows, .ids = ids, .values = s.at.cards > 1 ? ids + l.rows : nullptr, .logits = at(c_.step.logits),
          .logits_row = size_t(s.vocab()) * kF32, .logits_first = first};
}

void Card::stepped(const ListKey&, bool ended) {
  if (!ended && c_.s.at.rank == 0 && common_->host) common_->host->reset();
}

// --- keeping rows ----------------------------------------------------------------------------------------------------

void Card::keep(std::span<const Kept> kept, std::vector<ListKey>& run) {
  KeepRows& to = *keep_.host.as<KeepRows>();
  for (const Kept& k : kept) {
    const Stepped& s = stepped_.at(k.request);
    if (s.step != steps_) {   // the rows of a step lie where the next one's do
      if (k.rows != 0 && k.had > 1) throw std::logic_error("mistral5: rows are kept of a step behind which another one ran");
      continue;
    }
    if (std::exchange(kept_of_, steps_) != steps_) to = KeepRows{};
    mqb::blocks::keep_words(to.keep, s.at, k);
    to.held[s.at] = mqb::blocks::held_row(k, c_.s.requests);
    if (paths_) paths_->keep(steps_, {.request = k.request, .row0 = k.row0}, k.rows != 0 ? k.path : std::span<const uint8_t>{});
    if (k.rows == 0 || k.had == 1) continue;   // the step kept its one row itself
    const uint32_t rows = table_[s.list].rows;
    const auto list = std::ranges::find_if(table_, [&](const ListRow& l) { return l.role == ListRole::Keep && l.rows == rows; });
    const ListKey key{.list = uint32_t(list - table_.begin())};
    if (!std::ranges::contains(run, key)) run.push_back(key);
  }
  if (paths_) (void)paths_->stage();   // the list runs for the states whether a row moves or not
}

// --- a chat ----------------------------------------------------------------------------------------------------------

void Card::state_pieces(uint32_t request, uint32_t pos, bool, bool snapshot, std::vector<CopyPiece>& out) {
  // no image: the prompt pass stopped at the point, and the request stands there
  if (const uint8_t* const image = snapshot && prompt_ ? prompt_->image_of(request, pos) : nullptr)
    return mqb::speculation::image_piece(c_.s.at, image, 0, state_bytes(), out);
  size_t at = 0;
  for (const mqb::speculation::CardRows& t : c_.state_rows()) at = c_.state_piece(t, request, at, out);
}

std::vector<mqb::speculation::CardRows> Card::kv_tensors() const {
  const std::span<const mqb::speculation::CardRows> t = pool_->tensors();
  return {t.begin(), t.end()};
}

// "MISTRAL5", and the form of the image: the delta net's heads lie card after card, a drafter's rows behind the model's.
uint64_t Card::kv_key() const {
  return 0x4D495354'52000000ull | uint64_t(c_.s.at.cards) << 8 | uint64_t(c_.s.tap_kept != 0) << 1 | uint64_t(c_.s.draft);
}

void Card::media(uint32_t, std::shared_ptr<const mqb::media_tower::Placed> rows) {
  if (rows) mqb::media_tower::check_indexed(*rows, c_.s.d.hidden, "Mistral 5 Nano: the image rows: ");
}

uint32_t Card::lend_pages(uint32_t pages) {
  return pool_->lend(pages, [&](uint32_t segment) { experts_->unlend_segment(segment); }, c_.now);
}
void Card::take_back(uint32_t pages) {
  pool_->take_back(pages, [&](uint32_t segment) { experts_->lend_segment(segment); });
}

// --- the prompt pass and the drafters ----------------------------------------------------------------------------------

mqb::prefill::PromptUnits& Card::prompt_units(const PromptLists& prompt) {
  if (prompt_) return *prompt_;
  prompt_ = std::make_unique<Prompt>(c_, common_->images, experts_.get(), *prompt.compute, best_.card, best_.host.ptr());
  if (experts_) {
    std::vector<mqb::experts::Lend::Region> idle = experts_->buffers();
    std::ranges::copy(prompt_->idle(), std::back_inserter(idle));
    experts_->lend(common_->settled.tier[c_.s.at.rank], {}, idle, {}, pool_->elastic());
  }
  return *prompt_;
}

mqb::speculation::Taps& Card::taps() {
  if (!tapped_) tapped_ = std::make_unique<Tapped>(*this);
  return *tapped_;
}

FamilyCard::Memory Card::memory() const {
  Memory m;
  m.weights = weight_bytes_ + (expert_table_ ? expert_table_->size() : 0) + (experts_ ? experts_->bytes() : 0);
  m.kv = pool_->bytes() + c_.pages->size();
  m.state = gs::bytes(state_sizes(c_.s, c_.rows)) + gs::bytes(StepSizes::of(c_.s, c_.rows));
  if (c_.s.draft) m.state += DraftHead::bytes(c_.s);
  m.scratch = Prompt::bytes(c_.s) + c_.taps.bytes();
  m.host = common_->settled.tier[c_.s.at.rank].host_bytes([&](uint32_t) { return mqb::blocks::LatentExperts().bytes(c_.s.experts()).both(); });
  if (c_.s.at.rank == 0) m.later = state_images(state_bytes()).most();   // one memory for the cards
  return m;
}

}  // namespace model::mistral5
