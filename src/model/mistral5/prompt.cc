#include "model/mistral5/prompt.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "model/mistral5/record.h"
#include "model/settings.h"
#include "mqb/blocks/launch_list.h"
#include "mqb/blocks/linear.h"
#include "mqb/blocks/slot_matrix.h"
#include "mqb/prefill/cut.h"
#include "mqb/prefill/inputs.h"

namespace model::mistral5 {

using namespace mqb::blocks;
using Fiber = mqb::fiber::UbersMeerFiber;

namespace {

enum Buffer : uint32_t { kUpdate, kUpdatePeer, kLatent, kLatentPeer };

// The places of a unit's scratch, one behind the other from `base` on (null: their sizes alone).
struct Carve {
  std::byte* base = nullptr;
  size_t used = 0;
  void* operator()(size_t bytes) {
    void* const p = base ? base + used : nullptr;
    used += (bytes + 4095) / 4096 * 4096;
    return p;
  }
};
constexpr uint32_t whole_tiles(uint32_t rows) { return round_up(rows, DenseProduct::kTile); }

size_t slab_bytes(const Dims& s) {
  const uint32_t K = std::max({s.dense_inter(), s.d.q_n(), 2 * s.d.hidden});
  return size_t(K) * kernels::linear::kPfSlabWidth * kBf16;
}

// The rows of a turn at most: what the choice has room for beside the scores.
uint32_t turn_most(const Dims& s) { return kMistral5.prompt.choice_rows->at(s.at.cards).rows; }

// The most runs' parts of a chunk, and the blocks its rows go through a delta net's state in (0: one by one).
size_t parts_most(const Dims& s) { return s.requests + kImages; }
size_t blocks_most(const Dims& s, uint32_t rows) {
  const auto& tokens = kMistral5.prompt.delta_blocks;
  return tokens ? mqb::blocks::blocks_most(rows, parts_most(s), *tokens) : 0;
}

struct MixerRoom {
  void *in, *fp8, *turned, *y, *gates, *raw, *mixed, *decay, *made, *walked, *out, *index_in, *index_y, *index_q, *index_w, *q, *hist, *counts, *lists, *slab;
  size_t sparse_end = 0;   // where a sparse attention's places end
  MixerRoom(Carve& c, const Dims& s, uint32_t rows) {
    const Mistral5Desc& d = s.d;
    const DeltaProduct g = s.delta();
    const size_t R = whole_tiles(rows), T = turn_most(s);
    const bool sparse = s.sparse_layers() != 0;
    in = c(R * d.hidden * kBf16);
    fp8 = c(sparse ? R * d.hidden * kBf16 : 0);
    turned = c(s.hadamard != 0 ? R * d.hidden * kBf16 : 0);
    y = c(R * std::max(g.outputs(), sparse ? TokenAttention::kProducts : 0) * kF32);
    gates = c(R * std::max(g.gates(), sparse ? TokenAttention::kKeyProducts : 0) * kF32);
    slab = c(slab_bytes(s));
    out = c(R * std::max(g.out(), sparse ? d.q_n() : 0) * kBf16);
    const size_t from = c.used;   // a mixer is one of the two
    raw = c(R * g.raw_row());
    mixed = c(R * g.mixed_row());
    decay = c(R * g.gate_row());
    made = c(g.made_bytes(blocks_most(s, rows), kMistral5.prompt.delta_blocks.value_or(0)));
    walked = c(R * g.out() * kBf16);
    const size_t end = std::exchange(c.used, from);
    const size_t index = size_t(d.index.heads) * d.index.dim;
    index_in = c(sparse ? R * d.hidden * kBf16 : 0);
    index_y = c(sparse ? R * index * kF32 : 0);
    index_q = c(sparse ? R * index * kBf16 : 0);
    index_w = c(sparse ? R * d.index.heads * kF32 : 0);
    q = c(sparse ? R * d.q_n() * kBf16 : 0);
    hist = c(sparse ? T * TokenAttention::kHistRow : 0);
    counts = c(sparse ? T * TokenAttention::counts_row(score_stride(s.max_len, s.max_len)) : 0);
    lists = c(sparse ? T * TokenAttention::kListRow : 0);
    sparse_end = c.used;
    c.used = std::max(c.used, end);
  }
};

ExpertShape expert_shape(const Dims& s) { return {.experts = s.d.experts.count, .per_row = s.d.experts.top}; }

struct ExpertsRoom {
  void *router, *in, *routes, *inner, *out, *slab;
  ExpertTable table;
  ExpertsRoom(Carve& c, const Dims& s, uint32_t rows) {
    const Mistral5Desc& d = s.d;
    const size_t R = whole_tiles(rows), E = d.experts.count;
    const ExpertShape shape = expert_shape(s);
    const size_t sorted = size_t(shape.tiles(rows)) * shape.tile;
    router = c(R * s.router_n() * kF32);
    in = c(R * d.experts.hidden * kBf16);
    routes = c(R * ExpertStep::kRouteWords * kU32);
    table.counts = c((R + 63) / 64 * E * kU32);
    table.header = c((8 + E) * kU32);
    table.tiles = c(size_t(shape.tiles(rows)) * 8);
    table.rows = c(sorted * kU32);
    table.pairs = c(R * d.experts.top * kU32);
    table.items = c(size_t(shape.items(rows)) * 16);
    slab = c(slab_bytes(s));
    inner = c(sorted * s.experts().inter * kBf16);
    out = c(sorted * d.experts.hidden * kF32);
  }
};

struct FeedRoom {
  void *in, *inner, *inner_in, *part, *more, *latent, *slab;
  FeedRoom(Carve& c, const Dims& s, uint32_t rows) {
    const Mistral5Desc& d = s.d;
    const size_t R = whole_tiles(rows), I = std::max(s.dense_inter(), s.shared_inter());
    in = c(R * d.hidden * kBf16);
    inner = c(R * I * kF32);
    inner_in = c(R * I * kBf16);
    part = c(R * d.hidden * kF32);
    more = c(R * d.hidden * kF32);
    latent = c(R * d.experts.hidden * kBf16);
    slab = c(slab_bytes(s));
  }
};

struct EndRoom {
  // bf16 [requests + rows][hidden]: the row each request kept, then the chunk's
  void *hidden, *pair, *part, *in, *fp8, *y, *gates, *slab;
  EndRoom(Carve& c, const Dims& s, uint32_t rows) {
    const Mistral5Desc& d = s.d;
    const size_t R = whole_tiles(rows), D = s.draft_here() ? R : 0;
    hidden = c((s.requests + R) * d.hidden * kBf16);
    pair = c(D * 2 * d.hidden * kBf16);
    part = c(D * d.hidden * kF32);
    in = c(D * d.hidden * kBf16);
    fp8 = c(D * d.hidden * kBf16);
    y = c(D * TokenAttention::kProducts * kF32);
    gates = c(D * TokenAttention::kKeyProducts * kF32);
    slab = c(slab_bytes(s));
  }
};

size_t room_bytes(const Dims& s, uint32_t rows) {
  const auto of = [&]<class R>() {
    Carve c;
    R(c, s, rows);
    return c.used;
  };
  return std::max({of.template operator()<MixerRoom>(), of.template operator()<ExpertsRoom>(), of.template operator()<FeedRoom>(),
                   of.template operator()<EndRoom>()});
}

// The bytes of a chunk's tables at most, each on a multiple of 64: the parts of its runs, the groups of rows of the
// attention's turns, which are as wide as one request's step at least, and the drafting layer's words.
size_t tables_bytes(const Dims& s, uint32_t rows) {
  const size_t parts = parts_most(s), blocks = blocks_most(s, rows), turns = rows / mqb::blocks::kRunRows + 1;
  return parts * sizeof(RunWords) + blocks * sizeof(mqb::blocks::BlockWords) + parts * sizeof(mqb::blocks::BlockSpan) +
         (size_t(rows) / TokenAttention::kGroup + turns + parts) * 8 + size_t(rows) * (sizeof(RowWords) + 4) +
         2 * size_t(s.requests) * 8 + 64 * (2 * parts + turns + 4);
}

LaneSizes lane_sizes(const Dims& s) {
  const size_t R = whole_tiles(s.prompt_rows), H = s.d.hidden, L = s.d.experts.hidden, peers = s.at.cards > 1 ? 2 : 0;
  return {.ids = R * kU32, .words = R * sizeof(RowWords), .tables = tables_bytes(s, s.prompt_rows),
          .streams = R * s.d.streams * H * kBf16, .experts_in = R * H * kBf16, .update = R * H * kBf16,
          .update_peer = peers * R * H * kBf16, .latent = R * L * kBf16, .latent_peer = peers / 2 * R * L * kBf16};
}

void* offset(void* p, size_t bytes) { return p ? static_cast<std::byte*>(p) + bytes : nullptr; }

}  // namespace

Prompt::Prompt(Share& c, mqb::prefill::StateImages::Memory& images, mqb::experts::Experts* experts, l0::CmdList& list, void* best,
               void* best_host)
    : c_(c), experts_(experts), list_(list), best_(best), best_host_(best_host), units_(chunk_units(c.s.d)),
      state_(c.state_rows()), images_(c.ctx, state_images(c.state_bytes()), images),
      lanes_(mqb::prefill::lanes_of(kMistral5, c.s.at.cards)) {
  const auto card = [](std::string_view) { return l0::MemKind::Device; };
  for (Lane& l : lanes_) gs::allocate<l0::Mem>(c.ctx, l.b, lane_sizes(c.s), card);
  room_ = std::make_unique<l0::Mem>(c.ctx, l0::MemKind::Device, room_bytes(c.s, c.s.prompt_rows));
  if (const auto& tokens = kMistral5.prompt.delta_blocks) mqb::blocks::KernelSet::require(c.s.delta().blocks_binary(*tokens), "prompt.delta_blocks");
  taps_ = {c.ctx, taps_of(c.s)};
  last_rows_ = std::make_unique<l0::Mem>(c.ctx, l0::MemKind::Device, size_t(c.s.requests) * c.s.d.hidden * kBf16);
}

Prompt::~Prompt() = default;   // the card engine has waited for the prompt list

size_t Prompt::bytes(const Dims& s) {
  return mqb::prefill::lanes_of(kMistral5, s.at.cards) * gs::bytes(lane_sizes(s)) + room_bytes(s, s.prompt_rows) + size_t(s.requests) * s.d.hidden * kBf16 +
         mqb::speculation::TappedPrompts::bytes(taps_of(s));
}

mqb::prefill::Room Prompt::room_of(const Dims& s) {
  return {.rows = s.prompt_rows, .requests = s.requests, .image = true, .images = kImages};
}

mqb::speculation::TappedPrompts::Facts Prompt::taps_of(const Dims& s) {
  return {.rows = s.tap_rows(), .window = s.tap_window, .cut = s.cut, .room = room_of(s),
          .past = mqb::blocks::DenseProduct::kTile - 1};   // the drafter's products read whole tiles of rows
}

std::vector<mqb::experts::Lend::Region> Prompt::idle() const {
  std::vector<mqb::experts::Lend::Region> r{{.ptr = room_->ptr(), .bytes = room_->size(), .buffer = "the prompt units' scratch"}};
  for (const Lane& l : lanes_)
    for (const std::unique_ptr<l0::Mem>* m : {&l.b.streams, &l.b.experts_in, &l.b.update, &l.b.update_peer})
      if (*m) r.push_back({.ptr = (*m)->ptr(), .bytes = (*m)->size(), .buffer = "a prompt chunk's rows"});
  const uint32_t memories = mqb::speculation::TappedPrompts::memories(taps_of(c_.s));
  for (uint32_t i = 0; taps_ && i < memories; ++i)
    r.push_back({.ptr = taps_.memory(i), .bytes = taps_.bytes() / memories, .buffer = "a drafter's prompt rows"});
  return r;
}

void* Prompt::buffer(uint32_t lane, uint32_t buffer) const {
  const LaneBuffers& b = lanes_.at(lane).b;
  switch (buffer) {
    case kUpdate: return at(b.update);
    case kUpdatePeer: return at(b.update_peer);
    case kLatent: return at(b.latent);
    default: return at(b.latent_peer);
  }
}

// --- a call ----------------------------------------------------------------------------------------------------------

void Prompt::begin(const mqb::prefill::Plan& plan, std::span<const mqb::prefill::Run> runs) {
  plan_ = &plan;
  taps_.begin(plan);
  const Dims& s = c_.s;
  uint32_t total = 0;
  for (const mqb::prefill::Chunk& c : plan.chunks) total += c.rows;
  if (experts_) experts_->begin(plan, runs);

  RowWords* const words = words_.take<RowWords>(c_.ctx, total);
  std::vector<std::byte> tables;
  staged_.assign(plan.chunks.size(), {});
  uint32_t next = 0;
  for (size_t n = 0; n < plan.chunks.size(); ++n) {
    const mqb::prefill::Chunk& chunk = plan.chunks[n];
    Laid& g = staged_[n];
    g.words = size_t(next) * sizeof(RowWords);
    g.tables = tables.size();
    const auto put = [&]<class T>(const std::vector<T>& v) {
      tables.resize((tables.size() + 63) / 64 * 64);
      const size_t at = tables.size();
      tables.resize(at + v.size() * sizeof(T));
      if (!v.empty()) std::memcpy(tables.data() + at, v.data(), v.size() * sizeof(T));
      return at - g.tables;
    };
    tables.resize((tables.size() + 63) / 64 * 64);
    g.tables = tables.size();
    // each request's rows side by side, whatever parts they are cut into
    struct Of {
      uint32_t request, row0, pos, rows, parts;
    };
    std::vector<Of> of;
    std::vector<std::vector<RunWords>> waves;
    std::vector<std::vector<mqb::blocks::BlockSpan>> spans;
    std::vector<mqb::blocks::BlockWords> blocks;
    uint32_t run = UINT32_MAX, deepest = 0;
    for (const mqb::prefill::Part& p : chunk.parts) {
      if (p.run != run) of.push_back({p.request, p.row0, p.pos, 0, 0}), run = p.run;
      Of& o = of.back();
      o.rows += p.rows;
      if (waves.size() <= o.parts) waves.emplace_back(), spans.emplace_back();
      std::vector<RunWords>& wave = waves[o.parts];
      wave.push_back({p.row0, p.rows, p.request, 1});
      if (kMistral5.prompt.delta_blocks)
        spans[o.parts].push_back(mqb::blocks::run_blocks(blocks, wave.back(), uint32_t(wave.size() - 1), p.pos, *kMistral5.prompt.delta_blocks));
      ++o.parts;
      deepest = std::max(deepest, p.pos + p.rows);
    }
    std::vector<std::array<uint32_t, 2>> held, start, asked;
    for (const Of& o : of) {
      chain_words({words + next, chunk.rows}, o.row0, o.rows, o.request, o.pos, o.request * s.table_pages());
      asked.push_back({o.row0, o.rows});
      start.push_back({o.request, o.request});
      held.push_back({s.requests + o.row0 + o.rows - 1, o.request});
    }
    for (size_t w = 0; w < waves.size(); ++w)
      g.waves.push_back({.runs = put(waves[w]), .spans = put(spans[w]), .n = uint32_t(waves[w].size())});
    g.blocks = put(blocks), g.blocks_n = uint32_t(blocks.size());

    // the attention's turns: as many rows as there is room for their scores at this depth
    g.stride = score_stride(deepest, s.max_len);
    const auto& tops = kMistral5.prompt.choice_tops;
    g.tops_rows = c_.step.scores && tops && deepest >= tops->at(s.at.cards).positions && Dims::kLayer.by_tops(c_.kernels) ? tops->at(s.at.cards).rows : UINT32_MAX;
    const uint32_t turn = !c_.step.scores ? chunk.rows : TokenAttention::turn_rows(scores().bytes, g.stride, turn_most(s), chunk.rows >= g.tops_rows);
    for (const TokenAttention::Turn& t : TokenAttention::turns(asked, chunk.rows, turn))
      g.turns.push_back({put(t.groups), t.row0, t.rows, uint32_t(t.groups.size())});

    if (s.draft_here()) {
      std::vector<RowWords> behind(words + next, words + next + chunk.rows);
      std::vector<uint32_t> hidden(chunk.rows);
      for (uint32_t m = 0; m < chunk.rows; ++m) {
        hidden[m] = behind[m].parent == RowWords::kNone ? behind[m].request : s.requests + behind[m].parent;
        behind[m].pos = behind[m].pos == 0 ? RowWords::kNone : behind[m].pos - 1;
      }
      g.behind = put(behind);
      g.hidden = put(hidden);
      g.start = put(start);
      g.start_n = uint32_t(start.size());
      g.held = put(held);
      g.held_n = uint32_t(held.size());
    }
    g.table_bytes = tables.size() - g.tables;
    if (g.table_bytes > lanes_[0].b.tables->size()) throw std::logic_error("mistral5: a prompt chunk's tables are larger than a lane's");
    next += chunk.rows;
  }
  images_.begin(plan);
  std::byte* const to = tables_.take<std::byte>(c_.ctx, tables.size());
  std::ranges::copy(tables, to);
}

void Prompt::end(const mqb::prefill::Plan&, std::span<const uint32_t> rows) {
  if (experts_) experts_->end(rows);
  images_.end();
  for (Lane& l : lanes_) l.ahead.reset();
  plan_ = nullptr;
}

void Prompt::dropped() {
  images_.dropped();
  for (Lane& l : lanes_) l.ahead.reset();
  if (experts_) experts_->dropped();
  plan_ = nullptr;
}

TokenAttention::Memory Prompt::scores() const {
  Carve room;
  const size_t used = MixerRoom(room, c_.s, c_.s.prompt_rows).sparse_end;
  return TokenAttention::larger({room_->as<std::byte>() + used, room_->size() - used}, {at(c_.step.scores), c_.step.scores->size()});
}

// The units' room is free behind each of them.
Prompt::Staged Prompt::staged(const mqb::prefill::Chunk& chunk, const mqb::prefill::Part& part) const {
  return taps_.staged(chunk, part, room_->ptr(), room_->size());
}

// --- a unit's launches -----------------------------------------------------------------------------------------------

struct Prompt::Walk {
  Prompt& p;
  const mqb::prefill::Chunk& chunk;
  const Laid& staged;
  Lane& lane;
  At& cross;
  const uint32_t u;
  Share& c = p.c_;
  const Dims& s = c.s;
  const Mistral5Desc& d = s.d;
  l0::CmdList& list = p.list_;
  const uint32_t rows = chunk.rows;
  mqb::blocks::Launch launch{list};
  Streams streams = s.streams();
  Carve room{p.room_->as<std::byte>()};

  const ChunkUnit& unit() const { return p.units_[u]; }
  const Block& block() const { return d.blocks[unit().block]; }
  const BlockWeights& w() const { return c.w.blocks[unit().block]; }
  const void* table(size_t at_bytes) const { return at(lane.b.tables, at_bytes); }
  const void* words(uint32_t row0 = 0) const { return at(lane.b.words, row0 * sizeof(RowWords)); }

  PromptLinear unpacked(const Slot& m, void* slab, Sums out = Sums::F32, uint32_t pitch = 0) const {
    return {.w = matrix(m), .product = {.out = out, .in_pitch = pitch}, .direct_most = mqb::prefill::direct_rows(kMistral5, s.at.cards), .slab = slab};
  }
  auto unpack(const Matrix& m) const {
    return [this, packed = RowsLinear{m}](void* to, uint32_t n0, uint32_t n) { packed.unpack(c.kernels, launch, to, n0, n); };
  }
  // A product over the chunk's rows. A matrix that is no whole tiles of columns is read as it lies, one in int4 by a short
  // chunk too (the settings' prompt.direct_rows), any other unpacked.
  void linear(const Slot& m, const void* x, void* y, void* slab, Sums out = Sums::F32, uint32_t pitch = 0) const {
    const RowsLinear packed{matrix(m)};
    if (m.N % DenseProduct::kTile != 0) return packed.record(c.kernels, launch, rows, x, y, pitch);
    unpacked(m, slab, out, pitch).record(c.kernels, launch, unpack(packed.w), rows, whole_tiles(rows), x, y, m.N);
  }

  // --- between the cards ---
  // Which card has a part of the update of unit `n`: every one, but of a sparse attention the one that holds it.
  bool sends(uint32_t n, uint32_t card) const {
    const ChunkUnit& x = p.units_[n];
    if (x.kind != ChunkUnit::Kind::Mixer || d.blocks[x.block].mixer != Mixer::Sparse) return true;
    return Fiber::layer_card(d.blocks[x.block].mixer_at, s.at.cards) == card;
  }
  Fiber::Crossing crossing(uint32_t n) const {
    const ChunkUnit& x = p.units_[n];
    const bool latent = x.kind == ChunkUnit::Kind::Experts;
    std::vector<Fiber::Copy> all = chunk.split.to_others({0, rows});
    std::erase_if(all, [&](const Fiber::Copy& e) { return !sends(n, e.from); });
    // Two landings in turn: a card sends into one again only behind the arrival of the update between, which the other card
    // sent when it had read this one.
    const size_t row = size_t(latent ? d.experts.hidden : d.hidden) * kBf16;
    const size_t landing = latent ? 0 : size_t(x.update % 2) * whole_tiles(s.prompt_rows) * row;
    return {n, 0, std::move(all), {{latent ? kLatent : kUpdate, latent ? kLatentPeer : kUpdatePeer, 0, landing, row}}, Fiber::Dst::Free};
  }
  // The update that unit `n` computed, for the launch that writes it.
  Streams::Write write(uint32_t n) {
    cross.arrive(crossing(n));
    const ChunkUnit& x = p.units_[n];
    const BlockWeights& of = c.w.blocks[x.block];
    const Mix::Row gain = x.kind == ChunkUnit::Kind::Mixer ? Mix::GainMixer : Mix::GainFeed;
    const auto* const mix = static_cast<const float*>(of.mix.ptr());
    Streams::Write a{.gain = mix + size_t(gain) * 4, .keep = mix + (size_t(gain) + 1) * 4};
    if (sends(n, s.at.rank)) a.own = at(lane.b.update);
    if (s.at.cards > 1 && sends(n, Fiber::other(s.at.rank, s.at.cards)))
      a.peer = at(lane.b.update_peer, size_t(x.update % 2) * whole_tiles(s.prompt_rows) * d.hidden * kBf16);
    if (!a.own) std::swap(a.own, a.peer);
    return a;
  }
  Streams::Read read(Mix::Row mix, size_t norm, void* raw, void* fp8) const {
    return {.mix = static_cast<const float*>(w().mix.ptr()) + size_t(mix) * 4,
            .norm = static_cast<const std::byte*>(w().norms.ptr()) + norm, .raw = raw, .fp8 = fp8};
  }

  // --- the snapshot points ---
  // Tensor `t` of the state (Share::state_rows) into the images of the points that end the chunk's parts of wave `wave`.
  void keep(uint32_t t, uint32_t wave) const {
    size_t to = 0;
    std::vector<mqb::mnemosyne::CopyPiece> none;
    for (uint32_t i = 0; i < t; ++i) to = c.state_piece(p.state_[i], 0, to, none);
    const uint32_t part0 = uint32_t(chunk.parts.data() - p.plan_->parts.data());
    for (const mqb::prefill::StateImages::Point& x : p.images_.points(chunk)) {
      uint32_t of = 0;   // the part's number among its run's in the chunk
      for (uint32_t i = x.part; i > part0 && p.plan_->parts[i - 1].run == p.plan_->parts[x.part].run; --i) ++of;
      if (of != wave) continue;
      std::vector<mqb::mnemosyne::CopyPiece> pieces;
      c.state_piece(p.state_[t], x.request, to, pieces);
      for (const mqb::mnemosyne::CopyPiece& e : pieces) list.copy(p.images_.at(x) + e.at, e.dev, e.row_bytes);
    }
  }

  // The rows a drafter reads of `from`, bf16 [rows][hidden]: what the mixer of block `l` reads, or the final norm's.
  void tap(uint32_t l, const void* from) const {
    const uint32_t slot = s.tap_slot(l);
    if (slot == UINT32_MAX) return;
    const size_t row = size_t(d.hidden) * kBf16;
    for (const mqb::prefill::Part& part : chunk.parts)
      if (uint8_t* const to = p.taps_.at(chunk, part))
        record_tap(c, part.rows - part.tap0, static_cast<const std::byte*>(from) + (part.row0 + part.tap0) * row,
                   to + s.tap_rows().at(0, slot), list);
  }

  // --- the units ---
  void open() {
    list.copy(at(lane.b.ids), chunk.ids, size_t(rows) * kU32);
    list.copy(at(lane.b.words), p.words_.as<std::byte>() + staged.words, size_t(rows) * sizeof(RowWords));
    if (staged.table_bytes) list.copy(at(lane.b.tables), p.tables_.as<std::byte>() + staged.tables, staged.table_bytes);
    lane.ahead.reset();
    const std::optional<mqb::experts::View> reads = p.experts_ ? p.experts_->reads(chunk) : std::nullopt;
    if (!reads) return;
    lane.ahead.emplace(*reads, 0, d.expert_blocks(), d.experts.count,
                       [&l = lane](const std::function<void(ze_command_list_handle_t)>& f) {
                         l.at->beside([&](void* to) { f(static_cast<ze_command_list_handle_t>(to)); });
                       });
    lane.ahead->begin();
  }

  void mixer() {
    const MixerRoom r(room, s, s.prompt_rows);
    const NormsAt n = NormsAt::of(d);
    const Block& b = block();
    const bool moe = b.feed == Feed::Experts, here = s.sparse_here(b);
    Streams::Start start{};
    if (u == 0) {
      start = {c.embed, at(lane.b.ids)};
      if (!chunk.files.empty()) {
        streams.plain(c.kernels, launch, rows, {.start = start, .sum = at(lane.b.update)});
        mqb::prefill::files_over(list, chunk, at(lane.b.update), size_t(d.hidden) * kBf16);
        start = {at(lane.b.update), nullptr};
      }
    }
    streams.step(c.kernels, launch, rows, at(lane.b.streams), start, u == 0 ? Streams::Write{} : write(u - 1),
                 read(Mix::ReadMixer, n.mixer, r.in, here ? r.fp8 : nullptr),
                 moe ? read(Mix::ReadExperts, n.experts, at(lane.b.experts_in), nullptr) : Streams::Read{});
    tap(unit().block, r.in);
    if (lane.ahead) lane.ahead->feed();
    if (b.mixer == Mixer::Delta) delta(r, b.mixer_at);
    else if (here) sparse(r, b.mixer_at);
    cross.send(crossing(u));
  }
  void delta(const MixerRoom& r, uint32_t delta_at) {
    const DeltaProduct g = s.delta();
    const auto memory = c.delta_memory(delta_at);
    const DeltaProduct::Rows kept{r.raw, r.mixed, r.decay};
    const void* const small = w().delta_small.ptr();
    const auto turned = [&](const Slot& m, const void* x) { return HadamardRows::record(c.kernels, launch, rows, matrix(m), x, r.turned); };
    const void* const x = turned(w().delta_in, r.in);   // the gates read the same rows
    linear(w().delta_in, x, r.y, r.slab);
    linear(w().delta_gates, x, r.gates, r.slab);
    g.rows(c.kernels, launch, rows, words(), r.y, r.gates, small, memory, kept);
    const DeltaProduct::Blocks blocks{kMistral5.prompt.delta_blocks.value_or(0), staged.blocks_n, table(staged.blocks), r.made};
    if (blocks.n != 0) g.prepare(c.kernels, launch, blocks, kept);
    for (uint32_t i = 0; i < staged.waves.size(); ++i) {
      const Laid::Wave& wave = staged.waves[i];
      if (blocks.n != 0) g.walk_blocks(c.kernels, launch, wave.n, table(wave.runs), table(wave.spans), blocks, memory, kept, r.walked);
      else g.walk(c.kernels, launch, wave.n, words(), table(wave.runs), nullptr, memory, kept, r.walked);
      g.keep(c.kernels, launch, wave.n, words(), table(wave.runs), nullptr, memory, kept);
      keep(2 * delta_at, i);
      keep(2 * delta_at + 1, i);
    }
    g.gate(c.kernels, launch, rows, r.walked, r.y, small, r.out);
    linear(w().delta_out, turned(w().delta_out, r.out), at(lane.b.update), r.slab, Sums::Bf16);
  }
  void sparse(const MixerRoom& r, uint32_t sparse_at) {
    const TokenAttention& a = Dims::kLayer;
    const TokenAttention::Cache cache = c.pool[sparse_at].cache();
    const auto* const small = static_cast<const std::byte*>(w().index_small.ptr());
    linear(w().sparse_in, r.fp8, r.y, r.slab);
    linear(w().index_kw, r.in, r.gates, r.slab);
    streams.index_norm(c.kernels, launch, rows, r.in, small, r.index_in);
    linear(w().index_q, r.index_in, r.index_y, r.slab);
    a.store(c.kernels, launch, rows, words(), c.pages->ptr(), r.y, r.gates, r.index_y, small + IndexSmall::of(d).k_weight, cache,
            {r.q, r.index_q, r.index_w});
    const size_t index = size_t(d.index.heads) * d.index.dim * kBf16, row = size_t(d.q_n()) * kBf16;
    TokenAttention::Room to{p.scores().ptr, r.hist, r.counts, r.lists};
    for (const Laid::Turn& t : staged.turns) {
      to.tops = t.rows >= staged.tops_rows ? TokenAttention::tops(to.scores, t.rows, staged.stride) : nullptr;
      const TokenAttention::Asked asked{offset(r.q, t.row0 * row), offset(r.index_q, t.row0 * index), offset(r.index_w, size_t(t.row0) * d.index.heads * kF32)};
      a.choose(c.kernels, launch, t.rows, words(t.row0), c.pages->ptr(), table(t.groups), t.n, asked, cache, to, staged.stride);
      a.read(c.kernels, launch, t.rows, words(t.row0), c.pages->ptr(), asked.q, r.lists, cache, offset(r.out, t.row0 * row));
    }
    linear(w().sparse_out, r.out, at(lane.b.update), r.slab, Sums::Bf16);
  }

  void experts() {
    const ExpertsRoom r(room, s, s.prompt_rows);
    const ExpertWidths widths = s.experts();
    const LatentExperts form;
    ListRecorder to(list, c.kernels);
    linear(w().router, at(lane.b.experts_in), r.router, r.slab);
    LatentExperts::enter(to, widths, rows, r.router, r.in);
    const ExpertRouter router = LatentExperts::router(widths, rows, r.router, w().bias.ptr(), false);
    to.run(router.bind, args(router.logits, router.bias, r.routes));
    ExpertChunk e;
    e.rows = rows;
    if (const auto& laid = kMistral5.prompt.laid_rows) e.laid_from = laid->at(s.at.cards).rows;
    e.widths = widths;
    e.weights = {.table = w().expert_row, .format = &form};
    e.shape = expert_shape(s);
    e.sort = {.binary = "experts_prompt_sort_E" + std::to_string(widths.experts) + "_T" + std::to_string(widths.chosen),
              .lanes = std::min(widths.experts, 256u)};
    e.table = r.table;
    e.listed = e.items();
    e.in = r.in;
    e.routes = r.routes;
    e.inner = r.inner;
    e.out = r.out;
    e.ahead = lane.ahead ? &*lane.ahead : nullptr;
    e.layer = block().feed_at;
    ExpertLayer::chunk(e, to);
    LatentExperts::sum(to, e, at(lane.b.latent));
    cross.send(crossing(u));
  }

  void feed() {
    const FeedRoom r(room, s, s.prompt_rows);
    const NormsAt n = NormsAt::of(d);
    const bool moe = block().feed == Feed::Experts;
    streams.step(c.kernels, launch, rows, at(lane.b.streams), {}, write(moe ? u - 2 : u - 1), read(Mix::ReadFeed, n.feed, nullptr, r.in), {});
    const Slot &up = moe ? w().shared_up : w().dense_up, &down = moe ? w().shared_down : w().dense_down;
    streams.product(c.kernels, launch, unpack(matrix(up)), unpacked(up, r.slab), DenseProduct::End::SquaredRelu,
                    kMistral5.prompt.activation_in_product.at(s.at.cards), false, rows, whole_tiles(rows), r.in, r.inner, r.inner_in);
    linear(down, r.inner_in, moe ? r.part : at(lane.b.update), r.slab, moe ? Sums::F32 : Sums::Bf16);
    if (moe) {
      ListRecorder to(list, c.kernels);
      cross.arrive(crossing(u - 1));
      LatentExperts::norm(to, s.experts(), rows, at(lane.b.latent), at(lane.b.latent_peer), static_cast<const std::byte*>(w().norms.ptr()) + n.latent, r.latent);
      streams.product(c.kernels, launch, unpack(matrix(w().latent_up)), unpacked(w().latent_up, r.slab, Sums::F32, d.experts.hidden),
                      DenseProduct::End::Added, kMistral5.prompt.sum_in_product->at(s.at.cards), false, rows, whole_tiles(rows),
                      offset(r.latent, s.at.first(d.experts.hidden) * kBf16), r.more, at(lane.b.update), r.part);
    }
    cross.send(crossing(u));
  }

  void finish() {
    const EndRoom r(room, s, s.prompt_rows);
    const size_t row = size_t(d.hidden) * kBf16;
    const auto* const last = static_cast<const float*>(c.w.norm.ptr());
    void* const hidden = offset(r.hidden, s.requests * row);
    streams.step(c.kernels, launch, rows, at(lane.b.streams), {}, write(u - 1), {.mix = last + d.hidden, .norm = last, .raw = hidden}, {});
    for (const mqb::prefill::Part& part : chunk.parts)
      if (part.last) list.copy(p.last_rows_->as<std::byte>() + part.request * row, offset(hidden, size_t(part.row0 + part.rows - 1) * row), row);
    tap(unit().block, hidden);
    if (!s.draft_here()) return;
    // the drafting layer's K and V of the positions in front of the rows'
    const DraftWeights& w = *c.w.draft;
    const auto* const norms = static_cast<const float*>(w.norms.ptr());
    const NormsAt n = NormsAt::of(d);
    const uint32_t pitch = 2 * d.hidden;
    streams.copy(c.kernels, launch, staged.start_n, at(c.state.hidden), r.hidden, table(staged.start));
    Streams::Start embed{c.embed, at(lane.b.ids)};
    if (!chunk.files.empty()) {
      streams.plain(c.kernels, launch, rows, {.start = embed, .sum = r.in});
      mqb::prefill::files_over(list, chunk, r.in, row);
      embed = {r.in, nullptr};
    }
    streams.plain(c.kernels, launch, rows, {.start = embed, .a = {.norm = norms, .fp8 = r.pair}, .pitch = pitch});
    streams.plain(c.kernels, launch, rows,
                  {.start = {r.hidden, table(staged.hidden)}, .a = {.norm = norms + d.hidden, .fp8 = offset(r.pair, row)}, .pitch = pitch});
    linear(w.fuse, r.pair, r.part, r.slab);
    streams.plain(c.kernels, launch, rows,
                  {.part = r.part, .a = {.norm = static_cast<const std::byte*>(w.block.norms.ptr()) + n.mixer, .raw = r.in, .fp8 = r.fp8}});
    linear(w.block.sparse_in, r.fp8, r.y, r.slab);
    linear(w.block.index_kw, r.in, r.gates, r.slab);
    Dims::kDraftLayer.store(c.kernels, launch, rows, table(staged.behind), c.pages->ptr(), r.y, r.gates, nullptr,
                            static_cast<const std::byte*>(w.block.index_small.ptr()) + IndexSmall::of(d).k_weight, c.pool.back().cache(), {});
    // a request's hidden row at each of its points, then at its last row
    size_t to = 0;
    std::vector<mqb::mnemosyne::CopyPiece> none;
    for (size_t t = 0; t + 1 < p.state_.size(); ++t) to = c.state_piece(p.state_[t], 0, to, none);
    for (const mqb::prefill::StateImages::Point& x : p.images_.points(chunk)) {
      const mqb::prefill::Part& part = p.plan_->parts[x.part];
      list.copy(p.images_.at(x) + to, offset(hidden, size_t(part.row0 + part.rows - 1) * row), row);
    }
    streams.copy(c.kernels, launch, staged.held_n, r.hidden, at(c.state.hidden), table(staged.held));
  }
};

std::vector<mqb::prefill::Unit> Prompt::units(const mqb::prefill::Chunk& chunk) const {
  uint64_t seen = 0;
  for (const mqb::prefill::Part& p : chunk.parts) seen += p.rows * (uint64_t(p.pos) + p.rows / 2);
  return unit_facts(c_.s.d, units_, {.rows = chunk.rows, .cards = c_.s.at.cards, .cache = Dims::kLayer.touched(chunk.rows, seen)});
}
uint32_t Prompt::copies_ahead(const mqb::prefill::Plan& plan, uint32_t walk) const { return experts_ ? experts_->copies_ahead(plan, walk) : 0; }

bool Prompt::unit(const mqb::prefill::Chunk& chunk, uint32_t unit, At& at) {
  Lane& lane = lane_of(chunk);
  lane.at = &at;
  Walk t{.p = *this, .chunk = chunk, .staged = staged_.at(index(chunk)), .lane = lane, .cross = at, .u = unit};
  if (unit == 0) t.open();
  switch (units_.at(unit).kind) {
    case ChunkUnit::Kind::Mixer: t.mixer(); break;
    case ChunkUnit::Kind::Experts: t.experts(); break;
    case ChunkUnit::Kind::Feed: t.feed(); break;
    case ChunkUnit::Kind::End: t.finish(); break;
  }
  lane.at = nullptr;
  return unit + 1 < units_.size();
}

void Prompt::head(uint32_t request) {
  const Dims& s = c_.s;
  const mqb::blocks::Launch launch{list_};
  RowsLinear{matrix(c_.w.head)}.record(c_.kernels, launch, 1, last_rows_->as<std::byte>() + size_t(request) * s.d.hidden * kBf16, at(c_.step.logits));
  const std::string v = "head_rows_best_V" + std::to_string(s.vocab());
  run(c_.kernels, launch, {v, "head_rows_best_parts", 256, s.vocab() / 1024, 1}, at(c_.step.logits), at(c_.step.best_parts), 0u);
  run(c_.kernels, launch, {v, "head_rows_best_rows", 256, 1, 1}, at(c_.step.best_parts), best_, s.at.rank * s.vocab());
  list_.copy(best_host_, best_, 16);
}

}  // namespace model::mistral5
