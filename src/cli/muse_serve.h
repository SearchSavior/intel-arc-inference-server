#pragma once
// Muse Glimmer 1.5 behind b70-serve - runtime::muse::MuseEngine as a server::EngineIface.
// Pure header (no Level Zero types named) so host tests and b70-serve share the same adapter.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli/round_times.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "model/muse15.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/muse/muse_sizes.h"
#include "runtime/prefill_chunks.h"
#include "server/adaptive_k.h"
#include "server/batch_engine.h"
#include "server/deps.h"
#include "server/muse_dflash2_calib_seed.h"
#include "server/spec_accept.h"
#include "server/step_k.h"

namespace cli::muse {

inline constexpr uint64_t kMuse15StoreKey = 0x4D555345'31350000ull;
inline constexpr const char* kDflashRepo = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant";

inline bool is_muse15(const std::string& path) {
  try {
    const auto dir = loader::resolve_snapshot(path);
    return model::is_muse15_model_type(loader::model_type_of(loader::read_json(dir + "config.json")));
  } catch (const std::exception&) {
    return false;
  }
}

template <class Engine>
struct MuseEngineAdapterT : server::EngineIface {
  static constexpr uint32_t kMaxK = 15;   // 16-row DFlash 2 block: 1 anchor + up to 15 drafts
  static constexpr uint32_t kLookupWindow = runtime::muse::kDflashRing;   // 2048-token DFlash ring

  MuseEngineAdapterT(Engine& engine, uint32_t vocab, uint32_t spec_k = 0)
      : eng(engine), vocab_(vocab), host_logits_(vocab), k_(spec_k) {
    if (k_ > kMaxK)
      throw std::runtime_error("--spec-max " + std::to_string(k_) + ": Muse Glimmer 1.5's DFlash 2 drafter verifies 1..15");
    if (k_ > 0 && !eng.drafter())
      throw std::runtime_error("Muse Glimmer 1.5 DFlash 2 drafter is not loaded");
    if (k_ > 0) spec_logits_.reserve(size_t(kMaxK + 1) * vocab_);
  }

  void set_live_costs(server::LiveCost* live) { live_ = live; }
  void set_draft_stop(bool on) {
    stop_ = on;
    calib_ = server::DraftCalib{server::kMuseDflash2CalibSeed, 30.0};
  }
  void set_lookup(bool on) { lookup_ = on; }

  void reset() override {
    pending_ = false;
    eng.reset();
    fresh_ = false;
    head_host_ = false;
    key_set_ = false;
  }

  void set_media(std::shared_ptr<const runtime::PromptMedia> m) override { eng.set_media(std::move(m)); }

  void prefill(const std::vector<uint32_t>& ids) override {
    report();
    flush_commit();
    key_set_ = false;
    next_ = eng.prefill(ids);
    fresh_ = true;
    head_host_ = false;
    gen_start_ = std::chrono::steady_clock::now();
  }

  std::optional<uint32_t> pending_id(const server::Sampling& sampling) override {
    if (pending_) return std::nullopt;
    settle_first(sampling);
    return next_;
  }

  uint32_t step(const server::Sampling& sampling) override {
    flush_commit();
    settle_first(sampling);
    const uint32_t id = next_;
    const uint32_t at = eng.position();
    if (at < eng.max_len()) {
      next_ = eng.step(id, at);
      if (!sampling.greedy) {
        eng.read_logits(host_logits_);
        next_ = draw(sampling, host_logits_.data(), at, {&id, 1});
      }
    }
    ++gen_tokens_;
    return id;
  }

  void ingest(const std::vector<uint32_t>& ids) override {
    flush_commit();
    key_set_ = false;
    for (size_t i = 0; i < ids.size(); ++i) {
      next_ = eng.step(ids[i], eng.position());
      if (i + 1 == ids.size()) eng.read_logits(host_logits_);
    }
    fresh_ = true;
    head_host_ = true;
  }

  uint32_t max_len() override { return eng.max_len(); }
  uint32_t pos() override { return pending_ ? pending_pos_ + pending_j_ + 1 : eng.position(); }

  // --- DFlash 2 speculative decoding ---
  uint32_t mtp_k() override { return k_; }
  // With the draft stop every drafting round proposes the deepest block (step_many), so the drafts verified may
  // exceed the K asked.
  uint32_t drafted(uint32_t k) override { return stop_ ? verified_ : std::min(k, verified_); }
  bool drafts_deepest() override { return k_ > 0 && stop_; }
  uint32_t dflash_window() override { return lookup_ && k_ > 0 ? kLookupWindow : 0; }
  uint64_t drafter_key() override { return eng.drafter_key(); }

  std::vector<uint32_t> step_drafts_or_many(const server::Sampling& sampling, uint32_t k_draft,
                                            const Proposer& propose) override {
    flush_commit();
    settle_first(sampling);
    std::vector<uint32_t> d = propose(next_);
    if (d.empty()) return step_many(sampling, k_draft);
    verified_ = 0;
    const uint32_t n = eng.position();
    const uint32_t left = eng.max_len() > n ? eng.max_len() - n : 0;
    const uint32_t room = left > 1 ? std::min(kMaxK, left - 1) : 0;
    if (d.size() > room) d.resize(room);
    if (d.empty()) return {step(sampling)};
    ++lookup_iters_;
    rt_.begin();
    rt_.drafted();
    return verify_run(sampling, n, std::move(d), /*from_dflash=*/false);
  }

  std::vector<uint32_t> step_many(const server::Sampling& sampling, uint32_t k_req) override {
    flush_commit();
    settle_first(sampling);
    const uint32_t n = eng.position();
    const uint32_t left = eng.max_len() > n ? eng.max_len() - n : 0;
    const uint32_t room = left > 1 ? std::min(kMaxK, left - 1) : 0;
    // The draft stop cuts the block where the drafter is unsure: any K the policy asks drafts the deepest block.
    if (stop_ && k_req > 0) k_req = k_;
    uint32_t k = std::min({k_req, k_, room});
    verified_ = k;
    if (k == 0) {
      ++iters_at_k_[0];
      return {step(sampling)};
    }
    float T = 0.f;
    uint64_t seed = 0;
    if (!sampling.greedy) {
      seed_key(sampling);
      T = server::dflash_temperature(sampling);
      seed = key_;
    }
    rt_.begin();
    const runtime::dflash::DFlashDraftOut& o = eng.propose(next_, k, T, seed);
    float p[kMaxK];
    if (stop_ && live_) {
      const float pt = T > 0.f ? T : 1.f;
      for (uint32_t j = 0; j < k; ++j)
        p[j] = float(server::dflash_q(o.cand_row(j), o.scores_row(j), runtime::dflash::DFlashDraftOut::kTopK, pt)
                         .prob(o.id(j)));
      k = verified_ = server::dflash_stop(calib_, live_->at(n), p, k);
    }
    rt_.drafted();
    std::vector<uint32_t> drafts(k);
    for (uint32_t j = 0; j < k; ++j) drafts[j] = o.id(j);
    std::vector<uint32_t> out = verify_run(sampling, n, std::move(drafts), /*from_dflash=*/true);
    if (stop_ && live_) {
      const uint32_t kept = uint32_t(out.size() - 1);
      for (uint32_t j = 0; j < k && j <= kept; ++j) calib_.observe(j, p[j], j < kept);
    }
    return out;
  }

  void truncate_to(uint32_t p) override {
    if (!pending_) {
      if (p == eng.position()) return;
      throw std::logic_error("MuseEngineAdapter::truncate_to: no speculative run to shorten");
    }
    if (p < pending_pos_ + 1 || p > pending_pos_ + pending_j_ + 1)
      throw std::logic_error("MuseEngineAdapter::truncate_to: pos " + std::to_string(p) + " is outside the last run");
    const uint32_t m = p - pending_pos_ - 1;
    gen_tokens_ -= pending_j_ - m;
    pending_ = false;
    eng.commit_spec(m + 1);
    next_ = m < pending_j_ ? pending_drafts_[m] : pending_next_;
  }

  void flush_commit() {
    if (!pending_) return;
    pending_ = false;
    eng.commit_spec(pending_j_ + 1);
    next_ = pending_next_;
  }

  // --- prefix cache snapshots ---
  uint32_t block() override { return Engine::kBlock; }
  uint32_t restore_grid() override { return eng.restore_grid_on() ? runtime::kRestoreGrid : 1; }
  size_t state_bytes() override { return eng.state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return eng.kv_bytes(n); }
  uint64_t kv_form() override {
    return kMuse15StoreKey | (eng.pf_w4a8() ? 1ull : 0ull) | (eng.is_tp() ? 2ull : 0ull);
  }
  void save_state(void* host) override {
    flush_commit();
    eng.save_state(host);
  }
  void load_state(const void* host, uint32_t p) override {
    pending_ = false;
    eng.load_state(host, p);
    fresh_ = false;
    head_host_ = false;
  }
  void save_kv(uint32_t b, uint32_t e, void* host) override {
    flush_commit();
    eng.save_kv(b, e, host);
  }
  void load_kv(uint32_t b, uint32_t e, const void* host) override { eng.load_kv(b, e, host); }
  void set_block_hook(BlockHook hook) override { eng.set_block_hook(std::move(hook)); }
  size_t head_bytes() override { return size_t(vocab_) * sizeof(float) + sizeof(uint32_t); }
  void save_head(void* host) override {
    auto* h = static_cast<std::byte*>(host);
    eng.read_logits({reinterpret_cast<float*>(h), vocab_});
    const uint32_t id = eng.head_id();
    std::memcpy(h + size_t(vocab_) * sizeof(float), &id, sizeof(id));
  }
  void load_head(const void* host) override {
    report();
    key_set_ = false;
    const auto* h = static_cast<const std::byte*>(host);
    std::memcpy(host_logits_.data(), h, size_t(vocab_) * sizeof(float));
    std::memcpy(&next_, h + size_t(vocab_) * sizeof(float), sizeof(next_));
    fresh_ = true;
    head_host_ = true;
    gen_start_ = std::chrono::steady_clock::now();
  }

  void report() {
    if (iters_ > 0 || lookup_iters_ > 0) {
      std::print(stderr, "dflash: K <= {:d}, {:d} iterations, {:d}/{:d} drafts accepted ({:.3f}), {:.3f} ids/verify",
                 k_, (unsigned long long)iters_, (unsigned long long)accepted_, (unsigned long long)drafted_,
                 drafted_ ? double(accepted_) / double(drafted_) : 0.0,
                 iters_ ? 1.0 + double(accepted_) / double(iters_) : 0.0);
      if (lookup_iters_ > 0) std::print(stderr, ", {:d} lookup rounds", (unsigned long long)lookup_iters_);
      rt_.print();
      std::print(stderr, "\n");
    }
    rt_ = {};
    iters_ = accepted_ = drafted_ = lookup_iters_ = 0;
    for (auto& c : iters_at_k_) c = 0;
    if (gen_tokens_ == 0) return;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gen_start_).count();
    std::print(stderr, "gen: {:d} tokens, {:.3f} ms, {:.4f} ms/token ({:.2f} t/s)\n", gen_tokens_, ms,
               ms / gen_tokens_, ms > 0.0 ? double(gen_tokens_) * 1000.0 / ms : 0.0);
    std::fflush(stderr);
    gen_tokens_ = 0;
  }

  void set_pending_next(uint32_t id) {
    next_ = id;
    fresh_ = false;
    head_host_ = false;
  }
  uint32_t next_token() const { return next_; }
  void note_gen(uint32_t n) { gen_tokens_ += n; }
  void note_spec(uint32_t k, uint32_t accepted, uint32_t emitted) {
    if (k > 0) {
      ++iters_;
      ++iters_at_k_[k];
      drafted_ += k;
      accepted_ += accepted;
    }
    gen_tokens_ += emitted;
  }
  void prepare_key(const server::Sampling& sampling) { seed_key(sampling); }
  uint64_t request_key() const { return key_; }
  server::Noise noise_at(uint32_t pos) const { return noise(pos); }
  uint32_t draw_row(const server::Sampling& sampling, const float* row, uint32_t at,
                    std::span<const uint32_t> tail = {}) {
    return draw(sampling, row, at, tail);
  }
  bool has_pending() const { return pending_; }

  Engine& eng;

 private:
  std::vector<uint32_t> verify_run(const server::Sampling& sampling, uint32_t n, std::vector<uint32_t> drafts,
                                   bool from_dflash) {
    const uint32_t x = next_;
    const uint32_t k = uint32_t(drafts.size());
    std::vector<uint32_t> rows;
    rows.reserve(size_t(k) + 1);
    rows.push_back(x);
    rows.insert(rows.end(), drafts.begin(), drafts.end());
    server::AcceptResult a{};
    if (sampling.greedy) {
      const std::vector<uint32_t> pred = eng.verify_spec_greedy(rows);
      rt_.verified(k + 1);
      a = server::accept_greedy(pred.data(), drafts.data(), k);
    } else {
      eng.verify_spec(rows, spec_logits_);
      rt_.verified(k + 1);
      seed_key(sampling);
      a = server::accept_sampled(spec_logits_.data(), drafts.data(), k, vocab_, vocab_, sampling, noise(n), rows);
    }
    rt_.checked();
    pending_ = true;
    pending_pos_ = n;
    pending_j_ = a.accepted;
    pending_next_ = a.next_token;
    pending_drafts_ = std::move(drafts);
    if (from_dflash) {
      ++iters_;
      ++iters_at_k_[k];
      drafted_ += k;
      accepted_ += a.accepted;
    }
    std::vector<uint32_t> out;
    out.reserve(size_t(a.accepted) + 1);
    out.push_back(x);
    out.insert(out.end(), pending_drafts_.begin(), pending_drafts_.begin() + a.accepted);
    gen_tokens_ += uint32_t(out.size());
    return out;
  }

  void seed_key(const server::Sampling& sampling) {
    if (!key_set_) {
      key_ = server::noise_key(sampling);
      key_set_ = true;
    }
  }

  server::Noise noise(uint32_t pos) const { return {key_, pos}; }

  uint32_t draw(const server::Sampling& sampling, const float* row, uint32_t at,
                std::span<const uint32_t> tail = {}) {
    seed_key(sampling);
    return server::draw(server::filter_probs(row, vocab_, sampling, tail), noise(at));
  }

  void settle_first(const server::Sampling& sampling) {
    if (!fresh_) return;
    fresh_ = false;
    if (sampling.greedy) return;
    if (!head_host_) eng.read_logits(host_logits_);
    head_host_ = false;
    const uint32_t at = eng.position() ? eng.position() - 1 : 0;
    next_ = draw(sampling, host_logits_.data(), at);
  }

  uint32_t vocab_;
  std::vector<float> host_logits_, spec_logits_;
  uint64_t key_ = 0;
  bool key_set_ = false;
  uint32_t next_ = 0;
  bool fresh_ = false;
  bool head_host_ = false;
  uint32_t k_ = 0;
  uint32_t verified_ = 0;
  server::LiveCost* live_ = nullptr;
  bool stop_ = false;
  bool lookup_ = false;
  server::DraftCalib calib_;
  bool pending_ = false;
  uint32_t pending_pos_ = 0, pending_j_ = 0, pending_next_ = 0;
  std::vector<uint32_t> pending_drafts_;
  uint32_t gen_tokens_ = 0;
  std::chrono::steady_clock::time_point gen_start_{};
  uint64_t iters_ = 0, drafted_ = 0, accepted_ = 0, lookup_iters_ = 0;
  uint64_t iters_at_k_[kMaxK + 1] = {};
  RoundTimes rt_;
};

// Single-card multi-slot batched server adapter for Muse Glimmer 1.5 (b70-serve --max-num-seqs 2..8):
// - A lone active row delegates to its slot's MuseEngineAdapterT (bitwise identical to --max-num-seqs 1, full K <= 15).
// - Multiple active rows pack into ONE MuseEngine::verify_rows pass (M in {2, 4, 8, 16}), reading the 13.67 GB weights
//   once across all concurrent requests (plain batched decode or batched DFlash 2 with row_budget = 16).
template <class Engine>
class MuseSlotsEngineT final : public server::BatchEngineIface {
 public:
  using Adapter = MuseEngineAdapterT<Engine>;

  MuseSlotsEngineT(Engine& engine, uint32_t vocab, uint32_t spec_k, bool hooked)
      : eng_(engine), vocab_(vocab), spec_k_(spec_k), hooked_(hooked), bpend_(engine.slots()) {
    adapters_.reserve(engine.slots());
    for (uint32_t s = 0; s < engine.slots(); ++s)
      adapters_.push_back(std::make_unique<Adapter>(engine, vocab, spec_k));
  }

  Adapter& adapter(uint32_t slot) { return *adapters_.at(slot); }
  void set_live_costs(server::LiveCost* live) {
    for (auto& a : adapters_) a->set_live_costs(live);
  }
  void set_draft_stop(bool on) {
    for (auto& a : adapters_) a->set_draft_stop(on);
  }

  uint32_t slots() override { return eng_.slots(); }
  uint32_t max_len() override { return eng_.max_len(); }
  uint32_t slot_max_len(uint32_t) override { return eng_.max_len(); }

  uint32_t pos(uint32_t slot) override {
    if (bpend_[slot].on) return bpend_[slot].pos + bpend_[slot].accepted + 1;
    eng_.select_slot(slot);
    return adapters_[slot]->pos();
  }

  void reset(uint32_t slot) override {
    bpend_[slot].on = false;
    eng_.select_slot(slot);
    adapters_[slot]->reset();
  }

  void set_media(uint32_t slot, std::shared_ptr<const runtime::PromptMedia> m) override {
    eng_.select_slot(slot);
    adapters_[slot]->set_media(std::move(m));
  }

  void set_hooked(bool on) override { hooked_ = on; }

  uint32_t prefill_cut(uint32_t, uint32_t pos, uint32_t remaining) override {
    return runtime::prefill_chunk_rows(pos, remaining, Engine::kPfC, hooked_, Engine::kBlock, false, 0,
                                       eng_.restore_grid_on());
  }

  void prefill(const std::vector<Chunk>& chunks) override {
    flush_all();
    for (const Chunk& ch : chunks) {
      eng_.select_slot(ch.slot);
      std::vector<uint32_t> ids(ch.ids, ch.ids + ch.n);
      if (ch.replay)
        adapters_[ch.slot]->ingest(ids);
      else
        adapters_[ch.slot]->prefill(ids);
      if (ch.last && ch.sampling) (void)adapters_[ch.slot]->pending_id(*ch.sampling);
    }
  }

  std::optional<uint32_t> pending_id(uint32_t slot, const server::Sampling& sampling) override {
    if (bpend_[slot].on) return std::nullopt;
    eng_.select_slot(slot);
    return adapters_[slot]->pending_id(sampling);
  }

  std::vector<uint32_t> step_batch(const std::vector<Row>& rows) override {
    flush_all();
    if (rows.empty()) return {};
    if (rows.size() == 1) {
      eng_.select_slot(rows[0].slot);
      return {adapters_[rows[0].slot]->step(*rows[0].sampling)};
    }
    std::vector<uint32_t> emitted;
    emitted.reserve(rows.size());
    std::vector<typename Engine::RowRun> runs;
    runs.reserve(rows.size());
    std::vector<uint32_t> run_pos, run_row;
    bool need_logits = false;
    for (size_t i = 0; i < rows.size(); ++i) {
      const uint32_t s = rows[i].slot;
      eng_.select_slot(s);
      const uint32_t id = *adapters_[s]->pending_id(*rows[i].sampling);
      emitted.push_back(id);
      const uint32_t at = eng_.position_of(s);
      if (at < eng_.max_len()) {
        run_row.push_back(uint32_t(i));
        run_pos.push_back(at);
        runs.push_back({s, {id}});
        if (!rows[i].sampling->greedy) need_logits = true;
      } else {
        adapters_[s]->note_gen(1);
      }
    }
    if (!runs.empty()) {
      const std::vector<uint32_t> argmax = eng_.verify_rows(runs, need_logits ? &batch_logits_ : nullptr);
      for (uint32_t r = 0; r < uint32_t(runs.size()); ++r) {
        const uint32_t i = run_row[r];
        const uint32_t s = rows[i].slot;
        const uint32_t id = emitted[i];
        eng_.commit_slot(s, 1, r);
        const uint32_t nxt = rows[i].sampling->greedy
                                 ? argmax[r]
                                 : adapters_[s]->draw_row(*rows[i].sampling,
                                                          batch_logits_.data() + size_t(r) * vocab_, run_pos[r],
                                                          {&id, 1});
        adapters_[s]->set_pending_next(nxt);
        adapters_[s]->note_gen(1);
      }
    }
    return emitted;
  }

  uint32_t spec_k() override { return spec_k_; }
  uint32_t row_budget(uint32_t active) override { return (spec_k_ > 0 && active >= 2) ? 16u : 0u; }

  std::vector<std::vector<uint32_t>> step_spec(const std::vector<SpecRow>& rows) override {
    flush_all();
    if (rows.empty()) return {};
    if (rows.size() == 1) {
      eng_.select_slot(rows[0].slot);
      auto run = adapters_[rows[0].slot]->step_many(*rows[0].sampling, rows[0].k);
      if (rows[0].drafted) *rows[0].drafted = adapters_[rows[0].slot]->drafted(rows[0].k);
      return {std::move(run)};
    }
    std::vector<uint32_t> xs(rows.size()), ks(rows.size(), 0), row_off(rows.size(), 0), start_pos(rows.size(), 0);
    std::vector<std::vector<uint32_t>> drafts(rows.size());
    std::vector<typename Engine::RowRun> runs;
    runs.reserve(rows.size());
    std::vector<uint32_t> active_idx;
    bool need_logits = false;
    uint32_t budget_left = 16u;
    for (size_t i = 0; i < rows.size(); ++i) {
      const uint32_t s = rows[i].slot;
      eng_.select_slot(s);
      xs[i] = *adapters_[s]->pending_id(*rows[i].sampling);
      start_pos[i] = eng_.position_of(s);
    }
    // Reserve 1 row per active slot, then allocate drafts up to the 16-row verify budget.
    uint32_t active_count = 0;
    for (size_t i = 0; i < rows.size(); ++i)
      if (start_pos[i] < eng_.max_len()) ++active_count;
    uint32_t draft_budget = budget_left > active_count ? budget_left - active_count : 0u;
    uint32_t total_rows = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      const uint32_t s = rows[i].slot;
      const uint32_t n = start_pos[i];
      if (n >= eng_.max_len()) {
        if (rows[i].drafted) *rows[i].drafted = 0;
        adapters_[s]->note_gen(1);
        continue;
      }
      const uint32_t left = eng_.max_len() - n;
      const uint32_t room = left > 1 ? std::min(Adapter::kMaxK, left - 1) : 0u;
      const uint32_t k = std::min({rows[i].k, spec_k_, room, draft_budget});
      ks[i] = k;
      draft_budget -= k;
      if (rows[i].drafted) *rows[i].drafted = k;
      typename Engine::RowRun rr{s, {xs[i]}};
      if (k > 0) {
        eng_.select_slot(s);
        float T = 0.f;
        uint64_t seed = 0;
        if (!rows[i].sampling->greedy) {
          adapters_[s]->prepare_key(*rows[i].sampling);
          T = server::dflash_temperature(*rows[i].sampling);
          seed = adapters_[s]->request_key();
        }
        const runtime::dflash::DFlashDraftOut& o = eng_.propose(xs[i], k, T, seed);
        drafts[i].resize(k);
        for (uint32_t j = 0; j < k; ++j) {
          drafts[i][j] = o.id(j);
          rr.ids.push_back(drafts[i][j]);
        }
      }
      if (!rows[i].sampling->greedy) need_logits = true;
      row_off[i] = total_rows;
      total_rows += uint32_t(rr.ids.size());
      runs.push_back(std::move(rr));
      active_idx.push_back(uint32_t(i));
    }
    std::vector<std::vector<uint32_t>> out(rows.size());
    for (size_t i = 0; i < rows.size(); ++i)
      if (start_pos[i] >= eng_.max_len()) out[i] = {xs[i]};
    if (!runs.empty()) {
      const std::vector<uint32_t> argmax = eng_.verify_rows(runs, need_logits ? &batch_logits_ : nullptr);
      for (size_t ri = 0; ri < active_idx.size(); ++ri) {
        const uint32_t i = active_idx[ri];
        const uint32_t s = rows[i].slot;
        const uint32_t k = ks[i];
        const uint32_t ro = row_off[i];
        const uint32_t n = start_pos[i];
        server::AcceptResult a{};
        if (k == 0) {
          a.accepted = 0;
          a.next_token = rows[i].sampling->greedy
                             ? argmax[ro]
                             : adapters_[s]->draw_row(*rows[i].sampling, batch_logits_.data() + size_t(ro) * vocab_, n,
                                                      {&xs[i], 1});
        } else if (rows[i].sampling->greedy) {
          a = server::accept_greedy(argmax.data() + ro, drafts[i].data(), k);
        } else {
          adapters_[s]->prepare_key(*rows[i].sampling);
          a = server::accept_sampled(batch_logits_.data() + size_t(ro) * vocab_, drafts[i].data(), k, vocab_, vocab_,
                                     *rows[i].sampling, adapters_[s]->noise_at(n), runs[ri].ids);
        }
        bpend_[s] = BatchedPend{true, n, a.accepted, ro, a.next_token, drafts[i]};
        out[i].reserve(size_t(a.accepted) + 1);
        out[i].push_back(xs[i]);
        out[i].insert(out[i].end(), drafts[i].begin(), drafts[i].begin() + a.accepted);
        adapters_[s]->note_spec(k, a.accepted, uint32_t(out[i].size()));
      }
    }
    return out;
  }

  void truncate_to(uint32_t slot, uint32_t p) override {
    if (bpend_[slot].on) {
      BatchedPend bp = std::move(bpend_[slot]);
      bpend_[slot].on = false;
      if (p < bp.pos + 1 || p > bp.pos + bp.accepted + 1)
        throw std::logic_error("MuseSlotsEngine::truncate_to: pos outside last run");
      const uint32_t m = p - bp.pos - 1;
      eng_.commit_slot(slot, m + 1, bp.row_off);
      adapters_[slot]->set_pending_next(m < bp.accepted ? bp.drafts[m] : bp.next_id);
      return;
    }
    eng_.select_slot(slot);
    adapters_[slot]->truncate_to(p);
  }

  // --- Prefix cache snapshots per slot ---
  uint32_t block() override { return Engine::kBlock; }
  uint32_t restore_grid() override { return eng_.restore_grid_on() ? runtime::kRestoreGrid : 1; }
  size_t state_bytes() override { return eng_.state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return eng_.kv_bytes(n); }
  uint64_t kv_form() override {
    return kMuse15StoreKey | (eng_.pf_w4a8() ? 1ull : 0ull) | (eng_.is_tp() ? 2ull : 0ull);
  }
  uint64_t drafter_key() override { return eng_.drafter_key(); }

  void save_state(uint32_t slot, void* host) override {
    flush_slot(slot);
    eng_.select_slot(slot);
    adapters_[slot]->save_state(host);
  }
  void load_state(uint32_t slot, const void* host, uint32_t pos) override {
    bpend_[slot].on = false;
    eng_.select_slot(slot);
    adapters_[slot]->load_state(host, pos);
  }
  void save_kv(uint32_t slot, uint32_t b, uint32_t e, void* host) override {
    flush_slot(slot);
    eng_.select_slot(slot);
    adapters_[slot]->save_kv(b, e, host);
  }
  void load_kv(uint32_t slot, uint32_t b, uint32_t e, const void* host) override {
    eng_.select_slot(slot);
    adapters_[slot]->load_kv(b, e, host);
  }

 private:
  struct BatchedPend {
    bool on = false;
    uint32_t pos = 0;
    uint32_t accepted = 0;
    uint32_t row_off = 0;
    uint32_t next_id = 0;
    std::vector<uint32_t> drafts;
  };

  void flush_slot(uint32_t s) {
    if (bpend_[s].on) {
      BatchedPend bp = std::move(bpend_[s]);
      bpend_[s].on = false;
      eng_.commit_slot(s, bp.accepted + 1, bp.row_off);
      adapters_[s]->set_pending_next(bp.next_id);
    } else if (adapters_[s]->has_pending()) {
      eng_.select_slot(s);
      adapters_[s]->flush_commit();
    }
  }

  void flush_all() {
    for (uint32_t s = 0; s < eng_.slots(); ++s) flush_slot(s);
  }

  Engine& eng_;
  uint32_t vocab_;
  uint32_t spec_k_;
  bool hooked_;
  std::vector<std::unique_ptr<Adapter>> adapters_;
  std::vector<BatchedPend> bpend_;
  std::vector<float> batch_logits_;
};

}  // namespace cli::muse
