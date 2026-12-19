#pragma once
// Muse Glimmer 1.5 behind b70-serve - runtime::muse::MuseEngine as a server::EngineIface.
// Pure header (no Level Zero types named) so host tests and b70-serve share the same adapter.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "loader/loader.h"
#include "loader/snapshot.h"
#include "model/muse15.h"
#include "runtime/prefill_chunks.h"
#include "server/deps.h"
#include "server/spec_accept.h"

namespace cli::muse {

inline constexpr uint64_t kMuse15StoreKey = 0x4D555345'31350000ull;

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
  MuseEngineAdapterT(Engine& engine, uint32_t vocab) : eng(engine), vocab_(vocab), host_logits_(vocab) {}

  void reset() override {
    eng.reset();
    fresh_ = false;
    head_host_ = false;
    key_set_ = false;
  }

  void set_media(std::shared_ptr<const runtime::PromptMedia> m) override { eng.set_media(std::move(m)); }

  void prefill(const std::vector<uint32_t>& ids) override {
    key_set_ = false;
    next_ = eng.prefill(ids);
    fresh_ = true;
    head_host_ = false;
  }

  std::optional<uint32_t> pending_id(const server::Sampling& sampling) override {
    settle_first(sampling);
    return next_;
  }

  uint32_t step(const server::Sampling& sampling) override {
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
    return id;
  }

  void ingest(const std::vector<uint32_t>& ids) override {
    key_set_ = false;
    for (size_t i = 0; i < ids.size(); ++i) {
      next_ = eng.step(ids[i], eng.position());
      if (i + 1 == ids.size()) eng.read_logits(host_logits_);
    }
    fresh_ = true;
    head_host_ = true;
  }

  uint32_t max_len() override { return eng.max_len(); }
  uint32_t pos() override { return eng.position(); }

  // --- prefix cache snapshots ---
  uint32_t block() override { return Engine::kBlock; }
  uint32_t restore_grid() override { return eng.restore_grid_on() ? runtime::kRestoreGrid : 1; }
  size_t state_bytes() override { return eng.state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return eng.kv_bytes(n); }
  uint64_t kv_form() override { return kMuse15StoreKey | (eng.pf_w4a8() ? 1ull : 0ull); }
  void save_state(void* host) override { eng.save_state(host); }
  void load_state(const void* host, uint32_t p) override {
    eng.load_state(host, p);
    fresh_ = false;
    head_host_ = false;
  }
  void save_kv(uint32_t b, uint32_t e, void* host) override { eng.save_kv(b, e, host); }
  void load_kv(uint32_t b, uint32_t e, const void* host) override { eng.load_kv(b, e, host); }
  void set_block_hook(BlockHook hook) override { eng.set_block_hook(std::move(hook)); }
  size_t head_bytes() override { return size_t(vocab_) * sizeof(float) + sizeof(uint32_t); }
  void save_head(void* host) override {
    auto* h = static_cast<std::byte*>(host);
    eng.read_logits({reinterpret_cast<float*>(h), vocab_});
    std::memcpy(h + size_t(vocab_) * sizeof(float), &next_, sizeof(next_));
  }
  void load_head(const void* host) override {
    key_set_ = false;
    const auto* h = static_cast<const std::byte*>(host);
    std::memcpy(host_logits_.data(), h, size_t(vocab_) * sizeof(float));
    std::memcpy(&next_, h + size_t(vocab_) * sizeof(float), sizeof(next_));
    fresh_ = true;
    head_host_ = true;
  }

  Engine& eng;

 private:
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
  std::vector<float> host_logits_;
  uint64_t key_ = 0;
  bool key_set_ = false;
  uint32_t next_ = 0;
  bool fresh_ = false;
  bool head_host_ = false;
};

}  // namespace cli::muse
