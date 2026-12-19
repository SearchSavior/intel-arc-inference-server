#pragma once
// Muse Glimmer 1.5 behind b70-serve - runtime::muse::MuseEngine as a server::EngineIface.
// Pure header (no Level Zero types named) so host tests and b70-serve share the same adapter.
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "loader/loader.h"
#include "loader/snapshot.h"
#include "model/muse15.h"
#include "server/deps.h"
#include "server/spec_accept.h"

namespace cli::muse {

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
    rng_seeded_ = false;
  }

  void set_media(std::shared_ptr<const runtime::PromptMedia> m) override { eng.set_media(std::move(m)); }

  void prefill(const std::vector<uint32_t>& ids) override {
    rng_seeded_ = false;
    next_ = eng.prefill(ids);
    fresh_ = true;
  }

  std::optional<uint32_t> pending_id(const server::Sampling& sampling) override {
    settle_first(sampling);
    return next_;
  }

  uint32_t step(const server::Sampling& sampling) override {
    settle_first(sampling);
    const uint32_t id = next_;
    if (eng.position() < eng.max_len()) {
      next_ = eng.step(id, eng.position());
      if (!sampling.greedy) {
        eng.read_logits(host_logits_);
        next_ = draw(sampling, host_logits_.data(), {&id, 1});
      }
    }
    return id;
  }

  void ingest(const std::vector<uint32_t>& ids) override {
    rng_seeded_ = false;
    for (uint32_t id : ids) next_ = eng.step(id, eng.position());
    fresh_ = true;
  }

  uint32_t max_len() override { return eng.max_len(); }
  uint32_t pos() override { return eng.position(); }

  Engine& eng;

 private:
  void seed_rng(const server::Sampling& sampling) {
    if (!rng_seeded_) {
      rng_.seed(sampling.has_seed ? sampling.seed : std::random_device{}());
      rng_seeded_ = true;
    }
  }

  uint32_t draw(const server::Sampling& sampling, const float* row, std::span<const uint32_t> tail = {}) {
    seed_rng(sampling);
    return server::draw(server::filter_probs(row, vocab_, sampling, tail), rng_);
  }

  void settle_first(const server::Sampling& sampling) {
    if (!fresh_) return;
    fresh_ = false;
    if (sampling.greedy) return;
    eng.read_logits(host_logits_);
    next_ = draw(sampling, host_logits_.data());
  }

  uint32_t vocab_;
  std::vector<float> host_logits_;
  std::mt19937_64 rng_;
  bool rng_seeded_ = false;
  uint32_t next_ = 0;
  bool fresh_ = false;
};

}  // namespace cli::muse
