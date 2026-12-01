#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "server/session_store_build.h"

namespace server {

// One reader, worker and cache per open store. Each request owns a separate mailbox.
class SessionStore {
  struct Impl;
  struct Mailbox;

 public:
  struct Answer {
    uint64_t step;
    uint32_t match, position;
    std::vector<uint32_t> ids;
  };

  struct Metrics {
    uint64_t queries = 0, reads = 0, cache_hits = 0, p99_ns = 0;
  };

  class Client {
   public:
    Client() = default;
    void submit(std::span<const uint32_t> tail, uint64_t step);
    std::optional<Answer> take();
    bool ready() const;
    bool enabled() const;
    // Warm the ids page after the one containing the last id of this answer.
    void read_ahead(uint64_t last_id);

   private:
    friend class SessionStore;
    Client(const std::shared_ptr<Impl>& impl, std::shared_ptr<Mailbox> box);
    std::weak_ptr<Impl> impl_;
    std::shared_ptr<Mailbox> box_;
  };

  // Throws with the file name when the file is unreadable, truncated or for a different vocabulary.
  static std::shared_ptr<SessionStore> open(const std::string& path, const std::string& vocab);
  Client client() const;
  const SessionStoreStats& stats() const;
  uint64_t bytes() const;
  bool enabled() const;
  bool is_current() const;
  Metrics metrics() const;

 private:
  SessionStore() = default;
  std::shared_ptr<Impl> impl_;
};

}  // namespace server
