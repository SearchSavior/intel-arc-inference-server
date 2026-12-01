#include "server/session_lookup.h"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <format>
#include <print>
#include <sys/resource.h>

namespace server {
namespace {

constexpr auto kIdle = std::chrono::minutes(2);
constexpr uint64_t kNewIds = 100000;
struct Stopping {};

}  // namespace

SessionLookup::SessionLookup(std::string vocab, SessionEncode encode)
    : vocab_(std::move(vocab)), directory_(vocab_, "--session-lookup"), encode_(std::move(encode)) {
  reopen();
}

SessionLookup::~SessionLookup() {
  {
    std::lock_guard lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  if (worker_.joinable()) worker_.join();
}

SessionLookup::Request::Request(SessionLookup* owner) : owner_(owner) {
  if (!owner_) return;
  std::unique_lock lock(owner_->mutex_);
  ++owner_->active_;
  owner_->wake_.notify_all();
  owner_->wake_.wait(lock, [&] { return !owner_->working_; });
  store_ = owner_->store_;
}

SessionLookup::Request::~Request() {
  if (!owner_) return;
  store_.reset();
  std::lock_guard lock(owner_->mutex_);
  if (--owner_->active_ == 0) {
    owner_->idle_since_ = Clock::now();
    owner_->wake_.notify_all();
  }
}

void SessionLookup::start() {
  if (!worker_.joinable()) worker_ = std::thread([this] { run(); });
}

std::string SessionLookup::description() const {
  std::lock_guard lock(mutex_);
  if (!store_) return "no store yet - built when the server is idle";
  const auto& s = store_->stats();
  const std::time_t time = std::time_t(s.build_day) * 86400;
  std::tm day{};
  gmtime_r(&time, &day);
  char date[32];
  std::strftime(date, sizeof date, "%F", &day);
  return std::format("drafting from a store of {:.1f} M ids ({:.1f} MB, k {:d}, built {})",
                     s.id_words / 1e6, store_->bytes() / 1e6, s.k, date);
}

bool SessionLookup::reopen() {
  if (store_ && store_->is_current()) return false;
  const std::string path = dir() + "store.ngs";
  if (!std::filesystem::exists(path)) return false;
  try {
    auto reader = SessionStore::open(path, vocab_);
    std::lock_guard lock(mutex_);
    store_ = std::move(reader);
    return true;
  } catch (const std::exception& e) {
    std::print(stderr, "session lookup: {}\n", e.what());
    return false;
  }
}

// Checkpoints bound the amount of work a newly arrived request has to wait for.
void SessionLookup::checkpoint() {
  std::unique_lock lock(mutex_);
  if (active_ != 0) {
    working_ = false;
    wake_.notify_all();
    wake_.wait(lock, [&] { return stop_ || active_ == 0; });
    working_ = true;
  }
  if (stop_) throw Stopping{};
}

void SessionLookup::run() {
  ::setpriority(PRIO_PROCESS, 0, 19);
  bool startup = true;
  auto next_poll = Clock::now();
  SessionRecordingSizes baseline;
  for (;;) {
    {
      std::unique_lock lock(mutex_);
      for (;;) {
        if (stop_) return;
        if (active_ != 0) {
          wake_.wait(lock);
          continue;
        }
        const auto due = startup ? next_poll : std::max(next_poll, idle_since_ + kIdle);
        if (Clock::now() >= due) break;
        wake_.wait_until(lock, due);
      }
      working_ = true;
    }

    try {
      const auto check = [this] { checkpoint(); };
      const bool replaced = reopen();
      const auto sizes = session_recording_sizes(dir());
      const bool compare_digest = startup || replaced;
      const bool changed = compare_digest
          ? !store_ || store_->stats().digest != session_store_digest(dir(), sizes, check)
          : session_recording_ids_since(dir(), baseline, sizes, kNewIds, check) >= kNewIds;
      if (changed) {
        const uint32_t k = store_ ? store_->stats().k : 12;
        auto built = session_store_rebuild(dir(), k, encode_, check);
        if (built) {
          baseline = std::move(*built);
          reopen();
          startup = false;
        }
      } else {
        if (compare_digest) baseline = sizes;
        startup = false;
      }
    } catch (const Stopping&) {
      return;
    } catch (const std::exception& e) {
      std::print(stderr, "session lookup: could not rebuild store: {}\n", e.what());
    }
    {
      std::lock_guard lock(mutex_);
      working_ = false;
      wake_.notify_all();
    }
    next_poll = Clock::now() + kIdle;
  }
}

}  // namespace server
