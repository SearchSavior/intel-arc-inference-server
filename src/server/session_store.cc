#include "server/session_store.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace server {
namespace {

constexpr uint64_t kPage = SessionStoreFormat::kPage;
constexpr uint64_t kPages = (64ull << 20) / kPage;
constexpr size_t kTail = 64, kContinuation = 192;
using Page = std::array<char, kPage>;

uint32_t u32(const char* p) {
  return uint32_t(uint8_t(p[0])) | uint32_t(uint8_t(p[1])) << 8 | uint32_t(uint8_t(p[2])) << 16 |
         uint32_t(uint8_t(p[3])) << 24;
}

uint64_t u64(const char* p) { return u32(p) | (uint64_t(u32(p + 4)) << 32); }

void read_page(int fd, uint64_t offset, Page& data) {
  ssize_t n;
  do {
    n = ::pread(fd, data.data(), data.size(), static_cast<off_t>(offset));
  } while (n < 0 && errno == EINTR);
  if (n != static_cast<ssize_t>(data.size()))
    throw std::runtime_error(n < 0 ? std::strerror(errno) : "truncated page");
}

}  // namespace

struct SessionStore::Mailbox {
  std::array<uint32_t, kTail> tail;
  size_t length = 0;
  uint64_t step = 0, generation = 0;
  std::optional<uint64_t> prefetch;
  bool queued = false, pending = false, ready = false;
  std::optional<Answer> answer;
};

struct SessionStore::Impl {
  explicit Impl(std::string path) : path(std::move(path)) {}
  ~Impl() {
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    wake.notify_one();
    if (worker.joinable()) worker.join();
    if (fd >= 0) ::close(fd);
  }

  struct CachePage {
    alignas(kPage) Page bytes;
  };

  struct CacheEntry {
    uint64_t offset;
    bool referenced;
  };

  const Page& page(uint64_t offset) {
    if (auto found = index.find(offset); found != index.end()) {
      entries[found->second].referenced = true;
      cache_hits.fetch_add(1, std::memory_order_relaxed);
      return pages[found->second].bytes;
    }
    if (!pages) pages.reset(new CachePage[kPages]);
    size_t slot = entries.size();
    if (slot == kPages) {
      while (entries[hand].referenced) {
        entries[hand].referenced = false;
        hand = (hand + 1) % kPages;
      }
      slot = hand;
      hand = (hand + 1) % kPages;
      index.erase(entries[slot].offset);
      entries[slot] = {offset, true};
    } else {
      entries.push_back({offset, true});
    }
    const auto start = std::chrono::steady_clock::now();
    read_page(fd, offset, pages[slot].bytes);
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
    latency[std::bit_width(static_cast<uint64_t>(ns.count()))].fetch_add(1, std::memory_order_relaxed);
    reads.fetch_add(1, std::memory_order_release);
    index.emplace(offset, slot);
    return pages[slot].bytes;
  }

  std::optional<Answer> query(std::span<const uint32_t> tail, uint64_t step) {
    const uint32_t k = stats.k;
    if (tail.size() < k) return {};
    const auto key = tail.last(k);
    if (std::ranges::find(key, SessionStoreFormat::kBoundary) != key.end()) return {};
    const uint64_t hash = SessionStoreFormat::kgram_hash(key.data(), k);
    const Page bucket = page(buckets_offset + kPage * SessionStoreFormat::bucket_of(hash, stats.bucket_count));
    const uint32_t n = u32(bucket.data() + 8 * 511);
    if (n > SessionStoreFormat::kCap) throw std::runtime_error("invalid bucket count");
    for (uint32_t i = 0; i < n; ++i) {
      const char* entry = bucket.data() + 8 * i;
      if (u32(entry) != SessionStoreFormat::fingerprint(hash)) continue;
      const uint32_t pos = u32(entry + 4);
      if (pos < k - 1 || pos >= stats.id_words) throw std::runtime_error("invalid bucket position");
      const uint64_t lo = pos + 1 < kTail ? 0 : pos + 1 - kTail;
      const uint64_t hi = std::min<uint64_t>(stats.id_words, uint64_t(pos) + 1 + kContinuation);
      std::array<uint32_t, kTail + kContinuation> ids;
      for (uint64_t j = lo; j < hi;) {
        const uint64_t byte = j * 4;
        const uint64_t offset = byte / kPage * kPage;
        const auto& block = page(kPage + offset);
        const uint64_t end = std::min(hi, (offset + kPage) / 4);
        for (; j < end; ++j) ids[j - lo] = u32(block.data() + j * 4 - offset);
      }
      const auto center = ids.begin() + (pos - lo);
      if (!std::equal(key.begin(), key.end(), center + 1 - k)) continue;
      uint32_t match = k;
      while (match < tail.size() && match <= pos - lo &&
             *(center - match) != SessionStoreFormat::kBoundary &&
             *(center - match) == tail[tail.size() - 1 - match])
        ++match;
      const auto end = std::find(center + 1, ids.begin() + (hi - lo), SessionStoreFormat::kBoundary);
      return Answer{step, match, pos, {center + 1, end}};
    }
    return {};
  }

  void run() {
    try {
      for (;;) {
        std::shared_ptr<Mailbox> box;
        std::array<uint32_t, kTail> tail;
        size_t length;
        uint64_t step, generation;
        bool pending;
        std::optional<uint64_t> prefetch;
        {
          std::unique_lock lock(mutex);
          wake.wait(lock, [&] { return stop || !queue.empty(); });
          if (stop) return;
          box = queue.front().lock();
          queue.pop_front();
          if (!box) continue;
          box->queued = false;
          pending = std::exchange(box->pending, false);
          prefetch = std::exchange(box->prefetch, {});
          length = box->length;
          std::copy_n(box->tail.begin(), length, tail.begin());
          step = box->step;
          generation = box->generation;
        }
        if (pending) {
          queries.fetch_add(1, std::memory_order_relaxed);
          auto answer = query(std::span(tail).first(length), step);
          std::lock_guard lock(mutex);
          if (box->generation == generation) {
            box->answer = std::move(answer);
            box->ready = true;
          }
        }
        if (prefetch) page(*prefetch);
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "session lookup: disabled '%s': %s\n", path.c_str(), e.what());
      enabled.store(false, std::memory_order_release);
    }
  }

  void enqueue(const std::shared_ptr<Mailbox>& box) {
    if (box->queued) return;
    box->queued = true;
    queue.emplace_back(box);
    wake.notify_one();
  }

  std::string path;
  int fd = -1;
  dev_t dev = 0;
  ino_t inode = 0;
  uint64_t bytes = 0, buckets_offset = 0;
  SessionStoreStats stats;
  std::atomic<bool> enabled{true};
  std::atomic<uint64_t> queries{0}, reads{0}, cache_hits{0};
  std::array<std::atomic<uint64_t>, 65> latency{};
  std::mutex mutex;
  std::condition_variable wake;
  std::deque<std::weak_ptr<Mailbox>> queue;
  bool stop = false;
  std::thread worker;
  std::unique_ptr<CachePage[]> pages;
  std::vector<CacheEntry> entries;
  std::unordered_map<uint64_t, size_t> index;
  size_t hand = 0;
};

std::shared_ptr<SessionStore> SessionStore::open(const std::string& path, const std::string& vocab) {
  auto store = std::shared_ptr<SessionStore>(new SessionStore);
  auto& impl = *(store->impl_ = std::make_shared<Impl>(path));
  try {
    impl.fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (impl.fd < 0) throw std::runtime_error(std::strerror(errno));
    struct stat st{};
    if (::fstat(impl.fd, &st) != 0) throw std::runtime_error(std::strerror(errno));
    if (!S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(kPage))
      throw std::runtime_error("invalid or truncated store");
    alignas(kPage) Page header;
    read_page(impl.fd, 0, header);
    const char* h = header.data();
    if (std::memcmp(h, "B70NGS01", 8) != 0 || u32(h + 8) != SessionStoreFormat::kVersion)
      throw std::runtime_error("invalid store header");
    auto& s = impl.stats;
    s.vocab_id.assign(h + 16, 16);
    if (s.vocab_id != vocab) throw std::runtime_error("store vocabulary differs from the model's");
    s.k = u32(h + 12);
    s.id_words = u64(h + 32);
    s.bucket_count = u64(h + 40);
    impl.buckets_offset = u64(h + 56);
    impl.bytes = st.st_size;
    impl.dev = st.st_dev;
    impl.inode = st.st_ino;
    if (!s.k || s.k > kTail || s.id_words > UINT32_MAX || u64(h + 48) != kPage ||
        impl.buckets_offset != kPage + (4 * s.id_words + kPage - 1) / kPage * kPage ||
        impl.buckets_offset > impl.bytes || !s.bucket_count ||
        (impl.bytes - impl.buckets_offset) % kPage != 0 ||
        s.bucket_count != (impl.bytes - impl.buckets_offset) / kPage)
      throw std::runtime_error("invalid section offsets or truncated store");
    std::memcpy(s.digest.data(), h + 64, s.digest.size());
    s.build_day = u32(h + 96);
    s.dropped = u32(h + 100);
    s.docs = u32(h + 104);
    impl.worker = std::thread([&impl] { impl.run(); });
  } catch (const std::exception& e) {
    throw std::runtime_error("'" + path + "': " + e.what());
  }
  return store;
}

SessionStore::Client::Client(const std::shared_ptr<Impl>& impl, std::shared_ptr<Mailbox> box)
    : impl_(impl), box_(std::move(box)) {}

SessionStore::Client SessionStore::client() const { return Client(impl_, std::make_shared<Mailbox>()); }

void SessionStore::Client::submit(std::span<const uint32_t> tail, uint64_t step) {
  auto impl = impl_.lock();
  if (!impl || !impl->enabled.load(std::memory_order_acquire)) return;
  std::lock_guard lock(impl->mutex);
  tail = tail.last(std::min(tail.size(), kTail));
  std::copy(tail.begin(), tail.end(), box_->tail.begin());
  box_->length = tail.size();
  box_->step = step;
  ++box_->generation;
  box_->ready = false;
  box_->answer.reset();
  box_->pending = true;
  impl->enqueue(box_);
}

std::optional<SessionStore::Answer> SessionStore::Client::take() {
  auto impl = impl_.lock();
  if (!impl || !impl->enabled.load(std::memory_order_acquire)) return {};
  std::lock_guard lock(impl->mutex);
  box_->ready = false;
  return std::exchange(box_->answer, {});
}

bool SessionStore::Client::ready() const {
  auto impl = impl_.lock();
  if (!impl || !impl->enabled.load(std::memory_order_acquire)) return false;
  std::lock_guard lock(impl->mutex);
  return box_->ready;
}

bool SessionStore::Client::enabled() const {
  auto impl = impl_.lock();
  return impl && impl->enabled.load(std::memory_order_acquire);
}

void SessionStore::Client::read_ahead(uint64_t last_id) {
  auto impl = impl_.lock();
  if (!impl || !impl->enabled.load(std::memory_order_acquire)) return;
  const uint64_t offset = kPage + (last_id * 4 / kPage + 1) * kPage;
  if (offset >= impl->buckets_offset) return;
  std::lock_guard lock(impl->mutex);
  box_->prefetch = offset;
  impl->enqueue(box_);
}

const SessionStoreStats& SessionStore::stats() const { return impl_->stats; }
uint64_t SessionStore::bytes() const { return impl_->bytes; }
bool SessionStore::enabled() const { return impl_->enabled.load(std::memory_order_acquire); }

bool SessionStore::is_current() const {
  struct stat st{};
  return ::stat(impl_->path.c_str(), &st) == 0 && st.st_dev == impl_->dev && st.st_ino == impl_->inode;
}

SessionStore::Metrics SessionStore::metrics() const {
  Metrics m;
  m.queries = impl_->queries.load(std::memory_order_relaxed);
  m.reads = impl_->reads.load(std::memory_order_acquire);
  m.cache_hits = impl_->cache_hits.load(std::memory_order_relaxed);
  if (m.reads) {
    uint64_t seen = 0;
    for (size_t i = 0; i < impl_->latency.size(); ++i) {
      seen += impl_->latency[i].load(std::memory_order_relaxed);
      if (seen >= m.reads - m.reads / 100) {
        m.p99_ns = i == 64 ? UINT64_MAX : (1ull << i) - 1;
        break;
      }
    }
  }
  return m;
}

}  // namespace server
