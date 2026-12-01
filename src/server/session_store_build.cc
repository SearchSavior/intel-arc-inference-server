#include "server/session_store_build.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include "server/session_record.h"
#include "server/sha256.h"

namespace server {
namespace {

constexpr char kStoreMagic[8] = {'B', '7', '0', 'N', 'G', 'S', '0', '1'};
constexpr char kRecMagic[8] = {'B', '7', '0', 'R', 'E', 'C', '0', '1'};
constexpr uint64_t kBase = 0x9E3779B97F4A7C15ull | 1;

void put_u64(std::string& out, uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(char((v >> (8 * i)) & 0xFF));
}
uint32_t get_u32(const char* p) {
  return uint32_t(uint8_t(p[0])) | uint32_t(uint8_t(p[1])) << 8 | uint32_t(uint8_t(p[2])) << 16 |
         uint32_t(uint8_t(p[3])) << 24;
}
uint64_t get_u64(const char* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= uint64_t(uint8_t(p[i])) << (8 * i);
  return v;
}
void put_u32_at(std::string& out, size_t at, uint32_t v) {
  for (int i = 0; i < 4; ++i) out[at + i] = char((v >> (8 * i)) & 0xFF);
}
void put_u64_at(std::string& out, size_t at, uint64_t v) {
  for (int i = 0; i < 8; ++i) out[at + i] = char((v >> (8 * i)) & 0xFF);
}

std::string git(const std::string& dir, const char* args) {
  std::string cmd = "git -C '";
  for (char c : dir) cmd += c == '\'' ? "'\\''" : std::string(1, c);
  cmd += std::string("' ") + args + " 2>/dev/null";
  std::string out;
  if (FILE* f = ::popen(cmd.c_str(), "r")) {
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    ::pclose(f);
  }
  return out;
}

std::vector<std::string> split_lines(const std::string& s) {
  std::vector<std::string> lines;
  size_t at = 0;
  while (at < s.size()) {
    const size_t nl = s.find('\n', at);
    lines.push_back(s.substr(at, nl == std::string::npos ? std::string::npos : nl - at));
    if (nl == std::string::npos) break;
    at = nl + 1;
  }
  return lines;
}

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// The recording files of dir/recordings, name order (the names start with the start timestamp).
std::vector<std::string> recording_files(const std::string& dir) {
  std::vector<std::string> files;
  std::error_code ec;
  for (const auto& e : std::filesystem::directory_iterator(dir + "recordings", ec))
    if (e.path().extension() == ".ids") files.push_back(e.path().filename().string());
  std::sort(files.begin(), files.end());
  return files;
}

// One recording file's documents, limited to its size in the source snapshot.
std::vector<std::vector<uint32_t>> read_recording(const std::string& path, uint64_t bytes,
                                                   const SessionBuildCheckpoint& checkpoint) {
  std::ifstream file(path, std::ios::binary);
  std::string data(bytes, '\0');
  for (size_t off = 0; off < data.size();) {
    if (checkpoint) checkpoint();
    const size_t n = std::min<size_t>(1 << 20, data.size() - off);
    if (!file.read(data.data() + off, n)) throw std::runtime_error("cannot read '" + path + "'");
    off += n;
  }
  if (data.size() < SessionRecord::kHeaderBytes || std::memcmp(data.data(), kRecMagic, 8) != 0 ||
      get_u32(data.data() + 8) != 1)
    throw std::runtime_error("not a recording file: " + path);
  std::vector<std::vector<uint32_t>> docs;
  size_t off = SessionRecord::kHeaderBytes;
  while (off + 12 <= data.size()) {
    if (checkpoint) checkpoint();
    const uint64_t n = uint64_t(get_u32(data.data() + off)) + get_u32(data.data() + off + 4);
    off += 12;
    if (off + 4 * n > data.size()) break;  // an interrupted final append
    std::vector<uint32_t> doc(n);
    for (size_t i = 0; i < n; ++i) {
      if (checkpoint && i % 65536 == 0) checkpoint();
      doc[i] = get_u32(data.data() + off + 4 * i);
    }
    off += 4 * n;
    docs.push_back(std::move(doc));
  }
  return docs;
}

struct TreeFiles {
  std::string head;
  std::vector<std::string> files;   // tracked, path order
};

TreeFiles tree_files(const std::string& tree) {
  TreeFiles t;
  t.head = git(tree, "rev-parse HEAD");
  while (!t.head.empty() && (t.head.back() == '\n' || t.head.back() == '\r')) t.head.pop_back();
  t.files = split_lines(git(tree, "ls-files"));
  std::sort(t.files.begin(), t.files.end());
  t.files.erase(std::remove_if(t.files.begin(), t.files.end(),
                               [](const std::string& s) { return s.empty(); }),
                t.files.end());
  return t;
}

struct Fd {
  int value;
  ~Fd() { if (value >= 0) ::close(value); }
};

int open_tracked(int root, const std::string& rel) {
  Fd dir{-1};
  size_t start = 0;
  int parent = root;
  for (size_t end = rel.find('/'); end != std::string::npos; end = rel.find('/', start)) {
    const int next = ::openat(parent, rel.substr(start, end - start).c_str(),
                              O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (next < 0) return -1;
    if (dir.value >= 0) ::close(dir.value);
    dir.value = parent = next;
    start = end + 1;
  }
  return ::openat(parent, rel.c_str() + start, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
}

struct Sources {
  std::vector<std::string> trees;
  std::vector<TreeFiles> tracked;
  std::array<uint8_t, 32> digest;
};

Sources sources(const std::string& dir, const SessionRecordingSizes& recordings,
                const SessionBuildCheckpoint& checkpoint) {
  Sources out;
  std::string digest;
  for (const auto& [file, size] : recordings) {
    digest += std::string("rec\0", 4);
    digest += file;
    put_u64(digest, size);
  }
  out.trees = store_trees(dir);
  for (const auto& tree : out.trees) {
    if (checkpoint) checkpoint();
    auto& files = out.tracked.emplace_back(tree_files(tree));
    std::string descriptor("tree\0", 5);
    descriptor += std::filesystem::absolute(tree).string();
    descriptor.push_back('\0');
    descriptor += files.head;
    Fd root{::open(tree.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)};
    for (const auto& rel : files.files) {
      if (checkpoint) checkpoint();
      Fd fd{open_tracked(root.value, rel)};
      struct stat st{};
      if (fd.value < 0 || ::fstat(fd.value, &st) != 0 || !S_ISREG(st.st_mode)) continue;
      descriptor += rel;
      put_u64(descriptor, static_cast<uint64_t>(st.st_size));
      put_u64(descriptor, static_cast<uint64_t>(st.st_mtime));
    }
    const auto hash = sha256(descriptor.data(), descriptor.size());
    digest.append(reinterpret_cast<const char*>(hash.data()), hash.size());
  }
  out.digest = sha256(digest.data(), digest.size());
  return out;
}

SessionRecordingSizes trim_recordings(const std::string& dir, const SessionBuildCheckpoint& checkpoint) {
  auto files = session_recording_sizes(dir);
  uint64_t bytes = 0;
  for (const auto& [name, size] : files) bytes += size;
  for (auto it = files.begin(); bytes > SessionStoreFormat::kCapBytes && std::next(it) != files.end(); ) {
    if (checkpoint) checkpoint();
    const std::string path = dir + "recordings/" + it->first;
    Fd fd{::open(path.c_str(), O_RDONLY | O_CLOEXEC)};
    if (fd.value < 0 || ::flock(fd.value, LOCK_EX | LOCK_NB) != 0) {
      ++it;  // a recording another server still writes
      continue;
    }
    std::filesystem::remove(path);
    bytes -= it->second;
    it = files.erase(it);
  }
  return files;
}

}  // namespace

uint64_t SessionStoreFormat::kgram_hash(const uint32_t* ids, uint32_t k) {
  uint64_t h = 0;
  for (uint32_t i = 0; i < k; ++i) h = h * kBase + ids[i];
  h ^= h >> 33;
  h *= 0xFF51AFD7ED558CCDull;
  h ^= h >> 33;
  return h;
}

SessionRecordingSizes session_recording_sizes(const std::string& dir) {
  SessionRecordingSizes sizes;
  for (const auto& name : recording_files(dir)) {
    std::error_code ec;
    const uint64_t n = std::filesystem::file_size(dir + "recordings/" + name, ec);
    if (!ec && n >= SessionRecord::kHeaderBytes) sizes.emplace(name, n);
  }
  return sizes;
}

uint64_t session_recording_ids_since(const std::string& dir, const SessionRecordingSizes& before,
                                     const SessionRecordingSizes& after, uint64_t enough,
                                     const SessionBuildCheckpoint& checkpoint) {
  uint64_t total = 0;
  for (const auto& [name, end] : after) {
    const auto prev = before.find(name);
    uint64_t off = prev != before.end() && prev->second <= end ? prev->second : SessionRecord::kHeaderBytes;
    if (off + 12 > end) continue;
    std::ifstream file(dir + "recordings/" + name, std::ios::binary);
    while (off + 12 <= end) {
      if (checkpoint) checkpoint();
      char header[12];
      if (!file.seekg(off).read(header, sizeof header)) break;
      const uint64_t n = uint64_t(get_u32(header)) + get_u32(header + 4);
      off += 12 + 4 * n;
      if (off > end) break;
      total += n;
      if (total >= enough) return total;
    }
  }
  return total;
}

std::array<uint8_t, 32> session_store_digest(const std::string& dir, const SessionRecordingSizes& recordings,
                                              const SessionBuildCheckpoint& checkpoint) {
  return sources(dir, recordings, checkpoint).digest;
}

namespace {

SessionStoreStats build(const std::string& dir, uint32_t k, const SessionEncode& encode,
                        const SessionRecordingSizes& recs, const SessionBuildCheckpoint& checkpoint) {
  if (k == 0 || k > 64) throw std::invalid_argument("the store key length must be in [1, 64]");
  const auto input = sources(dir, recs, checkpoint);
  std::vector<std::vector<uint32_t>> docs;
  for (const auto& [name, size] : recs) {
    if (checkpoint) checkpoint();
    auto d = read_recording(dir + "recordings/" + name, size, checkpoint);
    docs.insert(docs.end(), std::make_move_iterator(d.begin()), std::make_move_iterator(d.end()));
  }
  if (!input.trees.empty() && !encode) throw std::invalid_argument("tracked files need a tokenizer");
  for (size_t t = 0; t < input.trees.size(); ++t) {
    Fd root{::open(input.trees[t].c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)};
    for (const auto& rel : input.tracked[t].files) {
      if (checkpoint) checkpoint();
      Fd fd{open_tracked(root.value, rel)};
      struct stat st{};
      if (fd.value < 0 || ::fstat(fd.value, &st) != 0 || st.st_size >= (1 << 20) || !S_ISREG(st.st_mode))
        continue;
      std::string bytes(st.st_size, '\0');
      size_t read = 0;
      while (read < bytes.size()) {
        const auto n = ::read(fd.value, bytes.data() + read, bytes.size() - read);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        read += n;
      }
      if (read == bytes.size() && std::memchr(bytes.data(), '\0', std::min<size_t>(read, 8192)) == nullptr)
        docs.push_back(encode(bytes));
    }
  }
  // The corpus and the distinct k-grams with their most recent positions.
  std::vector<uint32_t> corpus;
  for (const auto& doc : docs) {
    if (checkpoint) checkpoint();
    if (!corpus.empty()) corpus.push_back(SessionStoreFormat::kBoundary);
    corpus.insert(corpus.end(), doc.begin(), doc.end());
  }
  std::vector<std::pair<uint64_t, uint32_t>> best;   // (hash, position), ascending position
  for (uint32_t pos = k - 1; pos < corpus.size(); ++pos) {
    if (checkpoint && pos % 65536 == 0) checkpoint();
    bool boundary = false;
    for (uint32_t i = pos - k + 1; i <= pos; ++i)
      if (corpus[i] == SessionStoreFormat::kBoundary) { boundary = true; break; }
    if (boundary) continue;
    best.emplace_back(SessionStoreFormat::kgram_hash(corpus.data() + pos - k + 1, k), pos);
  }
  if (checkpoint) {
    uint32_t compared = 0;
    std::sort(best.begin(), best.end(), [&](const auto& a, const auto& b) {
      if (++compared % 65536 == 0) checkpoint();
      return a < b;
    });
  } else {
    std::sort(best.begin(), best.end());
  }
  // Compact in place, keeping the last position for each hash.
  size_t distinct = 0, visited = 0;
  for (const auto& hp : best) {
    if (checkpoint && ++visited % 65536 == 0) checkpoint();
    if (distinct && best[distinct - 1].first == hp.first) best[distinct - 1].second = hp.second;
    else best[distinct++] = hp;
  }
  best.resize(distinct);
  uint64_t bucket_count = SessionStoreFormat::kMinBuckets;
  while (bucket_count * SessionStoreFormat::kCap < distinct) bucket_count *= 2;
  // The store file: header, ids, then the bucket pages in 8 passes by bucket range.
  const uint64_t buckets_offset = (SessionStoreFormat::kPage + 4ull * corpus.size() + SessionStoreFormat::kPage - 1) /
                                  SessionStoreFormat::kPage * SessionStoreFormat::kPage;
  const std::string tmp = dir + "store.ngs.tmp";
  Fd fd{::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600)};
  if (fd.value < 0) throw std::runtime_error("cannot write '" + tmp + "': " + std::strerror(errno));
  SessionStoreStats stats;
  stats.k = k;
  stats.id_words = corpus.size();
  stats.vocab_id = dir.substr(dir.size() - 17, 16);
  stats.bucket_count = bucket_count;
  stats.docs = static_cast<uint32_t>(docs.size());
  stats.build_day = static_cast<uint32_t>(std::time(nullptr) / 86400);
  stats.digest = input.digest;
  std::string header(SessionStoreFormat::kPage, '\0');
  std::memcpy(header.data(), kStoreMagic, 8);
  put_u32_at(header, 8, SessionStoreFormat::kVersion);
  put_u32_at(header, 12, k);
  std::memcpy(header.data() + 16, stats.vocab_id.data(), 16);
  put_u64_at(header, 32, stats.id_words);
  put_u64_at(header, 40, bucket_count);
  put_u64_at(header, 48, SessionStoreFormat::kPage);
  put_u64_at(header, 56, buckets_offset);
  std::memcpy(header.data() + 64, stats.digest.data(), 32);
  put_u32_at(header, 96, stats.build_day);
  put_u32_at(header, 100, 0);   // dropped, patched after the passes
  put_u32_at(header, 104, stats.docs);
  if (checkpoint) checkpoint();
  if (::write(fd.value, header.data(), header.size()) != static_cast<ssize_t>(header.size()))
    throw std::runtime_error("cannot write '" + tmp + "': " + std::strerror(errno));
  std::string ids_bytes(4 * 65536, '\0');
  for (size_t i = 0; i < corpus.size();) {
    if (checkpoint) checkpoint();
    const size_t start = i;
    const size_t end = std::min(corpus.size(), start + 65536);
    for (; i < end; ++i)
      for (int b = 0; b < 4; ++b) ids_bytes[4 * (i - start) + b] = char((corpus[i] >> (8 * b)) & 0xFF);
    const size_t bytes = 4 * (end - start);
    if (::write(fd.value, ids_bytes.data(), bytes) != static_cast<ssize_t>(bytes))
      throw std::runtime_error("cannot write '" + tmp + "': " + std::strerror(errno));
  }
  const uint64_t pad = buckets_offset - SessionStoreFormat::kPage - 4ull * corpus.size();
  if (pad > 0 && ::write(fd.value, std::string(pad, '\0').data(), pad) != static_cast<ssize_t>(pad))
    throw std::runtime_error("cannot write '" + tmp + "': " + std::strerror(errno));
  constexpr int kPasses = 8;
  for (int pass = 0; pass < kPasses; ++pass) {
    const uint64_t lo = bucket_count * pass / kPasses, hi = bucket_count * (pass + 1) / kPasses;
    std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint32_t>>> by_bucket;   // fp, pos
    for (const auto& hp : best) {
      if (checkpoint && ++visited % 65536 == 0) checkpoint();
      const uint64_t b = SessionStoreFormat::bucket_of(hp.first, bucket_count);
      if (b < lo || b >= hi) continue;
      by_bucket[b].emplace_back(SessionStoreFormat::fingerprint(hp.first), hp.second);
    }
    std::string page(SessionStoreFormat::kPage, '\0');
    for (uint64_t b = lo; b < hi; ++b) {
      if (checkpoint) checkpoint();
      auto& entries = by_bucket[b];
      std::sort(entries.begin(), entries.end(), [](const auto& x, const auto& y) { return x.second < y.second; });
      if (entries.size() > SessionStoreFormat::kCap) {
        stats.dropped += static_cast<uint32_t>(entries.size() - SessionStoreFormat::kCap);
        entries.erase(entries.begin(), entries.end() - SessionStoreFormat::kCap);
      }
      std::fill(page.begin(), page.end(), '\0');
      for (size_t i = 0; i < entries.size(); ++i) {
        for (int j = 0; j < 4; ++j) page[8 * i + j] = char((entries[i].first >> (8 * j)) & 0xFF);
        for (int j = 0; j < 4; ++j) page[8 * i + 4 + j] = char((entries[i].second >> (8 * j)) & 0xFF);
      }
      for (int j = 0; j < 4; ++j) page[8 * 511 + j] = char((entries.size() >> (8 * j)) & 0xFF);
      if (::write(fd.value, page.data(), page.size()) != static_cast<ssize_t>(page.size()))
        throw std::runtime_error("cannot write '" + tmp + "': " + std::strerror(errno));
    }
  }
  if (checkpoint) checkpoint();
  std::string dropped(4, '\0');
  put_u32_at(dropped, 0, stats.dropped);
  if (::pwrite(fd.value, dropped.data(), dropped.size(), 100) != static_cast<ssize_t>(dropped.size()))
    throw std::runtime_error("cannot write '" + tmp + "': " + std::strerror(errno));
  std::filesystem::rename(tmp, dir + "store.ngs");
  return stats;
}

}  // namespace

SessionStoreStats session_store_build(const std::string& dir, uint32_t k, const SessionEncode& encode) {
  const std::string path = dir + "lock";
  Fd fd{::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600)};
  if (fd.value < 0) throw std::runtime_error("cannot open '" + path + "': " + std::strerror(errno));
  if (::flock(fd.value, LOCK_EX | LOCK_NB) != 0)
    throw std::runtime_error("'" + dir + "' is held by a server or another build; stop the server first");
  try {
    return build(dir, k, encode, trim_recordings(dir, {}), {});
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove(dir + "store.ngs.tmp", ec);
    throw;
  }
}

std::optional<SessionRecordingSizes> session_store_rebuild(const std::string& dir, uint32_t k,
    const SessionEncode& encode, const SessionBuildCheckpoint& checkpoint) {
  const std::string path = dir + "build.lock";
  Fd fd{::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600)};
  if (fd.value < 0) throw std::runtime_error("cannot open '" + path + "': " + std::strerror(errno));
  if (::flock(fd.value, LOCK_EX | LOCK_NB) != 0) {
    if (errno == EWOULDBLOCK) return {};
    throw std::runtime_error("cannot lock '" + path + "': " + std::strerror(errno));
  }
  try {
    auto recs = trim_recordings(dir, checkpoint);
    build(dir, k, encode, recs, checkpoint);
    return recs;
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove(dir + "store.ngs.tmp", ec);
    throw;
  }
}

std::vector<std::string> store_trees(const std::string& dir) {
  std::error_code ec;
  if (!std::filesystem::exists(dir + "trees", ec)) return {};
  auto lines = split_lines(slurp(dir + "trees"));
  lines.erase(std::remove_if(lines.begin(), lines.end(), [](const std::string& s) { return s.empty(); }),
              lines.end());
  return lines;
}

void store_add_tree(const std::string& dir, const std::string& tree) {
  const std::string abs = std::filesystem::absolute(tree).string();
  const std::string inside = git(abs, "rev-parse --is-inside-work-tree");
  if (inside.find("true") != 0)
    throw std::runtime_error("the store reads tracked files only; run it on a git work tree: " + tree);
  auto trees = store_trees(dir);
  if (std::find(trees.begin(), trees.end(), abs) != trees.end()) return;
  trees.push_back(abs);
  std::ofstream f(dir + "trees", std::ios::trunc);
  for (const auto& t : trees) f << t << '\n';
}

void store_drop_tree(const std::string& dir, const std::string& tree) {
  const std::string abs = std::filesystem::absolute(tree).string();
  auto trees = store_trees(dir);
  const auto it = std::find(trees.begin(), trees.end(), abs);
  if (it == trees.end()) throw std::runtime_error("not a named tree: " + tree);
  trees.erase(it);
  std::ofstream f(dir + "trees", std::ios::trunc);
  for (const auto& t : trees) f << t << '\n';
}

void store_forget(const std::string& dir) {
  const int lock_fd = ::open((dir + "lock").c_str(), O_RDWR | O_CREAT, 0600);
  if (lock_fd < 0) throw std::runtime_error("cannot open '" + dir + "lock': " + std::strerror(errno));
  if (::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
    ::close(lock_fd);
    throw std::runtime_error("a server holds '" + dir + "'; stop the server first");
  }
  std::error_code ec;
  std::filesystem::remove_all(dir + "recordings", ec);
  std::filesystem::create_directories(dir + "recordings", ec);
  std::filesystem::remove(dir + "trees", ec);
  std::filesystem::remove(dir + "store.ngs", ec);
  std::filesystem::remove(dir + "store.ngs.tmp", ec);
  std::filesystem::remove(dir + "build.lock", ec);
  ::flock(lock_fd, LOCK_UN);
  ::close(lock_fd);
}

SessionStoreStatus session_store_status(const std::string& dir) {
  SessionStoreStatus s;
  std::error_code ec;
  for (const auto& r : recording_files(dir)) {
    const std::string path = dir + "recordings/" + r;
    const std::string data = slurp(path);
    s.sessions += 1;
    s.recording_bytes += std::filesystem::file_size(path);
    if (data.size() >= SessionRecord::kHeaderBytes) {
      const uint32_t day = get_u32(data.data() + 28);
      if (s.sessions == 1 || day < s.oldest_day) s.oldest_day = day;
      if (day > s.newest_day) s.newest_day = day;
      size_t off = SessionRecord::kHeaderBytes;
      while (off + 12 <= data.size()) {
        s.recording_ids += get_u32(data.data() + off) + get_u32(data.data() + off + 4);
        off += 12 + 4ull * (get_u32(data.data() + off) + get_u32(data.data() + off + 4));
      }
    }
  }
  s.trees = store_trees(dir);
  const std::string store = dir + "store.ngs";
  if (std::filesystem::exists(store, ec)) {
    const std::string data = slurp(store);
    if (data.size() >= SessionStoreFormat::kPage && std::memcmp(data.data(), kStoreMagic, 8) == 0) {
      s.has_store = true;
      s.store_bytes = data.size();
      s.store.k = get_u32(data.data() + 12);
      s.store.vocab_id.assign(data, 16, 16);
      s.store.id_words = get_u64(data.data() + 32);
      s.store.bucket_count = get_u64(data.data() + 40);
      std::memcpy(s.store.digest.data(), data.data() + 64, 32);
      s.store.build_day = get_u32(data.data() + 96);
      s.store.dropped = get_u32(data.data() + 100);
      s.store.docs = get_u32(data.data() + 104);
    }
  }
  const int lock_fd = ::open((dir + "lock").c_str(), O_RDWR | O_CREAT, 0600);
  if (lock_fd >= 0) {
    s.lock_held = ::flock(lock_fd, LOCK_EX | LOCK_NB) != 0;
    if (!s.lock_held) ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
  }
  return s;
}

}  // namespace server
