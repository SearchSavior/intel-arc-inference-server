#pragma once
// The session store's builder and the b70-lookup helpers, host only. Builds <dir>/store.ngs from the recordings
// and the named trees, in exactly the format tools/spec/session_store.py writes (the byte reference; the test
// checks the two identical on the same sources). Pure host code; tested by tests/server/session_store_build_test.cc.
//
// The store file: a 4 KiB header (magic "B70NGS01", version, k, the vocabulary id, id_words, bucket_count, the
// section offsets, the sources' digest, the build day, the dropped count, the document count), the ids section
// (the corpus as u32, documents separated by 0xFFFFFFFF, oldest recording first, trees last), and bucket_count
// 4 KiB pages of 512 {u32 fingerprint, u32 position} slots - one entry per distinct k-gram at its most recent
// occurrence, entries sorted by position, slot 511 holding the count; a bucket keeps at most 409 entries, its
// most recent. The k-gram hash and bucket follow the reference: h = product-style fold over the k ids with
// BASE = 0x9E3779B97F4A7C15 | 1, murmur3 finalizer, bucket = (h * bucket_count) >> 64, fingerprint = h & 0xFFFFFFFF.
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace server {

struct SessionStoreFormat {
  static constexpr uint32_t kVersion = 1;
  static constexpr uint32_t kPage = 4096;
  static constexpr uint32_t kCap = 409;                 // a bucket page's kept entries (~80 % of 512)
  static constexpr uint32_t kMinBuckets = 1024;
  static constexpr uint32_t kBoundary = 0xFFFFFFFFu;
  static constexpr uint64_t kCapBytes = 256ull << 20;   // the recordings' fixed cap, oldest files first
  static uint64_t kgram_hash(const uint32_t* ids, uint32_t k);
  static uint64_t bucket_of(uint64_t h, uint64_t bucket_count) {
    return static_cast<uint64_t>((static_cast<unsigned __uint128_t>(h) * bucket_count) >> 64);
  }
  static uint32_t fingerprint(uint64_t h) { return static_cast<uint32_t>(h & 0xFFFFFFFFu); }
};

struct SessionStoreStats {
  uint64_t id_words = 0;
  uint64_t bucket_count = 0;
  uint32_t dropped = 0;
  uint32_t docs = 0;
  uint32_t build_day = 0;
  uint32_t k = 0;
  std::string vocab_id;                                 // 16 hex digits
  std::array<uint8_t, 32> digest{};
};

// Tokenizes one tree file's text (tok::Tokenizer::encode(_, false)); empty when the store has no trees.
using SessionEncode = std::function<std::vector<uint32_t>(const std::string&)>;

// Builds <dir>/store.ngs: the recordings (oldest first, the oldest files beyond the 256 MiB cap deleted first)
// and the trees named in <dir>/trees (tracked files only, < 1 MiB, no NUL in the first 8 KiB, working-tree
// contents, tokenized raw), in 8 passes by bucket range. Writes store.ngs.tmp and renames it into place under the
// exclusive lock (refused while a server or another build holds the directory). Returns the header's fields.
// Throws std::runtime_error on I/O errors and on a held lock.
SessionStoreStats session_store_build(const std::string& dir, uint32_t k, const SessionEncode& encode);

// A snapshot of recording file sizes, in recording order. Growth after the snapshot belongs to the next rebuild.
using SessionRecordingSizes = std::map<std::string, uint64_t>;
using SessionBuildCheckpoint = std::function<void()>;
SessionRecordingSizes session_recording_sizes(const std::string& dir);
uint64_t session_recording_ids_since(const std::string& dir, const SessionRecordingSizes& before,
                                     const SessionRecordingSizes& after, uint64_t enough,
                                     const SessionBuildCheckpoint& checkpoint);
std::array<uint8_t, 32> session_store_digest(const std::string& dir, const SessionRecordingSizes& recordings,
                                              const SessionBuildCheckpoint& checkpoint);

// The server already holds the shared directory lock. This takes a separate builder lock, returning none if
// another server is building the same vocabulary. The returned sizes are the recordings used by the build.
std::optional<SessionRecordingSizes> session_store_rebuild(const std::string& dir, uint32_t k,
    const SessionEncode& encode, const SessionBuildCheckpoint& checkpoint);

// The `trees` file's lines (the named work trees, one absolute path a line).
std::vector<std::string> store_trees(const std::string& dir);
// Appends DIR (absolute) to the trees file; refused for a directory that is not a git work tree.
void store_add_tree(const std::string& dir, const std::string& tree);
void store_drop_tree(const std::string& dir, const std::string& tree);
// Deletes the recordings, the trees list and the store; refused while a server holds the directory.
void store_forget(const std::string& dir);

// status: the recordings (sessions, ids, bytes, oldest and newest day) and the store header, if present.
struct SessionStoreStatus {
  size_t sessions = 0;
  uint64_t recording_ids = 0;
  uint64_t recording_bytes = 0;
  uint32_t oldest_day = 0, newest_day = 0;
  std::vector<std::string> trees;
  bool has_store = false;
  SessionStoreStats store;
  uint64_t store_bytes = 0;
  bool lock_held = false;      // a server (or another build) holds the directory
};
SessionStoreStatus session_store_status(const std::string& dir);

}  // namespace server
