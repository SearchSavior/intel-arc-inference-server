#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// --keep-ple-experts-in-ram-between-runs: data a load builds (Qwen3.8-Flash-Next's PLE table, its experts' host
// mirrors) in one file under /dev/shm - tmpfs, RAM that outlives the process - so the next run maps it instead of
// reading and building it again. The file: a 2 MiB header, then every range at a 2 MiB boundary. The header holds the
// stamp (the caller's words: what the bytes were built from and their layout) and a count the publishing run leaves (the
// PLE table: the rows it compared). A new file is written as "<name>.<pid>" and renamed into place by publish() once its
// ranges are filled, so a file under a name is always whole. `rm /dev/shm/b70-*` gives the memory back.
namespace loader {

struct ShmKept {
  ShmKept() = default;
  ShmKept(const ShmKept&) = delete;
  ShmKept& operator=(const ShmKept&) = delete;
  ~ShmKept();                      // unmaps and closes (a file under its final name stays)
  uint8_t* range(uint32_t r) const { return base + offsets.at(r); }
  void publish(uint64_t count);    // the header written, the file renamed to `path`
  std::string path;
  bool attached = false;           // true: a whole file from an earlier run (its ranges are filled)
  uint64_t count = 0;              // attached: the publishing run's count
  std::vector<size_t> offsets;     // each range's byte offset in the file
  std::vector<uint64_t> stamp;
  uint8_t* base = nullptr;
  size_t bytes = 0;                // the file's
  int fd = -1;
  std::string tmp;                 // a new file's name until publish()
};

// `dir`/`name`, mapped read-write (the device import binds the pages writable; nothing writes an attached file): the
// whole one with `stamp` and `ranges` (attached), else a new one, allocated in full, after removing every published
// file whose name starts with `family` (the same data built for another stamp) and the unpublished files of runs that
// died.
// Null, with the reason in `why`, when the directory cannot hold it: the caller loads as without the flag.
std::unique_ptr<ShmKept> shm_keep(const std::string& dir, const std::string& name, const std::string& family,
                                  const std::vector<uint64_t>& stamp, const std::vector<size_t>& ranges,
                                  std::string* why = nullptr);
// The bytes of the whole file `dir`/`name` with `stamp` and `ranges`, 0 when there is none.
size_t shm_kept_bytes(const std::string& dir, const std::string& name, const std::vector<uint64_t>& stamp,
                      const std::vector<size_t>& ranges);

// A file as stat() sees it through the snapshot's symlinks: what a re-download or a new file changes.
struct FileId {
  std::string path;
  uint64_t size, mtime_ns, inode;
};
FileId file_id(const std::string& path);   // throws naming the file when stat() fails
uint64_t fnv1a(const std::string& s);       // FNV-1a 64, the names' and stamps' hash
std::string hex64(uint64_t x);              // 16 hex digits

}  // namespace loader
