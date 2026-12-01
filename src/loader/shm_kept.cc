#include "loader/shm_kept.h"

#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace loader {
namespace {

constexpr size_t kPage = size_t(2) << 20;               // the header and every range's alignment
constexpr uint64_t kWhole = 0x454C4F4857454C50ull;      // "PLEWHOLE" (the PLE table's first files): written last

size_t round_page(size_t b) { return (b + kPage - 1) / kPage * kPage; }

std::vector<size_t> layout(const std::vector<size_t>& ranges, size_t* total) {
  std::vector<size_t> off;
  size_t o = kPage;   // the header's page
  for (size_t r : ranges) {
    off.push_back(o);
    o += round_page(r);
  }
  *total = o;
  return off;
}

// The header page's words: the stamp's length, the stamp, the count, kWhole.
bool whole(int fd, size_t bytes, const std::vector<uint64_t>& stamp, uint64_t* count) {
  struct stat fs {};
  if (::fstat(fd, &fs) != 0 || size_t(fs.st_size) != bytes) return false;
  std::vector<uint64_t> head(stamp.size() + 3);
  const ssize_t n = ::pread(fd, head.data(), head.size() * 8, 0);
  if (n != ssize_t(head.size() * 8) || head[0] != stamp.size() || head.back() != kWhole ||
      !std::equal(stamp.begin(), stamp.end(), head.begin() + 1))
    return false;
  if (count) *count = head[stamp.size() + 1];
  return true;
}

}  // namespace

uint64_t fnv1a(const std::string& s) {
  uint64_t x = 0xcbf29ce484222325ull;
  for (unsigned char c : s) x = (x ^ c) * 0x100000001b3ull;
  return x;
}

std::string hex64(uint64_t x) {
  char hex[17];
  std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(x));
  return hex;
}

FileId file_id(const std::string& path) {
  struct stat fs {};
  if (::stat(path.c_str(), &fs) != 0) throw std::runtime_error(path + ": " + std::strerror(errno));
  return {path, uint64_t(fs.st_size), uint64_t(fs.st_mtim.tv_sec) * 1000000000ull + uint64_t(fs.st_mtim.tv_nsec),
          uint64_t(fs.st_ino)};
}

ShmKept::~ShmKept() {
  if (base) ::munmap(base, bytes);
  if (fd >= 0) ::close(fd);
  if (!tmp.empty()) ::unlink(tmp.c_str());   // never published: no partial file stays
}

void ShmKept::publish(uint64_t n) {
  std::vector<uint64_t> head = {stamp.size()};
  head.insert(head.end(), stamp.begin(), stamp.end());
  head.insert(head.end(), {n, kWhole});
  std::memcpy(base, head.data(), head.size() * 8);
  if (::rename(tmp.c_str(), path.c_str()) != 0)
    throw std::runtime_error("--keep-ple-experts-in-ram-between-runs: cannot rename " + tmp + " to " + path + ": " +
                             std::strerror(errno));
  tmp.clear();
  count = n;
}

std::unique_ptr<ShmKept> shm_keep(const std::string& dir, const std::string& name, const std::string& family,
                                  const std::vector<uint64_t>& stamp, const std::vector<size_t>& ranges,
                                  std::string* why) {
  auto k = std::make_unique<ShmKept>();
  k->path = dir + "/" + name;
  k->stamp = stamp;
  k->offsets = layout(ranges, &k->bytes);
  const auto fail = [&](const std::string& what) {
    if (why) *why = what + ": " + std::strerror(errno);
    return nullptr;
  };
  k->fd = ::open(k->path.c_str(), O_RDWR | O_CLOEXEC);
  if (k->fd >= 0 && whole(k->fd, k->bytes, k->stamp, &k->count)) {
    k->attached = true;
  } else {
    if (k->fd >= 0) ::close(k->fd);
    // The family's published files (another stamp: the files or the layout changed) and "<file>.<pid>" of a run that
    // died before publishing: their pages are freed.
    if (DIR* dd = ::opendir(dir.c_str())) {
      while (const dirent* e = ::readdir(dd)) {
        const std::string f = e->d_name;
        if (f.compare(0, family.size(), family) != 0) continue;
        const size_t dot = f.rfind('.');
        const long pid = dot == std::string::npos ? 0 : std::strtol(f.c_str() + dot + 1, nullptr, 10);
        if (pid <= 0 || (::kill(pid_t(pid), 0) != 0 && errno == ESRCH)) ::unlink((dir + "/" + f).c_str());
      }
      ::closedir(dd);
    }
    k->tmp = k->path + "." + std::to_string(::getpid());
    k->fd = ::open(k->tmp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (k->fd < 0) {
      k->tmp.clear();
      return fail("cannot create " + k->path + "." + std::to_string(::getpid()));
    }
    if (const int e = ::posix_fallocate(k->fd, 0, off_t(k->bytes)); e != 0) {
      errno = e;
      return fail(std::to_string(k->bytes) + " B do not fit " + dir + " (other b70-* files there, or a smaller tmpfs)");
    }
  }
  void* p = ::mmap(nullptr, k->bytes, PROT_READ | PROT_WRITE, MAP_SHARED, k->fd, 0);
  if (p == MAP_FAILED) return fail("cannot map " + k->path);
  k->base = static_cast<uint8_t*>(p);
  return k;
}

size_t shm_kept_bytes(const std::string& dir, const std::string& name, const std::vector<uint64_t>& stamp,
                      const std::vector<size_t>& ranges) {
  const int fd = ::open((dir + "/" + name).c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return 0;
  size_t bytes = 0;
  layout(ranges, &bytes);
  const bool ok = whole(fd, bytes, stamp, nullptr);
  ::close(fd);
  return ok ? bytes : 0;
}

}  // namespace loader
