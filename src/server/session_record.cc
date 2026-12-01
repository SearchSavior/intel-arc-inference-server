#include "server/session_record.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <system_error>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "server/sha256.h"

namespace server {
namespace {

constexpr char kRecMagic[8] = {'B', '7', '0', 'R', 'E', 'C', '0', '1'};
constexpr uint32_t kRecVersion = 1;

void put_u32(std::string& out, uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(char((v >> (8 * i)) & 0xFF));
}

void put_u32_at(std::string& out, size_t at, uint32_t v) {
  for (int i = 0; i < 4; ++i) out[at + i] = char((v >> (8 * i)) & 0xFF);
}

void make_dir(const std::string& path, const char* flag) {
  std::error_code ec;
  std::filesystem::create_directories(path, ec);
  if (ec || ::chmod(path.c_str(), 0700) != 0)
    throw std::runtime_error("cannot use the session directory '" + path + "': " +
                             (ec ? ec.message() : std::strerror(errno)) + "; " + flag +
                             " needs a writable cache directory (set XDG_CACHE_HOME) or drop the flag");
}

int open_file(const std::string& path, int flags, const char* flag = "--session-record") {
  const int fd = ::open(path.c_str(), flags | O_CLOEXEC, 0600);
  if (fd < 0)
    throw std::runtime_error("cannot write '" + path + "': " + std::strerror(errno) +
                             "; " + flag + " needs a writable cache directory (set XDG_CACHE_HOME) or drop the flag");
  return fd;
}

std::string timestamp_name() {
  const std::time_t t = std::time(nullptr);
  std::tm tm{};
  gmtime_r(&t, &tm);
  char buf[48];
  std::snprintf(buf, sizeof buf, "%04d%02d%02d-%02d%02d%02d-%d", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                tm.tm_hour, tm.tm_min, tm.tm_sec, static_cast<int>(::getpid()));
  return buf;
}

}  // namespace

std::string SessionRecord::vocab_id(const std::string& tokenizer_json_path) {
  std::ifstream input(tokenizer_json_path);
  if (!input) throw std::runtime_error("cannot open '" + tokenizer_json_path + "'");
  const nlohmann::json j = nlohmann::json::parse(input, nullptr, false);
  if (!j.is_object() || !j.contains("model") || !j.at("model").is_object() ||
      !j.at("model").contains("vocab") || !j.at("model").at("vocab").is_object())
    throw std::runtime_error("'" + tokenizer_json_path + "' has no model.vocab");
  std::string canonical;
  for (const auto& kv : j.at("model").at("vocab").items()) {
    const std::string& bytes = kv.key();
    put_u32(canonical, static_cast<uint32_t>(bytes.size()));
    put_u32(canonical, kv.value().get<uint32_t>());
    canonical += bytes;
  }
  std::vector<std::pair<uint32_t, const nlohmann::json*>> added;
  if (j.contains("added_tokens") && j.at("added_tokens").is_array())
    for (const auto& a : j.at("added_tokens"))
      if (a.is_object() && a.contains("id") && a.contains("content"))
        added.emplace_back(a.at("id").get<uint32_t>(), &a);
  std::sort(added.begin(), added.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
  for (const auto& [id, a] : added) {
    const std::string content = a->at("content").get<std::string>();
    put_u32(canonical, id);
    put_u32(canonical, static_cast<uint32_t>(content.size()));
    canonical.push_back(char(a->value("special", false) ? 1 : 0));
    canonical += content;
  }
  return sha256_hex(canonical.data(), canonical.size()).substr(0, 16);
}

std::string SessionRecord::store_dir(const std::string& vocab_id) {
  const char* xdg = std::getenv("XDG_CACHE_HOME");
  std::string base = xdg != nullptr && *xdg != '\0' ? xdg : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/.cache";
  return base + "/b70/session-lookup/" + vocab_id + "/";
}

SessionDirectory::SessionDirectory(const std::string& vocab, const char* flag)
    : dir_(SessionRecord::store_dir(vocab)) {
  make_dir(dir_, flag);
  make_dir(dir_ + "recordings", flag);
  fd_ = open_file(dir_ + "lock", O_RDWR | O_CREAT, flag);
  if (::flock(fd_, LOCK_SH) != 0) {
    const int error = errno;
    ::close(fd_);
    throw std::runtime_error("cannot lock '" + dir_ + "lock': " + std::strerror(error));
  }
}

SessionDirectory::~SessionDirectory() { ::close(fd_); }

SessionRecord::SessionRecord(std::string vocab_id, std::string model_name)
    : directory_(vocab_id, "--session-record") {
  const std::string readme = dir() + "README";
  if (!std::filesystem::exists(readme)) {
    const int fd = open_file(readme, O_WRONLY | O_CREAT | O_TRUNC);
    const std::string text =
        "Session recordings: the token ids of finished requests served with --session-record, one file per server\n"
        "run under recordings/ (the prompt's new part and the output - they decode back to the text, including\n"
        "anything a tool printed). One directory per vocabulary; the models that share a vocabulary share it.\n"
        "Nothing here leaves the machine; deleting this directory loses only speed (b70-lookup forget does it).\n";
    if (::write(fd, text.data(), text.size()) != static_cast<ssize_t>(text.size())) {
      const int e = errno;
      ::close(fd);
      throw std::runtime_error("cannot write '" + readme + "': " + std::strerror(e));
    }
    ::close(fd);
  }
  const std::string file = dir() + "recordings/" + timestamp_name() + ".ids";
  fd_ = open_file(file, O_WRONLY | O_CREAT | O_APPEND);
  if (::flock(fd_, LOCK_SH) != 0) {
    const int error = errno;
    ::close(fd_);
    throw std::runtime_error("cannot lock '" + file + "': " + std::strerror(error));
  }
  std::string header(kHeaderBytes, '\0');
  std::memcpy(header.data(), kRecMagic, 8);
  put_u32_at(header, 8, kRecVersion);
  std::memcpy(header.data() + 12, vocab_id.data(), 16);
  put_u32_at(header, 28, static_cast<uint32_t>(std::time(nullptr) / 86400));
  const size_t name = std::min(model_name.size(), size_t(224));
  std::memcpy(header.data() + 32, model_name.data(), name);
  if (::write(fd_, header.data(), header.size()) != static_cast<ssize_t>(header.size())) {
    const int error = errno;
    ::close(fd_);
    throw std::runtime_error("cannot write '" + file + "': " + std::strerror(error));
  }
}

SessionRecord::~SessionRecord() { if (fd_ >= 0) ::close(fd_); }

void SessionRecord::record(const std::vector<uint32_t>& prompt_ids, const std::vector<uint32_t>& out_ids) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (fd_ < 0) return;
  size_t cut = 0;
  for (const auto& seq : history_) {
    size_t n = 0;
    while (n < prompt_ids.size() && n < seq.size() && prompt_ids[n] == seq[n]) ++n;
    cut = std::max(cut, n);
  }
  if (cut > kContextIds) cut -= kContextIds;
  else cut = 0;
  std::string rec;
  put_u32(rec, static_cast<uint32_t>(prompt_ids.size() - cut));
  put_u32(rec, static_cast<uint32_t>(out_ids.size()));
  put_u32(rec, static_cast<uint32_t>(std::time(nullptr) / 86400));
  for (size_t i = cut; i < prompt_ids.size(); ++i) put_u32(rec, prompt_ids[i]);
  for (const uint32_t id : out_ids) put_u32(rec, id);
  const ssize_t written = ::write(fd_, rec.data(), rec.size());
  if (written != static_cast<ssize_t>(rec.size())) {
    const int error = written < 0 ? errno : ENOSPC;
    if (written > 0) {
      const off_t end = ::lseek(fd_, 0, SEEK_CUR);
      if (end < written || ::ftruncate(fd_, end - written) != 0) {
        ::close(fd_);
        fd_ = -1;  // keep the incomplete record at the end of the file
      }
    }
    throw std::runtime_error("cannot append to the session recording: " + std::string(std::strerror(error)));
  }
  std::vector<uint32_t> seq(prompt_ids);
  seq.insert(seq.end(), out_ids.begin(), out_ids.end());
  history_.push_back(std::move(seq));
  if (history_.size() > kKeepRequests) history_.pop_front();
}

size_t SessionRecord::sessions() const {
  size_t n = 0;
  std::error_code ec;
  for (const auto& e : std::filesystem::directory_iterator(dir() + "recordings", ec))
    if (e.path().extension() == ".ids") ++n;
  return n;
}

uint64_t SessionRecord::recording_bytes() const {
  uint64_t total = 0;
  std::error_code ec;
  for (const auto& e : std::filesystem::directory_iterator(dir() + "recordings", ec))
    if (e.path().extension() == ".ids") total += e.file_size(ec);
  return total;
}

}  // namespace server
