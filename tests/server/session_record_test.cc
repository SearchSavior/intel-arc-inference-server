// --session-record (server::SessionRecord), host only: the directory and file modes, the vocabulary id (the
// same 16 hex digits the Python reference builder computes), the records a multi-turn session, a hang-up and two
// requests at once give, byte for byte, the cut against the last 8 requests, the shared lock, and that a server
// without the flag records nothing.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include "check.h"
#include "server/server.h"
#include "server/session_record.h"

namespace {

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

uint32_t get_u32(const std::string& s, size_t at) {
  return uint32_t(uint8_t(s[at])) | uint32_t(uint8_t(s[at + 1])) << 8 | uint32_t(uint8_t(s[at + 2])) << 16 |
         uint32_t(uint8_t(s[at + 3])) << 24;
}

std::string tmp_dir() {
  char tmpl[] = "/tmp/session_record_test-XXXXXX";
  const char* d = mkdtemp(tmpl);
  CHECK(d != nullptr);
  return d;
}

mode_t mode_of(const std::string& path) {
  struct stat st{};
  CHECK(::stat(path.c_str(), &st) == 0);
  return st.st_mode & 0777;
}

// The tiny tokenizer.json the Python reference test hashes to ba4baead3835e2e8.
void write_tiny_tokenizer(const std::string& dir) {
  std::ofstream f(dir + "/tokenizer.json");
  f << R"({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2, "\n": 3, "é": 4}}, )"
       R"("added_tokens": [{"id": 100, "content": "<s>", "special": true}, )"
       R"({"id": 101, "content": "</s>", "special": true}]})";
}

void test_vocab_id_matches_the_reference() {
  const std::string d = tmp_dir();
  write_tiny_tokenizer(d);
  CHECK_EQ(server::SessionRecord::vocab_id(d + "/tokenizer.json"), "ba4baead3835e2e8");
}

void test_directory_modes_and_header() {
  const std::string base = tmp_dir();
  setenv("XDG_CACHE_HOME", base.c_str(), 1);
  {
    server::SessionRecord rec("0123456789abcdef", "test-model");
    const std::string dir = server::SessionRecord::store_dir("0123456789abcdef");
    CHECK_EQ(dir, base + "/b70/session-lookup/0123456789abcdef/");
    CHECK_EQ(mode_of(dir), mode_t(0700));
    CHECK_EQ(mode_of(dir + "recordings"), mode_t(0700));
    CHECK_EQ(mode_of(dir + "README"), mode_t(0600));
    CHECK_EQ(mode_of(dir + "lock"), mode_t(0600));
    CHECK(rec.sessions() == 1u);
    // one recording file, 0600, with the 4 KiB header
    std::string file;
    for (const auto& e : std::filesystem::directory_iterator(dir + "recordings"))
      if (e.path().extension() == ".ids") file = e.path().string();
    CHECK(!file.empty());
    CHECK_EQ(mode_of(file), mode_t(0600));
    const std::string data = slurp(file);
    CHECK(data.size() == 4096u);
    CHECK(data.compare(0, 8, "B70REC01") == 0);
    CHECK_EQ(get_u32(data, 8), 1u);
    CHECK(data.compare(12, 16, "0123456789abcdef") == 0);
    CHECK(data.compare(32, 10, "test-model") == 0);
    CHECK(rec.recording_bytes() == 4096);
    // the shared lock is held: an exclusive lock on the same file from another open fails
    const int fd = ::open((dir + "lock").c_str(), O_RDWR);
    CHECK(fd >= 0);
    CHECK(::flock(fd, LOCK_EX | LOCK_NB) != 0);
    ::close(fd);
    // a second recorder on the same directory takes the shared lock fine (two servers, one directory; separate
    // processes get separate files by pid, so here it appends to the same one)
    server::SessionRecord rec2("0123456789abcdef", "test-model");
    CHECK(rec2.sessions() >= 1u);
  }
  unsetenv("XDG_CACHE_HOME");
}

void test_records_byte_for_byte() {
  const std::string base = tmp_dir();
  setenv("XDG_CACHE_HOME", base.c_str(), 1);
  std::string file;
  {
    server::SessionRecord rec("0123456789abcdef", "m");
    // turn 1: a prompt of 100 ids, a 2-id output
    std::vector<uint32_t> p1(100);
    for (uint32_t i = 0; i < 100; ++i) p1[i] = i;
    rec.record(p1, {500, 501});
    // turn 2: the prompt re-sent plus the last output and one new id; the cut is the longest common prefix
    // with turn 1 (102 ids) less 64 = 38, so 65 new prompt ids
    std::vector<uint32_t> p2 = p1;
    p2.push_back(500);
    p2.push_back(501);
    p2.push_back(900);
    rec.record(p2, {502});
    // a hang-up: recorded with the ids it generated
    std::vector<uint32_t> p3 = p2;
    p3.push_back(502);
    p3.push_back(901);
    rec.record(p3, {503, 504, 505});
    for (const auto& e : std::filesystem::directory_iterator(rec.dir() + "recordings"))
      if (e.path().extension() == ".ids") file = e.path().string();
  }
  unsetenv("XDG_CACHE_HOME");
  const std::string data = slurp(file);
  CHECK(data.size() > 4096u);
  size_t off = 4096;
  // record 1: 100 prompt ids + 2 output ids
  CHECK_EQ(get_u32(data, off), 100u);
  CHECK_EQ(get_u32(data, off + 4), 2u);
  off += 12 + 4 * 102;
  // record 2: 65 new prompt ids (from 38) + 1 output id
  CHECK_EQ(get_u32(data, off), 65u);
  CHECK_EQ(get_u32(data, off + 4), 1u);
  CHECK_EQ(get_u32(data, off + 12), 38u);   // the first recorded prompt id
  off += 12 + 4 * 66;
  // record 3: turn 3's prompt shares 104 ids with turn 2's prompt+output -> cut 40, 65 new ids
  CHECK_EQ(get_u32(data, off), 65u);
  CHECK_EQ(get_u32(data, off + 4), 3u);
  CHECK_EQ(get_u32(data, off + 12), 40u);
  off += 12 + 4 * 68;
  CHECK(off == data.size());   // every record framed exactly, nothing else written
}

void test_two_requests_at_once() {
  const std::string base = tmp_dir();
  setenv("XDG_CACHE_HOME", base.c_str(), 1);
  std::string file;
  {
    server::SessionRecord rec("0123456789abcdef", "m");
    std::vector<std::thread> ts;
    for (uint32_t t = 0; t < 8; ++t)
      ts.emplace_back([&rec, t] {
        std::vector<uint32_t> p(50, 1000 + t), o(10, 2000 + t);
        rec.record(p, o);
      });
    for (auto& th : ts) th.join();
    for (const auto& e : std::filesystem::directory_iterator(rec.dir() + "recordings"))
      if (e.path().extension() == ".ids") file = e.path().string();
  }
  unsetenv("XDG_CACHE_HOME");
  // eight records, each framed exactly (the mutex kept the writes whole)
  const std::string data = slurp(file);
  size_t off = 4096;
  for (int i = 0; i < 8; ++i) {
    CHECK_EQ(get_u32(data, off), 50u);
    CHECK_EQ(get_u32(data, off + 4), 10u);
    off += 12 + 4 * 60;
  }
  CHECK(off == data.size());
}

void test_no_flag_records_nothing() {
  const server::Options opts;   // the default: no recorder
  CHECK(opts.session_recorder == nullptr);
}

}  // namespace

int main() {
  test_vocab_id_matches_the_reference();
  test_directory_modes_and_header();
  test_records_byte_for_byte();
  test_two_requests_at_once();
  test_no_flag_records_nothing();
  std::printf("session_record_test: ok\n");
  return 0;
}
