// The session store's engine builder (server::session_store_build) against the Python reference
// (tools/spec/session_store.py), host only: a store built by the engine is byte-identical to the reference's on
// the same recordings; add-tree on a non-git directory is refused; forget is refused under a held lock.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "check.h"
#include "server/session_record.h"
#include "server/session_store_build.h"

#ifndef B70_SOURCE_DIR
#define B70_SOURCE_DIR "."
#endif

namespace {

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

std::string tmp_dir() {
  char tmpl[] = "/tmp/session_store_build_test-XXXXXX";
  const char* d = mkdtemp(tmpl);
  CHECK(d != nullptr);
  return d;
}

// The tiny tokenizer.json the Python reference hashes to ba4baead3835e2e8.
void write_tiny_tokenizer(const std::string& dir) {
  std::ofstream f(dir + "/tokenizer.json");
  f << R"({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2, "\n": 3, "é": 4}}, )"
       R"("added_tokens": [{"id": 100, "content": "<s>", "special": true}, )"
       R"({"id": 101, "content": "</s>", "special": true}]})";
}

bool have_python3() {
  return std::system("python3 --version >/dev/null 2>&1") == 0;
}

void test_build_is_byte_identical_to_the_reference() {
  const std::string base = tmp_dir();
  const std::string snap = tmp_dir();
  write_tiny_tokenizer(snap);
  setenv("XDG_CACHE_HOME", base.c_str(), 1);
  const std::string vid = "ba4baead3835e2e8";
  const std::string dir = server::SessionRecord::store_dir(vid);
  {
    server::SessionRecord rec(vid, "m");
    // a small two-turn session plus a third request, with repeats
    std::vector<uint32_t> p1 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    rec.record(p1, {11, 12, 13});
    std::vector<uint32_t> p2 = p1;
    p2.insert(p2.end(), {11, 12, 13, 14});
    rec.record(p2, {15, 16});
    rec.record({20, 21, 22, 23, 24}, {25, 26, 27, 1, 2, 3});
  }
  unsetenv("XDG_CACHE_HOME");
  CHECK(std::filesystem::exists(dir + "recordings"));
  const server::SessionStoreStats s = server::session_store_build(dir, 3, {});
  CHECK(s.docs == 3);
  CHECK(s.id_words > 0);
  CHECK(std::filesystem::exists(dir + "store.ngs"));
  if (!have_python3()) {
    std::printf("session_store_build_test: python3 not present, byte-identity check skipped\n");
    return;
  }
  const std::string py_out = base + "/py.ngs";
  const std::string cmd = std::string("python3 -I ") + B70_SOURCE_DIR +
                          "/tools/spec/session_store.py build --tokenizer " + snap +
                          " --recordings " + dir + "recordings --out " + py_out + " --k 3 >/dev/null 2>&1";
  CHECK(std::system(cmd.c_str()) == 0);
  const std::string a = slurp(dir + "store.ngs");
  const std::string b = slurp(py_out);
  if (a != b) {
    const size_t n = std::min(a.size(), b.size());
    size_t diff = 0;
    for (size_t i = 0; i < n; ++i)
      if (a[i] != b[i]) { diff = i; break; }
    std::fprintf(stderr, "stores differ: sizes %zu vs %zu, first diff at %zu\n", a.size(), b.size(), diff);
    CHECK(a == b);
  }
}

void test_add_tree_refused_for_non_git_and_forget_under_lock() {
  const std::string base = tmp_dir();
  setenv("XDG_CACHE_HOME", base.c_str(), 1);
  const std::string vid = "ba4baead3835e2e8";
  const std::string dir = server::SessionRecord::store_dir(vid);
  {
    server::SessionRecord rec(vid, "m");
    rec.record({1, 2, 3, 4}, {5, 6});
  }
  server::session_store_build(dir, 2, {});
  CHECK(std::filesystem::exists(dir + "store.ngs"));
  // add-tree on a directory that is not a git work tree is refused
  const std::string plain = tmp_dir();
  bool refused = false;
  try {
    server::store_add_tree(dir, plain);
  } catch (const std::exception& e) {
    refused = std::string(e.what()).find("git work tree") != std::string::npos;
  }
  CHECK(refused);
  CHECK(server::store_trees(dir).empty());
  // forget is refused while a server holds the directory
  {
    server::SessionRecord rec(vid, "m");   // holds the shared lock
    bool held_refusal = false;
    try {
      server::store_forget(dir);
    } catch (const std::exception& e) {
      held_refusal = std::string(e.what()).find("stop the server first") != std::string::npos;
    }
    CHECK(held_refusal);
    CHECK(std::filesystem::exists(dir + "store.ngs"));
  }
  // with no server running, forget deletes the recordings, the trees and the store
  server::store_forget(dir);
  CHECK(!std::filesystem::exists(dir + "store.ngs"));
  CHECK(server::session_store_status(dir).sessions == 0u);
  unsetenv("XDG_CACHE_HOME");
}

}  // namespace

int main() {
  test_build_is_byte_identical_to_the_reference();
  test_add_tree_refused_for_non_git_and_forget_under_lock();
  std::printf("session_store_build_test: ok\n");
  return 0;
}
