#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <thread>

#include "check.h"
#include "server/session_lookup.h"

using namespace std::chrono_literals;

void request_pauses_an_inflight_build(const std::string& base) {
  const std::string vocab = "0123456789abcdef";
  const auto tree = base + "/tree";
  std::filesystem::create_directory(tree);
  std::ofstream(tree + "/first") << "first";
  std::ofstream(tree + "/second") << "second";
  std::filesystem::create_symlink(base + "/untracked", tree + "/link");
  std::ofstream(base + "/untracked") << "outside the work tree";
  const auto git = "git -C '" + tree + "' ";
  CHECK(std::system((git + "init -q && " + git + "add -- first second link").c_str()) == 0);

  std::promise<void> encoding_first, finish_first, requesting, admitted, finish_request;
  std::atomic<int> encoded = 0;
  {
    server::SessionLookup lookup(vocab, [&](const std::string& text) {
      if (++encoded == 1) {
        encoding_first.set_value();
        finish_first.get_future().wait();
      }
      CHECK(text == "first" || text == "second");
      return std::vector<uint32_t>(16, text == "first" ? 1u : 2u);
    });
    server::store_add_tree(lookup.dir(), tree);
    lookup.start();
    CHECK(encoding_first.get_future().wait_for(4s) == std::future_status::ready);
    const auto path = lookup.dir() + "store.ngs";
    std::thread request([&] {
      requesting.set_value();
      server::SessionLookup::Request lease(&lookup);
      CHECK(!lease.store());
      admitted.set_value();
      finish_request.get_future().wait();
    });
    requesting.get_future().wait();
    auto started = admitted.get_future();
    CHECK(started.wait_for(25ms) == std::future_status::timeout);
    finish_first.set_value();
    CHECK(started.wait_for(4s) == std::future_status::ready);
    CHECK_EQ(encoded.load(), 1);
    CHECK(!std::filesystem::exists(path));
    finish_request.set_value();
    request.join();
    const auto deadline = std::chrono::steady_clock::now() + 4s;
    while (!std::filesystem::exists(path) && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(1ms);
    CHECK(std::filesystem::exists(path));
    server::SessionLookup::Request lease(&lookup);
    CHECK(lease.store());
    CHECK_EQ(encoded.load(), 2);
    CHECK_EQ(lease.store()->stats().docs, 2u);
  }
}

int main() {
  auto base = (std::filesystem::temp_directory_path() / "session_lookup_test-XXXXXX").string();
  CHECK(mkdtemp(base.data()) != nullptr);
  setenv("XDG_CACHE_HOME", base.c_str(), 1);
  const std::string vocab = "ba4baead3835e2e8";
  const auto dir = server::SessionRecord::store_dir(vocab);
  const std::string path = dir + "store.ngs";
  {
    server::SessionRecord recorder(vocab, "test");
    recorder.record({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {13, 14, 15});
    const auto baseline = server::session_recording_sizes(dir);
    recorder.record({20, 21, 22, 23}, {24, 25});
    const auto after = server::session_recording_sizes(dir);
    CHECK_EQ(server::session_recording_ids_since(dir, baseline, after, 100000, {}), 6u);
    CHECK(server::session_store_digest(dir, baseline, {}) != server::session_store_digest(dir, after, {}));
  }
  {
    server::SessionLookup lookup(vocab, {});
    CHECK(!std::filesystem::exists(path));
    {
      server::SessionLookup::Request request(&lookup);
      CHECK(!request.store());
      lookup.start();
      std::this_thread::sleep_for(30ms);
      CHECK(!std::filesystem::exists(path) && !std::filesystem::exists(path + ".tmp"));
      bool refused = false;
      try {
        server::session_store_build(dir, 12, {});
      } catch (const std::exception& e) {
        refused = std::string(e.what()).find("stop the server first") != std::string::npos;
      }
      CHECK(refused);
      refused = false;
      try {
        server::store_forget(dir);
      } catch (const std::exception& e) {
        refused = std::string(e.what()).find("stop the server first") != std::string::npos;
      }
      CHECK(refused);
    }
    const auto deadline = std::chrono::steady_clock::now() + 4s;
    while (!std::filesystem::exists(path) && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(1ms);
    CHECK(std::filesystem::exists(path));
    server::SessionLookup::Request request(&lookup);
    CHECK(request.store());
    CHECK_EQ(request.store()->stats().id_words, 22u);
  }
  CHECK(!server::session_store_status(dir).lock_held);
  request_pauses_an_inflight_build(base);
  std::filesystem::remove_all(base);
  return 0;
}
