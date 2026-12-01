#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "check.h"
#include "server/session_record.h"
#include "server/session_store.h"

using namespace std::chrono_literals;
using server::SessionStore;

int main() {
  auto base = (std::filesystem::temp_directory_path() / "session_store_test-XXXXXX").string();
  CHECK(mkdtemp(base.data()) != nullptr);
  setenv("XDG_CACHE_HOME", base.c_str(), 1);
  const std::string vid = "ba4baead3835e2e8";
  const std::string dir = server::SessionRecord::store_dir(vid);
  {
    server::SessionRecord rec(vid, "test");
    rec.record({1, 2, 3, 4, 5}, {6, 7});
    std::vector<uint32_t> second(1020, 999);
    second.insert(second.end(), {90, 2, 3, 4, 5, 60, 70});
    for (uint32_t i = 100; i < 300; ++i) second.push_back(i);
    rec.record(second, {});
    rec.record({11, 12, 13, 14}, {});
  }
  const std::string path = dir + "store.ngs";
  server::session_store_build(dir, 4, {});
  const std::vector<std::vector<uint32_t>> tails = {
      {}, {4, 5}, {1, 2, 3, 4, 5}, {90, 2, 3, 4, 5}, {11, 12, 13, 14},
      {2, 3, 4, 42}, {298, 299, 11, 12}, {102, 103, 104, 105}};
  auto store = SessionStore::open(path, vid);
  auto client = store->client();
  for (size_t i = 0; i < tails.size(); ++i) {
    const auto& tail = tails[i];
    std::string csv;
    for (auto id : tail) csv += std::to_string(id) + ",";
    const std::string out = base + "/query.json";
    const std::string cmd = std::string("python3 -I '") + B70_SOURCE_DIR +
                            "/tools/spec/session_store.py' query '" + path + "' --ids '" + csv +
                            "' > '" + out + "'";
    CHECK(std::system(cmd.c_str()) == 0);
    const auto expected = nlohmann::json::parse(std::ifstream(out));
    client.submit(tail, i);
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!client.ready() && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(1ms);
    CHECK(client.ready());
    auto answer = client.take();
    CHECK(bool(answer) == !expected.is_null());
    if (answer) {
      CHECK(answer->step == i);
      CHECK(answer->match == expected.at("match").get<uint32_t>());
      CHECK(answer->position == expected.at("position").get<uint32_t>());
      CHECK(answer->ids == expected.at("continuation").get<std::vector<uint32_t>>());
    }
  }
  const auto metrics = store->metrics();
  CHECK(metrics.queries == tails.size());
  CHECK(metrics.reads > 0 && metrics.cache_hits > 0);
  std::printf("session_store_test: p99 read <= %llu ns, cache hits %.1f%% (%llu hits, %llu reads)\n",
              static_cast<unsigned long long>(metrics.p99_ns),
              100.0 * metrics.cache_hits / (metrics.cache_hits + metrics.reads),
              static_cast<unsigned long long>(metrics.cache_hits),
              static_cast<unsigned long long>(metrics.reads));
  auto refused = [&](const std::string& vocab) {
    try {
      SessionStore::open(path, vocab);
      return false;
    } catch (const std::runtime_error& e) {
      return std::string(e.what()).find(path) != std::string::npos;
    }
  };
  CHECK(refused("0123456789abcdef"));
  auto broken = SessionStore::open(path, vid);
  std::filesystem::resize_file(path, 4096);  // force an actual short pread on the worker
  CHECK(refused(vid));
  auto broken_client = broken->client();
  broken_client.submit(tails[2], 0);
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (broken->enabled() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(1ms);
  CHECK(!broken->enabled());
  CHECK(!broken_client.take());
  std::filesystem::remove_all(base);
  return 0;
}
