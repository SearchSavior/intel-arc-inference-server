// family_tower_test - a model's side of pictures (ModelFamily::media) and its tower as the flow uses them, on the
// stand-in driver: any model of the registry whose checkpoint holds a tower.
//
//   family_tower_test <snapshot dir | repo id> <tests/mqb/media_tower/image/fixtures>
//
//   1. the header's word is the preparation's: probe() of each picture gives the rows prepare() lays out, and prepare()
//      gives the same values and digest twice
//   2. the tower holds what Units::memory() plans, byte for byte
//   3. record() records: on a recorded list nothing reaches the card and nothing is waited for before the list is
//      closed, and a second picture of the same size is the same launches
//   4. every row of the picture is copied out to host memory, one row behind the other
// Exit 77 (SKIP) without the snapshot or its tower.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/memory.h"
#include "l0/ze_null.h"
#include "mqb/loader/snapshot.h"
#include "model/registry.h"
#include "mqb/media_tower/units.h"
#include "mqb/serve/family_copy.h"

int main(int argc, char** argv) {
  CHECK(argc == 3);
  std::string dir;
  try {
    dir = mqb::loader::resolve_snapshot(argv[1]);
  } catch (const std::exception& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  const cli::Checkpoint checkpoint(dir);
  const model::ModelFamily* family = model::family_of(checkpoint.facts());
  CHECK(family != nullptr);
  const auto units = family->media({.dir = dir, .served = dir});
  if (!units) {
    std::printf("SKIP: %s holds no tower\n", dir.c_str());
    return 77;
  }
  CHECK(family->media({.kind = mqb::media_tower::Kind::Audio, .dir = dir, .served = dir}) == nullptr);
  const mqb::media_tower::Info& info = units->info();
  CHECK(info.width == checkpoint.facts().hidden && info.layout.pad != 0 && info.most_rows != 0 && !info.identity.empty());
  CHECK(info.usual_rows != 0 && info.usual_rows <= info.most_rows && info.bounds.most != 0);

  std::vector<mqb::media_tower::Input> pictures;
  for (const char* name : {"rgb_noise.png", "rgb_77x45.png", "jpeg_420.jpg", "gif.gif", "bmp24.bmp"}) {
    std::ifstream in(std::filesystem::path(argv[2]) / name, std::ios::binary);
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), {});
    CHECK(!bytes.empty());
    const mqb::media_tower::File file{.bytes = bytes};
    const mqb::media_tower::Probed probed = units->probe(file);
    mqb::media_tower::Input a = units->prepare(file), b = units->prepare(file);
    CHECK(probed.grid.rows() == a.out.rows() && probed.grid.h == a.out.h && probed.host_bytes > a.values.size() * 2);
    CHECK(a.values.size() == size_t(a.grid.rows()) * a.dim && a.values == b.values && a.digest == b.digest);
    pictures.push_back(std::move(a));
  }

  unsetenv("B70_REQUIRE_GPU_LOCK");   // no card opens
  ze_null::cards(1);
  l0::Context card(0);
  const mqb::media_tower::Tower::Memory plan = units->memory();
  const auto tower = units->tower(card);
  CHECK(tower->memory().weights == plan.weights && tower->memory().scratch == plan.scratch);
  size_t dev_bytes = 0;
  bool has_scratch = false;
  std::istringstream allocs(ze_null::stream(0));
  for (std::string l; std::getline(allocs, l);) {
    if (!l.starts_with("alloc ")) continue;
    const size_t bytes = std::stoull(l.substr(l.rfind(' ') + 1));
    dev_bytes += bytes;
    if (bytes == plan.scratch) has_scratch = true;
  }
  CHECK(has_scratch && dev_bytes == plan.weights + plan.scratch);
  card.reserve_scratch(kernels::kernel_dir());

  // the lines of a recorded list, written down when it is closed
  size_t launches = 0;
  for (const mqb::media_tower::Input& picture : pictures) {
    const size_t row = size_t(info.width) * 2;
    l0::Mem rows(card, l0::MemKind::Host, picture.out.rows() * row);
    const auto recorded = [&] {
      l0::CmdList list = l0::CmdList::regular(card);
      const mqb::media_tower::Input* const one = &picture;
      uint16_t* const to = rows.as<uint16_t>();
      const size_t before = ze_null::stream(0).size();
      tower->record({&one, 1}, {&to, 1}, list);
      CHECK(ze_null::stream(0).size() == before);
      list.close();
      std::vector<std::string> lines;
      std::istringstream text(ze_null::stream(0).substr(before));
      for (std::string l; std::getline(text, l);)
        if (const size_t at = l.find("launch "), c = l.find("copy "); at != l.npos || c != l.npos)
          lines.push_back(l.substr(std::min(at, c)));
      return lines;
    };
    const std::vector<std::string> first = recorded();
    CHECK(first == recorded());
    size_t delivered = 0;
    const std::regex out(R"(copy host\d+(?:\+(\d+))? <- c0\.dev\d+\S* (\d+).*)");
    for (const std::string& l : first) {
      launches += l.starts_with("launch");
      if (std::smatch m; std::regex_match(l, m, out)) {
        CHECK_EQ(m[1].length() ? std::stoull(m[1]) : 0ull, (unsigned long long)delivered);
        delivered += std::stoull(m[2]);
      }
    }
    CHECK_EQ(delivered, picture.out.rows() * row);
  }
  std::printf("family_tower_test: %s, %u values a row, %zu + %zu bytes, %zu launches over %zu pictures: ok\n",
              std::string(info.name).c_str(), info.width, plan.weights, plan.scratch, launches, pictures.size());
  return 0;
}
