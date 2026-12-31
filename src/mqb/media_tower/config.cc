#include "mqb/media_tower/config.h"

#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>

#include "mqb/loader/safetensors.h"
#include "mqb/loader/snapshot.h"
#include "mqb/loader/snapshot_layout.h"
#include "mqb/mnemosyne/mqb_mnemosyne.h"

namespace mqb::media_tower {

using common::json::Value;

std::string folder(std::string_view dir) {
  std::string s(dir);
  if (!s.empty() && s.back() != '/') s += '/';
  return s;
}

// --- config.json / params.json -------------------------------------------------------------------------------------

Config Config::root(const std::string& dir) {
  const std::string at = folder(dir);
  const std::string path = at + std::string(mqb::loader::layout_of(at).config);
  Value v = mqb::loader::read_json(path);
  if (!v.is_object()) throw std::runtime_error(path + ": expected a JSON object");
  return {path, "", std::move(v)};
}

Config Config::of(const std::string& dir, const char* key) {
  const std::string at = folder(dir);
  std::optional<Config> v = root(at).object(key);
  if (!v)
    throw std::runtime_error(at + std::string(mqb::loader::layout_of(at).config) + " has no " + key +
                             ": this checkpoint has no such tower");
  return *std::move(v);
}

void Config::refuse(const char* key, const std::string& what) const {
  throw std::runtime_error(path_ + ": " + name_ + key + " " + what);
}

void Config::number(const char* key, double want) const {
  const Value* v = find(key);
  if (v == nullptr || (v->is_number() && float(v->num()) == float(want))) return;
  refuse(key, std::format("is {}, the tower's kernels are built for {}",
                          v->is_number() ? std::format("{}", v->num()) : "not a number", want));
}

void Config::text(const char* key, std::string_view want) const {
  const Value* v = find(key);
  if (v == nullptr || (v->is_string() && v->str() == want)) return;
  refuse(key, std::format("is {}, the tower's kernels are built for {}", v->is_string() ? v->str() : "not a text", want));
}

void Config::flag(const char* key, bool want) const {
  const Value* v = find(key);
  if (v == nullptr || (v->is_bool() && v->boolean() == want)) return;
  refuse(key, std::format("is {}, the tower's kernels are built for {}",
                          v->is_bool() ? std::format("{}", v->boolean()) : "no bool", want));
}

uint32_t Config::width(const char* key, uint32_t absent) const {
  const Value* v = find(key);
  if (v == nullptr) return absent;
  if (!v->is_number() || v->num() < 1 || v->num() != double(uint32_t(v->num()))) refuse(key, "is not a width");
  return uint32_t(v->num());
}

double Config::value(const char* key, double absent) const {
  const Value* v = find(key);
  return v != nullptr && v->is_number() ? v->num() : absent;
}

std::optional<Config> Config::object(const char* key) const {
  const Value* v = find(key);
  if (v == nullptr || !v->is_object()) return std::nullopt;
  return Config(path_, name_ + key + ".", *v);
}

bool holds_tower(const std::string& dir, const char* key, std::string_view prefix, std::string_view type) {
  const std::string at = folder(dir);
  if (!Config::root(at).object(key)) return false;
  if (!type.empty()) {
    const Config config = Config::of(at, key);
    const Value* const is = config.find("model_type");
    if (is == nullptr || !is->is_string() || is->str() != type) return false;
  }
  const auto named = [&](const auto& names) {
    return std::ranges::any_of(names, [&](const auto& e) { return e.first.starts_with(prefix); });
  };
  const mqb::loader::SnapshotLayout& layout = mqb::loader::layout_of(at);
  const std::string index_path = at + std::string(layout.index);
  if (std::ifstream(index_path).good()) {
    const Value index = mqb::loader::read_json(index_path);
    const Value* map = index.is_object() ? index.find("weight_map") : nullptr;
    return map != nullptr && map->is_object() && named(map->obj());
  }
  return std::ifstream(at + std::string(layout.weights)).good() && named(mqb::loader::SafetensorsSet(at, true).tensors());
}

uint32_t config_id(const char* key, std::string_view served, std::string_view tower) {
  for (const std::string_view dir : {served, tower})
    if (!dir.empty())
      if (const double id = Config::root(folder(dir)).value(key, -1); id >= 0) return uint32_t(id);
  throw std::runtime_error(std::format("neither {}config.json nor {}config.json gives {}, the token a file's rows "
                                       "replace in the prompt; add the served model's to its config.json",
                                       folder(served), folder(tower), key));
}

// The array of added tokens alone is parsed: the vocabulary beside it holds most of the file.
uint32_t token_id(std::string_view served, std::string_view text) {
  const std::string path = folder(served) + "tokenizer.json";
  std::ifstream in(path, std::ios::binary);
  const std::string all((std::istreambuf_iterator<char>(in)), {});
  const size_t key = all.find("\"added_tokens\""), from = key == std::string::npos ? key : all.find('[', key);
  size_t to = from;
  bool quoted = false;
  for (int open = 0; to < all.size(); ++to) {
    const char c = all[to];
    if (quoted) {
      if (c == '\\') ++to;
      else quoted = c != '"';
    } else if (c == '"') {
      quoted = true;
    } else if (c == '[') {
      ++open;
    } else if (c == ']' && --open == 0) {
      break;
    }
  }
  if (to < all.size()) {
    const Value tokens = common::json::parse(all.substr(from, to + 1 - from));
    for (const Value& t : tokens.arr())
      if (const Value *content = t.find("content"), *id = t.find("id");
          content != nullptr && id != nullptr && content->is_string() && id->is_number() && content->str() == text)
        return uint32_t(id->num());
  }
  throw std::runtime_error(std::format("{} has no special token {}, which a prompt holds a file with", path, text));
}

std::string identity_of(std::string_view dir, const Bounds& bounds) {
  const std::string at(dir);
  return std::format("{} files {:016x} sizes {}-{}", std::filesystem::weakly_canonical(at).string(),
                     mnemosyne::disk_snapshot_hash(at), bounds.least, bounds.most);
}

}  // namespace mqb::media_tower
