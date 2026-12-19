#include "vision/client.h"

#include <cstddef>
#include <span>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace vision {
namespace {

std::array<uint8_t, 32> unhex_digest(const std::string& s) {
  auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  std::array<uint8_t, 32> d{};
  if (s.size() != 2 * d.size()) throw ProtocolError("vision: sidecar digest is not 64 hex digits");
  for (size_t i = 0; i < d.size(); ++i) {
    const int hi = nibble(s[2 * i]), lo = nibble(s[2 * i + 1]);
    if (hi < 0 || lo < 0) throw ProtocolError("vision: sidecar digest is not hex");
    d[i] = static_cast<uint8_t>(hi << 4 | lo);
  }
  return d;
}

// The hello's fields with the protocol's words for a malformed hello: which field is missing or of
// another type. nlohmann names a missing key but never the field of a type error, and neither
// says the sidecar's hello is what broke.
const nlohmann::json& want(const nlohmann::json& o, const char* name) {
  if (!o.is_object())
    throw ProtocolError(std::string("vision: the sidecar hello has no object to read ") + name + " from");
  const auto it = o.find(name);
  if (it == o.end()) throw ProtocolError(std::string("vision: the sidecar hello has no ") + name);
  return *it;
}

template <class T>
T want_as(const nlohmann::json& o, const char* name) {
  try {
    return want(o, name).get<T>();
  } catch (const nlohmann::json::type_error&) {
    throw ProtocolError(std::string("vision: the sidecar hello's ") + name + " is of another type");
  }
}

}  // namespace

SidecarClient::SidecarClient(const std::string& socket_path) : path_(socket_path) {
  conn_ = std::make_unique<Connection>(Connection::connect_to(path_));
  greet();
}

SidecarClient::~SidecarClient() = default;

void SidecarClient::greet() {
  const uint32_t seq = ++seq_;
  conn_->send_json(kHelloReq, seq, {{"protocol", kProtocol}});
  Frame f;
  // The answer must carry the greeting's own sequence, as every later response does: a hello that
  // answers some other exchange is not this connection's hello.
  if (!conn_->recv(f) || f.kind != kHelloRes || f.seq != seq) throw ProtocolError("vision: no hello from the sidecar");
  const auto j = f.json();
  if (j.contains("error"))
    throw std::runtime_error("vision: the sidecar refused the handshake: " + want_as<std::string>(j, "error"));
  hello_.protocol = want_as<uint32_t>(j, "protocol");
  hello_.device_index = want_as<uint32_t>(want(j, "device"), "index");
  hello_.device_name = want_as<std::string>(want(j, "device"), "name");
  hello_.vram_bytes = want_as<uint64_t>(want(j, "device"), "vram_bytes");
  hello_.encoder.name = want_as<std::string>(want(j, "encoder"), "name");
  hello_.encoder.hidden = want_as<uint32_t>(want(j, "encoder"), "hidden");
  hello_.encoder.merge = want_as<uint32_t>(want(j, "encoder"), "merge");
  hello_.encoder.max_tokens = want_as<uint32_t>(want(j, "encoder"), "max_tokens");
  if (hello_.protocol != kProtocol)
    throw std::runtime_error("vision: sidecar speaks protocol " + std::to_string(hello_.protocol) + ", this build speaks " +
                             std::to_string(kProtocol));
}

Handshake SidecarClient::handshake() const {
  std::lock_guard<std::mutex> lock(mu_);
  return hello_;
}

void SidecarClient::reconnect() {
  std::lock_guard<std::mutex> lock(mu_);
  conn_ = std::make_unique<Connection>(Connection::connect_to(path_));
  greet();
}

EncodeResult SidecarClient::encode(std::span<const uint8_t> image, uint32_t min_pixels, uint32_t max_pixels) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!conn_) throw std::runtime_error("vision: the sidecar connection is closed; reconnect() first");
  const uint32_t seq = ++seq_;
  conn_->send_json(kEncodeReq, seq, {{"min_pixels", min_pixels}, {"max_pixels", max_pixels}});
  conn_->send(kBodyReq, seq, image);
  Frame f;
  if (!conn_->recv(f) || f.kind != kEncodeRes || f.seq != seq)
    throw ProtocolError("vision: no encode answer from the sidecar");
  const auto j = f.json();
  if (j.contains("error")) throw SidecarRefused("vision: sidecar refused the image: " + j.at("error").get<std::string>());
  EncodeResult r;
  r.digest = unhex_digest(j.at("digest").get<std::string>());
  r.grid_t = j.at("grid_t").get<uint32_t>();
  r.grid_h = j.at("grid_h").get<uint32_t>();
  r.grid_w = j.at("grid_w").get<uint32_t>();
  const uint32_t tokens = j.at("tokens").get<uint32_t>(), hidden = j.at("hidden").get<uint32_t>();
  r.cache_hit = j.at("cache_hit").get<bool>();
  r.features.resize(size_t(tokens) * hidden);
  Frame body;
  if (!conn_->recv(body) || body.kind != kBodyRes || body.seq != seq)
    throw ProtocolError("vision: no feature rows after the encode answer");
  if (body.payload.size() != r.features.size() * sizeof(uint16_t))
    throw ProtocolError("vision: " + std::to_string(body.payload.size()) + " feature bytes, expected " +
                        std::to_string(r.features.size() * sizeof(uint16_t)));
  for (size_t i = 0; i < r.features.size(); ++i)
    r.features[i] = static_cast<uint16_t>(body.payload[2 * i]) | static_cast<uint16_t>(body.payload[2 * i + 1]) << 8;
  return r;
}

bool SidecarClient::ping() {
  std::lock_guard<std::mutex> lock(mu_);
  if (!conn_) return false;
  try {
    conn_->send(kPing, ++seq_, {});
    Frame f;
    return conn_->recv(f) && f.kind == kPong;
  } catch (const std::exception&) {
    conn_.reset();  // the stream cannot be trusted after a failed round trip; reconnect() starts a new one
    return false;
  }
}

void SidecarClient::bye() {
  std::lock_guard<std::mutex> lock(mu_);
  if (!conn_) return;
  try {
    conn_->send(kBye, ++seq_, {});
  } catch (const std::exception&) {
    // A daemon that is already gone has nothing left to be told; the hangup says the same.
  }
  conn_.reset();
}

}  // namespace vision
