#include "vision/daemon.h"

#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <cstring>
#include <print>
#include <span>
#include <stdexcept>
#include <system_error>

#include "vision/protocol.h"

namespace vision {
namespace {

std::string digest_hex(const std::array<uint8_t, 32>& d) {
  static const char* kHex = "0123456789abcdef";
  std::string s;
  s.reserve(2 * d.size());
  for (const uint8_t b : d) {
    s += kHex[b >> 4];
    s += kHex[b & 15];
  }
  return s;
}

std::span<const uint8_t> as_bytes(std::span<const uint16_t> v) {
  return {reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(uint16_t)};  // NOLINT: little-endian rows (protocol.h)
}

}  // namespace

VisionDaemon::VisionDaemon(DaemonOptions options) : options_(std::move(options)) {}

VisionDaemon::~VisionDaemon() {
  if (listen_fd_ >= 0) ::close(listen_fd_);
  // Only a path we bound is ours to remove. The refusal of a path a live daemon holds throws
  // with our socket fd open and that daemon's name on it: closing ours is right, unlinking
  // there would take the live daemon's pathname from every client that connects from then on.
  if (socket_bound_) ::unlink(options_.socket_path.c_str());
}

void VisionDaemon::open() {
  if (!options_.fake) {
    try {
      ctx_ = std::make_unique<l0::Context>(options_.device);
    } catch (const std::exception& e) {
      throw std::runtime_error("--device " + std::to_string(options_.device) + ": " + e.what());
    }
  }
  listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (listen_fd_ < 0) throw std::system_error(errno, std::system_category(), "vision: socket()");
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (options_.socket_path.size() + 1 > sizeof addr.sun_path)
    throw std::runtime_error("vision: socket path too long: " + options_.socket_path);
  std::memcpy(addr.sun_path, options_.socket_path.data(), options_.socket_path.size());
  // The file a dead daemon left behind is replaced; the socket of a live one is not. Unlinking
  // first would take the path from the daemon already serving: the clients connected now would
  // keep it, the clients connecting from then on would get the second daemon, and both handshakes
  // would succeed - a split no client could see. bind answers EADDRINUSE only when the path
  // exists, and a connect to it asks whether anything answers: ECONNREFUSED (a file nobody
  // listens on) and ENOENT (the path left with its daemon) are the only answers that prove it
  // dead, and only then is it unlinked and bind retried. A probe that cannot be made, or that
  // reaches a socket its permissions deny (EACCES, and every other answer), leaves the question
  // open - and an open question never unlinks somebody's pathname. A starter that loses that
  // race finds the path taken too, and refuses the same way.
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
    if (errno != EADDRINUSE)
      throw std::system_error(errno, std::system_category(), "vision: bind " + options_.socket_path);
    const int probe = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (probe < 0)
      throw std::system_error(errno, std::system_category(), "vision: probe " + options_.socket_path);
    if (::connect(probe, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0) {
      ::close(probe);
      throw std::runtime_error("vision: a daemon is already listening on " + options_.socket_path);
    }
    const int why = errno;
    ::close(probe);
    if (why != ECONNREFUSED && why != ENOENT)
      throw std::system_error(why, std::system_category(),
                              "vision: not replacing '" + options_.socket_path + "' (cannot tell it is dead)");
    ::unlink(options_.socket_path.c_str());
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0)
      throw std::system_error(errno, std::system_category(), "vision: bind " + options_.socket_path);
  }
  socket_bound_ = true;   // the path answers to this fd from here; its removal at the end is ours
  // The daemon serves the user who started it and nobody else: the socket answers 0600 the moment
  // it is reachable, so other users on a shared host cannot drive - or DoS - a card they were not
  // given. A socket file already in place from our own bind is the same inode, and a replaced one
  // is freshly created after this path was unlinked, so every reachable state carries the mode.
  if (::chmod(options_.socket_path.c_str(), 0600) != 0)
    throw std::system_error(errno, std::system_category(), "vision: chmod " + options_.socket_path);
  if (::listen(listen_fd_, 16) != 0)
    throw std::system_error(errno, std::system_category(), "vision: listen " + options_.socket_path);
  // The encoder behind the socket, on the card it now holds: the real tower when one was given,
  // the stand-in otherwise - and the handshake names which, so a server asked for real rows can
  // refuse the stand-in at startup instead of at the first image.
  encoder_ = options_.make_encoder ? options_.make_encoder(*ctx_) : make_fake_encoder();
}

std::string VisionDaemon::describe() const {
  std::string s = "b70-visiond: listening on " + options_.socket_path + ", encoder " + encoder_->capabilities().name;
  if (ctx_)
    s += ", device " + std::to_string(options_.device) + " '" + ctx_->name() + "', " +
         std::to_string(ctx_->memory_bytes() / 1000000000ULL) + " GB on it";
  else
    s += ", no device (--fake)";
  return s;
}

void VisionDaemon::run() {
  for (;;) {
    const int fd = ::accept(listen_fd_, nullptr, nullptr);
    if (fd < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::system_category(), "vision: accept");
    }
    try {
      serve(fd);  // the Connection inside closes fd, also on the way out of a throw
    } catch (const std::exception& e) {
      std::print(stderr, "b70-visiond: {}: connection dropped\n", e.what());
    }
  }
}

void VisionDaemon::serve(int fd) {
  Connection conn(fd);
  nlohmann::json hello;
  hello["protocol"] = kProtocol;
  hello["device"] = {{"index", options_.device},
                     {"name", ctx_ ? ctx_->name() : "fake"},
                     {"vram_bytes", ctx_ ? ctx_->memory_bytes() : 0}};
  hello["encoder"] = {{"name", encoder_->capabilities().name},
                      {"hidden", encoder_->capabilities().hidden},
                      {"merge", encoder_->capabilities().merge},
                      {"max_tokens", encoder_->capabilities().max_tokens}};
  bool greeted = false;
  Frame f;
  for (;;) {
    if (!conn.recv(f)) return;  // the client hung up cleanly
    switch (f.kind) {
      case kHelloReq: {
        const auto req = f.json();
        if (req.value("protocol", 0u) != kProtocol) {
          conn.send_json(kHelloRes, f.seq, {{"error", "the daemon speaks protocol " + std::to_string(kProtocol) +
                                                      ", this client speaks " + std::to_string(req.value("protocol", 0u))}});
          break;  // the client hangs up on the mismatch; no greet, so no request is served
        }
        conn.send_json(kHelloRes, f.seq, hello);
        greeted = true;
      } break;
      case kPing:
        conn.send(kPong, f.seq, {});
        break;
      case kBye:
        return;
      case kEncodeReq: {
        if (!greeted) throw ProtocolError("encode before hello");
        Frame body;
        if (!conn.recv(body) || body.kind != kBodyReq || body.seq != f.seq)
          throw ProtocolError("kEncodeReq was not followed by its body frame");
        const auto req = f.json();
        EncodeResult r;
        try {
          r = encoder_->encode(body.payload, req.at("min_pixels").get<uint32_t>(),
                               req.at("max_pixels").get<uint32_t>());
        } catch (const std::exception& e) {
          conn.send_json(kEncodeRes, f.seq, {{"error", e.what()}});  // this image failed; the connection stays
          break;
        }
        conn.send_json(kEncodeRes, f.seq, {{"digest", digest_hex(r.digest)},
                                           {"grid_t", r.grid_t},
                                           {"grid_h", r.grid_h},
                                           {"grid_w", r.grid_w},
                                           {"tokens", r.features.size() / encoder_->capabilities().hidden},
                                           {"hidden", encoder_->capabilities().hidden},
                                           {"cache_hit", r.cache_hit}});
        conn.send(kBodyRes, f.seq, as_bytes(r.features));
      } break;
      default:
        throw ProtocolError("unknown frame kind " + std::to_string(f.kind));
    }
  }
}

}  // namespace vision
