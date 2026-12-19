#include "vision/protocol.h"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cstring>
#include <system_error>

namespace vision {
namespace {

// The header, 16 bytes: magic, kind, flags, reserved, seq, payload length - all little-endian.
void put_le(uint8_t* p, uint32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
uint32_t get_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 | static_cast<uint32_t>(p[2]) << 16 |
         static_cast<uint32_t>(p[3]) << 24;
}

}  // namespace

Connection::~Connection() { close(); }

void Connection::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

int Connection::connect_to(const std::string& path) {
  if (path.size() + 1 > sizeof(sockaddr_un::sun_path))
    throw std::runtime_error("vision: socket path too long: " + path);
  const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) throw std::system_error(errno, std::system_category(), "vision: socket()");
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, path.data(), path.size());
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
    const int e = errno;
    ::close(fd);
    throw std::system_error(e, std::system_category(), "vision: connect " + path);
  }
  return fd;
}

void Connection::send(uint8_t kind, uint32_t seq, std::span<const uint8_t> payload) {
  if (payload.size() > kMaxPayload)
    throw std::runtime_error("vision: refusing to send a " + std::to_string(payload.size()) + "-byte frame");
  uint8_t head[16];
  put_le(head, kFrameMagic);
  head[4] = kind;
  head[5] = 0;  // flags
  head[6] = head[7] = 0;
  put_le(head + 8, seq);
  put_le(head + 12, static_cast<uint32_t>(payload.size()));
  // MSG_NOSIGNAL: a peer that died mid-write raises SIGPIPE, and the default disposition of that is death.
  // EINTR - a signal delivered mid-call, lifecycle signals included - only says the transfer has not
  // progressed: the loop resumes it, exactly as it does after a short transfer.
  for (std::span<const uint8_t> left = {head, 16}; !left.empty();) {
    const ssize_t n = ::send(fd_, left.data(), left.size(), MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::system_category(), "vision: send");
    }
    left = left.subspan(static_cast<size_t>(n));
  }
  for (size_t off = 0; off < payload.size();) {
    const std::span<const uint8_t> left = payload.subspan(off);
    const ssize_t n = ::send(fd_, left.data(), left.size(), MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::system_category(), "vision: send");
    }
    off += static_cast<size_t>(n);
  }
}

bool Connection::recv(Frame& out) {
  uint8_t head[16];
  for (size_t off = 0; off < 16;) {
    const ssize_t n = ::read(fd_, head + off, 16 - off);
    if (n < 0) {
      if (errno == EINTR) continue;  // a signal is not a broken connection; the read simply begins again
      throw std::system_error(errno, std::system_category(), "vision: read");
    }
    if (n == 0 && off == 0) return false;  // clean close at a frame boundary
    if (n == 0) throw ProtocolError("vision: peer closed inside a frame header");
    off += static_cast<size_t>(n);
  }
  if (get_le(head) != kFrameMagic || head[5] != 0 || head[6] != 0 || head[7] != 0)
    throw ProtocolError("vision: not a b70-visiond frame (bad magic or flags)");
  const uint32_t len = get_le(head + 12);
  if (len > kMaxPayload) throw ProtocolError("vision: frame payload of " + std::to_string(len) + " bytes is past the cap");
  out.kind = head[4];
  out.seq = get_le(head + 8);
  out.payload.resize(len);
  for (size_t off = 0; off < len;) {
    const ssize_t n = ::read(fd_, out.payload.data() + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::system_category(), "vision: read");
    }
    if (n == 0) throw ProtocolError("vision: peer closed inside a frame");
    off += static_cast<size_t>(n);
  }
  return true;
}

}  // namespace vision
