#pragma once
// b70-visiond's body (docs/19-vision-sidecar.md): the Unix socket, the handshake, and the request
// loop in front of one Encoder. Single-threaded by design - the tower encodes one image at a time,
// so a queue would only move the wait - and clients are served whole, one after another, the way
// b70-serve's own request loop runs.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "l0/context.h"
#include "vision/encoder.h"

namespace vision {

struct DaemonOptions {
  std::string socket_path;
  uint32_t device = 0;  // the L0 device to hold, counted in this process's view (see --device)
  bool fake = false;    // report no device at all: the host-test mode, which never opens Level Zero
  std::string model;    // the release whose tower to load (--model); empty: the stand-in
  uint32_t max_pixels = 0, min_pixels = 0;  // the tower's image bounds, 0: the checkpoint's own
  // What stands behind the socket, built at open() once the card is in hand: b70-visiond gives the
  // real tower for --model and leaves this empty for the stand-in (--fake, or a card with no
  // release given). A factory, so the tower's device code stays out of everything that only
  // speaks the protocol - the tests, and b70-serve's client.
  std::function<std::unique_ptr<Encoder>(l0::Context&)> make_encoder;
};

class VisionDaemon {
 public:
  explicit VisionDaemon(DaemonOptions options);
  ~VisionDaemon();
  // bind, listen, and - unless --fake - take the card: an out-of-range --device says so here, at
  // startup, with the visible-card count, instead of at the first image. A socket file left by a
  // dead daemon is replaced at bind; a path a live daemon holds is refused naming the socket, and
  // the refusal leaves that daemon's pathname untouched.
  void open();
  // One line for the log, after open(): the socket, the encoder behind it, and whose card it holds.
  std::string describe() const;
  // Accept and serve until the process is stopped.
  [[noreturn]] void run();

 private:
  void serve(int client_fd);

  DaemonOptions options_;
  std::unique_ptr<Encoder> encoder_;
  std::unique_ptr<l0::Context> ctx_;  // null with --fake
  int listen_fd_ = -1;
  bool socket_bound_ = false;   // this process bound the path, and so owns its removal
};

}  // namespace vision
