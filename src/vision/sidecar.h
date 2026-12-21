#pragma once
// The text process's side of the sidecar process (docs/19-vision-sidecar.md): start a b70-visiond
// and greet it, or connect to one someone else started, and hold the greeting. Ownership follows
// the start: a daemon this object started is gone before the object is; a daemon named by its
// socket path is somebody else's and stays.
#include <sys/types.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "vision/client.h"

namespace vision {

// fork/exec one b70-visiond with exactly these arguments (argv[0] names the binary). The text
// process's ZE_AFFINITY_MASK is dropped from the child's environment: the driver filters the card
// enumeration per process, so an inherited mask would decide - silently - which card the daemon
// calls device 0, and the sidecar could no longer be seated on a card of its own. Everything else
// the child inherits unchanged.
pid_t spawn_daemon(const std::vector<std::string>& argv);

struct SidecarSpec {
  // "on": start a daemon and connect to it - `binary` below on a socket of this process's own.
  // Anything else: the socket path of a daemon already listening.
  std::string socket;
  // The card a daemon we start seats itself on, counted in that process's own view of the cards.
  // The caller keeps this to the spawned sidecar alone: a daemon named by its socket path picked
  // its card when it started.
  std::optional<uint32_t> device;
  // The daemon binary to start; empty: the b70-visiond beside this process's own executable.
  std::string binary;
  // Extra arguments after --socket and --device: b70-serve forwards the tower's release and its
  // pixel bounds to the daemon it starts, so both ends size the same images.
  std::vector<std::string> extra_args;
};

class Sidecar {
 public:
  // Spawn (when asked) and greet. A spawned daemon that dies before its greeting (a device past
  // the visible cards, no card in its view at all) has already written its reason to our stderr -
  // it is our child and shares our streams - and open() names the loss; same for one that binds
  // nothing within a minute. A named one is waited for and restarted by nobody: it is answering
  // now or the caller's launcher has to start it first.
  static Sidecar open(const SidecarSpec& spec);
  Sidecar(Sidecar&&) noexcept;
  ~Sidecar();   // ours: SIGTERM, reap, and its socket file removed (a killed daemon leaves it)
  // Recover the connection before an image encode. An owned daemon that has exited is started again with its
  // original arguments; a daemon named by its socket path is left to its launcher.
  void ensure_connected(const Handshake& expected);

  const SidecarClient& client() const { return *client_; }
  SidecarClient& client() { return *client_; }   // encode() drives the connection, so it wants the mutable one
  Handshake handshake() const { return client_->handshake(); }
  const std::string& socket() const { return path_; }
  pid_t pid() const {
    std::lock_guard<std::mutex> lock(recovery_mu_);
    return child_;
  }   // -1: the daemon is not ours

 private:
  Sidecar() = default;
  void stop();          // lock recovery_mu_ and stop the owned daemon
  void stop_unlocked(); // stop while recovery_mu_ is held, or during open() before sharing
  void start();         // spawn the owned daemon and wait until its socket answers
  std::unique_ptr<SidecarClient> client_;
  std::string path_;
  pid_t child_ = -1;
  SidecarSpec spec_;
  bool owned_ = false;       // this object started the daemon and may respawn it
  bool socket_owned_ = false; // the current socket was verified as ours and may be removed
  dev_t socket_dev_ = 0;      // identity of that exact socket file, so replacement paths are left alone
  ino_t socket_ino_ = 0;
  mutable std::mutex recovery_mu_;
};

}  // namespace vision
