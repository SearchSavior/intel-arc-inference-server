#include "vision/sidecar.h"

#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace vision {
namespace {

std::string exe_dir() {
  std::array<char, 4096> buf{};
  const ssize_t n = ::readlink("/proc/self/exe", buf.data(), buf.size() - 1);
  if (n <= 0) throw std::system_error(errno, std::system_category(), "vision: readlink /proc/self/exe");
  return std::filesystem::path(std::string(buf.data(), size_t(n))).parent_path().string();
}

// Where an owned daemon's socket lives: a directory named for this uid, private (0700) and refused
// unless it is truly ours - in a shared /tmp another user can plant their own socket at a guessed
// name and make our startup fight it. The daemon guards the socket inside (0600); the directory
// keeps even the path out of other users' reach.
std::string socket_dir() {
  const std::string dir = "/tmp/b70-visiond-" + std::to_string(::getuid());
  if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST)
    throw std::system_error(errno, std::system_category(), "vision: mkdir " + dir);
  struct stat st{};
  if (::stat(dir.c_str(), &st) != 0)
    throw std::system_error(errno, std::system_category(), "vision: stat " + dir);
  if (!S_ISDIR(st.st_mode) || st.st_uid != ::getuid())
    throw std::runtime_error("vision: '" + dir + "' is not this user's directory - remove it, or start "
                             "the daemon yourself and name its socket path");
  // mkdir answers to the umask (a 0777 umask would have stripped everything); chmod does not.
  if (::chmod(dir.c_str(), 0700) != 0)
    throw std::system_error(errno, std::system_category(), "vision: chmod " + dir);
  return dir;
}

}  // namespace

pid_t spawn_daemon(const std::vector<std::string>& argv) {
  const pid_t child = ::fork();
  if (child < 0) throw std::system_error(errno, std::system_category(), "vision: fork b70-visiond");
  if (child == 0) {
    ::unsetenv("ZE_AFFINITY_MASK");   // the daemon seats itself in its own card view (docs/19-vision-sidecar.md)
    std::vector<char*> args;
    for (const auto& s : argv) args.push_back(const_cast<char*>(s.c_str()));
    args.push_back(nullptr);
    ::execv(args[0], args.data());
    std::_Exit(127);   // the parent's greeting loop learns of it as a child that died before binding
  }
  return child;
}

Sidecar Sidecar::open(const SidecarSpec& spec) {
  Sidecar s;
  if (spec.socket == "on") {
    std::string binary = spec.binary.empty() ? exe_dir() + "/b70-visiond" : spec.binary;
    if (::access(binary.c_str(), X_OK) != 0)
      throw std::runtime_error("vision: no runnable b70-visiond at '" + binary +
                               "' - build/install it, or name a daemon already listening by its socket path");
    s.path_ = socket_dir() + "/b70-visiond-" + std::to_string(::getpid()) + ".sock";
    std::vector<std::string> args{binary, "--socket", s.path_};
    if (spec.device) args.insert(args.end(), {"--device", std::to_string(*spec.device)});
    args.insert(args.end(), spec.extra_args.begin(), spec.extra_args.end());
    s.child_ = spawn_daemon(args);
    try {
      // Greet once it binds: taking the card can take seconds (the driver's own init under load), but
      // a dead child is known between two tries - and its startup line, one line above ours in the
      // same stderr, has already named the reason (an out-of-range device quotes the visible count).
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
      for (;;) {
        try {
          s.client_ = std::make_unique<SidecarClient>(s.path_);
          break;
        } catch (const std::system_error& e) {
          // Only the answers that mean "not listening yet" retry: no file at the path, or a bound
          // path nobody accepts on. Anything else - a path the user cannot read, no descriptor
          // free - is a failure of the arrangement, not of timing, and says so now rather than
          // after the whole budget spent on a daemon that will never bind.
          const int why = e.code().value();
          if (why != ENOENT && why != ECONNREFUSED) throw;
        }
        if (::waitpid(s.child_, nullptr, WNOHANG) == s.child_) {
          s.child_ = -1;   // reaped; there is nothing left to stop
          ::unlink(s.path_.c_str());
          throw std::runtime_error("vision: b70-visiond died before its greeting (its line above names the reason)");
        }
        if (std::chrono::steady_clock::now() > deadline) {
          s.stop();   // it holds our socket and answers nobody we can reach: stop waiting on it
          throw std::runtime_error("vision: b70-visiond did not greet within a minute of being started");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    } catch (...) {
      s.stop();   // a greeting refused or mismatched still leaves our daemon behind unless stop() takes it
      throw;
    }
  } else {
    s.path_ = spec.socket;
    try {
      s.client_ = std::make_unique<SidecarClient>(s.path_);
    } catch (const std::system_error& e) {
      throw std::runtime_error("vision: the daemon on '" + s.path_ + "' is not answering: " + e.what());
    }
  }
  return s;
}

Sidecar::Sidecar(Sidecar&& other) noexcept
    : client_(std::move(other.client_)), path_(std::move(other.path_)), child_(other.child_) {
  other.child_ = -1;   // the moved-from object must not stop a daemon that is not its own anymore
}

Sidecar::~Sidecar() {
  stop();
}

void Sidecar::stop() {
  if (child_ == -1) return;   // a daemon named by its socket path is not ours to stop - nor its socket to remove
  // SIGTERM's default action ends the daemon - but the wait is bounded at both stages, so a daemon
  // that traps the signal or is slow in the driver's teardown cannot hang the server's own exit:
  // five seconds on TERM, then SIGKILL, and past that only a task stuck in the kernel can still
  // answer nothing - which is no longer ours to reap. Every answer counts: the child or ECHILD
  // says it is gone, and a number we no longer own gets no signal - a reused pid belongs to
  // somebody else - and no unlink: if ECHILD found it still running, its socket is that
  // daemon's to keep. EINTR (another child dying) and 0 just mean: ask again.
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool signalled = false, killed = false;
  for (;;) {
    const pid_t answer = ::waitpid(child_, nullptr, WNOHANG);
    if (answer == child_) break;   // ours to end, and ended
    if (answer == -1 && errno == ECHILD) {
      child_ = -1;   // reaped behind our back: never ours again - no signal, and the path is the daemon's
      return;
    }
    if (!signalled && answer == 0) {
      ::kill(child_, SIGTERM);
      signalled = true;
    }
    if (std::chrono::steady_clock::now() > deadline) {
      if (killed) break;
      ::kill(child_, SIGKILL);
      killed = true;
      deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  child_ = -1;
  ::unlink(path_.c_str());   // a signal-killed daemon never unlinks its own socket file
}

}  // namespace vision
