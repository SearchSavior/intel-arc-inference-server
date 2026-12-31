#pragma once
// Media input: a file of a request (a picture, a clip of sound) turned into rows of its prompt.
//
// One flow for every model and every kind of file, written once (mqb/media_tower/engine.h): read the file as far as its header
// for the rows it takes in the prompt, decode and prepare it on the request's thread within a budget of host memory,
// run the model's tower over it on a card, keep the rows by the file's hash, hand them to the prompt pass. A model
// brings its side as mqb::media_tower::Units (mqb/media_tower/units.h): data, the host preparation of its own processor, and the
// launches of its tower's layers. Nothing here names a model or a kind of tower.
//
// The rows of a file lie in host memory, whatever made them: every card of a copy embeds every prompt row, a copy
// on other cards and the process beside this one (mqb/media_tower/remote.h) take the same rows, and they are kept by hash
// between requests.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mqb::media_tower {

// What a file is. A model takes the kinds it has units for.
enum class Kind : uint8_t { Image, Audio };
inline constexpr size_t kKinds = 2;
constexpr std::string_view word(Kind kind) { return kind == Kind::Image ? "image" : "audio"; }

// A file as a request sends it: its bytes still encoded (a JPEG, a PNG, a WAV), with the format the request names
// where it names one; or sound already decoded, as samples.
struct File {
  Kind kind = Kind::Image;
  std::span<const uint8_t> bytes{};
  std::string_view format{};          // "", or the request's word for it ("wav", "mp3", "flac")
  std::span<const float> samples{};   // decoded sound, frames of `channels` values at `rate` a second
  uint32_t rate = 0, channels = 1;
};
using Digest = std::array<uint8_t, 32>;   // SHA-256

// The sizes a file may have, in its kind's measure: pixels of a picture, samples of a clip at the tower's rate.
// 0: the checkpoint's own. A file past `most` is refused, never cut; one under `least` is scaled up where the
// model's processor does that (Info::scales).
struct Bounds {
  uint64_t least = 0, most = 0;
};

// A file's rows as the tower lays them out, before any position is given: t x h x w, a clip of sound 1 x 1 x rows.
struct Grid {
  uint32_t t = 1, h = 1, w = 0;
  constexpr uint32_t rows() const { return t * h * w; }
};

// What a file's header says, nothing decoded.
struct Probed {
  Kind kind = Kind::Image;
  Digest key{};             // of the file as sent and the bounds: what its rows are kept by (the flow's, not a model's)
  Grid grid{};              // its rows in the prompt
  uint64_t host_bytes = 0;  // the host memory its decode and preparation hold at their peak (0: its rows are kept)
  uint64_t size = 0;        // in Bounds' measure (0: kept)
};

// A file's rows: bf16 [grid.rows()][width], host memory, shared by the cache, the requests that sent the file and
// their chats while they hold it.
struct Rows {
  Kind kind = Kind::Image;
  Grid grid{};
  Digest digest{};          // of what the tower saw (its grid and input): what a stored chat is keyed by
  std::shared_ptr<const std::vector<uint16_t>> bf16{};
  double prepare_s = 0, tower_s = 0;   // 0: the rows were kept
};

// Refusals of a file (the request's 400) are std::invalid_argument; no room for it is std::bad_alloc, a tower run that
// failed or passed its bound is Failed: the server's state, not the file's (503). None of them touches another request.
struct Cancelled : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct Failed : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// How a model's prompt holds a file: what the chat format wrote one of (`pad`), what stands around its rows, and
// which positions its rows take.
enum class Positions : uint8_t {
  Index,   // a row is a token like any other: its position is its index
  Grid,    // a row's position is (t, h, w) of its place in the file's grid; the tokens behind a file go on past it
};
struct Layout {
  uint32_t pad = 0;   // the id the chat format writes once a file; each row stands at one (0: no file of the kind)
  std::pair<uint32_t, uint32_t> wrap{0, 0}; // ids before and behind a file's rows; 0, 0: none
  uint32_t row_break = 0;                   // id between rows of a 2D grid (h - 1 of them); 0: none
  Positions positions = Positions::Index;
  // Non-row marker tokens added around and between the rows of a file of `g`.
  constexpr uint64_t extra(Grid g) const {
    return (wrap.first != 0 ? 1u : 0u) + (wrap.second != 0 ? 1u : 0u) +
           (row_break != 0 && g.h > 1 ? uint64_t(g.h) - 1 : 0u);
  }
};
using Layouts = std::array<Layout, kKinds>;   // by Kind

struct Info;   // mqb/media_tower/units.h: what a kind of file is to the served model

// What the HTTP side holds for a kind of file: the flow in this process (mqb::media_tower::Engine) or behind a socket
// (mqb::media_tower::Remote). Thread-safe: requests call it from their own threads.
class Encoder {
 public:
  virtual ~Encoder() = default;
  virtual const Info* info(Kind kind) const = 0;   // null: the model takes no file of the kind
  bool takes(Kind kind) const { return info(kind) != nullptr; }
  Layouts layouts() const;                         // how a prompt holds the files (place)
  // The file's header. Throws std::invalid_argument naming what is wrong with it.
  virtual Probed probe(const File& file) = 0;
  // Its rows: kept ones, or the file decoded and prepared on this thread and run through the tower, as many files
  // a run as the tower takes. `gone`: the request ended; checked while it waits (Cancelled).
  virtual Rows encode(const File& file, const Probed& probed, const std::function<bool()>& gone) = 0;
};

// A prompt with its files' rows in place: the ids the prompt pass reads, the keys the prefix cache matches (a
// file's rows stand as ids made of its digest), and each file's rows with the token they start at.
struct Placed {
  std::vector<uint32_t> ids, keys;
  struct At {
    uint32_t at = 0;
    Rows rows;
    uint32_t row_width = 0;   // 0: contiguous rows; > 0: strips of `row_width` rows parted by one break token each
    // Prompt positions spanned from `at` to the end of the file's last row.
    uint64_t span(uint32_t width) const {
      const uint64_t n = rows.bf16->size() / width;
      return row_width == 0 || n == 0 ? n : n + (n / row_width - 1);
    }
  };
  std::vector<At> files;   // their rows replace the embedding's at tokens [at, at + rows): shared, not copied
  // Positions::Grid: every token's (t, h, w), and what a token behind them adds to its index. Empty and 0: a token's
  // position is its index.
  std::vector<std::array<uint32_t, 3>> pos;
  int32_t shift = 0;
};
// `ids`: the prompt as the chat format wrote it, one pad of its kind a file, in the files' order. Throws
// std::invalid_argument where the pads are not one a file.
Placed place(std::span<const uint32_t> ids, std::span<const Rows> files, const Layouts& layouts);
// The ids alone, from the headers: what /tokenize counts.
std::vector<uint32_t> place_ids(std::span<const uint32_t> ids, std::span<const Probed> files, const Layouts& layouts);

// The files' rows are whole rows of `width` values and follow each other without an overlap: the token behind the last
// one. Throws std::invalid_argument, `who` in front of what is wrong.
inline uint64_t check_rows(const Placed& placed, uint32_t width, const std::string& who) {
  uint64_t end = 0;
  for (const Placed::At& file : placed.files) {
    const size_t values = file.rows.bf16->size();
    if (values == 0 || values % width != 0)
      throw std::invalid_argument(who + "a row block of " + std::to_string(values) + " values is not whole rows of " + std::to_string(width));
    const size_t n = values / width;
    if (file.row_width != 0 && n % file.row_width != 0)
      throw std::invalid_argument(who + "a row block of " + std::to_string(n) + " rows is not whole strips of " +
                                  std::to_string(file.row_width));
    if (file.at < end) throw std::invalid_argument(who + "the row blocks overlap or are not ascending");
    end = uint64_t(file.at) + file.span(width);
  }
  return end;
}

// ... of a model whose positions are the token index, whatever the files: rows with positions of their own are refused.
inline void check_indexed(const Placed& placed, uint32_t width, const std::string& who) {
  if (!placed.pos.empty() || placed.shift != 0)
    throw std::invalid_argument(who + "its positions are the token index: pos and shift must be empty");
  check_rows(placed, width, who);
}

// f(the first row counted from `pos`, the rows, their bf16 values) for each run of files' rows of `placed` inside
// positions [pos, pos + rows), in the request's order. `width`: the values a row. Null: nothing.
template <class F>
void rows_in(const Placed* placed, uint32_t pos, uint32_t rows, uint32_t width, F&& f) {
  if (!placed) return;
  for (const Placed::At& file : placed->files) {
    const std::span<const uint16_t> bf16 = *file.rows.bf16;
    const uint32_t total = uint32_t(bf16.size() / width);
    if (file.row_width == 0) {
      const uint32_t first = std::max(file.at, pos);
      const uint32_t end = std::min(file.at + total, pos + rows);
      if (first < end) f(first - pos, end - first, bf16.subspan(size_t(first - file.at) * width, size_t(end - first) * width));
      continue;
    }
    const uint32_t rw = file.row_width, strips = total / rw;
    for (uint32_t s = 0; s < strips; ++s) {
      const uint32_t start = file.at + s * (rw + 1);
      const uint32_t first = std::max(start, pos);
      const uint32_t end = std::min(start + rw, pos + rows);
      if (first < end)
        f(first - pos, end - first, bf16.subspan((size_t(s) * rw + (first - start)) * width, size_t(end - first) * width));
    }
  }
}

}  // namespace mqb::media_tower
