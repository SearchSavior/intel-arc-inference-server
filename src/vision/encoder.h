#pragma once
// What turns one encoded image into the feature rows the prompt pass splices in. The daemon holds one
// Encoder behind the socket (docs/19-vision-sidecar.md); today the only Encoder is the deterministic
// stand-in that pins the protocol byte-for-byte until the device-side vision tower lands beside it.
#include <array>
#include <bit>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vision {

// Feature rows cross the socket as their on-wire little-endian bf16 representation. Reading them
// directly into a uint16_t vector is therefore valid only on a little-endian host.
static_assert(std::endian::native == std::endian::little,
              "vision feature rows require a little-endian host");

// What the encoder answers at the handshake: its name, and the numbers the caller needs to lay out
// the prompt around an image - `hidden` (the width of a feature row, bf16 words), `merge` (the patch
// merger's side), and `max_tokens` (the biggest one image may reach, 0 for an encoder that sizes nothing).
// `patch` and `temporal_patch` name the preprocessing grid. `model_id` and `processor_id` are SHA-256
// identities of the snapshot and the effective ProcessorConfig; the stand-in and older peers leave them
// empty or zero. The fields are optional on the wire so an older peer keeps speaking protocol v1.
struct Capabilities {
  std::string name;
  uint32_t hidden = 0;
  uint32_t merge = 0;
  uint32_t max_tokens = 0;
  uint32_t patch = 0;
  uint32_t temporal_patch = 0;
  std::string model_id;
  std::string processor_id;
  bool operator==(const Capabilities&) const = default;
};

// The client-facing result owns its rows. SidecarClient receives the body directly into this vector.
struct EncodeResult {
  uint32_t grid_t = 0, grid_h = 0, grid_w = 0;
  // What the tower saw - for the tower encoder the digest of the grid and the patches
  // (vision/image.h), bit for bit the value the in-process tower hands the prefix cache, so an
  // image's tokens replay whichever process encoded them; the stand-in, whose features are drawn
  // from the bytes sent, reports the sha256 of those. Each daemon keys its own feature cache;
  // this is what the text process keys its prefix cache on.
  std::array<uint8_t, 32> digest{};
  // bf16 rows [grid_t*grid_h*grid_w / merge^2][hidden], host memory, little-endian.
  std::vector<uint16_t> features;
  bool cache_hit = false;
};

// The daemon's result shares its rows with the encoder's LRU. Copying this result copies the pointer,
// not the feature buffer; the socket client deliberately converts back to EncodeResult instead.
struct DaemonEncodeResult {
  uint32_t grid_t = 0, grid_h = 0, grid_w = 0;
  std::array<uint8_t, 32> digest{};
  std::shared_ptr<const std::vector<uint16_t>> features;
  bool cache_hit = false;
};

class Encoder {
 public:
  virtual ~Encoder() = default;
  virtual const Capabilities& capabilities() const = 0;
  // `image`: the encoded bytes (JPEG, PNG - whatever the decoder accepts); min/max_pixels bound the
  // resized area the way the processor's own limits do, 0 for each: the encoder's own. The result is
  // always whole - an image that does not fit the bounds is an error, not a crop.
  virtual DaemonEncodeResult encode(std::span<const uint8_t> image, uint32_t min_pixels, uint32_t max_pixels) = 0;
  // Look up the raw image digest and requested bounds without receiving the image bytes. A miss is
  // nullopt; a hit shares the cached rows and has cache_hit set. Bounds use the same zero-means-
  // checkpoint-default rule as encode().
  virtual std::optional<DaemonEncodeResult> lookup(const std::array<uint8_t, 32>& image_digest, uint32_t min_pixels,
                                                   uint32_t max_pixels) = 0;
};

// The stand-in: same bytes, same features, every time - the grid is a fixed 1x4x4 (4 rows after a
// 2x2 merge), 64 bf16 columns, each drawn from a splitmix64 stream seeded by the digest. It exists
// so the socket, the daemon, the client and the cache are testable end to end, bytes for bytes, on a
// machine with no GPU and no weights; the real tower replaces it behind the same interface.
std::unique_ptr<Encoder> make_fake_encoder();

}  // namespace vision
