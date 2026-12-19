#pragma once
// b70-serve's vision side (server::VisionIface) for the Qwen family when the tower sits in the
// sidecar: an image part's data URL comes off its base64 here and the bytes cross the socket
// (vision::SidecarClient, docs/19-vision-sidecar.md); the daemon's answer is the feature rows. The
// preprocess, the tower and the daemon's own feature cache are the daemon's - and they are the
// same code and the same digest (the grid and the patches, vision/image.h) the in-process side
// runs (vision_side.h), so a prefix-cache entry written by either backend is a hit for the other.
// This process loads no vision weights: a daemon that is not there fails image requests and text
// serving does not notice.
//
// server::VisionIface splits an encode into header(), decode() and run(); the daemon answers all
// three with one encode call, so the split lives here: header() reads the image's own header
// through vision::probe_image and sizes it with the shared vision::patch_grid - the same two
// calls the in-process side's header() makes, from the same ProcessorConfig, so its token count
// is the same number. decode() sends the bytes and the daemon's rows come back with the grid and
// digest the daemon's preprocess computed; the rows wait in a stash under that digest, and run() -
// which the base calls under the tower's lock - hands them over. Nothing is ever re-sent: an
// image the base kept comes back from its own cache and none of the three steps runs.
#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "cli/vision_side.h"   // VisionSide::max_patches and config, the sizing header() shares
#include "server/images.h"
#include "vision/client.h"
#include "vision/image.h"

namespace cli {

class SidecarVisionSide : public server::VisionIface {
 public:
  // `client`: the greeted sidecar whose handshake the caller has checked against the served model
  // (its encoder is a tower of the snapshot's width and merge side, not the stand-in).
  // `cfg`: the served snapshot's processor config with the --vision-max/min-pixels bounds
  // applied (VisionSide::config) - header() sizes images with it exactly as the in-process side
  // does, and decode() forwards its bounds to every daemon encode.
  // The chat client sends the whole history every turn: the base64 comes off here, and the encode
  // replays from the daemon's feature cache - a local socket round trip is all an image seen costs.
  SidecarVisionSide(vision::SidecarClient& client, uint32_t image_token_id, vision::ProcessorConfig cfg)
      : client_(client), pad_(image_token_id), cfg_(cfg) {}

  uint32_t pad_id() const override { return pad_; }
  uint32_t merge() const override { return cfg_.merge; }

 protected:
  // The image's tokens and decoded pixels, from its header alone - vision::probe_image and
  // vision::patch_grid, the in-process side's own two calls; the refusal and its words are theirs
  // too, so a too-large image is refused identically with or without a daemon.
  Header header(const std::string& url) override {
    const vision::ImageInfo info = vision::probe_image(vision::decode_data_url(url));
    const vision::PatchGrid g = vision::patch_grid(info.height, info.width, cfg_);
    if (uint64_t(g.t) * g.h * g.w > VisionSide::max_patches(cfg_))
      throw std::invalid_argument("the image is sized to " + std::to_string(g.h * cfg_.patch) + " x " +
                                  std::to_string(g.w * cfg_.patch) + " pixels, over --vision-max-pixels " +
                                  std::to_string(cfg_.max_pixels) + ": send a smaller image or lower " +
                                  "--vision-min-pixels");
    return {g.tokens(cfg_.merge), uint64_t(info.width) * info.height};
  }
  // One daemon encode end to end: preprocess, tower, rows. The daemon's refusal (a bad image,
  // bounds it will not encode) arrives as SidecarRefused - the daemon's words, an
  // invalid_argument, the request's 400 like the in-process side's refusals. The rows go to the
  // stash under the digest the daemon's preprocess hashed - run() collects them by that key.
  Decoded decode(const std::string& url) override {
    vision::EncodeResult r = client_.encode(vision::decode_data_url(url), cfg_.min_pixels, cfg_.max_pixels);
    {
      const std::lock_guard<std::mutex> lock(stash_mu_);
      if (stash_.size() == kStash) stash_.pop_front();   // a cancelled encode's rows leave with the oldest
      stash_.emplace_back(r.digest, std::move(r.features));
    }
    return {{r.grid_t, r.grid_h, r.grid_w, r.digest, nullptr}, {}};
  }
  std::vector<uint16_t> run(const Decoded& d) override {
    const std::lock_guard<std::mutex> lock(stash_mu_);
    for (size_t i = stash_.size(); i-- > 0;)
      if (stash_[i].first == d.image.digest) {
        std::vector<uint16_t> features = std::move(stash_[i].second);
        stash_.erase(stash_.begin() + long(i));
        return features;
      }
    throw std::runtime_error("sidecar: the encoded rows for this image are gone - its decode and its tower run "
                             "must be the same daemon call");
  }

 private:
  // decode() and run() pair through the base's encode(), which takes no other image's run between
  // them; the stash holds only rows whose encode died between the two steps, so a handful is
  // always enough.
  static constexpr size_t kStash = 8;
  vision::SidecarClient& client_;
  uint32_t pad_;
  vision::ProcessorConfig cfg_;
  std::mutex stash_mu_;
  std::deque<std::pair<std::array<uint8_t, 32>, std::vector<uint16_t>>> stash_;
};

}  // namespace cli
