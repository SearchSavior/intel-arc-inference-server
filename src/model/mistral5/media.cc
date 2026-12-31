#include "model/mistral5/media.h"

#include <string>
#include <utility>

#include "model/mistral5/picture.h"
#include "model/mistral5/tower.h"
#include "mqb/media_tower/image/units.h"

namespace model::mistral5 {
namespace {

class Pictures final : public img::PictureUnits {
 public:
  Pictures(const mqb::media_tower::Ask& ask, const mqb::media_tower::ImageTower& tower)
      : dir_(ask.dir), cfg_(mistral5_processor_config(dir_)), desc_(tower_desc(dir_, tower)),
        most_(img::most_tiles_of(dir_, cfg_.tile(), desc_.tile(), ask.bounds.most, cfg_.max_tokens())) {
    const uint32_t tile = cfg_.tile();
    const mqb::media_tower::Layout layout{.pad = desc_.image_token_id,
                                          .wrap = {0, desc_.image_end_token_id},
                                          .row_break = desc_.image_break_token_id};
    // Pictures larger than max_image_size are scaled down; small pictures are padded to multiples of tile without a
    // configurable minimum pixel bound.
    describe(dir_, desc_.out, layout, {.least = 0, .most = uint64_t(most_) * tile * tile}, false, most_,
             mistral5_patch_grid(1080, 1920, cfg_).tokens(cfg_.merge_size));
  }

  mqb::media_tower::Tower::Memory memory() const override { return tower_memory(desc_, patches_most()); }
  std::unique_ptr<mqb::media_tower::Tower> tower(l0::Context& card) const override {
    return make_tower(card, dir_, desc_, patches_most());
  }

 protected:
  Size size(uint32_t height, uint32_t width) const override {
    const img::PatchGrid g = mistral5_patch_grid(height, width, cfg_, most_);
    return {{1, g.h / cfg_.merge_size, g.w / cfg_.merge_size}, mistral5_preprocess_bytes(height, width, g, cfg_)};
  }
  mqb::media_tower::Input patches(img::Picture picture) const override {
    return img::input_of(preprocess_mistral5(img::on_white(std::move(picture)), cfg_, most_), 1);
  }

 private:
  uint32_t patches_most() const { return most_ * desc_.tower.merge * desc_.tower.merge; }
  std::string dir_;
  Mistral5ProcessorConfig cfg_;
  TowerDesc desc_;
  uint32_t most_;   // image tokens a picture
};

}  // namespace

std::unique_ptr<mqb::media_tower::Units> media_units(const mqb::media_tower::Ask& ask,
                                                     const mqb::media_tower::ImageTower& tower) {
  return mqb::media_tower::units_of<Pictures>(ask, mqb::media_tower::Kind::Image, has_tower, tower);
}

}  // namespace model::mistral5
