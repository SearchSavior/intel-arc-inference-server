#pragma once
// Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview) as data: the text model and its drafting layer, read
// from the release's params.json. Every size is the file's, so another model of the architecture is another
// descriptor; the forms the engine computes are held to it, and a key that asks for another one is refused by name.
//
//   blocks    a mixer and at most one feed-forward behind it, in the order of `hybrid_layer_pattern`: M the gated
//             delta, * the sparse attention, E the experts, - the dense feed-forward. The release: 72 sublayers in 40
//             blocks, 20 ME, 8 *E, 4 M- and 8 M
//   streams   the residual is 3 rows of `hidden`: a sublayer reads a weighted sum of them through an RMSNorm, and is
//             written back into each with a weight of its own
//   delta     24 heads; a token is three key-value updates of a 64 x 128 state a head, read by one query
//   sparse    16 query heads on one K/V head, no positions, over the `topk` positions its index scores best; K, V and
//             the index's keys in FP8
//   experts   512 of 768 -> 4096 -> 768 in MXFP4, 10 a token by a sigmoid router with a bias, and one shared expert;
//             router and experts read the streams as they are in front of the block's mixer
//   draft     one layer more: a sparse attention with K/V in bf16 and experts of its own on one plain residual
//
// The vision tower's sizes are in model/mistral5/tower.h. tools/oracle/nemochonk_ref.py is the text reference and
// tools/oracle/mistral5_vision_ref.py the image reference.
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "common/json.h"

namespace model::mistral5 {

enum class Mixer : uint8_t { Delta, Sparse };
enum class Feed : uint8_t { None, Dense, Experts };

struct Block {
  Mixer mixer = Mixer::Delta;
  Feed feed = Feed::None;
  uint32_t mixer_layer = 0, feed_layer = 0;   // the sublayers' numbers, as the checkpoint counts them
  uint32_t mixer_at = 0, feed_at = 0;         // how many of the same kind stand in front of it
  bool operator==(const Block&) const = default;
};

struct Delta {
  uint32_t heads = 0, qk_dim = 0, v_dim = 0, conv = 0, updates = 0;   // 24, 128, 64, 4, 3
  uint32_t q_n() const { return heads * qk_dim; }                     // 3072
  uint32_t k_n() const { return q_n() * updates; }                    // 9216
  uint32_t gate_n() const { return heads * v_dim; }                   // 1536: the output's width, and its gate's
  uint32_t v_n() const { return gate_n() * updates; }                 // 4608
  uint32_t conv_n() const { return q_n() + k_n() + v_n(); }           // 16896 channels
  bool operator==(const Delta&) const = default;
};
struct Index {   // which positions a sparse attention reads
  uint32_t topk = 0, heads = 0, dim = 0;                              // 2048, 4, 128
  double eps = 0;                                                     // its LayerNorms': 1e-6
  bool operator==(const Index&) const = default;
};
struct Experts {
  uint32_t count = 0, top = 0, hidden = 0, inter = 0, shared_inter = 0;   // 512, 10, 768, 4096, 4096
  double scale = 0;                                                       // 3.16
  bool operator==(const Experts&) const = default;
};

struct Mistral5Desc {
  uint32_t hidden = 0, vocab = 0, trained_max_len = 0, streams = 0;   // 3072, 262144, 1048576, 3
  uint32_t dense_inter = 0;                                           // 12288
  uint32_t q_heads = 0, head_dim = 0;                                 // 16, 256: the sparse attention's; one K/V head
  uint32_t scale_block = 0;                                           // 32: the columns one FP8 or FP4 scale stands for
  uint32_t draft_layers = 0, draft_depth = 0;                         // 1, 3
  double eps = 0, max_forget = 0, act_clamp = 0;                      // 1e-5, 0.1, 16
  Delta delta;
  Index index;
  Experts experts;
  std::vector<Block> blocks;
  bool operator==(const Mistral5Desc&) const = default;

  uint32_t q_n() const { return q_heads * head_dim; }                 // 4096
  uint32_t delta_blocks() const { return with(Mixer::Delta); }        // 32
  uint32_t sparse_blocks() const { return with(Mixer::Sparse); }      // 8
  uint32_t expert_blocks() const { return with(Feed::Experts); }      // 28
  uint32_t dense_blocks() const { return with(Feed::Dense); }         // 4

 private:
  uint32_t with(Mixer m) const;
  uint32_t with(Feed f) const;
};

// The blocks of a pattern. Throws naming the letter and its place, and a feed-forward without a mixer in front of it.
std::vector<Block> blocks_of(std::string_view pattern);
// params.json -> the descriptor. Throws naming the key that is missing or asks for a form the engine does not compute.
Mistral5Desc mistral5_desc(const common::json::Value& params);
// Mistral 5 Nano, for what a start asks before it has read the files.
const Mistral5Desc& nano();

}  // namespace model::mistral5
