#pragma once
// The launches of a vision tower, once for every tower: the patches in from host memory, the transformer's layers over
// all of a picture's rows, the projector and the rows out to host memory. A walk records one picture into the list it
// is handed; it submits nothing and waits for nothing. What a tower's layers are is data (Body, Layer) and three calls
// it gives the layers' walk: a product's weight (a stored one, or one its launches unpack first), the kernel that turns
// the fused product into rotated queries, keys and values, and the segments a layer attends in.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "kernels/media/kernels.h"
#include "mqb/media_tower/units.h"
#include "mqb/media_tower/weights.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/kernels.h"

namespace mqb::media_tower::image {

using kernels::media::Epi;

// Where the scratch of one picture's rows lies. The fp32 sums (`sums`), the activations (`act`) and the stagings of the
// patches (`in`) and the rows (`out`) hold a chunk of the products however large the picture; the residual (`x`), the
// norm's and the attention's output (`xn`) and the queries, keys and values (`qkv`) hold every row.
struct Scratch {
  static constexpr uint32_t kChunk = 2048;
  uint32_t rows = 0, chunk = 0;   // the rows the buffers hold, a multiple of 256; the rows of a chunk
  size_t x = 0, xn = 0, qkv = 0, slab = 0, sums = 0, act = 0, out = 0, in = 0;
  size_t bytes = 0;               // of the allocation, with what a tower puts behind these
};
struct ScratchAsk {
  uint32_t rows = 0;                              // of the largest picture
  uint32_t hidden = 0, heads = 0, head_dim = 0;
  size_t x_least = 0, xn_least = 0;               // values the projector reads of them, past the rows
  size_t slab = 0;                                // values of a weight unpacked before its product; 0: none
  uint32_t sums = 0, act = 0, out = 0, in = 0;    // the widest product, activation, a row, a patch
};
Scratch scratch(Cut& cut, const ScratchAsk& ask);

// The layers of a tower: pre-norm, a fused q || k || v product, the attention of whole segments, two residual adds.
struct Body {
  uint32_t hidden = 0, heads = 0, head_dim = 0;
  uint32_t mlp = 0;                 // as the second product reads it (pad_k)
  const char* norm = nullptr;       // the builds: the layer norm (media_layer_norm), the attention (media_flash_attn) ...
  const char* attention = nullptr;
  uint32_t queries = 0;             // ... and the rows a work-group of it takes
  Epi act = Epi::GeluTanh, add = Epi::Resid;
};
enum class Product { Qkv, Attention, Up, Down };
struct Layer {
  const uint16_t *norm1 = nullptr, *norm1_bias = nullptr, *qkv_bias = nullptr, *out_bias = nullptr, *scale1 = nullptr;
  const uint16_t *norm2 = nullptr, *norm2_bias = nullptr, *up_bias = nullptr, *down_bias = nullptr, *scale2 = nullptr;
};
struct Segment {
  uint32_t first = 0, rows = 0;
};

class Walk {
 public:
  // `memory`: the tower's scratch. `host`: values a run stages; they and what the copies read lie
  // still until the list has ended.
  Walk(l0::Context& card, l0::CmdList& list, mqb::prefill::KernelCache& kernels, void* memory, const Scratch& at,
       std::vector<uint16_t>& host)
      : cx(card, list), kernels_(kernels), at_(at), host_(host), memory_(static_cast<uint8_t*>(memory)) {}

  uint16_t* at(size_t off) const { return reinterpret_cast<uint16_t*>(memory_ + off); }
  uint16_t* x() const { return at(at_.x); }
  uint16_t* xn() const { return at(at_.xn); }
  uint16_t* qkv() const { return at(at_.qkv); }
  uint16_t* slab() const { return at(at_.slab); }
  uint16_t* act() const { return at(at_.act); }
  uint16_t* out() const { return at(at_.out); }
  float* sums() const { return reinterpret_cast<float*>(at(at_.sums)); }
  uint32_t rows() const { return at_.rows; }   // the rows a head's slot of qkv holds
  l0::Kernel& kernel(const std::string& binary, const char* entry) { return kernels_(binary, entry); }

  // f(first, count) for the chunks of `rows` rows.
  template <class F>
  void chunks(uint32_t rows, F&& f) const {
    for (uint32_t r = 0; r < rows; r += at_.chunk) f(r, std::min(at_.chunk, rows - r));
  }

  // sums [rows][pad_n(N)] = in [rows][K] x weight [K][pad_n(N)]. The rows up to the 256-row tile past the last are
  // computed and never read: the buffers hold them.
  void product(const uint16_t* in, uint32_t rows, uint32_t K, const uint16_t* weight, uint32_t N);
  // The sums plus a bias through `e` into bf16 [rows][N]; `scale`: the vector ResidScaled takes.
  void finish(Epi e, uint32_t rows, uint32_t N, const uint16_t* bias, uint16_t* to, const uint16_t* scale = nullptr);
  // Both: one linear layer.
  void linear(const uint16_t* in, uint32_t rows, uint32_t K, const uint16_t* weight, uint32_t N, const uint16_t* bias,
              Epi e, uint16_t* to, const uint16_t* scale = nullptr) {
    product(in, rows, K, weight, N);
    finish(e, rows, N, bias, to, scale);
  }
  void norm(const char* build, const uint16_t* from, uint16_t* to, const uint16_t* weight, const uint16_t* bias,
            uint32_t rows);
  void attend(const Body& b, const Segment& s);

  // The patches [n][dim] from host memory through their embedding `weight` (N = hidden) a chunk at a time, padded with
  // zeros to pad_k(dim); f(first, count) records what makes rows of the sums.
  template <class F>
  void patches(const media_tower::Input& in, const uint16_t* weight, uint32_t hidden, F&& f) {
    const uint32_t K = pad_k(in.dim);
    const uint16_t* from = padded(in);
    chunks(in.grid.rows(), [&](uint32_t r0, uint32_t r) {
      cx.copy(at(at_.in), from + size_t(r0) * K, size_t(r) * K * 2);
      product(at(at_.in), r, K, weight, hidden);
      f(r0, r);
    });
  }
  // Two such ends over patches in 2 x 2 blocks of an h x w grid, whose places the kernels count themselves: the bias and
  // the learned positions added into `to`; and q || k || v split by head and rotated into qkv().
  void embed(const char* build, uint32_t hidden, const uint16_t* bias, const uint16_t* positions, uint16_t* to,
             uint32_t r0, uint32_t r, uint32_t h, uint32_t w);
  void rotate(const char* build, uint32_t hidden, const uint16_t* bias, const uint16_t* frequencies, uint32_t r0,
              uint32_t r, uint32_t h, uint32_t w);

  // Every layer over x()'s first `rows` rows.
  //   weight(l, Product)          the product's weight, ahead of each use of it
  //   split(layer, r0, r)         the sums of q || k || v into qkv()
  //   segments(l)                 what layer l attends in
  //   behind(l)                   after the layer (a test's stages)
  template <class Weight, class Split, class Segments, class Behind>
  void layers(const Body& b, std::span<const Layer> all, uint32_t rows, Weight&& weight, Split&& split,
              Segments&& segments, Behind&& behind) {
    const uint32_t H = b.hidden;
    for (uint32_t l = 0; l < all.size(); ++l) {
      const Layer& a = all[l];
      norm(b.norm, x(), xn(), a.norm1, a.norm1_bias, rows);
      const uint16_t* w = weight(l, Product::Qkv);
      chunks(rows, [&](uint32_t r0, uint32_t r) {
        product(xn() + size_t(r0) * H, r, H, w, 3 * H);
        split(a, r0, r);
      });
      // its output goes to xn(): the products above have read the norm's
      for (const Segment& s : segments(l)) attend(b, s);
      w = weight(l, Product::Attention);
      chunks(rows, [&](uint32_t r0, uint32_t r) {
        linear(xn() + size_t(r0) * H, r, H, w, H, a.out_bias, b.add, x() + size_t(r0) * H, a.scale1);
      });
      norm(b.norm, x(), xn(), a.norm2, a.norm2_bias, rows);
      chunks(rows, [&](uint32_t r0, uint32_t r) {
        const uint16_t* up = weight(l, Product::Up);
        linear(xn() + size_t(r0) * H, r, H, up, b.mlp, a.up_bias, b.act, act());
        const uint16_t* down = weight(l, Product::Down);
        linear(act(), r, b.mlp, down, H, a.down_bias, b.add, x() + size_t(r0) * H, a.scale2);
      });
      behind(l);
    }
  }

  // `rows` finished rows of `width` values in out(), to host memory from row `first` on.
  void deliver(uint16_t* host, uint32_t first, uint32_t rows, uint32_t width) {
    cx.copy(host + size_t(first) * width, out(), size_t(rows) * width * 2);
  }
  // A point a test compares: `rows` rows of `width` values to a stage of this name; nothing where none are asked.
  // `runs`: the rows lie in another order on the card, {the row they go to, how many} one run behind the other.
  void keep(std::vector<media_tower::Tower::Stage>* stages, std::string name, const uint16_t* from, uint32_t rows,
            uint32_t width, std::span<const Segment> runs = {});

  mqb::prefill::Context cx;

 private:
  const uint16_t* padded(const media_tower::Input& in);
  mqb::prefill::KernelCache& kernels_;
  Scratch at_;
  std::vector<uint16_t>& host_;
  uint8_t* memory_;
};

}  // namespace mqb::media_tower::image
