#include "runtime/qwen4exp/qwen4exp_buffers.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include "kernels/qwen4exp_kernels.h"
#include "l0/cmdlist.h"

namespace runtime::qwen4exp {
namespace {
// Layer `layer`'s index among this device's QSA (or GDN) layers.
uint32_t kind_index(const model::Qwen4ExpDesc& d, uint32_t first, uint32_t layer) {
  const bool qsa = d.is_qsa(layer);
  uint32_t n = 0;
  for (uint32_t l = first; l < layer; ++l) n += d.is_qsa(l) == qsa ? 1 : 0;
  return n;
}
size_t kv_rows_bytes(const model::Qwen4ExpDesc& d, uint32_t max_len) { return size_t(max_len) * kv_row_bytes(d); }
}  // namespace

#define Q4_PS persistent_sizes(d, p, dev, len)
#define Q4_SS scratch_sizes(scratch ? *scratch : d, len, mtp ? mtp_rows : kM)
Qwen4ExpBuffers::Qwen4ExpBuffers(l0::Context& ctx, const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                 uint32_t dev, uint32_t len, bool mtp, const model::Qwen4ExpDesc* scratch,
                                 uint32_t mtp_rows, l0::MemKind control_kind)
    : control(ctx, control_kind, Q4_PS.control),
      kv(ctx, l0::MemKind::Device, Q4_PS.kv),
      kv_scale(ctx, l0::MemKind::Device, Q4_PS.kv_scale),
      idx_keys(ctx, l0::MemKind::Device, Q4_PS.idx_keys),
      idx_tail(ctx, l0::MemKind::Device, Q4_PS.idx_tail),
      gdn_state(ctx, l0::MemKind::Device, Q4_PS.gdn_state),
      conv_ring(ctx, l0::MemKind::Device, Q4_PS.conv_ring),
      ple(ctx, l0::MemKind::Device, Q4_PS.ple),
      H(ctx, l0::MemKind::Device, Q4_SS.H),
      xn(ctx, l0::MemKind::Device, Q4_SS.xn),
      x(ctx, l0::MemKind::Device, Q4_SS.x),
      partials(ctx, l0::MemKind::Device, Q4_SS.partials),
      down_f32(ctx, l0::MemKind::Device, Q4_SS.down_f32),
      inj(ctx, l0::MemKind::Device, Q4_SS.inj),
      ab(ctx, l0::MemKind::Device, Q4_SS.ab),
      gdn_o(ctx, l0::MemKind::Device, Q4_SS.gdn_o),
      idx_f32(ctx, l0::MemKind::Device, Q4_SS.idx_f32),
      idx_q(ctx, l0::MemKind::Device, Q4_SS.idx_q),
      scores(ctx, l0::MemKind::Device, Q4_SS.scores),
      list(ctx, l0::MemKind::Device, Q4_SS.list),
      diag(ctx, l0::MemKind::Device, Q4_SS.diag),
      attn_q(ctx, l0::MemKind::Device, Q4_SS.attn_q),
      attn_gate(ctx, l0::MemKind::Device, Q4_SS.attn_gate),
      attn_part(ctx, l0::MemKind::Device, Q4_SS.attn_part),
      attn_out(ctx, l0::MemKind::Device, Q4_SS.attn_out),
      logits_r(ctx, l0::MemKind::Device, Q4_SS.logits_r),
      routes(ctx, l0::MemKind::Device, Q4_SS.routes),
      moe_h(ctx, l0::MemKind::Device, Q4_SS.moe_h),
      y(ctx, l0::MemKind::Device, Q4_SS.y),
      ple_e(ctx, l0::MemKind::Device, Q4_SS.ple_e),
      ple_kv(ctx, l0::MemKind::Device, Q4_SS.ple_kv),
      ple_ids(ctx, l0::MemKind::Device, Q4_SS.ple_ids),
      ple_consts(ctx, l0::MemKind::Device, Q4_SS.ple_consts),
      logits(ctx, l0::MemKind::Device, Q4_SS.logits),
      argmax_part(ctx, l0::MemKind::Device, Q4_SS.argmax_part),
      desc(d),
      placement(p),
      device(dev),
      max_len(len),
      rows(mtp ? mtp_rows : kM) {
  model::validate(p, d);
  if (len % d.idx_compress != 0)
    throw std::invalid_argument("Qwen4ExpBuffers: max_len " + std::to_string(len) + " is not whole indexer blocks");
  if (mtp) {   // the verify's pending GDN rows and (the PLE layer's device) its PLE rows
    const VerifySizes vs = verify_sizes(d, p, dev, mtp_rows);
    gdn_pend = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, vs.gdn_pend);
    if (holds_ple()) {
      ple_gated = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, vs.ple_gated);
      ple_gn = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, vs.ple_gn);
    }
    if (vs.wide_idx) wide_idx = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, vs.wide_idx);
  }
}
#undef Q4_PS
#undef Q4_SS

static void require_kind(const Qwen4ExpBuffers& b, uint32_t layer, bool qsa, const char* what) {
  if (!b.holds(layer))
    throw std::logic_error(std::string("Qwen4ExpBuffers::") + what + ": layer " + std::to_string(layer) +
                           " is not on device " + std::to_string(b.device));
  if (b.desc.is_qsa(layer) != qsa)
    throw std::logic_error(std::string("Qwen4ExpBuffers::") + what + ": layer " + std::to_string(layer) + " is a " +
                           (qsa ? "GDN" : "QSA") + " layer");
}

void* Qwen4ExpBuffers::k_layer(uint32_t layer) const {
  require_kind(*this, layer, true, "k_layer");
  if (pool) return pool->k_layer(layer);
  const uint32_t i = kind_index(desc, placement.first(device), layer);
  return static_cast<uint8_t*>(kv.ptr()) + size_t(i) * 2 * kv_rows_bytes(desc, max_len);
}
void* Qwen4ExpBuffers::v_layer(uint32_t layer) const {
  if (pool) return pool->v_layer(layer);
  return static_cast<uint8_t*>(k_layer(layer)) + kv_rows_bytes(desc, max_len);
}
void* Qwen4ExpBuffers::k_scale_layer(uint32_t layer) const {
  require_kind(*this, layer, true, "k_scale_layer");
  if (pool) return pool->k_scale_layer(layer);
  const uint32_t i = kind_index(desc, placement.first(device), layer);
  return static_cast<uint8_t*>(kv_scale.ptr()) + size_t(i) * 2 * max_len * kv_scale_row_bytes(desc);
}
void* Qwen4ExpBuffers::v_scale_layer(uint32_t layer) const {
  if (pool) return pool->v_scale_layer(layer);
  return static_cast<uint8_t*>(k_scale_layer(layer)) + size_t(max_len) * kv_scale_row_bytes(desc);
}
void* Qwen4ExpBuffers::idx_keys_layer(uint32_t layer) const {
  require_kind(*this, layer, true, "idx_keys_layer");
  if (pool) return pool->idx_keys_layer(layer);
  const uint32_t i = kind_index(desc, placement.first(device), layer);
  return static_cast<uint8_t*>(idx_keys.ptr()) + size_t(i) * (max_len / desc.idx_compress) * idx_key_slot_bytes(desc);
}
void* Qwen4ExpBuffers::tail_layer(uint32_t layer) const {
  require_kind(*this, layer, true, "tail_layer");
  const uint32_t i = kind_index(desc, placement.first(device), layer);
  return static_cast<uint8_t*>(idx_tail.ptr()) + size_t(i) * kIdxTail * desc.idx_dim * 2;
}
void* Qwen4ExpBuffers::gdn_state_layer(uint32_t layer) const {
  require_kind(*this, layer, false, "gdn_state_layer");
  const uint32_t i = kind_index(desc, placement.first(device), layer);
  return static_cast<uint8_t*>(gdn_state.ptr()) + size_t(i) * gdn_state_bytes_per_layer(desc);
}
void* Qwen4ExpBuffers::conv_ring_layer(uint32_t layer) const {
  require_kind(*this, layer, false, "conv_ring_layer");
  const uint32_t i = kind_index(desc, placement.first(device), layer);
  return static_cast<uint8_t*>(conv_ring.ptr()) + size_t(i) * conv_ring_bytes_per_layer(desc);
}

void* Qwen4ExpBuffers::gdn_pend_layer(uint32_t layer) const {
  require_kind(*this, layer, false, "gdn_pend_layer");
  if (!gdn_pend)
    throw std::logic_error("Qwen4ExpBuffers::gdn_pend_layer: no pending rows (the MTP head is not loaded)");
  const uint32_t i = kind_index(desc, placement.first(device), layer);
  return static_cast<uint8_t*>(gdn_pend->ptr()) + size_t(i) * 2 * gdn_pend_layer_bytes(desc);
}
void* Qwen4ExpBuffers::wide_idx_layer(uint32_t layer) const {
  require_kind(*this, layer, true, "wide_idx_layer");
  if (!wide_idx) throw std::logic_error("Qwen4ExpBuffers::wide_idx_layer: no 16-row list rows");
  const uint32_t i = kind_index(desc, placement.first(device), layer);
  return static_cast<uint8_t*>(wide_idx->ptr()) + size_t(i) * rows * desc.idx_n() * 4;
}

size_t Qwen4ExpBuffers::bytes(gs::Group g) const {
  return gs::buffer_bytes<l0::Mem, PersistentSizes, ScratchSizes, VerifySizes>(*this, g);
}

void Qwen4ExpBuffers::zero(l0::CmdList& imm) {
  gs::zero<l0::Mem, PersistentSizes, ScratchSizes, VerifySizes>(*this,
                                                                [&](l0::Mem& m) { imm.fill(m.ptr(), 0u, m.size()); });
}

const l0::Mem* snap_mem(const Qwen4ExpBuffers& b, const Qwen4ExpMtpBuffers* mtp, SnapTensor t) {
  if (const l0::Mem* m = gs::snapshot_buffer<l0::Mem, SnapTensor, PersistentSizes, ScratchSizes, VerifySizes>(b, t))
    return m;
  return mtp ? gs::snapshot_buffer<l0::Mem, SnapTensor, MtpSizes>(*mtp, t) : nullptr;
}

// --- the MTP head's buffers ------------------------------------------------------------------------------
#define Q4_MS mtp_sizes(d, len, rows)
Qwen4ExpMtpBuffers::Qwen4ExpMtpBuffers(l0::Context& ctx, const model::Qwen4ExpDesc& d, uint32_t len, uint32_t rows)
    : hctl(ctx, l0::MemKind::Shared, Q4_MS.hctl),
      kv(ctx, l0::MemKind::Device, Q4_MS.kv),
      kv_scale(ctx, l0::MemKind::Device, Q4_MS.kv_scale),
      idx_keys(ctx, l0::MemKind::Device, Q4_MS.idx_keys),
      idx_tail(ctx, l0::MemKind::Device, Q4_MS.idx_tail),
      hh(ctx, l0::MemKind::Device, Q4_MS.hh),
      list(ctx, l0::MemKind::Device, Q4_MS.list),
      diag(ctx, l0::MemKind::Device, Q4_MS.diag),
      xe(ctx, l0::MemKind::Device, Q4_MS.xe),
      xh(ctx, l0::MemKind::Device, Q4_MS.xh),
      fe(ctx, l0::MemKind::Device, Q4_MS.fe),
      fh(ctx, l0::MemKind::Device, Q4_MS.fh),
      logits(ctx, l0::MemKind::Device, Q4_MS.logits),
      routes(ctx, l0::MemKind::Device, Q4_MS.routes),
      desc(d),
      max_len(len) {
  if (len % d.idx_compress != 0)
    throw std::invalid_argument("Qwen4ExpMtpBuffers: max_len " + std::to_string(len) + " is not whole indexer blocks");
}
#undef Q4_MS

void* Qwen4ExpMtpBuffers::k() const { return pool ? pool->mtp_k() : kv.ptr(); }
void* Qwen4ExpMtpBuffers::v() const {
  return pool ? pool->mtp_v() : static_cast<uint8_t*>(kv.ptr()) + size_t(max_len) * kv_row_bytes(desc);
}
void* Qwen4ExpMtpBuffers::k_scale() const { return pool ? pool->mtp_k_scale() : kv_scale.ptr(); }
void* Qwen4ExpMtpBuffers::v_scale() const {
  return pool ? pool->mtp_v_scale()
              : static_cast<uint8_t*>(kv_scale.ptr()) + size_t(max_len) * kv_scale_row_bytes(desc);
}
void* Qwen4ExpMtpBuffers::keys() const { return pool ? pool->mtp_idx_keys.ptr() : idx_keys.ptr(); }

size_t Qwen4ExpMtpBuffers::bytes() const {
  return bytes(gs::Group::Kv) + bytes(gs::Group::State) + bytes(gs::Group::Scratch);
}
size_t Qwen4ExpMtpBuffers::bytes(gs::Group g) const { return gs::buffer_bytes<l0::Mem, MtpSizes>(*this, g); }

void Qwen4ExpMtpBuffers::zero(l0::CmdList& imm) {
  gs::zero<l0::Mem, MtpSizes>(*this, [&](l0::Mem& m) { imm.fill(m.ptr(), 0u, m.size()); });
}

// --- the KV page pool (several requests) ---------------------------------------------------------------------
#define Q4_PO pool_sizes(d, p, dev, len, hd)
Qwen4ExpPool::Qwen4ExpPool(l0::Context& ctx, const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev,
                           uint32_t len, const model::Qwen4ExpDesc* hd)
    : kv(ctx, l0::MemKind::Device, Q4_PO.kv),
      kv_scale(ctx, l0::MemKind::Device, Q4_PO.kv_scale),
      idx_keys(ctx, l0::MemKind::Device, Q4_PO.idx_keys),
      mtp_kv(ctx, l0::MemKind::Device, Q4_PO.mtp_kv),
      mtp_kv_scale(ctx, l0::MemKind::Device, Q4_PO.mtp_kv_scale),
      mtp_idx_keys(ctx, l0::MemKind::Device, Q4_PO.mtp_idx_keys),
      page_table(ctx, l0::MemKind::Device, Q4_PO.page_table),
      desc(d),
      head(hd),
      placement(p),
      device(dev),
      rows(pool_rows(d, len)),
      cap_pages(kv_pages(len)) {
  model::validate(p, d);
  if (len % d.idx_compress != 0)
    throw std::invalid_argument("Qwen4ExpPool: max_len " + std::to_string(len) + " is not whole indexer blocks");
  // every page as zero as a fresh request's contiguous KV; an entry no page backs reads page 0 (never read or written)
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  for (const l0::Mem* m : {&kv, &kv_scale, &idx_keys, &mtp_kv, &mtp_kv_scale, &mtp_idx_keys, &page_table})
    imm.fill(m->ptr(), 0u, m->size());
}
#undef Q4_PO

static uint32_t pool_index(const Qwen4ExpPool& p, uint32_t layer, const char* what) {
  if (layer < p.placement.first(p.device) || layer >= p.placement.end(p.device) || !p.desc.is_qsa(layer))
    throw std::logic_error(std::string("Qwen4ExpPool::") + what + ": layer " + std::to_string(layer) +
                           " is not a QSA layer of device " + std::to_string(p.device));
  return kind_index(p.desc, p.placement.first(p.device), layer);
}
void* Qwen4ExpPool::k_layer(uint32_t layer) const {
  return static_cast<uint8_t*>(kv.ptr()) + size_t(pool_index(*this, layer, "k_layer")) * 2 * kv_rows_bytes(desc, rows);
}
void* Qwen4ExpPool::v_layer(uint32_t layer) const {
  return static_cast<uint8_t*>(k_layer(layer)) + kv_rows_bytes(desc, rows);
}
void* Qwen4ExpPool::k_scale_layer(uint32_t layer) const {
  return static_cast<uint8_t*>(kv_scale.ptr()) +
         size_t(pool_index(*this, layer, "k_scale_layer")) * 2 * rows * kv_scale_row_bytes(desc);
}
void* Qwen4ExpPool::v_scale_layer(uint32_t layer) const {
  return static_cast<uint8_t*>(k_scale_layer(layer)) + size_t(rows) * kv_scale_row_bytes(desc);
}
void* Qwen4ExpPool::idx_keys_layer(uint32_t layer) const {
  return static_cast<uint8_t*>(idx_keys.ptr()) +
         size_t(pool_index(*this, layer, "idx_keys_layer")) * (rows / desc.idx_compress) * idx_key_slot_bytes(desc);
}
size_t Qwen4ExpPool::bytes(gs::Group g) const { return gs::buffer_bytes<l0::Mem, PoolSizes>(*this, g); }

void Qwen4ExpPool::zero_rows(l0::CmdList& imm, uint32_t page, uint32_t n) const {
  if (n == 0) return;
  const size_t r0 = size_t(page) * kKvPage;
  const uint32_t blk = desc.idx_compress, b0 = page * (kKvPage / blk), nb = (n + blk - 1) / blk;
  // one layer's K / V (rows of `row` bytes over `all` rows a half), its scales likewise, its keys; a fill is whole
  // words (a tp card's scale row is 2 B: an odd count zeroes the next row's scale too, unwritten and zero already)
  const auto zero_kv = [&](void* k, size_t row, size_t all) {
    if (row == 0) return;
    const size_t bytes = (n * row + 3) / 4 * 4;
    imm.fill(static_cast<uint8_t*>(k) + r0 * row, 0u, bytes);              // K
    imm.fill(static_cast<uint8_t*>(k) + (all + r0) * row, 0u, bytes);      // V
  };
  for (uint32_t l = placement.first(device); l < placement.end(device); ++l) {
    if (!desc.is_qsa(l)) continue;
    zero_kv(k_layer(l), kv_row_bytes(desc), rows);
    zero_kv(k_scale_layer(l), kv_scale_row_bytes(desc), rows);
    imm.fill(static_cast<uint8_t*>(idx_keys_layer(l)) + size_t(b0) * idx_key_slot_bytes(desc), 0u,
             size_t(nb) * idx_key_slot_bytes(desc));
  }
  if (head) {
    zero_kv(mtp_k(), kv_row_bytes(*head), rows);
    zero_kv(mtp_k_scale(), kv_scale_row_bytes(*head), rows);
    imm.fill(static_cast<uint8_t*>(mtp_idx_keys.ptr()) + size_t(b0) * idx_key_slot_bytes(*head), 0u,
             size_t(nb) * idx_key_slot_bytes(*head));
  }
}

const l0::Mem* Qwen4ExpPool::snap_mem(SnapTensor t) const {
  switch (t) {
    case SnapTensor::Kv: return &kv;
    case SnapTensor::KvScale: return &kv_scale;
    case SnapTensor::IdxKeys: return &idx_keys;
    case SnapTensor::MtpKv: return head ? &mtp_kv : nullptr;
    case SnapTensor::MtpKvScale: return head ? &mtp_kv_scale : nullptr;
    case SnapTensor::MtpIdxKeys: return head ? &mtp_idx_keys : nullptr;
    default: return nullptr;
  }
}

std::vector<std::pair<void*, size_t>> Qwen4ExpBuffers::lend_regions() const {
  std::vector<std::pair<void*, size_t>> r;
  for (const l0::Mem* m : {&gdn_state, &conv_ring, &H, &xn, &x, &partials, &down_f32, &inj, &ab, &gdn_o, &idx_f32, &idx_q,
                           &scores, &attn_q, &attn_gate, &attn_part, &attn_out, &moe_h, &y, &ple_e, &ple_kv})
    r.push_back({m->ptr(), m->size()});
  for (const std::unique_ptr<l0::Mem>& m : {std::cref(gdn_pend), std::cref(wide_idx), std::cref(ple_gated), std::cref(ple_gn)})
    if (m) r.push_back({m->ptr(), m->size()});
  std::sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  return r;
}

}  // namespace runtime::qwen4exp
