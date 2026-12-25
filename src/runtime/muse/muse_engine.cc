#include "runtime/muse/muse_engine.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "common/bf16.h"
#include "common/json.h"
#include "kernels/kernels.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "model/dflash.h"
#include "runtime/control.h"
#include "runtime/prefill_chunks.h"

namespace runtime::muse {
namespace {

using model::MuseLinearId;

// Each linear's split-K slices and column-unroll mode: the fastest of muse_gemv_test's on the card (us):
// q|k|v|g 55.5 at S=2 (b2da4), o_proj 26.0 at S=4 (b2da2), gate|up 239.6 at S=1 (nc2a2), down 119.6 at S=4 (b2da2),
// lm_head 1260.2 at S=4 (nc2a2).
struct LinearCfg {
  uint32_t S;
  bool nc2;
};
LinearCfg linear_cfg(MuseLinearId id) {
  if (id == MuseLinearId::QkvG) return {2, false};
  if (id == MuseLinearId::GateUp) return {1, true};
  if (id == MuseLinearId::LmHead) return {4, true};
  return {4, false};
}

constexpr uint32_t kArgmaxGroups = (202048 + 1023) / 1024;

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("muse: cannot read " + path);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

}  // namespace

std::unique_ptr<l0::Mem> MuseEngine::up(const void* p, size_t bytes) {
  const size_t sz = std::max<size_t>(bytes, 64);
  auto m = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, sz);
  vram_used_ += sz;
  if (p && bytes) imm_.copy(m->ptr(), p, bytes);
  return m;
}

l0::Kernel& MuseEngine::kernel(const std::string& bin, const char* entry) {
  const std::string key = bin + ":" + entry;
  launched_kernels_.insert(key);
  auto it = kers_.find(key);
  if (it != kers_.end()) return it->second;
  auto& mod = mods_[bin];
  if (!mod) mod = std::make_unique<l0::Module>(ctx_, kernels::path(bin));
  return kers_.emplace(key, mod->kernel(entry)).first->second;
}

MuseEngine::MuseEngine(l0::Context& ctx, const std::string& snapshot, uint32_t max_len, bool taps, bool pf_w4a8,
                       bool deterministic, uint32_t max_num_seqs)
    : ctx_(ctx),
      q_(ctx),
      fence_(q_),
      imm_(l0::CmdList::immediate(ctx)),
      d_(model::muse15_desc(common::json::parse(slurp(snapshot + "/config.json")))),
      max_len_(max_len),
      seqs_(max_num_seqs),
      slots_(max_num_seqs),
      pf_w4a8_(pf_w4a8),
      deterministic_(deterministic),
      list_(l0::CmdList::regular(ctx)) {
  if (seqs_ == 0 || seqs_ > kMaxSeqs)
    throw std::invalid_argument("muse: max_num_seqs must be in 1.." + std::to_string(kMaxSeqs));
  const auto load_t0 = std::chrono::steady_clock::now();
  const std::string dir = snapshot.ends_with("/") ? snapshot : snapshot + "/";
  if (std::filesystem::exists(dir + "qat_quantization_spec.json"))
    model::check_muse15_qat_spec(d_, common::json::parse(slurp(dir + "qat_quantization_spec.json")));
  const std::function<bool(const std::string&)> vision = [this](const std::string& n) {
    if (loader::muse_is_vision_name(n)) {
      ++vision_skipped_;
      return true;
    }
    return false;
  };
  const loader::SafetensorsSet set(dir, vision);   // the vision shard is not opened
  loader::MuseCheckpoint ck(d_, set);
  ck.check_names();
  loader::LayerReadAhead ahead(set, "model.language_model.", d_.layers);

  // Two pinned host staging slots: CPU threads repack directly into one slot while the DMA thread copies the other
  // to Device VRAM and LayerReadAhead O_DIRECT-reads the next layer from disk.
  struct CopyOp {
    void* dst;
    size_t off, bytes;
  };
  struct StagedDma {
    l0::CmdList imm;
    std::vector<l0::Mem> bufs;
    std::vector<unsigned> free;
    std::deque<std::pair<unsigned, std::vector<CopyOp>>> jobs;
    std::mutex mu;
    std::condition_variable cv;
    std::exception_ptr err;
    bool stop = false;
    double busy = 0.0, waited = 0.0;
    std::thread thread;
    StagedDma(l0::Context& ctx, size_t slot_bytes) : imm(l0::CmdList::immediate(ctx)) {
      for (unsigned i = 0; i < 2; ++i) {
        bufs.emplace_back(ctx, l0::MemKind::Host, slot_bytes);
        free.push_back(i);
      }
      thread = std::thread([this] {
        for (;;) {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&] { return !jobs.empty() || stop; });
          if (jobs.empty()) return;
          auto job = std::move(jobs.front());
          jobs.pop_front();
          lk.unlock();
          const auto t0 = std::chrono::steady_clock::now();
          std::exception_ptr e;
          try {
            const uint8_t* base = bufs[job.first].as<uint8_t>();
            for (const CopyOp& op : job.second) imm.copy(op.dst, base + op.off, op.bytes);
          } catch (...) {
            e = std::current_exception();
          }
          lk.lock();
          busy += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          if (e && !err) err = e;
          free.push_back(job.first);
          cv.notify_all();
        }
      });
    }
    ~StagedDma() {
      {
        const std::lock_guard<std::mutex> g(mu);
        jobs.clear();
        stop = true;
      }
      cv.notify_all();
      thread.join();
    }
    unsigned acquire() {
      std::unique_lock<std::mutex> lk(mu);
      const auto w0 = std::chrono::steady_clock::now();
      cv.wait(lk, [&] { return !free.empty() || err; });
      waited += std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
      if (err) std::rethrow_exception(err);
      const unsigned s = free.back();
      free.pop_back();
      return s;
    }
    void submit(unsigned slot, std::vector<CopyOp> ops) {
      {
        const std::lock_guard<std::mutex> g(mu);
        jobs.emplace_back(slot, std::move(ops));
      }
      cv.notify_all();
    }
    void finish() {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return (jobs.empty() && free.size() == 2) || err; });
      if (err) std::rethrow_exception(err);
    }
  };
  const size_t kSlotBytes = std::max<size_t>(size_t(256) << 20, loader::muse_layer_bytes(d_) + 4096);
  StagedDma dma(ctx_, kSlotBytes);
  auto alloc_dev = [&](size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 64);
    vram_used_ += sz;
    return std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, sz);
  };
  auto par_memcpy = [](void* dst, const void* src, size_t bytes) {
    const unsigned nt = bytes >= (size_t(4) << 20) ? 8u : 1u;
    if (nt == 1u) {
      std::memcpy(dst, src, bytes);
      return;
    }
    const size_t chunk = (bytes + nt - 1) / nt;
    std::vector<std::thread> pool;
    pool.reserve(nt - 1);
    for (unsigned t = 1; t < nt; ++t) {
      const size_t off = size_t(t) * chunk;
      if (off < bytes)
        pool.emplace_back([=] {
          std::memcpy(static_cast<uint8_t*>(dst) + off, static_cast<const uint8_t*>(src) + off,
                      std::min(chunk, bytes - off));
        });
    }
    std::memcpy(dst, src, std::min(chunk, bytes));
    for (std::thread& th : pool) th.join();
  };

  // Start tail O_DIRECT read (lm_head + embed_tokens + final norm) concurrently with the final layer's repack/DMA.
  std::vector<const loader::TensorInfo*> tail_ts;
  for (const char* base : {"lm_head", "model.language_model.embed_tokens"})
    for (const char* sfx : {".weight_packed", ".weight_scale", ".weight_offset"})
      tail_ts.push_back(&set.tensors().at(std::string(base) + sfx));
  tail_ts.push_back(&set.tensors().at("model.language_model.norm.weight"));
  const std::vector<loader::FileRange> tail_r = set.ranges(tail_ts);
  std::future<size_t> tail_fut;

  const std::vector<MuseLinearId> ids = d_.layer_linears();
  layers_.resize(d_.layers);
  double repack_s = 0.0, tail_disk_s = 0.0;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    ahead.before(l);
    if (l + 1 == d_.layers)
      tail_fut = std::async(std::launch::async, [&] { return set.read_mapped(tail_r, loader::LayerReadAhead::kReaders); });
    const unsigned slot = dma.acquire();
    uint8_t* base = dma.bufs[slot].as<uint8_t>();
    size_t off = 0;
    auto bump = [&](size_t bytes) {
      off = (off + 63) & ~size_t(63);
      const size_t at = off;
      off += bytes;
      return at;
    };
    Layer& L = layers_[l];
    std::vector<CopyOp> ops;
    ops.reserve(13);
    uint32_t* c_ptrs[4];
    uint16_t *s_ptrs[4], *o_ptrs[4];
    for (size_t i = 0; i < ids.size(); ++i) {
      const model::MuseLinear w = d_.linear(ids[i]);
      const LinearCfg cfg = linear_cfg(ids[i]);
      const size_t cb = size_t(w.K / 8) * w.N * 4, sb = size_t(w.K / 256) * w.N * 2;
      Linear& dl = L.lin[i];
      dl.K = w.K;
      dl.N = w.N;
      dl.S = cfg.S;
      dl.nc2 = cfg.nc2;
      dl.codes = alloc_dev(cb);
      dl.scale = alloc_dev(sb);
      dl.offset = alloc_dev(sb);
      const size_t co = bump(cb), so = bump(sb), oo = bump(sb);
      c_ptrs[i] = reinterpret_cast<uint32_t*>(base + co);
      s_ptrs[i] = reinterpret_cast<uint16_t*>(base + so);
      o_ptrs[i] = reinterpret_cast<uint16_t*>(base + oo);
      ops.push_back({dl.codes->ptr(), co, cb});
      ops.push_back({dl.scale->ptr(), so, sb});
      ops.push_back({dl.offset->ptr(), oo, sb});
      weight_bytes_ += cb + 2 * sb;
    }
    const size_t nb = size_t(4) * d_.hidden * 4, no = bump(nb);
    L.norms = alloc_dev(nb);
    ops.push_back({L.norms->ptr(), no, nb});
    const auto r0 = std::chrono::steady_clock::now();
    ck.repack_layer_into(l, c_ptrs, s_ptrs, o_ptrs, reinterpret_cast<float*>(base + no));
    repack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
    dma.submit(slot, std::move(ops));
    if (d_.is_sliding(l)) {
      L.k = up(nullptr, size_t(seqs_) * kRing * d_.kv_n() * 2);
      L.v = up(nullptr, size_t(seqs_) * kRing * d_.kv_n() * 2);
    } else {
      // Packed 4-bit global K/V (320 B/pos): K, V u32 [seqs][max_len][kv_heads][16],
      // kv_so u32 [seqs][max_len][kv_heads][8] (4 K + 4 V packed f16 {scale, offset}).
      L.k = up(nullptr, size_t(seqs_) * max_len * d_.kv_heads * 16 * 4);
      L.v = up(nullptr, size_t(seqs_) * max_len * d_.kv_heads * 16 * 4);
      L.kv_so = up(nullptr, size_t(seqs_) * max_len * d_.kv_heads * 8 * 4);
    }
  }
  {
    const auto d0 = std::chrono::steady_clock::now();
    if (tail_fut.valid())
      tail_fut.get();
    else
      set.read_mapped(tail_r, loader::LayerReadAhead::kReaders);
    tail_disk_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
  }
  // lm_head: stripe directly into pinned staging slots (zero bounce allocation).
  {
    const common::Fq4Packed hp = ck.lm_head_packed();
    const LinearCfg cfg = linear_cfg(MuseLinearId::LmHead);
    const uint32_t R = hp.K / 8;
    const size_t row_bytes = size_t(hp.N) * 4, sb = size_t(hp.K / 256) * hp.N * 2;
    head_.K = hp.K;
    head_.N = hp.N;
    head_.S = cfg.S;
    head_.nc2 = cfg.nc2;
    head_.codes = alloc_dev(size_t(R) * row_bytes);
    head_.scale = alloc_dev(sb);
    head_.offset = alloc_dev(sb);
    weight_bytes_ += size_t(R) * row_bytes + 2 * sb;
    const uint32_t max_rows = std::max(32u, uint32_t(kSlotBytes / row_bytes) & ~31u);
    for (uint32_t r0 = 0; r0 < R; r0 += max_rows) {
      const uint32_t r1 = std::min(R, r0 + max_rows);
      const unsigned slot = dma.acquire();
      uint8_t* base = dma.bufs[slot].as<uint8_t>();
      const size_t cb = size_t(r1 - r0) * row_bytes;
      const auto t_r0 = std::chrono::steady_clock::now();
      loader::muse_repack_rows_into(hp, hp.N, 0, r0, r1, reinterpret_cast<uint32_t*>(base), nullptr, nullptr);
      repack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_r0).count();
      dma.submit(slot, {{static_cast<uint8_t*>(head_.codes->ptr()) + size_t(r0) * row_bytes, 0, cb}});
    }
    const unsigned slot = dma.acquire();
    uint8_t* base = dma.bufs[slot].as<uint8_t>();
    const size_t oo = (sb + 63) & ~size_t(63);
    const auto t_r0 = std::chrono::steady_clock::now();
    loader::muse_repack_rows_into(hp, hp.N, 0, 0, 0, nullptr, reinterpret_cast<uint16_t*>(base),
                                  reinterpret_cast<uint16_t*>(base + oo));
    repack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_r0).count();
    dma.submit(slot, {{head_.scale->ptr(), 0, sb}, {head_.offset->ptr(), oo, sb}});
  }
  // embed_tokens + final_norm streamed through pinned slots with parallel memcpy.
  {
    const loader::MuseEmbedSrc e = ck.embed();
    const size_t ecb = size_t(d_.vocab) * d_.hidden / 2, esb = size_t(d_.vocab) * (d_.hidden / 256) * 2;
    emb_codes_ = alloc_dev(ecb);
    emb_scale_ = alloc_dev(esb);
    emb_offset_ = alloc_dev(esb);
    for (size_t off = 0; off < ecb; off += kSlotBytes) {
      const size_t n = std::min(kSlotBytes, ecb - off);
      const unsigned slot = dma.acquire();
      par_memcpy(dma.bufs[slot].ptr(), e.codes + off, n);
      dma.submit(slot, {{static_cast<uint8_t*>(emb_codes_->ptr()) + off, 0, n}});
    }
    const std::vector<float> fn = ck.final_norm();
    const size_t fnb = fn.size() * 4;
    final_norm_ = alloc_dev(fnb);
    const unsigned slot = dma.acquire();
    uint8_t* base = dma.bufs[slot].as<uint8_t>();
    const size_t o1 = (esb + 63) & ~size_t(63), o2 = (o1 + esb + 63) & ~size_t(63);
    std::memcpy(base, e.scale, esb);
    std::memcpy(base + o1, e.offset, esb);
    std::memcpy(base + o2, fn.data(), fnb);
    dma.submit(slot, {{emb_scale_->ptr(), 0, esb}, {emb_offset_->ptr(), o1, esb}, {final_norm_->ptr(), o2, fnb}});
  }
  set.release_mapped(tail_r);
  {
    const std::vector<float> rope = loader::muse_rope_table(d_, max_len);
    const size_t rb = rope.size() * 4;
    rope_ = alloc_dev(rb);
    for (size_t off = 0; off < rb; off += kSlotBytes) {
      const size_t n = std::min(kSlotBytes, rb - off);
      const unsigned slot = dma.acquire();
      std::memcpy(dma.bufs[slot].ptr(), reinterpret_cast<const uint8_t*>(rope.data()) + off, n);
      dma.submit(slot, {{static_cast<uint8_t*>(rope_->ptr()) + off, 0, n}});
    }
  }
  std::string left;
  if (ck.unconsumed(&left) != 0) throw std::runtime_error("load_muse15: tensors nothing read: " + left);
  // W cross-check (docs/13-loader.md): every layer's linears + lm_head equal text_weight_bytes() minus embed_tokens.
  const size_t want_w = d_.text_weight_bytes() - d_.fq4_bytes(d_.hidden, d_.vocab);
  if (weight_bytes_ != want_w)
    throw std::runtime_error("load_muse15: weight_bytes " + std::to_string(weight_bytes_) + " != expected " +
                             std::to_string(want_w));

  // scratch
  Control c{};
  ctrl_ = up(&c, sizeof(Control));
  h_ = up(nullptr, size_t(d_.hidden) * 2);
  xq_ = up(nullptr, size_t(d_.inter) * 2);
  size_t part = 0;
  for (MuseLinearId id : {MuseLinearId::QkvG, MuseLinearId::OProj, MuseLinearId::GateUp, MuseLinearId::Down,
                          MuseLinearId::LmHead})
    part = std::max(part, size_t(linear_cfg(id).S) * d_.linear(id).N);
  part_ = up(nullptr, part * 4);
  qv_ = up(nullptr, size_t(d_.q_n()) * 2);
  g_ = up(nullptr, size_t(d_.q_n()) * 2);
  attn_acc_ = up(nullptr, size_t(d_.q_heads) * std::max(kSlidingTgt, kFullTgt) * d_.head_dim * 4);
  attn_ms_ = up(nullptr, size_t(d_.q_heads) * std::max(kSlidingTgt, kFullTgt) * 8);
  attn_out_ = up(nullptr, size_t(d_.q_n()) * 2);
  logits_ = up(nullptr, size_t(d_.vocab) * 4);
  argmax_part_ = up(nullptr, size_t(kArgmaxGroups) * 2 * 4);
  sw_h_ = up(nullptr, size_t(d_.inter) * 2);
  sw_amax_ = up(nullptr, size_t(d_.inter / 256) * 4);
  post_a_ = up(nullptr, size_t(d_.hidden) * 2);
  post_ssa_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_ssh_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_mh_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_mn_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  if (taps) taps_ = up(nullptr, size_t(d_.layers + 1) * d_.hidden * 2);
  const auto rec0 = std::chrono::steady_clock::now();
  record(list_, nullptr);
  const double rec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - rec0).count();
  const auto fin0 = std::chrono::steady_clock::now();
  dma.finish();
  const double fin_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fin0).count();
  for (uint32_t s = 0; s < seqs_; ++s) {
    select_slot(s);
    cur().kv_dirty_pos = max_len_;
    reset();
  }
  select_slot(0);
  load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
  {
    char buf[640];
    std::snprintf(buf, sizeof(buf),
                  "%s  tail disk   lm_head + embed %.2f s waited\n"
                  "  repack      %.2f s (direct into pinned host staging)\n"
                  "  upload DMA  %.2f s busy, %.2f s caller waited, %.2f s tail drain; record %.2f s\n"
                  "  W cross-check %.3f GB read/token (%.3f GB total text weights); vision skipped %zu tensors\n",
                  ahead.line().c_str(), tail_disk_s, repack_s, dma.busy, dma.waited, fin_s, rec_s,
                  double(weight_bytes_) / 1e9, double(d_.text_weight_bytes()) / 1e9, vision_skipped_);
    load_profile_ = buf;
  }
}

// TP=2 per-card constructor: allocates weight, KV, decode scratch and TP mailbox buffers without opening the
// checkpoint (MuseTpEngine streams both cards from one disk read, wires peer pointers, and calls finish_tp_init()).
MuseEngine::MuseEngine(l0::Context& ctx, const model::Muse15Desc& d, uint32_t max_len, bool taps, bool pf_w4a8,
                       bool deterministic, uint32_t max_num_seqs, Tp tp)
    : ctx_(ctx),
      q_(ctx),
      fence_(q_),
      imm_(l0::CmdList::immediate(ctx)),
      d_(d),
      tp_(tp),
      max_len_(max_len),
      seqs_(max_num_seqs),
      slots_(max_num_seqs),
      pf_w4a8_(pf_w4a8),
      deterministic_(deterministic),
      list_(l0::CmdList::regular(ctx)) {
  if (seqs_ == 0 || seqs_ > kMaxSeqs)
    throw std::invalid_argument("muse: max_num_seqs must be in 1.." + std::to_string(kMaxSeqs));
  if (tp_.world != 2u || tp_.rank >= tp_.world)
    throw std::invalid_argument("muse: TP constructor expects world == 2 and rank in {0, 1}");
  auto alloc_dev = [&](size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 64);
    vram_used_ += sz;
    return std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, sz);
  };
  const std::vector<MuseLinearId> ids = d_.layer_linears();
  layers_.resize(d_.layers);
  for (uint32_t l = 0; l < d_.layers; ++l) {
    Layer& L = layers_[l];
    for (size_t i = 0; i < ids.size(); ++i) {
      const model::MuseLinear w = d_.linear(ids[i]);
      const bool col = (w.id == MuseLinearId::QkvG || w.id == MuseLinearId::GateUp);
      const uint32_t kl = col ? w.K : w.K / tp_.world;
      const uint32_t nl = col ? w.N / tp_.world : w.N;
      const LinearCfg cfg = linear_cfg(ids[i]);
      const size_t cb = size_t(kl / 8) * nl * 4, sb = size_t(kl / 256) * nl * 2;
      Linear& dl = L.lin[i];
      dl.K = kl;
      dl.N = nl;
      dl.S = cfg.S;
      dl.nc2 = cfg.nc2;
      dl.codes = alloc_dev(cb);
      dl.scale = alloc_dev(sb);
      dl.offset = alloc_dev(sb);
      weight_bytes_ += cb + 2 * sb;
    }
    L.norms = alloc_dev(size_t(4) * d_.hidden * 4);
    if (d_.is_sliding(l)) {
      L.k = up(nullptr, size_t(seqs_) * kRing * kv_n_loc() * 2);
      L.v = up(nullptr, size_t(seqs_) * kRing * kv_n_loc() * 2);
    } else {
      L.k = up(nullptr, size_t(seqs_) * max_len * kv_heads_loc() * 16 * 4);
      L.v = up(nullptr, size_t(seqs_) * max_len * kv_heads_loc() * 16 * 4);
      L.kv_so = up(nullptr, size_t(seqs_) * max_len * kv_heads_loc() * 8 * 4);
    }
  }
  {
    const LinearCfg cfg = linear_cfg(MuseLinearId::LmHead);
    const uint32_t hk = d_.hidden, hn = vocab_loc();
    const size_t cb = size_t(hk / 8) * hn * 4, sb = size_t(hk / 256) * hn * 2;
    head_.K = hk;
    head_.N = hn;
    head_.S = cfg.S;
    head_.nc2 = cfg.nc2;
    head_.codes = alloc_dev(cb);
    head_.scale = alloc_dev(sb);
    head_.offset = alloc_dev(sb);
    weight_bytes_ += cb + 2 * sb;
  }
  emb_codes_ = alloc_dev(size_t(d_.vocab) * d_.hidden / 2);
  emb_scale_ = alloc_dev(size_t(d_.vocab) * (d_.hidden / 256) * 2);
  emb_offset_ = alloc_dev(size_t(d_.vocab) * (d_.hidden / 256) * 2);
  final_norm_ = alloc_dev(size_t(d_.hidden) * 4);
  rope_ = alloc_dev(size_t(max_len) * d_.head_dim * 4);

  Control c{};
  ctrl_ = up(&c, sizeof(Control));
  h_ = up(nullptr, size_t(d_.hidden) * 2);
  xq_ = up(nullptr, size_t(inter_loc()) * 2);
  const size_t part = std::max({size_t(2) * qkvg_n_loc(), size_t(4) * d_.hidden, size_t(2) * inter_loc(),
                                size_t(4) * vocab_loc()});
  part_ = up(nullptr, part * 4);
  qv_ = up(nullptr, size_t(q_n_loc()) * 2);
  g_ = up(nullptr, size_t(q_n_loc()) * 2);
  attn_acc_ = up(nullptr, size_t(q_heads_loc()) * std::max(kSlidingTgt, full_tgt()) * d_.head_dim * 4);
  attn_ms_ = up(nullptr, size_t(q_heads_loc()) * std::max(kSlidingTgt, full_tgt()) * 8);
  attn_out_ = up(nullptr, size_t(q_n_loc()) * 2);
  logits_ = up(nullptr, size_t(vocab_loc()) * 4);
  argmax_part_ = up(nullptr, size_t(argmax_groups()) * 2 * 4);
  sw_h_ = up(nullptr, size_t(inter_loc()) * 2);
  sw_amax_ = up(nullptr, size_t(inter_loc() / 256) * 4);
  post_a_ = up(nullptr, size_t(d_.hidden) * 2);
  post_ssa_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_ssh_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_mh_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_mn_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  if (taps) taps_ = up(nullptr, size_t(d_.layers + 1) * d_.hidden * 2);
  tp_landing_ = up(nullptr, size_t(2) * kDflashM * d_.hidden * 4);
  tp_ctr_ = up(nullptr, size_t(d_.hidden / 256) * kDflashM * 4);
  tp_state_ = up(nullptr, size_t(8) * 4);
  tp_state_host_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, tp_state_->size());
  ctrl_in_host_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, sizeof(Control));
  ctrl_out_host_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, sizeof(Control));
  std::memset(ctrl_in_host_->ptr(), 0, sizeof(Control));
  std::memset(ctrl_out_host_->ptr(), 0, sizeof(Control));
  reset_tp_crossings();
}

void MuseEngine::reset_tp_crossings() {
  if (!is_tp()) return;
  imm_.fill(tp_landing_->ptr(), 0u, tp_landing_->size());
  imm_.fill(tp_ctr_->ptr(), 0u, tp_ctr_->size());
  imm_.fill(tp_state_->ptr(), 0u, tp_state_->size());
  std::memset(tp_state_host_->ptr(), 0, tp_state_host_->size());
  if (drafter_) drafter_->reset_tp_crossings();
}

void MuseEngine::finish_tp_init(void* peer_tp_landing, uint32_t spin_limit) {
  peer_tp_landing_ = peer_tp_landing;
  spin_limit_ = spin_limit;
  record(list_, nullptr);
  for (uint32_t s = 0; s < seqs_; ++s) {
    select_slot(s);
    cur().kv_dirty_pos = max_len_;
    reset();
  }
  select_slot(0);
  reset_tp_crossings();
}

void MuseEngine::gemv(l0::CmdList& list, Linear& w, const void* x, Prof* prof, const char* fam, uint32_t M,
                      void* part_out) {
  // XMX DPAS muse_sm_fq4 (AHEAD=2 128-K pair loop, single-slice fp32 output) across M in {1, 2, 4, 8, 16}.
  // Uses KS=3 on q|k|v|g (K=6656, N=8704) and TP down_proj (K=9984, N=6656: 78 pairs / 3 = 26 exact) and KS=4 on all
  // other shapes; MAX_M=8 (two 8r reads + ushort2 pack) for M<=8 and MAX_M=16 (single 16r read + ushort16 pack) for
  // M>8 sum the exact same groups in the exact same order (bitwise Property R).
  const bool ks3 = (w.K == 6656 && w.N == 8704) || (w.K == 9984 && w.N == 6656);
  const char* bin = ks3 ? (M <= 8 ? "muse_sm_fq4_KS3_M8" : "muse_sm_fq4_KS3_M16")
                        : (M <= 8 ? "muse_sm_fq4_M8" : "muse_sm_fq4");
  l0::Kernel& k = kernel(bin, "muse_sm_fq4");
  k.group_size(ks3 ? 48u : 64u);
  k.arg_ptr(0, x);
  k.arg_ptr(1, w.codes->ptr());
  k.arg_ptr(2, w.scale->ptr());
  k.arg_ptr(3, w.offset->ptr());
  k.arg_ptr(4, part_out ? part_out : part_->ptr());
  k.arg(5, M);
  k.arg(6, w.K);
  k.arg(7, w.N);
  k.arg(8, 0u);
  k.arg(9, w.N);
  list.launch(k, w.N / 16, 1, 1, prof ? prof->next(fam) : nullptr);
}

void MuseEngine::record(l0::CmdList& L, Prof* prof) {
  const RowBufs b{h_->ptr(),        xq_->ptr(),        part_->ptr(),     qv_->ptr(),       g_->ptr(),
                  attn_acc_->ptr(), attn_ms_->ptr(),   attn_out_->ptr(), logits_->ptr(),   argmax_part_->ptr(),
                  sw_h_->ptr(),     sw_amax_->ptr(),   post_a_->ptr(),   post_ssa_->ptr(), post_ssh_->ptr(),
                  post_mh_->ptr(),  post_mn_->ptr()};
  record_rows(L, 1, b, prof);
}

void MuseEngine::record_rows(l0::CmdList& L, uint32_t M, const RowBufs& b, Prof* prof, uint32_t shared_rg) {
  auto launch = [&](l0::Kernel& k, const char* fam, uint32_t gx, uint32_t gy, uint32_t gz = 1) {
    L.launch(k, gx, gy, gz, prof ? prof->next(fam) : nullptr);
  };
  const std::string ms = std::to_string(M);
  const std::string tp_sfx = is_tp() ? "_TP" : "";
  const std::string prep_s = "muse_prep_M" + ms + "_W2048_R8192" + tp_sfx;
  const std::string prep_g = "muse_prep_M" + ms + "_W0" + tp_sfx;
  const std::string qkv_tag = is_tp() ? "Q16KV1" : "Q32KV2";
  const uint32_t ftgt = full_tgt(M);
  const std::string attn_s = "muse_attn_M" + ms + "_T34_" + qkv_tag + "_W2048_R8192";
  const std::string attn_g = "muse_attn_M" + ms + "_T" + std::to_string(ftgt) + "_" + qkv_tag + "_F";
  const size_t H = d_.hidden;
  auto norm_at = [&](uint32_t l, int j) { return static_cast<char*>(layers_[l].norms->ptr()) + size_t(j) * H * 4; };
  auto tap = [&](uint32_t i) {
    if (M == 1 && taps_) L.copy(static_cast<char*>(taps_->ptr()) + size_t(i) * H * 2, b.h, H * 2);
  };

  // 3-phase multi-WG post-add + norm (26 WGs of 256 across all 26 Xe-cores for cold norm weights): 0.41-0.92 ms
  // across M=1..16 vs 1.75 ms for single-WG on 1 Xe-core. Under TP=2, phase 1 fuses the P2P mailbox all-reduce.
  const uint32_t pg = d_.hidden / 256;
  auto post_add = [&](uint32_t ns, const void* post_w, const void* next_w) {
    if (is_tp()) {
      l0::Kernel& ka = kernel(prep_s, "muse_post_a_tp");
      ka.group_size(128);
      ka.arg_ptr(0, b.part);
      ka.arg(1, ns);
      ka.arg_ptr(2, peer_tp_landing_);
      ka.arg_ptr(3, tp_landing_->ptr());
      ka.arg_ptr(4, tp_ctr_->ptr());
      ka.arg_ptr(5, tp_state_->ptr());
      ka.arg(6, spin_limit_);
      ka.arg(7, tp_.rank);
      ka.arg_ptr(8, b.post_a);
      ka.arg_ptr(9, b.post_ssa);
      launch(ka, "tp all-reduce + post_a", pg, M);
    } else {
      l0::Kernel& ka = kernel(prep_s, "muse_post_a");
      ka.group_size(256);
      ka.arg_ptr(0, b.part);
      ka.arg(1, ns);
      ka.arg_ptr(2, b.post_a);
      ka.arg_ptr(3, b.post_ssa);
      launch(ka, "post-add + norm", pg, M);
    }
    if (M >= 8u && shared_rg > 1u) {
      l0::Kernel& khn = kernel(prep_s, "muse_post_h_norm_q");
      khn.group_size(512);
      khn.arg_ptr(0, b.post_a);
      khn.arg_ptr(1, b.post_ssa);
      khn.arg(2, pg);
      khn.arg_ptr(3, post_w);
      khn.arg_ptr(4, b.h);
      khn.arg_ptr(5, next_w);
      khn.arg_ptr(6, b.xq);
      launch(khn, "post-add + norm", 1, M);
    } else {
      l0::Kernel& kh = kernel(prep_s, "muse_post_h");
      kh.group_size(256);
      kh.arg_ptr(0, b.post_a);
      kh.arg_ptr(1, b.post_ssa);
      kh.arg(2, pg);
      kh.arg_ptr(3, post_w);
      kh.arg_ptr(4, b.h);
      kh.arg_ptr(5, next_w);
      kh.arg_ptr(6, b.post_ssh);
      kh.arg_ptr(7, b.post_mh);
      kh.arg_ptr(8, b.post_mn);
      launch(kh, "post-add + norm", pg, M);
      l0::Kernel& kn = kernel(prep_s, "muse_post_norm_q");
      kn.group_size(256);
      kn.arg_ptr(0, b.h);
      kn.arg_ptr(1, next_w);
      kn.arg_ptr(2, b.post_ssh);
      kn.arg_ptr(3, b.post_mh);
      kn.arg_ptr(4, b.post_mn);
      kn.arg(5, pg);
      kn.arg_ptr(6, b.xq);
      launch(kn, "post-add + norm", pg, M);
    }
  };

  if (is_tp()) L.copy(ctrl_->ptr(), ctrl_in_host_->ptr(), sizeof(Control));
  l0::Kernel& emb = kernel(prep_s, "muse_embed");
  emb.group_size(512);
  emb.arg_ptr(0, static_cast<char*>(ctrl_->ptr()) +
                     (M > 8 ? offsetof(Control, wide_cur) : offsetof(Control, cur_token)));
  emb.arg_ptr(1, emb_codes_->ptr());
  emb.arg_ptr(2, emb_scale_->ptr());
  emb.arg_ptr(3, emb_offset_->ptr());
  emb.arg_ptr(4, b.h);
  launch(emb, "embed + norm", 1, M);
  tap(0);
  l0::Kernel& nq = kernel(prep_s, "muse_norm_q");
  nq.group_size(512);
  nq.arg_ptr(0, b.h);
  nq.arg_ptr(1, norm_at(0, 0));
  nq.arg_ptr(2, b.xq);
  launch(nq, "embed + norm", 1, M);

  for (uint32_t l = 0; l < d_.layers; ++l) {
    Layer& ly = layers_[l];
    const bool sl = d_.is_sliding(l);
    gemv(L, ly.lin[0], b.xq, prof, "gemv q|k|v|g", M, b.part);
    l0::Kernel& ap = kernel(sl ? prep_s : prep_g, "muse_attn_prep");
    ap.group_size(128);
    ap.arg_ptr(0, ctrl_->ptr());
    ap.arg_ptr(1, b.part);
    ap.arg(2, 1u);
    ap.arg_ptr(3, sl ? rope_->ptr() : ly.kv_so->ptr());
    ap.arg_ptr(4, b.qv);
    ap.arg_ptr(5, ly.k->ptr());
    ap.arg_ptr(6, ly.v->ptr());
    ap.arg_ptr(7, b.g);
    launch(ap, "attn prep", 2 * q_heads_loc() + 2 * kv_heads_loc(), M);
    const bool use_shared = !sl && shared_rg > 1u;
    l0::Kernel& dec = kernel(sl ? attn_s : attn_g, use_shared ? "muse_attn_decode_shared" : "muse_attn_decode");
    dec.group_size(use_shared ? 32u * shared_rg : 32u);
    dec.arg_ptr(0, ctrl_->ptr());
    dec.arg_ptr(1, b.qv);
    dec.arg_ptr(2, ly.k->ptr());
    dec.arg_ptr(3, ly.v->ptr());
    if (sl) {
      dec.arg_ptr(4, b.attn_acc);
      dec.arg_ptr(5, b.attn_ms);
    } else {
      dec.arg_ptr(4, ly.kv_so->ptr());
      dec.arg_ptr(5, b.attn_acc);
      dec.arg_ptr(6, b.attn_ms);
    }
    launch(dec, sl ? "attn sliding" : "attn global", kv_heads_loc(), sl ? kSlidingTgt : ftgt,
           use_shared ? M / shared_rg : M);
    if (sl) {
      l0::Kernel& red = kernel(attn_s, "muse_attn_reduce_gate_q");
      red.group_size(q_heads_loc() * 32u);
      red.arg_ptr(0, ctrl_->ptr());
      red.arg_ptr(1, b.attn_acc);
      red.arg_ptr(2, b.attn_ms);
      red.arg_ptr(3, b.g);
      red.arg_ptr(4, b.xq);
      launch(red, "attn reduce + gate", 1, M);
    } else {
      l0::Kernel& red = kernel(attn_g, "muse_attn_reduce_gate_h2");
      red.group_size(64);
      red.arg_ptr(0, ctrl_->ptr());
      red.arg_ptr(1, b.attn_acc);
      red.arg_ptr(2, b.attn_ms);
      red.arg_ptr(3, b.g);
      red.arg_ptr(4, b.attn_out);
      red.arg_ptr(5, b.sw_amax);
      launch(red, "attn reduce + gate", 2u * q_heads_loc(), M);
      l0::Kernel& qr = kernel(prep_s, "muse_quant_row");
      qr.group_size(256);
      qr.arg_ptr(0, b.attn_out);
      qr.arg_ptr(1, b.sw_amax);
      qr.arg(2, 2u * q_heads_loc());
      qr.arg(3, q_n_loc());
      qr.arg_ptr(4, b.xq);
      launch(qr, "attn reduce + gate", q_n_loc() / 256u, M);
    }
    gemv(L, ly.lin[1], b.xq, prof, "gemv o_proj", M, b.part);
    post_add(1u, norm_at(l, 1), norm_at(l, 2));
    gemv(L, ly.lin[2], b.xq, prof, "gemv gate|up", M, b.part);
    l0::Kernel& sw = kernel(prep_s, "muse_swiglu_q_sg");
    sw.group_size(1024);
    sw.arg_ptr(0, b.part);
    sw.arg_ptr(1, b.xq);
    launch(sw, "swiglu", 1, M);
    gemv(L, ly.lin[3], b.xq, prof, "gemv down", M, b.part);
    post_add(1u, norm_at(l, 3), l + 1 < d_.layers ? norm_at(l + 1, 0) : final_norm_->ptr());
    tap(l + 1);
    if (drafter_) {
      const auto& tl = drafter_->desc().taps;
      for (uint32_t ti = 0; ti < tl.size(); ++ti) {
        if (tl[ti] == l) {
          l0::Kernel& tc = kernel("muse_df_embed", "muse_df_tap_copy");
          tc.group_size(256);
          tc.arg_ptr(0, b.h);
          tc.arg_ptr(1, drafter_->step_taps_ptr());
          tc.arg(2, ti);
          tc.arg(3, uint32_t(tl.size()));
          tc.arg(4, 0u);
          launch(tc, "dflash tap", (d_.hidden + 255u) / 256u, M);
          break;
        }
      }
    }
  }
  gemv(L, head_, b.xq, prof, "gemv lm_head", M, b.part);
  l0::Kernel& hd = kernel(prep_s, "muse_head");
  hd.group_size(256);
  hd.arg_ptr(0, b.part);
  hd.arg(1, 1u);
  hd.arg_ptr(2, b.logits);
  launch(hd, "head + argmax", (vocab_loc() + 255) / 256, M);
  if (is_tp()) {
    const std::string abin =
        (M > 8 ? "muse_tp_argmax_W16_B" : "muse_tp_argmax_B") + std::to_string(tp_.rank * vocab_loc());
    l0::Kernel& a1 = kernel(abin, "tp_argmax_stage1");
    a1.group_size(256);
    a1.arg_ptr(0, b.logits);
    a1.arg_ptr(1, b.argmax_part);
    launch(a1, "head + argmax", argmax_groups(), M);
    l0::Kernel& a2 = kernel(abin, "tp_argmax_stage2");
    a2.group_size(256);
    a2.arg_ptr(0, ctrl_->ptr());
    a2.arg_ptr(1, b.argmax_part);
    launch(a2, "head + argmax", 1, 1);
    L.copy(ctrl_out_host_->ptr(), ctrl_->ptr(), sizeof(Control));
    L.copy(tp_state_host_->ptr(), tp_state_->ptr(), tp_state_->size());
  } else {
    l0::Kernel& a1 = kernel("muse_argmax_stage1_M1", "argmax_stage1");
    a1.group_size(256);
    a1.arg_ptr(0, b.logits);
    a1.arg_ptr(1, b.argmax_part);
    launch(a1, "head + argmax", argmax_groups(), M);
    l0::Kernel& a2 = kernel(M > 8 ? "muse_argmax_stage2_W16" : "muse_argmax_stage2", "argmax_stage2");
    a2.group_size(256);
    a2.arg_ptr(0, ctrl_->ptr());
    a2.arg_ptr(1, b.argmax_part);
    launch(a2, "head + argmax", 1, 1);
  }
  L.close();
}

void MuseEngine::ensure_verify_scratch() {
  if (verify_bufs_) return;
  constexpr uint32_t kMaxM = 16;
  auto vb = std::make_unique<VerifyBufs>();
  vb->h = up(nullptr, size_t(kMaxM) * d_.hidden * 2);
  vb->xq = up(nullptr, size_t(kMaxM) * inter_loc() * 2);
  const size_t part = std::max({size_t(2) * qkvg_n_loc(), size_t(4) * d_.hidden, size_t(2) * inter_loc(),
                                size_t(4) * vocab_loc()});
  vb->part = up(nullptr, part * kMaxM * 4);
  vb->qv = up(nullptr, size_t(kMaxM) * q_n_loc() * 2);
  vb->g = up(nullptr, size_t(kMaxM) * q_n_loc() * 2);
  // M=2 uses TGT=512 (TP) / 256 (1-card) and M in {4, 8, 16} uses TGT=(512/M)/kv_heads_loc -> max M*TGT <= kMaxM*kFullTgt.
  vb->attn_acc = up(nullptr, size_t(q_heads_loc()) * std::max(kSlidingTgt, kFullTgt) * kMaxM * d_.head_dim * 4);
  vb->attn_ms = up(nullptr, size_t(q_heads_loc()) * std::max(kSlidingTgt, kFullTgt) * kMaxM * 8);
  vb->attn_out = up(nullptr, size_t(kMaxM) * q_n_loc() * 2);
  vb->logits = up(nullptr, size_t(kMaxM) * vocab_loc() * 4);
  vb->argmax_part = up(nullptr, size_t(kMaxM) * argmax_groups() * 2 * 4);
  vb->sw_h = up(nullptr, size_t(kMaxM) * inter_loc() * 2);
  vb->sw_amax = up(nullptr, size_t(kMaxM) * (inter_loc() / 256) * 4);
  vb->post_a = up(nullptr, size_t(kMaxM) * d_.hidden * 2);
  vb->post_ssa = up(nullptr, size_t(kMaxM) * (d_.hidden / 256) * 4);
  vb->post_ssh = up(nullptr, size_t(kMaxM) * (d_.hidden / 256) * 4);
  vb->post_mh = up(nullptr, size_t(kMaxM) * (d_.hidden / 256) * 4);
  vb->post_mn = up(nullptr, size_t(kMaxM) * (d_.hidden / 256) * 4);
  verify_bufs_ = std::move(vb);
}

void MuseEngine::verify(const std::vector<uint32_t>& ids, std::vector<float>& logits_out) {
  verify_spec(ids, logits_out);
  commit_spec(uint32_t(ids.size()));
}

void MuseEngine::attach_drafter(const std::string& draft_snapshot) {
  if (drafter_) throw std::runtime_error("muse: drafter already attached");
  // Read mask token row (id 201818) from device embed_tokens and dequantize raw bf16((q + o) * s) -> fp32.
  const std::string dir = loader::resolve_snapshot(draft_snapshot);
  const model::DFlashDesc df = model::dflash_desc_from_config(loader::read_json(dir + "config.json"));
  model::check_muse_dflash2(df);
  const uint32_t H = d_.hidden, G = H / d_.group;
  std::vector<uint8_t> codes(H / 2);
  std::vector<uint16_t> scale(G), offset(G);
  imm_.copy(codes.data(), static_cast<const uint8_t*>(emb_codes_->ptr()) + size_t(df.mask_id) * (H / 2), H / 2);
  imm_.copy(scale.data(), static_cast<const uint16_t*>(emb_scale_->ptr()) + size_t(df.mask_id) * G, G * 2);
  imm_.copy(offset.data(), static_cast<const uint16_t*>(emb_offset_->ptr()) + size_t(df.mask_id) * G, G * 2);
  std::vector<float> mask_row(H);
  for (uint32_t i = 0; i < H; ++i) {
    const uint8_t b = codes[i >> 1];
    const float q = float((i & 1u) ? (b >> 4) : (b & 0xFu));
    const float s = common::f16_to_f32(scale[i / d_.group]);
    const float o = common::f16_to_f32(offset[i / d_.group]);
    mask_row[i] = common::bf16_to_f32(common::f32_to_bf16((q + o) * s));
  }
  MuseDFlash::TargetView tv;
  tv.ctrl = ctrl_->ptr();
  tv.emb_codes = emb_codes_->ptr();
  tv.emb_scale = emb_scale_->ptr();
  tv.emb_offset = emb_offset_->ptr();
  tv.head_codes = head_.codes->ptr();
  tv.head_scale = head_.scale->ptr();
  tv.head_offset = head_.offset->ptr();
  tv.head_K = head_.K;
  tv.head_N = head_.N;
  tv.tp_rank = tp_.rank;
  tv.tp_world = tp_.world;
  if (is_tp()) {
    tv.ctrl_in_host = ctrl_in_host_->ptr();
    tv.tp_state = tp_state_->ptr();
    tv.tp_state_host = tp_state_host_->ptr();
    tv.tp_state_bytes = tp_state_->size();
  }
  tv.mask_row = std::move(mask_row);
  drafter_ = std::make_unique<MuseDFlash>(ctx_, q_, imm_, dir, tv, seqs_);
  vram_used_ += drafter_->device_bytes();
  // Record dedicated M=1 step list with tap copies and clear cached verify lists so tap copies are included.
  verify_lists_.clear();
  batch_verify_lists_.clear();
  tap_list_ = std::make_unique<l0::CmdList>(l0::CmdList::regular(ctx_));
  record(*tap_list_, nullptr);
}

void MuseEngine::select_slot(uint32_t slot) {
  if (slot >= seqs_) throw std::out_of_range("muse: slot out of range");
  cur_slot_ = slot;
  if (drafter_) drafter_->select_slot(slot);
}

void* MuseEngine::slot_k(uint32_t l, uint32_t s) const {
  const Layer& ly = layers_[l];
  const size_t off = d_.is_sliding(l) ? size_t(s) * kRing * kv_n_loc() * 2
                                      : size_t(s) * max_len_ * kv_heads_loc() * 16 * 4;
  return static_cast<uint8_t*>(ly.k->ptr()) + off;
}

void* MuseEngine::slot_v(uint32_t l, uint32_t s) const {
  const Layer& ly = layers_[l];
  const size_t off = d_.is_sliding(l) ? size_t(s) * kRing * kv_n_loc() * 2
                                      : size_t(s) * max_len_ * kv_heads_loc() * 16 * 4;
  return static_cast<uint8_t*>(ly.v->ptr()) + off;
}

void* MuseEngine::slot_kv_so(uint32_t l, uint32_t s) const {
  const Layer& ly = layers_[l];
  return static_cast<uint8_t*>(ly.kv_so->ptr()) + size_t(s) * max_len_ * kv_heads_loc() * 8 * 4;
}

l0::CmdList& MuseEngine::ensure_verify_list(uint32_t M, bool shared) {
  ensure_verify_scratch();
  const uint32_t rg = (shared && !deterministic_) ? shared_rg_for(M) : 0u;
  auto& cache = rg > 1u ? verify_lists_ : batch_verify_lists_;
  auto it = cache.find(M);
  if (it != cache.end()) return it->second;
  l0::CmdList L = l0::CmdList::regular(ctx_);
  const RowBufs b{verify_bufs_->h->ptr(),        verify_bufs_->xq->ptr(),          verify_bufs_->part->ptr(),
                  verify_bufs_->qv->ptr(),       verify_bufs_->g->ptr(),           verify_bufs_->attn_acc->ptr(),
                  verify_bufs_->attn_ms->ptr(),  verify_bufs_->attn_out->ptr(),    verify_bufs_->logits->ptr(),
                  verify_bufs_->argmax_part->ptr(), verify_bufs_->sw_h->ptr(),     verify_bufs_->sw_amax->ptr(),
                  verify_bufs_->post_a->ptr(),   verify_bufs_->post_ssa->ptr(),    verify_bufs_->post_ssh->ptr(),
                  verify_bufs_->post_mh->ptr(),  verify_bufs_->post_mn->ptr()};
  record_rows(L, M, b, nullptr, rg);
  return cache.emplace(M, std::move(L)).first->second;
}

const dflash::DFlashDraftOut& MuseEngine::propose(uint32_t anchor, uint32_t k, float temperature, uint64_t seed) {
  if (!drafter_) throw std::runtime_error("muse: propose called without attached drafter");
  return drafter_->draft(anchor, cur().pos, k, temperature, seed);
}

void MuseEngine::verify_spec(const std::vector<uint32_t>& ids, std::vector<float>& logits_out) {
  const uint32_t n = uint32_t(ids.size());
  if (n == 0 || n > 16) throw std::invalid_argument("muse: verify expects 1..16 ids");
  if (cur().pos + n > max_len_) throw std::out_of_range("muse: verify past max_len");
  logits_out.resize(size_t(n) * d_.vocab);
  cur().spec_verified_n = n;
  if (n == 1) {
    Control c{};
    c.pos = cur().pos;
    c.n_active = 1;
    c.cur_token[0] = ids[0];
    if (seqs_ > 1) {
      c.deep_cur[0] = cur().pos;
      c.deep_cur[16] = cur_slot_;
      c.deep_cur[32] = max_len_;
    }
    imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
    q_.execute(tap_list_ ? *tap_list_ : list_, &fence_);
    fence_.wait();
    read_logits(logits_out);
    cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos + 1);
    return;
  }
  uint32_t M = 2;
  while (M < n) M <<= 1;
  const uint32_t rg = deterministic_ ? 0u : shared_rg_for(M);
  l0::CmdList& vl = ensure_verify_list(M, rg > 1u);
  Control c{};
  c.pos = cur().pos;
  c.n_active = n;
  uint32_t* tok_dst = M > 8 ? c.wide_cur : c.cur_token;
  for (uint32_t i = 0; i < n; ++i) tok_dst[i] = ids[i];
  for (uint32_t i = n; i < M; ++i) tok_dst[i] = ids[0];
  if (seqs_ > 1) {
    for (uint32_t i = 0; i < n; ++i) {
      c.deep_cur[i] = cur().pos + i;
      c.deep_cur[16 + i] = cur_slot_;
    }
    for (uint32_t i = n; i < M; ++i) {
      c.deep_cur[i] = cur().pos;
      c.deep_cur[16 + i] = cur_slot_;
    }
    c.deep_cur[32] = max_len_;
  }
  c.deep_cur[33] = rg;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  q_.execute(vl, &fence_);
  fence_.wait();
  imm_.copy(logits_out.data(), verify_bufs_->logits->ptr(), size_t(n) * d_.vocab * sizeof(float));
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos + n);
}

std::vector<uint32_t> MuseEngine::verify_spec_greedy(const std::vector<uint32_t>& ids) {
  const uint32_t n = uint32_t(ids.size());
  if (n == 0 || n > 16) throw std::invalid_argument("muse: verify expects 1..16 ids");
  if (cur().pos + n > max_len_) throw std::out_of_range("muse: verify past max_len");
  cur().spec_verified_n = n;
  if (n == 1) {
    Control c{};
    c.pos = cur().pos;
    c.n_active = 1;
    c.cur_token[0] = ids[0];
    if (seqs_ > 1) {
      c.deep_cur[0] = cur().pos;
      c.deep_cur[16] = cur_slot_;
      c.deep_cur[32] = max_len_;
    }
    imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
    q_.execute(tap_list_ ? *tap_list_ : list_, &fence_);
    fence_.wait();
    imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
    cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos + 1);
    return {c.out_token[0]};
  }
  uint32_t M = 2;
  while (M < n) M <<= 1;
  const uint32_t rg = deterministic_ ? 0u : shared_rg_for(M);
  l0::CmdList& vl = ensure_verify_list(M, rg > 1u);
  Control c{};
  c.pos = cur().pos;
  c.n_active = n;
  uint32_t* tok_dst = M > 8 ? c.wide_cur : c.cur_token;
  for (uint32_t i = 0; i < n; ++i) tok_dst[i] = ids[i];
  for (uint32_t i = n; i < M; ++i) tok_dst[i] = ids[0];
  if (seqs_ > 1) {
    for (uint32_t i = 0; i < n; ++i) {
      c.deep_cur[i] = cur().pos + i;
      c.deep_cur[16 + i] = cur_slot_;
    }
    for (uint32_t i = n; i < M; ++i) {
      c.deep_cur[i] = cur().pos;
      c.deep_cur[16 + i] = cur_slot_;
    }
    c.deep_cur[32] = max_len_;
  }
  c.deep_cur[33] = rg;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  q_.execute(vl, &fence_);
  fence_.wait();
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos + n);
  const uint32_t* out_src = M > 8 ? c.wide_out : c.out_token;
  return std::vector<uint32_t>(out_src, out_src + n);
}

void MuseEngine::commit_spec(uint32_t keep_n) {
  if (keep_n == 0 || keep_n > cur().spec_verified_n)
    throw std::invalid_argument("muse: commit_spec keep_n out of range");
  if (drafter_) drafter_->project_commit(cur().pos, keep_n);
  cur().pos += keep_n;
  cur().spec_verified_n = 0;
  Control c{};
  c.pos = cur().pos;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
}

std::vector<uint32_t> MuseEngine::verify_rows(const std::vector<RowRun>& runs, std::vector<float>* logits_out) {
  uint32_t total = 0;
  for (const RowRun& r : runs) {
    if (r.slot >= seqs_) throw std::out_of_range("muse: verify_rows slot out of range");
    if (r.ids.empty()) throw std::invalid_argument("muse: verify_rows empty run");
    if (slots_[r.slot].pos + uint32_t(r.ids.size()) > max_len_)
      throw std::out_of_range("muse: verify_rows past max_len");
    total += uint32_t(r.ids.size());
  }
  if (total == 0 || total > 16) throw std::invalid_argument("muse: verify_rows expects 1..16 total rows");
  uint32_t M = 2;
  while (M < total) M <<= 1;
  Control c{};
  c.n_active = total;
  uint32_t* tok_dst = M > 8 ? c.wide_cur : c.cur_token;
  uint32_t row = 0;
  for (const RowRun& r : runs) {
    SlotState& st = slots_[r.slot];
    for (uint32_t j = 0; j < uint32_t(r.ids.size()); ++j, ++row) {
      tok_dst[row] = r.ids[j];
      c.deep_cur[row] = st.pos + j;
      c.deep_cur[16 + row] = r.slot;
    }
    st.kv_dirty_pos = std::max(st.kv_dirty_pos, st.pos + uint32_t(r.ids.size()));
    st.spec_verified_n = uint32_t(r.ids.size());
  }
  for (uint32_t i = total; i < M; ++i) {
    tok_dst[i] = tok_dst[0];
    c.deep_cur[i] = c.deep_cur[0];
    c.deep_cur[16 + i] = c.deep_cur[16];
  }
  c.deep_cur[32] = max_len_;
  const uint32_t cand_rg = deterministic_ ? 0u : shared_rg_for(M);
  bool can_share = cand_rg > 1u;
  for (uint32_t g0 = 0; can_share && g0 < total; g0 += cand_rg) {
    const uint32_t gend = std::min(g0 + cand_rg, total);
    for (uint32_t r = g0 + 1; r < gend; ++r)
      if (c.deep_cur[16 + r] != c.deep_cur[16 + g0]) can_share = false;
  }
  c.deep_cur[33] = can_share ? cand_rg : 0u;
  l0::CmdList& vl = ensure_verify_list(M, can_share);
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  q_.execute(vl, &fence_);
  fence_.wait();
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  if (logits_out) {
    logits_out->resize(size_t(total) * d_.vocab);
    imm_.copy(logits_out->data(), verify_bufs_->logits->ptr(), size_t(total) * d_.vocab * sizeof(float));
  }
  const uint32_t* out_src = M > 8 ? c.wide_out : c.out_token;
  return std::vector<uint32_t>(out_src, out_src + total);
}

void MuseEngine::commit_slot(uint32_t slot, uint32_t keep_n, uint32_t row_off) {
  if (slot >= seqs_) throw std::out_of_range("muse: commit_slot slot out of range");
  SlotState& st = slots_[slot];
  if (keep_n == 0 || (st.spec_verified_n > 0 && keep_n > st.spec_verified_n))
    throw std::invalid_argument("muse: commit_slot keep_n out of range");
  if (drafter_) {
    drafter_->select_slot(slot);
    drafter_->project_commit(st.pos, keep_n, row_off);
    drafter_->select_slot(cur_slot_);
  }
  st.pos += keep_n;
  st.spec_verified_n = 0;
}

void MuseEngine::set_media(std::shared_ptr<const PromptMedia> m) {
  if (m && (!m->pos.empty() || m->shift != 0))
    throw std::invalid_argument("muse: PromptMedia must carry 1D image rows only (no M-RoPE positions)");
  cur().media = std::move(m);
}

void MuseEngine::record_chunk(l0::CmdList& L, uint32_t pos, uint32_t C, Prof* prof,
                              const std::vector<MediaSlice>& media_slices, uint32_t tap_row0, uint32_t tap_rows) {
  auto launch = [&](l0::Kernel& k, const std::string& fam, uint32_t gx, uint32_t gy, uint32_t gz = 1) {
    L.launch(k, gx, gy, gz, prof ? prof->next(fam) : nullptr);
  };
  const std::string prep_s = "muse_prep_M4096_W2048_R8192", prep_g = "muse_prep_M4096_W0";
  const std::string prep_i8 = "muse_prep_M4096_I8";
  const uint32_t H = d_.hidden, Mp = (C + 255) / 256 * 256, Mp128 = (C + 127) / 128 * 128,
                 Mp64 = (C + 63) / 64 * 64;
  // Short chunks (C <= 320) under l0: direct on-the-fly FQ4 GEMM (zero dequant, zero pf_w_). Under l0-int8, W4A8
  // runs at every chunk width (2.1-2.5x faster than direct FQ4 on C = 32..320 and chunk-width deterministic).
  const bool direct_fq4 = (C <= 320) && !pf_w4a8_;
  const bool use_w4a8 = pf_w4a8_;
  const std::string flash_s = "muse_pf_attn_Q32KV2_W2048_R8192";
  const std::string flash_g = "muse_pf_attn_Q32KV2_F";
  const std::string flash_g_split = "muse_pf_attn_Q32KV2_F_SPLIT";
  const uint32_t Mp_i8 = Mp128;
  auto norm_at = [&](uint32_t l, int j) { return static_cast<char*>(layers_[l].norms->ptr()) + size_t(j) * H * 4; };
  auto linear = [&](Linear& w, uint32_t lda, const std::string& name) {
    if (direct_fq4) {
      l0::Kernel& gm = kernel("muse_pf_gemm_fq4_A8_B1_S4", "muse_pf_gemm_fq4");
      gm.group_size(64);
      gm.arg_ptr(0, pf_xq_->ptr());
      gm.arg_ptr(1, w.codes->ptr());
      gm.arg_ptr(2, w.scale->ptr());
      gm.arg_ptr(3, w.offset->ptr());
      gm.arg_ptr(4, pf_part_->ptr());
      gm.arg(5, Mp64);
      gm.arg(6, w.K);
      gm.arg(7, w.N);
      gm.arg(8, lda);
      gm.arg(9, w.N);
      launch(gm, "gemm " + name, Mp64 / 64, w.N / 64);
      return;
    }
    if (use_w4a8) {
      l0::Kernel& gm = kernel("muse_pf_gemm_w4a8_RG8", "muse_pf_gemm_w4a8");
      gm.group_size(512);
      gm.arg_ptr(0, pf_xq_i8_->ptr());
      gm.arg_ptr(1, pf_xs_->ptr());
      gm.arg_ptr(2, pf_xsum_->ptr());
      gm.arg_ptr(3, w.codes->ptr());
      gm.arg_ptr(4, w.scale->ptr());
      gm.arg_ptr(5, w.offset->ptr());
      gm.arg_ptr(6, pf_part_->ptr());
      gm.arg(7, Mp_i8);
      gm.arg(8, w.K);
      gm.arg(9, w.N);
      gm.arg(10, w.N);
      launch(gm, "gemm " + name, Mp_i8 / 128, w.N / 256);
      return;
    }
    void* w_ptr = w.bf16_w ? w.bf16_w->ptr() : pf_w_->ptr();
    if (!w.bf16_w || !w.bf16_ready) {
      l0::Kernel& dq = kernel(prep_s, "muse_dequant");
      dq.group_size(256);
      dq.arg_ptr(0, w.codes->ptr());
      dq.arg_ptr(1, w.scale->ptr());
      dq.arg_ptr(2, w.offset->ptr());
      dq.arg_ptr(3, w_ptr);
      dq.arg(4, w.K);
      dq.arg(5, w.N);
      launch(dq, "dequant " + name, w.N / 256, w.K / 8);
      if (w.bf16_w) w.bf16_ready = true;
    }
    l0::Kernel& gm = kernel("pf_gemm_T0_B16_RG8", "pf_gemm");
    gm.group_size(512);
    gm.arg_ptr(0, pf_xq_->ptr());
    gm.arg_ptr(1, w_ptr);
    gm.arg_ptr(2, pf_part_->ptr());
    gm.arg(3, Mp);
    gm.arg(4, w.K);
    gm.arg(5, w.N);
    gm.arg(6, lda);
    gm.arg(7, w.N);
    gm.arg(8, w.N);
    gm.arg(9, uint64_t(0));
    gm.arg(10, uint64_t(0));
    gm.arg(11, uint64_t(0));
    launch(gm, "gemm " + name, Mp / 256, w.N / 256);
  };
  l0::Kernel& emb = kernel(prep_s, "muse_embed");
  emb.group_size(512);
  emb.arg_ptr(0, pf_ids_->ptr());
  emb.arg_ptr(1, emb_codes_->ptr());
  emb.arg_ptr(2, emb_scale_->ptr());
  emb.arg_ptr(3, emb_offset_->ptr());
  emb.arg_ptr(4, pf_h_->ptr());
  launch(emb, "embed + norm", 1, C);
  if (!media_slices.empty()) {
    for (const MediaSlice& ms : media_slices) {
      L.copy(static_cast<char*>(pf_h_->ptr()) + size_t(ms.chunk_row) * H * 2,
             static_cast<const char*>(media_stage_->ptr()) + ms.stage_off, ms.bytes);
    }
  }
  l0::Kernel& nq = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_norm_q");
  nq.group_size(512);
  nq.arg_ptr(0, pf_h_->ptr());
  nq.arg_ptr(1, norm_at(0, 0));
  if (use_w4a8) {
    nq.arg_ptr(2, pf_xq_i8_->ptr());
    nq.arg_ptr(3, pf_xs_->ptr());
    nq.arg_ptr(4, pf_xsum_->ptr());
    nq.arg(5, Mp_i8);
  } else {
    nq.arg_ptr(2, pf_xq_->ptr());
  }
  launch(nq, "embed + norm", 1, C);
  const uint32_t one = 1;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    Layer& ly = layers_[l];
    const bool sl = d_.is_sliding(l);
    linear(ly.lin[0], H, "q|k|v|g");
    void* k_ptr = slot_k(l, cur_slot_);
    void* v_ptr = slot_v(l, cur_slot_);
    const uint32_t depth = pos + C;
    if (use_w4a8 && sl) {
      l0::Kernel& ap = kernel(prep_i8, "muse_attn_prep_sl");
      ap.group_size(128);
      ap.arg_ptr(0, ctrl_->ptr());
      ap.arg_ptr(1, pf_part_->ptr());
      ap.arg_ptr(2, rope_->ptr());
      ap.arg_ptr(3, pf_q_->ptr());
      ap.arg_ptr(4, k_ptr);
      ap.arg_ptr(5, v_ptr);
      ap.arg_ptr(6, pf_g_->ptr());
      launch(ap, "attn prep", (2 * d_.q_heads + 2 * d_.kv_heads) / 4, C);
    } else {
      l0::Kernel& ap = kernel(sl ? prep_s : prep_g, "muse_attn_prep");
      ap.group_size(128);
      ap.arg_ptr(0, ctrl_->ptr());
      ap.arg_ptr(1, pf_part_->ptr());
      ap.arg(2, one);
      ap.arg_ptr(3, sl ? rope_->ptr() : slot_kv_so(l, cur_slot_));
      ap.arg_ptr(4, pf_q_->ptr());
      ap.arg_ptr(5, k_ptr);
      ap.arg_ptr(6, v_ptr);
      ap.arg_ptr(7, pf_g_->ptr());
      launch(ap, "attn prep", 2 * d_.q_heads + 2 * d_.kv_heads, C);
    }
    if (!sl) {
      // One-pass widen of this global layer's packed 4-bit K/V [0..pos+C) into reusable bf16 scratch (1 KiB/pos).
      l0::Kernel& wd = kernel(prep_g, "muse_kv_widen");
      wd.group_size(256);
      wd.arg_ptr(0, k_ptr);
      wd.arg_ptr(1, v_ptr);
      wd.arg_ptr(2, slot_kv_so(l, cur_slot_));
      wd.arg_ptr(3, pf_wk_->ptr());
      wd.arg_ptr(4, pf_wv_->ptr());
      wd.arg(5, depth);
      launch(wd, "kv widen", (depth + 15) / 16, d_.kv_heads, 1);
    }
    // Global short chunks at deep context split the key range across grid.z into dead pf_part_ scratch (zero extra
    // VRAM); --deterministic stays on the single-pass walk for bit-identical chunk-width invariance.
    if (!sl && !deterministic_ && C <= 192u && depth >= 4096u) {
      const uint32_t nsp_tgt = std::clamp(256u / std::max(C, 1u), 2u, 16u);
      const uint32_t span = ((depth + nsp_tgt - 1u) / nsp_tgt + 63u) / 64u * 64u;
      const uint32_t nsp = (depth + span - 1u) / span;
      const size_t op_bytes = size_t(nsp) * C * d_.q_n() * 4;
      const size_t ml_off = (op_bytes + 255u) & ~size_t(255u);
      void* op_ptr = pf_part_->ptr();
      void* ml_ptr = static_cast<char*>(pf_part_->ptr()) + ml_off;
      l0::Kernel& fa = kernel(flash_g_split, "muse_pf_flash_attn");
      fa.group_size(64);
      fa.arg_ptr(0, pf_q_->ptr());
      fa.arg_ptr(1, pf_wk_->ptr());
      fa.arg_ptr(2, pf_wv_->ptr());
      fa.arg_ptr(3, op_ptr);
      fa.arg_ptr(4, ml_ptr);
      fa.arg(5, pos);
      fa.arg(6, C);
      fa.arg(7, span);
      launch(fa, "flash global", (C + 1) / 2, d_.kv_heads, nsp);
      l0::Kernel& mg = kernel(flash_g_split, "muse_pf_attn_merge");
      mg.group_size(d_.head_dim);
      mg.arg_ptr(0, op_ptr);
      mg.arg_ptr(1, ml_ptr);
      mg.arg_ptr(2, pf_attn_->ptr());
      mg.arg(3, pos);
      mg.arg(4, C);
      mg.arg(5, nsp);
      mg.arg(6, span);
      launch(mg, "flash global", d_.q_heads, C, 1);
    } else {
      // Split global layers into 256-row sub-launches (= 1 full GPU wave of 256 WGs) so every WG walks KV tiles in
      // lockstep inside L2 (-10% at 128k, -16% at 336k on BF16).
      const uint32_t sub_rows = sl ? C : 256u;
      for (uint32_t r0 = 0; r0 < C; r0 += sub_rows) {
        const uint32_t rc = std::min(sub_rows, C - r0);
        l0::Kernel& fa = kernel(sl ? flash_s : flash_g, "muse_pf_flash_attn");
        fa.group_size(64);
        fa.arg_ptr(0, static_cast<char*>(pf_q_->ptr()) + size_t(r0) * d_.q_n() * 2u);
        fa.arg_ptr(1, sl ? k_ptr : pf_wk_->ptr());
        fa.arg_ptr(2, sl ? v_ptr : pf_wv_->ptr());
        fa.arg_ptr(3, static_cast<char*>(pf_attn_->ptr()) + size_t(r0) * d_.q_n() * 2u);
        fa.arg(4, pos + r0);
        fa.arg(5, rc);
        launch(fa, sl ? "flash sliding" : "flash global", (rc + 1) / 2, d_.kv_heads, 1);
      }
    }
    l0::Kernel& gq = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_gate_q_tab");
    gq.group_size(512);
    gq.arg_ptr(0, pf_attn_->ptr());
    gq.arg_ptr(1, pf_g_->ptr());
    gq.arg_ptr(2, pf_sig_tab_->ptr());
    if (use_w4a8) {
      gq.arg_ptr(3, pf_xq_i8_->ptr());
      gq.arg_ptr(4, pf_xs_->ptr());
      gq.arg_ptr(5, pf_xsum_->ptr());
      gq.arg(6, Mp_i8);
    } else {
      gq.arg_ptr(3, pf_xq_->ptr());
    }
    launch(gq, "gate", 1, C);
    linear(ly.lin[1], d_.q_n(), "o_proj");
    l0::Kernel& pa = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_post_add_q");
    pa.group_size(512);
    pa.arg_ptr(0, pf_part_->ptr());
    pa.arg(1, one);
    pa.arg_ptr(2, norm_at(l, 1));
    pa.arg_ptr(3, pf_h_->ptr());
    pa.arg_ptr(4, norm_at(l, 2));
    if (use_w4a8) {
      pa.arg_ptr(5, pf_xq_i8_->ptr());
      pa.arg_ptr(6, pf_xs_->ptr());
      pa.arg_ptr(7, pf_xsum_->ptr());
      pa.arg(8, Mp_i8);
    } else {
      pa.arg_ptr(5, pf_xq_->ptr());
    }
    launch(pa, "post-add + norm", 1, C);
    linear(ly.lin[2], H, "gate|up");
    l0::Kernel& sw = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_swiglu_q_tab");
    sw.group_size(512);
    sw.arg_ptr(0, pf_part_->ptr());
    sw.arg_ptr(1, pf_silu_tab_->ptr());
    if (use_w4a8) {
      sw.arg_ptr(2, pf_xq_i8_->ptr());
      sw.arg_ptr(3, pf_xs_->ptr());
      sw.arg_ptr(4, pf_xsum_->ptr());
      sw.arg(5, Mp_i8);
    } else {
      sw.arg_ptr(2, pf_xq_->ptr());
    }
    launch(sw, "swiglu", 1, C);
    linear(ly.lin[3], d_.inter, "down");
    const bool final_bf16 = (l + 1 == d_.layers);
    l0::Kernel& pa2 = kernel(use_w4a8 && !final_bf16 ? prep_i8 : prep_s, "muse_post_add_q");
    pa2.group_size(512);
    pa2.arg_ptr(0, pf_part_->ptr());
    pa2.arg(1, one);
    pa2.arg_ptr(2, norm_at(l, 3));
    pa2.arg_ptr(3, pf_h_->ptr());
    pa2.arg_ptr(4, !final_bf16 ? norm_at(l + 1, 0) : final_norm_->ptr());
    if (use_w4a8 && !final_bf16) {
      pa2.arg_ptr(5, pf_xq_i8_->ptr());
      pa2.arg_ptr(6, pf_xs_->ptr());
      pa2.arg_ptr(7, pf_xsum_->ptr());
      pa2.arg(8, Mp_i8);
    } else {
      pa2.arg_ptr(5, pf_xq_->ptr());
    }
    launch(pa2, "post-add + norm", 1, C);
    if (drafter_ && tap_rows > 0) {
      const auto& tl = drafter_->desc().taps;
      for (uint32_t ti = 0; ti < tl.size(); ++ti) {
        if (tl[ti] == l) {
          l0::Kernel& tc = kernel("muse_df_embed", "muse_df_tap_copy");
          tc.group_size(256);
          tc.arg_ptr(0, static_cast<const char*>(pf_h_->ptr()) + size_t(tap_row0) * H * 2);
          tc.arg_ptr(1, drafter_->pf_taps_ptr());
          tc.arg(2, ti);
          tc.arg(3, uint32_t(tl.size()));
          tc.arg(4, 0u);
          launch(tc, "dflash tap", (H + 255u) / 256u, tap_rows);
          break;
        }
      }
    }
  }
}

uint32_t MuseEngine::prefill(const std::vector<uint32_t>& ids, double* seconds,
                             std::map<std::string, double>* profile, uint32_t chunk_rows) {
  const uint32_t P = uint32_t(ids.size());
  const uint32_t start = cur().pos;
  const uint32_t end = start + P;
  if (P == 0 || end > max_len_) throw std::out_of_range("muse: a prompt of " + std::to_string(P) + " ids");
  const uint32_t chunk_limit = std::clamp(chunk_rows ? chunk_rows : kPfC, 1u, kPfC);
  if (!pf_ids_) {
    if (!pf_w4a8_) {
      const char* w4a8_env = std::getenv("MUSE_W4A8");
      pf_w4a8_ = w4a8_env && w4a8_env[0] != '0';
    }
    pf_ids_ = up(nullptr, size_t(kPfC) * 4);
    pf_h_ = up(nullptr, size_t(kPfC) * d_.hidden * 2);
    pf_xq_ = up(nullptr, size_t(kPfC) * d_.inter * 2);
    imm_.fill(pf_xq_->ptr(), 0u, size_t(kPfC) * d_.inter * 2);
    pf_part_ = up(nullptr, size_t(kPfC) * 2 * d_.inter * 2);
    pf_q_ = up(nullptr, size_t(kPfC) * d_.q_n() * 2);
    pf_g_ = up(nullptr, size_t(kPfC) * d_.q_n() * 2);
    pf_attn_ = up(nullptr, size_t(kPfC) * d_.q_n() * 2);
    pf_wk_ = up(nullptr, size_t(max_len_) * d_.kv_n() * 2);
    pf_wv_ = up(nullptr, size_t(max_len_) * d_.kv_n() * 2);
    pf_silu_tab_ = up(nullptr, 65536 * 4);
    pf_sig_tab_ = up(nullptr, 65536 * 2);
    {
      l0::CmdList tab_l = l0::CmdList::regular(ctx_);
      l0::Kernel& st = kernel("muse_prep_M4096_W2048_R8192", "muse_silu_table");
      st.group_size(256);
      st.arg_ptr(0, pf_silu_tab_->ptr());
      tab_l.launch(st, 256, 1);
      l0::Kernel& gt = kernel("muse_prep_M4096_W2048_R8192", "muse_sig_table");
      gt.group_size(256);
      gt.arg_ptr(0, pf_sig_tab_->ptr());
      tab_l.launch(gt, 256, 1);
      tab_l.close();
      q_.execute(tab_l, &fence_);
      fence_.wait();
    }
  }
  if (pf_w4a8_ && !pf_xq_i8_) {
    pf_xq_i8_ = up(nullptr, size_t(kPfC) * d_.inter);
    imm_.fill(pf_xq_i8_->ptr(), 0u, size_t(kPfC) * d_.inter);
    pf_xs_ = up(nullptr, size_t(kPfC) * 4);
    imm_.fill(pf_xs_->ptr(), 0u, size_t(kPfC) * 4);
    pf_xsum_ = up(nullptr, size_t(kPfC) * (d_.inter / 256) * 4);
    imm_.fill(pf_xsum_->ptr(), 0u, size_t(kPfC) * (d_.inter / 256) * 4);
  }
  if (!pf_w4a8_ && !pf_w_ && P > 320) {
    size_t wmax = 0;
    for (const Linear& w : layers_[0].lin) wmax = std::max(wmax, size_t(w.K) * w.N);
    pf_w_ = up(nullptr, wmax * 2);
    // Cache unpacked bf16 prefill weights in spare VRAM (leaving >= 2.5 GiB headroom) to skip muse_dequant on
    // subsequent chunks and requests.
    constexpr size_t kReserve = size_t(2560) << 20;
    const size_t total_mem = ctx_.memory_bytes();
    size_t budget = total_mem > vram_used_ + kReserve ? total_mem - vram_used_ - kReserve : 0;
    for (Layer& ly : layers_) {
      for (Linear& w : ly.lin) {
        const size_t bytes = size_t(w.K) * w.N * 2;
        if (bytes > budget) continue;
        w.bf16_w = up(nullptr, bytes);
        budget -= bytes;
      }
    }
  }
  const bool grid_on = restore_grid_on();
  const auto t0 = std::chrono::steady_clock::now();
  uint32_t C = 0;
  for (uint32_t off = 0; off < P; off += C) {
    const uint32_t c0 = start + off;
    C = block_hook_
            ? runtime::prefill_chunk_rows(c0, P - off, chunk_limit, true, kBlock, true, runtime::kPrefillTail, grid_on)
            : std::min(chunk_limit, P - off);
    imm_.copy(pf_ids_->ptr(), ids.data() + off, size_t(C) * 4);
    Control c{};
    c.pos = c0;
    c.n_active = C;
    imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
    std::vector<MediaSlice> media_slices;
    const auto& media = cur().media;
    if (media && !media->rows.empty()) {
      size_t total_bytes = 0;
      for (const PromptMedia::Rows& img : media->rows) {
        if (img.bf16.size() % d_.hidden != 0)
          throw std::invalid_argument("muse: image feature buffer is not a multiple of hidden_size");
        const uint32_t img_rows = uint32_t(img.bf16.size() / d_.hidden);
        const uint32_t a = std::max(c0, img.at);
        const uint32_t b = std::min(c0 + C, img.at + img_rows);
        if (a < b) {
          const size_t bytes = size_t(b - a) * d_.hidden * 2;
          media_slices.push_back({a - c0, total_bytes, bytes});
          total_bytes += bytes;
        }
      }
      if (total_bytes > 0) {
        if (!media_stage_ || media_stage_->size() < total_bytes)
          media_stage_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, total_bytes);
        size_t idx = 0;
        for (const PromptMedia::Rows& img : media->rows) {
          const uint32_t img_rows = uint32_t(img.bf16.size() / d_.hidden);
          const uint32_t a = std::max(c0, img.at);
          const uint32_t b = std::min(c0 + C, img.at + img_rows);
          if (a < b) {
            const MediaSlice& ms = media_slices[idx++];
            std::memcpy(static_cast<char*>(media_stage_->ptr()) + ms.stage_off,
                        img.bf16.data() + size_t(a - img.at) * d_.hidden, ms.bytes);
          }
        }
      }
    }
    // Determine which rows of this chunk must be projected into the DFlash 2 drafter's 2048-slot ring.
    // With a PrefixCache block_hook_, keep the ring current at every chunk boundary; otherwise only rows inside
    // the last 2048 positions of the prompt reach the ring.
    uint32_t tap_row0 = 0, tap_rows = 0;
    if (drafter_) {
      if (block_hook_) {
        tap_rows = std::min(C, kDflashRing);
        tap_row0 = C - tap_rows;
      } else {
        const uint32_t win_start = end > kDflashRing ? end - kDflashRing : 0u;
        const uint32_t a = std::max(c0, win_start);
        const uint32_t b = c0 + C;
        if (a < b) {
          tap_row0 = a - c0;
          tap_rows = b - a;
        }
      }
    }
    l0::CmdList L = l0::CmdList::regular(ctx_);
    std::unique_ptr<Prof> prof = profile ? std::make_unique<Prof>(ctx_, 8192) : nullptr;
    record_chunk(L, c0, C, prof.get(), media_slices, tap_row0, tap_rows);
    L.close();
    q_.execute(L, &fence_);
    fence_.wait();
    if (drafter_ && tap_rows > 0) drafter_->project_prefill(c0 + tap_row0, tap_rows);
    if (prof)
      for (size_t i = 0; i < prof->ev.size(); ++i) (*profile)[prof->fam[i]] += prof->ev[i].duration_us();
    cur().pos = c0 + C;
    cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos);
    if (block_hook_ && cur().pos < end && runtime::prefill_hook_point(cur().pos, end, kBlock, grid_on))
      block_hook_(cur().pos, cur().pos % kBlock == 0);
  }
  // the last row's head: its activation row through lm_head, the cap and argmax (which leaves pos = end and the id)
  Control c{};
  c.pos = end - 1;
  c.n_active = 1;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  l0::CmdList L = l0::CmdList::regular(ctx_);
  gemv(L, head_, static_cast<char*>(pf_xq_->ptr()) + size_t(C - 1) * d_.hidden * 2, nullptr, "");
  l0::Kernel& hd = kernel("muse_prep_M1_W2048_R8192", "muse_head");
  hd.group_size(256);
  hd.arg_ptr(0, part_->ptr());
  hd.arg(1, 1u);
  hd.arg_ptr(2, logits_->ptr());
  L.launch(hd, (d_.vocab + 255) / 256, 1);
  l0::Kernel& a1 = kernel("muse_argmax_stage1_M1", "argmax_stage1");
  a1.group_size(256);
  a1.arg_ptr(0, logits_->ptr());
  a1.arg_ptr(1, argmax_part_->ptr());
  L.launch(a1, kArgmaxGroups, 1);
  l0::Kernel& a2 = kernel("muse_argmax_stage2", "argmax_stage2");
  a2.group_size(256);
  a2.arg_ptr(0, ctrl_->ptr());
  a2.arg_ptr(1, argmax_part_->ptr());
  L.launch(a2, 1, 1);
  L.close();
  q_.execute(L, &fence_);
  fence_.wait();
  if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  cur().head_id = c.out_token[0];
  cur().pos = end;
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos);
  if (block_hook_) block_hook_(end, end % kBlock == 0);
  return cur().head_id;
}

void MuseEngine::ensure_tp_prefill_scratch() {
  if (!pf_w4a8_) {
    const char* w4a8_env = std::getenv("MUSE_W4A8");
    pf_w4a8_ = w4a8_env && w4a8_env[0] != '0';
  }
  if (!pf_lanes_[0].ids) {
    for (uint32_t li = 0; li < 2; ++li) {
      PfLane& ln = pf_lanes_[li];
      ln.ctrl = up(nullptr, sizeof(Control));
      ln.ids = up(nullptr, size_t(kPfC) * 4);
      ln.h = up(nullptr, size_t(kPfC) * d_.hidden * 2);
      ln.xq = up(nullptr, size_t(kPfC) * inter_loc() * 2);
      imm_.fill(ln.xq->ptr(), 0u, ln.xq->size());
      ln.part = up(nullptr, size_t(kPfC) * 2 * inter_loc() * 2);
      ln.q = up(nullptr, size_t(kPfC) * q_n_loc() * 2);
      ln.g = up(nullptr, size_t(kPfC) * q_n_loc() * 2);
      ln.attn = up(nullptr, size_t(kPfC) * q_n_loc() * 2);
      ln.peer = up(nullptr, size_t(2) * kPfC * d_.hidden * 2);
    }
    pf_wk_ = up(nullptr, size_t(max_len_) * kv_n_loc() * 2);
    pf_wv_ = up(nullptr, size_t(max_len_) * kv_n_loc() * 2);
    pf_silu_tab_ = up(nullptr, 65536 * 4);
    pf_sig_tab_ = up(nullptr, 65536 * 2);
    l0::CmdList tab_l = l0::CmdList::regular(ctx_);
    l0::Kernel& st = kernel("muse_prep_M4096_W2048_R8192_TP", "muse_silu_table");
    st.group_size(256);
    st.arg_ptr(0, pf_silu_tab_->ptr());
    tab_l.launch(st, 256, 1);
    l0::Kernel& gt = kernel("muse_prep_M4096_W2048_R8192_TP", "muse_sig_table");
    gt.group_size(256);
    gt.arg_ptr(0, pf_sig_tab_->ptr());
    tab_l.launch(gt, 256, 1);
    tab_l.close();
    q_.execute(tab_l, &fence_);
    fence_.wait();
  }
  if (pf_w4a8_ && !pf_lanes_[0].xq_i8) {
    for (uint32_t li = 0; li < 2; ++li) {
      PfLane& ln = pf_lanes_[li];
      ln.xq_i8 = up(nullptr, size_t(kPfC) * inter_loc());
      imm_.fill(ln.xq_i8->ptr(), 0u, ln.xq_i8->size());
      ln.xs = up(nullptr, size_t(kPfC) * 4);
      imm_.fill(ln.xs->ptr(), 0u, ln.xs->size());
      ln.xsum = up(nullptr, size_t(kPfC) * (inter_loc() / 256) * 4);
      imm_.fill(ln.xsum->ptr(), 0u, ln.xsum->size());
    }
  }
  if (!pf_w4a8_ && !pf_w_) {
    size_t wmax = 0;
    for (const Linear& w : layers_[0].lin) wmax = std::max(wmax, size_t(w.K) * w.N);
    pf_w_ = up(nullptr, wmax * 2);
    constexpr size_t kReserve = size_t(2560) << 20;
    const size_t total_mem = ctx_.memory_bytes();
    size_t budget = total_mem > vram_used_ + kReserve ? total_mem - vram_used_ - kReserve : 0;
    for (Layer& ly : layers_) {
      for (Linear& w : ly.lin) {
        const size_t bytes = size_t(w.K) * w.N * 2;
        if (bytes > budget) continue;
        w.bf16_w = up(nullptr, bytes);
        budget -= bytes;
      }
    }
  }
}

void* MuseEngine::record_tp_prefill_unit(l0::CmdList& L, uint32_t lane_idx, uint32_t unit_idx, uint32_t pos, uint32_t C,
                                         const void* ids_src, const void* ctrl_src,
                                         const std::vector<MediaSlice>& media_slices, uint32_t tap_row0,
                                         uint32_t tap_rows, Prof* prof) {
  PfLane& ln = pf_lanes_[lane_idx];
  auto launch = [&](l0::Kernel& k, const std::string& fam, uint32_t gx, uint32_t gy, uint32_t gz = 1) {
    L.launch(k, gx, gy, gz, prof ? prof->next(fam) : nullptr);
  };
  const std::string prep_s = "muse_prep_M4096_W2048_R8192_TP";
  const std::string prep_g = "muse_prep_M4096_W0_TP";
  const std::string prep_i8 = "muse_prep_M4096_I8_TP";
  const uint32_t H = d_.hidden, Mp = (C + 255) / 256 * 256, Mp128 = (C + 127) / 128 * 128, Mp64 = (C + 63) / 64 * 64;
  const bool direct_fq4 = (C <= 320) && !pf_w4a8_;
  const bool use_w4a8 = pf_w4a8_;
  const std::string flash_s = "muse_pf_attn_Q16KV1_W2048_R8192";
  const std::string flash_g = "muse_pf_attn_Q16KV1_F";
  const std::string flash_g_split = "muse_pf_attn_Q16KV1_F_SPLIT";
  const uint32_t Mp_i8 = Mp128;
  auto norm_at = [&](uint32_t l, int j) { return static_cast<char*>(layers_[l].norms->ptr()) + size_t(j) * H * 4; };
  auto linear = [&](Linear& w, uint32_t lda, const std::string& name) {
    if (direct_fq4) {
      l0::Kernel& gm = kernel("muse_pf_gemm_fq4_A8_B1_S4", "muse_pf_gemm_fq4");
      gm.group_size(64);
      gm.arg_ptr(0, ln.xq->ptr());
      gm.arg_ptr(1, w.codes->ptr());
      gm.arg_ptr(2, w.scale->ptr());
      gm.arg_ptr(3, w.offset->ptr());
      gm.arg_ptr(4, ln.part->ptr());
      gm.arg(5, Mp64);
      gm.arg(6, w.K);
      gm.arg(7, w.N);
      gm.arg(8, lda);
      gm.arg(9, w.N);
      launch(gm, "gemm " + name, Mp64 / 64, w.N / 64);
      return;
    }
    if (use_w4a8) {
      l0::Kernel& gm = kernel("muse_pf_gemm_w4a8_RG8", "muse_pf_gemm_w4a8");
      gm.group_size(512);
      gm.arg_ptr(0, ln.xq_i8->ptr());
      gm.arg_ptr(1, ln.xs->ptr());
      gm.arg_ptr(2, ln.xsum->ptr());
      gm.arg_ptr(3, w.codes->ptr());
      gm.arg_ptr(4, w.scale->ptr());
      gm.arg_ptr(5, w.offset->ptr());
      gm.arg_ptr(6, ln.part->ptr());
      gm.arg(7, Mp_i8);
      gm.arg(8, w.K);
      gm.arg(9, w.N);
      gm.arg(10, w.N);
      launch(gm, "gemm " + name, Mp_i8 / 128, w.N / 256);
      return;
    }
    void* w_ptr = w.bf16_w ? w.bf16_w->ptr() : pf_w_->ptr();
    if (!w.bf16_w || !w.bf16_ready) {
      l0::Kernel& dq = kernel(prep_s, "muse_dequant");
      dq.group_size(256);
      dq.arg_ptr(0, w.codes->ptr());
      dq.arg_ptr(1, w.scale->ptr());
      dq.arg_ptr(2, w.offset->ptr());
      dq.arg_ptr(3, w_ptr);
      dq.arg(4, w.K);
      dq.arg(5, w.N);
      launch(dq, "dequant " + name, w.N / 256, w.K / 8);
      if (w.bf16_w) w.bf16_ready = true;
    }
    l0::Kernel& gm = kernel("pf_gemm_T0_B16_RG8", "pf_gemm");
    gm.group_size(512);
    gm.arg_ptr(0, ln.xq->ptr());
    gm.arg_ptr(1, w_ptr);
    gm.arg_ptr(2, ln.part->ptr());
    gm.arg(3, Mp);
    gm.arg(4, w.K);
    gm.arg(5, w.N);
    gm.arg(6, lda);
    gm.arg(7, w.N);
    gm.arg(8, w.N);
    gm.arg(9, uint64_t(0));
    gm.arg(10, uint64_t(0));
    gm.arg(11, uint64_t(0));
    launch(gm, "gemm " + name, Mp / 256, w.N / 256);
  };
  auto post_add_tp = [&](const void* post_w, const void* next_w, bool out_i8) {
    const void* peer_ptr = static_cast<const char*>(ln.peer->ptr()) + size_t((unit_idx - 1u) & 1u) * kPfC * H * 2;
    const void* p0 = tp_.rank == 0 ? ln.part->ptr() : peer_ptr;
    const void* p1 = tp_.rank == 0 ? peer_ptr : ln.part->ptr();
    l0::Kernel& pa = kernel(out_i8 ? prep_i8 : prep_s, "muse_post_add_q_tp");
    pa.group_size(512);
    pa.arg_ptr(0, p0);
    pa.arg_ptr(1, p1);
    pa.arg_ptr(2, post_w);
    pa.arg_ptr(3, ln.h->ptr());
    pa.arg_ptr(4, next_w);
    if (out_i8) {
      pa.arg_ptr(5, ln.xq_i8->ptr());
      pa.arg_ptr(6, ln.xs->ptr());
      pa.arg_ptr(7, ln.xsum->ptr());
      pa.arg(8, Mp_i8);
    } else {
      pa.arg_ptr(5, ln.xq->ptr());
    }
    launch(pa, "post-add + norm", 1, C);
  };
  auto record_attn_and_oproj = [&](uint32_t l) {
    Layer& ly = layers_[l];
    const bool sl = d_.is_sliding(l);
    const uint32_t one = 1;
    linear(ly.lin[0], H, "q|k|v|g");
    void* k_ptr = slot_k(l, cur_slot_);
    void* v_ptr = slot_v(l, cur_slot_);
    const uint32_t depth = pos + C;
    const uint32_t heads_all = 2 * q_heads_loc() + 2 * kv_heads_loc();
    if (use_w4a8 && sl) {
      l0::Kernel& ap = kernel(prep_i8, "muse_attn_prep_sl");
      ap.group_size(128);
      ap.arg_ptr(0, ln.ctrl->ptr());
      ap.arg_ptr(1, ln.part->ptr());
      ap.arg_ptr(2, rope_->ptr());
      ap.arg_ptr(3, ln.q->ptr());
      ap.arg_ptr(4, k_ptr);
      ap.arg_ptr(5, v_ptr);
      ap.arg_ptr(6, ln.g->ptr());
      launch(ap, "attn prep", (heads_all + 3u) / 4u, C);
    } else {
      l0::Kernel& ap = kernel(sl ? prep_s : prep_g, "muse_attn_prep");
      ap.group_size(128);
      ap.arg_ptr(0, ln.ctrl->ptr());
      ap.arg_ptr(1, ln.part->ptr());
      ap.arg(2, one);
      ap.arg_ptr(3, sl ? rope_->ptr() : slot_kv_so(l, cur_slot_));
      ap.arg_ptr(4, ln.q->ptr());
      ap.arg_ptr(5, k_ptr);
      ap.arg_ptr(6, v_ptr);
      ap.arg_ptr(7, ln.g->ptr());
      launch(ap, "attn prep", heads_all, C);
    }
    if (!sl) {
      l0::Kernel& wd = kernel(prep_g, "muse_kv_widen");
      wd.group_size(256);
      wd.arg_ptr(0, k_ptr);
      wd.arg_ptr(1, v_ptr);
      wd.arg_ptr(2, slot_kv_so(l, cur_slot_));
      wd.arg_ptr(3, pf_wk_->ptr());
      wd.arg_ptr(4, pf_wv_->ptr());
      wd.arg(5, depth);
      launch(wd, "kv widen", (depth + 15) / 16, kv_heads_loc(), 1);
    }
    if (!sl && !deterministic_ && C <= 384u && depth >= 4096u) {
      const uint32_t nsp_tgt = std::clamp((512u / kv_heads_loc()) / std::max(C, 1u), 2u, 16u);
      const uint32_t span = ((depth + nsp_tgt - 1u) / nsp_tgt + 63u) / 64u * 64u;
      const uint32_t nsp = (depth + span - 1u) / span;
      const size_t op_bytes = size_t(nsp) * C * q_n_loc() * 4;
      const size_t ml_off = (op_bytes + 255u) & ~size_t(255u);
      void* op_ptr = ln.part->ptr();
      void* ml_ptr = static_cast<char*>(ln.part->ptr()) + ml_off;
      l0::Kernel& fa = kernel(flash_g_split, "muse_pf_flash_attn");
      fa.group_size(64);
      fa.arg_ptr(0, ln.q->ptr());
      fa.arg_ptr(1, pf_wk_->ptr());
      fa.arg_ptr(2, pf_wv_->ptr());
      fa.arg_ptr(3, op_ptr);
      fa.arg_ptr(4, ml_ptr);
      fa.arg(5, pos);
      fa.arg(6, C);
      fa.arg(7, span);
      launch(fa, "flash global", (C + 1) / 2, kv_heads_loc(), nsp);
      l0::Kernel& mg = kernel(flash_g_split, "muse_pf_attn_merge");
      mg.group_size(d_.head_dim);
      mg.arg_ptr(0, op_ptr);
      mg.arg_ptr(1, ml_ptr);
      mg.arg_ptr(2, ln.attn->ptr());
      mg.arg(3, pos);
      mg.arg(4, C);
      mg.arg(5, nsp);
      mg.arg(6, span);
      launch(mg, "flash global", q_heads_loc(), C, 1);
    } else {
      // At KV_HEADS=1, 512 rows / 2 = 256 WGs = 1 exact full GPU wave for L2 lockstep.
      const uint32_t sub_rows = sl ? C : 512u;
      for (uint32_t r0 = 0; r0 < C; r0 += sub_rows) {
        const uint32_t rc = std::min(sub_rows, C - r0);
        l0::Kernel& fa = kernel(sl ? flash_s : flash_g, "muse_pf_flash_attn");
        fa.group_size(64);
        fa.arg_ptr(0, static_cast<char*>(ln.q->ptr()) + size_t(r0) * q_n_loc() * 2u);
        fa.arg_ptr(1, sl ? k_ptr : pf_wk_->ptr());
        fa.arg_ptr(2, sl ? v_ptr : pf_wv_->ptr());
        fa.arg_ptr(3, static_cast<char*>(ln.attn->ptr()) + size_t(r0) * q_n_loc() * 2u);
        fa.arg(4, pos + r0);
        fa.arg(5, rc);
        launch(fa, sl ? "flash sliding" : "flash global", (rc + 1) / 2, kv_heads_loc(), 1);
      }
    }
    l0::Kernel& gq = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_gate_q_tab");
    gq.group_size(512);
    gq.arg_ptr(0, ln.attn->ptr());
    gq.arg_ptr(1, ln.g->ptr());
    gq.arg_ptr(2, pf_sig_tab_->ptr());
    if (use_w4a8) {
      gq.arg_ptr(3, ln.xq_i8->ptr());
      gq.arg_ptr(4, ln.xs->ptr());
      gq.arg_ptr(5, ln.xsum->ptr());
      gq.arg(6, Mp_i8);
    } else {
      gq.arg_ptr(3, ln.xq->ptr());
    }
    launch(gq, "gate", 1, C);
    linear(ly.lin[1], q_n_loc(), "o_proj");
  };
  auto maybe_tap = [&](uint32_t l) {
    if (!drafter_ || tap_rows == 0) return;
    const auto& tl = drafter_->desc().taps;
    for (uint32_t ti = 0; ti < tl.size(); ++ti) {
      if (tl[ti] == l) {
        l0::Kernel& tc = kernel("muse_df_embed", "muse_df_tap_copy");
        tc.group_size(256);
        tc.arg_ptr(0, static_cast<const char*>(ln.h->ptr()) + size_t(tap_row0) * H * 2);
        tc.arg_ptr(1, drafter_->pf_taps_ptr(lane_idx));
        tc.arg(2, ti);
        tc.arg(3, uint32_t(tl.size()));
        tc.arg(4, 0u);
        launch(tc, "dflash tap", (H + 255u) / 256u, tap_rows);
        break;
      }
    }
  };

  if (unit_idx == 0) {
    L.copy(ln.ids->ptr(), ids_src, size_t(C) * 4);
    L.copy(ln.ctrl->ptr(), ctrl_src, sizeof(Control));
    l0::Kernel& emb = kernel(prep_s, "muse_embed");
    emb.group_size(512);
    emb.arg_ptr(0, ln.ids->ptr());
    emb.arg_ptr(1, emb_codes_->ptr());
    emb.arg_ptr(2, emb_scale_->ptr());
    emb.arg_ptr(3, emb_offset_->ptr());
    emb.arg_ptr(4, ln.h->ptr());
    launch(emb, "embed + norm", 1, C);
    for (const MediaSlice& ms : media_slices) {
      L.copy(static_cast<char*>(ln.h->ptr()) + size_t(ms.chunk_row) * H * 2,
             static_cast<const char*>(media_stage_->ptr()) + ms.stage_off, ms.bytes);
    }
    l0::Kernel& nq = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_norm_q");
    nq.group_size(512);
    nq.arg_ptr(0, ln.h->ptr());
    nq.arg_ptr(1, norm_at(0, 0));
    if (use_w4a8) {
      nq.arg_ptr(2, ln.xq_i8->ptr());
      nq.arg_ptr(3, ln.xs->ptr());
      nq.arg_ptr(4, ln.xsum->ptr());
      nq.arg(5, Mp_i8);
    } else {
      nq.arg_ptr(2, ln.xq->ptr());
    }
    launch(nq, "embed + norm", 1, C);
    record_attn_and_oproj(0);
    return ln.part->ptr();
  }
  if (unit_idx == 2 * d_.layers) {
    const uint32_t last_l = d_.layers - 1;
    post_add_tp(norm_at(last_l, 3), final_norm_->ptr(), /*out_i8=*/false);
    maybe_tap(last_l);
    return nullptr;
  }
  if (unit_idx & 1u) {
    const uint32_t l = (unit_idx - 1) / 2;
    Layer& ly = layers_[l];
    post_add_tp(norm_at(l, 1), norm_at(l, 2), use_w4a8);
    linear(ly.lin[2], H, "gate|up");
    l0::Kernel& sw = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_swiglu_q_tab");
    sw.group_size(512);
    sw.arg_ptr(0, ln.part->ptr());
    sw.arg_ptr(1, pf_silu_tab_->ptr());
    if (use_w4a8) {
      sw.arg_ptr(2, ln.xq_i8->ptr());
      sw.arg_ptr(3, ln.xs->ptr());
      sw.arg_ptr(4, ln.xsum->ptr());
      sw.arg(5, Mp_i8);
    } else {
      sw.arg_ptr(2, ln.xq->ptr());
    }
    launch(sw, "swiglu", 1, C);
    linear(ly.lin[3], inter_loc(), "down");
    return ln.part->ptr();
  } else {
    const uint32_t prev_l = unit_idx / 2 - 1;
    const uint32_t next_l = prev_l + 1;
    post_add_tp(norm_at(prev_l, 3), norm_at(next_l, 0), use_w4a8);
    maybe_tap(prev_l);
    record_attn_and_oproj(next_l);
    return ln.part->ptr();
  }
}

void MuseEngine::record_tp_prefill_head(l0::CmdList& L, uint32_t lane_idx, uint32_t last_row, const void* ctrl_src) {
  PfLane& ln = pf_lanes_[lane_idx];
  L.copy(ctrl_->ptr(), ctrl_src, sizeof(Control));
  gemv(L, head_, static_cast<char*>(ln.xq->ptr()) + size_t(last_row) * d_.hidden * 2, nullptr, "");
  l0::Kernel& hd = kernel("muse_prep_M1_W2048_R8192_TP", "muse_head");
  hd.group_size(256);
  hd.arg_ptr(0, part_->ptr());
  hd.arg(1, 1u);
  hd.arg_ptr(2, logits_->ptr());
  L.launch(hd, (vocab_loc() + 255) / 256, 1);
  const std::string abin = "muse_tp_argmax_B" + std::to_string(tp_.rank * vocab_loc());
  l0::Kernel& a1 = kernel(abin, "tp_argmax_stage1");
  a1.group_size(256);
  a1.arg_ptr(0, logits_->ptr());
  a1.arg_ptr(1, argmax_part_->ptr());
  L.launch(a1, argmax_groups(), 1);
  l0::Kernel& a2 = kernel(abin, "tp_argmax_stage2");
  a2.group_size(256);
  a2.arg_ptr(0, ctrl_->ptr());
  a2.arg_ptr(1, argmax_part_->ptr());
  L.launch(a2, 1, 1);
}

void MuseEngine::reset() {
  Control c{};
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  const size_t ring_bytes = size_t(kRing) * kv_n_loc() * 2;
  const uint32_t g_rows = std::min(cur().kv_dirty_pos, max_len_);
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (d_.is_sliding(l)) {
      imm_.fill(slot_k(l, cur_slot_), 0u, ring_bytes);
      imm_.fill(slot_v(l, cur_slot_), 0u, ring_bytes);
    } else if (g_rows > 0) {
      imm_.fill(slot_k(l, cur_slot_), 0u, size_t(g_rows) * kv_heads_loc() * 16 * 4);
      imm_.fill(slot_v(l, cur_slot_), 0u, size_t(g_rows) * kv_heads_loc() * 16 * 4);
      imm_.fill(slot_kv_so(l, cur_slot_), 0u, size_t(g_rows) * kv_heads_loc() * 8 * 4);
    }
  }
  cur().pos = 0;
  cur().kv_dirty_pos = 0;
  cur().spec_verified_n = 0;
  if (drafter_) drafter_->reset();
}

size_t MuseEngine::rings_state_bytes() const {
  return size_t(d_.sliding_before(d_.layers)) * kRingKeep * 2 * kv_n_loc() * 2;
}

size_t MuseEngine::state_bytes() const {
  return rings_state_bytes() + (drafter_ ? drafter_->ring_bytes() : 0);
}

size_t MuseEngine::kv_bytes(uint32_t positions) const {
  return size_t(d_.global_before(d_.layers)) * positions * global_kv_bytes_loc();
}

void MuseEngine::save_rings(void* host, uint32_t pos, l0::CmdList* copy_list) {
  l0::CmdList& cl = copy_list ? *copy_list : imm_;
  auto* dst = static_cast<uint8_t*>(host);
  const size_t row_bytes = size_t(kv_n_loc()) * 2;
  const size_t layer_half = size_t(kRingKeep) * row_bytes;
  const uint32_t keep = std::min(pos, kRingKeep);
  const uint32_t p0 = pos - keep;
  const size_t pad_bytes = size_t(kRingKeep - keep) * row_bytes;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (!d_.is_sliding(l)) continue;
    for (const void* buf : {slot_k(l, cur_slot_), slot_v(l, cur_slot_)}) {
      if (pad_bytes) std::memset(dst, 0, pad_bytes);
      if (keep > 0) {
        const uint32_t s0 = p0 % kRing;
        const uint32_t first = std::min(keep, kRing - s0);
        const uint32_t second = keep - first;
        const auto* src = static_cast<const uint8_t*>(buf);
        cl.copy(dst + pad_bytes, src + size_t(s0) * row_bytes, size_t(first) * row_bytes);
        if (second > 0) cl.copy(dst + pad_bytes + size_t(first) * row_bytes, src, size_t(second) * row_bytes);
      }
      dst += layer_half;
    }
  }
}

void MuseEngine::load_rings(const void* host, uint32_t pos, l0::CmdList* copy_list) {
  if (pos > max_len_) throw std::out_of_range("muse: load_state pos past max_len");
  l0::CmdList& cl = copy_list ? *copy_list : imm_;
  const auto* src = static_cast<const uint8_t*>(host);
  const size_t row_bytes = size_t(kv_n_loc()) * 2;
  const size_t ring_bytes = size_t(kRing) * row_bytes;
  const size_t layer_half = size_t(kRingKeep) * row_bytes;
  const uint32_t keep = std::min(pos, kRingKeep);
  const uint32_t p0 = pos - keep;
  const size_t pad_bytes = size_t(kRingKeep - keep) * row_bytes;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (!d_.is_sliding(l)) continue;
    for (void* buf : {slot_k(l, cur_slot_), slot_v(l, cur_slot_)}) {
      cl.fill(buf, 0u, ring_bytes);
      if (keep > 0) {
        const uint32_t s0 = p0 % kRing;
        const uint32_t first = std::min(keep, kRing - s0);
        const uint32_t second = keep - first;
        auto* dst = static_cast<uint8_t*>(buf);
        cl.copy(dst + size_t(s0) * row_bytes, src + pad_bytes, size_t(first) * row_bytes);
        if (second > 0) cl.copy(dst, src + pad_bytes + size_t(first) * row_bytes, size_t(second) * row_bytes);
      }
      src += layer_half;
    }
  }
}

void MuseEngine::save_global_kv(uint32_t begin, uint32_t end, void* host, l0::CmdList* copy_list) {
  if (begin > end || end > max_len_) throw std::out_of_range("muse: save_kv range out of bounds");
  const uint32_t count = end - begin;
  if (count == 0) return;
  l0::CmdList& cl = copy_list ? *copy_list : imm_;
  auto* dst = static_cast<uint8_t*>(host);
  const size_t k_row = size_t(kv_heads_loc()) * 16 * 4;
  const size_t so_row = size_t(kv_heads_loc()) * 8 * 4;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (d_.is_sliding(l)) continue;
    cl.copy(dst, static_cast<const uint8_t*>(slot_k(l, cur_slot_)) + size_t(begin) * k_row, size_t(count) * k_row);
    dst += size_t(count) * k_row;
    cl.copy(dst, static_cast<const uint8_t*>(slot_v(l, cur_slot_)) + size_t(begin) * k_row, size_t(count) * k_row);
    dst += size_t(count) * k_row;
    cl.copy(dst, static_cast<const uint8_t*>(slot_kv_so(l, cur_slot_)) + size_t(begin) * so_row,
            size_t(count) * so_row);
    dst += size_t(count) * so_row;
  }
}

void MuseEngine::load_global_kv(uint32_t begin, uint32_t end, const void* host, l0::CmdList* copy_list) {
  if (begin > end || end > max_len_) throw std::out_of_range("muse: load_kv range out of bounds");
  const uint32_t count = end - begin;
  if (count == 0) return;
  l0::CmdList& cl = copy_list ? *copy_list : imm_;
  const auto* src = static_cast<const uint8_t*>(host);
  const size_t k_row = size_t(kv_heads_loc()) * 16 * 4;
  const size_t so_row = size_t(kv_heads_loc()) * 8 * 4;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (d_.is_sliding(l)) continue;
    cl.copy(static_cast<uint8_t*>(slot_k(l, cur_slot_)) + size_t(begin) * k_row, src, size_t(count) * k_row);
    src += size_t(count) * k_row;
    cl.copy(static_cast<uint8_t*>(slot_v(l, cur_slot_)) + size_t(begin) * k_row, src, size_t(count) * k_row);
    src += size_t(count) * k_row;
    cl.copy(static_cast<uint8_t*>(slot_kv_so(l, cur_slot_)) + size_t(begin) * so_row, src, size_t(count) * so_row);
    src += size_t(count) * so_row;
  }
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, end);
}

void MuseEngine::save_state(void* host) {
  save_rings(host, cur().pos);
  if (drafter_) drafter_->save_ring(static_cast<uint8_t*>(host) + rings_state_bytes());
}

void MuseEngine::load_state(const void* host, uint32_t pos) {
  load_rings(host, pos);
  if (drafter_) drafter_->load_ring(static_cast<const uint8_t*>(host) + rings_state_bytes());
  Control c{};
  c.pos = pos;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  cur().pos = pos;
  cur().spec_verified_n = 0;
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, pos);
}

void MuseEngine::save_kv(uint32_t begin, uint32_t end, void* host) { save_global_kv(begin, end, host); }

void MuseEngine::load_kv(uint32_t begin, uint32_t end, const void* host) { load_global_kv(begin, end, host); }

void MuseEngine::read_linear_device(uint32_t layer, model::MuseLinearId id, std::vector<uint32_t>& codes,
                                    std::vector<uint16_t>& scale, std::vector<uint16_t>& offset) {
  const Linear& w = (id == model::MuseLinearId::LmHead) ? head_ : layers_.at(layer).lin[size_t(id)];
  codes.resize(size_t(w.K / 8) * w.N);
  scale.resize(size_t(w.K / d_.group) * w.N);
  offset.resize(scale.size());
  imm_.copy(codes.data(), w.codes->ptr(), codes.size() * 4);
  imm_.copy(scale.data(), w.scale->ptr(), scale.size() * 2);
  imm_.copy(offset.data(), w.offset->ptr(), offset.size() * 2);
}

void MuseEngine::read_embed_device(std::vector<uint8_t>& codes, std::vector<uint16_t>& scale,
                                   std::vector<uint16_t>& offset) {
  codes.resize(size_t(d_.vocab) * d_.hidden / 2);
  scale.resize(size_t(d_.vocab) * (d_.hidden / d_.group));
  offset.resize(scale.size());
  imm_.copy(codes.data(), emb_codes_->ptr(), codes.size());
  imm_.copy(scale.data(), emb_scale_->ptr(), scale.size() * 2);
  imm_.copy(offset.data(), emb_offset_->ptr(), offset.size() * 2);
}

void MuseEngine::read_persistent_state(std::vector<uint8_t>& out) {
  const size_t sb = state_bytes();
  const size_t kb = kv_bytes(cur().pos);
  out.resize(sizeof(Control) + sb + kb);
  imm_.copy(out.data(), ctrl_->ptr(), sizeof(Control));
  save_state(out.data() + sizeof(Control));
  save_kv(0, cur().pos, out.data() + sizeof(Control) + sb);
}

void MuseEngine::poison_scratch() {
  constexpr uint32_t kPoison = 0xA5A5A5A5u;
  auto fill = [&](const std::unique_ptr<l0::Mem>& m) {
    if (m && m->size()) imm_.fill(m->ptr(), kPoison, m->size());
  };
  for (const auto* m : {&h_, &xq_, &part_, &qv_, &g_, &attn_acc_, &attn_ms_, &attn_out_, &logits_, &argmax_part_,
                        &sw_h_, &sw_amax_, &post_a_, &post_ssa_, &post_ssh_, &post_mh_, &post_mn_, &pf_ids_, &pf_h_,
                        &pf_xq_, &pf_part_, &pf_q_, &pf_g_, &pf_attn_, &pf_w_, &pf_wk_, &pf_wv_, &pf_xq_i8_, &pf_xs_,
                        &pf_xsum_}) {
    fill(*m);
  }
  for (const PfLane& ln : pf_lanes_) {
    for (const auto* m : {&ln.h, &ln.part, &ln.q, &ln.g, &ln.attn, &ln.peer}) fill(*m);
  }
}

uint32_t MuseEngine::step(uint32_t id, uint32_t pos) {
  if (pos >= max_len_) throw std::out_of_range("muse: position " + std::to_string(pos) + " past max_len");
  Control c{};
  c.pos = pos;
  c.n_active = 1;
  c.cur_token[0] = id;
  if (seqs_ > 1) {
    c.deep_cur[0] = pos;
    c.deep_cur[16] = cur_slot_;
    c.deep_cur[32] = max_len_;
  }
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  q_.execute(tap_list_ ? *tap_list_ : list_, &fence_);
  fence_.wait();
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  if (drafter_) drafter_->project_commit(pos, 1);
  cur().head_id = c.out_token[0];
  cur().pos = pos + 1;
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos);
  return cur().head_id;
}

std::vector<uint32_t> MuseEngine::generate(uint32_t n, double* seconds) {
  Control c{};
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  if (c.pos + n > max_len_) throw std::out_of_range("muse: generating past max_len");
  std::vector<uint32_t> out;
  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    q_.execute(list_, &fence_);
    fence_.wait();
    imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
    out.push_back(c.out_token[0]);
  }
  cur().pos = c.pos;
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos);
  if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

std::vector<uint16_t> MuseEngine::taps() {
  if (!taps_) return {};
  std::vector<uint16_t> v(size_t(d_.layers + 1) * d_.hidden);
  imm_.copy(v.data(), taps_->ptr(), v.size() * 2);
  return v;
}

std::vector<float> MuseEngine::logits() {
  std::vector<float> v(d_.vocab);
  read_logits(v);
  return v;
}

void MuseEngine::read_logits(std::span<float> dst) {
  if (dst.size() < d_.vocab) throw std::out_of_range("muse: logits destination too small");
  imm_.copy(dst.data(), logits_->ptr(), size_t(d_.vocab) * 4);
}

void MuseEngine::read_logits_local(std::span<float> dst) {
  if (dst.size() < vocab_loc()) throw std::out_of_range("muse: local logits destination too small");
  imm_.copy(dst.data(), logits_->ptr(), size_t(vocab_loc()) * 4);
}

}  // namespace runtime::muse

namespace runtime::muse {

void MuseEngine::profile_step(std::map<std::string, double>& profile) {
  l0::CmdList L = l0::CmdList::regular(ctx_);
  Prof prof(ctx_);
  record(L, &prof);
  q_.execute(L, &fence_);
  fence_.wait();
  for (size_t i = 0; i < prof.ev.size(); ++i) profile[prof.fam[i]] += prof.ev[i].duration_us();
}

}  // namespace runtime::muse
