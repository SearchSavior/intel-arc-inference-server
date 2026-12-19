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

#include "common/json.h"
#include "kernels/kernels.h"
#include "loader/safetensors.h"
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
                       bool deterministic)
    : ctx_(ctx),
      q_(ctx),
      fence_(q_),
      imm_(l0::CmdList::immediate(ctx)),
      d_(model::muse15_desc(common::json::parse(slurp(snapshot + "/config.json")))),
      max_len_(max_len),
      pf_w4a8_(pf_w4a8),
      deterministic_(deterministic),
      list_(l0::CmdList::regular(ctx)) {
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
      L.k = up(nullptr, size_t(kRing) * d_.kv_n() * 2);
      L.v = up(nullptr, size_t(kRing) * d_.kv_n() * 2);
    } else {
      // Packed 4-bit global K/V (320 B/pos): K, V u32 [max_len][kv_heads][16],
      // kv_so u32 [max_len][kv_heads][8] (4 K + 4 V packed f16 {scale, offset}).
      L.k = up(nullptr, size_t(max_len) * d_.kv_heads * 16 * 4);
      L.v = up(nullptr, size_t(max_len) * d_.kv_heads * 16 * 4);
      L.kv_so = up(nullptr, size_t(max_len) * d_.kv_heads * 8 * 4);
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
  kv_dirty_pos_ = max_len_;
  reset();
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

// A profiled list: one timestamp event a launch and its family's name.
struct MuseEngine::Prof {
  uint32_t cap;
  l0::EventPool pool;
  std::vector<l0::Event> ev;
  std::vector<std::string> fam;
  explicit Prof(l0::Context& ctx, uint32_t max_events = 2048) : cap(max_events), pool(ctx, max_events) {
    ev.reserve(max_events);
  }
  l0::Event* next(const std::string& f) {
    if (ev.size() >= cap) throw std::overflow_error("muse: profile event pool exceeded (" + std::to_string(cap) + ")");
    ev.emplace_back(pool, uint32_t(ev.size()));
    fam.push_back(f);
    return &ev.back();
  }
};

void MuseEngine::gemv(l0::CmdList& list, Linear& w, const void* x, Prof* prof, const char* fam, uint32_t M,
                      void* part_out) {
  const bool nc2 = (M == 1) && w.nc2;
  const std::string bin = std::string(nc2 ? "gemv_fq4_nc2_M" : "gemv_fq4_M") + std::to_string(M) + "_K" +
                          std::to_string(w.K) + "_N" + std::to_string(w.N) + "_S" + std::to_string(w.S);
  l0::Kernel& k = kernel(bin, "gemv");
  k.group_size(nc2 ? 32 : 64);
  k.arg_ptr(0, w.codes->ptr());
  k.arg_ptr(1, w.scale->ptr());
  k.arg_ptr(2, w.offset->ptr());
  k.arg_ptr(3, x);
  k.arg_ptr(4, part_out ? part_out : part_->ptr());
  list.launch(k, w.N / 64, w.S, 1, prof ? prof->next(fam) : nullptr);
}

void MuseEngine::record(l0::CmdList& L, Prof* prof) {
  const RowBufs b{h_->ptr(),        xq_->ptr(),     part_->ptr(),     qv_->ptr(),       g_->ptr(),
                  attn_acc_->ptr(), attn_ms_->ptr(), attn_out_->ptr(), logits_->ptr(),  sw_h_->ptr(),
                  sw_amax_->ptr(),  post_a_->ptr(), post_ssa_->ptr(), post_ssh_->ptr(), post_mh_->ptr(),
                  post_mn_->ptr()};
  record_rows(L, 1, b, prof);
}

void MuseEngine::record_rows(l0::CmdList& L, uint32_t M, const RowBufs& b, Prof* prof) {
  auto launch = [&](l0::Kernel& k, const char* fam, uint32_t gx, uint32_t gy) {
    L.launch(k, gx, gy, 1, prof ? prof->next(fam) : nullptr);
  };
  const std::string ms = std::to_string(M);
  const std::string prep_s = "muse_prep_M" + ms + "_W2048_R8192", prep_g = "muse_prep_M" + ms + "_W0";
  const std::string attn_s = "muse_attn_M" + ms + "_T34_Q32KV2_W2048_R8192",
                    attn_g = "muse_attn_M" + ms + "_T256_Q32KV2_F";
  const size_t H = d_.hidden;
  auto norm_at = [&](uint32_t l, int j) { return static_cast<char*>(layers_[l].norms->ptr()) + size_t(j) * H * 4; };
  auto tap = [&](uint32_t i) {
    if (M == 1 && taps_) L.copy(static_cast<char*>(taps_->ptr()) + size_t(i) * H * 2, b.h, H * 2);
  };

  const uint32_t pg = d_.hidden / 256;
  auto post_add = [&](uint32_t ns, const void* post_w, const void* next_w) {
    l0::Kernel& ka = kernel(prep_s, "muse_post_a");
    ka.group_size(256);
    ka.arg_ptr(0, b.part);
    ka.arg(1, ns);
    ka.arg_ptr(2, b.post_a);
    ka.arg_ptr(3, b.post_ssa);
    launch(ka, "post-add + norm", pg, M);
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
  };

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
    ap.arg(2, ly.lin[0].S);
    ap.arg_ptr(3, sl ? rope_->ptr() : ly.kv_so->ptr());
    ap.arg_ptr(4, b.qv);
    ap.arg_ptr(5, ly.k->ptr());
    ap.arg_ptr(6, ly.v->ptr());
    ap.arg_ptr(7, b.g);
    launch(ap, "attn prep", 2 * d_.q_heads + 2 * d_.kv_heads, M);
    l0::Kernel& dec = kernel(sl ? attn_s : attn_g, "muse_attn_decode");
    dec.group_size(32);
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
    launch(dec, sl ? "attn sliding" : "attn global", d_.kv_heads, sl ? kSlidingTgt : kFullTgt);
    l0::Kernel& red = kernel(sl ? attn_s : attn_g, "muse_attn_reduce_gate");
    red.group_size(128);
    red.arg_ptr(0, ctrl_->ptr());
    red.arg_ptr(1, b.attn_acc);
    red.arg_ptr(2, b.attn_ms);
    red.arg_ptr(3, b.g);
    red.arg_ptr(4, b.attn_out);
    red.arg_ptr(5, b.sw_amax);
    launch(red, "attn reduce + gate", d_.q_heads, M);
    l0::Kernel& qr_g = kernel(prep_s, "muse_quant_row");
    qr_g.group_size(256);
    qr_g.arg_ptr(0, b.attn_out);
    qr_g.arg_ptr(1, b.sw_amax);
    qr_g.arg(2, d_.q_heads);
    qr_g.arg(3, d_.q_n());
    qr_g.arg_ptr(4, b.xq);
    launch(qr_g, "gate quant", d_.q_n() / 256, M);
    gemv(L, ly.lin[1], b.xq, prof, "gemv o_proj", M, b.part);
    post_add(ly.lin[1].S, norm_at(l, 1), norm_at(l, 2));
    gemv(L, ly.lin[2], b.xq, prof, "gemv gate|up", M, b.part);
    // SwiGLU over INTER / 256 work-groups, then the activation from their amaxes (muse_swiglu_h, muse_quant_row)
    const uint32_t sg = d_.inter / 256;
    l0::Kernel& sw = kernel(prep_s, "muse_swiglu_h");
    sw.group_size(256);
    sw.arg_ptr(0, b.part);
    sw.arg(1, ly.lin[2].S);
    sw.arg_ptr(2, b.sw_h);
    sw.arg_ptr(3, b.sw_amax);
    launch(sw, "swiglu", sg, M);
    l0::Kernel& qr = kernel(prep_s, "muse_quant_row");
    qr.group_size(256);
    qr.arg_ptr(0, b.sw_h);
    qr.arg_ptr(1, b.sw_amax);
    qr.arg(2, sg);
    qr.arg(3, d_.inter);
    qr.arg_ptr(4, b.xq);
    launch(qr, "swiglu", sg, M);
    gemv(L, ly.lin[3], b.xq, prof, "gemv down", M, b.part);
    post_add(ly.lin[3].S, norm_at(l, 3), l + 1 < d_.layers ? norm_at(l + 1, 0) : final_norm_->ptr());
    tap(l + 1);
  }
  gemv(L, head_, b.xq, prof, "gemv lm_head", M, b.part);
  l0::Kernel& hd = kernel(prep_s, "muse_head");
  hd.group_size(256);
  hd.arg_ptr(0, b.part);
  hd.arg(1, head_.S);
  hd.arg_ptr(2, b.logits);
  launch(hd, "head + argmax", (d_.vocab + 255) / 256, M);
  if (M == 1) {
    l0::Kernel& a1 = kernel("muse_argmax_stage1_M1", "argmax_stage1");
    a1.group_size(256);
    a1.arg_ptr(0, b.logits);
    a1.arg_ptr(1, argmax_part_->ptr());
    launch(a1, "head + argmax", kArgmaxGroups, 1);
    l0::Kernel& a2 = kernel("muse_argmax_stage2", "argmax_stage2");
    a2.group_size(256);
    a2.arg_ptr(0, ctrl_->ptr());
    a2.arg_ptr(1, argmax_part_->ptr());
    launch(a2, "head + argmax", 1, 1);
  }
  L.close();
}

void MuseEngine::ensure_verify_scratch() {
  if (verify_bufs_) return;
  constexpr uint32_t kMaxM = 16;
  auto vb = std::make_unique<VerifyBufs>();
  vb->h = up(nullptr, size_t(kMaxM) * d_.hidden * 2);
  vb->xq = up(nullptr, size_t(kMaxM) * d_.inter * 2);
  size_t part = 0;
  for (MuseLinearId id : {MuseLinearId::QkvG, MuseLinearId::OProj, MuseLinearId::GateUp, MuseLinearId::Down,
                          MuseLinearId::LmHead})
    part = std::max(part, size_t(linear_cfg(id).S) * d_.linear(id).N);
  vb->part = up(nullptr, part * kMaxM * 4);
  vb->qv = up(nullptr, size_t(kMaxM) * d_.q_n() * 2);
  vb->g = up(nullptr, size_t(kMaxM) * d_.q_n() * 2);
  vb->attn_acc = up(nullptr, size_t(d_.q_heads) * std::max(kSlidingTgt, kFullTgt) * kMaxM * d_.head_dim * 4);
  vb->attn_ms = up(nullptr, size_t(d_.q_heads) * std::max(kSlidingTgt, kFullTgt) * kMaxM * 8);
  vb->attn_out = up(nullptr, size_t(kMaxM) * d_.q_n() * 2);
  vb->logits = up(nullptr, size_t(kMaxM) * d_.vocab * 4);
  vb->sw_h = up(nullptr, size_t(kMaxM) * d_.inter * 2);
  vb->sw_amax = up(nullptr, size_t(kMaxM) * (d_.inter / 256) * 4);
  vb->post_a = up(nullptr, size_t(kMaxM) * d_.hidden * 2);
  vb->post_ssa = up(nullptr, size_t(kMaxM) * (d_.hidden / 256) * 4);
  vb->post_ssh = up(nullptr, size_t(kMaxM) * (d_.hidden / 256) * 4);
  vb->post_mh = up(nullptr, size_t(kMaxM) * (d_.hidden / 256) * 4);
  vb->post_mn = up(nullptr, size_t(kMaxM) * (d_.hidden / 256) * 4);
  verify_bufs_ = std::move(vb);
}

void MuseEngine::verify(const std::vector<uint32_t>& ids, std::vector<float>& logits_out) {
  const uint32_t n = uint32_t(ids.size());
  if (n == 0 || n > 16) throw std::invalid_argument("muse: verify expects 1..16 ids");
  if (pos_ + n > max_len_) throw std::out_of_range("muse: verify past max_len");
  logits_out.resize(size_t(n) * d_.vocab);
  if (n == 1) {
    (void)step(ids[0], pos_);
    read_logits(logits_out);
    return;
  }
  uint32_t M = 2;
  while (M < n) M <<= 1;
  ensure_verify_scratch();
  auto it = verify_lists_.find(M);
  if (it == verify_lists_.end()) {
    l0::CmdList L = l0::CmdList::regular(ctx_);
    const RowBufs b{verify_bufs_->h->ptr(),        verify_bufs_->xq->ptr(),     verify_bufs_->part->ptr(),
                    verify_bufs_->qv->ptr(),       verify_bufs_->g->ptr(),      verify_bufs_->attn_acc->ptr(),
                    verify_bufs_->attn_ms->ptr(),  verify_bufs_->attn_out->ptr(), verify_bufs_->logits->ptr(),
                    verify_bufs_->sw_h->ptr(),     verify_bufs_->sw_amax->ptr(), verify_bufs_->post_a->ptr(),
                    verify_bufs_->post_ssa->ptr(), verify_bufs_->post_ssh->ptr(), verify_bufs_->post_mh->ptr(),
                    verify_bufs_->post_mn->ptr()};
    record_rows(L, M, b, nullptr);
    it = verify_lists_.emplace(M, std::move(L)).first;
  }
  Control c{};
  c.pos = pos_;
  c.n_active = n;
  uint32_t* tok_dst = M > 8 ? c.wide_cur : c.cur_token;
  for (uint32_t i = 0; i < n; ++i) tok_dst[i] = ids[i];
  for (uint32_t i = n; i < M; ++i) tok_dst[i] = ids[0];
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  q_.execute(it->second, &fence_);
  fence_.wait();
  imm_.copy(logits_out.data(), verify_bufs_->logits->ptr(), size_t(n) * d_.vocab * sizeof(float));
  pos_ += n;
  kv_dirty_pos_ = std::max(kv_dirty_pos_, pos_);
  c = Control{};
  c.pos = pos_;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
}

void MuseEngine::set_media(std::shared_ptr<const PromptMedia> m) {
  if (m && (!m->pos.empty() || m->shift != 0))
    throw std::invalid_argument("muse: PromptMedia must carry 1D image rows only (no M-RoPE positions)");
  media_ = std::move(m);
}

void MuseEngine::record_chunk(l0::CmdList& L, uint32_t pos, uint32_t C, Prof* prof,
                              const std::vector<MediaSlice>& media_slices) {
  auto launch = [&](l0::Kernel& k, const std::string& fam, uint32_t gx, uint32_t gy, uint32_t gz = 1) {
    L.launch(k, gx, gy, gz, prof ? prof->next(fam) : nullptr);
  };
  const std::string prep_s = "muse_prep_M4096_W2048_R8192", prep_g = "muse_prep_M4096_W0";
  const std::string prep_i8 = "muse_prep_M4096_I8";
  const uint32_t H = d_.hidden, Mp = (C + 255) / 256 * 256, Mp128 = (C + 127) / 128 * 128,
                 Mp64 = (C + 63) / 64 * 64;
  // Short chunks (C <= 320): direct on-the-fly FQ4 GEMM (zero dequant, zero pf_w_), unless l0-int8 --deterministic
  // keeps W4A8 at every chunk width so prefix-cache tail chunks match cold runs bit for bit.
  // Long chunks (C > 320): opt-in W4A8 (366.9 TIOP/s i8_i4_k32, zero dequant) or exact muse_dequant + pf_gemm_T0_B16_RG8.
  const bool direct_fq4 = (C <= 320) && !(pf_w4a8_ && deterministic_);
  const bool use_w4a8 = !direct_fq4 && pf_w4a8_;
  const std::string flash_s = use_w4a8 ? "muse_pf_attn_Q32KV2_W2048_R8192_FAST" : "muse_pf_attn_Q32KV2_W2048_R8192";
  const std::string flash_g = use_w4a8 ? "muse_pf_attn_Q32KV2_F_FAST" : "muse_pf_attn_Q32KV2_F";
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
    if (use_w4a8 && sl) {
      l0::Kernel& ap = kernel(prep_i8, "muse_attn_prep_sl");
      ap.group_size(128);
      ap.arg_ptr(0, ctrl_->ptr());
      ap.arg_ptr(1, pf_part_->ptr());
      ap.arg_ptr(2, rope_->ptr());
      ap.arg_ptr(3, pf_q_->ptr());
      ap.arg_ptr(4, ly.k->ptr());
      ap.arg_ptr(5, ly.v->ptr());
      ap.arg_ptr(6, pf_g_->ptr());
      launch(ap, "attn prep", (2 * d_.q_heads + 2 * d_.kv_heads) / 4, C);
    } else {
      l0::Kernel& ap = kernel(sl ? prep_s : prep_g, "muse_attn_prep");
      ap.group_size(128);
      ap.arg_ptr(0, ctrl_->ptr());
      ap.arg_ptr(1, pf_part_->ptr());
      ap.arg(2, one);
      ap.arg_ptr(3, sl ? rope_->ptr() : ly.kv_so->ptr());
      ap.arg_ptr(4, pf_q_->ptr());
      ap.arg_ptr(5, ly.k->ptr());
      ap.arg_ptr(6, ly.v->ptr());
      ap.arg_ptr(7, pf_g_->ptr());
      launch(ap, "attn prep", 2 * d_.q_heads + 2 * d_.kv_heads, C);
    }
    if (!sl) {
      // One-pass widen of this global layer's packed 4-bit K/V [0..pos+C) into reusable bf16 scratch (1 KiB/pos).
      const uint32_t depth = pos + C;
      l0::Kernel& wd = kernel(prep_g, "muse_kv_widen");
      wd.group_size(256);
      wd.arg_ptr(0, ly.k->ptr());
      wd.arg_ptr(1, ly.v->ptr());
      wd.arg_ptr(2, ly.kv_so->ptr());
      wd.arg_ptr(3, pf_wk_->ptr());
      wd.arg_ptr(4, pf_wv_->ptr());
      wd.arg(5, depth);
      launch(wd, "kv widen", (depth + 15) / 16, d_.kv_heads, 1);
    }
    // muse_pf_flash_attn(q, kv_k, kv_v, out, pos, C): split global layers into 2048-row sub-launches to keep L2 hot.
    const uint32_t sub_rows = sl ? C : 2048u;
    for (uint32_t r0 = 0; r0 < C; r0 += sub_rows) {
      const uint32_t rc = std::min(sub_rows, C - r0);
      l0::Kernel& fa = kernel(sl ? flash_s : flash_g, "muse_pf_flash_attn");
      fa.group_size(64);
      fa.arg_ptr(0, static_cast<char*>(pf_q_->ptr()) + size_t(r0) * d_.q_n() * 2);
      fa.arg_ptr(1, sl ? ly.k->ptr() : pf_wk_->ptr());
      fa.arg_ptr(2, sl ? ly.v->ptr() : pf_wv_->ptr());
      fa.arg_ptr(3, static_cast<char*>(pf_attn_->ptr()) + size_t(r0) * d_.q_n() * 2);
      fa.arg(4, pos + r0);
      fa.arg(5, rc);
      launch(fa, sl ? "flash sliding" : "flash global", (rc + 1) / 2, d_.kv_heads, 1);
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
  }
}

uint32_t MuseEngine::prefill(const std::vector<uint32_t>& ids, double* seconds,
                             std::map<std::string, double>* profile, uint32_t chunk_rows) {
  const uint32_t P = uint32_t(ids.size());
  const uint32_t start = pos_;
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
  if (pf_w4a8_ && !pf_xq_i8_ && (P > 320 || deterministic_)) {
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
    C = block_hook_ ? runtime::prefill_chunk_rows(c0, P - off, chunk_limit, true, kBlock, false, 0, grid_on)
                    : std::min(chunk_limit, P - off);
    imm_.copy(pf_ids_->ptr(), ids.data() + off, size_t(C) * 4);
    Control c{};
    c.pos = c0;
    c.n_active = C;
    imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
    std::vector<MediaSlice> media_slices;
    if (media_ && !media_->rows.empty()) {
      size_t total_bytes = 0;
      for (const PromptMedia::Rows& img : media_->rows) {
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
        for (const PromptMedia::Rows& img : media_->rows) {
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
    l0::CmdList L = l0::CmdList::regular(ctx_);
    std::unique_ptr<Prof> prof = profile ? std::make_unique<Prof>(ctx_, 8192) : nullptr;
    record_chunk(L, c0, C, prof.get(), media_slices);
    L.close();
    q_.execute(L, &fence_);
    fence_.wait();
    if (prof)
      for (size_t i = 0; i < prof->ev.size(); ++i) (*profile)[prof->fam[i]] += prof->ev[i].duration_us();
    pos_ = c0 + C;
    kv_dirty_pos_ = std::max(kv_dirty_pos_, pos_);
    if (block_hook_ && pos_ < end && runtime::prefill_hook_point(pos_, end, kBlock, grid_on))
      block_hook_(pos_, pos_ % kBlock == 0);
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
  hd.arg(1, head_.S);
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
  pos_ = end;
  kv_dirty_pos_ = std::max(kv_dirty_pos_, pos_);
  if (block_hook_) block_hook_(end, end % kBlock == 0);
  return c.out_token[0];
}

void MuseEngine::reset() {
  Control c{};
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  const size_t ring_bytes = size_t(kRing) * d_.kv_n() * 2;
  const uint32_t g_rows = std::min(kv_dirty_pos_, max_len_);
  for (uint32_t l = 0; l < d_.layers; ++l) {
    Layer& ly = layers_[l];
    if (d_.is_sliding(l)) {
      imm_.fill(ly.k->ptr(), 0u, ring_bytes);
      imm_.fill(ly.v->ptr(), 0u, ring_bytes);
    } else if (g_rows > 0) {
      imm_.fill(ly.k->ptr(), 0u, size_t(g_rows) * d_.kv_heads * 16 * 4);
      imm_.fill(ly.v->ptr(), 0u, size_t(g_rows) * d_.kv_heads * 16 * 4);
      imm_.fill(ly.kv_so->ptr(), 0u, size_t(g_rows) * d_.kv_heads * 8 * 4);
    }
  }
  pos_ = 0;
  kv_dirty_pos_ = 0;
}

size_t MuseEngine::state_bytes() const {
  return size_t(d_.sliding_before(d_.layers)) * kRingKeep * 2 * d_.kv_n() * 2;
}

size_t MuseEngine::kv_bytes(uint32_t positions) const {
  return size_t(d_.global_before(d_.layers)) * positions * d_.global_kv_bytes();
}

void MuseEngine::save_state(void* host) {
  auto* dst = static_cast<uint8_t*>(host);
  const size_t row_bytes = size_t(d_.kv_n()) * 2;
  const size_t layer_half = size_t(kRingKeep) * row_bytes;
  const uint32_t keep = std::min(pos_, kRingKeep);
  const uint32_t p0 = pos_ - keep;
  const size_t pad_bytes = size_t(kRingKeep - keep) * row_bytes;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (!d_.is_sliding(l)) continue;
    const Layer& ly = layers_[l];
    for (const auto* buf : {ly.k.get(), ly.v.get()}) {
      if (pad_bytes) std::memset(dst, 0, pad_bytes);
      if (keep > 0) {
        const uint32_t s0 = p0 % kRing;
        const uint32_t first = std::min(keep, kRing - s0);
        const uint32_t second = keep - first;
        const auto* src = static_cast<const uint8_t*>(buf->ptr());
        imm_.copy(dst + pad_bytes, src + size_t(s0) * row_bytes, size_t(first) * row_bytes);
        if (second > 0) imm_.copy(dst + pad_bytes + size_t(first) * row_bytes, src, size_t(second) * row_bytes);
      }
      dst += layer_half;
    }
  }
}

void MuseEngine::load_state(const void* host, uint32_t pos) {
  if (pos > max_len_) throw std::out_of_range("muse: load_state pos past max_len");
  // Restore only the 39 sliding-window rings and control position; leave global KV untouched because PrefixCache
  // skips load_kv() for positions that are already resident on the card.
  const auto* src = static_cast<const uint8_t*>(host);
  const size_t row_bytes = size_t(d_.kv_n()) * 2;
  const size_t ring_bytes = size_t(kRing) * row_bytes;
  const size_t layer_half = size_t(kRingKeep) * row_bytes;
  const uint32_t keep = std::min(pos, kRingKeep);
  const uint32_t p0 = pos - keep;
  const size_t pad_bytes = size_t(kRingKeep - keep) * row_bytes;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (!d_.is_sliding(l)) continue;
    Layer& ly = layers_[l];
    for (auto* buf : {ly.k.get(), ly.v.get()}) {
      imm_.fill(buf->ptr(), 0u, ring_bytes);
      if (keep > 0) {
        const uint32_t s0 = p0 % kRing;
        const uint32_t first = std::min(keep, kRing - s0);
        const uint32_t second = keep - first;
        auto* dst = static_cast<uint8_t*>(buf->ptr());
        imm_.copy(dst + size_t(s0) * row_bytes, src + pad_bytes, size_t(first) * row_bytes);
        if (second > 0) imm_.copy(dst, src + pad_bytes + size_t(first) * row_bytes, size_t(second) * row_bytes);
      }
      src += layer_half;
    }
  }
  Control c{};
  c.pos = pos;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  pos_ = pos;
  kv_dirty_pos_ = std::max(kv_dirty_pos_, pos);
}

void MuseEngine::save_kv(uint32_t begin, uint32_t end, void* host) {
  if (begin > end || end > max_len_) throw std::out_of_range("muse: save_kv range out of bounds");
  const uint32_t count = end - begin;
  if (count == 0) return;
  auto* dst = static_cast<uint8_t*>(host);
  const size_t k_row = size_t(d_.kv_heads) * 16 * 4;
  const size_t so_row = size_t(d_.kv_heads) * 8 * 4;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (d_.is_sliding(l)) continue;
    const Layer& ly = layers_[l];
    imm_.copy(dst, static_cast<const uint8_t*>(ly.k->ptr()) + size_t(begin) * k_row, size_t(count) * k_row);
    dst += size_t(count) * k_row;
    imm_.copy(dst, static_cast<const uint8_t*>(ly.v->ptr()) + size_t(begin) * k_row, size_t(count) * k_row);
    dst += size_t(count) * k_row;
    imm_.copy(dst, static_cast<const uint8_t*>(ly.kv_so->ptr()) + size_t(begin) * so_row, size_t(count) * so_row);
    dst += size_t(count) * so_row;
  }
}

void MuseEngine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  if (begin > end || end > max_len_) throw std::out_of_range("muse: load_kv range out of bounds");
  const uint32_t count = end - begin;
  if (count == 0) return;
  const auto* src = static_cast<const uint8_t*>(host);
  const size_t k_row = size_t(d_.kv_heads) * 16 * 4;
  const size_t so_row = size_t(d_.kv_heads) * 8 * 4;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (d_.is_sliding(l)) continue;
    Layer& ly = layers_[l];
    imm_.copy(static_cast<uint8_t*>(ly.k->ptr()) + size_t(begin) * k_row, src, size_t(count) * k_row);
    src += size_t(count) * k_row;
    imm_.copy(static_cast<uint8_t*>(ly.v->ptr()) + size_t(begin) * k_row, src, size_t(count) * k_row);
    src += size_t(count) * k_row;
    imm_.copy(static_cast<uint8_t*>(ly.kv_so->ptr()) + size_t(begin) * so_row, src, size_t(count) * so_row);
    src += size_t(count) * so_row;
  }
  kv_dirty_pos_ = std::max(kv_dirty_pos_, end);
}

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
  const size_t kb = kv_bytes(pos_);
  out.resize(sizeof(Control) + sb + kb);
  imm_.copy(out.data(), ctrl_->ptr(), sizeof(Control));
  save_state(out.data() + sizeof(Control));
  save_kv(0, pos_, out.data() + sizeof(Control) + sb);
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
}

uint32_t MuseEngine::step(uint32_t id, uint32_t pos) {
  if (pos >= max_len_) throw std::out_of_range("muse: position " + std::to_string(pos) + " past max_len");
  Control c{};
  c.pos = pos;
  c.n_active = 1;
  c.cur_token[0] = id;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  q_.execute(list_, &fence_);
  fence_.wait();
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  pos_ = pos + 1;
  kv_dirty_pos_ = std::max(kv_dirty_pos_, pos_);
  return c.out_token[0];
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
  pos_ = c.pos;
  kv_dirty_pos_ = std::max(kv_dirty_pos_, pos_);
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
