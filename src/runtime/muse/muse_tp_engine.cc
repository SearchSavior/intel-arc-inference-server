#include "runtime/muse/muse_tp_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include "common/json.h"
#include "loader/muse15_layout.h"
#include "loader/muse15_repack.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "runtime/control.h"
#include "runtime/prefill_chunks.h"
#include "runtime/tp_protocol.h"

namespace runtime::muse {
namespace {

using model::MuseLinearId;

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("muse tp: cannot read " + path);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

uint32_t merge_argmax_pair(uint32_t id0, uint32_t bits0, uint32_t id1, uint32_t bits1) {
  float v0, v1;
  std::memcpy(&v0, &bits0, 4);
  std::memcpy(&v1, &bits1, 4);
  if (std::isnan(v0)) return id1;
  if (std::isnan(v1)) return id0;
  return (v0 > v1 || (v0 == v1 && id0 < id1)) ? id0 : id1;
}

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

void par_memcpy(void* dst, const void* src, size_t bytes) {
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
}

}  // namespace

MuseTpEngine::MuseTpEngine(l0::Context& card0, l0::Context& card1, const std::string& snapshot, uint32_t max_len,
                           bool taps, bool pf_w4a8, bool deterministic, uint32_t max_num_seqs, uint32_t timeout_ms,
                           uint32_t prefill_timeout_ms)
    : timeout_ns_(uint64_t(timeout_ms) * 1000000ull),
      prefill_timeout_ns_(uint64_t(prefill_timeout_ms) * 1000000ull) {
  if (card1.handle() != card0.handle())
    throw std::invalid_argument("muse tp: card 1 is not a view of card 0's Level Zero context");
  if (!card0.can_access_peer(card1) || !card1.can_access_peer(card0))
    throw std::runtime_error("--parallel tp: the cards cannot write each other's memory (zeDeviceCanAccessPeer is "
                             "false), and every all-reduce does. Peer access needs the P2P-capable kernel and both "
                             "cards under one root complex (docs/01-hardware.md)");
  const auto load_t0 = std::chrono::steady_clock::now();
  const std::string dir = snapshot.ends_with("/") ? snapshot : snapshot + "/";
  const model::Muse15Desc d = model::muse15_desc(common::json::parse(slurp(dir + "config.json")));
  if (std::filesystem::exists(dir + "qat_quantization_spec.json"))
    model::check_muse15_qat_spec(d, common::json::parse(slurp(dir + "qat_quantization_spec.json")));

  const std::function<bool(const std::string&)> vision = [this](const std::string& n) {
    if (loader::muse_is_vision_name(n)) {
      ++vision_skipped_;
      return true;
    }
    return false;
  };
  const loader::SafetensorsSet set(dir, vision);
  loader::MuseCheckpoint ck(d, set);
  ck.check_names();
  loader::LayerReadAhead ahead(set, "model.language_model.", d.layers);

  const std::array<l0::Context*, 2> ctxs{&card0, &card1};
  for (uint32_t r = 0; r < 2; ++r) {
    cards_[r].reset(new MuseEngine(*ctxs[r], d, max_len, taps, pf_w4a8, deterministic, max_num_seqs,
                                   MuseEngine::Tp{r, 2}));
    cards_[r]->vision_skipped_ = vision_skipped_;
  }

  const size_t kSlotBytes = std::max<size_t>(size_t(140) << 20, loader::muse_layer_tp_bytes(d, 2) + 4096);
  std::array<std::unique_ptr<StagedDma>, 2> dma{std::make_unique<StagedDma>(card0, kSlotBytes),
                                                std::make_unique<StagedDma>(card1, kSlotBytes)};

  // Queue tail read (lm_head + embed_tokens + final norm) beside the final layer's repack/DMA.
  std::vector<const loader::TensorInfo*> tail_ts;
  for (const char* base : {"lm_head", "model.language_model.embed_tokens"})
    for (const char* sfx : {".weight_packed", ".weight_scale", ".weight_offset"})
      tail_ts.push_back(&set.tensors().at(std::string(base) + sfx));
  tail_ts.push_back(&set.tensors().at("model.language_model.norm.weight"));
  const std::vector<loader::FileRange> tail_r = set.ranges(tail_ts);
  std::future<size_t> tail_fut;

  double repack_s = 0.0, tail_disk_s = 0.0;
  for (uint32_t l = 0; l < d.layers; ++l) {
    ahead.before(l);
    if (l + 1 == d.layers)
      tail_fut =
          std::async(std::launch::async, [&] { return set.read_mapped(tail_r, loader::LayerReadAhead::kReaders); });
    for (uint32_t r = 0; r < 2; ++r) {
      const unsigned slot = dma[r]->acquire();
      uint8_t* base = dma[r]->bufs[slot].as<uint8_t>();
      size_t off = 0;
      auto bump = [&](size_t bytes) {
        off = (off + 63) & ~size_t(63);
        const size_t at = off;
        off += bytes;
        return at;
      };
      MuseEngine::Layer& L = cards_[r]->layers_[l];
      std::vector<CopyOp> ops;
      ops.reserve(13);
      uint32_t* c_ptrs[4];
      uint16_t *s_ptrs[4], *o_ptrs[4];
      for (size_t i = 0; i < 4; ++i) {
        MuseEngine::Linear& dl = L.lin[i];
        const size_t cb = size_t(dl.K / 8) * dl.N * 4, sb = size_t(dl.K / 256) * dl.N * 2;
        const size_t co = bump(cb), so = bump(sb), oo = bump(sb);
        c_ptrs[i] = reinterpret_cast<uint32_t*>(base + co);
        s_ptrs[i] = reinterpret_cast<uint16_t*>(base + so);
        o_ptrs[i] = reinterpret_cast<uint16_t*>(base + oo);
        ops.push_back({dl.codes->ptr(), co, cb});
        ops.push_back({dl.scale->ptr(), so, sb});
        ops.push_back({dl.offset->ptr(), oo, sb});
      }
      const size_t nb = size_t(4) * d.hidden * 4, no = bump(nb);
      ops.push_back({L.norms->ptr(), no, nb});
      const auto r0 = std::chrono::steady_clock::now();
      ck.repack_layer_tp_into(l, r, 2, c_ptrs, s_ptrs, o_ptrs, reinterpret_cast<float*>(base + no));
      repack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
      dma[r]->submit(slot, std::move(ops));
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

  // lm_head: stripe each vocab half directly into its card's pinned staging slots.
  {
    const common::Fq4Packed hp = ck.lm_head_packed();
    const uint32_t R = hp.K / 8, G = hp.K / 256, vh = hp.N / 2;
    const size_t row_bytes = size_t(vh) * 4, sb = size_t(G) * vh * 2;
    const uint32_t max_rows = std::max(32u, uint32_t(kSlotBytes / row_bytes) & ~31u);
    for (uint32_t r0 = 0; r0 < R; r0 += max_rows) {
      const uint32_t r1 = std::min(R, r0 + max_rows);
      const size_t cb = size_t(r1 - r0) * row_bytes;
      for (uint32_t r = 0; r < 2; ++r) {
        const unsigned slot = dma[r]->acquire();
        uint8_t* base = dma[r]->bufs[slot].as<uint8_t>();
        const auto tr0 = std::chrono::steady_clock::now();
        loader::muse_repack_slice_into(hp, r * vh, vh, vh, 0, r0, r1, 0, 0, reinterpret_cast<uint32_t*>(base), nullptr,
                                       nullptr);
        repack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
        dma[r]->submit(slot, {{static_cast<uint8_t*>(cards_[r]->head_.codes->ptr()) + size_t(r0) * row_bytes, 0, cb}});
      }
    }
    const size_t oo = (sb + 63) & ~size_t(63);
    for (uint32_t r = 0; r < 2; ++r) {
      const unsigned slot = dma[r]->acquire();
      uint8_t* base = dma[r]->bufs[slot].as<uint8_t>();
      const auto tr0 = std::chrono::steady_clock::now();
      loader::muse_repack_slice_into(hp, r * vh, vh, vh, 0, 0, 0, 0, G, nullptr, reinterpret_cast<uint16_t*>(base),
                                     reinterpret_cast<uint16_t*>(base + oo));
      repack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
      dma[r]->submit(slot, {{cards_[r]->head_.scale->ptr(), 0, sb}, {cards_[r]->head_.offset->ptr(), oo, sb}});
    }
  }

  // Replicated embed_tokens + final_norm streamed to both cards from one mmap read.
  {
    const loader::MuseEmbedSrc e = ck.embed();
    const size_t ecb = size_t(d.vocab) * d.hidden / 2, esb = size_t(d.vocab) * (d.hidden / 256) * 2;
    for (size_t off = 0; off < ecb; off += kSlotBytes) {
      const size_t n = std::min(kSlotBytes, ecb - off);
      for (uint32_t r = 0; r < 2; ++r) {
        const unsigned slot = dma[r]->acquire();
        par_memcpy(dma[r]->bufs[slot].ptr(), e.codes + off, n);
        dma[r]->submit(slot, {{static_cast<uint8_t*>(cards_[r]->emb_codes_->ptr()) + off, 0, n}});
      }
    }
    const std::vector<float> fn = ck.final_norm();
    const size_t fnb = fn.size() * 4;
    const size_t o1 = (esb + 63) & ~size_t(63), o2 = (o1 + esb + 63) & ~size_t(63);
    for (uint32_t r = 0; r < 2; ++r) {
      const unsigned slot = dma[r]->acquire();
      uint8_t* base = dma[r]->bufs[slot].as<uint8_t>();
      std::memcpy(base, e.scale, esb);
      std::memcpy(base + o1, e.offset, esb);
      std::memcpy(base + o2, fn.data(), fnb);
      dma[r]->submit(slot, {{cards_[r]->emb_scale_->ptr(), 0, esb},
                            {cards_[r]->emb_offset_->ptr(), o1, esb},
                            {cards_[r]->final_norm_->ptr(), o2, fnb}});
    }
  }
  set.release_mapped(tail_r);

  // Replicated RoPE table computed once on host and uploaded to both cards.
  {
    const std::vector<float> rope = loader::muse_rope_table(d, max_len);
    const size_t rb = rope.size() * 4;
    for (size_t off = 0; off < rb; off += kSlotBytes) {
      const size_t n = std::min(kSlotBytes, rb - off);
      for (uint32_t r = 0; r < 2; ++r) {
        const unsigned slot = dma[r]->acquire();
        std::memcpy(dma[r]->bufs[slot].ptr(), reinterpret_cast<const uint8_t*>(rope.data()) + off, n);
        dma[r]->submit(slot, {{static_cast<uint8_t*>(cards_[r]->rope_->ptr()) + off, 0, n}});
      }
    }
  }

  std::string left;
  if (ck.unconsumed(&left) != 0) throw std::runtime_error("load_muse15: tensors nothing read: " + left);
  const size_t want_w = loader::muse_weight_tp_bytes(d, 2) - size_t(d.layers) * loader::muse_norm_bytes(d) -
                        loader::muse_embed_bytes(d) - loader::muse_final_norm_bytes(d);
  for (uint32_t r = 0; r < 2; ++r) {
    if (cards_[r]->weight_bytes_ != want_w)
      throw std::runtime_error("load_muse15 tp: card " + std::to_string(r) + " weight_bytes " +
                               std::to_string(cards_[r]->weight_bytes_) + " != expected " + std::to_string(want_w));
  }

  const auto rec0 = std::chrono::steady_clock::now();
  for (uint32_t r = 0; r < 2; ++r)
    cards_[r]->finish_tp_init(cards_[1 - r]->tp_landing_->ptr(), tp::kDefaultSpinLimit);
  const double rec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - rec0).count();
  const auto fin0 = std::chrono::steady_clock::now();
  for (uint32_t r = 0; r < 2; ++r) dma[r]->finish();
  const double fin_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fin0).count();

  lost_.assign(slots(), false);
  load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
  {
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "%s  tail disk   lm_head + embed %.2f s waited\n"
                  "  repack      %.2f s (TP=2 direct into dual pinned host staging)\n"
                  "  upload DMA  card0 %.2f s / card1 %.2f s busy, %.2f s tail drain; record %.2f s\n"
                  "  W cross-check %.3f GB/card read/token (%.3f GB/card total text weights); vision skipped %zu tensors\n",
                  ahead.line().c_str(), tail_disk_s, repack_s, dma[0]->busy, dma[1]->busy, fin_s, rec_s,
                  double(cards_[0]->weight_bytes_) / 1e9, double(loader::muse_weight_tp_bytes(d, 2)) / 1e9,
                  vision_skipped_);
    load_profile_ = buf;
  }
}

MuseTpEngine::~MuseTpEngine() {
  for (auto& e : cards_)
    if (e) e->q_.synchronize();
  for (auto& l : compute_)
    if (l) l->host_synchronize();
  for (auto& l : copy_)
    if (l) l->host_synchronize();
  for (auto& l : kv_copy_)
    if (l) l->host_synchronize();
}

void MuseTpEngine::fail(const std::string& what) {
  broken_ = true;
  if (slots() == 1)
    throw std::runtime_error("muse tp: " + what + ". The session's state is not valid; reset first.");
  lost_.assign(slots(), true);
  throw std::runtime_error("muse tp: " + what + ". No request's state is valid; reset every request.");
}

void MuseTpEngine::check_crossings(const char* what) {
  for (uint32_t r = 0; r < 2; ++r) {
    const auto* w = cards_[r]->tp_state_host_->as<uint32_t>();
    if (w[tp::kStatus] == tp::kOk) continue;
    fail(std::string(what) + ": card " + std::to_string(r) + "'s all-reduce " +
         (w[tp::kStatus] == tp::kTimeout ? "waited out its bound" : "read a chunk without its data") + " (chunk " +
         std::to_string(w[tp::kChunk]) + ", " + std::to_string(w[tp::kFailed]) + " chunks failed)");
  }
}

void MuseTpEngine::run_lists(std::array<l0::CmdList*, 2> lists, const char* what, bool do_check) {
  if (broken_) throw std::runtime_error("muse tp: an all-reduce failed earlier in this session; reset first");
  const int drop = std::exchange(drop_, -1);
  auto submit = [&](uint32_t r) {
    if (int(r) != drop) cards_[r]->q_.execute(*lists[r], &cards_[r]->fence_);
  };
  side_.start([&] { submit(1); });
  try {
    submit(0);
  } catch (...) {
    side_.join();
    throw;
  }
  side_.join();
  for (uint32_t r = 0; r < 2; ++r) {
    if (int(r) != drop && !cards_[r]->fence_.wait_for(timeout_ns_))
      fail(std::string(what) + " on card " + std::to_string(r) + " did not finish within " +
           std::to_string(timeout_ns_ / 1000000ull) + " ms");
  }
  if (do_check) check_crossings(what);
}

void MuseTpEngine::select_slot(uint32_t slot) {
  for (auto& e : cards_) e->select_slot(slot);
}

void MuseTpEngine::set_media(std::shared_ptr<const PromptMedia> m) {
  for (auto& e : cards_) e->set_media(m);
}

void MuseTpEngine::set_deterministic(bool on) {
  for (auto& e : cards_) e->set_deterministic(on);
}

void MuseTpEngine::reset() {
  for (auto& e : cards_) e->reset();
  if (slots() > 1 && broken_) {
    lost_[active_slot()] = false;
    if (std::find(lost_.begin(), lost_.end(), true) != lost_.end()) return;
  }
  if (slots() == 1 || broken_) {
    for (auto& e : cards_) e->reset_tp_crossings();
  }
  broken_ = false;
}

uint32_t MuseTpEngine::step(uint32_t id, uint32_t pos) {
  if (pos >= max_len()) throw std::out_of_range("muse tp: position " + std::to_string(pos) + " past max_len");
  Control c{};
  c.pos = pos;
  c.n_active = 1;
  c.cur_token[0] = id;
  if (slots() > 1) {
    c.deep_cur[0] = pos;
    c.deep_cur[16] = active_slot();
    c.deep_cur[32] = max_len();
  }
  for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
  run_lists({cards_[0]->tap_list_ ? cards_[0]->tap_list_.get() : &cards_[0]->list_,
             cards_[1]->tap_list_ ? cards_[1]->tap_list_.get() : &cards_[1]->list_},
            "a decode step");
  const auto* out0 = cards_[0]->ctrl_out_host_->as<Control>();
  const auto* out1 = cards_[1]->ctrl_out_host_->as<Control>();
  const uint32_t winner =
      merge_argmax_pair(out0->out_token[0], out0->out_value[0], out1->out_token[0], out1->out_value[0]);
  for (uint32_t r = 0; r < 2; ++r) {
    cards_[r]->cur().head_id = winner;
    cards_[r]->cur().pos = pos + 1;
    cards_[r]->cur().kv_dirty_pos = std::max(cards_[r]->cur().kv_dirty_pos, pos + 1);
  }
  if (has_drafter()) {
    std::array<l0::CmdList*, 2> proj{&cards_[0]->drafter_->prepare_project_commit(pos, 1, 0),
                                     &cards_[1]->drafter_->prepare_project_commit(pos, 1, 0)};
    run_lists(proj, "dflash project_commit", /*check_crossings=*/false);
  }
  return winner;
}

std::vector<uint32_t> MuseTpEngine::generate(uint32_t n, double* seconds) {
  uint32_t pos = position();
  if (pos + n > max_len()) throw std::out_of_range("muse tp: generating past max_len");
  uint32_t cur_tok = head_id();
  std::vector<uint32_t> out;
  out.reserve(n);
  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    Control c{};
    c.pos = pos;
    c.n_active = 1;
    c.cur_token[0] = cur_tok;
    if (slots() > 1) {
      c.deep_cur[0] = pos;
      c.deep_cur[16] = active_slot();
      c.deep_cur[32] = max_len();
    }
    for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
    run_lists({&cards_[0]->list_, &cards_[1]->list_}, "a generate step");
    const auto* out0 = cards_[0]->ctrl_out_host_->as<Control>();
    const auto* out1 = cards_[1]->ctrl_out_host_->as<Control>();
    cur_tok = merge_argmax_pair(out0->out_token[0], out0->out_value[0], out1->out_token[0], out1->out_value[0]);
    out.push_back(cur_tok);
    ++pos;
  }
  for (auto& e : cards_) {
    e->cur().pos = pos;
    e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, pos);
    if (!out.empty()) e->cur().head_id = out.back();
  }
  if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

void MuseTpEngine::profile_step(std::map<std::string, double>& profile) {
  Control c{};
  c.pos = position();
  c.n_active = 1;
  c.cur_token[0] = head_id();
  if (slots() > 1) {
    c.deep_cur[0] = c.pos;
    c.deep_cur[16] = active_slot();
    c.deep_cur[32] = max_len();
  }
  for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
  l0::CmdList L0 = l0::CmdList::regular(cards_[0]->ctx_);
  l0::CmdList L1 = l0::CmdList::regular(cards_[1]->ctx_);
  MuseEngine::Prof prof0(cards_[0]->ctx_);
  cards_[0]->record(L0, &prof0);
  cards_[1]->record(L1, nullptr);
  run_lists({&L0, &L1}, "a profiled decode step");
  for (size_t i = 0; i < prof0.ev.size(); ++i) profile[prof0.fam[i]] += prof0.ev[i].duration_us();
}

void MuseTpEngine::read_verify_logits_merged(uint32_t rows, std::vector<float>& dst) {
  const uint32_t V = desc().vocab, vh = V / 2;
  dst.resize(size_t(rows) * V);
  std::vector<float> h0(size_t(rows) * vh), h1(size_t(rows) * vh);
  cards_[0]->imm_.copy(h0.data(), cards_[0]->verify_bufs_->logits->ptr(), h0.size() * sizeof(float));
  cards_[1]->imm_.copy(h1.data(), cards_[1]->verify_bufs_->logits->ptr(), h1.size() * sizeof(float));
  for (uint32_t r = 0; r < rows; ++r) {
    std::memcpy(dst.data() + size_t(r) * V, h0.data() + size_t(r) * vh, size_t(vh) * sizeof(float));
    std::memcpy(dst.data() + size_t(r) * V + vh, h1.data() + size_t(r) * vh, size_t(vh) * sizeof(float));
  }
}

void MuseTpEngine::verify(const std::vector<uint32_t>& ids, std::vector<float>& logits_out) {
  verify_spec(ids, logits_out);
  commit_spec(uint32_t(ids.size()));
}

void MuseTpEngine::verify_spec(const std::vector<uint32_t>& ids, std::vector<float>& logits_out) {
  const uint32_t n = uint32_t(ids.size());
  if (n == 0 || n > 16) throw std::invalid_argument("muse tp: verify expects 1..16 ids");
  if (position() + n > max_len()) throw std::out_of_range("muse tp: verify past max_len");
  for (auto& e : cards_) e->cur().spec_verified_n = n;
  if (n == 1) {
    Control c{};
    c.pos = position();
    c.n_active = 1;
    c.cur_token[0] = ids[0];
    if (slots() > 1) {
      c.deep_cur[0] = position();
      c.deep_cur[16] = active_slot();
      c.deep_cur[32] = max_len();
    }
    for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
    run_lists({cards_[0]->tap_list_ ? cards_[0]->tap_list_.get() : &cards_[0]->list_,
               cards_[1]->tap_list_ ? cards_[1]->tap_list_.get() : &cards_[1]->list_},
              "a verify step");
    logits_out.resize(desc().vocab);
    read_logits(logits_out);
    for (auto& e : cards_) e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, position() + 1);
    return;
  }
  uint32_t M = 2;
  while (M < n) M <<= 1;
  const uint32_t rg = deterministic() ? 0u : MuseEngine::shared_rg_for(M);
  std::array<l0::CmdList*, 2> lists{&cards_[0]->ensure_verify_list(M, rg > 1u),
                                    &cards_[1]->ensure_verify_list(M, rg > 1u)};
  Control c{};
  c.pos = position();
  c.n_active = n;
  uint32_t* tok_dst = M > 8 ? c.wide_cur : c.cur_token;
  for (uint32_t i = 0; i < n; ++i) tok_dst[i] = ids[i];
  for (uint32_t i = n; i < M; ++i) tok_dst[i] = ids[0];
  if (slots() > 1) {
    for (uint32_t i = 0; i < n; ++i) {
      c.deep_cur[i] = position() + i;
      c.deep_cur[16 + i] = active_slot();
    }
    for (uint32_t i = n; i < M; ++i) {
      c.deep_cur[i] = position();
      c.deep_cur[16 + i] = active_slot();
    }
    c.deep_cur[32] = max_len();
  }
  c.deep_cur[33] = rg;
  for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
  run_lists(lists, "a verify step");
  read_verify_logits_merged(n, logits_out);
  for (auto& e : cards_) e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, position() + n);
}

std::vector<uint32_t> MuseTpEngine::verify_spec_greedy(const std::vector<uint32_t>& ids) {
  const uint32_t n = uint32_t(ids.size());
  if (n == 0 || n > 16) throw std::invalid_argument("muse tp: verify expects 1..16 ids");
  if (position() + n > max_len()) throw std::out_of_range("muse tp: verify past max_len");
  for (auto& e : cards_) e->cur().spec_verified_n = n;
  if (n == 1) {
    Control c{};
    c.pos = position();
    c.n_active = 1;
    c.cur_token[0] = ids[0];
    if (slots() > 1) {
      c.deep_cur[0] = position();
      c.deep_cur[16] = active_slot();
      c.deep_cur[32] = max_len();
    }
    for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
    run_lists({cards_[0]->tap_list_ ? cards_[0]->tap_list_.get() : &cards_[0]->list_,
               cards_[1]->tap_list_ ? cards_[1]->tap_list_.get() : &cards_[1]->list_},
              "a verify step");
    const auto* out0 = cards_[0]->ctrl_out_host_->as<Control>();
    const auto* out1 = cards_[1]->ctrl_out_host_->as<Control>();
    for (uint32_t r = 0; r < 2; ++r)
      cards_[r]->cur().kv_dirty_pos = std::max(cards_[r]->cur().kv_dirty_pos, position() + 1);
    return {merge_argmax_pair(out0->out_token[0], out0->out_value[0], out1->out_token[0], out1->out_value[0])};
  }
  uint32_t M = 2;
  while (M < n) M <<= 1;
  const uint32_t rg = deterministic() ? 0u : MuseEngine::shared_rg_for(M);
  std::array<l0::CmdList*, 2> lists{&cards_[0]->ensure_verify_list(M, rg > 1u),
                                    &cards_[1]->ensure_verify_list(M, rg > 1u)};
  Control c{};
  c.pos = position();
  c.n_active = n;
  uint32_t* tok_dst = M > 8 ? c.wide_cur : c.cur_token;
  for (uint32_t i = 0; i < n; ++i) tok_dst[i] = ids[i];
  for (uint32_t i = n; i < M; ++i) tok_dst[i] = ids[0];
  if (slots() > 1) {
    for (uint32_t i = 0; i < n; ++i) {
      c.deep_cur[i] = position() + i;
      c.deep_cur[16 + i] = active_slot();
    }
    for (uint32_t i = n; i < M; ++i) {
      c.deep_cur[i] = position();
      c.deep_cur[16 + i] = active_slot();
    }
    c.deep_cur[32] = max_len();
  }
  c.deep_cur[33] = rg;
  for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
  run_lists(lists, "a verify step");
  const auto* out0 = cards_[0]->ctrl_out_host_->as<Control>();
  const auto* out1 = cards_[1]->ctrl_out_host_->as<Control>();
  for (uint32_t r = 0; r < 2; ++r)
    cards_[r]->cur().kv_dirty_pos = std::max(cards_[r]->cur().kv_dirty_pos, position() + n);
  const uint32_t* ids0 = M > 8 ? out0->wide_out : out0->out_token;
  const uint32_t* vals0 = M > 8 ? out0->deep_out : out0->out_value;
  const uint32_t* ids1 = M > 8 ? out1->wide_out : out1->out_token;
  const uint32_t* vals1 = M > 8 ? out1->deep_out : out1->out_value;
  std::vector<uint32_t> merged(n);
  for (uint32_t i = 0; i < n; ++i) merged[i] = merge_argmax_pair(ids0[i], vals0[i], ids1[i], vals1[i]);
  return merged;
}

void MuseTpEngine::commit_spec(uint32_t keep_n) {
  if (keep_n == 0 || keep_n > lead().cur().spec_verified_n)
    throw std::invalid_argument("muse tp: commit_spec keep_n out of range");
  const uint32_t pos = position();
  if (has_drafter()) {
    std::array<l0::CmdList*, 2> proj{&cards_[0]->drafter_->prepare_project_commit(pos, keep_n, 0),
                                     &cards_[1]->drafter_->prepare_project_commit(pos, keep_n, 0)};
    run_lists(proj, "dflash project_commit", /*check_crossings=*/false);
  }
  for (auto& e : cards_) {
    e->cur().pos = pos + keep_n;
    e->cur().spec_verified_n = 0;
  }
}

std::vector<uint32_t> MuseTpEngine::verify_rows(const std::vector<RowRun>& runs, std::vector<float>* logits_out) {
  uint32_t total = 0;
  for (const RowRun& r : runs) {
    if (r.slot >= slots()) throw std::out_of_range("muse tp: verify_rows slot out of range");
    if (r.ids.empty()) throw std::invalid_argument("muse tp: verify_rows empty run");
    if (position_of(r.slot) + uint32_t(r.ids.size()) > max_len())
      throw std::out_of_range("muse tp: verify_rows past max_len");
    total += uint32_t(r.ids.size());
  }
  if (total == 0 || total > 16) throw std::invalid_argument("muse tp: verify_rows expects 1..16 total rows");
  uint32_t M = 2;
  while (M < total) M <<= 1;
  Control c{};
  c.n_active = total;
  uint32_t* tok_dst = M > 8 ? c.wide_cur : c.cur_token;
  uint32_t row = 0;
  for (const RowRun& r : runs) {
    const uint32_t p = position_of(r.slot);
    for (uint32_t j = 0; j < uint32_t(r.ids.size()); ++j, ++row) {
      tok_dst[row] = r.ids[j];
      c.deep_cur[row] = p + j;
      c.deep_cur[16 + row] = r.slot;
    }
    for (auto& e : cards_) {
      auto& st = e->slots_[r.slot];
      st.kv_dirty_pos = std::max(st.kv_dirty_pos, st.pos + uint32_t(r.ids.size()));
      st.spec_verified_n = uint32_t(r.ids.size());
    }
  }
  for (uint32_t i = total; i < M; ++i) {
    tok_dst[i] = tok_dst[0];
    c.deep_cur[i] = c.deep_cur[0];
    c.deep_cur[16 + i] = c.deep_cur[16];
  }
  c.deep_cur[32] = max_len();
  const uint32_t cand_rg = deterministic() ? 0u : MuseEngine::shared_rg_for(M);
  bool can_share = cand_rg > 1u;
  for (uint32_t g0 = 0; can_share && g0 < total; g0 += cand_rg) {
    const uint32_t gend = std::min(g0 + cand_rg, total);
    for (uint32_t r = g0 + 1; r < gend; ++r)
      if (c.deep_cur[16 + r] != c.deep_cur[16 + g0]) can_share = false;
  }
  c.deep_cur[33] = can_share ? cand_rg : 0u;
  std::array<l0::CmdList*, 2> lists{&cards_[0]->ensure_verify_list(M, can_share),
                                    &cards_[1]->ensure_verify_list(M, can_share)};
  for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
  run_lists(lists, "a batched verify step");
  const auto* out0 = cards_[0]->ctrl_out_host_->as<Control>();
  const auto* out1 = cards_[1]->ctrl_out_host_->as<Control>();
  if (logits_out) read_verify_logits_merged(total, *logits_out);
  const uint32_t* ids0 = M > 8 ? out0->wide_out : out0->out_token;
  const uint32_t* vals0 = M > 8 ? out0->deep_out : out0->out_value;
  const uint32_t* ids1 = M > 8 ? out1->wide_out : out1->out_token;
  const uint32_t* vals1 = M > 8 ? out1->deep_out : out1->out_value;
  std::vector<uint32_t> merged(total);
  for (uint32_t i = 0; i < total; ++i) merged[i] = merge_argmax_pair(ids0[i], vals0[i], ids1[i], vals1[i]);
  return merged;
}

void MuseTpEngine::commit_slot(uint32_t slot, uint32_t keep_n, uint32_t row_off) {
  if (slot >= slots()) throw std::out_of_range("muse tp: commit_slot slot out of range");
  if (keep_n == 0 || (lead().slots_[slot].spec_verified_n > 0 && keep_n > lead().slots_[slot].spec_verified_n))
    throw std::invalid_argument("muse tp: commit_slot keep_n out of range");
  if (has_drafter()) {
    const uint32_t keep_slot = active_slot();
    const uint32_t p = position_of(slot);
    for (auto& e : cards_) e->drafter_->select_slot(slot);
    std::array<l0::CmdList*, 2> proj{&cards_[0]->drafter_->prepare_project_commit(p, keep_n, row_off),
                                     &cards_[1]->drafter_->prepare_project_commit(p, keep_n, row_off)};
    run_lists(proj, "dflash project_commit", /*check_crossings=*/false);
    for (auto& e : cards_) e->drafter_->select_slot(keep_slot);
  }
  for (auto& e : cards_) {
    e->slots_[slot].pos += keep_n;
    e->slots_[slot].spec_verified_n = 0;
  }
}

void MuseTpEngine::attach_drafter(const std::string& draft_snapshot) {
  // Attach TP-sharded 5-layer DFlash 2 drafters on both cards in parallel, then wire peer mailbox pointers.
  std::exception_ptr e1;
  side_.start([&] {
    try {
      cards_[1]->attach_drafter(draft_snapshot);
    } catch (...) {
      e1 = std::current_exception();
    }
  });
  try {
    cards_[0]->attach_drafter(draft_snapshot);
  } catch (...) {
    side_.join();
    throw;
  }
  side_.join();
  if (e1) std::rethrow_exception(e1);
  cards_[0]->drafter_->finish_tp_init(cards_[1]->drafter_->tp_landing_ptr(), nullptr, tp::kDefaultSpinLimit);
  cards_[1]->drafter_->finish_tp_init(cards_[0]->drafter_->tp_landing_ptr(), cards_[0]->drafter_->topk_box_ptr(),
                                      tp::kDefaultSpinLimit);
}

const dflash::DFlashDraftOut& MuseTpEngine::propose(uint32_t anchor, uint32_t k, float temperature, uint64_t seed) {
  if (!has_drafter()) throw std::runtime_error("muse tp: propose called without attached drafter");
  const uint32_t pos = position();
  std::array<l0::CmdList*, 2> lists{&cards_[0]->drafter_->prepare_draft(anchor, pos, k, temperature, seed),
                                    &cards_[1]->drafter_->prepare_draft(anchor, pos, k, temperature, seed)};
  run_lists(lists, "a dflash draft pass", /*check_crossings=*/true);
  return cards_[0]->drafter_->draft_out();
}

void MuseTpEngine::project_prefill_both(uint32_t pos0, uint32_t n, uint32_t lane) {
  std::exception_ptr e1;
  side_.start([&] {
    try {
      cards_[1]->drafter_->project_prefill(pos0, n, lane);
    } catch (...) {
      e1 = std::current_exception();
    }
  });
  try {
    cards_[0]->drafter_->project_prefill(pos0, n, lane);
  } catch (...) {
    side_.join();
    throw;
  }
  side_.join();
  if (e1) std::rethrow_exception(e1);
}

void MuseTpEngine::invoke_mid_hook(uint32_t hook_pos) {
  in_mid_hook_ = true;
  mid_hook_pos_ = hook_pos;
  try {
    block_hook_(hook_pos, hook_pos % kBlock == 0);
  } catch (...) {
    in_mid_hook_ = false;
    throw;
  }
  in_mid_hook_ = false;
}

uint32_t MuseTpEngine::prefill(const std::vector<uint32_t>& ids, double* seconds,
                               std::map<std::string, double>* profile, uint32_t chunk_rows) {
  if (broken_) throw std::runtime_error("muse tp: an all-reduce failed earlier in this session; reset first");
  const uint32_t P = uint32_t(ids.size());
  const uint32_t start = position();
  const uint32_t end = start + P;
  if (P == 0 || end > max_len()) throw std::out_of_range("muse tp: a prompt of " + std::to_string(P) + " ids");

  for (auto& e : cards_) e->ensure_tp_prefill_scratch();

  // Default chunk sizing: split 1k..4k prompts into 2 chunks so 2-chunk-in-flight hides all 104 P2P DMAs;
  // prompts > 4k naturally produce >= 2 chunks at 4096 rows. Respect explicit chunk_rows, --deterministic, and hooks.
  const uint32_t chunk_limit =
      (chunk_rows == 0 && !deterministic() && !block_hook_ && P >= 1024u && P <= kPfC)
          ? ((P / 2u + 255u) & ~255u)
          : std::clamp(chunk_rows ? chunk_rows : kPfC, 1u, kPfC);

  const bool grid_on = restore_grid_on();
  const auto t0 = std::chrono::steady_clock::now();

  struct ChunkPlan {
    uint32_t off, pos, C;
    uint32_t tap_row0 = 0, tap_rows = 0;
    bool hook_after = false;
  };
  std::vector<ChunkPlan> chunks;
  for (uint32_t off = 0; off < P;) {
    const uint32_t c0 = start + off;
    const uint32_t C =
        block_hook_
            ? runtime::prefill_chunk_rows(c0, P - off, chunk_limit, true, kBlock, true, runtime::kPrefillTail, grid_on)
            : std::min(chunk_limit, P - off);
    ChunkPlan cp{off, c0, C};
    if (has_drafter()) {
      if (block_hook_) {
        cp.tap_rows = std::min(C, kDflashRing);
        cp.tap_row0 = C - cp.tap_rows;
      } else {
        const uint32_t win_start = end > kDflashRing ? end - kDflashRing : 0u;
        const uint32_t a = std::max(c0, win_start);
        const uint32_t b = c0 + C;
        if (a < b) {
          cp.tap_row0 = a - c0;
          cp.tap_rows = b - a;
        }
      }
    }
    const uint32_t c_end = c0 + C;
    cp.hook_after = block_hook_ && c_end < end && runtime::prefill_hook_point(c_end, end, kBlock, grid_on);
    chunks.push_back(cp);
    off += C;
  }
  const uint32_t n = uint32_t(chunks.size());

  // Stage all prompt ids, per-chunk Controls (+ final head Control), and any media rows into host USM once so
  // async 2-chunk-in-flight copies never race with host writes.
  const size_t ids_bytes = size_t(P) * 4;
  const size_t ctrl_bytes = size_t(n + 1) * sizeof(Control);
  for (uint32_t r = 0; r < 2; ++r) {
    if (!pf_ids_host_[r] || pf_ids_host_[r]->size() < ids_bytes)
      pf_ids_host_[r] = std::make_unique<l0::Mem>(cards_[r]->ctx_, l0::MemKind::Host, ids_bytes);
    std::memcpy(pf_ids_host_[r]->ptr(), ids.data(), ids_bytes);
    if (!pf_ctrl_host_[r] || pf_ctrl_host_[r]->size() < ctrl_bytes)
      pf_ctrl_host_[r] = std::make_unique<l0::Mem>(cards_[r]->ctx_, l0::MemKind::Host, ctrl_bytes);
    auto* cs = pf_ctrl_host_[r]->as<Control>();
    std::memset(cs, 0, ctrl_bytes);
    for (uint32_t j = 0; j < n; ++j) {
      cs[j].pos = chunks[j].pos;
      cs[j].n_active = chunks[j].C;
    }
    cs[n].pos = end - 1;
    cs[n].n_active = 1;
  }

  std::vector<std::vector<MuseEngine::MediaSlice>> chunk_media(n);
  const auto& media = lead().cur().media;
  if (media && !media->rows.empty()) {
    const uint32_t H = desc().hidden;
    size_t total_bytes = 0;
    for (uint32_t j = 0; j < n; ++j) {
      const uint32_t c0 = chunks[j].pos, C = chunks[j].C;
      for (const PromptMedia::Rows& img : media->rows) {
        if (img.bf16.size() % H != 0)
          throw std::invalid_argument("muse tp: image feature buffer is not a multiple of hidden_size");
        const uint32_t img_rows = uint32_t(img.bf16.size() / H);
        const uint32_t a = std::max(c0, img.at);
        const uint32_t b = std::min(c0 + C, img.at + img_rows);
        if (a < b) {
          const size_t bytes = size_t(b - a) * H * 2;
          chunk_media[j].push_back({a - c0, total_bytes, bytes});
          total_bytes += bytes;
        }
      }
    }
    if (total_bytes > 0) {
      for (uint32_t r = 0; r < 2; ++r) {
        if (!cards_[r]->media_stage_ || cards_[r]->media_stage_->size() < total_bytes)
          cards_[r]->media_stage_ = std::make_unique<l0::Mem>(cards_[r]->ctx_, l0::MemKind::Host, total_bytes);
        for (uint32_t j = 0; j < n; ++j) {
          const uint32_t c0 = chunks[j].pos, C = chunks[j].C;
          size_t idx = 0;
          for (const PromptMedia::Rows& img : media->rows) {
            const uint32_t img_rows = uint32_t(img.bf16.size() / H);
            const uint32_t a = std::max(c0, img.at);
            const uint32_t b = std::min(c0 + C, img.at + img_rows);
            if (a < b) {
              const auto& ms = chunk_media[j][idx++];
              std::memcpy(static_cast<char*>(cards_[r]->media_stage_->ptr()) + ms.stage_off,
                          img.bf16.data() + size_t(a - img.at) * H, ms.bytes);
            }
          }
        }
      }
    }
  }

  const uint32_t kCrossings = 2 * desc().layers;
  const uint32_t events = (4 * kCrossings + 2) * n;
  if (!chunk_events_ || chunk_events_->size() < events) {
    chunk_events_ = std::make_unique<l0::SyncEventPool>(
        cards_[0]->ctx_, std::vector<const l0::Context*>{&cards_[0]->ctx_, &cards_[1]->ctx_}, events);
  }
  auto& pool = *chunk_events_;
  for (uint32_t i = 0; i < events; ++i) pool.host_reset(i);
  const auto ready = [&](uint32_t j, uint32_t c, uint32_t r) { return pool.handle(4 * (kCrossings * j + c) + r); };
  const auto sent = [&](uint32_t j, uint32_t c, uint32_t r) { return pool.handle(4 * (kCrossings * j + c) + 2 + r); };
  const auto done_idx = [&](uint32_t j, uint32_t r) { return 4 * kCrossings * n + 2 * j + r; };

  for (uint32_t r = 0; r < 2; ++r) {
    if (!compute_[r]) compute_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_async(cards_[r]->ctx_));
    if (!copy_[r]) copy_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(cards_[r]->ctx_));
  }
  const auto drain = [&] {
    for (uint32_t i = 0; i < events; ++i) pool.host_signal(i);
    bool ok = true;
    for (uint32_t r = 0; r < 2; ++r) {
      if (!compute_[r]->host_synchronize(prefill_timeout_ns_)) ok = false;
      if (!copy_[r]->host_synchronize(prefill_timeout_ns_)) ok = false;
      if (kv_copy_[r] && !kv_copy_[r]->host_synchronize(prefill_timeout_ns_)) ok = false;
    }
    return ok;
  };

  std::array<std::unique_ptr<MuseEngine::Prof>, 2> profs;
  if (profile) profs[0] = std::make_unique<MuseEngine::Prof>(cards_[0]->ctx_, std::max(8192u, 2048u * n));

  struct LaneState {
    uint32_t units = 0;
    bool done = false;
  };
  std::vector<LaneState> lanes(n);
  const uint32_t H = desc().hidden;

  auto unit = [&](uint32_t j) {
    LaneState& st = lanes[j];
    const uint32_t u = st.units++;
    const uint32_t li = j & 1u;
    const ChunkPlan& cp = chunks[j];
    for (uint32_t r = 0; r < 2; ++r) {
      MuseEngine& e = *cards_[r];
      l0::CmdList& cl = *compute_[r];
      // Wait for peer to finish using lane `li` from chunk j - 2 before overwriting peer's lane `li` landing.
      if (u == 0 && j >= 2) cl.wait_event(pool.handle(done_idx(j - 2, 1 - r)));
      if (u > 0) {
        const uint32_t prev = u - 1;
        cl.wait_event(sent(j, prev, 1 - r));
        cl.wait_event(sent(j, prev, r));
      }
      void* part_out = e.record_tp_prefill_unit(
          cl, li, u, cp.pos, cp.C, pf_ids_host_[r]->as<uint32_t>() + cp.off,
          pf_ctrl_host_[r]->as<Control>() + j, chunk_media[j], cp.tap_row0, cp.tap_rows, profs[r].get());
      if (part_out) {
        const uint32_t c = u;
        const size_t wire_bytes = size_t(cp.C) * H * 2u;
        cl.barrier_signal(ready(j, c, r));
        copy_[r]->wait_event(ready(j, c, r));
        copy_[r]->copy(
            static_cast<char*>(cards_[1 - r]->pf_lanes_[li].peer->ptr()) + size_t(c & 1u) * kPfC * H * 2, part_out,
            wire_bytes);
        copy_[r]->barrier_signal(sent(j, c, r));
      } else {
        cl.barrier_signal(pool.handle(done_idx(j, r)));
      }
    }
    if (u == kCrossings) st.done = true;
  };

  // Interleave two chunks in flight: lead_j runs unit u (writing layer l's KV and starting P2P DMA), then lag_j runs
  // unit u behind it (reading layer l's KV while lead_j's DMA completes in the background).
  uint32_t lead_j = 0, lag_j = 1;
  while (lead_j < n) {
    if (!lanes[lead_j].done) unit(lead_j);
    if (lanes[lead_j].done) {
      // Bound in-flight chunks and apply prefill_timeout_ns_ per chunk rather than cumulatively across 474k-1M prompts:
      // chunk lead_j - 2 already had to finish before lead_j began lane (lead_j & 1), so waiting here adds zero bubble.
      if (lead_j >= 2u) {
        if (!pool.host_wait(done_idx(lead_j - 2u, 0), prefill_timeout_ns_) ||
            !pool.host_wait(done_idx(lead_j - 2u, 1), prefill_timeout_ns_)) {
          drain();
          fail("prefill chunk " + std::to_string(lead_j - 2u) + " did not finish within " +
               std::to_string(prefill_timeout_ns_ / 1000000ull) + " ms");
        }
      }
      const ChunkPlan& cp = chunks[lead_j];
      const bool need_sync = (has_drafter() && cp.tap_rows > 0) || cp.hook_after;
      if (need_sync) {
        if (!pool.host_wait(done_idx(lead_j, 0), prefill_timeout_ns_) ||
            !pool.host_wait(done_idx(lead_j, 1), prefill_timeout_ns_)) {
          drain();
          fail("prefill chunk " + std::to_string(lead_j) + " did not finish within " +
               std::to_string(prefill_timeout_ns_ / 1000000ull) + " ms");
        }
        if (has_drafter() && cp.tap_rows > 0) project_prefill_both(cp.pos + cp.tap_row0, cp.tap_rows, lead_j & 1u);
        if (cp.hook_after) {
          try {
            invoke_mid_hook(cp.pos + cp.C);
          } catch (...) {
            const bool drained = drain();
            const uint32_t dirty_end = lag_j < n ? chunks[lag_j].pos + chunks[lag_j].C : cp.pos + cp.C;
            for (auto& e : cards_) e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, dirty_end);
            if (!drained) {
              broken_ = true;
              if (slots() > 1) lost_.assign(slots(), true);
            } else {
              for (auto& e : cards_) e->reset();
            }
            throw;
          }
        }
      }
      lead_j = lag_j;
      lag_j = lag_j + 1;
      continue;
    }
    if (lag_j < n && !lanes[lag_j].done && lanes[lag_j].units < lanes[lead_j].units) unit(lag_j);
  }

  // Final token's head + vocab-sharded argmax on both cards.
  for (uint32_t r = 0; r < 2; ++r) {
    cards_[r]->record_tp_prefill_head(*compute_[r], (n - 1) & 1u, chunks.back().C - 1,
                                      pf_ctrl_host_[r]->as<Control>() + n);
  }
  for (uint32_t r = 0; r < 2; ++r) {
    if (!compute_[r]->host_synchronize(prefill_timeout_ns_) || !copy_[r]->host_synchronize(prefill_timeout_ns_)) {
      drain();
      fail("the prompt pass did not finish within " + std::to_string(prefill_timeout_ns_ / 1000000ull) + " ms");
    }
  }
  if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (profs[0]) {
    for (size_t i = 0; i < profs[0]->ev.size(); ++i) (*profile)[profs[0]->fam[i]] += profs[0]->ev[i].duration_us();
  }

  Control out[2]{};
  for (uint32_t r = 0; r < 2; ++r) cards_[r]->imm_.copy(&out[r], cards_[r]->ctrl_->ptr(), sizeof(Control));
  const uint32_t winner =
      merge_argmax_pair(out[0].out_token[0], out[0].out_value[0], out[1].out_token[0], out[1].out_value[0]);
  for (uint32_t r = 0; r < 2; ++r) {
    out[r].cur_token[0] = winner;
    out[r].out_token[0] = winner;
    out[r].pos = end;
    cards_[r]->imm_.copy(cards_[r]->ctrl_->ptr(), &out[r], sizeof(Control));
    cards_[r]->cur().head_id = winner;
    cards_[r]->cur().pos = end;
    cards_[r]->cur().kv_dirty_pos = std::max(cards_[r]->cur().kv_dirty_pos, end);
  }
  if (block_hook_) block_hook_(end, end % kBlock == 0);
  return winner;
}

size_t MuseTpEngine::state_bytes() const {
  // Card 0 + Card 1 sliding rings + both cards' sharded DFlash 2 KV rings.
  return cards_[0]->rings_state_bytes() + cards_[1]->rings_state_bytes() +
         (has_drafter() ? cards_[0]->drafter_->ring_bytes() + cards_[1]->drafter_->ring_bytes() : 0);
}

size_t MuseTpEngine::kv_bytes(uint32_t positions) const {
  return cards_[0]->kv_bytes(positions) + cards_[1]->kv_bytes(positions);
}

void MuseTpEngine::save_state(void* host) {
  auto* dst = static_cast<uint8_t*>(host);
  const uint32_t pos = in_mid_hook_ ? mid_hook_pos_ : position();
  const size_t rb = cards_[0]->rings_state_bytes();
  if (in_mid_hook_) {
    for (uint32_t r = 0; r < 2; ++r) {
      if (!kv_copy_[r]) kv_copy_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(cards_[r]->ctx_));
      cards_[r]->save_rings(dst + size_t(r) * rb, pos, kv_copy_[r].get());
    }
    if (has_drafter()) {
      const size_t drb = cards_[0]->drafter_->ring_bytes();
      cards_[0]->drafter_->save_ring(dst + 2 * rb, kv_copy_[0].get());
      cards_[1]->drafter_->save_ring(dst + 2 * rb + drb, kv_copy_[1].get());
    }
    for (uint32_t r = 0; r < 2; ++r) kv_copy_[r]->host_synchronize();
  } else {
    cards_[0]->save_rings(dst, pos);
    cards_[1]->save_rings(dst + rb, pos);
    if (has_drafter()) {
      const size_t drb = cards_[0]->drafter_->ring_bytes();
      cards_[0]->drafter_->save_ring(dst + 2 * rb);
      cards_[1]->drafter_->save_ring(dst + 2 * rb + drb);
    }
  }
}

void MuseTpEngine::load_state(const void* host, uint32_t pos) {
  if (pos > max_len()) throw std::out_of_range("muse tp: load_state pos past max_len");
  // A restore replaces the session state, so clear any prior broken latch (e.g. a mid-prompt hook cancellation
  // whose saved prefix snapshot the next request restores without calling reset() first).
  if (broken_) reset();
  const auto* src = static_cast<const uint8_t*>(host);
  const size_t rb = cards_[0]->rings_state_bytes();
  cards_[0]->load_rings(src, pos);
  cards_[1]->load_rings(src + rb, pos);
  if (has_drafter()) {
    const size_t drb = cards_[0]->drafter_->ring_bytes();
    cards_[0]->drafter_->load_ring(src + 2 * rb);
    cards_[1]->drafter_->load_ring(src + 2 * rb + drb);
  }
  Control c{};
  c.pos = pos;
  for (auto& e : cards_) {
    e->imm_.copy(e->ctrl_->ptr(), &c, sizeof(Control));
    e->cur().pos = pos;
    e->cur().spec_verified_n = 0;
    e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, pos);
  }
}

void MuseTpEngine::save_kv(uint32_t begin, uint32_t end, void* host) {
  if (begin > end || end > max_len()) throw std::out_of_range("muse tp: save_kv range out of bounds");
  const uint32_t count = end - begin;
  if (count == 0) return;
  auto* dst = static_cast<uint8_t*>(host);
  const size_t half = cards_[0]->kv_bytes(count);
  if (in_mid_hook_) {
    for (uint32_t r = 0; r < 2; ++r) {
      if (!kv_copy_[r]) kv_copy_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(cards_[r]->ctx_));
      cards_[r]->save_global_kv(begin, end, dst + size_t(r) * half, kv_copy_[r].get());
    }
    for (uint32_t r = 0; r < 2; ++r) kv_copy_[r]->host_synchronize();
  } else {
    cards_[0]->save_global_kv(begin, end, dst);
    cards_[1]->save_global_kv(begin, end, dst + half);
  }
}

void MuseTpEngine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  if (begin > end || end > max_len()) throw std::out_of_range("muse tp: load_kv range out of bounds");
  const uint32_t count = end - begin;
  if (count == 0) return;
  const auto* src = static_cast<const uint8_t*>(host);
  const size_t half = cards_[0]->kv_bytes(count);
  cards_[0]->load_global_kv(begin, end, src);
  cards_[1]->load_global_kv(begin, end, src + half);
}

std::vector<float> MuseTpEngine::logits() {
  std::vector<float> v(desc().vocab);
  read_logits(v);
  return v;
}

void MuseTpEngine::read_logits(std::span<float> dst) {
  const uint32_t V = desc().vocab, vh = V / 2;
  if (dst.size() < V) throw std::out_of_range("muse tp: logits destination too small");
  cards_[0]->read_logits_local(dst.subspan(0, vh));
  cards_[1]->read_logits_local(dst.subspan(vh, vh));
}

std::vector<uint16_t> MuseTpEngine::taps() { return cards_[0]->taps(); }

void MuseTpEngine::poison_scratch() {
  for (auto& e : cards_) e->poison_scratch();
}

void MuseTpEngine::read_persistent_state(std::vector<uint8_t>& out) {
  const size_t sb = state_bytes();
  const size_t kb = kv_bytes(position());
  out.resize(sizeof(Control) + sb + kb);
  cards_[0]->imm_.copy(out.data(), cards_[0]->ctrl_->ptr(), sizeof(Control));
  save_state(out.data() + sizeof(Control));
  save_kv(0, position(), out.data() + sizeof(Control) + sb);
}

}  // namespace runtime::muse
