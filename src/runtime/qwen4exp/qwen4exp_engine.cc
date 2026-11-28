#include "runtime/qwen4exp/qwen4exp_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>
#include <utility>

#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/kernel.h"
#include "l0/module.h"
#include "loader/qwen4exp_layout.h"
#include "loader/qwen4exp_ple_hash.h"
#include "runtime/qwen4exp/qwen4exp_capture.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

namespace runtime::qwen4exp {
namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
}  // namespace

struct Qwen4ExpEngine::Stage {
  Stage(l0::Context& c, const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev, uint32_t max_len,
        bool mtp)
      : ctx(c), buffers(c, d, p, dev, max_len, mtp), queue(c), fence(queue), imm(l0::CmdList::immediate(c)),
        ctl(buffers.control.as<Control>()) {}
  l0::Context& ctx;
  Qwen4ExpBuffers buffers;
  l0::Queue queue;
  l0::Fence fence;
  mutable l0::CmdList imm;
  Control* ctl;
  std::optional<CapturedStep> step, inj_step;
  // the decode and verify lists with the CPU's hand-offs (CpuExperts::on(M) picks them per step).
  std::optional<CapturedStep> step_cpu;
  std::vector<CapturedStep> verify_cpu;
  // with the MTP head: the verify lists at M = 1..4 and (the last device) the draft steps; the
  // GDN flush list (the committed rows into the state).
  std::vector<CapturedStep> verify, drafts;
  std::optional<CapturedStep> flush;
};

Qwen4ExpEngine::Stage& Qwen4ExpEngine::st(uint32_t dev) const {
  if (dev >= st_.size())
    throw std::out_of_range("runtime::qwen4exp::Qwen4ExpEngine: device " + std::to_string(dev) + " of " +
                            std::to_string(st_.size()));
  return *st_[dev];
}

Qwen4ExpEngine::Qwen4ExpEngine(std::vector<l0::Context*> devices, loader::Q4LoadedModel model, uint32_t max_len,
                               bool debug_tap, const PipelineOptions& opt, const CaptureOptions& cap,
                               CpuExperts::Mode cpu_experts)
    : model_(std::move(model)), max_len_(max_len), opt_(opt), cap_(cap) {
  const model::Qwen4ExpDesc& d = model_.desc;
  const model::Q4Placement& p = model_.placement;
  model::validate(p, d);
  if (model_.max_len != max_len)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the model was loaded with max_len " +
                             std::to_string(model_.max_len) + " but the engine was asked for " + std::to_string(max_len) +
                             " - the RoPE table and the KV are one number");
  if (devices.size() != p.devices || model_.parts.size() != p.devices)
    throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpEngine: " + std::to_string(devices.size()) + " context(s), " +
                                std::to_string(model_.parts.size()) + " loaded part(s), a " + std::to_string(p.devices) +
                                "-device placement");
  if (p.devices == 2) {
    if (devices[1]->handle() != devices[0]->handle())
      throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpEngine: device 1 is not a view of device 0's Level Zero "
                                  "context");
    if (!devices[0]->can_access_peer(*devices[1]))
      throw std::runtime_error("--parallel pp: device 0 (" + devices[0]->name() + ") cannot access device 1's memory "
                               "(zeDeviceCanAccessPeer is false), and the hand-off writes it. Peer access needs the "
                               "P2P-capable kernel and both cards under one root complex (docs/01-hardware.md)");
    if (opt.timeout_ms == 0)
      throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpEngine: a hand-off needs a non-zero bound");
  }
  // the MTP head (the loader's, on the last device) - read the switches before anything is allocated.
  const bool mtp = model_.mtp;
  if (mtp) {
    if (!model_.parts.back().mtp || !model_.parts.back().mtp_fc || !model_.parts.back().mtp_mixer)
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the model says mtp but the last device holds no head");
  }
  for (uint32_t i = 0; i < p.devices; ++i) {
    st_.push_back(std::make_unique<Stage>(*devices[i], d, p, i, max_len, mtp));
    taps_.push_back(debug_tap ? std::make_unique<l0::Mem>(*devices[i], l0::MemKind::Device, tap_bytes(d)) : nullptr);
    inj_rows_.push_back(nullptr);
  }
  pending_.assign(p.devices, false);
  if (p.devices == 2) {
    link_ = std::make_unique<PipelineLink>(*devices[0], *devices[1], landing_layout_rows(d, mtp ? kVerifyRows : kM));
    binding_ = link_->binding();
  }
  ple_init();
  expert_check();
  if (cpu_experts != CpuExperts::Mode::Off) {
    if (CpuExperts::has_host_experts(model_))
      cpu_ = std::make_unique<CpuExperts>(devices, model_, cpu_experts);
    else if (cpu_experts == CpuExperts::Mode::All)   // asked for by name (auto is silent)
      std::fprintf(stderr, "experts: every routed expert is on the cards, so there is nothing for the CPU to compute "
                   "(--host-experts cpu has no effect)\n");
  }
  for (uint32_t i = 0; i < p.devices; ++i) {
    st(i).step.emplace(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, link_ ? &binding_ : nullptr,
                             taps_[i].get(), nullptr));
    if (cpu_) {
      ListSpec ls;
      ls.cpu = cpu_.get();
      ls.card = i;
      st(i).step_cpu.emplace(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, link_ ? &binding_ : nullptr,
                                   taps_[i].get(), nullptr, ls));
    }
  }
  if (mtp) {
    const uint32_t last = p.devices - 1;
    mtp_ = std::make_unique<Qwen4ExpMtpBuffers>(st(last).ctx, d, max_len);
    mtp_bind_.bufs = mtp_.get();
    mtp_bind_.embed = model_.parts[0].embed->ptr();   // device 0's table: the head reads it over peer access
    for (uint32_t i = 0; i < p.devices; ++i)
      for (uint32_t M = 1; M <= kVerifyRows; ++M) {
        ListSpec ls;
        ls.kind = ListKind::Verify;
        ls.M = M;
        ls.opt = cap_;
        st(i).verify.push_back(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, link_ ? &binding_ : nullptr,
                                     nullptr, nullptr, ls, &mtp_bind_));
        if (cpu_) {
          ls.cpu = cpu_.get();
          ls.card = i;
          st(i).verify_cpu.push_back(build(st(i).ctx, model_, model_.parts[i], st(i).buffers,
                                           link_ ? &binding_ : nullptr, nullptr, nullptr, ls, &mtp_bind_));
        }
      }
    for (uint32_t i = 0; i < p.devices; ++i) {
      ListSpec ls;
      ls.kind = ListKind::GdnFlush;
      st(i).flush.emplace(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, nullptr, nullptr, nullptr, ls));
    }
    for (uint32_t s = 0; s < kMaxDraft; ++s) {
      ListSpec ls;
      ls.kind = ListKind::Draft;
      ls.draft = s;
      ls.select = s == 0;   // steps 1.. reuse step 0's selection
      st(last).drafts.push_back(build(st(last).ctx, model_, model_.parts[last], st(last).buffers, nullptr, nullptr,
                                      nullptr, ls, &mtp_bind_));
    }
  }
  reset();
}

Qwen4ExpEngine::~Qwen4ExpEngine() {
  for (uint32_t i = 0; i < st_.size(); ++i) {   // never free buffers under a running list
    try {
      settle(i);
    } catch (...) {
    }
  }
}

// The PLE device: the hash constants into ple_consts (written once; scratch is never zeroed), then the table's
// host pages read back by the device through the pointer table and held to the loader's page words.
void Qwen4ExpEngine::ple_init() {
  const model::Qwen4ExpDesc& d = model_.desc;
  const uint32_t dev = model_.placement.device_of(d.ple_layer);
  if (dev != model_.ple_device)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the PLE table was pinned for device " +
                             std::to_string(model_.ple_device) + " but the PLE layer lives on device " + std::to_string(dev));
  Stage& s = st(dev);
  const std::array<uint64_t, 3> mult = loader::q4_ple_multipliers(d.vocab, d.ngram, 0, d.ple_seed);
  const std::vector<uint64_t> sizes = loader::q4_ple_primes(d.ple_base, d.ple_heads, 0);
  const std::vector<uint64_t> offs = loader::q4_ple_offsets(sizes);
  std::vector<uint64_t> consts(kPleConsts, 0);
  for (uint32_t i = 0; i < 3; ++i) consts[i] = mult[i];
  for (uint32_t h = 0; h < d.ple_heads; ++h) {
    consts[3 + h] = sizes[h];
    consts[3 + d.ple_heads + h] = offs[h];
  }
  s.imm.copy(s.buffers.ple_consts.ptr(), consts.data(), consts.size() * 8);
  // q4_ple_check: one lane per 2 MiB page of every range (q[0..15], s[0..15]), the loader's order
  const loader::Q4PleTable& t = model_.ple;
  const uint32_t ranges = uint32_t(t.q.size() + t.s.size());
  std::vector<uint32_t> first(ranges + 1, 0);
  for (uint32_t r = 0; r < ranges; ++r) {
    const l0::Mem& m = r < t.q.size() ? *t.q[r] : *t.s[r - t.q.size()];
    uint64_t pages = 0;
    while (pages * loader::kQ4PlePage + 8 <= m.size()) ++pages;
    first[r + 1] = first[r] + uint32_t(pages);
  }
  const uint32_t pages = first[ranges];
  if (pages != t.page_words.size())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the PLE table records " +
                             std::to_string(t.page_words.size()) + " page words for " + std::to_string(pages) + " pages");
  l0::Mem fp(s.ctx, l0::MemKind::Device, first.size() * 4), out(s.ctx, l0::MemKind::Device, size_t(pages) * 8 + 8);
  s.imm.copy(fp.ptr(), first.data(), first.size() * 4);
  {
    const bool bf16s = t.scale == loader::Q4PleScale::Bf16;
    l0::Module mod(s.ctx, kernels::path(kernels::qwen4exp::ple_check_variant(bf16s)));
    l0::Kernel k = mod.kernel("q4_ple_check");
    k.group_size(kernels::qwen4exp::kPleCheckWg);
    k.indirect_host();   // the ranges are reached through t.ptrs
    k.arg_ptr(0, t.ptrs->ptr());
    k.arg_ptr(1, fp.ptr());
    k.arg_ptr(2, out.ptr());
    k.arg<uint32_t>(3, pages);
    l0::CmdList list = l0::CmdList::regular(s.ctx);
    list.launch(k, (pages + kernels::qwen4exp::kPleCheckWg - 1) / kernels::qwen4exp::kPleCheckWg);
    list.close();
    s.queue.execute(list, &s.fence);
    s.fence.wait();
  }
  std::vector<uint64_t> got(pages);
  s.imm.copy(got.data(), out.ptr(), size_t(pages) * 8);
  for (uint32_t g = 0; g < pages; ++g)
    if (got[g] != t.page_words[g]) {
      uint32_t r = 0;
      while (r + 1 < ranges && first[r + 1] <= g) ++r;
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the device reads PLE host range " + std::to_string(r) +
                               " (" + (r < t.q.size() ? "q" : "s") + "[" + std::to_string(r % t.q.size()) + "]) page " +
                               std::to_string(g - first[r]) + " as a different word than the loader wrote - an aliased "
                               "or unmapped pinned page (the xe hazard)");
    }
  ple_pages_checked_ = pages;
}

// The expert tier's table form: on each device, the loader's sampled block words read through the table the MoE
// launches bind (q4_expert_check, with their host indirect-access flag), held to the checkpoint's.
// B70_Q4_EXPERT_CHECK=off skips it (tests only: the two-card O1 must not have the check's flagged kernel make device
// 1's mirrors resident before its lists run, or it could not catch a _TBL launch without the flag).
void Qwen4ExpEngine::expert_check() {
  if (const char* v = std::getenv("B70_Q4_EXPERT_CHECK"); v && std::string(v) == "off") return;
  const auto t0 = std::chrono::steady_clock::now();
  const model::Qwen4ExpDesc& d = model_.desc;
  for (uint32_t i = 0; i < st_.size(); ++i) {
    const loader::Q4DevicePart& P = model_.parts[i];
    Stage& s = st(i);
    const uint32_t n = uint32_t(P.check_words.size());
    if (n == 0 || P.check_idx.size() != n || P.check_off.size() != n || !P.expert_table)
      throw std::logic_error("runtime::qwen4exp::Qwen4ExpEngine: device " + std::to_string(i) + " has the table form "
                             "but no load-check samples");
    l0::Mem idx(s.ctx, l0::MemKind::Device, size_t(n) * 4), off(s.ctx, l0::MemKind::Device, size_t(n) * 4),
        out(s.ctx, l0::MemKind::Device, size_t(n) * 8);
    s.imm.copy(idx.ptr(), P.check_idx.data(), size_t(n) * 4);
    s.imm.copy(off.ptr(), P.check_off.data(), size_t(n) * 4);
    {
      l0::Module mod(s.ctx, kernels::path(kernels::qwen4exp::expert_check_variant()));
      l0::Kernel k = mod.kernel("q4_expert_check");
      k.group_size(kernels::qwen4exp::kExpertCheckWg);
      k.indirect_host();   // the mirrors are reached through the table, as the MoE launches reach them
      k.arg_ptr(0, P.expert_table->ptr());
      k.arg_ptr(1, idx.ptr());
      k.arg_ptr(2, off.ptr());
      k.arg_ptr(3, out.ptr());
      k.arg<uint32_t>(4, n);
      l0::CmdList list = l0::CmdList::regular(s.ctx);
      list.launch(k, (n + kernels::qwen4exp::kExpertCheckWg - 1) / kernels::qwen4exp::kExpertCheckWg);
      list.close();
      s.queue.execute(list, &s.fence);
      s.fence.wait();
    }
    std::vector<uint64_t> got(n);
    s.imm.copy(got.data(), out.ptr(), size_t(n) * 8);
    for (uint32_t g = 0; g < n; ++g)
      if (got[g] != P.check_words[g]) {
        const uint32_t slot = P.check_idx[g] % (2 * d.experts), l = P.first + P.check_idx[g] / (2 * d.experts);
        const uint32_t e = slot % d.experts;
        throw std::runtime_error(
            "runtime::qwen4exp::Qwen4ExpEngine: device " + std::to_string(i) + " reads layer " + std::to_string(l) +
            "'s expert " + std::to_string(e) + " (" + (slot < d.experts ? "gate||up" : "down") + " block, " +
            (model_.tier.resident(l, e) ? "in VRAM" : "in pinned host memory") + ") at byte " +
            std::to_string(P.check_off[g]) + " as a different word than the checkpoint's - the expert upload or its "
            "table address is wrong (or a pinned page is aliased or unmapped). Load again; if it repeats, report it "
            "with this line");
      }
    expert_words_checked_ += n;
  }
  model_.expert_check_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool Qwen4ExpEngine::settle(uint32_t dev) {
  if (!pending_[dev]) return true;
  if (st(dev).fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull)) pending_[dev] = false;
  return !pending_[dev];
}

l0::Context& Qwen4ExpEngine::stage_ctx(uint32_t dev) const { return st(dev).ctx; }
Qwen4ExpBuffers& Qwen4ExpEngine::stage_buffers(uint32_t dev) const { return st(dev).buffers; }
Control* Qwen4ExpEngine::stage_control(uint32_t dev) const { return st(dev).ctl; }
l0::CmdList& Qwen4ExpEngine::stage_imm(uint32_t dev) const { return st(dev).imm; }

void Qwen4ExpEngine::reset() {
  // a prefill list waiting on a hand-off that will not come is released first (pf_settle_ is set by
  // prepare_prefill; b70_qwen4exp_prefill's) - the buffers below are not touched under a running list.
  if (pf_settle_ && !pf_settle_())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::reset: a prefill list is still running after " +
                             std::to_string(opt_.prefill_timeout_ms) + " ms");
  for (uint32_t i = 0; i < st_.size(); ++i)
    if (!settle(i))
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::reset: device " + std::to_string(i) +
                               "'s last step is still running after " + std::to_string(opt_.timeout_ms) + " ms");
  for (uint32_t i = 0; i < st_.size(); ++i) st(i).buffers.zero(st(i).imm);
  if (cpu_) cpu_->reset();
  if (link_) link_->zero(st(1).imm);
  if (mtp_) mtp_->zero(st(uint32_t(st_.size()) - 1).imm);   // the head's Control, KV, keys, tail, R rows
  verify_k_ = kNoVerify;
  draft_ids_.clear();
  broken_ = false;
  drop_next_ = false;
}

void Qwen4ExpEngine::fail(const std::string& what) {
  broken_ = true;
  throw std::runtime_error("pipeline hand-off: " + what + ". The session's state is not valid; reset() before the next step");
}

CapturedStep& Qwen4ExpEngine::active(uint32_t dev) const {
  return injected_ ? *st(dev).inj_step : *st(dev).step;
}

void Qwen4ExpEngine::step_once() {
  const bool cpu = cpu_ && !injected_;
  if (cpu) cpu_->before_step(1);
  std::vector<CapturedStep*> lists;
  for (uint32_t i = 0; i < st_.size(); ++i) lists.push_back(cpu && cpu_->on(1) ? &*st(i).step_cpu : &active(i));
  submit(lists);
}

void Qwen4ExpEngine::submit(const std::vector<CapturedStep*>& lists) {
  if (broken_) throw std::runtime_error("pipeline: a hand-off failed earlier in this session; reset() first");
  if (pf_lend_) pf_lend_();   // no step runs here: the table rows may change
  Stage& last = st(uint32_t(st_.size()) - 1);
  const size_t pos = last.ctl->pos, n = last.ctl->n_active;
  if (pos + n > size_t(max_len_))
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: pos " + std::to_string(pos) + " + n_active " +
                             std::to_string(n) + " exceeds max_len " + std::to_string(max_len_) +
                             " - the KV, the indexer keys and the RoPE table stop there");
  if (st_.size() == 1) {
    st(0).queue.execute(lists[0]->list, &st(0).fence);
    st(0).fence.wait();
    return;
  }
  link_->event->host_reset();
  const bool send = !drop_next_;
  drop_next_ = false;
  if (send) {
    st(0).queue.execute(lists[0]->list, &st(0).fence);
    pending_[0] = true;
  }
  st(1).queue.execute(lists[1]->list, &st(1).fence);
  pending_[1] = true;
  if (!settle(1)) {
    link_->event->host_signal();
    const bool drained = settle(1);
    settle(0);
    fail(std::string("device 1's step did not finish within ") + std::to_string(opt_.timeout_ms) +
         " ms - device 0's residual never arrived" +
         " (the cross-device event was not signalled; device 1 " +
         (drained ? "released" : "did not drain either") + ")" +
         (send ? "" : " [device 0's list was not submitted: drop_next_handoff()]"));
  }
  if (!settle(0)) fail("device 0's step did not finish within " + std::to_string(opt_.timeout_ms) + " ms");
  // The token's way back: device 1's argmax advanced pos and wrote the id; device 0 reads both from its own block.
  std::memcpy(st(0).ctl, st(1).ctl, sizeof(Control));
}

void Qwen4ExpEngine::set_token(uint32_t id) {
  if (id >= model_.desc.vocab)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: id " + std::to_string(id) +
                             " is outside the vocabulary (" + std::to_string(model_.desc.vocab) + ")");
  for (auto& s : st_) s->ctl->cur_token[0] = id;
}

void Qwen4ExpEngine::ingest(const std::vector<uint32_t>& ids) {
  for (uint32_t id : ids) {
    for (auto& s : st_) s->ctl->n_active = 1;
    set_token(id);
    if (mtp_)
      mtp_step1();
    else
      step_once();
  }
}

std::vector<uint32_t> Qwen4ExpEngine::generate(uint32_t n, const std::function<void(uint32_t)>& on_token) {
  std::vector<uint32_t> out;
  out.reserve(n);
  for (auto& s : st_) s->ctl->n_active = 1;
  double fence_ms = 0.0;
  const Clock::time_point t0 = Clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t id = st(uint32_t(st_.size()) - 1).ctl->cur_token[0];
    const Clock::time_point f0 = Clock::now();
    if (mtp_)
      mtp_step1();
    else
      step_once();
    fence_ms += ms_since(f0);
    out.push_back(id);
    if (on_token) on_token(id);
  }
  last_gen_ms_ = ms_since(t0);
  last_fence_ms_ = fence_ms;
  last_tok_per_s_ = (n != 0 && last_gen_ms_ > 0.0) ? double(n) * 1000.0 / last_gen_ms_ : 0.0;
  return out;
}

uint32_t Qwen4ExpEngine::pending() const { return st(uint32_t(st_.size()) - 1).ctl->cur_token[0]; }
uint32_t Qwen4ExpEngine::pos() const { return st(uint32_t(st_.size()) - 1).ctl->pos; }
Control Qwen4ExpEngine::control(uint32_t dev) const { return *st(dev).ctl; }

// --- the injected run ------------------------------------------------------------------------------------------
void Qwen4ExpEngine::build_injected() {
  for (uint32_t i = 0; i < st_.size(); ++i) {
    if (st(i).inj_step) continue;
    if (!inj_rows_[i]) {
      inj_rows_[i] = std::make_unique<l0::Mem>(st(i).ctx, l0::MemKind::Host, injected_bytes(model_.desc));
      std::memset(inj_rows_[i]->ptr(), 0, inj_rows_[i]->size());
    }
    st(i).inj_step.emplace(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, link_ ? &binding_ : nullptr,
                                 taps_[i].get(), inj_rows_[i].get()));
  }
}
void Qwen4ExpEngine::set_injected_selection(bool on) {
  if (on && mtp_)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the injected selection is a decode-list debug run; with "
                             "the MTP head every step runs the verify lists - load without the head");
  if (on) build_injected();
  injected_ = on;
}
uint32_t* Qwen4ExpEngine::injected_list(uint32_t qsa_index) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (qsa_index >= d.qsa_before(d.layers))
    throw std::out_of_range("injected_list: QSA layer " + std::to_string(qsa_index) + " of " +
                            std::to_string(d.qsa_before(d.layers)));
  build_injected();
  uint32_t layer = 0, seen = 0;
  for (; layer < d.layers; ++layer)
    if (d.is_qsa(layer) && seen++ == qsa_index) break;
  const uint32_t dev = model_.placement.device_of(layer);
  return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(inj_rows_[dev]->ptr()) + list_at(qsa_index));
}
size_t Qwen4ExpEngine::injected_launches() const {
  return decode_launches(model_.desc, model_.placement, true);
}

size_t Qwen4ExpEngine::launches(uint32_t dev) const { return active(dev).kernel_count; }
size_t Qwen4ExpEngine::launches() const {
  size_t n = 0;
  for (uint32_t i = 0; i < st_.size(); ++i) n += launches(i);
  return n;
}
const CapturedStep& Qwen4ExpEngine::step(uint32_t dev) const { return *st(dev).step; }

std::vector<double> Qwen4ExpEngine::profile_decode(uint32_t replays) {
  if (st_.size() != 1 || mtp_) throw std::runtime_error("profile_decode: one card, no MTP head");
  ProfileEvents prof(st(0).ctx);
  ListSpec spec;
  spec.prof = &prof;
  CapturedStep p = build(st(0).ctx, model_, model_.parts[0], st(0).buffers, nullptr, taps_[0].get(), nullptr, spec);
  std::vector<double> us(p.kernel_count, 0.0);
  for (uint32_t r = 0; r < replays; ++r) {
    for (l0::Event& e : prof.events) e.reset();
    submit({&p});
    for (size_t i = 0; i < us.size(); ++i) us[i] += prof.events[i].duration_us() / replays;
  }
  return us;
}

// --- read-backs ----------------------------------------------------------------------------------------------------
std::vector<uint16_t> Qwen4ExpEngine::read_debug_H() {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (!taps_[0]) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: constructed without debug_tap");
  std::vector<uint16_t> v(size_t(d.layers) * d.hc_n());
  for (uint32_t i = 0; i < st_.size(); ++i) {
    const uint32_t first = model_.placement.first(i), n = model_.placement.count(i);
    st(i).imm.copy(v.data() + size_t(first) * d.hc_n(),
                   static_cast<const uint8_t*>(taps_[i]->ptr()) + size_t(first) * d.hc_n() * 2, size_t(n) * d.hc_n() * 2);
  }
  return v;
}

std::vector<float> Qwen4ExpEngine::read_debug_router() {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (!taps_[0])
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: no router tap (needs debug_tap)");
  std::vector<float> v(size_t(d.layers) * d.router_n());
  for (uint32_t i = 0; i < st_.size(); ++i) {
    const uint32_t first = model_.placement.first(i), n = model_.placement.count(i);
    st(i).imm.copy(v.data() + size_t(first) * d.router_n(),
                   static_cast<const uint8_t*>(taps_[i]->ptr()) + tap_router_at(d) + size_t(first) * d.router_n() * 4,
                   size_t(n) * d.router_n() * 4);
  }
  return v;
}

std::vector<uint32_t> Qwen4ExpEngine::read_routes() {
  const model::Qwen4ExpDesc& d = model_.desc;
  std::vector<uint32_t> v(size_t(d.layers) * kRouteWords);
  for (uint32_t l = 0; l < d.layers; ++l) {   // row 0 of each layer's rows (the scratch's stride: 1, or 4 with the head)
    Stage& s = st(model_.placement.device_of(l));
    s.imm.copy(v.data() + size_t(l) * kRouteWords,
               static_cast<const uint8_t*>(s.buffers.routes.ptr()) + s.buffers.route_off(l), size_t(kRouteWords) * 4);
  }
  return v;
}

uint32_t Qwen4ExpEngine::read_step_misses() {
  const std::vector<uint32_t> routes = read_routes();
  uint32_t n = 0;
  for (uint32_t i = 0; i < st_.size(); ++i) n += step_misses(st(i).imm, model_.parts[i], model_.desc, routes);
  return n;
}

std::vector<uint32_t> Qwen4ExpEngine::read_selection(uint32_t layer) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers || !d.is_qsa(layer)) throw std::out_of_range("read_selection: layer " + std::to_string(layer) + " is not a QSA layer");
  const uint32_t qi = d.qsa_before(layer), dev = model_.placement.device_of(layer);
  std::vector<uint32_t> row(kListRow);
  if (injected_)
    std::memcpy(row.data(), static_cast<const uint8_t*>(inj_rows_[dev]->ptr()) + list_at(qi), size_t(kListRow) * 4);
  else
    st(dev).imm.copy(row.data(), static_cast<const uint8_t*>(st(dev).buffers.list.ptr()) + st(dev).buffers.list_off(qi),
                     size_t(kListRow) * 4);
  const uint32_t c = std::min(row[kCountWord], kListMax);
  std::vector<uint32_t> out(row.begin(), row.begin() + c);
  out.push_back(row[kCountWord]);
  return out;
}

std::vector<float> Qwen4ExpEngine::read_selection_diag() {
  const model::Qwen4ExpDesc& d = model_.desc;
  const uint32_t nq = d.qsa_before(d.layers);
  std::vector<float> v(size_t(nq) * 2, 0.0f);
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (!d.is_qsa(l)) continue;
    const uint32_t qi = d.qsa_before(l), dev = model_.placement.device_of(l);
    st(dev).imm.copy(v.data() + size_t(qi) * 2,
                     static_cast<const uint8_t*>(st(dev).buffers.diag.ptr()) + st(dev).buffers.diag_off(qi), 8);
  }
  return v;
}

std::vector<float> Qwen4ExpEngine::read_last_qsa_scores() {
  const model::Qwen4ExpDesc& d = model_.desc;
  uint32_t last = d.layers;
  for (uint32_t l = 0; l < d.layers; ++l)
    if (d.is_qsa(l)) last = l;
  if (last == d.layers) throw std::out_of_range("read_last_qsa_scores: no QSA layer is loaded");
  std::vector<float> v(max_len_ / d.idx_compress);
  st(model_.placement.device_of(last)).imm.copy(v.data(), st(model_.placement.device_of(last)).buffers.scores.ptr(),
                                                v.size() * 4);
  return v;
}

std::vector<uint64_t> Qwen4ExpEngine::read_ple_ids() {
  Stage& s = st(model_.placement.device_of(model_.desc.ple_layer));
  std::vector<uint64_t> v(model_.desc.ple_heads);
  s.imm.copy(v.data(), s.buffers.ple_ids.ptr(), v.size() * 8);
  return v;
}

std::vector<float> Qwen4ExpEngine::read_logits() {
  Stage& s = st(uint32_t(st_.size()) - 1);
  std::vector<float> v(model_.desc.vocab);
  s.imm.copy(v.data(), s.buffers.logits.ptr(), v.size() * 4);
  return v;
}
void Qwen4ExpEngine::read_logits_into(float* host) {
  Stage& s = st(uint32_t(st_.size()) - 1);
  s.imm.copy(host, s.buffers.logits.ptr(), size_t(model_.desc.vocab) * 4);
}

std::vector<uint16_t> Qwen4ExpEngine::read_kv(uint32_t layer, uint32_t first, uint32_t count, bool v) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers || !d.is_qsa(layer)) throw std::out_of_range("read_kv: layer " + std::to_string(layer));
  if (size_t(first) + count > max_len_) throw std::out_of_range("read_kv: past max_len");
  Stage& s = st(model_.placement.device_of(layer));
  const uint8_t* base = static_cast<const uint8_t*>(v ? s.buffers.v_layer(layer) : s.buffers.k_layer(layer));
  std::vector<uint16_t> out(size_t(count) * kv_row_bytes(d) / 2);
  s.imm.copy(out.data(), base + size_t(first) * kv_row_bytes(d), out.size() * 2);
  return out;
}

std::vector<uint16_t> Qwen4ExpEngine::read_idx_keys(uint32_t layer, uint32_t first_block, uint32_t count) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers || !d.is_qsa(layer)) throw std::out_of_range("read_idx_keys: layer " + std::to_string(layer));
  if (size_t(first_block) + count > max_len_ / d.idx_compress) throw std::out_of_range("read_idx_keys: past max_len");
  Stage& s = st(model_.placement.device_of(layer));
  std::vector<uint16_t> out(size_t(count) * idx_key_slot_bytes(d) / 2);   // the packed-key slots
  s.imm.copy(out.data(), static_cast<const uint8_t*>(s.buffers.idx_keys_layer(layer)) + size_t(first_block) * idx_key_slot_bytes(d),
             out.size() * 2);
  return out;
}

std::vector<uint8_t> Qwen4ExpEngine::read_layer_state(uint32_t layer) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers) throw std::out_of_range("read_layer_state: layer " + std::to_string(layer));
  flush_gdn();   // the committed GDN state
  Stage& s = st(model_.placement.device_of(layer));
  const Qwen4ExpBuffers& b = s.buffers;
  std::vector<uint8_t> out;
  const auto append = [&](const void* p, size_t n) {
    const size_t at0 = out.size();
    out.resize(at0 + n);
    s.imm.copy(out.data() + at0, p, n);
  };
  if (d.is_qsa(layer)) {
    append(b.k_layer(layer), size_t(max_len_) * kv_row_bytes(d) * 2);   // K then V
    if (d.kv8) append(b.k_scale_layer(layer), size_t(max_len_) * kv_scale_row_bytes(d) * 2);   // their scales
    append(b.idx_keys_layer(layer), size_t(max_len_ / d.idx_compress) * idx_key_slot_bytes(d));
    append(b.tail_layer(layer), size_t(kIdxTail) * d.idx_dim * 2);
  } else {
    append(b.gdn_state_layer(layer), gdn_state_bytes_per_layer(d));
    append(b.conv_ring_layer(layer), conv_ring_bytes_per_layer(d));
  }
  if (layer == d.ple_layer) append(b.ple.ptr(), ple_state_bytes(d));
  return out;
}

MemoryComponents Qwen4ExpEngine::memory_use(uint32_t dev) const {
  // every allocation of the engine is in a paired buffers struct or says why not.
  static_assert(gs::buffers_problem<l0::Mem, Qwen4ExpEngine>().empty(), gs::buffers_problem<l0::Mem, Qwen4ExpEngine>());
  const loader::Q4DevicePart& P = model_.parts.at(dev);
  const Qwen4ExpBuffers& b = st(dev).buffers;
  MemoryComponents c;
  c.model = P.bytes + P.rope_bytes;
  c.kv = b.bytes(gs::Group::Kv);
  c.decode_state = b.bytes(gs::Group::State) + b.bytes(gs::Group::Scratch) + (taps_[dev] ? taps_[dev]->size() : 0) +
                   (link_ ? link_->bytes(dev) : 0);
  if (mtp_ && dev + 1 == st_.size()) {   // the head's KV and keys in kv, the rest in decode state (plan())
    c.kv += mtp_->bytes(gs::Group::Kv);
    c.decode_state += mtp_->bytes(gs::Group::State) + mtp_->bytes(gs::Group::Scratch);
  }
  c.prefill_scratch = dev < pf_dev_bytes_.size() ? pf_dev_bytes_[dev] : 0;   // after prepare_prefill
  return c;
}

// --- prefix-cache snapshots ------------------------------------------------------------------------------
void Qwen4ExpEngine::settle_all(const char* what) {
  if (pf_settle_ && !pf_shadow_ && !pf_settle_())
    throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpEngine::") + what + ": a prefill list is still "
                             "running after " + std::to_string(opt_.prefill_timeout_ms) + " ms");
  for (uint32_t i = 0; i < st_.size(); ++i)
    if (!settle(i))
      throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpEngine::") + what + ": device " +
                               std::to_string(i) + "'s last step is still running after " +
                               std::to_string(opt_.timeout_ms) + " ms");
}

uint8_t* Qwen4ExpEngine::snap_ptr(const SnapRun& r) const {
  // GdnState is gdn_state, always (the rows a commit left are replayed into it first - save_state flushes);
  // MtpHidden is hh (row 0: R_{pos-1}).
  const l0::Mem* m = snap_mem(st(r.device).buffers, r.device + 1 == st_.size() ? mtp_.get() : nullptr, r.tensor);
  contract_assert(m != nullptr);                       // the head's runs: with it, on the last device
  contract_assert(r.offset + r.bytes <= m->size());   // a snapshot run within its allocation
  return static_cast<uint8_t*>(m->ptr()) + r.offset;
}

size_t Qwen4ExpEngine::state_bytes() const { return state_snapshot_bytes(model_.desc, mtp()); }
size_t Qwen4ExpEngine::kv_bytes(uint32_t n_pos) const { return kv_snapshot_bytes(model_.desc, 0, n_pos, mtp()); }

void Qwen4ExpEngine::save_state(void* host) {
  settle_all("save_state");
  if (verify_k_ != kNoVerify)
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpEngine::save_state: a verify is pending its commit");
  flush_gdn();
  auto* h = static_cast<uint8_t*>(host);
  const uint32_t eos = model_.desc.ple_eos;
  const uint8_t* shadow = pf_shadow_;   // inside a two-card block hook: device 0's runs, in this order
  for (const SnapRun& r : state_runs(model_.desc, model_.placement, pos(), mtp())) {
    if (r.pad || r.zero) {
      std::memset(h, 0, r.bytes);   // positions before 0 / filler: a cold run's history
      if (r.zero && r.tensor == SnapTensor::PleIds) std::memcpy(h, &eos, 4);   // q4_ple_gather reads EOS there
    } else if (shadow && r.device == 0) {
      std::memcpy(h, shadow, r.bytes);
      shadow += r.bytes;
    } else {
      st(r.device).imm.copy(h, snap_ptr(r), r.bytes);
    }
    h += r.bytes;
  }
}

void Qwen4ExpEngine::load_state(const void* host, uint32_t p) {
  if (broken_) reset();   // a failed hand-off: the restore below rewrites what the session reads
  settle_all("load_state");
  // The GDN state goes into gdn_state with no committed rows over it.
  for (auto& s : st_) s->ctl->gdn_pend = 0;
  verify_k_ = kNoVerify;
  const auto* h = static_cast<const uint8_t*>(host);
  for (const SnapRun& r : state_runs(model_.desc, model_.placement, p, mtp())) {
    if (!r.pad) st(r.device).imm.copy(snap_ptr(r), h, r.bytes);
    h += r.bytes;
  }
  for (auto& s : st_) {
    s->ctl->pos = p;
    s->ctl->n_active = 0;
  }
}

void Qwen4ExpEngine::save_kv(uint32_t begin, uint32_t end, void* host) {
  settle_all("save_kv");
  auto* h = static_cast<uint8_t*>(host);
  for (const SnapRun& r : kv_runs(model_.desc, model_.placement, max_len_, begin, end, mtp())) {
    st(r.device).imm.copy(h, snap_ptr(r), r.bytes);
    h += r.bytes;
  }
}

void Qwen4ExpEngine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  settle_all("load_kv");
  const auto* h = static_cast<const uint8_t*>(host);
  for (const SnapRun& r : kv_runs(model_.desc, model_.placement, max_len_, begin, end, mtp())) {
    st(r.device).imm.copy(snap_ptr(r), h, r.bytes);
    h += r.bytes;
  }
}

std::string Qwen4ExpEngine::memory_line() const {
  std::string s;
  for (uint32_t i = 0; i < st_.size(); ++i) {
    const std::string label = st_.size() > 1 ? "memory, device " + std::to_string(i) : std::string("memory");
    s += (i ? "\n" : "") + format_memory(label.c_str(), memory_use(i), st(i).ctx.memory_bytes());
  }
  // The expert tier: the routed experts in VRAM per device and the pinned host bytes.
  const loader::Q4LoadedModel& m = model();
  if (!m.tier.all()) {
    s += "\nexperts:";
    for (const loader::Q4DevicePart& P : m.parts) {
      uint32_t nv = 0;
      for (uint32_t l = P.first; l < P.end; ++l) nv += m.tier.n_vram(l);
      s += std::format(" device {:d} {:d} of {:d} resident (f {:.3f});", P.device, nv, (P.end - P.first) * m.desc.experts,
                       double(nv) / ((P.end - P.first) * m.desc.experts));
    }
    s += std::format(" {:.3f} GB pinned in host memory, read in place", m.mirror_bytes / 1e9);
  }
  return s;
}

// --- the MTP head - draft / verify / commit -----------------------------------------------------
void Qwen4ExpEngine::require_mtp(const char* what) const {
  if (!mtp_)
    throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpEngine::") + what +
                             ": MTP is off - load the model with its head (loader::load_qwen4exp(..., mtp = true), "
                             "b70-serve --spec mtp)");
}
Control* Qwen4ExpEngine::hctl() const { return mtp_->hctl.as<Control>(); }

uint32_t Qwen4ExpEngine::max_verify_k() const {
  const uint32_t p = pos();
  if (!mtp_ || p == 0 || p + 1 >= max_len_) return 0;
  return std::min<uint32_t>(kMaxDraft, max_len_ - p - 1);
}

void Qwen4ExpEngine::draft(uint32_t k, const std::function<uint32_t(uint32_t)>& pick,
                           const std::function<bool(uint32_t, float)>& more) {
  require_mtp("draft");
  if (broken_) throw std::runtime_error("pipeline: a hand-off failed earlier in this session; reset() first");
  const uint32_t p = pos();
  if (k == 0 || k > kMaxDraft || k > max_verify_k())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft: k " + std::to_string(k) +
                             " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) + "] at pos " +
                             std::to_string(p));
  const uint32_t last = uint32_t(st_.size()) - 1;
  Stage& L = st(last);
  for (uint32_t i = 0; i < st_.size(); ++i)
    if (!settle(i)) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft: a step is still running");
  // The chain: step i at position p - 1 + i (the head runs one position behind); step 0's R is hh row 0 (R_{p-1})
  // and its token the pending x_p; each step's argmax advances the head Control and leaves its id in cur_token[0].
  Control* h = hctl();
  h->pos = p - 1;
  h->n_active = 1;
  h->cur_token[0] = L.ctl->cur_token[0];
  draft_ids_.clear();
  for (uint32_t i = 0; i < k; ++i) {
    L.queue.execute(L.drafts[i].list, &L.fence);
    L.fence.wait();
    uint32_t d = h->out_token[0];
    if (pick) {
      d = pick(i);
      if (d >= model_.desc.vocab)
        throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft: picked id " + std::to_string(d) +
                                 " is outside the vocabulary");
      h->cur_token[0] = d;   // the next draft step's input
    }
    draft_ids_.push_back(d);
    for (auto& s : st_) s->ctl->cur_token[1 + i] = d;
    if (more) {   // the head's probability at its argmax, 1 / sum exp(l - max) (draft_prob.cl)
      float norm;
      std::memcpy(&norm, &h->draft_stat[1], 4);
      if (!more(i, 1.0f / norm)) break;
    }
  }
}

const uint32_t* Qwen4ExpEngine::verify_ids() const {
  require_mtp("verify_ids");
  return st(uint32_t(st_.size()) - 1).ctl->out_token;
}

void Qwen4ExpEngine::set_draft_input(uint32_t i, uint32_t id) {
  require_mtp("set_draft_input");
  if (i >= kMaxDraft || id >= model_.desc.vocab)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::set_draft_input: draft " + std::to_string(i) + " id " +
                             std::to_string(id));
  for (auto& s : st_) s->ctl->cur_token[1 + i] = id;
}

void Qwen4ExpEngine::verify(uint32_t k) {
  require_mtp("verify");
  const uint32_t p = pos();
  if (k > kMaxDraft || p == 0 || size_t(p) + k + 1 > max_len_)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::verify: k " + std::to_string(k) + " at pos " +
                             std::to_string(p) + " (max_verify_k() = " + std::to_string(max_verify_k()) +
                             "; pos must be >= 1 and pos + k + 1 <= max_len " + std::to_string(max_len_) + ")");
  const uint32_t last = uint32_t(st_.size()) - 1;
  Control* c = st(last).ctl;
  for (uint32_t r = 0; r <= k; ++r)
    if (c->cur_token[r] >= model_.desc.vocab)
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::verify: id " + std::to_string(c->cur_token[r]) +
                               " in row " + std::to_string(r) + " is outside the vocabulary");
  for (auto& s : st_) {
    s->ctl->n_active = k + 1;
    for (uint32_t r = 0; r <= k; ++r) s->ctl->cur_token[r] = c->cur_token[r];
  }
  // The head's KV pass over the same rows at p - 1 .. p + k - 1: row r is (hh[r], x_{p+r}).
  Control* h = hctl();
  h->pos = p - 1;
  h->n_active = k + 1;
  for (uint32_t r = 0; r <= k; ++r) h->cur_token[r] = c->cur_token[r];
  verify_pos_ = p;
  verify_k_ = k;
  last_verify_m_ = k + 1;
  if (cpu_) cpu_->before_step(k + 1);
  std::vector<CapturedStep*> lists;
  for (uint32_t i = 0; i < st_.size(); ++i)
    lists.push_back(cpu_ && cpu_->on(k + 1) ? &st(i).verify_cpu[k] : &st(i).verify[k]);
  submit(lists);
  // the lists replayed the committed rows; a second replay must not (gdn_step.cl, DEFERRED)
  for (auto& s : st_) s->ctl->gdn_pend &= ~0xFFu;
}

void Qwen4ExpEngine::commit(uint32_t j, uint32_t next_token) {
  require_mtp("commit");
  if (verify_k_ == kNoVerify || j > verify_k_)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::commit: j " + std::to_string(j) +
                             (verify_k_ == kNoVerify ? " with no verify() pending"
                                                     : " exceeds the last verify's k " + std::to_string(verify_k_)));
  // rows 0..j are what the next launch replays into the GDN state - they sit in the parity the verify wrote,
  // the other one (gdn_step.cl, DEFERRED). Row j's pre-mixer H (hh row 1 + j) is the next iteration's R_{pos-1}.
  for (auto& s : st_) {
    s->ctl->gdn_pend = (j + 1) | ((((s->ctl->gdn_pend >> 8) & 1u) ^ 1u) << 8);
    s->ctl->pos = verify_pos_ + j + 1;
    s->ctl->n_active = 1;
    s->ctl->cur_token[0] = next_token;
  }
  const size_t row = size_t(model_.desc.hc_n()) * 2;
  st(uint32_t(st_.size()) - 1).imm.copy(mtp_->hh_row(0), mtp_->hh_row(1 + j), row);
  verify_k_ = kNoVerify;
}

void Qwen4ExpEngine::mtp_step1() {
  if (pos() == 0) {
    // No R_{-1}: the plain list, which reads and writes gdn_state (no committed rows at pos 0 - reset() and
    // load_state() both leave none), then its pre-mixer H (the final mixer's combine materialised it in b.H) into hh
    // row 0.
    step_once();
    Stage& L = st(uint32_t(st_.size()) - 1);
    L.imm.copy(mtp_->hh_row(0), L.buffers.H.ptr(), size_t(model_.desc.hc_n()) * 2);
    return;
  }
  verify(0);
  commit(0, verify_ids()[0]);
}

void Qwen4ExpEngine::flush_gdn() {
  if (!mtp_ || (st(0).ctl->gdn_pend & 0xFFu) == 0) return;
  for (auto& s : st_) {
    const uint32_t n = s->ctl->n_active;
    s->ctl->n_active = 0;   // the flush list replays and stores only
    s->queue.execute(s->flush->list, &s->fence);
    s->fence.wait();
    s->ctl->gdn_pend &= ~0xFFu;
    s->ctl->n_active = n;
  }
}

void Qwen4ExpEngine::read_logits_into(float* host, uint32_t rows) {
  if (rows == 0 || rows > st(uint32_t(st_.size()) - 1).buffers.rows)
    throw std::out_of_range("read_logits_into: " + std::to_string(rows) + " rows");
  Stage& s = st(uint32_t(st_.size()) - 1);
  s.imm.copy(host, s.buffers.logits.ptr(), size_t(rows) * model_.desc.vocab * 4);
}

void Qwen4ExpEngine::read_draft_logits_into(float* host, uint32_t i) {
  require_mtp("read_draft_logits_into");
  if (i >= kMaxDraft) throw std::out_of_range("read_draft_logits_into: draft " + std::to_string(i));
  st(uint32_t(st_.size()) - 1).imm.copy(host, static_cast<const uint8_t*>(mtp_->logits.ptr()) +
                                                    size_t(i) * model_.desc.vocab * 4,
                                        size_t(model_.desc.vocab) * 4);
}

float* Qwen4ExpEngine::host_rows(size_t floats) {
  if (!host_rows_ || host_rows_->size() < floats * 4)
    host_rows_ = std::make_unique<l0::Mem>(st(uint32_t(st_.size()) - 1).ctx, l0::MemKind::Host, floats * 4);
  return host_rows_->as<float>();
}

std::vector<uint32_t> Qwen4ExpEngine::read_verify_routes() {
  require_mtp("read_verify_routes");
  const model::Qwen4ExpDesc& d = model_.desc;
  const uint32_t M = last_verify_m_;
  if (M == 0) throw std::runtime_error("read_verify_routes before the first verify");
  std::vector<uint32_t> v(size_t(d.layers) * M * kRouteWords);
  for (uint32_t l = 0; l < d.layers; ++l) {
    Stage& s = st(model_.placement.device_of(l));
    s.imm.copy(v.data() + size_t(l) * M * kRouteWords,
               static_cast<const uint8_t*>(s.buffers.routes.ptr()) + s.buffers.route_off(l), size_t(M) * kRouteWords * 4);
  }
  return v;
}

std::vector<uint32_t> Qwen4ExpEngine::read_verify_selection(uint32_t layer, uint32_t r) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers || !d.is_qsa(layer))
    throw std::out_of_range("read_verify_selection: layer " + std::to_string(layer) + " is not a QSA layer");
  Stage& s = st(model_.placement.device_of(layer));
  if (r >= s.buffers.rows) throw std::out_of_range("read_verify_selection: row " + std::to_string(r));
  std::vector<uint32_t> row(kListRow);
  s.imm.copy(row.data(),
             static_cast<const uint8_t*>(s.buffers.list.ptr()) + s.buffers.list_off(d.qsa_before(layer)) +
                 size_t(r) * kListRow * 4,
             size_t(kListRow) * 4);
  const uint32_t c = std::min(row[kCountWord], kListMax);
  std::vector<uint32_t> out(row.begin(), row.begin() + c);
  out.push_back(row[kCountWord]);
  return out;
}

std::vector<float> Qwen4ExpEngine::read_gdn_state(uint32_t layer) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers || d.is_qsa(layer)) throw std::out_of_range("read_gdn_state: layer " + std::to_string(layer));
  settle_all("read_gdn_state");
  flush_gdn();
  Stage& s = st(model_.placement.device_of(layer));
  std::vector<float> v(gdn_state_bytes_per_layer(d) / 4);
  s.imm.copy(v.data(), s.buffers.gdn_state_layer(layer), v.size() * 4);
  return v;
}

std::vector<uint32_t> Qwen4ExpEngine::read_draft_selection() {
  require_mtp("read_draft_selection");
  std::vector<uint32_t> row(kListRow);
  st(uint32_t(st_.size()) - 1).imm.copy(row.data(), mtp_->list.ptr(), size_t(kListRow) * 4);
  const uint32_t c = std::min(row[kCountWord], kListMax);
  std::vector<uint32_t> out(row.begin(), row.begin() + c);
  out.push_back(row[kCountWord]);
  return out;
}

std::vector<uint32_t> Qwen4ExpEngine::read_draft_routes(uint32_t i) {
  require_mtp("read_draft_routes");
  if (i >= kMaxDraft) throw std::out_of_range("read_draft_routes: draft " + std::to_string(i));
  std::vector<uint32_t> v(kRouteWords);
  st(uint32_t(st_.size()) - 1).imm.copy(v.data(), static_cast<const uint8_t*>(mtp_->routes.ptr()) + size_t(i) * kRouteWords * 4,
                                        size_t(kRouteWords) * 4);
  return v;
}

std::vector<uint16_t> Qwen4ExpEngine::read_mtp_R() {
  require_mtp("read_mtp_R");
  std::vector<uint16_t> v(model_.desc.hc_n());
  st(uint32_t(st_.size()) - 1).imm.copy(v.data(), mtp_->hh_row(0), v.size() * 2);
  return v;
}

void Qwen4ExpEngine::write_mtp_R(const std::vector<uint16_t>& R) {
  require_mtp("write_mtp_R");
  if (R.size() != model_.desc.hc_n()) throw std::invalid_argument("write_mtp_R: R is not [10240]");
  st(uint32_t(st_.size()) - 1).imm.copy(mtp_->hh_row(0), R.data(), R.size() * 2);
}

std::vector<uint16_t> Qwen4ExpEngine::read_draft_H() {
  require_mtp("read_draft_H");
  Stage& s = st(uint32_t(st_.size()) - 1);
  std::vector<uint16_t> v(model_.desc.hc_n());
  s.imm.copy(v.data(), s.buffers.H.ptr(), v.size() * 2);
  return v;
}

size_t Qwen4ExpEngine::verify_list_launches(uint32_t M) const {
  require_mtp("verify_list_launches");
  if (M == 0 || M > kVerifyRows) throw std::out_of_range("verify_list_launches: M " + std::to_string(M));
  size_t n = 0;
  for (uint32_t i = 0; i < st_.size(); ++i) n += st(i).verify[M - 1].kernel_count;
  return n;
}
size_t Qwen4ExpEngine::draft_list_launches(uint32_t i) const {
  require_mtp("draft_list_launches");
  return st(uint32_t(st_.size()) - 1).drafts.at(i).kernel_count;
}

std::vector<uint16_t> Qwen4ExpEngine::read_mtp_kv(uint32_t first, uint32_t count, bool v) {
  require_mtp("read_mtp_kv");
  if (size_t(first) + count > max_len_) throw std::out_of_range("read_mtp_kv: past max_len");
  const size_t row = kv_row_bytes(model_.desc);
  std::vector<uint16_t> out(size_t(count) * row / 2);
  st(uint32_t(st_.size()) - 1).imm.copy(out.data(), static_cast<const uint8_t*>(v ? mtp_->v() : mtp_->k()) + first * row,
                                        count * row);
  return out;
}

std::vector<uint16_t> Qwen4ExpEngine::read_mtp_idx_keys(uint32_t first_block, uint32_t count) {
  require_mtp("read_mtp_idx_keys");
  const model::Qwen4ExpDesc& d = model_.desc;
  if (size_t(first_block) + count > max_len_ / d.idx_compress) throw std::out_of_range("read_mtp_idx_keys: past max_len");
  std::vector<uint16_t> out(size_t(count) * idx_key_slot_bytes(d) / 2);
  st(uint32_t(st_.size()) - 1).imm.copy(out.data(), static_cast<const uint8_t*>(mtp_->idx_keys.ptr()) +
                                                    size_t(first_block) * idx_key_slot_bytes(d),
                                        out.size() * 2);
  return out;
}

}  // namespace runtime::qwen4exp
