#include "runtime/qwen4exp/qwen4exp_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <fstream>
#include <stdexcept>
#include <utility>

#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/error.h"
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
  // `spec`: the verify rows (`rows`: the head's 16-row list's, the drafter's 4) and the GDN pending rows
  Stage(l0::Context& c, const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev, uint32_t max_len,
        bool spec, uint32_t rows)
      : ctx(c), buffers(c, d, p, dev, max_len, spec, nullptr, rows), queue(c), fence(queue),
        imm(l0::CmdList::immediate(c)),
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
  // The 16-row verify list, the 8-row ones (M = 5..8: eight[M - 5]) and their commit list, and the host Controls the
  // commit list reads (the main model's; the head's on the last device).
  std::optional<CapturedStep> wide, wide_cpu, wide_commit;
  std::vector<CapturedStep> eight, eight_cpu;
  std::unique_ptr<l0::Mem> commit_ctl, commit_hctl;
};

Qwen4ExpEngine::Stage& Qwen4ExpEngine::st(uint32_t dev) const {
  if (dev >= q().st.size())
    throw std::out_of_range("runtime::qwen4exp::Qwen4ExpEngine: device " + std::to_string(dev) + " of " +
                            std::to_string(q().st.size()));
  return *q().st[dev];
}

Qwen4ExpEngine::Qwen4ExpEngine(std::vector<l0::Context*> devices, loader::Q4LoadedModel model, uint32_t max_len,
                               bool debug_tap, const PipelineOptions& opt, const CaptureOptions& cap,
                               CpuExperts::Mode cpu_experts, TapDrafter* drafter)
    : model_(std::move(model)), max_len_(max_len), opt_(opt), cap_(cap), drafter_(drafter) {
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
  const uint32_t seqs = d.seqs;
  if (seqs == 0) throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpEngine: desc.seqs must be >= 1");
  if (drafter_ && (mtp || seqs > 1))
    throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpEngine: the DFlash drafter serves one request in place of "
                                "the MTP head (load without the head, desc.seqs 1)");
  const bool spec = mtp || drafter_;
  const uint32_t spec_rows = mtp ? kWideRows : kDfRows;
  for (uint32_t i = 0; i < p.devices; ++i) {
    taps_.push_back(debug_tap ? std::make_unique<l0::Mem>(*devices[i], l0::MemKind::Device, tap_bytes(d)) : nullptr);
    inj_rows_.push_back(nullptr);
  }
  // each request built in turn as the selected one (request 0 selected last)
  for (seq_ = 0; seq_ < seqs; ++seq_) {
    seqs_.push_back(std::make_unique<Seq>());
    for (uint32_t i = 0; i < p.devices; ++i)
      q().st.push_back(std::make_unique<Stage>(*devices[i], d, p, i, max_len, spec, spec_rows));
    q().pending.assign(p.devices, false);
    if (model_.ple_reader) {   // --n-gram-location ssd: the request's staging rows, bound by its lists' gathers
      const uint32_t pd = p.device_of(d.ple_layer);
      q().ple = std::make_unique<Q4PleStage>(*devices[pd], *model_.ple_reader, d, st(pd).buffers.rows);
      q().ple_ready = std::make_unique<l0::SyncEvent>(*devices[pd], std::vector<const l0::Context*>{devices[pd]});
      st(pd).buffers.ple_stage = q().ple->rows();
      st(pd).buffers.ple_ready = q().ple_ready->handle();
    }
    if (p.devices == 2) {
      q().link = std::make_unique<PipelineLink>(*devices[0], *devices[1], landing_layout_rows(d, spec ? spec_rows : kM));
      q().binding = q().link->binding();
    }
    if (seq_ == 0) {
      ple_init();
      expert_check();
      if (cpu_experts == CpuExperts::Mode::All && !CpuExperts::has_host_experts(model_))   // asked for by name
        std::fprintf(stderr, "experts: every routed expert is on the cards, so there is nothing for the CPU to compute "
                     "(--host-experts cpu has no effect)\n");
    } else {
      ple_consts();   // the request's own scratch
    }
    if (cpu_experts != CpuExperts::Mode::Off && CpuExperts::has_host_experts(model_))
      q().cpu = std::make_unique<CpuExperts>(devices, model_, cpu_experts, seq_ ? seqs_[0]->cpu.get() : nullptr);
    for (uint32_t i = 0; i < p.devices; ++i) {
      st(i).step.emplace(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, q().link ? &q().binding : nullptr,
                               taps_[i].get(), nullptr));
      if (q().cpu) {
        ListSpec ls;
        ls.cpu = q().cpu.get();
        ls.card = i;
        st(i).step_cpu.emplace(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, q().link ? &q().binding : nullptr,
                                     taps_[i].get(), nullptr, ls));
      }
    }
    if (mtp) {
      const uint32_t last = p.devices - 1;
      q().mtp = std::make_unique<Qwen4ExpMtpBuffers>(st(last).ctx, d, max_len, kWideRows);
      q().mtp_bind.bufs = q().mtp.get();
      q().mtp_bind.embed = model_.parts[0].embed->ptr();   // the table in host RAM
      for (uint32_t i = 0; i < p.devices; ++i)
        for (uint32_t M = 1; M <= kVerifyRows; ++M) {
          ListSpec ls;
          ls.kind = ListKind::Verify;
          ls.M = M;
          ls.opt = cap_;
          st(i).verify.push_back(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, q().link ? &q().binding : nullptr,
                                       nullptr, nullptr, ls, &q().mtp_bind));
          if (q().cpu) {
            ls.cpu = q().cpu.get();
            ls.card = i;
            st(i).verify_cpu.push_back(build(st(i).ctx, model_, model_.parts[i], st(i).buffers,
                                             q().link ? &q().binding : nullptr, nullptr, nullptr, ls, &q().mtp_bind));
          }
        }
      for (uint32_t i = 0; i < p.devices; ++i) {
        ListSpec ls;
        ls.kind = ListKind::GdnFlush;
        st(i).flush.emplace(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, nullptr, nullptr, nullptr, ls));
      }
      // The 16-row verify list, where its binaries are built (B70_VERIFY_M8): one marker names the block.
      wide_ = std::ifstream(kernels::path(kernels::qwen4exp::wide_qsa_variant())).good();
      for (uint32_t i = 0; wide_ && i < p.devices; ++i) {
        ListSpec ls;
        ls.kind = ListKind::Wide;
        ls.M = kWideRows;
        ls.opt = cap_;
        st(i).wide.emplace(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, q().link ? &q().binding : nullptr, nullptr,
                                 nullptr, ls, &q().mtp_bind));
        if (q().cpu) {
          ls.cpu = q().cpu.get();
          ls.card = i;
          st(i).wide_cpu.emplace(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, q().link ? &q().binding : nullptr,
                                       nullptr, nullptr, ls, &q().mtp_bind));
        }
      }
      for (uint32_t s = 0; s < kMaxDraft; ++s) {
        ListSpec ls;
        ls.kind = ListKind::Draft;
        ls.draft = s;
        ls.select = s == 0;   // steps 1.. reuse step 0's selection
        st(last).drafts.push_back(build(st(last).ctx, model_, model_.parts[last], st(last).buffers, nullptr, nullptr,
                                        nullptr, ls, &q().mtp_bind));
      }
    }
    if (drafter_) {   // the tap verify lists at M = 1..4 (no head's KV pass) and the GDN flush lists
      for (uint32_t i = 0; i < p.devices; ++i)
        for (uint32_t M = 1; M <= kVerifyRows; ++M) {
          ListSpec ls;
          ls.kind = ListKind::Verify;
          ls.M = M;
          ls.opt = cap_;
          ls.df_taps = drafter_->taps().ptr();
          ls.df_layers = &drafter_->tap_layers();
          st(i).verify.push_back(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, q().link ? &q().binding : nullptr,
                                       nullptr, nullptr, ls));
          if (q().cpu) {
            ls.cpu = q().cpu.get();
            ls.card = i;
            st(i).verify_cpu.push_back(build(st(i).ctx, model_, model_.parts[i], st(i).buffers,
                                             q().link ? &q().binding : nullptr, nullptr, nullptr, ls));
          }
        }
      for (uint32_t i = 0; i < p.devices; ++i) {
        ListSpec ls;
        ls.kind = ListKind::GdnFlush;
        st(i).flush.emplace(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, nullptr, nullptr, nullptr, ls));
      }
      df_staging_ = std::make_unique<l0::Mem>(st(p.devices - 1).ctx, l0::MemKind::Device,
                                              df_staging_bytes(d.hidden, uint32_t(drafter_->tap_layers().size()),
                                                               drafter_->window()));
    }
    // The 8-row verify lists at M = 5..8 (the drafter's 4..7 drafts; with the head for its tests only:
    // CaptureOptions::eight_rows), where their binaries are built (B70_VERIFY_M8): one marker names the block.
    eight_ = (drafter_ || (mtp && cap_.eight_rows)) &&
             std::ifstream(kernels::path(kernels::qwen4exp::wide_qsa_variant(kDfRows))).good();
    for (uint32_t i = 0; eight_ && i < p.devices; ++i)
      for (uint32_t M = kVerifyRows + 1; M <= kDfRows; ++M) {
        ListSpec ls;
        ls.kind = ListKind::Wide;
        ls.M = M;
        ls.opt = cap_;
        if (drafter_) {
          ls.df_taps = drafter_->taps().ptr();
          ls.df_layers = &drafter_->tap_layers();
        }
        const MtpBinding* hb = mtp ? &q().mtp_bind : nullptr;
        st(i).eight.push_back(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, q().link ? &q().binding : nullptr,
                                    nullptr, nullptr, ls, hb));
        if (q().cpu) {
          ls.cpu = q().cpu.get();
          ls.card = i;
          st(i).eight_cpu.push_back(build(st(i).ctx, model_, model_.parts[i], st(i).buffers,
                                          q().link ? &q().binding : nullptr, nullptr, nullptr, ls, hb));
        }
      }
    // the wide-form lists' commit list
    for (uint32_t i = 0; (wide_ || eight_) && i < p.devices; ++i) {
      st(i).commit_ctl = std::make_unique<l0::Mem>(st(i).ctx, l0::MemKind::Host, sizeof(Control));
      if (mtp && i + 1 == p.devices)
        st(i).commit_hctl = std::make_unique<l0::Mem>(st(i).ctx, l0::MemKind::Host, sizeof(Control));
      std::memset(st(i).commit_ctl->ptr(), 0, sizeof(Control));
      if (st(i).commit_hctl) std::memset(st(i).commit_hctl->ptr(), 0, sizeof(Control));
      ListSpec cs;
      cs.kind = ListKind::WideCommit;
      cs.commit_ctl = st(i).commit_ctl->ptr();
      cs.commit_hctl = st(i).commit_hctl ? st(i).commit_hctl->ptr() : nullptr;
      st(i).wide_commit.emplace(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, nullptr, nullptr, nullptr, cs,
                                      mtp ? &q().mtp_bind : nullptr));
    }
    reset();
  }
  seq_ = 0;
}

thread_local const Qwen4ExpEngine* Qwen4ExpEngine::bound_engine_ = nullptr;
thread_local uint32_t Qwen4ExpEngine::bound_seq_ = 0;
thread_local const Qwen4ExpEngine* Qwen4ExpEngine::prefilling_ = nullptr;

void Qwen4ExpEngine::bind(uint32_t seq) {
  if (seq >= seqs_.size())
    throw std::out_of_range("runtime::qwen4exp::Qwen4ExpEngine::bind: request " + std::to_string(seq) + " of " +
                            std::to_string(seqs_.size()));
  bound_engine_ = this;
  bound_seq_ = seq;
}

void Qwen4ExpEngine::select(uint32_t seq) {
  if (seq >= seqs_.size())
    throw std::out_of_range("runtime::qwen4exp::Qwen4ExpEngine::select: request " + std::to_string(seq) + " of " +
                            std::to_string(seqs_.size()));
  seq_ = seq;
}

Qwen4ExpEngine::~Qwen4ExpEngine() {
  for (uint32_t i = 0; i < q().st.size(); ++i) {   // never free buffers under a running list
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
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the n-gram table was pinned for device " +
                             std::to_string(model_.ple_device) + " but the PLE layer lives on device " + std::to_string(dev));
  Stage& s = st(dev);
  ple_consts();
  // q4_ple_check: one lane per 2 MiB page of every range (q[0..15], s[0..15]), the loader's order; --n-gram-location ssd
  // pins no q range (none of its pages, ptrs' q entries 0)
  const loader::Q4PleTable& t = model_.ple;
  const uint32_t H = uint32_t(t.s.size()), ranges = 2 * H;
  std::vector<uint32_t> first(ranges + 1, 0);
  for (uint32_t r = 0; r < ranges; ++r) {
    const l0::Mem* m = r < H ? (t.q.empty() ? nullptr : t.q[r].get()) : t.s[r - H].get();
    uint64_t pages = 0;
    while (m && pages * loader::kQ4PlePage + 8 <= m->size()) ++pages;
    first[r + 1] = first[r] + uint32_t(pages);
  }
  const uint32_t pages = first[ranges];
  if (pages != t.page_words.size())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the n-gram table records " +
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
                               " (" + (r < H ? "q" : "s") + "[" + std::to_string(r % H) + "]) page " +
                               std::to_string(g - first[r]) + " as a different word than the loader wrote - an aliased "
                               "or unmapped pinned page (the xe hazard)");
    }
  ple_pages_checked_ = pages;
}

void Qwen4ExpEngine::ple_consts() {
  const model::Qwen4ExpDesc& d = model_.desc;
  Stage& s = st(model_.placement.device_of(d.ple_layer));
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
}

// The expert tier's table form: on each device, the loader's sampled block words read through the table the MoE
// launches bind (q4_expert_check, with their host indirect-access flag), held to the checkpoint's.
// B70_Q4_EXPERT_CHECK=off skips it (tests only: the two-card O1 must not have the check's flagged kernel make device
// 1's mirrors resident before its lists run, or it could not catch a _TBL launch without the flag).
void Qwen4ExpEngine::expert_check() {
  if (const char* v = std::getenv("B70_Q4_EXPERT_CHECK"); v && std::string(v) == "off") return;
  const auto t0 = std::chrono::steady_clock::now();
  const model::Qwen4ExpDesc& d = model_.desc;
  for (uint32_t i = 0; i < q().st.size(); ++i) {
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
  if (!q().pending[dev]) return true;
  if (st(dev).fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull)) q().pending[dev] = false;
  return !q().pending[dev];
}

l0::Context& Qwen4ExpEngine::stage_ctx(uint32_t dev) const { return st(dev).ctx; }
Qwen4ExpBuffers& Qwen4ExpEngine::stage_buffers(uint32_t dev) const { return st(dev).buffers; }
Control* Qwen4ExpEngine::stage_control(uint32_t dev) const { return st(dev).ctl; }
l0::CmdList& Qwen4ExpEngine::stage_imm(uint32_t dev) const { return st(dev).imm; }

void Qwen4ExpEngine::reset_to_load() {
  reset();
  if (pf_unlend_) pf_unlend_();
}

void Qwen4ExpEngine::reset() {
  const std::shared_lock running(run_mu_);   // not under another request's prefill
  // a prefill list waiting on a hand-off that will not come is released first (pf_settle_ is set by
  // prepare_prefill; b70_qwen4exp_prefill's) - the buffers below are not touched under a running list.
  if (pf_settle_ && !pf_settle_())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::reset: a prefill list is still running after " +
                             std::to_string(opt_.prefill_timeout_ms) + " ms");
  for (uint32_t i = 0; i < q().st.size(); ++i)
    if (!settle(i))
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::reset: device " + std::to_string(i) +
                               "'s last step is still running after " + std::to_string(opt_.timeout_ms) + " ms");
  for (uint32_t i = 0; i < q().st.size(); ++i) st(i).buffers.zero(st(i).imm);
  if (q().cpu) q().cpu->reset();
  if (q().link) q().link->zero(st(1).imm);
  if (q().mtp) q().mtp->zero(st(uint32_t(q().st.size()) - 1).imm);   // the head's Control, KV, keys, tail, R rows
  df_pending_ = nullptr;
  if (drafter_) drafter_->reset(st(uint32_t(q().st.size()) - 1).imm);   // a cold drafter
  q().verify_k = kNoVerify;
  q().draft_ids.clear();
  q().broken = false;
  drop_next_ = false;
}

void Qwen4ExpEngine::fail(const std::string& what) {
  q().broken = true;
  throw std::runtime_error("pipeline hand-off: " + what + ". The session's state is not valid; reset() before the next step");
}

CapturedStep& Qwen4ExpEngine::active(uint32_t dev) const {
  return injected_ ? *st(dev).inj_step : *st(dev).step;
}

void Qwen4ExpEngine::step_once() {
  const bool cpu = q().cpu && !injected_;
  if (cpu) q().cpu->before_step(1);
  std::vector<CapturedStep*> lists;
  for (uint32_t i = 0; i < q().st.size(); ++i) lists.push_back(cpu && q().cpu->on(1) ? &*st(i).step_cpu : &active(i));
  submit(lists);
}

void Qwen4ExpEngine::submit(const std::vector<CapturedStep*>& lists, bool wide) {
  if (q().broken) throw std::runtime_error("pipeline: a hand-off failed earlier in this session; reset() first");
  Stage& pl = st(model_.placement.device_of(model_.desc.ple_layer));
  // --n-gram-location ssd: the step's reads start here; right after the lists' submit the host waits for them and releases
  // the lists' wait before the gather (also when a read failed: the step drains, then the error is thrown)
  std::exception_ptr ple_err;
  if (q().ple) {
    q().ple_ready->host_reset();
    q().ple->begin(pl.ctl->pos, wide ? pl.ctl->wide_cur : pl.ctl->cur_token, pl.ctl->n_active);
  }
  const auto ple_release = [&] {
    if (!q().ple) return;
    try {
      q().ple->finish();
    } catch (...) {
      ple_err = std::current_exception();
    }
    q().ple_ready->host_signal();
  };
  const struct Checked {   // check_ple_ids: after the step, the card's ids against the host's
    Qwen4ExpEngine& e;
    Stage& s;
    uint32_t n;
    ~Checked() {
      if (!e.ple_check_ || !e.q().ple || std::uncaught_exceptions()) return;
      std::vector<uint64_t> got(size_t(n) * Q4PleStage::kHeads);
      s.imm.copy(got.data(), s.buffers.ple_ids.ptr(), got.size() * 8);
      ++e.ple_checked_;
      if (std::memcmp(got.data(), e.q().ple->staged_ids(0), got.size() * 8) != 0) ++e.ple_mismatched_;
    }
  } checked{*this, pl, pl.ctl->n_active};
  // the table rows may change: no step of any request runs then
  if (pf_lend_ && pf_lend_(false)) {
    const std::unique_lock alone(run_mu_);
    pf_lend_(true);
  }
  const std::shared_lock running(run_mu_);
  Stage& last = st(uint32_t(q().st.size()) - 1);
  const size_t pos = last.ctl->pos, n = last.ctl->n_active;
  if (pos + n > size_t(max_len_))
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: pos " + std::to_string(pos) + " + n_active " +
                             std::to_string(n) + " exceeds max_len " + std::to_string(max_len_) +
                             " - the KV, the indexer keys and the RoPE table stop there");
  if (q().st.size() == 1) {
    st(0).queue.execute(lists[0]->list, &st(0).fence);
    ple_release();
    st(0).fence.wait();
    if (ple_err) std::rethrow_exception(ple_err);
    return;
  }
  q().link->event->host_reset();
  const bool send = !drop_next_;
  drop_next_ = false;
  if (send) {
    st(0).queue.execute(lists[0]->list, &st(0).fence);
    q().pending[0] = true;
  }
  st(1).queue.execute(lists[1]->list, &st(1).fence);
  q().pending[1] = true;
  ple_release();
  if (!settle(1)) {
    q().link->event->host_signal();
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
  if (ple_err) std::rethrow_exception(ple_err);
}

void Qwen4ExpEngine::set_token(uint32_t id) {
  if (id >= model_.desc.vocab)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: id " + std::to_string(id) +
                             " is outside the vocabulary (" + std::to_string(model_.desc.vocab) + ")");
  for (auto& s : q().st) s->ctl->cur_token[0] = id;
}

void Qwen4ExpEngine::ingest(const std::vector<uint32_t>& ids) {
  for (uint32_t id : ids) {
    for (auto& s : q().st) s->ctl->n_active = 1;
    set_token(id);
    if (spec_on())
      mtp_step1();
    else
      step_once();
  }
}

std::vector<uint32_t> Qwen4ExpEngine::generate(uint32_t n, const std::function<void(uint32_t)>& on_token) {
  std::vector<uint32_t> out;
  out.reserve(n);
  for (auto& s : q().st) s->ctl->n_active = 1;
  double fence_ms = 0.0;
  const Clock::time_point t0 = Clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t id = st(uint32_t(q().st.size()) - 1).ctl->cur_token[0];
    const Clock::time_point f0 = Clock::now();
    if (spec_on())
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

uint32_t Qwen4ExpEngine::pending() const { return st(uint32_t(q().st.size()) - 1).ctl->cur_token[0]; }
uint32_t Qwen4ExpEngine::pos() const { return st(uint32_t(q().st.size()) - 1).ctl->pos; }
Control Qwen4ExpEngine::control(uint32_t dev) const { return *st(dev).ctl; }

// --- the injected run ------------------------------------------------------------------------------------------
void Qwen4ExpEngine::build_injected() {
  for (uint32_t i = 0; i < q().st.size(); ++i) {
    if (st(i).inj_step) continue;
    if (!inj_rows_[i]) {
      inj_rows_[i] = std::make_unique<l0::Mem>(st(i).ctx, l0::MemKind::Host, injected_bytes(model_.desc));
      std::memset(inj_rows_[i]->ptr(), 0, inj_rows_[i]->size());
    }
    st(i).inj_step.emplace(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, q().link ? &q().binding : nullptr,
                                 taps_[i].get(), inj_rows_[i].get()));
  }
}
void Qwen4ExpEngine::set_injected_selection(bool on) {
  if (on && spec_on())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine: the injected selection is a decode-list debug run; with "
                             "the MTP head or the drafter every step runs the verify lists - load without either");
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
  for (uint32_t i = 0; i < q().st.size(); ++i) n += launches(i);
  return n;
}
const CapturedStep& Qwen4ExpEngine::step(uint32_t dev) const { return *st(dev).step; }

std::vector<double> Qwen4ExpEngine::profile_decode(uint32_t replays) {
  if (q().st.size() != 1 || q().mtp) throw std::runtime_error("profile_decode: one card, no MTP head");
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
  for (uint32_t i = 0; i < q().st.size(); ++i) {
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
  for (uint32_t i = 0; i < q().st.size(); ++i) {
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

std::pair<uint32_t, uint32_t> Qwen4ExpEngine::read_verify_misses() {
  const std::vector<uint32_t> routes = read_verify_routes();
  std::pair<uint32_t, uint32_t> n{0, 0};
  for (uint32_t i = 0; i < q().st.size(); ++i) {
    const auto m = verify_misses(st(i).imm, model_.parts[i], model_.desc, routes, q().last_verify_m);
    n.first += m.first;
    n.second += m.second;
  }
  return n;
}

uint32_t Qwen4ExpEngine::read_step_misses() {
  const std::vector<uint32_t> routes = read_routes();
  uint32_t n = 0;
  for (uint32_t i = 0; i < q().st.size(); ++i) n += step_misses(st(i).imm, model_.parts[i], model_.desc, routes);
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
  Stage& s = st(uint32_t(q().st.size()) - 1);
  std::vector<float> v(model_.desc.vocab);
  s.imm.copy(v.data(), s.buffers.logits.ptr(), v.size() * 4);
  return v;
}
void Qwen4ExpEngine::read_logits_into(float* host) {
  Stage& s = st(uint32_t(q().st.size()) - 1);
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
  MemoryComponents c;
  c.model = P.bytes + P.rope_bytes;
  c.decode_state = taps_[dev] ? taps_[dev]->size() : 0;
  // every request's buffers, hand-off and head
  const auto add = [&](const std::vector<std::unique_ptr<Stage>>& st, const PipelineLink* link,
                       const Qwen4ExpMtpBuffers* mtp) {
    const Qwen4ExpBuffers& b = st.at(dev)->buffers;
    c.kv += b.bytes(gs::Group::Kv);
    c.decode_state += b.bytes(gs::Group::State) + b.bytes(gs::Group::Scratch) + (link ? link->bytes(dev) : 0);
    if (mtp && dev + 1 == st.size()) {   // the head's KV and keys in kv, the rest in decode state (plan())
      c.kv += mtp->bytes(gs::Group::Kv);
      c.decode_state += mtp->bytes(gs::Group::State) + mtp->bytes(gs::Group::Scratch);
    }
  };
  for (const std::unique_ptr<Seq>& r : seqs_) add(r->st, r->link.get(), r->mtp.get());
  if (drafter_ && dev + 1 == model_.parts.size()) c.drafter = drafter_->bytes() + df_staging_->size();
  c.prefill_scratch = dev < pf_dev_bytes_.size() ? pf_dev_bytes_[dev] : 0;   // after prepare_prefill
  return c;
}

// --- prefix-cache snapshots ------------------------------------------------------------------------------
void Qwen4ExpEngine::settle_all(const char* what) {
  if (pf_settle_ && !pf_shadow_ && !pf_settle_())
    throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpEngine::") + what + ": a prefill list is still "
                             "running after " + std::to_string(opt_.prefill_timeout_ms) + " ms");
  for (uint32_t i = 0; i < q().st.size(); ++i)
    if (!settle(i))
      throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpEngine::") + what + ": device " +
                               std::to_string(i) + "'s last step is still running after " +
                               std::to_string(opt_.timeout_ms) + " ms");
}

uint8_t* Qwen4ExpEngine::snap_ptr(const SnapRun& r) const {
  // GdnState is gdn_state, always (the rows a commit left are replayed into it first - save_state flushes);
  // MtpHidden is hh (row 0: R_{pos-1}).
  const l0::Mem* m = snap_mem(st(r.device).buffers, r.device + 1 == q().st.size() ? q().mtp.get() : nullptr, r.tensor);
  contract_assert(m != nullptr);                       // the head's runs: with it, on the last device
  contract_assert(r.offset + r.bytes <= m->size());   // a snapshot run within its allocation
  return static_cast<uint8_t*>(m->ptr()) + r.offset;
}

size_t Qwen4ExpEngine::state_bytes() const {
  return state_snapshot_bytes(model_.desc, mtp()) + (drafter_ ? drafter_->ring_bytes() : 0);   // the ring last
}
size_t Qwen4ExpEngine::kv_bytes(uint32_t n_pos) const { return kv_snapshot_bytes(model_.desc, 0, n_pos, mtp()); }

void Qwen4ExpEngine::save_state(void* host) {
  const std::shared_lock running = snap_lock();   // not under another request's prefill
  settle_all("save_state");
  if (q().verify_k != kNoVerify)
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpEngine::save_state: a verify is pending its commit");
  auto* h = static_cast<uint8_t*>(host);
  const uint32_t eos = model_.desc.ple_eos;
  if (pf_shadow_) {   // a hook beside the prefill's next chunks: the image copied at the hook's point
    const uint8_t* sh = pf_shadow_;
    for (const SnapRun& r : state_runs(model_.desc, model_.placement, pos(), mtp())) {
      if (r.pad || r.zero) {
        std::memset(h, 0, r.bytes);
        if (r.zero && r.tensor == SnapTensor::PleIds) std::memcpy(h, &eos, 4);
      } else {
        std::memcpy(h, sh, r.bytes);
      }
      h += r.bytes;
      sh += r.bytes;
    }
    if (drafter_) std::memcpy(h, sh, drafter_->ring_bytes());
    return;
  }
  flush_gdn();
  for (const SnapRun& r : state_runs(model_.desc, model_.placement, pos(), mtp())) {
    if (r.pad || r.zero) {
      std::memset(h, 0, r.bytes);   // positions before 0 / filler: a cold run's history
      if (r.zero && r.tensor == SnapTensor::PleIds) std::memcpy(h, &eos, 4);   // q4_ple_gather reads EOS there
    } else {
      st(r.device).imm.copy(h, snap_ptr(r), r.bytes);
    }
    h += r.bytes;
  }
  if (drafter_) {
    flush_projection();
    drafter_->save_ring(st(uint32_t(q().st.size()) - 1).imm, h);
  }
}

void Qwen4ExpEngine::load_state(const void* host, uint32_t p) {
  if (q().broken) reset();   // a failed hand-off: the restore below rewrites what the session reads
  const std::shared_lock running = snap_lock();   // not under another request's prefill
  settle_all("load_state");
  // The GDN state goes into gdn_state with no committed rows over it.
  for (auto& s : q().st) s->ctl->gdn_pend = 0;
  q().verify_k = kNoVerify;
  const auto* h = static_cast<const uint8_t*>(host);
  for (const SnapRun& r : state_runs(model_.desc, model_.placement, p, mtp())) {
    if (!r.pad) st(r.device).imm.copy(snap_ptr(r), h, r.bytes);
    h += r.bytes;
  }
  df_pending_ = nullptr;   // the ring below replaces what it would have written
  if (drafter_) drafter_->load_ring(st(uint32_t(q().st.size()) - 1).imm, h);
  for (auto& s : q().st) {
    s->ctl->pos = p;
    s->ctl->n_active = 0;
  }
  if (q().ple) {   // the history the restored ring holds
    Stage& pl = st(model_.placement.device_of(model_.desc.ple_layer));
    uint32_t ring[Q4PleStage::kRing];
    pl.imm.copy(ring, pl.buffers.ple_ids_ring(), sizeof(ring));
    q().ple->set_ring(ring);
  }
}

void Qwen4ExpEngine::save_kv(uint32_t begin, uint32_t end, void* host) {
  const std::shared_lock running = snap_lock();   // not under another request's prefill
  settle_all("save_kv");
  auto* h = static_cast<uint8_t*>(host);
  for (const SnapRun& r : kv_runs(model_.desc, model_.placement, max_len_, begin, end, mtp())) {
    if (!pf_kv_.empty())   // inside a hook beside the prefill: on the read ahead's list, waited for by the prefill
      ZE_CHECK(zeCommandListAppendMemoryCopy(pf_kv_[r.device], h, snap_ptr(r), r.bytes, nullptr, 0, nullptr));
    else
      st(r.device).imm.copy(h, snap_ptr(r), r.bytes);
    h += r.bytes;
  }
}

std::vector<Qwen4ExpEngine::ShadowCopy> Qwen4ExpEngine::shadow_copies(uint32_t pos) const {
  const model::Qwen4ExpDesc& d = model_.desc;
  const model::Q4Placement& p = model_.placement;
  std::vector<std::vector<uint32_t>> gdn(p.devices), qsa(p.devices);   // each device's g-th GDN / QSA layer
  for (uint32_t l = 0; l < d.layers; ++l) (d.is_qsa(l) ? qsa : gdn)[p.device_of(l)].push_back(l);
  const size_t tail = size_t(kIdxTail) * d.idx_dim * 2;   // a QSA layer's open-block slots
  std::vector<ShadowCopy> out;
  size_t off = 0;
  for (const SnapRun& r : state_runs(d, p, pos, mtp())) {
    if (!r.pad && !r.zero) {
      uint32_t layer = d.layers;   // the head's pass: its open block, R_{pos - 1}
      switch (r.tensor) {
        case SnapTensor::GdnState: layer = gdn[r.device][r.offset / gdn_state_bytes_per_layer(d)]; break;
        case SnapTensor::ConvRing: layer = gdn[r.device][r.offset / conv_ring_bytes_per_layer(d)]; break;
        case SnapTensor::PleIds:
        case SnapTensor::PleRing: layer = d.ple_layer; break;
        case SnapTensor::IdxTail: layer = qsa[r.device][r.offset / tail]; break;
        default: break;
      }
      out.push_back({r.device, layer, snap_ptr(r), off, r.bytes});
    }
    off += r.bytes;
  }
  return out;
}

void Qwen4ExpEngine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  const std::shared_lock running = snap_lock();   // not under another request's prefill
  settle_all("load_kv");
  const auto* h = static_cast<const uint8_t*>(host);
  for (const SnapRun& r : kv_runs(model_.desc, model_.placement, max_len_, begin, end, mtp())) {
    st(r.device).imm.copy(snap_ptr(r), h, r.bytes);
    h += r.bytes;
  }
}

std::string Qwen4ExpEngine::memory_line() const {
  std::string s;
  for (uint32_t i = 0; i < q().st.size(); ++i) {
    const std::string label = q().st.size() > 1 ? "memory, device " + std::to_string(i) : std::string("memory");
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
  if (!q().mtp)
    throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpEngine::") + what +
                             ": MTP is off - load the model with its head (loader::load_qwen4exp(..., mtp = true), "
                             "b70-serve --spec mtp)");
}
void Qwen4ExpEngine::require_spec(const char* what) const {
  if (!spec_on())
    throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpEngine::") + what +
                             ": no proposer - load the model with its MTP head or build the engine with a drafter "
                             "(b70-serve --spec mtp or --spec dflash)");
}
Control* Qwen4ExpEngine::hctl() const { return q().mtp->hctl.as<Control>(); }
const l0::Mem& Qwen4ExpEngine::control_block(uint32_t dev) const { return st(dev).buffers.control; }

uint32_t Qwen4ExpEngine::max_verify_k() const {
  const uint32_t p = pos();
  if (!spec_on() || p == 0 || p + 1 >= max_len_) return 0;
  return std::min<uint32_t>(drafter_ ? max_draft() : kMaxDraft, max_len_ - p - 1);
}

const dflash::DFlashDraftOut& Qwen4ExpEngine::draft_tap(uint32_t k, float temperature, uint64_t seed) {
  if (!drafter_) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft_tap: no drafter (--spec dflash)");
  if (q().broken) throw std::runtime_error("pipeline: a hand-off failed earlier in this session; reset() first");
  if (k == 0 || k > max_verify_k())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft_tap: k " + std::to_string(k) +
                             " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) + "] at pos " +
                             std::to_string(pos()));
  for (uint32_t i = 0; i < q().st.size(); ++i)
    if (!settle(i)) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft_tap: a step is still running");
  Stage& L = st(uint32_t(q().st.size()) - 1);
  const dflash::DFlashDraftOut& o = drafter_->draft_with(
      [this, &L](l0::CmdList& list) {   // a deferred projection first, in the same submit
        ze_command_list_handle_t h[2] = {df_pending_ ? df_pending_->handle() : nullptr, list.handle()};
        if (df_pending_)
          L.queue.execute(2, h, &L.fence);
        else
          L.queue.execute(list, &L.fence);
        df_pending_ = nullptr;
        L.fence.wait();
      },
      k, temperature, seed);
  // the draft list wrote the last device's cur_token[1..k]; every other device's verify list reads its own block
  for (auto& s : q().st)
    for (uint32_t i = 1; i <= k; ++i) s->ctl->cur_token[i] = L.ctl->cur_token[i];
  if (q().ple)
    for (uint32_t i = 1; i <= k; ++i) q().ple->ahead(pos(), L.ctl->cur_token, i);
  return o;
}

void Qwen4ExpEngine::drafter_project(const void* staging, uint32_t pos, uint32_t n) {
  flush_projection();
  Stage& L = st(uint32_t(q().st.size()) - 1);
  const size_t row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
  for (uint32_t r = 0; r < n; r += 8) {
    const uint32_t g = std::min<uint32_t>(8, n - r);
    L.imm.copy(drafter_->taps().ptr(), static_cast<const uint8_t*>(staging) + size_t(r) * row, size_t(g) * row);
    L.queue.execute(drafter_->projection(pos + r, g), &L.fence);
    L.fence.wait();
  }
}

void Qwen4ExpEngine::draft(uint32_t k, const std::function<uint32_t(uint32_t)>& pick,
                           const std::function<bool(uint32_t, float)>& more) {
  require_mtp("draft");
  if (q().broken) throw std::runtime_error("pipeline: a hand-off failed earlier in this session; reset() first");
  const uint32_t p = pos();
  if (k == 0 || k > kMaxDraft || k > max_verify_k())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft: k " + std::to_string(k) +
                             " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) + "] at pos " +
                             std::to_string(p));
  const uint32_t last = uint32_t(q().st.size()) - 1;
  Stage& L = st(last);
  for (uint32_t i = 0; i < q().st.size(); ++i)
    if (!settle(i)) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::draft: a step is still running");
  // The chain: step i at position p - 1 + i (the head runs one position behind); step 0's R is hh row 0 (R_{p-1})
  // and its token the pending x_p; each step's argmax advances the head Control and leaves its id in cur_token[0].
  Control* h = hctl();
  h->pos = p - 1;
  h->n_active = 1;
  h->cur_token[0] = L.ctl->cur_token[0];
  q().draft_ids.clear();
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
    q().draft_ids.push_back(d);
    for (auto& s : q().st) s->ctl->cur_token[1 + i] = d;
    if (q().ple) q().ple->ahead(p, L.ctl->cur_token, i + 1);   // the verify's row 1 + i, read while the next step runs
    if (more) {   // the head's probability at its argmax, 1 / sum exp(l - max) (draft_prob.cl)
      float norm;
      std::memcpy(&norm, &h->draft_stat[1], 4);
      if (!more(i, 1.0f / norm)) break;
    }
  }
}

const uint32_t* Qwen4ExpEngine::verify_ids() const {
  require_spec("verify_ids");
  const Control* c = st(uint32_t(q().st.size()) - 1).ctl;
  return q().last_verify_m == kWideRows ? c->wide_out : c->out_token;
}

void Qwen4ExpEngine::set_draft_input(uint32_t i, uint32_t id) {
  require_spec("set_draft_input");
  const uint32_t deepest = wide_ ? kWideK : eight_ ? kDfRows - 1 : kMaxDraft;
  if (i >= deepest || id >= model_.desc.vocab)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::set_draft_input: draft " + std::to_string(i) + " id " +
                             std::to_string(id));
  for (auto& s : q().st) {
    if (i + 1 < kDfRows) s->ctl->cur_token[1 + i] = id;
    s->ctl->wide_cur[1 + i] = id;
  }
}

uint32_t Qwen4ExpEngine::max_wide_k() const {
  const uint32_t p = pos();
  return wide_ && p >= 1 && size_t(p) + kWideRows <= max_len_ ? kWideK : 0;
}

size_t Qwen4ExpEngine::wide_list_launches() const {
  size_t n = 0;
  for (uint32_t i = 0; wide_ && i < q().st.size(); ++i) n += st(i).wide->kernel_count;
  return n;
}

// A wide-form list at M rows. The 16-row list: rows x_n, d_1..d_15 from Control::wide_cur (row 0 the pending id;
// set_draft_input wrote the rest). An 8-row one (M = 5..8; verify() checked pos): rows x_n, d_1..d_{M-1} from
// cur_token (draft_tap or set_draft_input wrote them), copied to wide_cur for its PLE gather and the commit's ring.
void Qwen4ExpEngine::verify_wide(uint32_t M, const std::vector<CapturedStep*>* given) {
  const uint32_t p = pos();
  const bool sixteen = M == kWideRows;
  if (sixteen && max_wide_k() == 0)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::verify: the 16-row list at pos " + std::to_string(p) +
                             (wide_ ? " needs pos >= 1 and pos + 16 <= max_len " + std::to_string(max_len_)
                                    : std::string(": its binaries are not built (B70_VERIFY_M8=ON)")));
  const uint32_t last = uint32_t(q().st.size()) - 1;
  Control* c = st(last).ctl;
  if (sixteen)
    c->wide_cur[0] = c->cur_token[0];
  else
    std::copy(c->cur_token, c->cur_token + M, c->wide_cur);
  for (uint32_t r = 0; r < M; ++r)
    if (c->wide_cur[r] >= model_.desc.vocab)
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::verify: id " + std::to_string(c->wide_cur[r]) +
                               " in row " + std::to_string(r) + " is outside the vocabulary");
  for (auto& s : q().st) {
    s->ctl->n_active = M;
    std::memcpy(s->ctl->wide_cur, c->wide_cur, sizeof(c->wide_cur));
    if (!sixteen && s->ctl != c) std::copy(c->cur_token, c->cur_token + M, s->ctl->cur_token);
  }
  if (q().mtp) {
    Control* h = hctl();
    h->pos = p - 1;
    h->n_active = M;
    std::memcpy(h->wide_cur, c->wide_cur, sizeof(c->wide_cur));
    if (!sixteen) std::copy(c->cur_token, c->cur_token + M, h->cur_token);
  }
  q().wide_x0 = c->wide_cur[0];
  q().verify_pos = p;
  q().verify_k = M - 1;
  q().last_verify_m = M;
  q().rings = true;
  if (q().cpu && !given) q().cpu->before_step(M);
  const bool cpu = q().cpu && !given && q().cpu->on(M);
  std::vector<CapturedStep*> lists;
  for (uint32_t i = 0; i < q().st.size(); ++i)
    lists.push_back(given    ? (*given)[i]
                    : sixteen ? (cpu ? &*st(i).wide_cpu : &*st(i).wide)
                              : &(cpu ? st(i).eight_cpu : st(i).eight)[M - kVerifyRows - 1]);
  submit(lists, true);
  for (auto& s : q().st) s->ctl->gdn_pend &= ~0xFFu;   // the list replayed the committed rows
}

std::vector<std::pair<std::string, double>> Qwen4ExpEngine::profile_wide(uint32_t replays, uint32_t M) {
  require_mtp("profile_wide");
  const bool wf = M > kVerifyRows;   // a wide-form list: the 16-row one or an 8-row one
  if (M != kWideRows && (M < 1 || M > (eight_ ? kDfRows : kVerifyRows)))
    throw std::out_of_range("profile_wide: M " + std::to_string(M));
  std::vector<std::unique_ptr<ProfileEvents>> prof;
  std::vector<CapturedStep> lists;
  std::vector<CapturedStep*> ptrs;
  for (uint32_t i = 0; i < q().st.size(); ++i) {
    prof.push_back(std::make_unique<ProfileEvents>(st(i).ctx));
    ListSpec ls;
    ls.kind = wf ? ListKind::Wide : ListKind::Verify;
    ls.M = M;
    ls.opt = cap_;
    ls.prof = prof.back().get();
    if (q().cpu && wf) {   // a wide-form list as it runs: with the CPU route where it is on
      ls.cpu = q().cpu.get();
      ls.card = i;
    }
    lists.push_back(build(st(i).ctx, model_, model_.parts[i], st(i).buffers, q().link ? &q().binding : nullptr, nullptr,
                          nullptr, ls, &q().mtp_bind));
  }
  for (CapturedStep& l : lists) ptrs.push_back(&l);
  std::vector<std::pair<std::string, double>> out;
  double wall = 0;
  for (uint32_t i = 0; i < lists.size(); ++i)
    for (size_t k = 0; k < lists[i].kernel_count; ++k) out.emplace_back("d" + std::to_string(i) + " " + lists[i].labels[k], 0.0);
  for (uint32_t r = 0; r < replays; ++r) {
    for (auto& p : prof)
      for (l0::Event& e : p->events) e.reset();
    if (wf) {
      for (uint32_t i = 0; i + 1 < M; ++i) set_draft_input(i, pending());
      if (q().cpu) q().cpu->before_step(M);
      const auto t0 = std::chrono::steady_clock::now();
      verify_wide(M, &ptrs);
      wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / replays;
    } else {
      for (uint32_t i = 0; i + 1 < M; ++i) set_draft_input(i, pending());
      const uint32_t p = pos();
      for (auto& s : q().st) {
        s->ctl->n_active = M;
        for (uint32_t r = 1; r < M; ++r) s->ctl->cur_token[r] = st(0).ctl->cur_token[r];
      }
      Control* h = hctl();
      h->pos = p - 1;
      h->n_active = M;
      for (uint32_t r = 0; r < M; ++r) h->cur_token[r] = st(0).ctl->cur_token[r];
      q().verify_pos = p;
      q().verify_k = M - 1;
      q().last_verify_m = M;
      q().rings = false;
      submit(ptrs);
      for (auto& s : q().st) s->ctl->gdn_pend &= ~0xFFu;
    }
    commit(0, verify_ids()[0]);
    size_t o = 0;
    for (uint32_t i = 0; i < lists.size(); ++i)
      for (size_t k = 0; k < lists[i].kernel_count; ++k) out[o++].second += prof[i]->events[k].duration_us() / replays;
  }
  if (wf) out.emplace_back("host wall ms", wall * 1000);
  return out;
}

void Qwen4ExpEngine::verify(uint32_t k) {
  require_spec("verify");
  flush_projection();   // the verify rewrites the taps
  if (k == kWideK) return verify_wide(kWideRows);
  const uint32_t p = pos();
  // the head's KV pass reads R_{p-1}: no verify at pos 0 with the head (the drafter's lists have none)
  if (k > (eight_ ? kDfRows - 1 : kMaxDraft) || (p == 0 && q().mtp) || size_t(p) + k + 1 > max_len_)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::verify: k " + std::to_string(k) + " at pos " +
                             std::to_string(p) + " (max_verify_k() = " + std::to_string(max_verify_k()) +
                             "; pos must be >= 1 and pos + k + 1 <= max_len " + std::to_string(max_len_) + ")");
  if (k > kMaxDraft) return verify_wide(k + 1);   // an 8-row list
  const uint32_t last = uint32_t(q().st.size()) - 1;
  Control* c = st(last).ctl;
  for (uint32_t r = 0; r <= k; ++r)
    if (c->cur_token[r] >= model_.desc.vocab)
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::verify: id " + std::to_string(c->cur_token[r]) +
                               " in row " + std::to_string(r) + " is outside the vocabulary");
  for (auto& s : q().st) {
    s->ctl->n_active = k + 1;
    for (uint32_t r = 0; r <= k; ++r) s->ctl->cur_token[r] = c->cur_token[r];
  }
  // The head's KV pass over the same rows at p - 1 .. p + k - 1: row r is (hh[r], x_{p+r}).
  if (q().mtp) {
    Control* h = hctl();
    h->pos = p - 1;
    h->n_active = k + 1;
    for (uint32_t r = 0; r <= k; ++r) h->cur_token[r] = c->cur_token[r];
  }
  q().verify_pos = p;
  q().verify_k = k;
  q().last_verify_m = k + 1;
  q().rings = false;
  if (q().cpu) q().cpu->before_step(k + 1);
  std::vector<CapturedStep*> lists;
  for (uint32_t i = 0; i < q().st.size(); ++i)
    lists.push_back(q().cpu && q().cpu->on(k + 1) ? &st(i).verify_cpu[k] : &st(i).verify[k]);
  submit(lists);
  // the lists replayed the committed rows; a second replay must not (gdn_step.cl, DEFERRED)
  for (auto& s : q().st) s->ctl->gdn_pend &= ~0xFFu;
}

void Qwen4ExpEngine::commit(uint32_t j, uint32_t next_token, bool defer_projection) {
  require_spec("commit");
  if (q().verify_k == kNoVerify || j > q().verify_k)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::commit: j " + std::to_string(j) +
                             (q().verify_k == kNoVerify ? " with no verify() pending"
                                                     : " exceeds the last verify's k " + std::to_string(q().verify_k)));
  // rows 0..j are what the next launch replays into the GDN state - they sit in the parity the verify wrote,
  // the other one (gdn_step.cl, DEFERRED). Row j's pre-mixer H (hh row 1 + j) is the next iteration's R_{pos-1}.
  for (auto& s : q().st) {
    s->ctl->gdn_pend = (j + 1) | ((((s->ctl->gdn_pend >> 8) & 1u) ^ 1u) << 8);
    s->ctl->pos = q().verify_pos + j + 1;
    s->ctl->n_active = 1;
    s->ctl->cur_token[0] = next_token;
  }
  if (q().ple) q().ple->ahead(q().verify_pos + j + 1, &next_token, 0);   // the next list's row 0
  const size_t row = size_t(model_.desc.hc_n()) * 2;
  if (q().mtp) st(uint32_t(q().st.size()) - 1).imm.copy(q().mtp->hh_row(0), q().mtp->hh_row(1 + j), row);
  if (q().rings) {
    // A wide-form list wrote no ring slot: the commit list writes rows 0..j's (the head's at pos - 1). Row 0's id is
    // the verify's (the 16-row list's argmax moved wide_cur[0], and pp copies that Control to device 0).
    for (auto& s : q().st) {
      s->ctl->wide_cur[0] = q().wide_x0;
      Control* cc = s->commit_ctl->as<Control>();
      cc->pos = q().verify_pos;
      cc->n_active = j + 1;
      if (s->commit_hctl) {
        Control* hc = s->commit_hctl->as<Control>();
        hc->pos = q().verify_pos - 1;
        hc->n_active = j + 1;
      }
      s->queue.execute(s->wide_commit->list, &s->fence);
    }
    for (auto& s : q().st) s->fence.wait();
  }
  q().verify_k = kNoVerify;
  // the committed rows' taps (rows 0..j: positions verify_pos .. + j) into the drafter's ring, on the last device,
  // before anything rewrites the taps - at the front of the next draft's submit when deferred
  if (drafter_) {
    df_pending_ = &drafter_->projection(q().verify_pos, j + 1);
    if (!defer_projection) flush_projection();
  }
}

void Qwen4ExpEngine::flush_projection() {
  if (!df_pending_) return;
  Stage& L = st(uint32_t(q().st.size()) - 1);
  l0::CmdList* list = df_pending_;
  df_pending_ = nullptr;
  L.queue.execute(*list, &L.fence);
  L.fence.wait();
}

void Qwen4ExpEngine::mtp_step1() {
  if (drafter_) {   // verify(0) + commit(0) at every pos: the projection in commit keeps the ring filled
    verify(0);
    commit(0, verify_ids()[0]);
    return;
  }
  if (pos() == 0) {
    // No R_{-1}: the plain list, which reads and writes gdn_state (no committed rows at pos 0 - reset() and
    // load_state() both leave none), then its pre-mixer H (the final mixer's combine materialised it in b.H) into hh
    // row 0.
    step_once();
    Stage& L = st(uint32_t(q().st.size()) - 1);
    L.imm.copy(q().mtp->hh_row(0), L.buffers.H.ptr(), size_t(model_.desc.hc_n()) * 2);
    return;
  }
  verify(0);
  commit(0, verify_ids()[0]);
}

void Qwen4ExpEngine::flush_gdn() {
  if (!spec_on() || (st(0).ctl->gdn_pend & 0xFFu) == 0) return;
  for (auto& s : q().st) {
    const uint32_t n = s->ctl->n_active;
    s->ctl->n_active = 0;   // the flush list replays and stores only
    s->queue.execute(s->flush->list, &s->fence);
    s->fence.wait();
    s->ctl->gdn_pend &= ~0xFFu;
    s->ctl->n_active = n;
  }
}

void Qwen4ExpEngine::read_logits_into(float* host, uint32_t rows) {
  if (rows == 0 || rows > st(uint32_t(q().st.size()) - 1).buffers.rows)
    throw std::out_of_range("read_logits_into: " + std::to_string(rows) + " rows");
  Stage& s = st(uint32_t(q().st.size()) - 1);
  s.imm.copy(host, s.buffers.logits.ptr(), size_t(rows) * model_.desc.vocab * 4);
}

void Qwen4ExpEngine::read_draft_logits_into(float* host, uint32_t i) {
  require_mtp("read_draft_logits_into");
  if (i >= kMaxDraft) throw std::out_of_range("read_draft_logits_into: draft " + std::to_string(i));
  st(uint32_t(q().st.size()) - 1).imm.copy(host, static_cast<const uint8_t*>(q().mtp->logits.ptr()) +
                                                    size_t(i) * model_.desc.vocab * 4,
                                        size_t(model_.desc.vocab) * 4);
}

float* Qwen4ExpEngine::host_rows(size_t floats) {
  std::unique_ptr<l0::Mem>& rows = q().host_rows;
  if (!rows || rows->size() < floats * 4)
    rows = std::make_unique<l0::Mem>(st(uint32_t(q().st.size()) - 1).ctx, l0::MemKind::Host, floats * 4);
  return rows->as<float>();
}

std::vector<uint32_t> Qwen4ExpEngine::read_verify_routes() {
  require_spec("read_verify_routes");
  const model::Qwen4ExpDesc& d = model_.desc;
  const uint32_t M = q().last_verify_m;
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
  st(uint32_t(q().st.size()) - 1).imm.copy(row.data(), q().mtp->list.ptr(), size_t(kListRow) * 4);
  const uint32_t c = std::min(row[kCountWord], kListMax);
  std::vector<uint32_t> out(row.begin(), row.begin() + c);
  out.push_back(row[kCountWord]);
  return out;
}

std::vector<uint32_t> Qwen4ExpEngine::read_draft_routes(uint32_t i) {
  require_mtp("read_draft_routes");
  if (i >= kMaxDraft) throw std::out_of_range("read_draft_routes: draft " + std::to_string(i));
  std::vector<uint32_t> v(kRouteWords);
  st(uint32_t(q().st.size()) - 1).imm.copy(v.data(), static_cast<const uint8_t*>(q().mtp->routes.ptr()) + size_t(i) * kRouteWords * 4,
                                        size_t(kRouteWords) * 4);
  return v;
}

std::vector<uint16_t> Qwen4ExpEngine::read_mtp_R() {
  require_mtp("read_mtp_R");
  std::vector<uint16_t> v(model_.desc.hc_n());
  st(uint32_t(q().st.size()) - 1).imm.copy(v.data(), q().mtp->hh_row(0), v.size() * 2);
  return v;
}

void Qwen4ExpEngine::write_mtp_R(const std::vector<uint16_t>& R) {
  require_mtp("write_mtp_R");
  if (R.size() != model_.desc.hc_n()) throw std::invalid_argument("write_mtp_R: R is not [10240]");
  st(uint32_t(q().st.size()) - 1).imm.copy(q().mtp->hh_row(0), R.data(), R.size() * 2);
}

std::vector<uint16_t> Qwen4ExpEngine::read_draft_H() {
  require_mtp("read_draft_H");
  Stage& s = st(uint32_t(q().st.size()) - 1);
  std::vector<uint16_t> v(model_.desc.hc_n());
  s.imm.copy(v.data(), s.buffers.H.ptr(), v.size() * 2);
  return v;
}

size_t Qwen4ExpEngine::verify_list_launches(uint32_t M) const {
  require_spec("verify_list_launches");
  if (M == 0 || M > (eight_ ? kDfRows : kVerifyRows))
    throw std::out_of_range("verify_list_launches: M " + std::to_string(M));
  size_t n = 0;
  for (uint32_t i = 0; i < q().st.size(); ++i)
    n += (M <= kVerifyRows ? st(i).verify[M - 1] : st(i).eight[M - kVerifyRows - 1]).kernel_count;
  return n;
}
size_t Qwen4ExpEngine::draft_list_launches(uint32_t i) const {
  require_mtp("draft_list_launches");
  return st(uint32_t(q().st.size()) - 1).drafts.at(i).kernel_count;
}

std::vector<uint16_t> Qwen4ExpEngine::read_mtp_kv(uint32_t first, uint32_t count, bool v) {
  require_mtp("read_mtp_kv");
  if (size_t(first) + count > max_len_) throw std::out_of_range("read_mtp_kv: past max_len");
  const size_t row = kv_row_bytes(model_.desc);
  std::vector<uint16_t> out(size_t(count) * row / 2);
  st(uint32_t(q().st.size()) - 1).imm.copy(out.data(), static_cast<const uint8_t*>(v ? q().mtp->v() : q().mtp->k()) + first * row,
                                        count * row);
  return out;
}

std::vector<uint16_t> Qwen4ExpEngine::read_mtp_idx_keys(uint32_t first_block, uint32_t count) {
  require_mtp("read_mtp_idx_keys");
  const model::Qwen4ExpDesc& d = model_.desc;
  if (size_t(first_block) + count > max_len_ / d.idx_compress) throw std::out_of_range("read_mtp_idx_keys: past max_len");
  std::vector<uint16_t> out(size_t(count) * idx_key_slot_bytes(d) / 2);
  st(uint32_t(q().st.size()) - 1).imm.copy(out.data(), static_cast<const uint8_t*>(q().mtp->idx_keys.ptr()) +
                                                    size_t(first_block) * idx_key_slot_bytes(d),
                                        out.size() * 2);
  return out;
}

}  // namespace runtime::qwen4exp
