#pragma once
#include <cstring>
#include <memory>
#include <optional>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/memory.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/queue.h"
#include "model/qwen4exp.h"
#include "runtime/capture.h"
#include "runtime/control.h"
#include "runtime/qwen4exp/qwen4exp_buffers.h"
#include "runtime/qwen4exp/qwen4exp_capture.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/tp_protocol.h"

// Qwen4ExpTpEngine's card (qwen4exp_tp_engine.cc), in a header of its own so the prefill half
// (qwen4exp_tp_prefill.cc, b70_qwen4exp_prefill) reaches the card's buffers, queue and Control.
namespace runtime::qwen4exp {

// One card: its descriptor (the buffers keep a reference to it, so it is declared first), buffers, queue, crossing.
// With the MTP head (`mtp`): the verify rows (kWideRows: the 16-row list's too) and GDN pending rows, the MoE's slots at
// kVerifyRows rows, the 16-row list's own crossings (`_w`); the head's card (`head`) sizes its decode scratch at one
// card's widths (the head's layer runs whole there).
struct Qwen4ExpTpEngine::Card {
  Card(l0::Context& c, const model::Qwen4ExpDesc& one, uint32_t rank, uint32_t max_len, bool mtp = false,
       bool head = false)
      : ctx(c),
        desc(model::q4_tp_card(one, rank)),
        buffers(c, desc, model::Q4Placement::one(desc), 0, max_len, mtp, head ? &one : nullptr, kWideRows),
        queue(c),
        fence(queue),
        imm(l0::CmdList::immediate(c)),
        ctl(buffers.control.as<Control>()),
        lo{one.hidden, kTpOutSlices, kernels::qwen4exp::kTpOutFoldG},
        lm{one.hidden, one.top_k + 1, kernels::qwen4exp::kTpMoeFoldG},
        land_o(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).land_o, 4096),
        land_m(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).land_m, 4096),
        ctr_so(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).ctr_so),
        ctr_fo(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).ctr_fo),
        ctr_sm(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).ctr_sm),
        ctr_fm(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).ctr_fm),
        slots(c, l0::MemKind::Device, tp_card_sizes(one, mtp, false).slots),
        state(c, l0::MemKind::Shared, tp_card_sizes(one, mtp, false).state) {
    if (mtp) {
      const TpCardSizes s = tp_card_sizes(one, mtp, false);
      land_ow = std::make_unique<l0::Mem>(c, l0::MemKind::Device, s.land_ow, 4096);
      land_mw = std::make_unique<l0::Mem>(c, l0::MemKind::Device, s.land_mw, 4096);
      ctr_sow = std::make_unique<l0::Mem>(c, l0::MemKind::Device, s.ctr_sow);
      ctr_fow = std::make_unique<l0::Mem>(c, l0::MemKind::Device, s.ctr_fow);
      ctr_smw = std::make_unique<l0::Mem>(c, l0::MemKind::Device, s.ctr_smw);
      ctr_fmw = std::make_unique<l0::Mem>(c, l0::MemKind::Device, s.ctr_fmw);
    }
  }
  l0::Context& ctx;
  const model::Qwen4ExpDesc desc;
  Qwen4ExpBuffers buffers;
  l0::Queue queue;
  l0::Fence fence;
  mutable l0::CmdList imm;
  Control* ctl;
  tp::Layout lo, lm;   // out_proj / o_proj's crossing, the MoE's
  l0::Mem land_o, land_m, ctr_so, ctr_fo, ctr_sm, ctr_fm, slots, state;
  // the wide-form lists' crossings (mtp: the head or the drafter)
  std::unique_ptr<l0::Mem> land_ow, land_mw, ctr_sow, ctr_fow, ctr_smw, ctr_fmw;
  TpLink link, moe;
  TpLink link_w, moe_w;     // the wide-form lists'
  Q4TpBinding binding;
  Q4TpBinding binding_w;    // binding with the wide-form lists' crossings
  std::optional<CapturedStep> step;
  bool pending = false;
  // the MTP head: the verify lists at M = 1..kVerifyRows and the draft steps (the head's card: spec
  // the tp step on its half of the head; the other card: its half of the head over the peer's row, into dctl)
  std::vector<CapturedStep> verify, drafts;
  // the plain and verify lists with the CPU's hand-offs (CpuExperts::on(M) picks them per step)
  std::optional<CapturedStep> step_cpu;
  std::vector<CapturedStep> verify_cpu;
  std::optional<CapturedStep> flush;   // the GDN flush list (the committed rows into the state)
  std::unique_ptr<l0::Mem> dctl;   // runtime::Control, shared: the card without the head's draft winner
  // the 16-row list, the 8-row ones (M = 5..8: eight[M - 5]) and their commit list, and the host Controls the commit
  // list reads (the main model's; the head's on its card)
  std::optional<CapturedStep> wide, wide_cpu, wide_commit;   // wide_cpu: with the CPU's hand-offs
  std::vector<CapturedStep> eight, eight_cpu;
  [[=gs::Outside("host memory: the commit list's Controls, outside the device plan")]] std::unique_ptr<l0::Mem> commit_ctl;
  [[=gs::Outside("host memory: the commit list's Controls, outside the device plan")]] std::unique_ptr<l0::Mem> commit_hctl;

  // every allocation above of TpCardSizes' names (memory_line's), and reset's zeroing of the zero_on_reset ones.
  size_t own_bytes() const { return gs::buffer_bytes<l0::Mem, TpCardSizes>(*this); }
  void zero_own() {
    gs::zero<l0::Mem, TpCardSizes>(*this, [&](l0::Mem& m) {
      if (m.kind() == l0::MemKind::Shared)
        std::memset(m.ptr(), 0, m.size());
      else
        imm.fill(m.ptr(), 0u, m.size());
    });
  }
};

}  // namespace runtime::qwen4exp
