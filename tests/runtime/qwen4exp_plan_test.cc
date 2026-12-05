// Qwen3.8-Flash-Next's memory plan as device-free arithmetic (runtime/qwen4exp/
// qwen4exp_sizes.h). Host only. Every number is DERIVED from the descriptor and the loader's formulas
// (loader/qwen4exp_layout.h); the test asserts the formulas and prints the values:
//
//   1. the persistent sizes: KV + indexer keys a position, the GDN state of 36 layers, a 262144-position plan,
//      the PLE state on the PLE layer's device only, empty groups one line;
//   2. layers_that_fit at 32768 / 131072 with the int8 head, one and two 32.53 GB cards
//      and a 1.5 GB reserve: N fits and N + 1 does not (under any split on two cards);
//   3. require_fits: the full model refused on two cards naming the tier plan, --layers 38 refused on
//      one card naming its bytes, the synthetic's N = 4 planned on one card;
//   4. pp_split is runtime::pp_balance over pp_layer_bytes (the pipeline-parallel rule, no second one);
//   5. max_len_that_fits, describe's text, the host PLE table's bytes;
//   6. The decode list's launch counts (779 at 48 layers on one card, two cards, the
//      injected run, the synthetic's 75), the decode scratch at 262144 (the score row is the term that scales),
//      the plan with the scratch at --layers 18 (one card) and 38 (two) at 32768, the full model refused;
//   7. The routed-expert budget (expert_budget) - for the published 48 layers, one and two 32.53 GB
//      cards, the 1.5 GB reserve, the int8 head, max_len 4096 / 32768 / 131072 / 262144,
//      with and without the MTP head and the prefill scratch: non_routed + the device's routed blocks == plan()'s
//      total byte for byte, cache = capacity - reserve - non_routed (0 below), f = min(1, sum(cache) / routed_total).
//      Every case prints `budget-json {...}`; `--budget-json FILE` also writes them to FILE, one a line (the
//      projection's input, tools/oracle/offload_curve.py project).
//   8. The tensor-parallel form (q4_tp_card, tp_plan, tp_expert_budget) - each card's layer bytes
//      the one-card layer's with every split part halved (the hyper-connections, router, indexer, small blocks and PLE
//      whole), a token's reads a card (D, R) against the derivation (2.53 / 0.627 GB), and for both replication forms
//      (the MTP head on both cards; the head on card 1 - the embedding in host RAM either way) at the bench's and
//      the server's configurations: each card's plan, cache, resident count a layer and f, the pinned total.
//   9. The 4096-row prefill scratch's cost (pf_chunk_choice) - one card, pp, tp at the default settings.
//   10. The DFlash drafter's rows under --spec dflash - one card and pp: the plan carries
//       the drafter's weights and buffers (not the MTP head's) and the 8-row lists' verify rows, the total is the sum
//       of the parts it lists, and the
//       expert budget's cache on the drafter's card drops by them (f and the experts that fit before / after).
//   11. Startup's planning at every prompt-pass scratch: tp and pp, --prefill-backend l0 and l0-int8 crossed with
//       --kv-cache bf16 and int8, max_len 65536 / 98304 / 131072, plain and with the MTP head - b70-decode / b70-serve's
//       chunk choice (tp: tp_chunk_choice, the 8192-row budget up to 98304 when host memory holds its tier, else
//       the 4096-row one; pp: pf_chunk_choice at 4096) and the plan and budget at the rows it picks, pp's lent bytes
//       growing with each walk width,
//       and at every wide scratch a --prefill-chunk can ask for; none may throw.
//   12. The read ahead: one card, pp and tp, both passes and KV forms, 65536 and 131072, the MTP head or the DFlash
//       drafter - its two buffers hold each device's misses a layer under the tier at the rows startup picks, and the
//       plan with that tier fits.
//   13. The prompt pass's widths a shape set is built at: no chunk wider than the widest whose binaries exist.
//   14. Several requests on the KV page pool (--max-num-seqs 2..4): the pool's pages and bytes on each device (every
//       request's K / V, scales and keys at the cap, the table), a request's own state, the plan's kv the pool's plus
//       each request's tails; paged_kv_runs over a scattered table (every piece inside one page, the host order and
//       bytes kv_runs'); and every mode the requests run in - one card (the arithmetic only: Flash-Next never fits
//       one), pp and tp - crossed with l0 / l0-int8, kv bf16 / int8, the MTP head or the DFlash drafter, at 2 and 4
//       requests, at 65536 and the longest --max-len auto keeps an expert cache on every card at: the plan with the
//       tier fits, none refuses to start; with the drafter its term is one request's plus a session a further request
//       and the row tables (dflash_seqs_bytes, on the drafter's card; under tp on card 0, beside its layers).
//   15. A model without a PLE layer (q4d's widths): every pass and mode, 1 and 4 requests, no PLE bytes.
//   16. Qwen4-35B-A3B from its config (q4m's widths): one card, pp and tp x l0 / l0-int8 x kv bf16 / int8 x 1, 2 and 4
//       requests with the MTP head, at 65536 and the longest auto keeps an expert cache at (up to the trained 1M): the
//       plan builds, the pool holds a request's KV at the cap, and with the tier it fits.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <format>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "kernels/qwen4exp_kernels.h"
#include "loader/dflash_layout.h"
#include "loader/qwen4exp_layout.h"
#include "model/dflash.h"
#include "model/qwen4exp.h"
#include "runtime/control.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

namespace {

namespace rq = runtime::qwen4exp;
using model::Q4Placement;
using model::Qwen4ExpDesc;

constexpr size_t kCard = 32530000000ull;   // memory_line()'s device total
constexpr size_t kReserve = 1500000000ull;  // runtime::kDefaultReserveGb

template <class F>
void throws_naming(const std::string& what, F fn) {
  bool ok = false;
  try {
    fn();
  } catch (const std::exception& e) {
    ok = std::string(e.what()).find(what) != std::string::npos;
    if (!ok) std::fprintf(stderr, "threw, but without '%s': %s\n", what.c_str(), e.what());
  }
  if (!ok) std::fprintf(stderr, "expected a refusal naming '%s'\n", what.c_str());
  CHECK(ok);
}

// Flash-Next's DFlash 2 drafter (its config.json's shape), held to model::check_flash_next_dflash.
model::DFlashDesc flash_next_drafter(const Qwen4ExpDesc& d) {
  model::DFlashDesc dd;
  dd.version = 2;
  dd.layers = 5;
  dd.hidden = d.hidden;
  dd.q_heads = 32;
  dd.kv_heads = 8;
  dd.head_dim = 128;
  dd.inter = 7680;
  dd.vocab = d.vocab;
  dd.block = 8;
  dd.mask_id = 248077;
  dd.num_target_layers = d.layers;
  dd.taps = {5, 15, 25, 35, 45};
  dd.window.assign(5, 2048);
  dd.causal.assign(5, false);
  dd.conv_group = 16;
  dd.conv_taps = 2;
  dd.sel_rank = 256;
  dd.sel_top_k = 16;
  dd.eps = 1e-6f;
  dd.theta = 1e4;
  model::check_flash_next_dflash(dd);
  return dd;
}

// The Kv group's bytes of a sizes struct (gpu_state's grouping, as the plan adds them).
template <class S>
size_t gs_kv(const S& s) {
  return runtime::gpu_state::bytes(s, runtime::gpu_state::Group::Kv);
}

// Whether N layers fit `devices` cards under ANY placement (the brute force layers_that_fit must agree with).
bool any_fit(const Qwen4ExpDesc& d, uint32_t n, uint32_t devices, uint32_t max_len, bool mtp) {
  const Qwen4ExpDesc t = rq::truncated(d, n);
  const std::array<size_t, runtime::kPpDevices> caps = {kCard, kCard};
  if (devices == 1) return rq::fits(rq::plan(t, Q4Placement::one(t), max_len, true, mtp), caps, kReserve);
  for (uint32_t s = 1; s < n; ++s)
    if (rq::fits(rq::plan(t, Q4Placement::two(t, s), max_len, true, mtp), caps, kReserve)) return true;
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  const char* budget_path = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--budget-json") == 0 && i + 1 < argc) {
      budget_path = argv[++i];
    } else {
      std::fprintf(stderr, "usage: qwen4exp_plan_test [--budget-json FILE]\n");
      return 2;
    }
  }
  const Qwen4ExpDesc& ours = model::qwen4exp();
  const std::array<size_t, runtime::kPpDevices> caps = {kCard, kCard};

  // --- 1. the persistent sizes ---------------------------------------------------------------------------
  CHECK_EQ(rq::kv_bytes_per_pos(ours), size_t(12) * (2 * 512 * 2 + (128 / 2 + 8) / 4));
  CHECK_EQ(rq::kv_bytes_per_pos(ours), size_t(24792));
  CHECK_EQ(rq::gdn_state_bytes_per_layer(ours), size_t(48) * 128 * 128 * 4);
  CHECK_EQ(rq::conv_ring_bytes_per_layer(ours), size_t(32) * 10240 * 2);   // 32 deep
  CHECK_EQ(rq::ple_state_bytes(ours), size_t(64) + size_t(16) * 10240 * 2);   // the 16-slot id and conv rings
  {
    const uint32_t L = 262144;
    const rq::PersistentSizes ps = rq::persistent_sizes(ours, Q4Placement::one(ours), 0, L);
    CHECK_EQ(ps.gdn_state, size_t(36) * rq::gdn_state_bytes_per_layer(ours));   // 113.2 MB
    CHECK_EQ(ps.kv, size_t(12) * L * 2048);
    CHECK_EQ(ps.idx_keys, size_t(12) * (L / 4) * 72);
    CHECK_EQ(ps.kv + ps.idx_keys, rq::kv_bytes_per_pos(ours) * L);           // ~6.6 GB
    CHECK_EQ(ps.ple, rq::ple_state_bytes(ours));
    CHECK_EQ(ps.control, sizeof(runtime::Control));
    // two cards split at 2: device 0 holds layers 0, 1 (the PLE layer, no QSA), device 1 the rest
    const Q4Placement two = Q4Placement::two(ours, 2);
    const rq::PersistentSizes p0 = rq::persistent_sizes(ours, two, 0, L), p1 = rq::persistent_sizes(ours, two, 1, L);
    CHECK(p0.kv == 64 && p0.idx_keys == 64 && p0.ple == rq::ple_state_bytes(ours) && p1.ple == 64);
    CHECK_EQ(p0.gdn_state + p1.gdn_state, ps.gdn_state);
    CHECK_EQ(p1.kv, ps.kv);
    std::printf("persistent at 262144 (one card): KV + indexer keys %zu B (%.3f GB), GDN state %zu B (%.1f MB), "
                "conv rings %zu B, PLE state %zu B\n", ps.kv_total(), ps.kv_total() / 1e9, ps.gdn_state,
                ps.gdn_state / 1e6, ps.conv_ring, ps.ple);
  }

  // --- 2. N per card ---------------------------------------------------------------------------------------
  uint32_t n_ours_1 = 0, n_ours_2 = 0;
  for (const Qwen4ExpDesc* d : {&ours})
    for (uint32_t L : {32768u, 131072u})
      for (uint32_t dev : {1u, 2u}) {
        const uint32_t n = rq::layers_that_fit(*d, dev, L, true, false, kCard, kReserve);
        CHECK(n >= 4 && n < 48);
        CHECK(any_fit(*d, n, dev, L, false));
        CHECK(!any_fit(*d, n + 1, dev, L, false));
        const Qwen4ExpDesc t = rq::truncated(*d, n);
        const Q4Placement pl = rq::placement_for(t, dev, L, true, false, kCard, kReserve);
        const std::vector<rq::DevicePlan> p = rq::plan(t, pl, L, true, false);
        CHECK(rq::fits(p, caps, kReserve));
        rq::require_fits(p, caps, kReserve);
        const uint32_t n_mtp = rq::layers_that_fit(*d, dev, L, true, true, kCard, kReserve);
        CHECK(n_mtp <= n && any_fit(*d, n_mtp, dev, L, true) && !any_fit(*d, n_mtp + 1, dev, L, true));
        std::printf("layers_that_fit (int8 head, max_len %u, %u card(s) of %.2f GB, reserve %.1f GB): N = %u "
                    "(%u with the MTP head)\n  %s\n",
                    L, dev, kCard / 1e9, kReserve / 1e9, n, n_mtp, rq::describe(p, pl, L, caps, kReserve).c_str());
        if (L == 32768) (dev == 1 ? n_ours_1 : n_ours_2) = n;
      }

  // --- 3. the refusals --------------------------------------------------------------------------------------
  for (const Qwen4ExpDesc* d : {&ours}) {
    const std::vector<rq::DevicePlan> full = rq::plan(*d, Q4Placement::two(*d, rq::pp_split(*d, 32768, true, false).split),
                                                      32768, true, false);
    CHECK(full[0].whole && !rq::fits(full, caps, kReserve));
    throws_naming("its routed experts partly in host memory", [&] { rq::require_fits(full, caps, kReserve); });
    throws_naming(std::to_string(kCard) + " B", [&] { rq::require_fits(full, caps, kReserve); });
  }
  // the expert tier - the whole model on two cards with the budget's fill fits (each device's
  // arenas within its cache: the same count a layer), the planned weights less the host experts; the fill takes the
  // top n by the profile (ties to the lower id) or by id; the forced placements; a model that does not fit even with
  // every expert on host is refused naming the host bytes.
  {
    const size_t eb = loader::q4_gate_up_block_bytes(ours) + loader::q4_down_block_bytes(ours);
    const Q4Placement p2 = Q4Placement::two(ours, rq::pp_split(ours, 32768, true, true, true).split);
    const rq::ExpertBudget b = rq::expert_budget(ours, p2, 32768, true, true, true, caps, kReserve);
    std::vector<uint32_t> prof(size_t(ours.layers) * ours.experts, 7);
    for (uint32_t l = 0; l < ours.layers; ++l) prof[size_t(l) * ours.experts + 500] = 9;   // expert 500 the most routed
    const rq::ExpertTier t = rq::fill_tier(ours, b, &prof);
    std::vector<rq::DevicePlan> pl = rq::plan(ours, p2, 32768, true, true, false, true);
    const size_t w0 = pl[0].weights;
    rq::apply_tier(pl, ours, t);
    CHECK(rq::fits(pl, caps, kReserve) && !t.all());
    for (uint32_t dev = 0; dev < 2; ++dev) {
      const uint32_t n = t.n_vram(b.first[dev]);
      CHECK_EQ(size_t(n), b.cache[dev] / (size_t(b.end[dev] - b.first[dev]) * eb));
      for (uint32_t l = b.first[dev]; l < b.end[dev]; ++l) {
        CHECK_EQ(t.n_vram(l), n);
        CHECK(t.resident(l, 500) && t.resident(l, 0) && t.resident(l, n - 2) && !t.resident(l, n - 1));
      }
      CHECK_EQ(pl[dev].host_experts, size_t(pl[dev].routed_experts - pl[dev].vram_experts) * eb);
    }
    CHECK_EQ(w0 - pl[0].weights, pl[0].host_experts);
    CHECK_EQ(pl[0].host_experts + pl[1].host_experts, t.host_bytes(ours));
    const rq::ExpertTier byid = rq::fill_tier(ours, b, nullptr);
    CHECK(byid.resident(3, 0) && !byid.resident(3, ours.experts - 1) && byid.n_vram(3) == t.n_vram(3));
    CHECK(rq::fill_tier(ours, b, nullptr, "all").all() && rq::fill_tier(ours, b, nullptr, "none").host_bytes(ours) ==
                                                          size_t(ours.layers) * ours.experts * eb);
    const rq::ExpertTier r1 = rq::fill_tier(ours, b, nullptr, "random:0.5:7"), r2 = rq::fill_tier(ours, b, nullptr, "random:0.5:7");
    CHECK(r1.vram == r2.vram && r1.n_vram(0) == ours.experts / 2 && r1.vram != rq::fill_tier(ours, b, nullptr, "random:0.5:8").vram);
    const rq::ExpertTier adv = rq::fill_tier(ours, b, &prof, "adversarial");
    CHECK(!adv.resident(0, 500) && adv.n_vram(0) == t.n_vram(0));
    throws_naming("all, none, random", [&] { rq::fill_tier(ours, b, nullptr, "half"); });
    std::vector<rq::DevicePlan> tiny = rq::plan(ours, p2, 32768, true, true, false, true);
    rq::apply_tier(tiny, ours, rq::fill_tier(ours, b, nullptr, "none"));
    const std::array<size_t, runtime::kPpDevices> small = {size_t(4e9), size_t(4e9)};
    throws_naming("routed experts in pinned host memory", [&] { rq::require_fits(tiny, small, kReserve); });
    std::printf("the whole model with the tier at 32768 on two cards: %u / %u experts a layer resident (f %.3f), "
                "%.2f GB pinned\n", t.n_vram(0), t.n_vram(47), 1.0 - double(t.host_bytes(ours)) / (48.0 * 512 * eb),
                t.host_bytes(ours) / 1e9);
  }
  {
    const Qwen4ExpDesc t38 = rq::truncated(ours, 38);
    const std::vector<rq::DevicePlan> p = rq::plan(t38, Q4Placement::one(t38), 32768, true, false);
    CHECK(!p[0].whole);
    throws_naming("layers [0, 38)", [&] { rq::require_fits(p, caps, kReserve); });
    throws_naming(std::to_string(p[0].total()) + " B", [&] { rq::require_fits(p, caps, kReserve); });
    const Qwen4ExpDesc t4 = rq::truncated(ours, 4);   // the synthetic checkpoints
    for (const Qwen4ExpDesc* d : {&t4}) {
      const std::vector<rq::DevicePlan> p4 = rq::plan(*d, Q4Placement::one(*d), 32768, true, true);
      rq::require_fits(p4, caps, kReserve);
      CHECK_EQ(rq::max_len_that_fits(*d, Q4Placement::one(*d), true, true, caps, kReserve), 262144u);
      std::printf("the synthetic (4 layers, ours, MTP): %s\n", rq::describe(p4, Q4Placement::one(*d), 32768, caps, kReserve).c_str());
    }
    throws_naming("--layers 1", [&] { rq::truncated(ours, 1); });
    throws_naming("--layers 49", [&] { rq::truncated(ours, 49); });
  }

  // --- 4. the split by bytes is the pipeline-parallel ---------------------------------------------------------------------------
  {
    const uint32_t L = 32768;
    const Qwen4ExpDesc t = rq::truncated(ours, n_ours_2);
    const runtime::PpBalance b = rq::pp_split(t, L, true, false);
    const std::vector<size_t> lb = rq::pp_layer_bytes(t, L);
    CHECK_EQ(lb.size(), size_t(t.layers));
    CHECK_EQ(lb[0], loader::q4_layer_bytes(t, 0).total() + rq::gdn_state_bytes_per_layer(t) + rq::conv_ring_bytes_per_layer(t));
    CHECK_EQ(lb[1], loader::q4_layer_bytes(t, 1).total() + rq::gdn_state_bytes_per_layer(t) + rq::conv_ring_bytes_per_layer(t) +
                        rq::ple_state_bytes(t));
    CHECK_EQ(lb[3], loader::q4_layer_bytes(t, 3).total() + size_t(L) * 2048 + size_t(L / 4) * 72 + 8 * 256);   // 8 tail slots
    const size_t ctl = sizeof(runtime::Control), rope = t.rope_table_bytes(L);
    const runtime::PpBalance direct = runtime::pp_balance(
        lb, rope + ctl, loader::q4_final_mixer_bytes(t) + loader::q4_lm_head_bytes(t, true) + rope + ctl);
    CHECK(direct.split == b.split && direct.dev0 == b.dev0 && direct.dev1 == b.dev1);
    // the plan's totals add up the same terms
    const std::vector<rq::DevicePlan> p = rq::plan(t, Q4Placement::two(t, b.split), L, true, false);
    CHECK_EQ(p[0].weights + p[1].weights, loader::q4_device_weight_bytes(t, Q4Placement::one(t), 0, true, false));
    std::printf("pp_split (%u layers, max_len %u): split %u, device 0 %zu B, device 1 %zu B (16b's "
                "pp_balance)\n", t.layers, L, b.split, b.dev0, b.dev1);
  }

  // --- 5. max_len_that_fits, describe, the host table --------------------------------------------------------
  {
    const Qwen4ExpDesc t = rq::truncated(ours, n_ours_1);
    const uint32_t len = rq::max_len_that_fits(t, Q4Placement::one(t), true, false, caps, kReserve);
    CHECK(len >= 32768 && len % runtime::kMaxLenQuantum == 0);
    CHECK(rq::fits(rq::plan(t, Q4Placement::one(t), len, true, false), caps, kReserve));
    if (len < 262144) CHECK(!rq::fits(rq::plan(t, Q4Placement::one(t), len + runtime::kMaxLenQuantum, true, false), caps, kReserve));
    const std::string s = rq::describe(rq::plan(t, Q4Placement::one(t), len, true, false), Q4Placement::one(t), len, caps, kReserve);
    CHECK(s.find("plan at max_len " + std::to_string(len) + " (one card, layers [0, " + std::to_string(n_ours_1) + "))") == 0);
    CHECK(s.find("device 0") != std::string::npos && s.find("weights") != std::string::npos);
    std::printf("max_len_that_fits (%u layers, one card): %u\n", n_ours_1, len);
  }
  const size_t b16 = rq::host_ple_bytes(ours, loader::Q4PleScale::Bf16), f32 = rq::host_ple_bytes(ours, loader::Q4PleScale::F32);
  CHECK_EQ(b16, size_t(320001446) * (160 + 2));
  CHECK_EQ(f32, size_t(320001446) * (160 + 4));
  // --- 6. The decode list --------------------------------------------------------------------------
  {
    const Q4Placement one = Q4Placement::one(ours);
    CHECK_EQ(rq::decode_launches(ours, one), size_t(1 + 36 * 15 + 12 * 19 + 4 + 6));
    CHECK_EQ(rq::decode_launches(ours, one), size_t(779));
    CHECK_EQ(rq::decode_launches(ours, one, true), size_t(779 - 24));   // injected: no score / select
    const Qwen4ExpDesc t4 = rq::truncated(ours, 4);
    CHECK_EQ(rq::decode_launches(t4, Q4Placement::one(t4)), size_t(1 + 3 * 15 + 19 + 4 + 6));
    CHECK_EQ(rq::decode_launches(t4, Q4Placement::one(t4)), size_t(75));
    for (uint32_t s : {2u, 24u, 47u}) {   // two cards: +1 (the materialising _Y_NN)
      const Q4Placement two = Q4Placement::two(ours, s);
      CHECK_EQ(rq::decode_launches(ours, two), size_t(780));
      CHECK_EQ(rq::device_launches(ours, two, 0) + rq::device_launches(ours, two, 1),
               size_t(780));
    }
    // split at the PLE layer: device 1's PLE prologue folds nothing (the landed H is materialised) - +0
    CHECK_EQ(rq::decode_launches(ours, Q4Placement::two(ours, 1)), size_t(779));
    CHECK_EQ(rq::decode_launches(t4, Q4Placement::two(t4, 2)), size_t(76));
    // the scratch: the score row [M][max_len / 4] fp32 is the term that scales
    const rq::ScratchSizes s32 = rq::scratch_sizes(ours, 32768), s256 = rq::scratch_sizes(ours, 262144);
    CHECK_EQ(s256.scores, size_t(65536) * 4);
    CHECK_EQ(s256.total() - s32.total(), s256.scores - s32.scores);
    CHECK_EQ(s256.list, size_t(12) * rq::kListRow * 4);
    CHECK_EQ(s256.partials, size_t(2) * 13312 * 4);   // q||gate||k||v S2 is the widest
    CHECK_EQ(rq::landing_layout(ours).resid_bytes, size_t(20480));
    CHECK_EQ(rq::landing_layout(ours).sumsq_bytes, size_t(0));
    // the plan with the scratch: --layers 18 on one card and 38 on two at 32768 fit, 48 refused
    const Qwen4ExpDesc i18 = rq::truncated(ours, 18), i38 = rq::truncated(ours, 38);
    CHECK(rq::fits(rq::plan(i18, Q4Placement::one(i18), 32768, true, false), caps, kReserve));
    const Q4Placement p38 = rq::placement_for(i38, 2, 32768, true, false, kCard, kReserve);
    CHECK(rq::fits(rq::plan(i38, p38, 32768, true, false), caps, kReserve));
    const Q4Placement p48 = Q4Placement::two(ours, rq::pp_split(ours, 32768, true, false).split);
    throws_naming("its routed experts partly in host memory", [&] { rq::require_fits(rq::plan(ours, p48, 32768, true, false), caps, kReserve); });
    const std::vector<rq::DevicePlan> pd = rq::plan(i18, Q4Placement::one(i18), 32768, true, false, true);
    CHECK_EQ(pd[0].scratch, rq::scratch_sizes(i18, 32768).total() + rq::tap_bytes(i18));
    std::printf("decode: %zu launches a token at 48 layers on one card, %zu injected, 75 at --layers 4, "
                "+1 on two cards; decode scratch %zu B at 32768, %zu B at 262144; --layers 18 / 38 at 32768 "
                "fit one / two cards (split %u)\n", rq::decode_launches(ours, one),
                rq::decode_launches(ours, one, true),
                s32.total(), s256.total(), p38.split);
  }
  // --- 7. The prefill chunk --------------------------------------------------------------------------
  {
    // the launches per chunk (the formula, asserted; printed): a gated residual 4, a GDN layer 84, a QSA layer 73 +
    // score / select (sparse rows) + flash (dense rows) + sparse (sparse rows), the PLE layer + 31, device 0 + 1
    // phase 2: gdn_chunk_q4_launches() is 9 (conv + l2norm in one launch): 6 (the intra-chunk stages in one
    // launch). The MoE block: 9 (router,
    // route, the sort's three launches, gather, one fused GEMM a projection, combine; our int4 shared expert);
    // the router and a||b are a slab re-lay + pf_gemm each - the MoE 10, a||b 2
    const size_t moe = 10;
    // a gated residual: combine, the down slab + pf_gemm, q4_hc_up_act, then past 1024 rows the up linear in one slab
    // + pf_gemm with the fin in its epilogue, at most 1024 rows (hc_short) its 10 slabs + pf_gemm and q4_hc_up_fin
    const size_t hc = 1 + 2 + 1 + 2, hc_short = 1 + 2 + 1 + 20 + 1;
    const size_t gdn = 2 * hc + 32 + 2 + rq::gdn_chunk_q4_launches() + 6 + moe,
                 qsa = 2 * hc + 26 + 2 + 3 + 1 + 6 + moe, ple = 1 + 1 + 26 + 3;
    const size_t gdn_short = gdn + 2 * (hc_short - hc), qsa_short = qsa + 2 * (hc_short - hc);
    CHECK_EQ(rq::gdn_chunk_q4_launches(), size_t(6));
    CHECK_EQ(gdn, size_t(62) + rq::gdn_chunk_q4_launches());
    CHECK_EQ(qsa, size_t(60));
    CHECK_EQ(rq::pf_batches_gu(ours), 7u);
    CHECK_EQ(rq::pf_batches_dn(ours), 4u);
    CHECK_EQ(rq::pf_batch_blocks_gu(ours), 81u);
    CHECK_EQ(rq::pf_batch_blocks_dn(ours), 163u);
    CHECK_EQ(rq::pf_tiles(ours, rq::kPfC), 1200u);
    CHECK_EQ(rq::pf_dense_rows(0, 2048), 2048u);
    CHECK_EQ(rq::pf_dense_rows(1000, 2048), 1051u);
    CHECK_EQ(rq::pf_dense_rows(2000, 2048), 51u);
    CHECK_EQ(rq::pf_dense_rows(2048, 2048), 3u);
    CHECK_EQ(rq::pf_dense_rows(4096, 2048), 0u);
    CHECK_EQ(rq::pf_dense_rows(2048, 2), 2u);
    const Qwen4ExpDesc t4 = rq::truncated(ours, 4);
    const Q4Placement one4 = Q4Placement::one(t4);
    struct Case { uint32_t pos, C; size_t want; const char* what; };
    for (const Case c : {Case{0, 2048, 1 + 3 * gdn + qsa + 1 + ple, "pos 0 (all dense)"},
                         Case{2048, 2048, 1 + 3 * gdn + qsa + 4 + ple, "pos 2048 (3 dense, 2045 sparse)"},
                         Case{4096, 2048, 1 + 3 * gdn + qsa + 3 + ple, "pos 4096 (all sparse)"},
                         Case{2000, 300, 1 + 3 * gdn_short + qsa_short + 4 + ple, "pos 2000 (51 dense of 300)"}}) {
      const size_t n = rq::prefill_chunk_launches(t4, one4, c.pos, c.C);
      CHECK_EQ(n, c.want);
      std::printf("prefill: --layers 4 chunk at %s: %zu launches\n", c.what, n);
    }
    CHECK_EQ(rq::prefill_chunk_launches(t4, one4, 4096, 2048, true), 1 + 3 * gdn + qsa + 1 + ple);   // injected
    const Q4Placement one48 = Q4Placement::one(ours);
    const size_t n48_0 = rq::prefill_chunk_launches(ours, one48, 0, 2048), n48_s = rq::prefill_chunk_launches(ours, one48, 4096, 2048);
    CHECK_EQ(n48_0, 1 + 36 * gdn + 12 * (qsa + 1) + ple);
    CHECK_EQ(n48_s, 1 + 36 * gdn + 12 * (qsa + 3) + ple);
    // two cards: device 0 ends with _Y_NN (+1); a split at the PLE layer: device 1's prologue folds nothing (-1)
    const Q4Placement two = Q4Placement::two(ours, 24);
    CHECK_EQ(rq::prefill_chunk_launches(ours, two, 4096, 2048), n48_s + 1);
    CHECK_EQ(rq::prefill_chunk_launches(ours, Q4Placement::two(ours, 1), 4096, 2048), n48_s);
    CHECK_EQ(rq::prefill_device_launches(ours, two, 0, 4096, 2048) + rq::prefill_device_launches(ours, two, 1, 4096, 2048),
             n48_s + 1);
    // the scratch: the score rows [kPfC][max_len / 4] fp32 are the term that scales
    const Qwen4ExpDesc i18 = rq::truncated(ours, 18), i38 = rq::truncated(ours, 38);
    const rq::PrefillSizes p32 = rq::prefill_sizes(i18, 32768), p128 = rq::prefill_sizes(i18, 131072);
    CHECK_EQ(p128.scores, size_t(2048) * 32768 * 4);
    CHECK_EQ(p128.total() - p32.total(), p128.scores - p32.scores);
    // one gate||up block (lent memory, no chunk writes it), the mw sort's counts and items
    CHECK_EQ(p32.w, rq::pf_block_gu_bytes(i18));
    CHECK_EQ(p32.cnt, size_t(32) * 512 * 4);
    CHECK_EQ(rq::pf_items(i18, 2048), uint32_t(856));   // (20480 + 512 x 63) / 64 + 32
    CHECK_EQ(p32.items, size_t(856) * 16);
    CHECK_EQ(p32.lists, size_t(4) * 2048 * rq::kListRow * 4);   // --layers 18: QSA layers 3, 7, 11, 15
    CHECK(p32.total() > size_t(0.8e9) && p128.total() < size_t(2.2e9));
    CHECK_EQ(rq::pf_landing_layout(ours).resid_bytes, size_t(2048) * 10240 * 2);
    CHECK_EQ(rq::pf_landing_layout(ours).sumsq_bytes, size_t(0));
    // the plan with prefill (32768): the prefill scratch is planned; the N that fit
    const std::vector<rq::DevicePlan> pp = rq::plan(i18, Q4Placement::one(i18), 32768, true, false, false, true);
    CHECK_EQ(pp[0].prefill_scratch, p32.total() + rq::pf_ring_bytes(i18, 0));   // + the read ahead's rows (the buffers
                                                                               // come with the tier: apply_tier)
    // two cards walk the chunks in pairs - each device also holds the pair's first chunk's H, inj and y
    // rows; a pair reads through the read ahead when its rows together reach kPfRingMinRows (a chunk alone: its own)
    CHECK_EQ(rq::pf_pair_bytes(i18), size_t(2048) * (10240 * 2 + 4 * 4 + 2560 * 2));
    for (uint32_t dev = 0; dev < 2; ++dev)
      CHECK_EQ(rq::prefill_state(i18, 2, dev, 32768),
               p32.total() + rq::pf_link_bytes(i18, dev) + rq::pf_pair_bytes(i18) + rq::pf_ring_bytes(i18, 0));
    CHECK_EQ(rq::prefill_state(i18, 1, 0, 32768), p32.total() + rq::pf_ring_bytes(i18, 0));
    CHECK(rq::pf_ring_staged(2048, 2048) && rq::pf_ring_staged(2048, 0) && rq::pf_ring_staged(640, 640));
    CHECK(!rq::pf_ring_staged(1279, 0) && !rq::pf_ring_staged(640, 639) && !rq::pf_ring_staged(64, 64));
    const uint32_t n1d = rq::layers_that_fit(ours, 1, 32768, true, false, kCard, kReserve, false);
    const uint32_t n1p = rq::layers_that_fit(ours, 1, 32768, true, false, kCard, kReserve, true);
    const uint32_t n2d = rq::layers_that_fit(ours, 2, 32768, true, false, kCard, kReserve, false);
    const uint32_t n2p = rq::layers_that_fit(ours, 2, 32768, true, false, kCard, kReserve, true);
    CHECK(n1p >= 1 && n1p <= n1d && n2p >= 1 && n2p <= n2d);
    const Qwen4ExpDesc t1p = rq::truncated(ours, n1p), t2p = rq::truncated(ours, n2p);
    CHECK(rq::fits(rq::plan(t1p, Q4Placement::one(t1p), 32768, true, false, false, true), caps, kReserve));
    const Q4Placement p2p = rq::placement_for(t2p, 2, 32768, true, false, kCard, kReserve, true);
    CHECK(rq::fits(rq::plan(t2p, p2p, 32768, true, false, false, true), caps, kReserve));
    // --max-len auto with prefill planned at --layers 18 (one card) and 38 (two): the length that fits (0 if none)
    const uint32_t len_d = rq::max_len_that_fits(i18, Q4Placement::one(i18), true, false, caps, kReserve, 0, false);
    const uint32_t len_p = rq::max_len_that_fits(i18, Q4Placement::one(i18), true, false, caps, kReserve, 0, true);
    const Q4Placement p38 = rq::placement_for(i38, 2, runtime::kMinAutoMaxLen, true, false, kCard, kReserve, true);
    const uint32_t len_2p = rq::max_len_that_fits(i38, p38, true, false, caps, kReserve, 0, true);
    CHECK(len_p <= len_d);
    std::printf("prefill: 48 layers one card %zu launches a chunk at pos 0, %zu all sparse (+1 on two cards); prefill scratch "
                "--layers 18: %zu B at 32768 (scores %zu, weight batch %zu, xg %zu, GDN %zu, lists %zu), %zu B at 131072\n",
                n48_0, n48_s, p32.total(), p32.scores, p32.w, p32.xg, p32.gdn, p32.lists, p128.total());
    std::printf("prefill: at 32768 with the int8 head: layers_that_fit one card %u decode-only / %u with "
                "prefill, two cards %u / %u; max_len auto --layers 18 one card %u decode-only / %u with prefill; --layers "
                "38 two cards (split %u) %u with prefill\n", n1d, n1p, n2d, n2p, len_d, len_p, p38.split, len_2p);
  }
  // --- 7. The routed-expert budget ------------------------------------------------------------------
  double f_ours_32k = 0;
  {
    std::FILE* out = budget_path ? std::fopen(budget_path, "w") : nullptr;
    if (budget_path && !out) {
      std::fprintf(stderr, "qwen4exp_plan_test: cannot write %s\n", budget_path);
      return 1;
    }
    const size_t block = loader::q4_gate_up_block_bytes(ours) + loader::q4_down_block_bytes(ours);
    CHECK_EQ(block, size_t(1740800) + 870400);
    CHECK_EQ(loader::q4_layer_bytes(ours, 0).experts(), size_t(1336934400));
    size_t lines = 0;
    for (const Qwen4ExpDesc* d : {&ours})
      for (uint32_t devices : {1u, 2u})
        for (uint32_t L : {4096u, 32768u, 131072u, 262144u})
          for (bool mtp : {false, true})
            for (bool prefill : {false, true}) {
              const Q4Placement pl = devices == 1 ? Q4Placement::one(*d)
                                                  : Q4Placement::two(*d, rq::pp_split(*d, L, true, mtp, prefill).split);
              const std::vector<rq::DevicePlan> p = rq::plan(*d, pl, L, true, mtp, false, prefill);
              const rq::ExpertBudget b = rq::expert_budget(*d, pl, L, true, mtp, prefill, caps, kReserve);
              CHECK(b.max_len == L && b.devices == devices && b.mtp == mtp && b.prefill == prefill && b.int8_head);
              CHECK_EQ(b.routed_total, size_t(d->layers) * d->experts * block);
              size_t sum_cache = 0;
              for (uint32_t dev = 0; dev < devices; ++dev) {
                size_t routed = 0;
                for (uint32_t l = pl.first(dev); l < pl.end(dev); ++l)
                  routed += size_t(d->experts) * (loader::q4_gate_up_block_bytes(*d) + loader::q4_down_block_bytes(*d));
                CHECK_EQ(b.first[dev], pl.first(dev));
                CHECK_EQ(b.end[dev], pl.end(dev));
                CHECK_EQ(b.non_routed[dev] + routed, p[dev].total());   // byte for byte
                const size_t used = b.non_routed[dev] + kReserve + 2 * b.ring[dev];   // with prefill the read ahead
                CHECK_EQ(b.cache[dev], used >= caps[dev] ? size_t(0) : caps[dev] - used);
                if (prefill) {   // its buffers: one layer's misses at the count a layer, the largest that leaves room
                  const size_t x = b.expert_bytes, Lh = pl.count(dev), n = b.cache[dev] / (Lh * x);
                  CHECK_EQ(b.ring[dev], (d->experts - n) * x);
                  CHECK(n == d->experts || (Lh * (n + 1) + 2 * (d->experts - n - 1)) * x > b.cache[dev] + 2 * b.ring[dev]);
                } else {
                  CHECK_EQ(b.ring[dev], size_t(0));
                }
                sum_cache += b.cache[dev];
              }
              for (uint32_t dev = devices; dev < runtime::kPpDevices; ++dev)
                CHECK(b.cache[dev] == 0 && b.non_routed[dev] == 0);
              const double f = std::min(1.0, double(sum_cache) / double(b.routed_total));
              CHECK_NEAR(b.f(), f, 1e-12);
              CHECK(b.f() > 0 && b.f() < 1);   // the full model fits neither one nor two cards whole
              const std::string j = rq::budget_json(b);
              CHECK(j.front() == '{' && j.back() == '}' && j.find('\n') == std::string::npos);
              CHECK(j.find("\"max_len\":" + std::to_string(L) + ",") != std::string::npos);
              CHECK(j.find("\"devices\":" + std::to_string(devices) + ",") != std::string::npos);
              CHECK(j.find("\"dense\":\"int4\"") != std::string::npos);
              CHECK(j.find("\"cache\":[") != std::string::npos && j.find("\"f\":") != std::string::npos);
              std::printf("budget-json %s\n", j.c_str());
              if (out) std::fprintf(out, "%s\n", j.c_str());
              ++lines;
              if (devices == 2 && L == 32768 && mtp && prefill) f_ours_32k = b.f();
            }
    CHECK_EQ(lines, size_t(32));
    // The per-token byte model the projection reads (D and R; table): R = 48 x 10 experts,
    // R + D = every layer's read per token + the final mixer + the int8 lm_head; ours ~3.712 GB of D.
    for (const Qwen4ExpDesc* d : {&ours}) {
      const rq::ExpertBudget b = rq::expert_budget(*d, Q4Placement::one(*d), 32768, true, true, true, caps, kReserve);
      size_t reads = 0;
      for (uint32_t l = 0; l < d->layers; ++l) reads += loader::q4_layer_read_per_token(*d, l);
      CHECK_EQ(b.read_routed, size_t(48) * 10 * block);
      CHECK_EQ(b.read_non_routed + b.read_routed,
               reads + loader::q4_final_mixer_bytes(*d) + loader::q4_lm_head_bytes(*d, true));
      CHECK(b.read_mtp_step > loader::q4_lm_head_bytes(*d, true) && b.read_mtp_step < loader::q4_mtp_bytes(*d) +
                                                                                       loader::q4_lm_head_bytes(*d, true));
      std::printf("offload: per decode token: R %.3f GB, D %.3f GB (derived: 1.253 / 3.712), an MTP "
                  "draft step %.3f GB\n", b.read_routed / 1e9,
                  b.read_non_routed / 1e9, b.read_mtp_step / 1e9);
    }
    // Monotone in max_len: every term of the plan is non-decreasing, so the cache is not increasing.
    for (bool mtp : {false, true}) {
      const auto f_at = [&](uint32_t L) {
        return rq::expert_budget(ours, Q4Placement::two(ours, rq::pp_split(ours, L, true, mtp, true).split), L, true,
                                 mtp, true, caps, kReserve).f();
      };
      CHECK(f_at(4096) >= f_at(32768) && f_at(32768) >= f_at(131072) && f_at(131072) >= f_at(262144));
    }
    if (out) std::fclose(out);
    // section 2's ~0.83 at 32k on two cards (derived there by hand); record states the difference.
    std::printf("offload: f (ours, two cards, 32768, int8 head + MTP head + prefill scratch) = %.4f against the offload model's "
                "~0.83 (%+.4f)%s%s\n", f_ours_32k, f_ours_32k - 0.83, budget_path ? "; budget lines -> " : "",
                budget_path ? budget_path : "");
  }
  // --- 8. Tensor parallel ---------------------------------------------------------------
  {
    const Qwen4ExpDesc c0 = model::q4_tp_card(ours, 0), c1 = model::q4_tp_card(ours, 1);
    CHECK_EQ(c0.qkvz_n(), 8192u);
    CHECK_EQ(c0.qkvg_n(), 6656u);
    CHECK_EQ(c0.conv_rows(), 5120u);
    CHECK_EQ(c0.gdn_z_n(), 3072u);
    CHECK_EQ(c0.q_n(), 3072u);
    CHECK_EQ(c0.vocab, 124160u);
    CHECK_EQ(c0.vocab_used + c1.vocab_used, ours.vocab_used);
    CHECK_EQ(loader::q4_gate_up_block_bytes(c0) + loader::q4_down_block_bytes(c0), size_t(1305600));
    for (uint32_t l : {0u, 1u, 3u}) {   // a GDN layer, the PLE layer, a QSA layer
      const loader::Q4LayerBytes o = loader::q4_layer_bytes(ours, l), h = loader::q4_layer_bytes(c0, l);
      CHECK_EQ(h.hc_attn + h.hc_mlp + h.router + h.qsa_idx + h.qsa_small + h.ple,
               o.hc_attn + o.hc_mlp + o.router + o.qsa_idx + o.qsa_small + o.ple);
      CHECK_EQ(2 * h.experts(), o.experts());
      CHECK_EQ(2 * h.shared(), o.shared());
      CHECK_EQ(2 * (h.gdn_qkvz + h.gdn_out + h.qsa_qkvg + h.qsa_o), o.gdn_qkvz + o.gdn_out + o.qsa_qkvg + o.qsa_o);
      CHECK_EQ(h.gdn_ab, o.gdn_ab);   // a||b: the card's 48 real columns of 128, as one card's 96
    }
    throws_naming("not the tensor-parallel form", [&] { rq::tp_plan(ours, Q4Placement::two(ours, 24), 16384, true, false); });
    const rq::ExpertBudget pp = rq::expert_budget(ours, Q4Placement::two(ours, rq::pp_split(ours, 16384, true, false, true).split),
                                                  16384, true, false, true, caps, kReserve);
    const rq::ExpertBudget t0 = rq::tp_expert_budget(ours, Q4Placement::tp2(ours, model::Q4TpEnds::Split), 16384, true,
                                                     false, true, caps, kReserve);
    CHECK_EQ(2 * t0.read_routed, pp.read_routed);
    std::printf("tp plan: a card's reads a token: D %.3f GB (derivation 2.53: the hyper-connections 1.29 whole + "
                "half of the rest - it halved the router, indexer and PLE projections, which stay whole), R %.3f GB "
                "(0.627); one card's D %.3f, R %.3f\n", t0.read_non_routed / 1e9, t0.read_routed / 1e9,
                pp.read_non_routed / 1e9, pp.read_routed / 1e9);
    struct Cfg {
      const char* what;
      uint32_t max_len;
      bool mtp, prefill;
    };
    const double ple = rq::host_ple_bytes(ours, loader::Q4PleScale::Bf16);
    for (const Cfg& g : {Cfg{"b70-decode (16384, plain, prefill)", 16384, false, true},
                         Cfg{"b70-serve (65536, the MTP head, prefill)", 65536, true, true}}) {
      const rq::ExpertBudget p2 = rq::expert_budget(ours, Q4Placement::two(ours, rq::pp_split(ours, g.max_len, true, g.mtp, true).split),
                                                    g.max_len, true, g.mtp, g.prefill, caps, kReserve);
      std::printf("tp plan: %s: pp f %.4f (cache %.3f / %.3f GB)\n", g.what, p2.f(), p2.cache[0] / 1e9, p2.cache[1] / 1e9);
      for (model::Q4TpEnds e : {model::Q4TpEnds::Both, model::Q4TpEnds::Split}) {
        const Q4Placement tp = Q4Placement::tp2(ours, e);
        const std::vector<rq::DevicePlan> pl = rq::tp_plan(ours, tp, g.max_len, true, g.mtp, false, g.prefill);
        const rq::ExpertBudget b = rq::tp_expert_budget(ours, tp, g.max_len, true, g.mtp, g.prefill, caps, kReserve);
        size_t host = 0;
        for (uint32_t r = 0; r < 2; ++r) {
          const size_t routed = size_t(48) * 512 * b.expert_bytes;
          CHECK_EQ(b.non_routed[r] + routed, pl[r].total());
          const uint32_t n = uint32_t(rq::tp_card_f(b, r) * 512 + 0.5);
          host += size_t(48) * (512 - n) * b.expert_bytes;
          std::printf("tp plan:   tp ends %s card %u: weights %.3f GB (non-routed %.3f), kv %.3f, state+scratch+link "
                      "%.3f, prefill %.3f; cache %.3f GB -> %u experts a layer, f %.4f\n", model::q4_tp_ends_name(e), r,
                      pl[r].weights / 1e9, (pl[r].weights - routed) / 1e9, pl[r].kv / 1e9, pl[r].decode_state / 1e9,
                      pl[r].prefill_scratch / 1e9, b.cache[r] / 1e9, n, rq::tp_card_f(b, r));
        }
        std::printf("tp plan:   tp ends %s: pinned %.2f GB (the PLE table %.2f + both cards' host halves %.2f)\n",
                    model::q4_tp_ends_name(e), (ple + host) / 1e9, ple / 1e9, host / 1e9);
      }
    }
  }
  // --- 9. The prompt pass's chunk rows (pf_chunk_choice) ----------------------------------------------------
  // The 4096-row scratch against the 2048-row one at the default settings (the int8 head, the MTP head, the 1.5 GB
  // reserve, 32.53 GB cards) - the whole model one card, pp (the split chosen at 2048) and tp (the embedding in host RAM):
  // what it adds to each card's plan (the prompt pass's experts), what of that decode keeps out of the experts' reach,
  // the projected decode either way and the rule's pick, with the routes uniform (no profile here: the test machine's profile,
  // beside the checkpoint, decides at load). --layers 18 on one card (every expert resident): the wide chunk.
  {
    const size_t xb = loader::q4_gate_up_block_bytes(ours) + loader::q4_down_block_bytes(ours);
    for (uint32_t L : {32768u, 65536u, 131072u}) {
      const rq::PrefillSizes n = rq::prefill_sizes(ours, L), w = rq::prefill_sizes(ours, L, rq::kPfCWide);
      CHECK(w.total() > n.total() && w.slab == n.slab && w.w == n.w && w.scores == 2 * n.scores && w.lists == 2 * n.lists);
      CHECK_EQ(rq::pf_lend_bytes(ours, L, rq::kPfC, nullptr, size_t(1) << 28),
               n.xg + n.w + n.h + n.partials + n.slab + n.gdn + n.o + n.q16 + n.attn_out + n.idx_f32 + n.xn + n.x +
                   n.down_f32 + n.y + (size_t(2) << 28));
      struct Form {
        const char* what;
        Q4Placement pl;
        bool tp;
      };
      for (const Form& f : {Form{"one card", Q4Placement::one(ours), false},
                            Form{"pp", Q4Placement::two(ours, rq::pp_split(ours, L, true, true, true).split), false},
                            Form{"tp", Q4Placement::tp2(ours, model::Q4TpEnds::Split), true}}) {
        if (f.tp && L > 65536) continue;
        const auto at = [&](uint32_t rows) {
          return f.tp ? rq::tp_expert_budget(ours, f.pl, L, true, true, true, caps, kReserve, rows)
                      : rq::expert_budget(ours, f.pl, L, true, true, true, caps, kReserve, rows);
        };
        const rq::ExpertBudget bn = at(rq::kPfC), bw = at(rq::kPfCWide);
        CHECK(bn.pf_rows == rq::kPfC && bw.pf_rows == rq::kPfCWide);
        const rq::PfChunkChoice c = rq::pf_chunk_choice(ours, bn, bw, nullptr, f.tp);
        const size_t eb = f.tp ? bn.expert_bytes : xb;
        for (uint32_t i = 0; i < bn.devices; ++i) {
          CHECK(c.grow[i] > c.held[i] && c.held[i] > 0);
          std::printf("wide scratch: %s at %u, card %u: the 4096-row scratch adds %.3f GB (%zu experts%s of %zu cached), decode "
                      "keeps %.3f GB of it (%zu)\n", f.what, L, i, c.grow[i] / 1e9, c.grow[i] / eb, f.tp ? " halves" : "",
                      bn.cache[i] / eb, c.held[i] / 1e9, c.held[i] / eb);
        }
        std::printf("wide scratch: %s at %u: projected decode %.3f -> %.3f ms a token (%+.2f %%, uniform routes): %u rows\n",
                    f.what, L, c.ms_narrow, c.ms_wide, 100 * (c.ms_wide / c.ms_narrow - 1), c.rows);
        if (bn.devices == 2) CHECK_EQ(c.rows, rq::kPfCWide);   // two cards: the wide chunk at every length
      }
    }
    const Qwen4ExpDesc i18 = rq::truncated(ours, 18);
    const Q4Placement p18 = Q4Placement::one(i18);
    const rq::PfChunkChoice c18 =
        rq::pf_chunk_choice(i18, rq::expert_budget(i18, p18, 32768, true, false, true, caps, kReserve),
                            rq::expert_budget(i18, p18, 32768, true, false, true, caps, kReserve, rq::kPfCWide), nullptr,
                            false);
    CHECK_EQ(c18.rows, rq::kPfCWide);
    CHECK(rq::fits(rq::plan(i18, p18, 32768, true, false, false, true, rq::kPfCWide), caps, kReserve));
    std::printf("wide scratch: --layers 18 one card at 32768 (every expert resident): %u rows, the scratch +%.3f GB\n", c18.rows,
                c18.grow[0] / 1e9);
  }
  // --- 10. The DFlash drafter's rows (--spec dflash) --------------------------------------
  {
    const model::DFlashDesc dd = flash_next_drafter(ours);
    const loader::DraftFormat i8 = loader::DraftFormat::Int8;
    const uint32_t L = 32768;
    // the drafter's weights and the 2-bit copy of the int8 head (runtime::dflash::drafter_plan's candidate term)
    const size_t weights = runtime::dflash::drafter_plan(dd, ours.hidden, ours.vocab, i8, true).weights;
    const size_t want = rq::dflash_plan_bytes(dd, ours.hidden, ours.vocab, L, i8);
    CHECK(want > weights);
    const size_t verify_extra =
        rq::scratch_sizes(ours, L, rq::kDfRows).total() -
        rq::scratch_sizes(ours, L, rq::kM).total();
    // one card: the drafter's bytes in `drafter`, the head's not in `weights`, the total the sum of its parts
    const auto p0 = rq::plan(ours, Q4Placement::one(ours), L, true, false);
    const auto pm = rq::plan(ours, Q4Placement::one(ours), L, true, true);
    const auto pd = rq::plan(ours, Q4Placement::one(ours), L, true, false, false, false, rq::kPfC, &dd, i8);
    CHECK(pd[0].dflash && !pd[0].mtp && pd[0].drafter == want);
    CHECK_EQ(pd[0].weights, p0[0].weights);      // the MTP head is not loaded under --spec dflash
    CHECK(pd[0].weights != pm[0].weights);
    CHECK_EQ(pd[0].scratch - p0[0].scratch, verify_extra);   // the verify rows: the 8-row lists'
    const rq::VerifySizes vs = rq::verify_sizes(ours, Q4Placement::one(ours), 0, rq::kDfRows);
    CHECK_EQ(pd[0].state - p0[0].state, vs.gdn_pend + vs.ple_gated + vs.ple_gn + vs.wide_idx);
    CHECK_EQ(pd[0].total(),
             pd[0].model + pd[0].kv + pd[0].decode_state + pd[0].prefill_scratch + pd[0].int8 + pd[0].drafter);
    // pp: the drafter lives on device 1, beside the output head
    const Q4Placement p2 = Q4Placement::two(ours, rq::pp_split(ours, L, true, false, false, &dd, i8).split);
    const auto pd2 = rq::plan(ours, p2, L, true, false, false, false, rq::kPfC, &dd, i8);
    CHECK(!pd2[0].dflash && pd2[0].drafter == 0 && pd2[1].dflash && pd2[1].drafter == want);
    CHECK_EQ(pd2[1].weights, rq::plan(ours, p2, L, true, false)[1].weights);
    // the expert budget: the drafter's bytes lower the cache on its card, so fewer experts fit there
    const auto pd_plain = rq::plan(ours, p2, L, true, false);
    const size_t extra0 = pd2[0].total() - pd_plain[0].total();   // the verify rows, as with the MTP head
    const size_t extra1 = pd2[1].total() - pd_plain[1].total();   // the verify rows + the drafter's bytes
    CHECK(extra1 > extra0);   // device 1 also carries the drafter (pd2[1].drafter == want, checked above)
    const auto b0 = rq::expert_budget(ours, p2, L, true, false, false, caps, kReserve);
    const auto bd = rq::expert_budget(ours, p2, L, true, false, false, caps, kReserve, rq::kPfC, &dd, i8);
    CHECK_EQ(bd.cache[0], b0.cache[0] >= extra0 ? b0.cache[0] - extra0 : 0);
    CHECK_EQ(bd.cache[1], b0.cache[1] >= extra1 ? b0.cache[1] - extra1 : 0);
    CHECK(bd.f() <= b0.f() + 1e-12);
    // tp: the drafter split - its layers, ring and buffers on card 0, the int8 head, the selector and the staging on
    // card 1; the two cards' terms add up to the whole drafter beside the whole head
    {
      const Q4Placement tp = Q4Placement::tp2(ours, model::Q4TpEnds::Split);
      const auto pt = rq::tp_plan(ours, tp, L, true, false, false, false, rq::kPfC, &dd, i8);
      const size_t head = rq::tp_drafter_split_head_bytes(dd, ours.hidden, ours.vocab, L, i8);
      CHECK(pt[0].dflash && pt[1].dflash && head > 0);
      CHECK_EQ(pt[0].drafter + pt[1].drafter, want + rq::tp_drafter_head_bytes(ours));
      CHECK(pt[0].drafter > pt[1].drafter - rq::tp_drafter_head_bytes(ours));
      std::printf("dflash tp: card 0 %.3f GB (the layers), card 1 %.3f GB (the int8 head %.3f + the head side %.3f + "
                  "the staging)\n", pt[0].drafter / 1e9, pt[1].drafter / 1e9, rq::tp_drafter_head_bytes(ours) / 1e9,
                  head / 1e9);
    }
    std::printf("dflash (--spec dflash, int8 linears): weights %.3f GB + buffers %.3f GB = %.3f GB on the last device; "
                "pp device 1 experts that fit %zu -> %zu (f %.4f -> %.4f); one card total %.3f GB\n",
                weights / 1e9, (want - weights) / 1e9, want / 1e9, b0.cache[1] / b0.expert_bytes,
                bd.cache[1] / bd.expert_bytes, b0.f(), bd.f(), pd[0].total() / 1e9);
  }
  // --- 11. Startup's planning at every prompt-pass scratch ------------------------------------------------
  // the calls cli/qwen4exp_decode.h makes before a load (host memory and the routing profile aside: every wide
  // candidate is tried), then the plan and budget at every scratch width
  {
    const Q4Placement tp = Q4Placement::tp2(ours, model::Q4TpEnds::Split);
    size_t cases = 0;
    for (const bool pf_int8 : {false, true})
      for (const bool kv8 : {false, true})
        for (const uint32_t L : {65536u, 98304u, 131072u})
          for (const bool mtp : {false, true}) {
            Qwen4ExpDesc d = ours;
            d.pf_int8 = pf_int8;
            d.kv8 = kv8;
            const std::string what = std::string(pf_int8 ? "l0-int8" : "l0") + (kv8 ? ", kv int8" : ", kv bf16") +
                                     " at " + std::to_string(L) + (mtp ? ", MTP" : "");
            const auto tp_at = [&](uint32_t rows) {
              return rq::tp_expert_budget(d, tp, L, true, mtp, true, caps, kReserve, rows);
            };
            const Q4Placement pp = Q4Placement::two(d, rq::pp_split(d, L, true, mtp, true).split);
            const auto pp_at = [&](uint32_t rows) {
              return rq::expert_budget(d, pp, L, true, mtp, true, caps, kReserve, rows);
            };
            try {
              // tp's chunk choice, host memory holding the long scratch's tier or not
              for (const bool host : {true, false}) {
                const auto fits = [&](const rq::ExpertBudget&) { return host; };
                const rq::PfChunkChoice ct = rq::tp_chunk_choice(d, L, tp_at, fits, nullptr);
                (void)rq::tp_plan(d, tp, L, true, mtp, false, true, ct.rows);
                (void)tp_at(ct.rows);
                CHECK(ct.wide == (host && L <= rq::kPfCLongMaxLen ? rq::kPfCLong : rq::kPfCWide));
              }
              {   // pp: the 4096-row chunk (its 8192 rows measured slower: kPfCLong is tp's)
                const rq::PfChunkChoice cp = rq::pf_chunk_choice(d, pp_at(rq::kPfC), pp_at(rq::kPfCWide), nullptr, false);
                (void)rq::plan(d, pp, L, true, mtp, false, true, cp.rows);
                (void)pp_at(cp.rows);
                // pp's lent bytes grow with each walk width a scratch adds (the tails past a kPfC walk, the far tails
                // past a kPfCWide one - a --prefill-chunk 8192 scratch -, the pair's own rows' with them)
                const auto lent = [&](uint32_t rows) { return rq::pf_lend_bytes(d, L, rows, nullptr, 0, true); };
                CHECK(lent(rq::kPfC) < lent(rq::kPfCWide) && lent(rq::kPfCWide) < lent(rq::kPfCLong));
              }
              for (const uint32_t rows : {rq::kPfC, rq::kPfCWide, 8192u, rq::kPfCMax}) {   // every --prefill-chunk width
                CHECK_EQ(rq::pf_wide_rows(rows), rows);
                (void)rq::tp_plan(d, tp, L, true, mtp, false, true, rows);
                (void)tp_at(rows);
                (void)rq::plan(d, pp, L, true, mtp, false, true, rows);
                (void)pp_at(rows);
              }
              ++cases;
            } catch (const std::exception& e) {
              std::fprintf(stderr, "startup planning refused (%s): %s\n", what.c_str(), e.what());
              CHECK(false);
            }
          }
    std::printf("startup planning: %zu configurations (tp and pp, l0 / l0-int8, kv bf16 / int8, 65536-131072, MTP off / on) "
                "plan at every scratch width\n", cases);
  }
  // --- 12. The read ahead holds every miss ----------------------------------------------------------------
  // one card, pp and tp, l0 / l0-int8, kv bf16 / int8, the default and the largest context, the MTP head or the DFlash
  // drafter (int4, b70-serve's): at the chunk rows startup picks, the budget's ring is each device's misses a layer
  // under the tier it fills (no expert read in place by a staged chunk) and the plan with that tier fits
  {
    const model::DFlashDesc dd = flash_next_drafter(ours);
    const loader::DraftFormat i4 = loader::DraftFormat::Int4G64;
    size_t cases = 0;
    for (const char* mode : {"one card", "pp", "tp"})
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t L : {65536u, 131072u})
            for (const bool dflash : {false, true}) {
              Qwen4ExpDesc d = ours;
              d.pf_int8 = pf_int8;
              d.kv8 = kv8;
              const bool tp = std::strcmp(mode, "tp") == 0, one = std::strcmp(mode, "one card") == 0;
              const bool mtp = !dflash;
              const model::DFlashDesc* df = dflash ? &dd : nullptr;
              const std::string what = std::string(mode) + (pf_int8 ? ", l0-int8" : ", l0") +
                                       (kv8 ? ", kv int8" : ", kv bf16") + " at " + std::to_string(L) +
                                       (dflash ? ", DFlash" : ", MTP");
              try {
                const Q4Placement pl = tp    ? Q4Placement::tp2(d, model::Q4TpEnds::Split)
                                       : one ? Q4Placement::one(d)
                                             : Q4Placement::two(d, rq::pp_split(d, L, true, mtp, true, df, i4).split);
                const auto at = [&](uint32_t rows) {
                  return tp ? rq::tp_expert_budget(d, pl, L, true, mtp, true, caps, kReserve, rows, df, i4)
                            : rq::expert_budget(d, pl, L, true, mtp, true, caps, kReserve, rows, df, i4);
                };
                const uint32_t rows =
                    !tp ? rq::pf_chunk_choice(d, at(rq::kPfC), at(rq::kPfCWide), nullptr, false).rows
                        : rq::tp_chunk_choice(d, L, at, [](const rq::ExpertBudget&) { return true; }, nullptr)
                              .rows;
                const rq::ExpertBudget b = at(rows);
                std::string line;
                if (tp) {
                  const std::vector<rq::DevicePlan> pd = rq::tp_plan(d, pl, L, true, mtp, false, true, rows, df, i4);
                  std::vector<rq::DevicePlan> fit;
                  for (uint32_t r = 0; r < 2; ++r) {
                    const Qwen4ExpDesc card = model::q4_tp_card(d, r);
                    const rq::ExpertTier t = rq::tp_fill_tier(d, b, r, nullptr);
                    CHECK_EQ(b.ring[r], rq::pf_ring_buffer(card, t.n_vram(0)));
                    std::vector<rq::DevicePlan> c{pd[r]};
                    rq::apply_tier(c, card, t);
                    CHECK_EQ(c[0].prefill_scratch, pd[r].prefill_scratch + 2 * b.ring[r]);
                    fit.push_back(c[0]);
                    line += std::format(" card {}: {} halves a layer resident, ring {:.0f} MiB;", r, t.n_vram(0),
                                        b.ring[r] / 1048576.0);
                  }
                  CHECK(rq::fits(fit, caps, kReserve));
                } else {
                  std::vector<rq::DevicePlan> pd = rq::plan(d, pl, L, true, mtp, false, true, rows, df, i4);
                  const rq::ExpertTier t = rq::fill_tier(d, b, nullptr);
                  rq::apply_tier(pd, d, t);
                  for (uint32_t dev = 0; dev < pl.devices; ++dev) {
                    CHECK_EQ(b.ring[dev], rq::pf_ring_buffer(d, t.n_vram(pl.first(dev))));
                    line += std::format(" device {}: {} experts a layer resident, ring {:.0f} MiB;", dev,
                                        t.n_vram(pl.first(dev)), b.ring[dev] / 1048576.0);
                  }
                  CHECK(rq::fits(pd, caps, kReserve));
                }
                std::printf("read ahead: %s, %u rows:%s\n", what.c_str(), rows, line.c_str());
                ++cases;
              } catch (const std::exception& e) {
                std::fprintf(stderr, "read ahead planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
    std::printf("read ahead: %zu configurations, every staged miss in the read ahead\n", cases);
  }

  // --- 13. The prompt pass's widths a shape set is built at (pf_widest_built, pf_asked_rows) ----------------------------
  // the planner (cli/qwen4exp_decode.h) picks no chunk wider than the widest whose binaries exist: here `built` is the
  // names of the widths listed, Flash-Next at all four, q4m at 2048 and 4096
  {
    namespace kq = kernels::qwen4exp;
    const auto names_at = [](const Qwen4ExpDesc& d, bool tp, std::vector<uint32_t> widths) {
      std::set<std::string> n;
      for (const uint32_t w : widths) {
        for (const std::string& v : tp ? kq::tp_prefill_variants(d, true, w) : kq::prefill_variants(d, true, w)) n.insert(v);
        n.insert(kq::pf_ple_gather_variant(true, w, true, kq::shapes(d)));   // the staged gather (--n-gram-location ssd)
      }
      return n;
    };
    const auto widest = [](const Qwen4ExpDesc& d, bool tp, const std::set<std::string>& n) {
      return rq::pf_widest_built(d, tp, true, [&](const std::string& v) { return n.count(v) != 0; });
    };
    const Qwen4ExpDesc fn = model::qwen4exp();
    CHECK_EQ(widest(fn, false, names_at(fn, false, {2048, 4096, 8192, 16384})), rq::kPfCMax);
    CHECK_EQ(widest(fn, true, names_at(fn, true, {2048, 4096, 8192})), 8192u);
    Qwen4ExpDesc g2 = fn;   // q4m's widths (kq::kQwen4Moe)
    g2.hidden = 2048;
    g2.hc_low = 256;
    g2.q_heads = 16;
    g2.gdn_k_heads = 16;
    g2.gdn_v_heads = 32;
    g2.experts = 256;
    g2.top_k = 8;
    g2.moe_inter = g2.shared_inter = 512;
    g2.ple_dim = 128;
    CHECK(kq::shapes_of(g2) == &kq::kQwen4Moe);
    CHECK_EQ(widest(g2, false, names_at(g2, false, {2048})), rq::kPfC);
    CHECK_EQ(widest(g2, false, names_at(g2, false, {2048, 4096})), rq::kPfCWide);
    std::set<std::string> gap = names_at(g2, false, {2048, 4096, 8192});   // one 4096-row binary missing: 2048
    for (const std::string& v : kq::prefill_variants(g2, true, rq::kPfCWide))
      if (!names_at(g2, false, {2048}).count(v)) {
        gap.erase(v);
        break;
      }
    CHECK_EQ(widest(g2, false, gap), rq::kPfC);
    std::set<std::string> no_st = names_at(g2, false, {2048, 4096});   // the 4096-row staged gather missing: 2048
    no_st.erase(kq::pf_ple_gather_variant(true, rq::kPfCWide, true, kq::kQwen4Moe));
    CHECK_EQ(widest(g2, false, no_st), rq::kPfC);
    CHECK_EQ(rq::pf_asked_rows(3000, rq::kPfCWide), rq::kPfCWide);
    CHECK_EQ(rq::pf_asked_rows(5000, rq::kPfCMax), 8192u);
    throws_naming("built up to 4096 rows", [] { rq::pf_asked_rows(5000, rq::kPfCWide); });
    std::printf("prompt-pass widths: Flash-Next up to %u rows (tp 8192), q4m up to the widest built\n",
                rq::kPfCMax);
  }
  // --- 14. Several requests on the KV page pool ---------------------------------------------------------------
  {
    // the pool on each device: one request's K / V, scales and keys at the cap, shared page by page
    for (const bool kv8 : {false, true})
      for (const uint32_t n : {2u, 4u}) {
        Qwen4ExpDesc one = ours, pooled = ours;
        one.kv8 = pooled.kv8 = kv8;
        pooled.seqs = n;
        const uint32_t L = 65536;
        const Q4Placement pp = Q4Placement::two(ours, rq::pp_split(ours, L, true, true, true).split);
        CHECK(rq::pooled(pooled) && !rq::pooled(one));
        CHECK_EQ(rq::pool_pages(pooled, L), runtime::kv_pages(L));
        {   // a descriptor's own pool size (qwen4exp_pool_test's: every request at the cap)
          Qwen4ExpDesc wide = pooled;
          wide.pool_pages = n * runtime::kv_pages(L);
          CHECK_EQ(rq::pool_pages(wide, L), n * runtime::kv_pages(L));
        }
        CHECK_EQ(rq::pool_pages(one, L), 0u);
        CHECK_EQ(rq::pool_rows(pooled, L), L);
        for (uint32_t dev = 0; dev < 2; ++dev) {
          const bool head = dev == 1;
          const rq::PoolSizes ps = rq::pool_sizes(pooled, pp, dev, L, head ? &pooled : nullptr);
          const rq::PersistentSizes flat = rq::persistent_sizes(one, pp, dev, L), own = rq::persistent_sizes(pooled, pp, dev, L);
          CHECK_EQ(ps.kv, flat.kv);
          CHECK_EQ(ps.kv_scale, flat.kv_scale);
          CHECK_EQ(ps.idx_keys, flat.idx_keys);
          CHECK(own.kv == 64 && own.kv_scale == 64 && own.idx_keys == 64);   // a request's own: one line each
          CHECK_EQ(own.idx_tail, flat.idx_tail);
          CHECK_EQ(own.state(), flat.state());
          CHECK_EQ(ps.page_table, size_t(n) * runtime::kv_pages(L) * 4);
          const rq::MtpSizes mf = rq::mtp_sizes(one, L, rq::kWideRows), mp = rq::mtp_sizes(pooled, L, rq::kWideRows);
          CHECK_EQ(head ? ps.mtp_kv : size_t(0), head ? mf.kv : size_t(0));
          CHECK(!head || ps.mtp_idx_keys == mf.idx_keys);
          CHECK(mp.kv == 64 && mp.idx_keys == 64 && mp.hh == mf.hh);
          // the plan: the pool once, every request's own (its tails, state, scratch, hand-off) n times
          const rq::DevicePlan a = rq::plan(one, pp, L, true, true)[dev], b = rq::plan(pooled, pp, L, true, true)[dev];
          CHECK_EQ(b.state, n * a.state + ps.page_table);
          CHECK_EQ(b.scratch, n * a.scratch);
          CHECK_EQ(b.link, n * a.link);
          CHECK_EQ(b.kv, n * (own.kv_total() + (head ? gs_kv(mp) : 0)) + gs_kv(ps));
        }
        throws_naming("at most 4", [&] {
          Qwen4ExpDesc five = pooled;
          five.seqs = 5;
          (void)rq::pool_sizes(five, pp, 0, L);
        });
      }
    // the snapshot runs through a scattered table: the bytes and host order of kv_runs, each piece inside its page
    {
      Qwen4ExpDesc d = ours;
      d.seqs = 2;
      const uint32_t L = 8192, rows = rq::pool_rows(d, L);   // 8 pages
      const Q4Placement one = Q4Placement::one(d);
      const std::vector<uint32_t> table = {5, 2, 7, 0};      // the request's positions [0, 8192)
      for (const auto& [b, e] : std::vector<std::pair<uint32_t, uint32_t>>{{0, 8192}, {2048, 6000}, {100, 104}, {0, 0}}) {
        const std::vector<rq::SnapRun> flat = rq::kv_runs(d, one, rows, b, e, true);
        const std::vector<rq::SnapRun> pg = rq::paged_kv_runs(d, one, rows, b, e, true, table);
        size_t fb = 0, pb = 0;
        for (const rq::SnapRun& r : flat) fb += r.bytes;
        for (const rq::SnapRun& r : pg) pb += r.bytes;
        CHECK_EQ(fb, pb);
        CHECK_EQ(pb, rq::kv_snapshot_bytes(d, b, e, true));
        size_t at = 0;   // the pieces in kv_runs' order: each tensor's run cut, never reordered
        for (const rq::SnapRun& r : flat) {
          size_t got = 0;
          while (got < r.bytes) {
            CHECK(at < pg.size() && pg[at].tensor == r.tensor && pg[at].device == r.device);
            got += pg[at++].bytes;
          }
          CHECK_EQ(got, r.bytes);
        }
      }
    }
    // every mode, pass, KV form and proposer at 2 and 4 requests: the default and the longest auto keeps
    const model::DFlashDesc dd = flash_next_drafter(ours);
    const loader::DraftFormat i4 = loader::DraftFormat::Int4G64;
    size_t cases = 0;
    for (const char* mode : {"one card", "pp", "tp"})
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const bool dflash : {false, true})
            for (const uint32_t n : {2u, 4u}) {
              Qwen4ExpDesc d = ours;
              d.pf_int8 = pf_int8;
              d.kv8 = kv8;
              d.seqs = n;
              const bool tp = std::strcmp(mode, "tp") == 0, one = std::strcmp(mode, "one card") == 0;
              const bool mtp = !dflash;
              const model::DFlashDesc* df = dflash ? &dd : nullptr;
              const auto place = [&](uint32_t L) {
                return tp    ? Q4Placement::tp2(d, model::Q4TpEnds::Split)
                       : one ? Q4Placement::one(d)
                             : Q4Placement::two(d, rq::pp_split(d, L, true, mtp, true, df, i4).split);
              };
              const auto at = [&](const Q4Placement& pl, uint32_t L, uint32_t rows) {
                return tp ? rq::tp_expert_budget(d, pl, L, true, mtp, true, caps, kReserve, rows, df, i4)
                          : rq::expert_budget(d, pl, L, true, mtp, true, caps, kReserve, rows, df, i4);
              };
              // the longest of 65536 / 131072 / 262144 that keeps every card an expert cache (settle's walk)
              uint32_t longest = 65536;
              for (uint32_t L = 131072; L <= d.trained_max_len && !one; L *= 2) {
                const rq::ExpertBudget b = at(place(L), L, rq::kPfC);
                if (b.cache[0] == 0 || (b.devices == 2 && b.cache[1] == 0)) break;
                longest = L;
              }
              for (const uint32_t L : {65536u, longest}) {
                const std::string what = std::format("{} requests, {}, {}, kv {}, {} at {}", n, mode,
                                                     pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16",
                                                     dflash ? "DFlash" : "MTP", L);
                try {
                  const Q4Placement pl = place(L);
                  const std::vector<rq::DevicePlan> pd =
                      tp ? rq::tp_plan(d, pl, L, true, mtp, false, true, rq::kPfC, df, i4)
                         : rq::plan(d, pl, L, true, mtp, false, true, rq::kPfC, df, i4);
                  // the pool on every device: one request's KV at the cap
                  for (uint32_t dev = 0; dev < pd.size(); ++dev) {
                    const Qwen4ExpDesc c = tp ? model::q4_tp_card(d, dev) : d;
                    const Q4Placement pc = tp ? Q4Placement::one(c) : pl;
                    const bool head = mtp && (tp ? pl.holds_mtp(dev) : dev + 1 == pl.devices);
                    const rq::PoolSizes ps = rq::pool_sizes(c, pc, tp ? 0 : dev, L, head ? &d : nullptr);
                    CHECK(pd[dev].kv >= ps.kv + ps.idx_keys + (head ? ps.mtp_kv : 0));
                    // an idle request's own buffers (Qwen4ExpBuffers::lend_regions) hold experts for the tier: at
                    // least one whole expert (both blocks) a device, at the card's widths
                    const rq::PersistentSizes own = rq::persistent_sizes(c, pc, tp ? 0 : dev, L);
                    const rq::ScratchSizes sc = rq::scratch_sizes(c, L, rq::kWideRows);
                    const rq::VerifySizes vs = rq::verify_sizes(c, pc, tp ? 0 : dev, rq::kWideRows);
                    const size_t lend = own.gdn_state + own.conv_ring + sc.H + sc.xn + sc.x + sc.partials + sc.down_f32 +
                                        sc.inj + sc.ab + sc.gdn_o + sc.idx_f32 + sc.idx_q + sc.scores + sc.attn_q +
                                        sc.attn_gate + sc.attn_part + sc.attn_out + sc.moe_h + sc.y + sc.ple_e +
                                        sc.ple_kv + vs.gdn_pend + vs.wide_idx + vs.ple_gated + vs.ple_gn;
                    CHECK(lend >= loader::q4_gate_up_block_bytes(c) + loader::q4_down_block_bytes(c));
                  }
                  if (dflash) {   // the drafter: one request's term, a session a further request, the row tables
                    Qwen4ExpDesc d1 = d;
                    d1.seqs = 1;
                    const std::vector<rq::DevicePlan> p1 =
                        tp ? rq::tp_plan(d1, pl, L, true, false, false, true, rq::kPfC, df, i4)
                           : rq::plan(d1, pl, L, true, false, false, true, rq::kPfC, df, i4);
                    const size_t more = rq::dflash_seqs_bytes(dd, d.hidden, d.vocab, L, i4, n);
                    CHECK(more > rq::dflash_seqs_bytes(dd, d.hidden, d.vocab, L, i4, n - 1));
                    size_t got = 0, alone = 0;
                    for (uint32_t dev = 0; dev < pd.size(); ++dev) {
                      CHECK(pd[dev].drafter >= p1[dev].drafter);   // no card's share shrinks
                      got += pd[dev].drafter;
                      alone += p1[dev].drafter;
                    }
                    CHECK_EQ(got, alone + more);
                    if (tp) CHECK_EQ(pd[1].drafter, p1[1].drafter);   // the sessions beside the layers on card 0
                  }
                  if (!one) {   // with the tier the plan fits both cards
                    const rq::ExpertBudget b = at(pl, L, rq::kPfC);
                    if (tp) {
                      std::vector<rq::DevicePlan> fit;
                      for (uint32_t r = 0; r < 2; ++r) {
                        std::vector<rq::DevicePlan> c{pd[r]};
                        rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, b, r, nullptr));
                        fit.push_back(c[0]);
                      }
                      CHECK(rq::fits(fit, caps, kReserve));
                    } else {
                      std::vector<rq::DevicePlan> fit = pd;
                      rq::apply_tier(fit, d, rq::fill_tier(d, b, nullptr));
                      CHECK(rq::fits(fit, caps, kReserve));
                    }
                    std::printf("pool: %s - f %.4f, the pool %.3f GB a card\n", what.c_str(), b.f(),
                                pd[0].kv / 1e9);
                  }
                  ++cases;
                } catch (const std::exception& e) {
                  std::fprintf(stderr, "pool planning refused (%s): %s\n", what.c_str(), e.what());
                  CHECK(false);
                }
              }
            }
    std::printf("pool: %zu configurations (one card, pp, tp; l0 / l0-int8; kv bf16 / int8; MTP / DFlash; 2 and 4 "
                "requests; 65536 and the longest auto) planned\n", cases);
  }
  // --- 15. A model without a PLE layer (the dense Qwen4: q4d's widths) - every pass and mode, no PLE bytes -----------
  {
    Qwen4ExpDesc q = ours;
    q.model_type = "qwen4";
    q.name = "qwen4-27b";
    q.layers = 64;
    q.hidden = 5120;
    q.q_heads = 24;
    q.kv_heads = 4;
    q.gdn_k_heads = 16;
    q.gdn_v_heads = 48;
    q.idx_heads = 16;
    q.idx_dim = 256;
    q.experts = q.top_k = q.moe_inter = q.shared_inter = 0;
    q.dense_inter = 17408;
    q.dense_gu_s = 8;
    q.dense_dn_s = 4;
    q.gate_silu = true;
    q.ple_layer = Qwen4ExpDesc::kNoPle;
    q.ngram = q.ple_heads = q.ple_dim = q.ple_conv_taps = q.ple_dilation = q.ple_eos = q.ple_pad = 0;
    q.ple_base = q.ple_seed = 0;
    q.qsa_layer.clear();
    for (uint32_t l = 0; l < q.layers; ++l) q.qsa_layer.push_back(l % 4 == 3);
    CHECK(!q.has_ple() && rq::min_layers(q) == 1 && rq::min_layers(ours) == 2 && rq::truncated(q, 1).layers == 1);
    CHECK_EQ(rq::host_ple_bytes(q, loader::Q4PleScale::Bf16), size_t(0));
    for (uint32_t l = 0; l < q.layers; ++l) CHECK_EQ(loader::q4_layer_bytes(q, l).ple, size_t(0));
    uint32_t plans = 0;
    for (const uint32_t L : {65536u, 262144u})   // the auto floor and the trained context
      for (const bool kv8 : {false, true})
        for (const bool i8 : {false, true})
          for (const uint32_t n : {1u, 4u})
          for (const int mode : {0, 1, 2}) {   // one card, pp, tp
            Qwen4ExpDesc d = q;
            d.kv8 = kv8;
            d.pf_int8 = i8;
            d.seqs = n;
            const Q4Placement pl = mode == 0 ? Q4Placement::one(d)
                                 : mode == 1 ? Q4Placement::two(d, rq::pp_split(d, L, true, true, true).split)
                                             : Q4Placement::tp2(d, model::Q4TpEnds::Split);
            const std::vector<rq::DevicePlan> p =
                mode == 2 ? rq::tp_plan(d, pl, L, true, true, false, true) : rq::plan(d, pl, L, true, true, false, true);
            CHECK_EQ(p.size(), size_t(mode == 0 ? 1 : 2));
            for (uint32_t dev = 0; dev < pl.devices; ++dev) {
              const Qwen4ExpDesc c = mode == 2 ? model::q4_tp_card(d, dev) : d;
              CHECK_EQ(rq::persistent_sizes(c, mode == 2 ? Q4Placement::one(c) : pl, mode == 2 ? 0 : dev, L).ple,
                       size_t(64));   // an empty group's one line, as a pipeline stage without the PLE layer
              const rq::ScratchSizes ss = rq::scratch_sizes(c, L, rq::kM);
              for (const size_t b : {ss.ple_e, ss.ple_kv, ss.ple_ids, ss.ple_consts}) CHECK_EQ(b, size_t(64));   // one line each
            }
            ++plans;
          }
    std::printf("no PLE layer (q4d's widths, 64 layers): %u plans (one card / pp / tp x bf16 / int8 KV x l0 / l0-int8 x "
                "1 / 4 requests x 65536 / 262144) with no PLE bytes\n", plans);
  }
  // --- 16. Qwen4-35B-A3B (q4m's widths, from its config) - every mode, pass and KV form, 1 / 2 / 4 requests -----------
  // at the auto floor (65536) and the longest context that keeps every card an expert cache, up to the trained 1M: the
  // plan builds, the pool holds one request's KV at the cap on each device, and with the tier it fits the cards
  {
    std::string types;
    for (uint32_t l = 0; l < 40; ++l) types += std::string(l ? "," : "") + (l % 4 == 3 ? "\"full_attention\"" : "\"linear_attention\"");
    const std::string cfg =
        R"({"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"hc_count":4,)"
        R"("hc_lowrank":256,"vocab_size":248320,"max_position_embeddings":1048576,"linear_num_key_heads":16,)"
        R"("linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,)"
        R"("num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"indexer_n_heads":4,"indexer_head_dim":128,)"
        R"("indexer_budget":2048,"indexer_compress_ratio":4,"indexer_kv_heads":1,"hidden_act":"silu",)"
        R"("output_gate_type":"sigmoid","num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,)"
        R"("shared_expert_intermediate_size":512,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,)"
        R"("ple_embed_dim":2048,"ple_conv_kernel_size":4,"make_ngram_vocab_size_divisible_by":512,)"
        R"("ngram_vocab_size_base":10000000,"eos_token_id":248044,"mtp_num_hidden_layers":1,"num_hidden_layers":40,)"
        R"("rms_norm_eps":1e-06,"full_attention_interval":4,"rope_parameters":{"partial_rotary_factor":0.25,)"
        R"("rope_theta":10000000,"rope_type":"default"},"layer_types":[)" + types + "]}}";
    const Qwen4ExpDesc m = model::qwen4exp_desc(common::json::parse(cfg), ours.forms);
    CHECK(m.name == "qwen4-35b-a3b" && m.layers == 40 && m.trained_max_len == 1048576u);
    CHECK(kernels::qwen4exp::shapes_of(m) == &kernels::qwen4exp::kQwen4Moe);
    size_t cases = 0;
    uint32_t longest_seen = 0;
    for (const int mode : {0, 1, 2})   // one card, pp, tp
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t n : {1u, 2u, 4u}) {
            Qwen4ExpDesc d = m;
            d.pf_int8 = pf_int8;
            d.kv8 = kv8;
            d.seqs = n;
            const auto place = [&](uint32_t L) {
              return mode == 2   ? Q4Placement::tp2(d, model::Q4TpEnds::Split)
                     : mode == 0 ? Q4Placement::one(d)
                                 : Q4Placement::two(d, rq::pp_split(d, L, true, true, true).split);
            };
            const auto budget = [&](const Q4Placement& pl, uint32_t L) {
              return mode == 2 ? rq::tp_expert_budget(d, pl, L, true, true, true, caps, kReserve)
                               : rq::expert_budget(d, pl, L, true, true, true, caps, kReserve);
            };
            uint32_t longest = 65536;
            for (uint32_t L = 131072; L <= d.trained_max_len; L *= 2) {
              try {
                const rq::ExpertBudget b = budget(place(L), L);
                if (b.cache[0] == 0 || (b.devices == 2 && b.cache[1] == 0)) break;
              } catch (const std::exception&) {
                break;
              }
              longest = L;
            }
            longest_seen = std::max(longest_seen, longest);
            for (const uint32_t L : {65536u, longest}) {
              const char* mn = mode == 0 ? "one card" : mode == 1 ? "pp" : "tp";
              const std::string what = std::format("Qwen4-35B-A3B {} request(s), {}, {}, kv {}, MTP at {}", n, mn,
                                                   pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", L);
              try {
                const Q4Placement pl = place(L);
                const std::vector<rq::DevicePlan> pd =
                    mode == 2 ? rq::tp_plan(d, pl, L, true, true, false, true) : rq::plan(d, pl, L, true, true, false, true);
                CHECK_EQ(pd.size(), size_t(mode == 0 ? 1 : 2));
                if (n > 1)
                  for (uint32_t dev = 0; dev < pd.size(); ++dev) {
                    const Qwen4ExpDesc c = mode == 2 ? model::q4_tp_card(d, dev) : d;
                    const Q4Placement pc = mode == 2 ? Q4Placement::one(c) : pl;
                    const bool head = mode == 2 ? pl.holds_mtp(dev) : dev + 1 == pl.devices;
                    const rq::PoolSizes ps = rq::pool_sizes(c, pc, mode == 2 ? 0 : dev, L, head ? &d : nullptr);
                    CHECK(pd[dev].kv >= ps.kv + ps.idx_keys + (head ? ps.mtp_kv : 0));
                  }
                const rq::ExpertBudget b = budget(pl, L);
                if (mode == 2) {
                  std::vector<rq::DevicePlan> fit;
                  for (uint32_t r = 0; r < 2; ++r) {
                    std::vector<rq::DevicePlan> c{pd[r]};
                    rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, b, r, nullptr));
                    fit.push_back(c[0]);
                  }
                  CHECK(rq::fits(fit, caps, kReserve));
                } else {
                  std::vector<rq::DevicePlan> fit = pd;
                  rq::apply_tier(fit, d, rq::fill_tier(d, b, nullptr));
                  CHECK(rq::fits(fit, caps, kReserve));
                }
                ++cases;
              } catch (const std::exception& e) {
                std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
          }
    std::printf("Qwen4-35B-A3B: %zu configurations (one card, pp, tp; l0 / l0-int8; kv bf16 / int8; 1, 2 and 4 "
                "requests; 65536 and the longest auto, up to %u) planned and fit\n", cases, longest_seen);
    // its DFlash 2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2, int8 at load) - one card (replica: one card's plan a
    // card), pp and tp, 1, 2 and 4 requests (a drafter session a further request): every pass and KV form at 65536 and
    // the longest auto, the plan carries the drafter (and its sessions) and fits with the tier
    model::DFlashDesc qd;
    qd.version = 2;
    qd.layers = 5;
    qd.hidden = 2048;
    qd.q_heads = 16;
    qd.kv_heads = 2;
    qd.head_dim = 128;
    qd.inter = 6144;
    qd.vocab = 248320;
    qd.block = 8;
    qd.mask_id = 248077;
    qd.taps = {19, 23, 27, 31, 35};
    qd.window.assign(5, 2048);
    qd.causal.assign(5, true);
    qd.conv_group = 16;
    qd.conv_taps = 2;
    qd.sel_rank = 256;
    qd.sel_top_k = 16;
    qd.eps = 1e-6f;
    qd.theta = 1e7;
    model::check_qwen4_moe_dflash(qd);
    model::check_dflash_target(qd, {m.name, m.layers, m.hidden, m.vocab});
    const loader::DraftFormat i8 = loader::DraftFormat::Int8;
    size_t df_cases = 0;
    for (const int mode : {0, 1, 2})   // one card, pp, tp
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t n : {1u, 2u, 4u}) {
            Qwen4ExpDesc d = m;
            d.pf_int8 = pf_int8;
            d.kv8 = kv8;
            d.seqs = n;
            const bool tp = mode == 2;
            const auto place = [&](uint32_t L) {
              return tp          ? Q4Placement::tp2(d, model::Q4TpEnds::Split)
                     : mode == 0 ? Q4Placement::one(d)
                                 : Q4Placement::two(d, rq::pp_split(d, L, true, false, true, &qd, i8).split);
            };
            const auto budget = [&](const Q4Placement& pl, uint32_t L) {
              return tp ? rq::tp_expert_budget(d, pl, L, true, false, true, caps, kReserve, rq::kPfC, &qd, i8)
                        : rq::expert_budget(d, pl, L, true, false, true, caps, kReserve, rq::kPfC, &qd, i8);
            };
            uint32_t longest = 65536;
            for (uint32_t L = 131072; L <= d.trained_max_len; L *= 2) {
              try {
                const rq::ExpertBudget b = budget(place(L), L);
                if (b.cache[0] == 0 || (b.devices == 2 && b.cache[1] == 0)) break;
              } catch (const std::exception&) {
                break;
              }
              longest = L;
            }
            for (const uint32_t L : {65536u, longest}) {
              const char* mn = mode == 0 ? "one card" : mode == 1 ? "pp" : "tp";
              const std::string what = std::format("Qwen4-35B-A3B {} request(s), {}, {}, kv {}, DFlash at {}", n, mn,
                                                   pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", L);
              try {
                const Q4Placement pl = place(L);
                const std::vector<rq::DevicePlan> pd =
                    tp ? rq::tp_plan(d, pl, L, true, false, false, true, rq::kPfC, &qd, i8)
                       : rq::plan(d, pl, L, true, false, false, true, rq::kPfC, &qd, i8);
                CHECK_EQ(pd.size(), size_t(mode == 0 ? 1 : 2));
                size_t drafter = 0;
                for (const rq::DevicePlan& p : pd) {
                  CHECK(!p.mtp);
                  drafter += p.drafter;
                }
                CHECK(drafter >= rq::dflash_plan_bytes(qd, d.hidden, d.vocab, L, i8) +
                                     (n > 1 ? rq::dflash_seqs_bytes(qd, d.hidden, d.vocab, L, i8, n) : 0));
                const rq::ExpertBudget b = budget(pl, L);
                std::vector<rq::DevicePlan> fit;
                if (tp) {
                  for (uint32_t r = 0; r < 2; ++r) {
                    std::vector<rq::DevicePlan> c{pd[r]};
                    rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, b, r, nullptr));
                    fit.push_back(c[0]);
                  }
                } else {
                  fit = pd;
                  rq::apply_tier(fit, d, rq::fill_tier(d, b, nullptr));
                }
                CHECK(rq::fits(fit, caps, kReserve));
                ++df_cases;
              } catch (const std::exception& e) {
                std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
          }
    std::printf("Qwen4-35B-A3B with its DFlash 2 drafter: %zu configurations (one card, pp, tp; l0 / l0-int8; kv bf16 / "
                "int8; 1, 2 and 4 requests; 65536 and the longest auto) planned and fit\n", df_cases);
  }
  std::printf("qwen4exp_plan_test OK: N at 32768 = %u on one card, %u on two; the host PLE table "
              "%zu B (%.2f GB, bf16 scales) / %zu B (%.2f GB, f32); the full model refused without the expert tier\n",
              n_ours_1, n_ours_2, b16, b16 / 1e9, f32, f32 / 1e9);
  return 0;
}
