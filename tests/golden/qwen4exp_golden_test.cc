// qwen4exp_golden_test - F3 (decode): Qwen3.8-Flash-Next's engine against tools/oracle/qwen4exp_ref.py
// (transformers 5.19.0, the engine-format reference - int4 experts and the int8 PLE rows dequantised) -
// each golden prompt x 32 greedy tokens - with the per-layer ROUTING diagnostic, the selection gate S per QSA layer
// and the PLE ids. kolibri_golden_test's copy (tests/golden/kolibri_golden_test.cc), this family's semantics.
//
// **The golden files** (qwen4exp_ref.py `run`; tools/oracle/qwen4exp_ref.py synth | ours | layers N):
//   <oracle dir>/<prompt>.ids, <prompt>.golden.safetensors
//     logits         F32  [Lr][248320]     rows T + gen - Lr .. T + gen - 1 (the tail; row t's forward consumed id t)
//     tokens         I32  [gen]            the greedy continuation (gen = 32)
//     route.ids.L{l} I32  [T + gen][10]    the router's top-10 in ITS order (descending p)
//     route.w.L{l}   F32  [T + gen][10]    their renormalised bf16 weights
//     route.gap.L{l} F32  [T + gen]        p(10) - p(11) of the fp32 softmax (0 = an exact tie at the cut)
//     qsa.sel.L{l}   I32  [R][512]         QSA layers: rows T + gen - R .. (p >= 2051), the selected blocks ascending
//     qsa.gap.L{l}   F32  [T + gen]        the 512th - 513th block score (+inf where <= 512 blocks are complete)
//     qsa.score.L{l} F32  [R][W]           the rows of qsa.sel: every complete block's score (n = (p + 1) / 4; -1 past)
//     route.top.ids.L{l} I32, route.top.p.L{l} F32  [T + gen][16]   the fp32 softmax's top 16 (descending p)
//                                          (qsa.score / route.top: since 2026-11-04 - older sets judge by the gaps)
//     route.top.logit.L{l} F32 [T + gen][16]   those 16 experts' router logits (since 2026-11-21; the one-ulp rule)
//     ple.ids        I64  [T + gen][16]    the 16 PLE rows each position read
//     H.L{l}         BF16 [A][10240]       the 4-stream H after layer l, rows T + gen - A .. (the tap diagnostic)
// The prompts read: q4exp_short (must exist), q4exp_4k, q4exp_agentic - each whose files exist.
//
// **The gates** (golden_common.h's tie-aware rule):
//   tokens   ingest the ids one replay at a time; for j = 0..31 the engine's id against the golden decision row
//            T - 1 + j (determined rows exact; a row whose top-1 is not unique accepts any member of the argmax
//            set), then feed the GOLDEN token
//   routing  at every (row, layer) the engine's top-10 SET against route.ids. A reference gap of exactly 0 is an
//            exact tie, which torch's topk breaks its own way - undetermined. Otherwise, with
//            the reference's router scores (route.top.*), a difference is a ROUNDING SWAP when the weights of the
//            experts both took agree (cosine >= 0.999) and every expert the engine took instead is in the
//            reference's top 16 with its p within 2 x the row's score difference (the engine's p of rank 9 / 10 and
//            its weights in p, against the reference's p) below the reference's p of rank 9. The route row keeps no
//            other p, so that difference is a lower bound: a swap it cannot show still passes the gap rule (a
//            NEAR-TIE: one expert, the gap within B70_Q4_TIE_TOL 1e-3 - the rule before 2026-11-04, and the only one
//            for an old golden set without route.top.*). With the reference's router logits (route.top.logit) a
//            one-expert swap at the cut also passes as a ONE-ULP TIE: the reference's top_k-th expert dropped, its
//            top_k-th and (top_k + 1)-th logits within one bf16 ulp of the former - the MoE gates' standing rule
//            (Ornith's; golden_common.h's ulp_near_tie): the engine rounds the logits to bf16 before the softmax.
//            With the engine's own router logits too (the debug tap: the decode rows), a one-expert swap of one of the
//            reference's top_k for its (top_k + 1)-th passes as a DRIFT SWAP when the engine took by its own logits
//            (q4_route's top-k checked against the tap) and the two experts' reference logit gap is within 2 x
//            the row's measured router-logit noise - the worst |engine - reference| logit over the reference's top 16:
//            each of the two can move by that much, so a smaller gap can flip (g2, 2026-11-21: the three rows at
//            1.32 - 1.39 x, the noise 2.2 - 4.5 bf16 ulps on cut and other experts alike - the forward's drift
//            against the reference by layer 1 - 3 of a 12k-row prompt, not the router path). Anything else FAILS
//   gate S   at every (row >= 2051, QSA layer) the engine's selected block set against qsa.sel. With the reference's
//            block scores (qsa.score) on the LAST QSA layer (the engine keeps that layer's scores:
//            read_last_qsa_scores / read_prefill_last_qsa_scores): a ROUNDING SWAP when the row's scores agree
//            (cosine >= 0.999) and every block the engine took instead lies within 2 x the row's largest score
//            difference below the reference's cut - qwen4exp_prefill_test's rule (2026-11-04: rounding-level
//            differences accepted, the bar unchanged, no tolerance widened); other QSA layers, and old golden sets
//            without qsa.score, by the gap rule (qsa.gap within B70_Q4_SEL_TOL 1e-3; 0 = undetermined); the judge used
//            is printed per prompt, swaps / near-tie rows counted
//   PLE      the 16 row ids of every row bitwise (integers)
//   `inject` the reference's selections fed in (Qwen4ExpEngine's injected capture: the identity list below 2052
//            visible positions, the reference's blocks + the tail after) - isolates the attention arithmetic: the
//            determined-row token gate must pass on every row except after a ROUTING near-tie / swap upstream (the
//            routes stay the engine's; 2026-11-04: q4exp_short step 0 - no selection rows - failed on a 2-bf16-ulp
//            golden gap after such a row, as the free run, which reports it)
// The free run passes S and the token gate on rows with no near-tie in any layer, and reports the others (a near
// tie upstream can move a determined row's logits: counted, not failed).
//
// **Against an fp32 golden, with the bf16 reference as the bar** (`baseline:<dir>`: <oracle dir> is an fp32 golden set,
// qwen4exp_ref.py run --device xpu --dtype fp32; <dir> the bf16 golden set of the same prompts). On real weights the
// judges above, calibrated on Flash-Next, measure the model's sensitivity, not the engine: Qwen4-35B-A3B's RTN export
// against its bf16 CPU reference fails 669-734 of 5400 (row, layer) routes on q4exp_short while the bf16 reference
// itself differs from the fp32 one on 3066 of them, and its last prompt row sits at logits cosine 0.975 against fp32.
// Then the engine must be no worse than the bf16 reference, both measured against fp32, on the rows where the two
// references were fed the same ids (up to their first differing greedy id), each summed over the prompts: the decision
// rows' logits distance (1 - cosine; one row alone is noise - q4exp_4k's last prompt row reads 0.992222 against the
// bf16 reference's 0.992437, q4exp_agentic's 0.992126 against 0.992102), the experts a (row, layer) took that fp32's did
// not (exact ties at the cut, gap 0, left out) and the blocks a (row, QSA layer) selected that fp32's did not
// (q4exp_4k: the bf16 reference's selection differs from fp32's on 1871-2071 of 2077 rows a QSA layer, so a count of
// rows says nothing; a count passes within twice the spread of the two counts' difference, no_more_swaps). The blocks
// are printed, not gated: the engine's indexer scores in int4 after a Hadamard rotation (the shipped form, Flash-Next's
// too), the bf16 reference's in bf16, so the engine's selections sit further from fp32's (Qwen4-35B-A3B's RTN export:
// 6.20M against 3.88M blocks on decode, 1.92M against 1.12M on prefill) - the selection is judged by what it moves, the
// decision rows' logits distance above (the int4 selection's own cost: the `inject` run, fp32's selections fed in).
// The judges' counts are printed, not gated; the token gate (against fp32's decisions) and the PLE
// ids are gated as always; the tap prints each layer's median cosine for both (the worst row a layer is the
// activation tail's outlier rows on this model: printed above).
//
// **F3 on prefill**: with `prefill` (or `prefill:<chunk>`) the prompt goes through Qwen4ExpEngine::prefill
// instead of one replay per id; the token gate is the same rule from row T - 1 on (the prefill's head chooses the
// first token), the routing diagnostic and gate S read the prefill's rows of the LAST chunk (its route rows and
// selection rows), with `inject` the reference's selections reach the prefill through set_prefill_injector; no tap
// (prefill writes none) and no PLE ids on the prompt rows (the decode rows after it check them). The 32 teacher-forced
// steps after it are decode's, as before.
//
// argv: <checkpoint> <oracle dir> [int8] [inject] [pp2 | pp2:<split>] [layers:<N>] [prefill[:<chunk>]] [baseline:<dir>]
// Exit 77 (SKIP) when the checkpoint, its PLE file or the golden set is absent.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "golden_common.h"
#include "kernels/qwen4exp_kernels.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp_rig.h"

namespace {

namespace rq = runtime::qwen4exp;
namespace kr = kernels::qwen4exp::route;
constexpr uint32_t kGen = 32, kDenseRows = 2051;
const char* const kPrompts[] = {"q4exp_short", "q4exp_4k", "q4exp_agentic"};
float env_tol(const char* name, float dflt) {
  const char* e = std::getenv(name);
  return e && *e ? std::strtof(e, nullptr) : dflt;
}

// How many items of the set a[0, na) are not in b[0, nb) (either in any order).
template <class A, class B>
uint64_t swapped(const A* a, size_t na, const B* b, size_t nb) {
  std::vector<int64_t> x(a, a + na), y(b, b + nb), o;
  std::sort(x.begin(), x.end());
  std::sort(y.begin(), y.end());
  std::set_difference(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(o));
  return o.size();
}
// A count of swaps against fp32 no larger than the bf16 reference's, within twice the spread of the two counts'
// difference (sqrt(e + b), as for two Poisson counts): Qwen4-35B-A3B's experts swapped read 665,773 (engine) against
// 663,910 (bf16 reference) over 660,836 decode (row, layer) - 1.6 spreads apart, while the decision rows' logits sit
// closer to fp32 than the bf16 reference's (0.695 against 0.856 summed).
bool no_more_swaps(uint64_t e, uint64_t b) { return double(e) <= double(b) + 2 * std::sqrt(double(e + b)); }
double median(std::vector<double> v) {
  if (v.empty()) return 1.0;
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

struct Counts {
  uint64_t rows = 0, exact = 0, near = 0, swaps = 0, undetermined = 0, bad = 0;
  uint64_t ulp = 0;   // routing: one-ulp ties (golden::ulp_near_tie)
  uint64_t drift = 0;   // routing: drift swaps (the cut's logit gap within 2 x the row's measured logit noise)
  double drift_ratio_max = 0;   // their gap / noise
  double cos_min = 1, deficit_ratio_max = 0;   // over the swaps judged by scores
};

constexpr double kScoreCos = 0.999;   // the prefill test's kScoreCos: a row's scores, engine vs reference
// The last prompt row's logits (the prefill's head, or the last replay) against the reference: gated, not only its
// argmax - a head that drops what is pending on that row (a dense model's last MLP slice) can keep the first token by
// luck on a synthetic. The rows measured so far sit at cosine >= 0.9998. Gated on make_synth's checkpoints only (its
// qwen4exp_synth.json): on real weights against the bf16 reference the row is printed, not gated (Qwen4-35B-A3B's RTN
// export: 0.974 on q4exp_short, 0.991 on q4exp_4k, every token row exact or after a near tie).
constexpr double kFirstRowCos = 0.999;
bool g_first_row_gated = false;   // the checkpoint is make_synth's

float bits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
double cos_f32(const float* a, const float* b, size_t n) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < n; ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  if (aa == 0 || bb == 0) return aa == bb ? 1.0 : 0.0;   // two zero rows agree; one does not (never NaN)
  return ab / std::sqrt(aa * bb);
}

// The score judge (qwen4exp_prefill_test's rule of 2026-11-04): a differing selection / expert set is
// a ROUNDING SWAP when the row's scores agree (cosine >= kScoreCos) and every item the engine took instead lies within
// twice the row's score difference ("noise") below the reference's cut - both sides run one top-k rule over their own
// scores, so rounding moves the cut's neighbours and nothing else; a larger deficit is a wrong row, not rounding.
// The factor 2 is the bound itself: when every score is off by at most `noise`, a block the engine took instead of one
// the reference took has a reference score at most 2 x noise below the reference's cut. The int4 indexer's score error
// is quantisation, not rounding (a row's scores agree to a cosine below kScoreCos, noise ~1 on scores of a few units),
// so a selection is judged by that bound alone (`min_cos` 0, the cosine still printed); the observed deficits of the
// synthetic set (0.05 / 0.048 / 0.19 against noise 0.84 / 0.80 / 1.27) sit at 0.06-0.15 of `noise`, far inside it.
struct Swap {
  double cos = 1, noise = 0, deficit = 0, min_cos = kScoreCos;
  size_t swapped = 0;
  bool ok() const { return cos >= min_cos && deficit <= 2 * noise; }
};
void count_swap(const Swap& s, Counts& c) {
  ++c.swaps;
  c.cos_min = std::min(c.cos_min, s.cos);
  if (s.noise > 0) c.deficit_ratio_max = std::max(c.deficit_ratio_max, s.deficit / s.noise);
}

// Selection: the engine's block scores `e` and the reference's `r` over the row's n complete blocks; `eb` / `rb` the
// selected block sets, ascending. The reference's cut is its 512th score (the lowest it took).
Swap judge_selection(const float* e, const float* r, uint32_t n, const std::vector<uint32_t>& eb,
                     const std::vector<uint32_t>& rb) {
  Swap s;
  s.min_cos = 0;   // the engine's indexer is the int4 form (see Swap)
  for (uint32_t b = 0; b < n; ++b) s.noise = std::max(s.noise, std::fabs(double(e[b]) - r[b]));
  s.cos = cos_f32(e, r, n);
  double cut = INFINITY;
  for (uint32_t b : rb)
    if (b < n) cut = std::min(cut, double(r[b]));
  std::vector<uint32_t> in;
  std::set_difference(eb.begin(), eb.end(), rb.begin(), rb.end(), std::back_inserter(in));
  s.swapped = in.size();
  for (uint32_t b : in) s.deficit = std::max(s.deficit, b < n ? cut - r[b] : INFINITY);
  return s;
}

// The reference's router scores of one row (route.top.*: the fp32 softmax's top kTop, descending; route.w its weights
// in route.ids' order) - null pointers: an old golden set (the gap rule).
struct RouteRef {
  const int32_t* top_ids = nullptr;
  const float* top_p = nullptr;
  const float* w = nullptr;
  const float* top_logit = nullptr;   // route.top.logit: top_ids' router logits (null: an older golden set)
  uint32_t top = 0;
  uint32_t k = 10;   // the model's top-k (a shape set's - 8 at q4m)
  uint32_t experts = 0;   // the router's experts (the engine's logits row: [experts] then the shared gate)
};
// The engine's own top-k check over its tapped logits: q4_route ranks bf16(logit) (softmax is monotone), so every
// expert it took must be at least every expert it left. Returns the worst violation (> 0: it took against its own
// logits).
double route_against_own(const uint32_t* row, const float* eng, const RouteRef& ref) {
  std::vector<bool> took(ref.experts, false);
  float lo = INFINITY, hi = -INFINITY;
  for (uint32_t i = 0; i < ref.k; ++i) {
    took[row[kr::kIds + i]] = true;
    lo = std::min(lo, common::bf16_to_f32(common::f32_to_bf16(eng[row[kr::kIds + i]])));
  }
  for (uint32_t e = 0; e < ref.experts; ++e)
    if (!took[e]) hi = std::max(hi, common::bf16_to_f32(common::f32_to_bf16(eng[e])));
  return double(hi) - lo;
}
// Routing: the row's score difference ("noise", in p) is the larger of the cut's - the engine's p of rank 9 / 10
// (route row kP10 / kP11) against the reference's - and the experts both took: the engine's renormalised weight in p
// (x the reference's top-10 sum) against the reference's p (the route row keeps no other p; the weight is bf16, so
// this term is known to half a bf16 ulp of the weight). The agreement is the cosine of the renormalised weights over
// the experts both took; every expert the engine took instead must be in the reference's top kTop, its p within
// 2 x noise below the reference's p of rank 9.
Swap judge_route(const uint32_t* row, const int32_t* want, const RouteRef& ref) {
  Swap s;
  const uint32_t K = ref.k;
  const double e10 = bits(row[kr::kP10]), e11 = bits(row[kr::kP11]), r10 = ref.top_p[K - 1], r11 = ref.top_p[K];
  s.noise = std::max(std::fabs(e10 - r10), std::fabs(e11 - r11));
  double sum10 = 0;
  for (uint32_t k = 0; k < K; ++k) sum10 += ref.top_p[k];
  std::vector<float> ew, rw;
  for (uint32_t i = 0; i < K; ++i) {
    const uint32_t id = row[kr::kIds + i];
    const int32_t* at = std::find(want, want + K, int32_t(id));
    if (at != want + K) {
      ew.push_back(bits(row[kr::kWeights + i]));
      rw.push_back(ref.w[at - want]);
      const int32_t* t = std::find(ref.top_ids, ref.top_ids + ref.top, int32_t(id));
      if (t != ref.top_ids + ref.top)
        s.noise = std::max(s.noise, std::fabs(double(ew.back()) * sum10 - ref.top_p[t - ref.top_ids]));
      continue;
    }
    ++s.swapped;
    const int32_t* t = std::find(ref.top_ids, ref.top_ids + ref.top, int32_t(id));
    s.deficit = std::max(s.deficit, t == ref.top_ids + ref.top ? INFINITY : r10 - ref.top_p[t - ref.top_ids]);
  }
  s.cos = cos_f32(ew.data(), rw.data(), ew.size());
  return s;
}

// The engine's route row (rank order) against the reference's top-10 (its topk order), as sets. With the reference's
// router scores (`ref.top_p`) a difference is judged by scores; without them (an old golden set) by the gap rule.
// `eng`: the engine's router logits of this (row, layer) (fp32, before q4_route's bf16 rounding: the debug tap) - with
// the reference's (route.top.logit), a differing row prints both at the cut.
void compare_route(const uint32_t* row, const int32_t* want, float gap, float tol, const RouteRef& ref, Counts& c,
                   const char* p, uint32_t r, uint32_t l, const float* eng = nullptr) {
  ++c.rows;
  std::vector<uint32_t> g(row + kr::kIds, row + kr::kIds + ref.k), w(want, want + ref.k);
  std::sort(g.begin(), g.end());
  std::sort(w.begin(), w.end());
  if (g == w) {
    ++c.exact;
    return;
  }
  std::vector<uint32_t> og, ow;
  std::set_difference(g.begin(), g.end(), w.begin(), w.end(), std::back_inserter(og));
  std::set_difference(w.begin(), w.end(), g.begin(), g.end(), std::back_inserter(ow));
  if (gap == 0.0f) {
    ++c.undetermined;
    return;
  }
  // The route row keeps no per-expert p past the engine's top 10, so the score noise below is a LOWER bound of the
  // row's (a pairwise swap is always within 2 x the true sup-norm difference): a difference the scores cannot show
  // to be rounding still passes the gap rule it passed before (one expert, gap <= B70_Q4_TIE_TOL) - counted apart.
  Swap s;
  if (ref.top_p) {
    s = judge_route(row, want, ref);
    if (s.ok()) {
      count_swap(s, c);
      return;
    }
  }
  if (gap <= tol && og.size() == 1 && ow.size() == 1) {
    ++c.near;
    return;
  }
  if (ref.top_logit && og.size() == 1 && ow.size() == 1 && ow[0] == uint32_t(ref.top_ids[ref.k - 1]) &&
      golden::ulp_near_tie(std::vector<float>(ref.top_logit, ref.top_logit + ref.top), ref.top, ref.k)) {
    ++c.ulp;
    return;
  }
  // the engine took against its own logits: q4_route's top-k, whatever the reference says
  const double own = eng && ref.experts ? route_against_own(row, eng, ref) : 0.0;
  // a drift swap at the cut: the reference's (top_k + 1)-th taken for one of its top_k (dropped at rank t)
  const int32_t* dropped =
      ref.top_logit && ow.size() == 1 ? std::find(ref.top_ids, ref.top_ids + ref.k, int32_t(ow[0])) : nullptr;
  if (eng && own <= 0 && dropped && dropped != ref.top_ids + ref.k && og.size() == 1 &&
      og[0] == uint32_t(ref.top_ids[ref.k])) {
    double noise = 0;   // the row's router-logit noise: the worst |engine - reference| over the reference's top
    for (uint32_t t = 0; t < ref.top; ++t)
      noise = std::max(noise, std::fabs(double(eng[ref.top_ids[t]]) - ref.top_logit[t]));
    const double lgap = double(ref.top_logit[dropped - ref.top_ids]) - ref.top_logit[ref.k];
    if (noise > 0 && lgap <= 2 * noise) {
      ++c.drift;
      c.drift_ratio_max = std::max(c.drift_ratio_max, lgap / noise);
      return;
    }
  }
  if (ref.top_p) {
    ++c.bad;
    if (c.bad <= 10) {
      std::printf("    %s L%u row %u: the expert set differs beyond rounding (%zu experts, reference gap %.3e, weights "
                  "cosine %.6f, deficit %.3e, score noise %.3e)\n", p, l, r, og.size(), double(gap), s.cos, s.deficit,
                  s.noise);
      if (ref.top_logit) {   // the cut in logits: the reference's top_k-th / (top_k + 1)-th, and the engine's own
        const float l8 = ref.top_logit[ref.k - 1], l9 = ref.top_logit[ref.k];
        std::printf("      reference logits: rank %u expert %d %.6f, rank %u expert %d %.6f, gap %.6f = %.2f bf16 ulp at "
                    "the former (%.6f)\n", ref.k, ref.top_ids[ref.k - 1], double(l8), ref.k + 1, ref.top_ids[ref.k],
                    double(l9), double(l8) - l9, (double(l8) - l9) / golden::bf16_ulp_at(l8), golden::bf16_ulp_at(l8));
        if (eng) {
          double worst = 0;   // engine - reference over the reference's top experts
          for (uint32_t t = 0; t < ref.top; ++t)
            worst = std::max(worst, std::fabs(double(eng[ref.top_ids[t]]) - ref.top_logit[t]));
          for (uint32_t t : {ref.k - 1, ref.k}) {
            const uint32_t e = uint32_t(ref.top_ids[t]);
            const float rb = common::bf16_to_f32(common::f32_to_bf16(eng[e]));
            std::printf("      engine logit of expert %u: %.6f (bf16 %.6f), reference %.6f, difference %.2f ulp\n", e,
                        double(eng[e]), double(rb), double(ref.top_logit[t]),
                        (double(eng[e]) - ref.top_logit[t]) / golden::bf16_ulp_at(ref.top_logit[t]));
          }
          for (uint32_t e : og) std::printf("      engine took expert %u: logit %.6f\n", e, double(eng[e]));
          for (uint32_t e : ow) std::printf("      engine dropped expert %u: logit %.6f\n", e, double(eng[e]));
          std::printf("      engine vs reference over the reference's top %u: worst |difference| %.6f\n", ref.top, worst);
          if (own > 0) std::printf("      q4_route took against its own bf16 logits by %.6f\n", own);
          std::printf("      engine set (rank order):");
          for (uint32_t i = 0; i < ref.k; ++i)
            std::printf(" %u:%.6f", row[kr::kIds + i], double(eng[row[kr::kIds + i]]));
          if (ref.experts) {   // the engine's own top 10 by its tapped logits
            std::vector<uint32_t> o(ref.experts);
            for (uint32_t e = 0; e < ref.experts; ++e) o[e] = e;
            std::partial_sort(o.begin(), o.begin() + 10, o.end(),
                              [&](uint32_t a, uint32_t b) { return eng[a] > eng[b]; });
            std::printf("\n      engine top 10:");
            for (uint32_t i = 0; i < 10; ++i) std::printf(" %u:%.6f", o[i], double(eng[o[i]]));
          }
          std::printf("\n      reference top 10:");
          for (uint32_t t = 0; t < 10 && t < ref.top; ++t)
            std::printf(" %d:%.6f", ref.top_ids[t], double(ref.top_logit[t]));
          std::printf("\n");
        }
      }
    }
    return;
  }
  ++c.bad;
  if (c.bad <= 10)
    std::printf("    %s L%u row %u: the expert set differs beyond a near-tie (gap %.3e, %zu experts)\n", p, l, r, double(gap),
                og.size());
}

// Gate S for one (row, QSA layer): `eb` / `rb` the engine's / reference's blocks (ascending); `esc` the engine's scores
// of the row (null: none readable for this layer) and `rsc` the reference's (null: an old golden set). Returns true
// for a near-tie / rounding row (the token gate then reports instead of failing downstream).
bool compare_selection(const std::vector<uint32_t>& eb, const std::vector<uint32_t>& rb, float gap, float tol,
                       const float* esc, const float* rsc, uint32_t n, Counts& c, const char* p, uint32_t row, uint32_t l,
                       const char* what) {
  if (eb == rb) {
    ++c.exact;
    return false;
  }
  if (gap == 0.0f) {
    ++c.undetermined;
    return true;
  }
  if (esc && rsc) {
    const Swap s = judge_selection(esc, rsc, n, eb, rb);
    if (s.ok()) {
      count_swap(s, c);
      return true;
    }
    if (++c.bad <= 10)
      std::printf("    %s QSA L%u row %u: %s differs beyond rounding (%zu blocks swapped, reference gap %.3e, scores "
                  "cosine %.6f, deficit %.3e, row noise %.3e)\n", p, l, row, what, s.swapped, double(gap), s.cos, s.deficit,
                  s.noise);
    return false;
  }
  if (gap <= tol) {
    ++c.near;
    return true;
  }
  if (++c.bad <= 10)
    std::printf("    %s QSA L%u row %u: %s differs beyond a near-tie (gap %.3e)\n", p, l, row, what, double(gap));
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string arg = argc > 1 ? argv[1] : "";
  const std::string gdir = argc > 2 ? argv[2] : "oracle-out/flash-next/golden";
  qwen4exp_rig::Options o;
  o.max_len = 16384;
  o.debug_tap = true;
  bool inject = false, prefill = false;
  uint32_t chunk = 0;   // 0 = kPfC
  std::string bdir;   // baseline:<dir> - the bf16 golden set the engine must be no worse than, against <oracle dir>'s fp32
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "int8") o.int8_head = true;
    else if (a == "inject") inject = true;
    else if (a == "prefill") prefill = true;
    else if (a.rfind("prefill:", 0) == 0) { prefill = true; chunk = uint32_t(std::strtoul(a.c_str() + 8, nullptr, 10)); }
    else if (a == "pp2") o.devices = 2;
    else if (a.rfind("pp2:", 0) == 0) { o.devices = 2; o.split = uint32_t(std::strtoul(a.c_str() + 4, nullptr, 10)); }
    else if (a.rfind("layers:", 0) == 0) o.layers = uint32_t(std::strtoul(a.c_str() + 7, nullptr, 10));
    else if (a.rfind("baseline:", 0) == 0) bdir = a.substr(9);
    else {
      std::fprintf(stderr, "qwen4exp_golden_test: unknown flag %s (int8, inject, pp2[:split], layers:N, "
                   "prefill[:chunk], baseline:<dir>)\n", a.c_str());
      return 2;
    }
  }
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(arg, &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  g_first_row_gated = std::ifstream(snap + "/qwen4exp_synth.json").good();
  std::vector<std::string> prompts;
  for (const char* p : kPrompts)
    if (golden::exists(gdir + "/" + p + ".golden.safetensors") && golden::exists(gdir + "/" + p + ".ids")) prompts.push_back(p);
  if (prompts.empty() || prompts[0] != "q4exp_short") {
    std::printf("SKIP: %s/q4exp_short.{ids,golden.safetensors} is absent (tools/oracle/qwen4exp_ref.py synth)\n",
                gdir.c_str());
    return 77;
  }
  if (o.devices == 2 && l0::Context::gpu_count() < 2) {
    std::printf("SKIP: pp2 needs two GPUs, Level Zero shows %u\n", l0::Context::gpu_count());
    return 77;
  }
  const float tie_tol = env_tol("B70_Q4_TIE_TOL", 1e-3f), sel_tol = env_tol("B70_Q4_SEL_TOL", 1e-3f);
  qwen4exp_rig::Rig rig;
  qwen4exp_rig::build(rig, snap, o);
  rq::Qwen4ExpEngine& eng = *rig.eng;
  const model::Qwen4ExpDesc& d = eng.model().desc;
  const uint32_t nq = d.qsa_before(d.layers);
  uint32_t last_qsa = d.layers;   // the QSA layer whose block scores the engine keeps (read_last_qsa_scores)
  for (uint32_t l = 0; l < d.layers; ++l)
    if (d.is_qsa(l)) last_qsa = l;
  eng.set_injected_selection(inject);
  std::printf("%s: %u layers, %s dense, lm_head %s, flash attention, %u device(s)%s, %zu launches a token%s; "
              "tolerances: routing %.1e (B70_Q4_TIE_TOL), selection %.1e (B70_Q4_SEL_TOL)\n", snap.c_str(), d.layers,
              model::q4_form_name(d.forms.dense), o.int8_head ? "int8" : "bf16",
              eng.devices(),
              eng.devices() == 2 ? (std::string(", split ") + std::to_string(eng.split())).c_str() : "",
              eng.launches(), inject ? " (INJECTED selections)" : "", double(tie_tol), double(sel_tol));
  if (prefill) std::printf("the prompt through Qwen4ExpEngine::prefill (chunks of %u)\n", chunk ? chunk : rq::kPfC);

  bool gate_ok = true;
  Counts route_c, sel_c;
  // baseline:<dir> - the expert sets / block selections differing from the fp32 golden's: the engine's, the bf16's
  uint64_t bl_route_rows = 0, bl_route_eng = 0, bl_route_base = 0, bl_sel_rows = 0, bl_sel_eng = 0, bl_sel_base = 0;
  uint64_t bl_logit_rows = 0;
  double bl_logit_eng = 0, bl_logit_base = 0;   // the decision rows' summed logits distance (1 - cosine) from fp32's
  uint64_t ple_rows = 0, ple_bad = 0, reported = 0;
  std::vector<double> sa, sb;
  for (const std::string& pname : prompts) {
    const std::vector<uint32_t> ids = qwen4exp_rig::read_ids(gdir + "/" + pname + ".ids", d.vocab);
    CHECK(!ids.empty());
    golden::Golden g(gdir + "/" + pname + ".golden.safetensors");
    const uint32_t T = uint32_t(ids.size()), rows = T + kGen;
    if (rows > eng.max_len()) {
      std::printf("  %s: %u rows exceed max_len %u - skipped\n", pname.c_str(), rows, eng.max_len());
      continue;
    }
    const uint32_t Lr = uint32_t(g.dim("logits", 2, 0));
    CHECK_EQ(g.dim("logits", 2, 1), uint64_t(d.vocab));
    CHECK(Lr >= kGen + 1 && Lr <= rows);
    const uint32_t lrow0 = rows - Lr;
    const float* glog = g.f32("logits", size_t(Lr) * d.vocab);
    const int32_t* gtok = g.i32("tokens", kGen);
    const int64_t* gple = g.has("ple.ids") ? g.i64("ple.ids", size_t(rows) * 16) : nullptr;
    std::printf("\n================ %s: %u prompt ids, %u generated ================\n", pname.c_str(), T, kGen);
    // the bf16 baseline of this prompt: its rows below `share` were fed the ids the fp32 golden was (its greedy ids
    // equal fp32's up to there)
    std::unique_ptr<golden::Golden> gbl;
    uint32_t share = 0;
    if (!bdir.empty()) {
      const std::string bp = bdir + "/" + pname + ".golden.safetensors";
      if (!golden::exists(bp)) {
        std::printf("  baseline: %s is absent\n", bp.c_str());
        CHECK(false);
      }
      gbl = std::make_unique<golden::Golden>(bp);
      const int32_t* btok = gbl->i32("tokens", kGen);
      uint32_t part = 0;
      while (part < kGen && btok[part] == gtok[part]) ++part;
      share = T + part;
      std::printf("  baseline %s: its greedy ids equal the fp32 golden's %s; compared on rows below %u\n", bp.c_str(),
                  part == kGen ? "all through" : ("up to step " + std::to_string(part)).c_str(), share);
    }
    const auto base_route = [&](uint32_t l, uint32_t row) {
      return gbl->i32("route.ids.L" + std::to_string(l), size_t(rows) * d.top_k) + size_t(row) * d.top_k;
    };
    // the bf16 baseline's selection of (row, QSA layer), sorted (empty: it keeps no such row)
    const auto base_sel = [&](uint32_t l, uint32_t row) {
      const std::string k = "qsa.sel.L" + std::to_string(l);
      std::vector<uint32_t> v;
      if (!gbl->has(k)) return v;
      const uint32_t R = uint32_t(gbl->dim(k, 2, 0));
      if (row < rows - R) return v;
      const int32_t* b = gbl->i32(k, size_t(R) * 512) + size_t(row - (rows - R)) * 512;
      v.assign(b, b + 512);
      std::sort(v.begin(), v.end());
      return v;
    };
    // one (row, layer) route / one (row, QSA layer) selection against fp32's, for both
    const auto base_count_route = [&](const uint32_t* eng_row, const int32_t* want, float gap, uint32_t l, uint32_t row) {
      if (!gbl || row >= share || gap == 0.0f) return;
      ++bl_route_rows;
      bl_route_eng += swapped(eng_row + kr::kIds, d.top_k, want, d.top_k);
      bl_route_base += swapped(base_route(l, row), d.top_k, want, d.top_k);
    };
    const auto base_count_sel = [&](const std::vector<uint32_t>& eb, const std::vector<uint32_t>& rb, float gap,
                                    uint32_t l, uint32_t row) {
      if (!gbl || row >= share || gap == 0.0f) return;
      const std::vector<uint32_t> bb = base_sel(l, row);
      if (bb.empty()) return;
      ++bl_sel_rows;
      bl_sel_eng += swapped(eb.data(), eb.size(), rb.data(), rb.size());
      bl_sel_base += swapped(bb.data(), bb.size(), rb.data(), rb.size());
    };
    std::vector<std::vector<double>> tap_eng(d.layers);   // baseline: each row's tap cosine against fp32 (rows < share)
    // per QSA layer: the reference's selection rows and gaps
    struct Sel {
      uint32_t layer = 0, row0 = 0, R = 0, W = 0;
      const int32_t* blocks = nullptr;
      const float* gap = nullptr;
      const float* score = nullptr;   // qsa.score: [R][W], the rows of qsa.sel (null: an old golden set)
    };
    std::vector<Sel> sels;
    bool have_sel_scores = false, have_route_scores = true;
    for (uint32_t l = 0; l < d.layers; ++l) {
      if (!d.is_qsa(l)) continue;
      Sel s;
      s.layer = l;
      const std::string ls = std::to_string(l);
      if (g.has("qsa.gap.L" + ls)) s.gap = g.f32("qsa.gap.L" + ls, rows);
      if (g.has("qsa.sel.L" + ls)) {
        s.R = uint32_t(g.dim("qsa.sel.L" + ls, 2, 0));
        s.row0 = rows - s.R;
        s.blocks = g.i32("qsa.sel.L" + ls, size_t(s.R) * 512);
      }
      if (s.blocks && s.R && g.has("qsa.score.L" + ls)) {
        CHECK_EQ(g.dim("qsa.score.L" + ls, 2, 0), uint64_t(s.R));
        s.W = uint32_t(g.dim("qsa.score.L" + ls, 2, 1));
        CHECK(s.W >= rows / 4);   // row rows - 1's n = rows / 4 blocks
        s.score = g.f32("qsa.score.L" + ls, size_t(s.R) * s.W);
        have_sel_scores = true;
      }
      sels.push_back(s);
    }
    // the reference's router scores per layer (route.top.*) - absent in an old golden set
    std::vector<const int32_t*> top_ids(d.layers, nullptr);
    std::vector<const float*> top_p(d.layers, nullptr), route_w(d.layers, nullptr), top_logit(d.layers, nullptr);
    uint32_t top_k = 0;
    for (uint32_t l = 0; l < d.layers; ++l) {
      const std::string ls = std::to_string(l);
      if (!g.has("route.ids.L" + ls)) continue;
      if (!g.has("route.top.p.L" + ls) || !g.has("route.top.ids.L" + ls)) {
        have_route_scores = false;
        continue;
      }
      top_k = uint32_t(g.dim("route.top.p.L" + ls, 2, 1));
      CHECK(top_k >= 11);
      top_ids[l] = g.i32("route.top.ids.L" + ls, size_t(rows) * top_k);
      top_p[l] = g.f32("route.top.p.L" + ls, size_t(rows) * top_k);
      route_w[l] = g.f32("route.w.L" + ls, size_t(rows) * d.top_k);
      if (g.has("route.top.logit.L" + ls)) top_logit[l] = g.f32("route.top.logit.L" + ls, size_t(rows) * top_k);
    }
    const auto route_ref = [&](uint32_t l, uint32_t row) {
      RouteRef r;
      r.k = d.top_k;
      r.experts = d.experts;
      if (!top_p[l]) return r;
      r.top = top_k;
      r.top_ids = top_ids[l] + size_t(row) * top_k;
      r.top_p = top_p[l] + size_t(row) * top_k;
      r.w = route_w[l] + size_t(row) * d.top_k;
      if (top_logit[l]) r.top_logit = top_logit[l] + size_t(row) * top_k;
      return r;
    };
    std::printf("  judge: routing %s; gate S %s\n",
                have_route_scores ? "by the reference's router scores (route.top.*)"
                                  : "by the gap rule - this golden set has no router scores (route.top.*: regenerate "
                                    "it with qwen4exp_oracle.sh)",
                rows <= kDenseRows ? "- no rows past the cut (2051)"
                : have_sel_scores  ? ("by block scores on the last QSA layer (L" + std::to_string(last_qsa) +
                                      "), the gap rule on the others").c_str()
                                   : "by the gap rule - this golden set has no block scores (qsa.score.*: regenerate it "
                                     "with qwen4exp_oracle.sh)");
    std::vector<uint8_t> near_row(rows, 0);   // bit 0: a selection near-tie / swap, bit 1: a routing one
    std::vector<double> tap_min(d.layers, 1.0);
    uint32_t act0 = rows;
    if (g.has("H.L0")) act0 = rows - uint32_t(g.dim("H.L0", 2, 0));
    // the reference's list of row p in QSA layer q (inject): identity below a cut, else its blocks + the tail
    const auto feed = [&](uint32_t p) {
      for (uint32_t q = 0; q < nq; ++q) {
        uint32_t* list = eng.injected_list(q);
        const uint32_t n = (p + 1) / 4;
        const Sel& s = sels[q];
        if (n <= 512 || !s.blocks || p < s.row0) {
          if (n > 512) {
            std::printf("  inject: %s has no selection row for position %u of QSA layer %u\n", pname.c_str(), p, s.layer);
            CHECK(false);
          }
          for (uint32_t i = 0; i <= p; ++i) list[i] = i;
          list[rq::kCountWord] = p + 1;
          continue;
        }
        const int32_t* b = s.blocks + size_t(p - s.row0) * 512;
        uint32_t at = 0;
        for (uint32_t k = 0; k < 512; ++k)
          for (uint32_t j = 0; j < 4; ++j) list[at++] = uint32_t(b[k]) * 4 + j;
        for (uint32_t q2 = n * 4; q2 <= p; ++q2) list[at++] = q2;
        list[rq::kCountWord] = at;
      }
    };
    const auto check_row = [&](uint32_t row) {
      const std::vector<uint32_t> r = eng.read_routes();
      const std::vector<float> rl = d.dense() ? std::vector<float>() : eng.read_debug_router();   // the router tap
      for (uint32_t l = 0; l < d.layers; ++l) {
        const std::string ls = std::to_string(l);
        if (!g.has("route.ids.L" + ls)) continue;
        const int32_t* gi = g.i32("route.ids.L" + ls, size_t(rows) * d.top_k) + size_t(row) * d.top_k;
        const float gap = g.f32("route.gap.L" + ls, rows)[row];
        const uint64_t near0 = route_c.near + route_c.ulp + route_c.drift + route_c.swaps + route_c.undetermined;
        compare_route(r.data() + size_t(l) * rq::kRouteWords, gi, gap, tie_tol, route_ref(l, row), route_c, pname.c_str(),
                      row, l, rl.empty() ? nullptr : rl.data() + size_t(l) * d.router_n());
        base_count_route(r.data() + size_t(l) * rq::kRouteWords, gi, gap, l, row);
        if (route_c.near + route_c.ulp + route_c.drift + route_c.swaps + route_c.undetermined != near0)
          near_row[row] |= 2;
      }
      for (const Sel& s : sels) {   // gate S
        if (row < kDenseRows || !s.blocks || row < s.row0) continue;
        ++sel_c.rows;
        const std::vector<uint32_t> got = eng.read_selection(s.layer);
        std::vector<uint32_t> gb, wb(s.blocks + size_t(row - s.row0) * 512, s.blocks + size_t(row - s.row0) * 512 + 512);
        for (uint32_t k = 0; k < 512 && 4 * k < got.size(); ++k) gb.push_back(got[4 * k] / 4);
        std::sort(wb.begin(), wb.end());
        const float gap = s.gap ? s.gap[row] : 1.0f;
        // the engine's scores of this row: the last QSA layer's survive the replay (read_last_qsa_scores), not injected
        std::vector<float> esc;
        if (gb != wb && s.score && s.layer == last_qsa && !inject) esc = eng.read_last_qsa_scores();
        if (compare_selection(gb, wb, gap, sel_tol, esc.empty() ? nullptr : esc.data(),
                              s.score ? s.score + size_t(row - s.row0) * s.W : nullptr, (row + 1) / 4, sel_c,
                              pname.c_str(), row, s.layer, "the selection"))
          near_row[row] |= 1;
        base_count_sel(gb, wb, gap, s.layer, row);
      }
      if (gple) {   // the PLE ids, exact
        ++ple_rows;
        const std::vector<uint64_t> got = eng.read_ple_ids();
        for (uint32_t h = 0; h < 16; ++h)
          if (got[h] != uint64_t(gple[size_t(row) * 16 + h])) {
            if (ple_bad++ < 5) std::printf("    %s row %u: PLE head %u id %llu, reference %lld\n", pname.c_str(), row, h,
                                           (unsigned long long)got[h], (long long)gple[size_t(row) * 16 + h]);
            break;
          }
      }
      if (row >= act0) {   // the tap
        const std::vector<uint16_t> tap = eng.read_debug_H();
        for (uint32_t l = 0; l < d.layers; ++l) {
          if (!g.has("H.L" + std::to_string(l))) continue;
          const uint16_t* want = g.bf16("H.L" + std::to_string(l), size_t(rows - act0) * d.hc_n()) +
                                 size_t(row - act0) * d.hc_n();
          const double c = golden::compare_bf16(tap.data() + size_t(l) * d.hc_n(), want, d.hc_n(), sa, sb).cos;
          tap_min[l] = std::min(tap_min[l], c);
          if (gbl && row < share) tap_eng[l].push_back(c);
        }
      }
    };
    eng.reset();
    if (prefill) {
      // The prompt in one Qwen4ExpEngine::prefill; with `inject` the reference's lists per chunk
      if (inject)
        eng.set_prefill_injector([&](uint32_t q, uint32_t pos, uint32_t n_rows, uint32_t* lists) {
          for (uint32_t m = 0; m < n_rows; ++m) {
            uint32_t* list = lists + size_t(m) * rq::kListRow;
            const uint32_t p = pos + m, n = (p + 1) / 4;
            const Sel& s = sels[q];
            uint32_t at = 0;
            if (n <= 512 || !s.blocks || p < s.row0) {
              CHECK(n <= 512);   // a row past the cut needs the reference's selection row
              for (uint32_t i = 0; i <= p; ++i) list[at++] = i;
            } else {
              const int32_t* b = s.blocks + size_t(p - s.row0) * 512;
              std::vector<uint32_t> blocks(b, b + 512);
              std::sort(blocks.begin(), blocks.end());
              for (uint32_t k = 0; k < 512; ++k)
                for (uint32_t j = 0; j < 4; ++j) list[at++] = blocks[k] * 4 + j;
              for (uint32_t q2 = n * 4; q2 <= p; ++q2) list[at++] = q2;
            }
            list[rq::kCountWord] = at;
          }
        });
      eng.prefill(ids, chunk);
      const uint32_t c = chunk ? chunk : rq::kPfC, row0 = (T - 1) / c * c;
      const std::vector<uint32_t> r = eng.read_prefill_routes();
      for (uint32_t row = row0; row < T; ++row)
        for (uint32_t l = 0; l < d.layers; ++l) {
          const std::string ls = std::to_string(l);
          if (!g.has("route.ids.L" + ls)) continue;
          const int32_t* gi = g.i32("route.ids.L" + ls, size_t(rows) * d.top_k) + size_t(row) * d.top_k;
          const float gap = g.f32("route.gap.L" + ls, rows)[row];
          const uint64_t near0 = route_c.near + route_c.ulp + route_c.drift + route_c.swaps + route_c.undetermined;
          compare_route(r.data() + rq::pf_route_at(l) / 4 + size_t(row - row0) * rq::kRouteWords, gi, gap, tie_tol,
                        route_ref(l, row), route_c, pname.c_str(), row, l);
          base_count_route(r.data() + rq::pf_route_at(l) / 4 + size_t(row - row0) * rq::kRouteWords, gi, gap, l, row);
          if (route_c.near + route_c.ulp + route_c.drift + route_c.swaps + route_c.undetermined != near0)
            near_row[row] |= 2;
        }
      // the engine's block scores of the last chunk's rows in the last QSA layer (rows [0, C) written when the chunk
      // had sparse rows; none under inject: the selection is the reference's)
      const bool sparse = T - 1 >= kDenseRows;
      const std::vector<float> pf_scores = have_sel_scores && sparse && !inject ? eng.read_prefill_last_qsa_scores()
                                                                                 : std::vector<float>();
      const uint32_t stride = eng.max_len() / d.idx_compress;
      for (const Sel& s : sels) {   // gate S on the last chunk's rows
        if (!s.blocks) continue;
        const std::vector<uint32_t> lists = eng.read_prefill_selection(s.layer);
        for (uint32_t row = std::max(row0, std::max(kDenseRows, s.row0)); row < T; ++row) {
          ++sel_c.rows;
          const uint32_t* got = lists.data() + size_t(row - row0) * rq::kListRow;
          std::vector<uint32_t> gb, wb(s.blocks + size_t(row - s.row0) * 512, s.blocks + size_t(row - s.row0) * 512 + 512);
          for (uint32_t k = 0; k < 512 && 4 * k < got[rq::kCountWord]; ++k) gb.push_back(got[4 * k] / 4);
          std::sort(wb.begin(), wb.end());
          const float gap = s.gap ? s.gap[row] : 1.0f;
          const float* esc = !pf_scores.empty() && s.layer == last_qsa ? pf_scores.data() + size_t(row - row0) * stride
                                                                       : nullptr;
          if (compare_selection(gb, wb, gap, sel_tol, esc, s.score ? s.score + size_t(row - s.row0) * s.W : nullptr,
                                (row + 1) / 4, sel_c, pname.c_str(), row, s.layer, "the prefill's selection"))
            near_row[row] |= 1;
          base_count_sel(gb, wb, gap, s.layer, row);
        }
      }
      std::printf("  prefill: %u ids in chunks of %u (%zu launches), routing and gate S on rows %u..%u\n", T, c,
                  eng.prefill_launches(), row0, T - 1);
    }
    for (uint32_t t = 0; t < T && !prefill; ++t) {
      if (inject) feed(t);
      eng.ingest({ids[t]});
      check_row(t);
    }
    uint32_t det = 0, det_ok = 0, ties = 0, tie_ok = 0;
    int first_bad = -1;
    double logit_min = 1.0, first_row_cos = 1.0;
    double pr_eng = 0, pr_base = 0;   // baseline: this prompt's decision rows' logits distance from fp32's
    for (uint32_t j = 0; j < kGen; ++j) {
      const uint32_t row = T - 1 + j;
      const uint32_t got = eng.control(eng.devices() - 1).cur_token[0];
      const std::vector<float> lg = eng.read_logits();
      const float* want = glog + size_t(row - lrow0) * d.vocab;
      const double row_cos = golden::compare_f32(lg.data(), want, d.vocab, sa, sb).cos;
      logit_min = std::min(logit_min, row_cos);
      if (j == 0) first_row_cos = row_cos;
      if (gbl && row < share) {
        const uint32_t blr = uint32_t(gbl->dim("logits", 2, 0));
        CHECK(row >= rows - blr);
        ++bl_logit_rows;
        bl_logit_eng += 1 - row_cos;
        pr_eng += 1 - row_cos;
        const double bd = 1 - golden::compare_f32(gbl->f32("logits", size_t(blr) * d.vocab) +
                                                 size_t(row - (rows - blr)) * d.vocab, want, d.vocab, sa, sb).cos;
        bl_logit_base += bd;
        pr_base += bd;
      }
      const golden::GoldenDecision dec = golden::golden_decision(want, d.vocab, d.vocab_used);
      // the free run excuses any near-tie upstream; the injected run (the reference's selections) only a routing one -
      // its selections are the reference's, its routes still the engine's own
      bool upstream_near = false;
      for (uint32_t r = 0; r <= row; ++r) upstream_near = upstream_near || (near_row[r] & (inject ? 2 : 3));
      bool ok;
      if (dec.determined()) {
        ++det;
        ok = got == dec.set[0];
        det_ok += ok;
      } else {
        ++ties;
        ok = dec.contains(got);
        tie_ok += ok;
      }
      if (!ok) {
        if (upstream_near) {
          ++reported;   // a near tie upstream: reported, not failed
          std::printf("  step %u: engine %u, golden %u - after a near-tie row (reported)\n", j, got, uint32_t(gtok[j]));
        } else if (first_bad < 0) {
          first_bad = int(j);
        }
      }
      if (got != uint32_t(gtok[j])) {
        golden::print_top5("engine", lg.data(), d.vocab, d.vocab_used);
        golden::print_top5("golden", want, d.vocab, d.vocab_used);
      }
      if (inject) feed(T + j);
      eng.ingest({uint32_t(gtok[j])});   // teacher-forced: row T + j
      check_row(T + j);
    }
    const bool first_row_ok = !g_first_row_gated || first_row_cos >= kFirstRowCos;
    if (gbl) {   // the last prompt row against fp32 (printed; the decision rows' sum is gated after the prompts)
      const uint32_t blr = uint32_t(gbl->dim("logits", 2, 0));
      CHECK(blr <= rows && rows - blr <= T - 1);
      const double bcos = golden::compare_f32(gbl->f32("logits", size_t(blr) * d.vocab) + size_t(T - 1 - (rows - blr)) * d.vocab,
                                              glog + size_t(T - 1 - lrow0) * d.vocab, d.vocab, sa, sb).cos;
      std::printf("  the last prompt row's logits against fp32: engine cosine %.6f, bf16 reference %.6f; the decision rows' "
                  "distance (1 - cosine) summed: engine %.6f, bf16 reference %.6f\n", first_row_cos, bcos, pr_eng, pr_base);
      std::printf("  tap median cosine against fp32 (layer: engine / bf16 reference, rows below %u):", share);
      for (uint32_t l = 0; l < d.layers; ++l) {
        const std::string k = "H.L" + std::to_string(l);
        if (!g.has(k) || !gbl->has(k) || tap_eng[l].empty()) continue;
        const uint32_t bA = uint32_t(gbl->dim(k, 2, 0)), b0 = rows - bA;
        std::vector<double> bc;
        for (uint32_t row = std::max(act0, b0); row < share; ++row)
          bc.push_back(golden::compare_bf16(gbl->bf16(k, size_t(bA) * d.hc_n()) + size_t(row - b0) * d.hc_n(),
                                            g.bf16(k, size_t(rows - act0) * d.hc_n()) + size_t(row - act0) * d.hc_n(),
                                            d.hc_n(), sa, sb).cos);
        std::printf(" %u:%.4f/%.4f", l, median(tap_eng[l]), median(bc));
      }
      std::printf("\n");
    } else if (!first_row_ok)
      std::printf("  the last prompt row's logits: cosine %.6f against the reference, below %.3f - FAIL\n", first_row_cos,
                  kFirstRowCos);
    else if (!g_first_row_gated)
      std::printf("  the last prompt row's logits: cosine %.6f against the reference (real weights: not gated)\n",
                  first_row_cos);
    const bool ok = first_bad < 0 && first_row_ok;
    gate_ok = gate_ok && ok;
    std::printf("  gate: %u / %u determined rows exact, %u / %u tie rows in the argmax set%s; logits worst cosine %.6f\n",
                det_ok, det, tie_ok, ties, first_bad < 0 ? "" : (" - FIRST BAD STEP " + std::to_string(first_bad)).c_str(), logit_min);
    std::printf("  tap (min cosine over the activation tail):");
    for (uint32_t l = 0; l < d.layers; ++l) std::printf(" %u:%.4f", l, tap_min[l]);
    std::printf("\n");
  }
  std::printf("\nrouting: %llu (row, layer) - %llu exact, %llu near-ties (gap rule), %llu one-ulp ties (logits), %llu "
              "drift swaps (logit gap <= %.2f x the row's logit noise), %llu rounding swaps (scores: weights cosine >= "
              "%.6f, deficit <= %.2f x the score noise), %llu exact ties (undetermined), %llu differing\n",
              (unsigned long long)route_c.rows, (unsigned long long)route_c.exact, (unsigned long long)route_c.near,
              (unsigned long long)route_c.ulp, (unsigned long long)route_c.drift, route_c.drift_ratio_max,
              (unsigned long long)route_c.swaps, route_c.cos_min, route_c.deficit_ratio_max,
              (unsigned long long)route_c.undetermined, (unsigned long long)route_c.bad);
  std::printf("gate S: %llu (row >= 2051, QSA layer) - %llu exact, %llu near-ties (gap rule), %llu rounding swaps (scores: "
              "cosine >= %.6f, deficit <= %.2f x the row noise), %llu exact ties (undetermined), %llu differing; PLE ids: "
              "%llu rows, %llu differing; %llu token rows reported after a near tie\n",
              (unsigned long long)sel_c.rows, (unsigned long long)sel_c.exact, (unsigned long long)sel_c.near,
              (unsigned long long)sel_c.swaps, sel_c.cos_min, sel_c.deficit_ratio_max,
              (unsigned long long)sel_c.undetermined, (unsigned long long)sel_c.bad, (unsigned long long)ple_rows,
              (unsigned long long)ple_bad, (unsigned long long)reported);
  if (!bdir.empty()) {
    std::printf("against fp32, the engine / the bf16 reference: decision rows' logits distance (1 - cosine) summed "
                "%.6f / %.6f over %llu rows\n", bl_logit_eng, bl_logit_base, (unsigned long long)bl_logit_rows);
    std::printf("against fp32, the engine / the bf16 reference: experts swapped %llu / %llu over %llu (row, layer); "
                "blocks swapped %llu / %llu over %llu (row, QSA layer)\n", (unsigned long long)bl_route_eng,
                (unsigned long long)bl_route_base, (unsigned long long)bl_route_rows, (unsigned long long)bl_sel_eng,
                (unsigned long long)bl_sel_base, (unsigned long long)bl_sel_rows);
    CHECK(gate_ok);
    CHECK(bl_logit_eng <= bl_logit_base);
    CHECK(no_more_swaps(bl_route_eng, bl_route_base));
  } else {
    CHECK(gate_ok);
    CHECK_EQ(route_c.bad, uint64_t(0));
    if (!inject) CHECK_EQ(sel_c.bad, uint64_t(0));
  }
  CHECK_EQ(ple_bad, uint64_t(0));
  std::puts("qwen4exp_golden_test OK");
  return 0;
}
