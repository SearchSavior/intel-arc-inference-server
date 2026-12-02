// Qwen3.8-Flash-Next's prefill on `--parallel tp` against `--parallel pp` (GPU only; label
// checkpoint;qwen4exp;tp). One engine a process (each pins the 51.8 GB PLE table), so a comparison is two runs:
//   qwen4exp_tp_prefill_test <checkpoint> <ids> pp|tp|ppdump|tpdump <rows file> [layers 18] [n 4500] [bench 0]
// The prompt is <ids> cycled to n positions (4500: three chunks - all dense, straddling the dense range, a 404-row
// tail); --layers N with every expert resident, the whole model with each engine's tier as the CLI plans it.
//   pp  one prefill; writes the last logits, the first id, the last chunk's route rows and the control (its prefill's
//       last logits' cosine against its decode fill) to <rows file>
//   tp  (1) the walk: each chunk's launches are 2 x prefill_device_launches at the card's shapes, the head's 2 x
//           kPrefillHeadLaunches; both cards' Controls agree after the merge
//       (2) determinism: two prefills (reset between) leave the same last logits, first id and both cards' H, bitwise;
//           those logits, the first id, the last chunk's routes and H -> <rows file>.tp
//       (3) against pp's prefill: the last logits' cosine, the first id equal or inside pp's two-bf16-ulp window
//           (gated); the last chunk's routes - (row, layer) pairs with pp's expert set, the rest split by pp's p10 - p11
//           gap (near-ties within kTieTol) - printed
//       (4) against tp's own decode fill (ingest, one id a replay): the last logits' cosine within 2x the distance of
//           pp's own prefill from its decode fill (the control pp writes; qwen4exp_prefill_test's rule for a truncated
//           model), the first id; 32 greedy ids from each - printed
//   ppdump  pp's prefill (on any backend), then its last logits, first id, the last chunk's route rows and its last
//       QSA layer's block scores to <rows file> (no decode fill)
//   tpdump  tp's (1) and (2) and its <rows file>.tp, then stops (no pp rows, no decode fill)
//   tphook  the prefix cache's walk, each length of n (a comma list; <rows file> unused): (a) the prompt without a
//       block hook (the bench's walk) and with one that saves the state and the KV [0, end) at every snapshot point -
//       the mid-prompt saves made beside the cards' next set (save_state from the walk's shadow, save_kv on the copy
//       engine): last logits, first id and H bitwise where the hook's chunks are the bench's (the prompt's last block
//       end on the chunk grid; gated); (b) from each mid-prompt save: reset, load_kv, load_state, the rest of the prompt
//       with the hook - bitwise the hooked prefill from the last block end below the prompt's end (a follow-up turn's
//       restart; gated), the others printed (a shorter rest walks narrower chunks)
//   pphook / 1hook  tphook's checks on pp's two devices / on one card (pp's engine, the layers on device 0; the whole
//       model's tier needs host memory for 44 GB of experts - a --layers N run with B70_Q4_RESIDENT=random:<f>:<seed>
//       reads the misses through the read ahead as the whole model does): last logits and first id
//   tpwidths <widths>: one tp load whose scratch is the widest of the comma list (2048,4096,8192), then a
//       prefill at each width as the chunk (reset between): each one's launches, and against the first width's the
//       first id and 32 greedy ids (gated) and its last logits and both cards' H (printed: two widths' H differ in the
//       last bits - 2048 against 4096, 36000 ids, 2026-12-01)
//   bench > 0: only the timing - a 2048-id warm-up prefill, then `bench` prefills of each length in n (a comma list,
//   one load), each one's t/s; under B70_PREFILL_PROFILE=1 each one's phases (runtime/prefill/profile.h)
//   [backend l0 | l0-int8 | l0-against]: the engine under test prefills on that backend
//   (Qwen4ExpDesc::pf_int8; l0-against: l0, for a build's change against an earlier build's rows). pp with l0-int8 or
//   l0-against reads pp's l0 rows file instead of writing it: (1) the walk's launches, (2) determinism (last logits,
//   first id, routes bitwise), then against l0's prefill the last logits' cosine (l0-against gated within 2x the distance
//   of l0's prefill from its decode fill, the control l0's run wrote; l0-int8 printed - lossy, the served f32 judge
//   decides), the first id equal or inside l0's two-bf16-ulp window
//   (gated) and the last chunk's routes (printed). tp with l0-int8: the tp checks above against pp's l0 rows, (4)'s
//   distance printed.
//   [scratch rows]: the prefill scratch (2048 default; 4096, 8192), its prompt walked at the engine's own chunk rows
//   (Qwen4ExpTpEngine::prefill_chunk, Qwen4ExpEngine::prefill_chunk) - a dump's rows of one build against another's.
//   [kv8]: tp's KV cache int8 (--kv-cache int8).
// Exit 77 (SKIP) with one GPU or without the checkpoint.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/qwen4exp_kernels.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/prefill/profile.h"
#include "runtime/qwen4exp_rig.h"

namespace {
namespace rq = runtime::qwen4exp;
namespace kq = kernels::qwen4exp;
using Clock = std::chrono::steady_clock;
constexpr float kTieTol = 1e-3f;   // qwen4exp_prefill_test's near-tie window on the router's p10 - p11

float bf16_ulp(float v) {
  int e = 0;
  std::frexp(std::fabs(v), &e);
  return std::ldexp(1.0f, e - 8);
}
double cosine(const std::vector<float>& a, const std::vector<float>& b, uint32_t used) {
  double dot = 0, na = 0, nb = 0;
  for (uint32_t v = 0; v < used; ++v) {
    dot += double(a[v]) * b[v];
    na += double(a[v]) * a[v];
    nb += double(b[v]) * b[v];
  }
  return dot / std::sqrt(na * nb);
}
float bits(uint32_t w) {
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: qwen4exp_tp_prefill_test <checkpoint> <ids> pp|tp|ppdump|tpdump <rows file> [layers] [n] [bench]\n");
    return 2;
  }
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  const uint32_t layers = argc > 5 ? uint32_t(std::atoi(argv[5])) : 18;
  // n, or (bench) a comma list of lengths timed in one load - the prompt is the longest
  std::vector<uint32_t> lens;
  for (const char* p = argc > 6 ? argv[6] : "4500"; *p;) {
    lens.push_back(uint32_t(std::strtoul(p, const_cast<char**>(&p), 10)));
    if (*p == ',') ++p;
  }
  const uint32_t n = *std::max_element(lens.begin(), lens.end());
  const uint32_t bench = argc > 7 ? uint32_t(std::atoi(argv[7])) : 0;
  const bool i8 = argc > 8 && std::string(argv[8]) == "l0-int8";
  const bool against = i8 || (argc > 8 && std::string(argv[8]) == "l0-against");   // pp: read the rows file, not write it
  CHECK(argc <= 8 || against || std::string(argv[8]) == "l0");
  qwen4exp_rig::Rig rig;
  qwen4exp_rig::open(rig, 1);
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: one GPU\n");
    return 77;
  }
  qwen4exp_rig::open(rig, 2);
  const uint32_t max_len = std::max<uint32_t>(16384, (n + 64 + 1023) / 1024 * 1024);
  const bool kv8 = argc > 10 && std::string(argv[10]) == "kv8";   // [kv8]: tp's KV cache int8
  const model::Qwen4ExpDesc d = loader::qwen4exp_checkpoint_desc(snap, layers, kv8, i8);
  const std::vector<uint32_t> src = qwen4exp_rig::read_ids(argv[2], d.vocab);
  CHECK(!src.empty() && n >= 1);
  std::vector<uint32_t> prompt(n);
  for (uint32_t i = 0; i < n; ++i) prompt[i] = src[i % src.size()];
  const bool dump = std::string(argv[3]) == "tpdump" || std::string(argv[3]) == "ppdump";
  const bool widths = std::string(argv[3]) == "tpwidths";
  const bool hooks = std::string(argv[3]) == "tphook" || std::string(argv[3]) == "pphook" || std::string(argv[3]) == "1hook";
  const bool one = std::string(argv[3]) == "1hook";
  const std::string mode = one ? "pp" : dump || widths || hooks ? std::string(argv[3]).substr(0, 2) : argv[3];
  const std::string rows_path = argv[4];
  std::vector<uint32_t> ws;   // tpwidths: the chunk widths, the scratch the widest
  for (const char* p = widths ? argv[4] : ""; *p;) {
    ws.push_back(uint32_t(std::strtoul(p, const_cast<char**>(&p), 10)));
    if (*p == ',') ++p;
  }
  const uint32_t pf_rows = !ws.empty() ? rq::pf_wide_rows(*std::max_element(ws.begin(), ws.end()))
                           : argc > 9      ? rq::pf_wide_rows(uint32_t(std::atoi(argv[9])))
                                           : rq::kPfC;
  CHECK(mode == "pp" || mode == "tp");
  const uint32_t V = d.vocab;
  const bool whole = layers == loader::qwen4exp_checkpoint_desc(snap).layers;
  const std::array<size_t, runtime::kPpDevices> caps = {rig.c0->memory_bytes(), rig.c1->memory_bytes()};
  const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  const std::vector<uint32_t> prof = whole ? loader::load_q4_profile(snap, d) : std::vector<uint32_t>{};
  const std::vector<uint32_t>* pc = prof.empty() ? nullptr : &prof;
  std::unique_ptr<rq::Qwen4ExpEngine> pp;
  std::unique_ptr<rq::Qwen4ExpTpEngine> tp;
  if (mode == "pp") {
    const model::Q4Placement pl = one ? model::Q4Placement::one(d)
                                      : model::Q4Placement::two(d, rq::pp_split(d, max_len, true, false, true).split);
    std::optional<rq::ExpertTier> t;
    if (whole) t = rq::fill_tier(d, rq::expert_budget(d, pl, max_len, true, false, true, caps, reserve, pf_rows), pc);
    const std::vector<l0::Context*> ctx = one ? std::vector<l0::Context*>{rig.ctx[0]} : rig.ctx;
    pp = std::make_unique<rq::Qwen4ExpEngine>(
        ctx,
        loader::load_qwen4exp(ctx, snap, max_len, pl, loader::LmHeadForm::Int8, layers, false, t ? &*t : nullptr,
                              nullptr, pf_rows, kv8, false, i8),
        max_len);
    pp->prepare_prefill();
  } else {
    const model::Q4Placement pl = model::Q4Placement::tp2(d, model::Q4TpEnds::Split);
    std::optional<rq::ExpertTier> t0, t1;
    if (whole) {
      const rq::ExpertBudget b = rq::tp_expert_budget(d, pl, max_len, true, false, true, caps, reserve, pf_rows);
      t0 = rq::tp_fill_tier(d, b, 0, pc);
      t1 = rq::tp_fill_tier(d, b, 1, pc);
      std::printf("tp-prefill: the whole model: f %.4f / %.4f a card\n", rq::tp_card_f(b, 0), rq::tp_card_f(b, 1));
    }
    tp = std::make_unique<rq::Qwen4ExpTpEngine>(
        *rig.c0, *rig.c1,
        loader::load_qwen4exp(rig.ctx, snap, max_len, pl, loader::LmHeadForm::Int8, layers, false, t0 ? &*t0 : nullptr,
                              t1 ? &*t1 : nullptr, pf_rows, kv8, false, i8),
        max_len);
    tp->prepare_prefill();
  }
  const auto reset = [&] { pp ? pp->reset() : tp->reset(); };
  const auto prefill = [&](const std::vector<uint32_t>& ids) { pp ? pp->prefill(ids) : tp->prefill(ids); };
  const auto logits = [&] { return pp ? pp->read_logits() : tp->read_logits(); };
  const auto pending = [&] { return pp ? pp->pending() : tp->pending(); };
  std::printf("tp-prefill: %s, %u layers, max_len %u, prompt %u ids, prefill backend %s\n", mode.c_str(), layers, max_len,
              n, i8 ? "l0-int8" : "l0");

  if (bench > 0) {
    reset();
    prefill(std::vector<uint32_t>(prompt.begin(), prompt.begin() + std::min<uint32_t>(n, rq::kPfC)));   // warm-up
    for (uint32_t len : lens)
      for (uint32_t i = 0; i < bench; ++i) {
        reset();
        if (runtime::prefill::profile_enabled()) runtime::prefill::profile_reset();
        const Clock::time_point t0 = Clock::now();
        prefill(std::vector<uint32_t>(prompt.begin(), prompt.begin() + len));
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (runtime::prefill::profile_enabled())   // B70_PREFILL_PROFILE=1: the phases, both cards' lists summed
          runtime::prefill::profile_report((mode + " " + std::to_string(len)).c_str(), ms);
        std::printf("tp-prefill: %s bench %u: %u ids in %.1f ms = %.1f t/s\n", mode.c_str(), i, len, ms,
                    len * 1000.0 / ms);
      }
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }

  if (hooks) {   // tphook / pphook / 1hook
    struct Piece {
      uint32_t begin, end;
      std::vector<uint8_t> kv;   // save_kv's [begin, end)
    };
    struct Saved {
      std::vector<uint8_t> state;                   // the state at the point
      std::vector<std::shared_ptr<Piece>> pieces;   // the KV [0, point), a hook's rows each
    };
    constexpr uint32_t kBlock = rq::Qwen4ExpTpEngine::kBlock;
    static_assert(kBlock == rq::Qwen4ExpEngine::kBlock);
    const auto set_hook = [&](auto h) { pp ? pp->set_block_hook(h) : tp->set_block_hook(h); };
    // A hook saves the KV rows since the previous point (or the restored run's start, `from`), as the server's prefix
    // cache copies blocks: the hook's copies share the copy engine with the next pair's read ahead, and the whole
    // [0, point) a hook (1.42 GB of bf16 KV at 57,344 positions, 24,792 B a position, into pageable memory) held a
    // device's walk past the driver's 5 s job timeout - an engine reset, the host left spinning in save_kv.
    const auto saver = [&](std::map<uint32_t, Saved>& into, const Saved* from, uint32_t from_end) {
      return [&into, from, from_end, &pp, &tp](uint32_t end, bool) {
        const auto next = into.lower_bound(end);
        const Saved* p = next != into.begin() ? &std::prev(next)->second : from;
        const uint32_t begin = next != into.begin() ? std::prev(next)->first : from ? from_end : 0;
        Saved& s = into[end];
        s.state.resize(pp ? pp->state_bytes() : tp->state_bytes());
        pp ? pp->save_state(s.state.data()) : tp->save_state(s.state.data());
        if (p) s.pieces = p->pieces;
        auto k = std::make_shared<Piece>(Piece{begin, end, {}});
        k->kv.resize((pp ? pp->kv_bytes(end) : tp->kv_bytes(end)) - (pp ? pp->kv_bytes(begin) : tp->kv_bytes(begin)));
        pp ? pp->save_kv(begin, end, k->kv.data()) : tp->save_kv(begin, end, k->kv.data());
        s.pieces.push_back(std::move(k));
      };
    };
    const auto H = [&] { return tp ? tp->read_H(0) : std::vector<uint16_t>{}; };   // tp's: both cards' (equal)
    const char* what = one ? "one card" : pp ? "pp" : "tp";
    bool ok = true;
    for (uint32_t len : lens) {
      const std::vector<uint32_t> p(prompt.begin(), prompt.begin() + len);
      const uint32_t cw = pp ? pp->prefill_chunk(len) : tp->prefill_chunk(len), last = (len - 1) / kBlock * kBlock;
      set_hook(rq::Qwen4ExpEngine::BlockHook{});
      reset();
      prefill(p);
      const std::vector<float> lg0 = logits();
      const uint32_t first0 = pending();
      const std::vector<uint16_t> h0 = H();
      std::map<uint32_t, Saved> saves;
      set_hook(saver(saves, nullptr, 0));
      reset();
      prefill(p);
      const std::vector<float> lg = logits();
      const uint32_t first = pending();
      const std::vector<uint16_t> h = H();
      if (tp) CHECK(h == tp->read_H(1));
      const bool grid = last % cw == 0, same = lg == lg0 && first == first0 && h == h0;
      std::string at;
      for (const auto& [e, s] : saves) at += " " + std::to_string(e);
      std::printf("tp-prefill: %s hook %u ids (chunk %u): snapshot points%s; last logits, first id %u%s %s the walk "
                  "without the hook%s\n", what, len, cw, at.c_str(), first, tp ? ", H" : "",
                  same ? "bitwise" : "DIFFER from", grid ? "" : " (printed: its chunks are not the hook's)");
      ok = ok && (!grid || same);
      for (const auto& [e, s] : saves) {
        if (e >= len) continue;
        std::map<uint32_t, Saved> again;   // the restored run's own saves (its hook as the server sets it)
        set_hook(saver(again, &s, e));
        reset();
        for (const auto& k : s.pieces)
          pp ? pp->load_kv(k->begin, k->end, k->kv.data()) : tp->load_kv(k->begin, k->end, k->kv.data());
        pp ? pp->load_state(s.state.data(), e) : tp->load_state(s.state.data(), e);
        prefill(std::vector<uint32_t>(p.begin() + e, p.end()));
        const bool r_same = logits() == lg && pending() == first && H() == h;
        std::printf("tp-prefill: %s hook %u ids: restored at %u, the rest prefilled: last logits, first id %u%s %s the "
                    "hooked prefill%s\n", what, len, e, pending(), tp ? ", H" : "", r_same ? "bitwise" : "DIFFER from",
                    e == last ? "" : " (printed)");
        ok = ok && (e != last || r_same);
      }
      CHECK(saves.count(last) || last == 0);
    }
    set_hook(rq::Qwen4ExpEngine::BlockHook{});
    CHECK(ok);
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }

  if (widths) {
    const model::Qwen4ExpDesc c0 = model::q4_tp_card(d, 0);
    std::vector<float> lg0;
    std::vector<uint16_t> h00;
    std::vector<uint32_t> g0;
    uint32_t first0 = 0;
    bool ok = true;
    for (uint32_t w : ws) {
      CHECK(w >= 1 && w <= pf_rows);
      reset();
      const size_t l0 = tp->prefill_launches();
      const Clock::time_point t0 = Clock::now();
      tp->prefill(prompt, w);
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      size_t want = 2 * rq::kPrefillHeadLaunches;
      for (uint32_t p = 0; p < n; p += w)
        want += 2 * rq::prefill_device_launches(c0, model::Q4Placement::one(c0), 0, p, std::min(w, n - p));
      CHECK_EQ(tp->prefill_launches() - l0, want);
      const std::vector<float> lg = logits();
      const uint32_t first = pending();
      const std::vector<uint16_t> h0 = tp->read_H(0);
      CHECK(h0 == tp->read_H(1));
      std::vector<uint32_t> g;
      tp->generate(32, [&](uint32_t id) { g.push_back(id); });
      if (lg0.empty()) {
        lg0 = lg;
        h00 = h0;
        g0 = g;
        first0 = first;
      }
      const bool same = lg == lg0 && first == first0 && h0 == h00 && g == g0;
      uint32_t agree = 0, hd = 0;
      while (agree < 32 && g[agree] == g0[agree]) ++agree;
      for (size_t i = 0; i < h0.size(); ++i) hd += h0[i] != h00[i];
      std::printf("tp-prefill: chunk %u on the %u-row scratch: %zu launches, %.1f ms; last logits, first id %u, H and 32 "
                  "greedy ids %s the first width's%s\n", w, pf_rows, want, ms, first, same ? "bitwise" : "DIFFER from",
                  same ? "" : (" (logits cosine " + std::to_string(cosine(lg, lg0, d.vocab_used)) + ", H words differing " +
                               std::to_string(hd) + " of " + std::to_string(h0.size()) + ", greedy ids agree for " +
                               std::to_string(agree) + ")").c_str());
      ok = ok && first == first0 && g == g0;
    }
    CHECK(ok);
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }

  const uint32_t lastC = n - ((n - 1) / rq::kPfC) * rq::kPfC;
  // The last chunk's routes of two runs: (row, layer) pairs with the same expert set, the rest split by a's p10 - p11 gap.
  const auto route_line = [&](const std::vector<uint32_t>& ra, const std::vector<uint32_t>& rb) {
    uint64_t rows = 0, exact = 0, near = 0, beyond = 0;
    for (uint32_t l = 0; l < d.layers; ++l)
      for (uint32_t r = 0; r < lastC; ++r) {
        const uint32_t* x = ra.data() + rq::pf_route_at(l) / 4 + size_t(r) * rq::kRouteWords;
        const uint32_t* y = rb.data() + rq::pf_route_at(l) / 4 + size_t(r) * rq::kRouteWords;
        std::vector<uint32_t> g(x, x + kq::kTopK), w(y, y + kq::kTopK);
        std::sort(g.begin(), g.end());
        std::sort(w.begin(), w.end());
        ++rows;
        if (g == w) {
          ++exact;
          continue;
        }
        const float pg = bits(x[kq::route::kP10]) - bits(x[kq::route::kP11]);
        (pg <= kTieTol ? near : beyond) += 1;
      }
    return std::to_string(rows) + " (row, layer) - " + std::to_string(exact) + " the same set, " + std::to_string(near) +
           " near-ties, " + std::to_string(beyond) + " beyond";
  };
  if (pp && against && !dump) {   // l0-int8 (or this build's l0) against pp's l0 rows
    const size_t l0n = pp->prefill_launches();
    reset();
    prefill(prompt);
    size_t want = rq::kPrefillHeadLaunches;
    for (uint32_t p = 0; p < n; p += rq::kPfC)
      want += rq::prefill_chunk_launches(d, pp->model().placement, p, std::min(rq::kPfC, n - p));
    CHECK_EQ(pp->prefill_launches() - l0n, want);
    const std::vector<float> a = logits();
    const uint32_t a_first = pending();
    const std::vector<uint32_t> ar = pp->read_prefill_routes();
    reset();
    prefill(prompt);
    const bool same = logits() == a && pending() == a_first && pp->read_prefill_routes() == ar;
    std::printf("tp-prefill: (1) walk: %zu launches for %u ids; (2) two prefills: last logits, first id, routes %s\n", want,
                n, same ? "bitwise" : "DIFFER");
    CHECK(same);
    std::vector<float> pl(V);
    uint32_t p_first = 0;
    float ctl = 0;
    std::vector<uint32_t> prt(size_t(d.layers) * rq::kPfC * rq::kRouteWords);
    FILE* f = std::fopen(rows_path.c_str(), "rb");
    CHECK(f && std::fread(pl.data(), 4, V, f) == V && std::fread(&p_first, 4, 1, f) == 1 &&
          std::fread(prt.data(), 4, prt.size(), f) == prt.size() && std::fread(&ctl, 4, 1, f) == 1);
    std::fclose(f);
    const double cs = cosine(pl, a, d.vocab_used);
    const float gap = pl[p_first] - pl[a_first];
    const bool tok_ok = a_first == p_first || gap <= 2 * bf16_ulp(pl[p_first]);
    std::printf("tp-prefill: (3) against the l0 rows: last logits cosine %.7f (their prefill against its decode fill %.7f; "
                "bar: within 2x its distance), first id here %u / there %u%s; the last chunk's routes: %s\n", cs,
                double(ctl), a_first, p_first, a_first == p_first ? "" : (" (l0's gap " + std::to_string(gap) + ")").c_str(),
                route_line(prt, ar).c_str());
    CHECK(tok_ok);
    if (!i8) CHECK(1 - cs <= 2 * (1 - double(ctl)) + 1e-9);   // l0-int8's distance is lossy: printed, judged by f32
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }
  if (pp) {
    reset();
    prefill(prompt);
    const std::vector<float> lg = logits();
    const std::vector<uint32_t> rt = pp->read_prefill_routes();
    const uint32_t first = pending();
    if (dump) {
      std::vector<float> sc = pp->read_prefill_last_qsa_scores();
      const uint32_t stride = max_len / 4, p0 = n - lastC;
      for (uint32_t m = 0; m < rq::kPfC; ++m)   // only the rows' complete blocks are scores (the rest is stale)
        std::fill(sc.begin() + size_t(m) * stride + (m < lastC ? (p0 + m + 1) / 4 : 0),
                  sc.begin() + size_t(m + 1) * stride, 0.0f);
      FILE* f = std::fopen(rows_path.c_str(), "wb");
      CHECK(f && std::fwrite(lg.data(), 4, lg.size(), f) == lg.size() && std::fwrite(&first, 4, 1, f) == 1 &&
            std::fwrite(rt.data(), 4, rt.size(), f) == rt.size() && std::fwrite(sc.data(), 4, sc.size(), f) == sc.size());
      std::fclose(f);
      std::printf("tp-prefill: pp's last logits, first id, routes and last QSA layer's scores -> %s\n", rows_path.c_str());
      std::printf("qwen4exp_tp_prefill_test OK\n");
      return 0;
    }
    reset();   // the control: pp's own prefill against its decode fill
    pp->ingest(prompt);
    const float ctl = float(cosine(lg, logits(), d.vocab_used));
    FILE* f = std::fopen(rows_path.c_str(), "wb");
    CHECK(f && std::fwrite(lg.data(), 4, lg.size(), f) == lg.size() && std::fwrite(&first, 4, 1, f) == 1 &&
          std::fwrite(rt.data(), 4, rt.size(), f) == rt.size() && std::fwrite(&ctl, 4, 1, f) == 1);
    std::fclose(f);
    std::printf("tp-prefill: pp's prefill: first id %u, last logits cosine against pp's decode fill %.7f (the control); "
                "the last logits and the last chunk's routes -> %s\n", first, double(ctl), rows_path.c_str());
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }

  // (1) the walk
  const size_t l0 = tp->prefill_launches();
  reset();
  prefill(prompt);
  size_t want = 2 * rq::kPrefillHeadLaunches;
  const model::Qwen4ExpDesc c0 = model::q4_tp_card(d, 0);
  const uint32_t cw = tp->prefill_chunk(n);
  for (uint32_t p = 0; p < n; p += cw)
    want += 2 * rq::prefill_device_launches(c0, model::Q4Placement::one(c0), 0, p, std::min(cw, n - p));
  CHECK_EQ(tp->prefill_launches() - l0, want);
  CHECK_EQ(tp->pos(), n);
  const std::vector<float> a = logits();
  const uint32_t a_first = pending();
  const std::vector<uint16_t> h0 = tp->read_H(0);
  CHECK(h0 == tp->read_H(1));
  std::printf("tp-prefill: (1) walk: %zu launches for %u ids on both cards; pos %u; both cards' H bitwise\n", want, n,
              tp->pos());
  // (2) determinism
  reset();
  prefill(prompt);
  const bool same = logits() == a && pending() == a_first && tp->read_H(0) == h0 && tp->read_H(1) == h0;
  std::printf("tp-prefill: (2) two prefills: last logits, first id, H %s\n", same ? "bitwise" : "DIFFER");
  CHECK(same);
  const std::vector<uint32_t> tr = tp->read_prefill_routes();
  {   // tp's own rows beside pp's file (<rows file>.tp), for a bitwise before / after of a prefill change
    FILE* f = std::fopen((rows_path + ".tp").c_str(), "wb");
    CHECK(f && std::fwrite(a.data(), 4, a.size(), f) == a.size() && std::fwrite(&a_first, 4, 1, f) == 1 &&
          std::fwrite(tr.data(), 4, tr.size(), f) == tr.size() && std::fwrite(h0.data(), 2, h0.size(), f) == h0.size());
    std::fclose(f);
  }
  if (dump) {
    std::printf("tp-prefill: tp's last logits, first id, routes and H -> %s.tp\n", rows_path.c_str());
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }
  // (3) against pp's prefill
  std::vector<float> pl(V);
  uint32_t p_first = 0;
  float ctl = 0;
  std::vector<uint32_t> prt(size_t(d.layers) * rq::kPfC * rq::kRouteWords);
  {
    FILE* f = std::fopen(rows_path.c_str(), "rb");
    CHECK(f && std::fread(pl.data(), 4, V, f) == V && std::fread(&p_first, 4, 1, f) == 1 &&
          std::fread(prt.data(), 4, prt.size(), f) == prt.size() && std::fread(&ctl, 4, 1, f) == 1);
    std::fclose(f);
  }
  const double cs = cosine(pl, a, d.vocab_used);
  const float gap = pl[p_first] - pl[a_first];
  const bool tok_ok = a_first == p_first || gap <= 2 * bf16_ulp(pl[p_first]);
  std::printf("tp-prefill: (3) against pp's prefill: last logits cosine %.7f, first id tp %u / pp %u%s; the last chunk's "
              "routes: %s\n", cs, a_first, p_first,
              a_first == p_first ? "" : (" (pp's gap " + std::to_string(gap) + ")").c_str(), route_line(prt, tr).c_str());
  // (4) against tp's decode fill
  std::vector<uint32_t> g_pf;
  {
    tp->generate(32, [&](uint32_t id) { g_pf.push_back(id); });
  }
  reset();
  tp->ingest(prompt);
  const std::vector<float> dl = logits();
  const uint32_t d_first = pending();
  std::vector<uint32_t> g_dec;
  tp->generate(32, [&](uint32_t id) { g_dec.push_back(id); });
  uint32_t agree = 0;
  while (agree < 32 && g_pf[agree] == g_dec[agree]) ++agree;
  const double cd = cosine(dl, a, d.vocab_used);
  std::printf("tp-prefill: (4) against tp's decode fill: last logits cosine %.7f (pp's control %.7f; bar: within 2x its "
              "distance), first id prefill %u / decode %u; 32 greedy ids agree for the first %u\n", cd, double(ctl),
              a_first, d_first, agree);
  CHECK(tok_ok);
  if (!i8) CHECK(1 - cd <= 2 * (1 - double(ctl)) + 1e-9);   // l0-int8: printed (the f32 judge decides)
  std::printf("qwen4exp_tp_prefill_test OK\n");
  return 0;
}
