// shared with the cost of a wide step on Qwen3.8-Flash-Next
// measured without a wide list - prefill chunks of C rows with context already in place, beside the plain step and the
// 4-row verify list of the same build and text (and the 2-row one). The whole model planned
// and loaded as b70-serve does (cli::qwen4exp::settle with the prefill scratch and the MTP head, the int8 head,
// --max-len auto).
//
//   probe_fn_wide_step <checkpoint> <ids file> pp|tp <depth>[,<depth>...]
//
// Per depth D: reset, the first D ids prefilled at the planner's chunk, then for C = 4, 8, 16, 32 in turn (the text
// continues: each tail is the next ids of the file):
//   - one chunk of C ids, then 256 ids in chunks of C, each one prefill() call timed on the host (the prefill's own
//     window: first launch to the first generated id); ms a chunk = the 256-id call / (256 / C), and the slope
//     (256-id call - 1-chunk call) / (256 / C - 1), which leaves out a call's fixed cost;
//   - 4 interleaved rounds of a plain step (verify(0), then commit(0)), a 2-row and a 4-row verify (the next ids of the
//     text as drafts, verify(1) / verify(3), then commit(0)).
// The plain step and the verifies are the medians of their 16 samples over the four C. Depths move by ~1.2k ids
// over a depth's run (printed).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "cli/qwen4exp_decode.h"
#include "cli/stdout_to_stderr.h"

namespace {

namespace cq = cli::qwen4exp;
namespace rq = runtime::qwen4exp;
using Clock = std::chrono::steady_clock;
using Ids = std::vector<uint32_t>;

double since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

double median(std::vector<double> x) {
  std::sort(x.begin(), x.end());
  return x.empty() ? 0.0 : x[x.size() / 2];
}

template <class Eng>
void run(Eng& e, const Ids& text, const std::vector<uint32_t>& depths, const char* mode) {
  constexpr uint32_t kTail = 256;
  const uint32_t widths[] = {4, 8, 16, 32};
  for (const uint32_t D : depths) {
    e.reset();
    size_t at = D;
    e.prefill(Ids(text.begin(), text.begin() + D));
    const auto next = [&](size_t n) {
      Ids v(text.begin() + at, text.begin() + at + n);
      at += n;
      return v;
    };
    std::vector<double> plain, ver2, ver;
    std::printf("%s depth %u:\n", mode, D);
    for (const uint32_t C : widths) {
      const uint32_t p0 = e.pos();
      auto t = Clock::now();
      e.prefill(next(C), C);
      const double one = since(t);
      t = Clock::now();
      e.prefill(next(kTail), C);
      const double all = since(t);
      const double n = double(kTail / C);
      for (int it = 0; it < 4; ++it) {
        t = Clock::now();
        e.verify(0);
        plain.push_back(since(t));
        e.commit(0, e.verify_ids()[0]);
        e.set_draft_input(0, text[at]);
        t = Clock::now();
        e.verify(1);
        ver2.push_back(since(t));
        e.commit(0, e.verify_ids()[0]);
        for (uint32_t i = 0; i < rq::kMaxDraft; ++i) e.set_draft_input(i, text[at + i]);
        t = Clock::now();
        e.verify(rq::kMaxDraft);
        ver.push_back(since(t));
        e.commit(0, e.verify_ids()[0]);
      }
      std::printf("  C %2u at pos %u: 1 chunk %.2f ms, %u ids %.1f ms = %.2f ms a chunk (slope %.2f ms a chunk)\n", C,
                  p0, one, kTail, all, all / n, (all - one) / (n - 1.0));
      std::fflush(stdout);
    }
    std::printf("  plain step %.2f ms, 2-row verify %.2f ms (x%.2f), 4-row verify %.2f ms (x%.2f), medians of %zu each; "
                "pos at the end %u\n", median(plain), median(ver2), median(ver2) / median(plain), median(ver),
                median(ver) / median(plain), plain.size(), e.pos());
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: probe_fn_wide_step <checkpoint> <ids file> pp|tp <depth>[,<depth>...]\n");
    return 2;
  }
  const std::string mode = argv[3];
  if (mode != "pp" && mode != "tp") return 2;
  std::vector<uint32_t> depths;
  for (const std::string& s : cq::split_list(argv[4])) depths.push_back(uint32_t(std::stoul(s)));
  cq::DecodeArgs a;
  a.path = loader::resolve_snapshot(argv[1]);
  a.max_len = cli::MaxLenArg{true, 0};
  a.reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  a.cards = 2;
  a.lm_head = loader::LmHeadForm::Int8;
  a.prefill = true;
  a.load_mtp = true;
  a.pp_given = true;
  a.pipe.mode = mode == "tp" ? cli::Parallel::Tp : cli::Parallel::Pp;
  a.pipe.devices = mode == "tp" ? 1 : 2;
  const model::Qwen4ExpDesc full = loader::qwen4exp_checkpoint_desc(a.path, 0, false);
  const Ids text = cq::read_ids(argv[2], full.vocab);
  for (const uint32_t D : depths)
    if (size_t(D) + 4 * (256 + 32 + 4 * 4) + 64 > text.size()) {
      std::fprintf(stderr, "depth %u: the ids file has %zu ids, too few for the tails\n", D, text.size());
      return 2;
    }
  l0::Context c0(0u);
  l0::Context c1(c0, 1u);
  std::vector<l0::Context*> ctx = {&c0, &c1};
  const std::array<size_t, runtime::kPpDevices> dev{c0.memory_bytes(), c1.memory_bytes()};
  const cq::Settled s = cq::settle(full, a, dev, a.path);
  loader::Q4LoadedModel model = [&] {
    cli::StdoutToStderr redirect;
    return loader::load_qwen4exp(ctx, a.path, s.max_len, s.placement, a.lm_head, 0, true, s.tier ? &*s.tier : nullptr,
                                 s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, false);
  }();
  std::printf("probe_fn_wide_step: %s, max_len %u, prefill scratch %u rows\n", mode.c_str(), s.max_len, s.pf_rows);
  if (mode == "tp") {
    rq::Qwen4ExpTpEngine e(c0, c1, std::move(model), s.max_len, {}, a.host_experts);
    e.prepare_prefill();
    std::fprintf(stderr, "experts: the host-memory experts read once in %.0f ms\n", e.read_host_experts());
    run(e, text, depths, "tp");
  } else {
    rq::Qwen4ExpEngine e(ctx, std::move(model), s.max_len, false, runtime::PipelineOptions{}, {}, a.host_experts);
    e.prepare_prefill();
    run(e, text, depths, "pp");
  }
  return 0;
}
