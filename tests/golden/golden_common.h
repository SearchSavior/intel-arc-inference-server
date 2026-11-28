#pragma once
// The golden gate's reusable half, extracted VERBATIM from
// `tests/golden/golden_gate_test.cc` so that
// `prefill_gate_test` grades a prefilled engine on exactly the machinery the
// decode gate is graded on -- the same tie-aware decision rule, the same
// masking, the same metrics, the same golden-file validation.
//
// **This file is a MOVE, not a rewrite.** Every comment came across word for
// word, and two of them are load-bearing records rather than explanation:
// `kBar`'s (the 2026-08-25 ruling that put `gdn_state` back to a diagnostic)
// and `golden_decision`'s (the controller's 2026-08-26 tie-aware gate
// semantics). Paraphrasing either would delete the ruling. The acceptance for
// the move is re-running BOTH golden gates and diffing the output against the
// run recorded before it: a pure move that changes a number is not a pure move.
//
// `golden_gate_test.cc` keeps its `kPrompts`, its `Verdict` and its `main`.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "model/qwen35.h"

namespace golden {
using model::Qwen35;

// The cosine bar for every tensor comparison in this test - and it marks rows
// `**LOW**`, it does not fail the run. The design is explicit that token equality
// is the gate and tensors are diagnostics, "because 64 layers of bf16 residual
// drift make a hard tensor bound either useless or flaky", and the `code`
// prompt is the standing demonstration: 36 of its 3904 tap comparisons sit
// below this bar on 3 of 61 positions while all 32 token ids are exact
// (docs/14-golden-gate.md).
//
// `gdn_state` was gating until a review ruled it back to a diagnostic
// (2026-08-25). Measured margin at the time of that ruling: worst 0.999537065
// (`code`, L60), i.e. 5.4e-4 of headroom on a bound the spec never asked to be
// hard. Anything that legitimately shifts numerics - or simply a longer prompt
// - could put it under, and failing the golden gate on a recurrent-state
// cosine would say "the engine is wrong" when the tokens say otherwise.
constexpr double kBar = 0.999;


// --- the golden file ------------------------------------------------------
// One safetensors file, mmapped, header parsed by the production parser
// (`SafetensorsSet::parse_header`) - SafetensorsSet itself wants a sharded
// checkpoint with an index.json, which a single oracle dump is not.
class Golden {
 public:
  explicit Golden(const std::string& path) : file_(path) {
    uint64_t hlen = 0;
    CHECK(file_.size() >= 8);
    std::memcpy(&hlen, file_.data(), 8);
    CHECK(hlen <= file_.size() - 8);
    data_start_ = size_t(8 + hlen);
    for (auto& e : loader::SafetensorsSet::parse_header(file_.data(), file_.size()))
      tensors_.emplace(e.first, e.second);
  }
  // Whether the dump carries a tensor (an optional one, like a MoE model's
  // router logits, is probed before it is read).
  bool has(const std::string& n) const { return tensors_.count(n) != 0; }
  const loader::TensorInfo& info(const std::string& n) const {
    auto it = tensors_.find(n);
    if (it == tensors_.end()) {
      std::fprintf(stderr, "golden file has no tensor '%s'\n", n.c_str());
      std::exit(1);
    }
    return it->second;
  }
  // shape[i] with the rank checked first: a 1-D tensor indexed at [1] is
  // undefined behaviour, and a golden file is untrusted input like any other.
  uint64_t dim(const std::string& n, size_t rank, size_t i) const {
    const loader::TensorInfo& t = info(n);
    if (t.shape.size() != rank) {
      std::fprintf(stderr, "golden '%s' is %zu-D, expected %zu-D\n", n.c_str(), t.shape.size(),
                   rank);
      std::exit(1);
    }
    return t.shape[i];
  }
  // dtype, element count AND byte extent, the last mirroring what
  // loader/safetensors.cc does for the checkpoint: `data_offsets` is a claim in
  // a header, and a truncated or mislabelled dump must exit(1) with a message
  // rather than SIGBUS somewhere inside a cosine loop minutes later.
  const void* raw(const std::string& n, const char* dtype, size_t want_elems) const {
    const loader::TensorInfo& t = info(n);
    if (t.dtype != dtype) {
      std::fprintf(stderr, "golden '%s' is %s, expected %s\n", n.c_str(), t.dtype.c_str(), dtype);
      std::exit(1);
    }
    size_t elems = 1;
    for (uint64_t d : t.shape) elems *= size_t(d);
    if (elems != want_elems) {
      std::fprintf(stderr, "golden '%s' has %zu elements, expected %zu\n", n.c_str(), elems,
                   want_elems);
      std::exit(1);
    }
    const size_t esz = std::strcmp(dtype, "BF16") == 0 ? 2 : std::strcmp(dtype, "I64") == 0 ? 8 : 4;   // F32 / I32 are 4
    const size_t want_bytes = want_elems * esz;
    if (t.begin > t.end || t.end - t.begin != want_bytes) {
      std::fprintf(stderr, "golden '%s' spans %llu bytes ([%llu, %llu)), expected %zu\n", n.c_str(),
                   (unsigned long long)(t.end - t.begin), (unsigned long long)t.begin,
                   (unsigned long long)t.end, want_bytes);
      std::exit(1);
    }
    const size_t avail = file_.size() - data_start_;
    if (t.end > avail) {
      std::fprintf(stderr,
                   "golden '%s' ends at %llu, past the file's %zu-byte data section - truncated?\n",
                   n.c_str(), (unsigned long long)t.end, avail);
      std::exit(1);
    }
    return file_.data() + data_start_ + t.begin;
  }
  const uint16_t* bf16(const std::string& n, size_t e) const {
    return static_cast<const uint16_t*>(raw(n, "BF16", e));
  }
  const float* f32(const std::string& n, size_t e) const {
    return static_cast<const float*>(raw(n, "F32", e));
  }
  const int32_t* i32(const std::string& n, size_t e) const {
    return static_cast<const int32_t*>(raw(n, "I32", e));
  }
  // The qwen4_exp golden sets' ple.ids (I64 [T + gen][16]).
  const int64_t* i64(const std::string& n, size_t e) const {
    return static_cast<const int64_t*>(raw(n, "I64", e));
  }

 private:
  loader::MappedFile file_;
  size_t data_start_ = 0;
  std::map<std::string, loader::TensorInfo> tensors_;
};

// --- metrics, fp64 throughout ---------------------------------------------
struct Metric {
  double cos = 1.0;   // dot / (|a| |b|)
  double rel = 0.0;   // |a - b| / |b|   (b = the oracle)
  double nb = 0.0;    // |b|, the oracle's norm - a cosine is only as meaningful
  double err = 0.0;   // |a - b|          as the magnitude it is divided by
};
Metric compare(const double* a, const double* b, size_t n) {
  double ab = 0, aa = 0, bb = 0, dd = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
    dd += d * d;
  }
  Metric m;
  m.cos = (aa > 0.0 && bb > 0.0) ? ab / (std::sqrt(aa) * std::sqrt(bb)) : (aa == bb ? 1.0 : 0.0);
  m.nb = std::sqrt(bb);
  m.err = std::sqrt(dd);
  m.rel = bb > 0.0 ? m.err / m.nb : m.err;
  return m;
}
// bf16 words widened to fp64 before anything is accumulated.
Metric compare_bf16(const uint16_t* a, const uint16_t* b, size_t n, std::vector<double>& sa,
                    std::vector<double>& sb) {
  sa.resize(n);
  sb.resize(n);
  for (size_t i = 0; i < n; ++i) {
    sa[i] = common::bf16_to_f32(a[i]);
    sb[i] = common::bf16_to_f32(b[i]);
  }
  return compare(sa.data(), sb.data(), n);
}
Metric compare_f32(const float* a, const float* b, size_t n, std::vector<double>& sa,
                   std::vector<double>& sb) {
  sa.resize(n);
  sb.resize(n);
  for (size_t i = 0; i < n; ++i) {
    sa[i] = a[i];
    sb[i] = b[i];
  }
  return compare(sa.data(), sb.data(), n);
}

// argmax with the engine's rule: indices >= VOCAB_USED cannot win, and an
// exact tie goes to the LOWER index (src/kernels/argmax.cl). torch's argmax
// breaks ties the same way, so the two are compared like with like.
uint32_t argmax_masked(const float* row, uint32_t n, uint32_t used) {
  uint32_t best = 0;
  float bv = -INFINITY;
  for (uint32_t i = 0; i < n && i < used; ++i)
    if (row[i] > bv) { bv = row[i]; best = i; }
  return best;
}
uint32_t argmax_full(const float* row, uint32_t n) { return argmax_masked(row, n, n); }

// --- the controller's gate-semantics ruling, 2026-08-26 --------------------
//
// **A golden decision row whose top-1 is not unique is UNDETERMINED.** The
// oracle's logits are bf16 values widened to fp32 (`dump.py` records
// `out.logits[0].to(torch.float32)` and `out.logits` from a bf16 model IS
// bf16), so a decision row carries ~8 mantissa bits and two candidates can land
// on the same word. When they do, `torch.argmax` returns the lower index - and
// that is a property of torch's tie-break, not an output of the model. Asserting
// it would make this gate grade the engine on a coin toss (docs/14, "Undetermined
// rows: the rule, and why it is not a weakening").
//
// This is NOT a tolerance and it is NOT a relaxation of the bar. On a row where
// the maximum IS unique the gate is exactly as strict as it always was: one id,
// element-exact. The ruling only declines to assert an answer the reference does
// not contain. It applies to BOTH checkpoints - the published one's `cjk` golden
// set has had two such rows since it was made.
struct GoldenDecision {
  std::vector<uint32_t> set;   // ascending; set[0] is what torch's argmax returned
  float value = 0.0f;
  bool determined() const { return set.size() == 1; }
  bool contains(uint32_t id) const {
    return std::find(set.begin(), set.end(), id) != set.end();
  }
};
// Same masking rule as argmax_masked, so the set and the argmax cannot disagree
// about which columns are eligible. fp32 `==` here is bit-equality for every
// value a finite logit can take, which is what "the reference does not
// distinguish them" means.
//
// **The set is empty only if the whole row is NaN.** NaN compares false against
// everything, so neither loop below would ever fire - and every caller indexes
// `set[0]`. `dump.py` does NOT rule that out: its finiteness abort covers
// `resid.L{n-1}` only, never a `logits` row (see its "Hard aborts" list). An
// earlier version of this comment said that it did, and that was wrong. The
// CHECK below turns a corrupt future golden into a named failure at a named
// line instead of undefined behaviour. It cannot fire on any golden file that
// exists today - every logit row in all nine is finite.
GoldenDecision golden_decision(const float* row, uint32_t n, uint32_t used) {
  GoldenDecision d;
  const uint32_t lim = n < used ? n : used;
  float bv = -INFINITY;
  for (uint32_t i = 0; i < lim; ++i)
    if (row[i] > bv) bv = row[i];
  d.value = bv;
  for (uint32_t i = 0; i < lim; ++i)
    if (row[i] == bv) d.set.push_back(i);
  CHECK(!d.set.empty());   // an all-NaN golden logits row - see above
  return d;
}

void print_top5(const char* tag, const float* row, uint32_t n, uint32_t used) {
  std::vector<std::pair<float, uint32_t>> v;
  v.reserve(n);
  for (uint32_t i = 0; i < n && i < used; ++i) v.emplace_back(row[i], i);
  std::partial_sort(v.begin(), v.begin() + 5, v.end(),
                    [](const std::pair<float, uint32_t>& x, const std::pair<float, uint32_t>& y) {
                      return x.first != y.first ? x.first > y.first : x.second < y.second;
                    });
  std::printf("      %-8s", tag);
  for (int i = 0; i < 5; ++i) std::printf("  %u:%.5f", v[size_t(i)].second, double(v[size_t(i)].first));
  std::printf("\n");
}

std::vector<uint32_t> read_ids(const std::string& path) {
  std::ifstream f(path);
  if (!f) {
    std::fprintf(stderr, "cannot open prompt ids: %s\n", path.c_str());
    std::exit(1);
  }
  std::vector<uint32_t> ids;
  for (long long v; f >> v;) {
    CHECK(v >= 0 && v < (long long)Qwen35::kVocabUsed);
    ids.push_back(uint32_t(v));
  }
  return ids;
}
bool exists(const std::string& p) { return std::ifstream(p).good(); }

// ---- the f32 judge (Ornith) -----------------------------------
// The bf16 golden rounds where HF's bf16 model rounds; on Ornith its own determined rows
// disagree with exact arithmetic on the same weights (card run 2026-10-23: Ornith prose 18, cjk 14,
// code 3), and the engine took exact arithmetic's token at the rows it "failed". So
// its token gates JUDGE against the f32 teacher-forced reference - the same weights in
// float32, every generated step forced to the bf16 golden's token (ornith_ref.py --dtype f32
// --force; tools/oracle/ornith_ref.py), so its logits rows
// are the bf16 golden's contexts row for row - with the tie rule applied to ITS logits, widened
// by the second ruling of the day to a top-2 gap within one bf16 ulp (judge_row
// below). The bf16 golden stays a printed diagnostic beside it. Qwen3.8's
// gates take no judge and are unchanged.
//
// `--judge=<dir>` anywhere in argv names the judge directory (<dir>/<prompt>.golden.safetensors);
// take_judge removes it so the positional arguments keep their places.
// `<prefix><value>` anywhere in argv: its value, removed from argv (the positional arguments keep
// their places). Empty when absent.
std::string take_flag(int& argc, char** argv, const std::string& prefix) {
  std::string v;
  int w = 1;
  for (int r = 1; r < argc; ++r) {
    const std::string a = argv[r];
    if (a.rfind(prefix, 0) == 0)
      v = a.substr(prefix.size());
    else
      argv[w++] = argv[r];
  }
  argc = w;
  return v;
}
std::string take_judge(int& argc, char** argv) { return take_flag(argc, argv, "--judge="); }

// ---- accepted rows (the fourth) -------------------------------
// `--accept=<prompt>:<step>,...`: rows KNOWN to diverge from the judge, to be debugged on
// 2026-10-26. Such a row, if it fails, prints kAcceptNote with its gap and does not fail the test;
// any other failing row still does; an accepted row that passes prints "accepted row now passes -
// remove it". Set per registration in tests/CMakeLists.txt, holding exactly the rows that failed
// on 2026-10-23. The rows and what is known (card 0, 2026-10-23; judge gap / bf16 ulp):
//   golden_gate_ornith_i8head code 3 (0.138 / 0.125), cjk 15 (0.125 / 0.0625).
//   prefill_gate_ornith_l0-int8 prose 22 (0.469), cjk 15 (0.118): the same kernels at chunk 16 pass
//     both; the GDN state is as far from the pfi8 judge at chunk 2048 as at 16 (0.99476 / 0.99484
//     prose), and the failing run's row-22 logits are the closer to the judge (cos 0.99709 / 0.99534).
//   prefill_gate_ornith_l0_c16 (bf16) prose 18 (0.447), cjk 15: chunk widths 2048 / 64 / 32 / 16 / 8
//     leave the state's distance to f32 flat (0.996 prose) and flip the rows non-monotonically
//     (prose 18 wrong at 32 and 16, right at 8 and 2048) - chunk-boundary rounding of the GDN scan.
//   cjk 15 is a 3-4-way f32 near tie (four ids within 0.31) that different variants resolve differently.
// An entry may name the engine's id too, `prompt:step=id` (item 30 (4),  `cjk:15=99737`): it
// then accepts that id at that row only; without `=id` any id.
constexpr const char* kAcceptNote = "ACCEPTED (known divergence, 2026-10-23, debug 2026-10-26)";
struct AcceptList {
  static constexpr uint32_t kAnyId = UINT32_MAX;
  struct Row {
    std::string prompt;
    uint32_t step, id;
  };
  std::vector<Row> rows;
  bool has(const std::string& prompt, uint32_t step, uint32_t id) const {
    return std::any_of(rows.begin(), rows.end(), [&](const Row& r) {
      return r.prompt == prompt && r.step == step && (r.id == kAnyId || r.id == id);
    });
  }
};
AcceptList take_accept(int& argc, char** argv) {
  AcceptList a;
  const std::string v = take_flag(argc, argv, "--accept=");
  size_t i = 0;
  while (i < v.size()) {
    size_t j = v.find(',', i);
    if (j == std::string::npos) j = v.size();
    const std::string item = v.substr(i, j - i);
    const size_t c = item.find(':'), e = item.find('=');
    CHECK(c != std::string::npos && c > 0 && c + 1 < item.size() &&
          (e == std::string::npos || (e > c + 1 && e + 1 < item.size())));
    a.rows.push_back({item.substr(0, c), uint32_t(std::stoul(item.substr(c + 1, e - c - 1))),
                      e == std::string::npos ? AcceptList::kAnyId : uint32_t(std::stoul(item.substr(e + 1)))});
    i = j + 1;
  }
  return a;
}
struct Judge {
  std::unique_ptr<Golden> g;
  const float* logits = nullptr;   // [rows][V] fp32
  uint32_t V = 0;
  explicit operator bool() const { return g != nullptr; }
  const float* row(uint32_t r) const { return logits + size_t(r) * V; }
};
// The judge's decision row (the second): an f32 row whose top-2 gap
// is within ONE bf16 ulp of its top logit counts as a tie - the set is every id within one ulp
// of the top, and the engine passes the row if its id is in it. The ulp is
// prefill_gate_test.cc's bf16_near_tie's: the spacing of bf16 values at |top|, 2^(e - 8) with
// |top| = m 2^e, m in [0.5, 1) - between |top| / 256 and |top| / 128 (0.0625 at 12.4, 0.125 at
// 17.9). `top` is the f32 argmax (the masked lowest index on an exact tie, as golden_decision);
// `near` says the set exists only by this rule (the exact rule would call the row determined).
double bf16_ulp_at(float v) {
  int e = 0;
  std::frexp(std::fabs(v), &e);
  return std::ldexp(1.0, e - 8);
}
// The MoE gates' near-tie (Ornith's ruling; the qwen4_exp golden test's too): the top_k-th and (top_k + 1)-th router
// logits within one bf16 ulp of the former - the engine rounds the logits to bf16 before the softmax, so either expert
// may take the last slot. `lg` holds at least the top_k + 1 largest logits of the row (any order).
bool ulp_near_tie(const std::vector<float>& lg, uint32_t experts, uint32_t top_k) {
  std::vector<float> s(lg.begin(), lg.begin() + experts);
  std::nth_element(s.begin(), s.begin() + top_k, s.end(), std::greater<float>());
  const float l9 = s[top_k];
  const float l8 = *std::min_element(s.begin(), s.begin() + top_k);
  return double(l8) - double(l9) <= bf16_ulp_at(l8);
}
struct JudgedRow {
  GoldenDecision d;      // set ascending; determined() == the row binds exactly
  uint32_t top = 0;      // the judge's argmax
  bool near = false;     // a tie only by the one-ulp rule
  double gap = 0, ulp = 0;   // top - runner-up, and the ulp at top
};
JudgedRow judge_row(const float* row, uint32_t n, uint32_t used) {
  JudgedRow j;
  j.d = golden_decision(row, n, used);
  j.top = j.d.set[0];
  const uint32_t lim = n < used ? n : used;
  j.ulp = bf16_ulp_at(row[j.top]);
  double second = -INFINITY;
  for (uint32_t i = 0; i < lim; ++i)
    if (i != j.top && row[i] > second) second = row[i];
  j.gap = double(row[j.top]) - second;
  if (j.d.determined() && j.gap <= j.ulp) {
    j.near = true;
    j.d.set.clear();
    for (uint32_t i = 0; i < lim; ++i)
      if (double(row[j.top]) - double(row[i]) <= j.ulp) j.d.set.push_back(i);
  }
  return j;
}

// ---- the end of turn (item 30 (3)) -----------------------------------
// A real server stops at the model's end-of-turn id and sends it; the tests force a fixed length (ignore_eos), so a
// generated stream can run on past it into text no server sends. Every judge grades a generated stream only up to
// and including its first end-of-turn id: the rows after it are not graded and not counted as misses, and a row the
// judge rejects there is printed "past end of turn (row R): not graded". The ids are the model's eos list - its
// generation_config.json's eos_token_id (an integer or a list), the list b70-serve prints at startup - loaded once
// per process from the test's snapshot (load_end_of_turn). Without it every row is graded, said so.
inline std::vector<uint32_t>& end_of_turn_ids() {
  static std::vector<uint32_t> ids;
  return ids;
}
inline void load_end_of_turn(const std::string& snapshot) {
  std::string p = snapshot + "/generation_config.json";   // an unresolvable snapshot: the test skips or fails on it
  try {
    p = loader::resolve_snapshot(snapshot) + "generation_config.json";
  } catch (const std::exception&) {
  }
  std::vector<uint32_t>& ids = end_of_turn_ids();
  ids.clear();
  if (exists(p)) {
    const common::json::Value g = loader::read_json(p);
    if (const common::json::Value* e = g.find("eos_token_id")) {
      if (e->is_array())
        for (const common::json::Value& v : e->arr()) ids.push_back(uint32_t(v.num()));
      else
        ids.push_back(uint32_t(e->num()));
    }
  }
  std::printf("end of turn: ");
  if (ids.empty()) {
    std::printf("no eos_token_id in %s - every generated row is graded\n", p.c_str());
    return;
  }
  for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%u", i ? ", " : "ids ", ids[i]);
  std::printf(" (%s): a generated stream is graded up to and including its first one\n", p.c_str());
}
// The graded rows of a generated stream ids[0, n): [0, turn_end) - up to and including its first end-of-turn id
// (n when it has none).
template <class Id>
size_t turn_end(const Id* ids, size_t n) {
  const std::vector<uint32_t>& stop = end_of_turn_ids();
  for (size_t i = 0; i < n; ++i)
    if (std::find(stop.begin(), stop.end(), uint32_t(ids[i])) != stop.end()) return i + 1;
  return n;
}

// The judge of one prompt: the bf16 golden's rows, teacher-forced on exactly its `tokens` (a
// judge forced on anything else would decide other contexts). Absent: SKIP (77), as an absent
// golden is.
Judge open_judge(const std::string& dir, const std::string& prompt, const int32_t* gtok, uint32_t gen,
                 uint32_t rows) {
  Judge j;
  const std::string path = dir + "/" + prompt + ".golden.safetensors";
  if (!exists(path)) {
    std::printf("SKIP: the f32 judge %s is absent (tools/oracle/ornith_ref.py)\n", path.c_str());
    std::exit(77);
  }
  j.g = std::make_unique<Golden>(path);
  CHECK_EQ(j.g->dim("logits", 2, 0), uint64_t(rows));
  j.V = uint32_t(j.g->dim("logits", 2, 1));
  j.logits = j.g->f32("logits", size_t(rows) * j.V);
  CHECK_EQ(j.g->dim("tokens", 1, 0), uint64_t(gen));
  const int32_t* jt = j.g->i32("tokens", gen);
  for (uint32_t i = 0; i < gen; ++i)
    if (jt[i] != gtok[i]) {
      std::fprintf(stderr, "the f32 judge %s was not teacher-forced on the golden's tokens (step %u: %d vs %d)\n",
                   path.c_str(), i, jt[i], gtok[i]);
      std::exit(1);
    }
  return j;
}

}  // namespace golden
