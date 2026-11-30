// Host-only: the speculative acceptance rule over
// synthetic logits rows. No device.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "server/spec_accept.h"

namespace {

using server::Sampling;

// Regularised upper incomplete gamma Q(a, x) (Numerical Recipes gammq).
double gammq(double a, double x) {
  if (x <= 0) return 1.0;
  const double gln = std::lgamma(a);
  if (x < a + 1) {
    double ap = a, sum = 1.0 / a, del = sum;
    for (int n = 0; n < 1000; ++n) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (std::fabs(del) < std::fabs(sum) * 1e-15) break;
    }
    return 1.0 - sum * std::exp(-x + a * std::log(x) - gln);
  }
  double b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
  for (int i = 1; i < 1000; ++i) {
    const double an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (std::fabs(d) < 1e-300) d = 1e-300;
    c = b + an / c;
    if (std::fabs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1) < 1e-15) break;
  }
  return std::exp(-x + a * std::log(x) - gln) * h;
}

// Chi-square p-value of `counts` against the filtered distribution `f`; ids the
// filter dropped must have count 0.
double chi2_pvalue(const std::vector<uint64_t>& counts, const server::FilteredProbs& f,
                   const char* what) {
  uint64_t n = 0;
  for (uint64_t c : counts) n += c;
  double chi2 = 0;
  int bins = 0;
  for (uint32_t id = 0; id < counts.size(); ++id) {
    const double p = f.prob(id);
    if (p == 0) {
      if (counts[id] != 0) {
        std::fprintf(stderr, "%s: id %u has p = 0 but %llu draws\n", what, id,
                     static_cast<unsigned long long>(counts[id]));
        std::exit(1);
      }
      continue;
    }
    const double e = p * double(n);
    chi2 += (double(counts[id]) - e) * (double(counts[id]) - e) / e;
    ++bins;
  }
  const double pv = bins > 1 ? gammq(0.5 * (bins - 1), 0.5 * chi2) : 1.0;
  std::printf("%s: n %llu, bins %d, chi2 %.2f, p-value %.4f\n", what,
              static_cast<unsigned long long>(n), bins, chi2, pv);
  return pv;
}

std::vector<float> random_rows(uint32_t rows, uint32_t v, uint64_t seed, float scale) {
  std::mt19937_64 g(seed);
  std::normal_distribution<float> nd(0.0f, scale);
  std::vector<float> out(size_t(rows) * v);
  for (float& x : out) x = nd(g);
  return out;
}

// M4: the full procedure (sample drafts from q, accept against p) 1e6 times; the
// first emitted token must be distributed as filtered p_0, and the second emitted
// token, given d_1 was kept, as filtered p_1 (the synthetic rows are fixed, so
// p_1 does not depend on the first token).
void chi_square_case(const Sampling& s, const char* name) {
  constexpr uint32_t V = 50, K = 2;
  constexpr int kDraws = 1000000;
  const std::vector<float> p = random_rows(K + 1, V, 11, 1.5f);
  // The draft head approximates the main model: q_i = p_i + noise.
  std::vector<float> q = random_rows(K, V, 23, 0.8f);
  for (size_t i = 0; i < q.size(); ++i) q[i] += p[i];
  std::mt19937_64 rng(2026);
  std::vector<uint64_t> first(V, 0), second(V, 0);
  for (int it = 0; it < kDraws; ++it) {
    uint32_t d[K];
    for (uint32_t i = 0; i < K; ++i) d[i] = server::sample_draft(q.data() + i * V, V, s, rng);
    const server::AcceptResult r = server::accept_sampled(p.data(), q.data(), d, K, V, V, s, rng);
    CHECK(r.accepted <= K);
    ++first[r.accepted >= 1 ? d[0] : r.next_token];
    if (r.accepted >= 1) ++second[r.accepted >= 2 ? d[1] : r.next_token];
  }
  const std::string n0 = std::string(name) + " first token vs p_0";
  const std::string n1 = std::string(name) + " second token | d_1 kept vs p_1";
  CHECK(chi2_pvalue(first, server::filter_probs(p.data(), V, s), n0.c_str()) >= 0.01);
  CHECK(chi2_pvalue(second, server::filter_probs(p.data() + V, V, s), n1.c_str()) >= 0.01);
}

// deterministic drafts (prompt lookup, q a point mass).
// 1e6 iterations whose drafts cycle through a likely id, an unlikely one, one the filter
// drops (p = 0) and the argmax; the emitted tokens must be distributed as filtered p_0 and,
// given d_1 kept, p_1 - the drafts never move the distribution. The kept rate of a draft d
// is p(d).
void point_mass_case(const Sampling& s, const char* name) {
  constexpr uint32_t V = 50, K = 2;
  constexpr int kDraws = 1000000;
  const std::vector<float> p = random_rows(K + 1, V, 41, 1.5f);
  const server::FilteredProbs f0 = server::filter_probs(p.data(), V, s);
  const server::FilteredProbs f1 = server::filter_probs(p.data() + V, V, s);
  // Draft choices per row: [argmax, the 2nd, the last kept, an id the filter drops (id V - 1
  // when it drops none)].
  uint32_t dropped0 = 0;
  while (f0.prob(dropped0) > 0 && dropped0 + 1 < V) ++dropped0;
  const uint32_t choice[4][K] = {{f0.ids[0], f1.ids[0]},
                                 {f0.ids[std::min<size_t>(1, f0.ids.size() - 1)], f1.ids.back()},
                                 {f0.ids.back(), f1.ids[0]},
                                 {dropped0, f1.ids[std::min<size_t>(1, f1.ids.size() - 1)]}};
  std::mt19937_64 rng(2028);
  std::vector<uint64_t> first(V, 0), second(V, 0);
  uint64_t tried[4] = {}, kept[4] = {};
  for (int it = 0; it < kDraws; ++it) {
    const uint32_t* d = choice[it % 4];
    const server::AcceptResult r = server::accept_point_mass(p.data(), d, K, V, V, s, rng);
    CHECK(r.accepted <= K && r.next_token < V);
    ++tried[it % 4];
    kept[it % 4] += r.accepted >= 1;
    if (r.accepted == 0) CHECK(r.next_token != d[0]);   // the rejected id is never resampled
    ++first[r.accepted >= 1 ? d[0] : r.next_token];
    if (r.accepted >= 1) ++second[r.accepted >= 2 ? d[1] : r.next_token];
  }
  const std::string n0 = std::string(name) + " point mass: first token vs p_0";
  const std::string n1 = std::string(name) + " point mass: second token | d_1 kept vs p_1";
  CHECK(chi2_pvalue(first, f0, n0.c_str()) >= 0.01);
  CHECK(chi2_pvalue(second, f1, n1.c_str()) >= 0.01);
  for (int c = 0; c < 4; ++c) {
    const double rate = double(kept[c]) / double(tried[c]);
    const double want = f0.prob(choice[c][0]);
    // 5 sigma of a binomial over 250000 tries (and exact 0 for a dropped id).
    CHECK(std::fabs(rate - want) <= 5 * std::sqrt(want * (1 - want) / double(tried[c])) + 1e-12);
  }
}

}  // namespace

int main() {
  int cases = 0;
  // 1. Greedy.
  {
    const uint32_t argmax[4] = {7, 8, 9, 10};
    const uint32_t all[3] = {7, 8, 9};
    server::AcceptResult r = server::accept_greedy(argmax, all, 3);
    CHECK_EQ(r.accepted, 3u);
    CHECK_EQ(r.next_token, 10u);
    const uint32_t first_bad[3] = {1, 8, 9};
    r = server::accept_greedy(argmax, first_bad, 3);
    CHECK_EQ(r.accepted, 0u);
    CHECK_EQ(r.next_token, 7u);
    const uint32_t mid_bad[3] = {7, 2, 9};
    r = server::accept_greedy(argmax, mid_bad, 3);
    CHECK_EQ(r.accepted, 1u);
    CHECK_EQ(r.next_token, 8u);
    r = server::accept_greedy(argmax, nullptr, 0);   // k = 0: the plain step
    CHECK_EQ(r.accepted, 0u);
    CHECK_EQ(r.next_token, 7u);
    ++cases;
  }
  // 2-3. M4 chi-square, without and with the filter.
  {
    Sampling s;
    s.greedy = false;
    s.temperature = 1.0f;
    s.top_k = 0;
    s.top_p = 1.0f;
    chi_square_case(s, "unfiltered");
    ++cases;
    s.temperature = 0.7f;
    s.top_k = 12;
    s.top_p = 0.8f;
    chi_square_case(s, "top_k 12, top_p 0.8, T 0.7");
    ++cases;
  }
  // 4. One candidate left after filtering, and q(d) = 0.
  {
    constexpr uint32_t V = 20;
    Sampling s;
    s.greedy = false;
    s.top_k = 1;
    s.top_p = 0.95f;
    std::vector<float> p(3 * V, 0.0f), q(2 * V, 0.0f);
    for (uint32_t r = 0; r < 3; ++r) p[r * V + 5] = 3.0f;   // p one-hot on 5
    for (uint32_t r = 0; r < 2; ++r) q[r * V + 9] = 3.0f;   // q one-hot on 9
    std::mt19937_64 rng(1);
    for (int it = 0; it < 1000; ++it) {
      uint32_t d[2] = {server::sample_draft(q.data(), V, s, rng),
                       server::sample_draft(q.data() + V, V, s, rng)};
      CHECK_EQ(d[0], 9u);
      const server::AcceptResult r = server::accept_sampled(p.data(), q.data(), d, 2, V, V, s, rng);
      CHECK_EQ(r.accepted, 0u);        // p(9) = 0: always rejected
      CHECK_EQ(r.next_token, 5u);      // residual = p
    }
    // p == q, one-hot: always kept, bonus from p_2.
    for (uint32_t r = 0; r < 2; ++r) q[r * V + 9] = 0.0f, q[r * V + 5] = 3.0f;
    for (int it = 0; it < 1000; ++it) {
      uint32_t d[2] = {5, 5};
      const server::AcceptResult r = server::accept_sampled(p.data(), q.data(), d, 2, V, V, s, rng);
      CHECK_EQ(r.accepted, 2u);
      CHECK_EQ(r.next_token, 5u);
    }
    // A draft q never proposes: a logic error, not a division by zero.
    bool threw = false;
    try {
      uint32_t d[1] = {9};
      (void)server::accept_sampled(p.data(), q.data(), d, 1, V, V, s, rng);
    } catch (const std::logic_error&) {
      threw = true;
    }
    CHECK(threw);
    // top_p leaving one candidate (a dominant logit), unfiltered by top_k.
    s.top_k = 0;
    s.top_p = 0.5f;
    std::vector<float> p2 = random_rows(2, V, 5, 0.1f), q2 = random_rows(1, V, 6, 0.1f);
    p2[3] = 20.0f;
    p2[V + 4] = 20.0f;
    q2[3] = 20.0f;
    for (int it = 0; it < 1000; ++it) {
      uint32_t d[1] = {server::sample_draft(q2.data(), V, s, rng)};
      CHECK_EQ(d[0], 3u);
      const server::AcceptResult r =
          server::accept_sampled(p2.data(), q2.data(), d, 1, V, V, s, rng);
      CHECK_EQ(r.accepted, 1u);
      CHECK_EQ(r.next_token, 4u);
    }
    ++cases;
  }
  // 5. Seeded reproducibility of whole iterations (drafts, then
  // uniforms, then the correction/bonus), over varying k.
  {
    constexpr uint32_t V = 40;
    Sampling s;
    s.greedy = false;
    s.temperature = 0.9f;
    s.top_k = 20;
    s.top_p = 0.95f;
    const std::vector<float> p = random_rows(4, V, 77, 1.0f), q = random_rows(3, V, 78, 1.0f);
    const auto run = [&](uint64_t seed) {
      std::mt19937_64 rng(seed);
      std::vector<uint32_t> out;
      for (int it = 0; it < 2000; ++it) {
        const uint32_t k = 1 + it % 3;
        uint32_t d[3];
        for (uint32_t i = 0; i < k; ++i) d[i] = server::sample_draft(q.data() + i * V, V, s, rng);
        const server::AcceptResult r = server::accept_sampled(p.data(), q.data(), d, k, V, V, s, rng);
        for (uint32_t i = 0; i < r.accepted; ++i) out.push_back(d[i]);
        out.push_back(r.next_token);
      }
      return out;
    };
    const std::vector<uint32_t> a = run(4242), b = run(4242), c = run(4243);
    CHECK(a == b);
    CHECK(a != c);
    ++cases;
  }
  // 6. a point-mass proposal (prompt lookup), without and with the filter; the
  // one-hot edges; seeded reproducibility.
  {
    Sampling s;
    s.greedy = false;
    s.temperature = 1.0f;
    s.top_k = 0;
    s.top_p = 1.0f;
    point_mass_case(s, "unfiltered");
    s.temperature = 0.7f;
    s.top_k = 12;
    s.top_p = 0.8f;
    point_mass_case(s, "top_k 12, top_p 0.8, T 0.7");
    constexpr uint32_t V = 20;
    std::vector<float> p(3 * V, 0.0f);
    for (uint32_t r = 0; r < 3; ++r) p[r * V + 5] = 30.0f;   // p (numerically) one-hot on 5
    s.top_k = 1;
    std::mt19937_64 rng(3);
    for (int it = 0; it < 1000; ++it) {
      const uint32_t right[2] = {5, 5}, wrong[2] = {9, 5};
      server::AcceptResult r = server::accept_point_mass(p.data(), right, 2, V, V, s, rng);
      CHECK_EQ(r.accepted, 2u);
      CHECK_EQ(r.next_token, 5u);
      r = server::accept_point_mass(p.data(), wrong, 2, V, V, s, rng);
      CHECK_EQ(r.accepted, 0u);
      CHECK_EQ(r.next_token, 5u);
    }
    // k = 0 is a plain sampled step.
    const server::AcceptResult r0 = server::accept_point_mass(p.data(), nullptr, 0, V, V, s, rng);
    CHECK_EQ(r0.accepted, 0u);
    CHECK_EQ(r0.next_token, 5u);
    const std::vector<float> q = random_rows(4, 40, 79, 1.0f);
    s.top_k = 20;
    s.top_p = 0.95f;
    const auto run = [&](uint64_t seed) {
      std::mt19937_64 g(seed);
      std::vector<uint32_t> out;
      for (int it = 0; it < 2000; ++it) {
        const uint32_t k = 1 + it % 3, d[3] = {uint32_t(it % 40), 7, 11};
        const server::AcceptResult r = server::accept_point_mass(q.data(), d, k, 40, 40, s, g);
        for (uint32_t i = 0; i < r.accepted; ++i) out.push_back(d[i]);
        out.push_back(r.next_token);
      }
      return out;
    };
    CHECK(run(5) == run(5));
    CHECK(run(5) != run(6));
    ++cases;
  }
  // Case 8: the repetition penalty (HF's rule): a seen id's positive logit is divided, a negative one multiplied; an id
  // listed twice is penalised once; 1.0 changes nothing; the penalty reaches filter_probs (seen ids and the tail) and
  // the acceptance rows (row i: the pending id and drafts 1..i).
  {
    std::vector<float> row = {2.0f, -2.0f, 0.5f, 3.0f};
    server::apply_repetition_penalty(row.data(), 4, {0, 1, 1, 9}, 2.0f);
    CHECK(row == (std::vector<float>{1.0f, -4.0f, 0.5f, 3.0f}));
    std::vector<float> same = row;
    server::apply_repetition_penalty(same.data(), 4, {0, 1, 2, 3}, 1.0f);
    CHECK(same == row);

    Sampling s;
    s.greedy = false;
    s.top_k = 1;
    s.temperature = 1.0f;
    const std::vector<float> logits = {1.0f, 5.0f, 4.0f};
    CHECK_EQ(server::filter_probs(logits.data(), 3, s).ids[0], 1u);   // no penalty: the leader
    s.repetition_penalty = 2.0f;
    CHECK_EQ(server::filter_probs(logits.data(), 3, s).ids[0], 1u);   // a penalty, nothing seen: the leader
    server::SeenIds seen;
    seen.add(1);
    s.penalise(seen);
    CHECK_EQ(server::filter_probs(logits.data(), 3, s).ids[0], 2u);   // 5 / 2 < 4
    server::Sampling t = s;
    t.seen = nullptr;
    const uint32_t tail[] = {1};
    CHECK_EQ(server::filter_probs(logits.data(), 3, t, tail).ids[0], 2u);   // the same through the tail
    s.repetition_penalty = 1.0f;
    CHECK_EQ(server::filter_probs(logits.data(), 3, s, tail).ids[0], 1u);   // penalty 1.0 ignores both
    // penalise(): a greedy request becomes top-k 1 on the host; a sampled one keeps its fields.
    Sampling g;
    server::SeenIds none;
    g.penalise(none);
    CHECK(!g.greedy && g.top_k == 1u && g.seen == &none);
    Sampling h;
    h.greedy = false;
    h.top_k = 40;
    h.penalise(none);
    CHECK(h.top_k == 40u);

    // Acceptance rows: row 0 follows x = 1, row 1 follows x = 1, d_1 = 2, row 2 (the bonus) the same plus d_2 = 0.
    // top-k 1, penalty 2 over logits (id 0..2) rows: leader 1 (5) vs 2 (4) -> 2 after x = 1; row 1: ids 1 and 2 seen,
    // leader 0 (6 vs 5 / 2, 4 / 2).
    const std::vector<float> rows = {1.0f, 5.0f, 4.0f,    //
                                     6.0f, 5.0f, 4.0f,    //
                                     1.0f, 5.0f, 4.0f};
    Sampling a;
    a.greedy = false;
    a.top_k = 1;
    a.repetition_penalty = 2.0f;
    const uint32_t history[] = {1, 2, 0};
    const uint32_t drafts[] = {2, 0};
    std::mt19937_64 rng(1);
    server::AcceptResult r = server::accept_point_mass(rows.data(), drafts, 2, 3, 3, a, rng, history);
    CHECK_EQ(r.accepted, 2u);   // d_1 = 2 is row 0's penalised leader, d_2 = 0 row 1's
    CHECK_EQ(r.next_token, 1u);   // row 2 after x, d_1, d_2: ids 1, 2, 0 all penalised -> 2.5, 2, 0.5
    const uint32_t wrong[] = {1, 0};   // the unpenalised leader of row 0
    r = server::accept_point_mass(rows.data(), wrong, 2, 3, 3, a, rng, history);
    CHECK_EQ(r.accepted, 0u);
    CHECK_EQ(r.next_token, 2u);
    a.repetition_penalty = 1.0f;
    r = server::accept_point_mass(rows.data(), wrong, 2, 3, 3, a, rng, history);
    CHECK_EQ(r.accepted, 2u);   // penalty 1.0: the rows as given, the history unused
    ++cases;
  }
  // 8. The top-k: the k highest logits in descending order, equal logits by id - the one-pass form (small k) and the
  // partial sort (large k) against a full sort, on rows with many ties (logits on a coarse grid).
  {
    std::mt19937 g(5);
    std::uniform_int_distribution<int> grid(-40, 40);
    for (const uint32_t V : {248077u, 5000u, 64u}) {
      std::vector<float> row(V);
      for (float& x : row) x = 0.25f * float(grid(g));
      std::vector<uint32_t> ref(V);
      for (uint32_t i = 0; i < V; ++i) ref[i] = i;
      std::sort(ref.begin(), ref.end(),
                [&](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
      for (const uint32_t k : {1u, 20u, 50u, 64u, 3000u}) {
        Sampling s;
        s.greedy = false;
        s.top_k = k;
        s.top_p = 1.0f;
        const server::FilteredProbs f = server::filter_probs(row.data(), V, s);
        const uint32_t kk = std::min(k, V);
        CHECK_EQ(f.ids.size(), size_t(kk));
        for (uint32_t i = 0; i < kk; ++i) CHECK_EQ(f.ids[i], ref[i]);
      }
    }
    ++cases;
  }
  std::printf("spec_accept_test: %d/8 cases passed\n", cases);
  return cases == 8 ? 0 : 1;
}
