#include "runtime/qwen4exp/qwen4exp_ple_stage.h"

#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>

#include "loader/qwen4exp_ple_hash.h"

namespace runtime::qwen4exp {

Q4PleStage::Q4PleStage(l0::Context& ctx, loader::Q4PleReader& rd, const model::Qwen4ExpDesc& d, uint32_t rows)
    : mem_(ctx, l0::MemKind::Host, size_t(rows) * row_bytes(d)),
      rd_(rd),
      rows_(rows),
      eos_(d.ple_eos),
      dim_(d.ple_dim),
      mult_(loader::q4_ple_multipliers(d.vocab, d.ngram, 0, d.ple_seed)),
      sizes_(loader::q4_ple_primes(d.ple_base, d.ple_heads, 0)),
      offsets_(loader::q4_ple_offsets(sizes_)),
      ahead_(rows),
      last_(size_t(rows) * kHeads, 0) {
  if (d.ple_heads != kHeads || rd.heads() != kHeads || rd.dim() != dim_)
    throw std::invalid_argument("runtime::qwen4exp::Q4PleStage: the n-gram table is not 16 heads of the descriptor's " +
                                std::to_string(dim_));
  std::memset(mem_.ptr(), 0, mem_.size());
}

Q4PleStage::~Q4PleStage() {
  try {
    finish();
    drain();
  } catch (...) {
  }
}

template <class At>
std::array<uint64_t, Q4PleStage::kHeads> Q4PleStage::ids_at(uint32_t p, uint32_t t0, At at) const {
  const uint32_t t1 = p >= 1 ? at(p - 1) : eos_;
  const uint32_t t2 = t1 != eos_ && p >= 2 ? at(p - 2) : eos_;
  return loader::q4_ple_ids(t0, t1, t2, mult_, sizes_, offsets_);
}

void Q4PleStage::drain() {
  for (Ahead& a : ahead_)
    if (a.live) {
      a.live = false;
      rd_.collect(a.ticket);
    }
}

void Q4PleStage::ahead(uint32_t pos, const uint32_t* toks, uint32_t m) {
  if (m >= rows_) return;
  Ahead& a = ahead_[m];
  if (a.live) {   // an earlier read into the same row: it finishes before the row is read again
    a.live = false;
    rd_.collect(a.ticket);
  }
  a.ids = ids_at(pos + m, toks[m], [&](uint32_t q) { return q >= pos ? toks[q - pos] : ring_[q % kRing]; });
  a.ticket = rd_.issue(a.ids.data(), 1, static_cast<uint8_t*>(mem_.ptr()) + size_t(m) * kHeads * dim_);
  a.live = true;
}

void Q4PleStage::begin(uint32_t pos, const uint32_t* toks, uint32_t n) {
  if (n > rows_)
    throw std::out_of_range("runtime::qwen4exp::Q4PleStage: a list of " + std::to_string(n) + " rows over " +
                            std::to_string(rows_) + " staging rows");
  std::vector<uint64_t> miss;
  miss_rows_.clear();
  wait_.clear();
  for (uint32_t m = 0; m < n; ++m) {
    const std::array<uint64_t, kHeads> ids =
        ids_at(pos + m, toks[m], [&](uint32_t q) { return q >= pos ? toks[q - pos] : ring_[q % kRing]; });
    std::memcpy(&last_[size_t(m) * kHeads], ids.data(), sizeof(ids));
    Ahead& a = ahead_[m];
    if (a.live) {
      a.live = false;
      if (a.ids == ids) {   // read ahead for this very row: finish() waits for it
        wait_.push_back(a.ticket);
        continue;
      }
      rd_.collect(a.ticket);   // another row's read into this one: done before the row is read again
    }
    miss.insert(miss.end(), ids.begin(), ids.end());
    miss_rows_.push_back(m);
  }
  drain();   // rows past n read ahead for another list: none may still write while this one reads its rows
  miss_ticket_ = 0;
  if (!miss.empty()) {   // the rows not read ahead: one ticket, each row's 16 into its place
    bool contiguous = true;
    for (size_t i = 0; i < miss_rows_.size(); ++i) contiguous = contiguous && miss_rows_[i] == miss_rows_[0] + i;
    if (contiguous) {
      miss_ticket_ = rd_.issue(miss.data(), miss_rows_.size(),
                               static_cast<uint8_t*>(mem_.ptr()) + size_t(miss_rows_[0]) * kHeads * dim_);
      miss_rows_.clear();
    } else {
      tmp_.resize(miss_rows_.size() * kHeads * dim_);
      miss_ticket_ = rd_.issue(miss.data(), miss_rows_.size(), tmp_.data());
    }
  }
  for (uint32_t m = 0; m < n; ++m) ring_[(pos + m) % kRing] = toks[m];
}

void Q4PleStage::finish() {
  std::exception_ptr err;
  for (uint64_t t : wait_) try {
      rd_.collect(t);
    } catch (...) {
      if (!err) err = std::current_exception();
    }
  wait_.clear();
  if (miss_ticket_) {
    const uint64_t t = miss_ticket_;
    miss_ticket_ = 0;
    try {
      rd_.collect(t);
    } catch (...) {
      if (!err) err = std::current_exception();
    }
    uint8_t* base = static_cast<uint8_t*>(mem_.ptr());
    for (size_t i = 0; i < miss_rows_.size(); ++i)
      std::memcpy(base + size_t(miss_rows_[i]) * kHeads * dim_, tmp_.data() + i * kHeads * dim_, kHeads * dim_);
  }
  if (err) std::rethrow_exception(err);
}

uint64_t Q4PleStage::chunk(uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t C, uint8_t* dst) {
  std::vector<uint64_t> all(size_t(C) * kHeads);
  const auto at = [&](uint32_t q) { return q >= base ? ids[q - base] : ring_[q % kRing]; };
  for (uint32_t m = 0; m < C; ++m) {
    const std::array<uint64_t, kHeads> r = ids_at(pos + m, ids[pos - base + m], at);
    std::memcpy(&all[size_t(m) * kHeads], r.data(), sizeof(r));
  }
  return rd_.issue(all.data(), C, dst);
}

void Q4PleStage::note(uint32_t base, const uint32_t* ids, uint32_t n) {
  for (uint32_t i = n > kRing ? n - kRing : 0; i < n; ++i) ring_[(base + i) % kRing] = ids[i];
}

void Q4PleStage::set_ring(const uint32_t* ring) { std::memcpy(ring_.data(), ring, sizeof(ring_)); }

}  // namespace runtime::qwen4exp
