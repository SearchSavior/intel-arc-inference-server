#include "loader/qwen4exp_ple.h"

#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "common/bf16.h"
#include "loader/qwen4exp_ple_reader.h"   // kQ4PleCacheRows
#include "loader/quant.h"

// The host half of the PLE table (no Level Zero): the file, its checks, the host-memory rule, the
// directory. load_q4_ple, the pinning, is qwen4exp_ple_usm.cc (Level Zero) - split so the host tests link
// without a device library.
namespace loader {
namespace {

std::string with_slash(const std::string& d) { return d.empty() || d.back() == '/' ? d : d + "/"; }

std::vector<uint64_t> i64s(const SafetensorsSet& set, const std::string& dir, const std::string& name) {
  auto it = set.tensors().find(name);
  if (it == set.tensors().end())
    throw std::runtime_error("PLE file " + dir + ": no tensor '" + name + "' (tools/quantize/qwen4exp/ple_int8.py "
                             "writes it)");
  const TensorInfo t = it->second;   // a copy (loader.cc's -Wdangling-reference note)
  if (t.dtype != "I64" || t.shape.size() != 1)
    throw std::runtime_error("PLE file " + dir + ": '" + name + "' is " + t.dtype + " rank " +
                             std::to_string(t.shape.size()) + ", expected I64 rank 1");
  check_align(set.data(t), 8, name);
  const int64_t* v = reinterpret_cast<const int64_t*>(set.data(t));
  std::vector<uint64_t> out(t.shape[0]);
  for (size_t i = 0; i < out.size(); ++i) {
    if (v[i] < 0) throw std::runtime_error("PLE file " + dir + ": '" + name + "'[" + std::to_string(i) + "] < 0");
    out[i] = uint64_t(v[i]);
  }
  return out;
}

template <class A, class B>
std::string show(const A& v, const B& w) {
  std::string s = "[";
  for (size_t i = 0; i < v.size() && i < 4; ++i) s += (i ? ", " : "") + std::to_string(v[i]);
  s += v.size() > 4 ? ", ...] vs [" : "] vs [";
  for (size_t i = 0; i < w.size() && i < 4; ++i) s += (i ? ", " : "") + std::to_string(w[i]);
  return s + (w.size() > 4 ? ", ...]" : "]");
}

// The kept file's stamp starts with this word ("B70PLEK1").
constexpr uint64_t kKeptMagic = 0x314B454C50303742ull;

// The int8 table's files: the index and every head's q and scale files.
std::vector<FileId> ple_files(const Q4PleHost& h) {
  std::set<std::string> files = {h.dir + "model.safetensors.index.json"};
  for (uint32_t i = 0; i < h.heads(); ++i) files.insert({h.q_path(i), h.s_path(i)});
  std::vector<FileId> out;
  for (const std::string& f : files) out.push_back(file_id(f));
  return out;
}

// The sampled row check's record: the engine version, then each file's path, size, mtime (ns) and inode, a line each.
std::string checked_text(const Q4PleHost& h) {
  std::string t = std::string("b70 ") + B70_VERSION + "\n";
  for (const FileId& f : ple_files(h))
    t += f.path + " " + std::to_string(f.size) + " " + std::to_string(f.mtime_ns) + " " + std::to_string(f.inode) + "\n";
  return t;
}

// Heads, width, scale dtype, every range's bytes (the layout), then each int8 file's path hash, size, mtime and inode.
std::vector<uint64_t> kept_stamp(const Q4PleHost& h) {
  std::vector<uint64_t> st = {kKeptMagic, h.heads(), h.dim(), uint64_t(h.scale())};
  for (uint32_t i = 0; i < h.heads(); ++i) st.push_back(h.q_bytes(i));
  for (uint32_t i = 0; i < h.heads(); ++i) st.push_back(h.s_bytes(i));
  for (const FileId& f : ple_files(h)) st.insert(st.end(), {fnv1a(f.path), f.size, f.mtime_ns, f.inode});
  return st;
}

// The ranges in the pointer table's order: q[0..H), then s[0..H).
std::vector<size_t> kept_ranges(const Q4PleHost& h) {
  std::vector<size_t> r;
  for (uint32_t i = 0; i < h.heads(); ++i) r.push_back(h.q_bytes(i));
  for (uint32_t i = 0; i < h.heads(); ++i) r.push_back(h.s_bytes(i));
  return r;
}

std::string kept_family(const Q4PleHost& h) { return "b70-ple-" + hex64(fnv1a(h.dir)) + "-"; }
std::string kept_name(const Q4PleHost& h) { return kept_family(h) + std::to_string(h.bytes()); }

}  // namespace

std::unique_ptr<Q4PleKept> q4_ple_keep(const Q4PleHost& h, const std::string& dir, std::string* why) {
  return shm_keep(dir, kept_name(h), kept_family(h), kept_stamp(h), kept_ranges(h), why);
}

std::string q4_ple_checked_path(const Q4PleHost& h) {
  const char* xdg = std::getenv("XDG_CACHE_HOME");
  const char* home = std::getenv("HOME");
  const std::string cache = xdg && *xdg ? xdg : std::string(home ? home : "") + "/.cache";
  return cache + "/b70/ple-checked-" + hex64(fnv1a(h.dir));
}

bool q4_ple_checked(const Q4PleHost& h, size_t* rows) {
  std::ifstream f(q4_ple_checked_path(h));
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string got = ss.str(), want = checked_text(h);
  if (got.compare(0, want.size(), want) != 0 || got.compare(want.size(), 5, "rows ") != 0) return false;
  if (rows) *rows = std::strtoull(got.c_str() + want.size() + 5, nullptr, 10);
  return true;
}

void q4_ple_mark_checked(const Q4PleHost& h, size_t rows) {
  const std::string path = q4_ple_checked_path(h), dir = path.substr(0, path.rfind('/'));
  ::mkdir(dir.substr(0, dir.rfind('/')).c_str(), 0755);   // the cache directory, then its b70 folder
  ::mkdir(dir.c_str(), 0755);
  const std::string tmp = path + "." + std::to_string(::getpid());
  {
    std::ofstream f(tmp);
    f << checked_text(h) << "rows " << rows << "\n";
    if (!f) {
      ::unlink(tmp.c_str());
      return;   // no record: the next load checks again
    }
  }
  if (::rename(tmp.c_str(), path.c_str()) != 0) ::unlink(tmp.c_str());
}

size_t q4_ple_kept_bytes(const Q4PleHost& h, const std::string& dir) {
  return shm_kept_bytes(dir, kept_name(h), kept_stamp(h), kept_ranges(h));
}

Q4PleHost::Q4PleHost(const std::string& d) : dir(with_slash(d)) {
  set_ = std::make_unique<SafetensorsSet>(dir);
  const auto& ts = set_->tensors();
  for (uint32_t h = 0;; ++h) {
    const std::string qn = "ple.h" + std::to_string(h) + ".q", sn = "ple.h" + std::to_string(h) + ".s";
    const auto qi = ts.find(qn);
    if (qi == ts.end()) break;
    const auto si = ts.find(sn);
    if (si == ts.end()) throw std::runtime_error("PLE file " + dir + ": '" + qn + "' without '" + sn + "'");
    const TensorInfo q = qi->second;   // copies (loader.cc's -Wdangling-reference note)
    const TensorInfo s = si->second;
    if (q.dtype != "I8" || q.shape.size() != 2)
      throw std::runtime_error("PLE file " + dir + ": '" + qn + "' is " + q.dtype + " rank " +
                               std::to_string(q.shape.size()) + ", expected I8 [rows][dim]");
    if ((s.dtype != "F32" && s.dtype != "BF16") || s.shape.size() != 1 || s.shape[0] != q.shape[0])
      throw std::runtime_error("PLE file " + dir + ": '" + sn + "' is " + s.dtype + " of " +
                               std::to_string(s.shape.empty() ? 0 : s.shape[0]) + " rows, expected F32 or BF16 [" +
                               std::to_string(q.shape[0]) + "]");
    const Q4PleScale sc = s.dtype == "BF16" ? Q4PleScale::Bf16 : Q4PleScale::F32;
    if (h == 0) {
      scale_ = sc;
      dim_ = uint32_t(q.shape[1]);
    } else if (sc != scale_ || q.shape[1] != dim_) {
      throw std::runtime_error("PLE file " + dir + ": '" + qn + "' / '" + sn + "' (" + s.dtype + ", dim " +
                               std::to_string(q.shape[1]) + ") differ from head 0's (" + q4_ple_scale_name(scale_) +
                               ", dim " + std::to_string(dim_) + ") - one scale dtype and one width for every head");
    }
    check_align(set_->data(s), sc == Q4PleScale::Bf16 ? 2 : 4, sn);
    rows_.push_back(q.shape[0]);
    qt_.push_back(q);
    st_.push_back(s);
    q_.push_back(reinterpret_cast<const int8_t*>(set_->data(q)));
    s_.push_back(set_->data(s));
  }
  if (rows_.empty())
    throw std::runtime_error("PLE file " + dir + ": no 'ple.h0.q' - not ple_int8.py's per-head int8 table");
  const std::vector<uint64_t> m = i64s(*set_, dir, "ple.layer_multipliers");
  if (m.size() != 3)
    throw std::runtime_error("PLE file " + dir + ": 'ple.layer_multipliers' has " + std::to_string(m.size()) +
                             " entries, expected 3 (bigram + trigram)");
  for (int i = 0; i < 3; ++i) multipliers[i] = m[i];
  sizes = i64s(*set_, dir, "ple.ngram_heads_vocab_sizes");
  offsets = i64s(*set_, dir, "ple.ngram_heads_offsets");
}

size_t Q4PleHost::bytes() const {
  size_t b = 0;
  for (uint32_t h = 0; h < heads(); ++h) b += q_bytes(h) + s_bytes(h);
  return b;
}

size_t Q4PleHost::scale_bytes() const {
  size_t b = 0;
  for (uint32_t h = 0; h < heads(); ++h) b += s_bytes(h);
  return b;
}

void Q4PleHost::read(uint32_t h, void* q_dst, void* s_dst, unsigned readers) const {
  if (q_dst) set_->read_into(qt_.at(h), q_dst, readers);
  set_->read_into(st_.at(h), s_dst, readers);
}

void Q4PleHost::read_row(uint32_t h, uint64_t r, int8_t* q_dst, void* s_dst) const {
  const size_t sb = q4_ple_scale_bytes(scale_);
  set_->read_bytes(qt_.at(h), r * dim_, dim_, q_dst);
  set_->read_bytes(st_.at(h), r * sb, sb, s_dst);
}

void Q4PleHost::dequant_row(uint32_t h, uint64_t r, uint16_t* out) const {
  const int8_t* q = q_.at(h) + r * dim_;
  float s;
  if (scale_ == Q4PleScale::Bf16)
    s = common::bf16_to_f32(reinterpret_cast<const uint16_t*>(s_.at(h))[r]);
  else
    s = reinterpret_cast<const float*>(s_.at(h))[r];
  for (uint32_t i = 0; i < dim_; ++i) out[i] = common::f32_to_bf16(float(q[i]) * s);
}

void check_q4_ple(const model::Qwen4ExpDesc& d, const Q4PleHost& h) {
  const std::string where = "PLE file " + h.dir + ": ";
  if (h.heads() != d.ple_heads)
    throw std::runtime_error(where + std::to_string(h.heads()) + " heads (ple.h0..), " + d.name + " has " +
                             std::to_string(d.ple_heads) + " (ngram_size - 1) x heads_per_ngram");
  if (h.dim() != d.ple_dim)
    throw std::runtime_error(where + "'ple.h0.q' rows are " + std::to_string(h.dim()) + " wide, " + d.name + "'s are " +
                             std::to_string(d.ple_dim) + " (ple_embed_dim / heads)");
  const std::array<uint64_t, 3> m = q4_ple_multipliers(d.vocab, d.ngram, 0, d.ple_seed);
  if (h.multipliers != m)
    throw std::runtime_error(where + "'ple.layer_multipliers' differs from the formula (vocab " +
                             std::to_string(d.vocab) + ", seed " + std::to_string(d.ple_seed) + "): " +
                             show(h.multipliers, m));
  const std::vector<uint64_t> sizes = q4_ple_primes(d.ple_base, d.ple_heads, 0), offs = q4_ple_offsets(sizes);
  if (h.sizes != sizes)
    throw std::runtime_error(where + "'ple.ngram_heads_vocab_sizes' differs from the primes after " +
                             std::to_string(d.ple_base) + " (ngram_vocab_size_base): " + show(h.sizes, sizes) +
                             " - a file made for another checkpoint?");
  if (h.offsets != offs)
    throw std::runtime_error(where + "'ple.ngram_heads_offsets' differs from the sizes' running sum: " +
                             show(h.offsets, offs));
  for (uint32_t i = 0; i < h.heads(); ++i)
    if (h.rows(i) != sizes[i])
      throw std::runtime_error(where + "'ple.h" + std::to_string(i) + ".q' has " + std::to_string(h.rows(i)) +
                               " rows, head " + std::to_string(i) + "'s vocabulary is " + std::to_string(sizes[i]));
}

void check_q4_ple_host_fit(size_t table_bytes, size_t mem_available) {
  if (mem_available == 0) return;
  if (table_bytes + kQ4PleHostMargin > mem_available)
    throw std::runtime_error("the PLE table is " + std::to_string(table_bytes) + " B (" +
                             std::to_string(table_bytes / 1000000000.0).substr(0, 6) + " GB) of pinned host memory, "
                             "but MemAvailable is " + std::to_string(mem_available) + " B (" +
                             std::to_string(mem_available / 1000000000.0).substr(0, 6) +
                             " GB) and the rule keeps a 16 GiB margin (the measured pinned cap) - free host memory first");
}

size_t q4_ple_pinned_bytes(const Q4PleHost& h, bool ssd) {
  return ssd ? h.scale_bytes() + kQ4PleCacheRows * h.dim() : h.bytes();
}

bool q4_host_fits(size_t pinned_bytes, size_t mem_available) {
  return mem_available == 0 || pinned_bytes + kQ4PleHostMargin <= mem_available;
}

void check_q4_host_fit(size_t ple_bytes, size_t mirror_bytes, size_t prefix_bytes, size_t mem_available) {
  const size_t sum = ple_bytes + mirror_bytes + prefix_bytes;
  if (q4_host_fits(sum, mem_available)) return;
  const auto gb = [](size_t b) { return std::to_string(b) + " B (" + std::to_string(b / 1000000000.0).substr(0, 6) + " GB)"; };
  throw std::runtime_error("pinned host memory does not fit: the PLE table " + gb(ple_bytes) +
                           " + the experts that do not fit the cards " + gb(mirror_bytes) + " + the prefix cache " +
                           gb(prefix_bytes) + " = " + gb(sum) + ", but MemAvailable is " + gb(mem_available) +
                           " and a 16 GiB margin is kept - free host memory first (other jobs), or ask for a smaller "
                           "--prefix-cache-gb or a shorter --max-len (a shorter context leaves more VRAM for experts)");
}

size_t q4_mem_available() {
  std::ifstream f("/proc/meminfo");
  std::string key;
  size_t kb = 0;
  std::string unit;
  while (f >> key >> kb >> unit)
    if (key == "MemAvailable:") return kb * 1024;
  return 0;
}

std::string q4_ple_dir(const std::string& snapshot_dir) {
  std::string s = snapshot_dir;
  while (!s.empty() && s.back() == '/') s.pop_back();
  struct stat st {};
  const std::string inside = s + "/ple-int8/";   // shipped in the model repo
  if (::stat((inside + "model.safetensors.index.json").c_str(), &st) == 0) return inside;
  const std::string dir = s + "-ple-int8/";
  if (::stat((dir + "model.safetensors.index.json").c_str(), &st) != 0)
    throw std::runtime_error("no PLE int8 table at " + inside + " or " + dir + ": the engine reads the n-gram "
                             "table as int8 rows - it ships as ple-int8/ in "
                             "urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ (download that folder too), or make it "
                             "from a checkpoint's bf16 table with: python3 tools/quantize/qwen4exp/ple_int8.py " +
                             snapshot_dir + " " + dir);
  return dir;
}

}  // namespace loader
