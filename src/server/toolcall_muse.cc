#include "server/toolcall_muse.h"

#include <algorithm>

namespace server {
namespace {

const std::string kStart = "<|start|>", kMessage = "<|message|>", kEom = "<|eom|>", kEot = "<|eot|>",
                  kEnd = "<|end_of_text|>";

// The first of the body's terminators in `s`: its position and length, or npos.
std::pair<size_t, size_t> find_end(const std::string& s) {
  size_t best = std::string::npos, len = 0;
  for (const std::string* t : {&kEom, &kEot, &kEnd, &kStart}) {
    const size_t p = s.find(*t);
    if (p < best) {
      best = p;
      len = *t == kStart ? 0 : t->size();   // a <|start|> without a close ends the body and opens the next header
    }
  }
  return {best, len};
}
size_t held(const std::string& s) {
  size_t h = 0;
  for (const std::string* t : {&kEom, &kEot, &kEnd, &kStart}) h = std::max(h, tag_prefix_suffix(s, *t));
  return h;
}

std::string trim(const std::string& s) {
  const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
  return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

// `body` as one <atem:invoke>'s call; false when it is not one.
bool parse_atem(const std::string& body, const nlohmann::json& tools, ToolCall& call) {
  const std::string b = trim(body), open = "<atem:invoke name=\"";
  if (!b.starts_with("<atem:function_calls>") || !b.ends_with("</atem:function_calls>")) return false;
  size_t p = b.find(open);
  if (p == std::string::npos) return false;
  p += open.size();
  const size_t q = b.find("\">", p);
  if (q == std::string::npos) return false;
  call.name = b.substr(p, q - p);
  if (call.name.empty() || call.name.find_first_of(" \t\r\n\"") != std::string::npos) return false;
  call.arguments = nlohmann::ordered_json::object();
  const std::string popen = "<atem:parameter name=\"", pclose = "</atem:parameter>";
  for (size_t at = q + 2;;) {
    const size_t k = b.find(popen, at);
    if (k == std::string::npos) break;
    const size_t ke = b.find("\">", k + popen.size());
    if (ke == std::string::npos) return false;
    const size_t ve = b.find(pclose, ke + 2);
    if (ve == std::string::npos) return false;
    const std::string key = b.substr(k + popen.size(), ke - k - popen.size());
    call.arguments[key] = convert_value(b.substr(ke + 2, ve - ke - 2), call.name, key, tools);
    at = ve + pclose.size();
  }
  return b.find("</atem:invoke>") != std::string::npos;
}

}  // namespace

MuseOutputStream::MuseOutputStream(nlohmann::json tools, bool in_content)
    : state_(in_content ? State::Body : State::Header),
      kind_(Kind::Content),
      tools_(std::move(tools)),
      seed_(new_call_seed()) {}

std::vector<Delta> MuseOutputStream::push(const std::string& piece) {
  buf_ += piece;
  std::vector<Delta> out;
  run(out, false);
  return out;
}

OutputParser::Run MuseOutputStream::read_run(const std::string&, size_t) const {
  Run run;
  run.kind = Run::Dead;
  return run;
}

std::vector<Delta> MuseOutputStream::finish(bool /*eos*/) {
  std::vector<Delta> out;
  run(out, true);
  return out;
}

void MuseOutputStream::emit(std::vector<Delta>& out, Delta::Kind kind, const std::string& text) {
  if (text.empty()) return;
  if (!out.empty() && out.back().kind == kind && kind != Delta::Call) {
    out.back().text += text;
    return;
  }
  Delta d;
  d.kind = kind;
  d.text = text;
  out.push_back(std::move(d));
}

void MuseOutputStream::close_call(std::vector<Delta>& out) {
  Delta d;
  d.kind = Delta::Call;
  if (parse_atem(call_, tools_, d.call)) {
    d.call.id = make_call_id(seed_, calls_);
    d.index = calls_++;
    out.push_back(std::move(d));
  } else {
    emit(out, Delta::Content, call_);
  }
  call_.clear();
}

void MuseOutputStream::run(std::vector<Delta>& out, bool final) {
  for (;;) {
    if (state_ == State::Between) {
      const size_t p = buf_.find(kStart);
      if (p == std::string::npos) {
        const size_t keep = final ? 0 : tag_prefix_suffix(buf_, kStart);
        const std::string drift = buf_.substr(0, buf_.size() - keep);
        if (!trim(drift).empty()) emit(out, Delta::Content, drift);
        buf_.erase(0, buf_.size() - keep);
        return;
      }
      if (!trim(buf_.substr(0, p)).empty()) emit(out, Delta::Content, buf_.substr(0, p));
      buf_.erase(0, p + kStart.size());
      header_.clear();
      state_ = State::Header;
      continue;
    }
    if (state_ == State::Header) {
      const size_t p = buf_.find(kMessage);
      if (p == std::string::npos) {
        if (final) {   // a header cut by the end: nothing of it is an answer
          buf_.clear();
          return;
        }
        const size_t keep = tag_prefix_suffix(buf_, kMessage);
        header_ += buf_.substr(0, buf_.size() - keep);
        buf_.erase(0, buf_.size() - keep);
        return;
      }
      header_ += buf_.substr(0, p);
      buf_.erase(0, p + kMessage.size());
      const size_t to = header_.find("to=");
      const std::string recipient = to == std::string::npos ? "user" : trim(header_.substr(to + 3));
      kind_ = recipient == "self" ? Kind::Reasoning
              : recipient == "user" || recipient == "commentary" || !parse_calls_ ? Kind::Content
                                                                                  : Kind::Call;
      state_ = State::Body;
      continue;
    }
    // Body
    const auto [p, len] = find_end(buf_);
    const size_t take = p != std::string::npos ? p : final ? buf_.size() : buf_.size() - held(buf_);
    const std::string text = buf_.substr(0, take);
    if (kind_ == Kind::Call)
      call_ += text;
    else
      emit(out, kind_ == Kind::Reasoning ? Delta::Reasoning : Delta::Content, text);
    buf_.erase(0, take);
    if (p == std::string::npos) {
      if (final && kind_ == Kind::Call) {
        // EOS (<|eot|>) stops generation before the parser sees the token; emit a complete call, drop a cut one.
        Delta d;
        d.kind = Delta::Call;
        if (parse_atem(call_, tools_, d.call)) {
          d.call.id = make_call_id(seed_, calls_);
          d.index = calls_++;
          out.push_back(std::move(d));
        }
        call_.clear();
      }
      return;
    }
    buf_.erase(0, len);
    if (kind_ == Kind::Call) close_call(out);
    state_ = State::Between;
  }
}

ParsedOutput parse_output_muse(const std::string& text, const nlohmann::json& tools, bool in_content) {
  MuseOutputStream stream(tools, in_content);
  ParsedOutput out;
  auto apply = [&](const std::vector<Delta>& ds) {
    for (const Delta& d : ds) {
      if (d.kind == Delta::Reasoning)
        out.reasoning += d.text;
      else if (d.kind == Delta::Content)
        out.content += d.text;
      else
        out.tool_calls.push_back(d.call);
    }
  };
  apply(stream.push(text));
  apply(stream.finish());
  return out;
}

}  // namespace server
