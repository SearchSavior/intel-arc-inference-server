#pragma once

// Muse Glimmer 1.5's reasoning, text and tool calls in the generated text.
//
// The prompt ends with "<|start|>assistant" (the template's generation prompt), so the output starts inside a message
// header. A reply is a list of messages, each "<|start|>assistant to=RECIPIENT<|message|>BODY" closed by <|eom|>
// (more follows) or <|eot|> (the turn's end, an EOS); the header after the prompt's "<|start|>assistant" is just
// " to=RECIPIENT". The template writes an assistant message back the same way:
//   to=self        reasoning_content
//   to=user        content (the turn's answer), to=commentary content before tool calls
//   to=NAME        a tool call, the body <atem:function_calls>\n<atem:invoke name="NAME">\n
//                  <atem:parameter name="KEY">VALUE</atem:parameter>\n...</atem:invoke>\n</atem:function_calls>
//                  - VALUE a string as written, any other type as its JSON (server::convert_value types it by the
//                  tool's schema)
// A request without tools: a to=NAME message is content, as written. The reasoning is a message of its own, closed
// before a call's message opens, so no call stands in open reasoning.
// A header without "to=" is content. A call body that does not parse is content, as written. A message cut by the
// end of generation: reasoning or content keeps its text, a call is dropped (never executed half-written). Text
// outside any message (drift) is content. Holds back only what may still be a marker. Pure host code.

#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "server/toolcall.h"

namespace server {

class MuseOutputStream : public OutputParser {
 public:
  explicit MuseOutputStream(nlohmann::json tools, bool in_content = false);
  std::vector<Delta> push(const std::string& piece) override;
  std::vector<Delta> finish(bool eos = true) override;

 private:
  enum class State { Between, Header, Body };
  enum class Kind { Reasoning, Content, Call };
  void run(std::vector<Delta>& out, bool final);
  Run read_run(const std::string& text, size_t at) const override;
  void emit(std::vector<Delta>& out, Delta::Kind kind, const std::string& text);
  void close_call(std::vector<Delta>& out);

  State state_ = State::Header;
  Kind kind_ = Kind::Content;
  nlohmann::json tools_;
  std::string buf_, header_, call_;
  uint32_t calls_ = 0;
  uint64_t seed_;
};

ParsedOutput parse_output_muse(const std::string& text, const nlohmann::json& tools, bool in_content = false);

}  // namespace server
