// Muse Glimmer 1.5 chat path over a mock engine (no device, no checkpoint), using the vendored chat_template.jinja
// (tests/tokenizer/muse15):
//   - thinking on (default xhigh, and explicit reasoning_effort low): prompt ends "<|start|>assistant"; to=self comes
//     back as reasoning_content, to=user as content;
//   - thinking off (chat_template_kwargs.enable_thinking false): prompt ends " to=user<|message|>", reply goes
//     directly to content with no reasoning;
//   - commentary + parallel <atem:function_calls> tool calls (typed by tool schema), both non-streaming and 1-char
//     streaming, with no <|...|> marker ever reaching the client;
//   - cut call dropped on finish; invalid reasoning_effort rejected with 400.
//   muse_server_test <tests/tokenizer/muse15>
#include <cstdio>
#include <string>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/mock.h"
#include "server/openai.h"
#include "server/server.h"
#include "server/toolcall_muse.h"
#include "tokenizer/chat_template.h"

namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

const std::string kAnswerStart = " to=user<|message|>";

struct RealTemplate : server::TemplateIface {
  explicit RealTemplate(const std::string& dir) : t(dir) {}
  std::string render(const ojson& m, const ojson& tools, bool think) override { return t.render(m, tools, think); }
  std::string render_with_kwargs(const ojson& m, const ojson& tools, bool think, const json& kwargs) override {
    return t.render(m, tools, think, kwargs);
  }
  chat::Template t;
};

struct Fixture {
  explicit Fixture(const std::string& dir) : tmpl(dir), server({tok, tmpl, engine}, options()) { CHECK(server.start()); }
  ~Fixture() { server.stop(); }
  static server::Options options() {
    server::Options o;
    o.host = "127.0.0.1";
    o.port = 0;
    o.served_model = "muse15";
    o.eos_ids = {248046};   // mock end id (model's are 200001 <|end_of_text|> and 200008 <|eot|>)
    o.chat_format = server::ChatFormat::for_model_type("muse_glimmer");
    return o;
  }
  httplib::Client client() { return httplib::Client("127.0.0.1", server.bound_port()); }
  void script(const std::string& text) {
    engine.script = tok.raw(text, 1);
    engine.script.push_back(248046);
  }

  MockTok tok;
  RealTemplate tmpl;
  MockEngine engine;
  server::Server server;
};

const json kTools = json::parse(R"([
  {"type":"function","function":{"name":"grep","parameters":{"type":"object",
    "properties":{"pattern":{"type":"string"},"limit":{"type":"integer"}},"required":["pattern"]}}},
  {"type":"function","function":{"name":"read","parameters":{"type":"object",
    "properties":{"path":{"type":"string"}},"required":["path"]}}}
])");

const ojson kMessages = ojson::parse(R"([{"role":"user","content":"Find foo in main.cc."}])");

struct Reply {
  std::string finish, reasoning, content;
  json calls = json::array();
  uint32_t reasoning_tokens = 0;
};

Reply post(Fixture& f, const json& b) {
  auto client = f.client();
  Reply r;
  if (!b.value("stream", false)) {
    const auto response = client.Post("/v1/chat/completions", b.dump(), "application/json");
    CHECK(response);
    CHECK_EQ(response->status, 200);
    CHECK(response->body.find("<|") == std::string::npos);
    const json j = json::parse(response->body);
    const json& c = j.at("choices").at(0);
    const json& m = c.at("message");
    r.finish = c.at("finish_reason");
    if (m.contains("reasoning_content") && m.at("reasoning_content").is_string()) r.reasoning = m.at("reasoning_content");
    if (m.at("content").is_string()) r.content = m.at("content");
    if (m.contains("tool_calls")) r.calls = m.at("tool_calls");
    r.reasoning_tokens = j.at("usage").at("completion_tokens_details").at("reasoning_tokens");
    return r;
  }
  std::string sse;
  const auto response = client.Post("/v1/chat/completions", httplib::Headers(), b.dump(), "application/json",
                                    [&sse](const char* d, size_t n) {
                                      sse.append(d, n);
                                      return true;
                                    },
                                    nullptr);
  CHECK(response);
  CHECK_EQ(response->status, 200);
  CHECK(sse.find("<|") == std::string::npos);
  for (size_t at = 0, end; (end = sse.find("\n\n", at)) != std::string::npos; at = end + 2) {
    const std::string frame = sse.substr(at, end - at);
    if (frame == "data: [DONE]") continue;
    const json j = json::parse(frame.substr(6));
    if (j.contains("usage") && j.at("usage").is_object())
      r.reasoning_tokens = j.at("usage").at("completion_tokens_details").at("reasoning_tokens");
    if (j.at("choices").empty()) continue;
    const json& c = j.at("choices").at(0);
    const json& d = c.at("delta");
    if (d.contains("reasoning_content") && d.at("reasoning_content").is_string())
      r.reasoning += d.at("reasoning_content").get<std::string>();
    if (d.contains("content") && d.at("content").is_string()) r.content += d.at("content").get<std::string>();
    if (d.contains("tool_calls")) r.calls.push_back(d.at("tool_calls").at(0));
    if (!c.at("finish_reason").is_null()) r.finish = c.at("finish_reason");
  }
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: muse_server_test <tests/tokenizer/muse15>\n");
    return 2;
  }
  const auto fmt = server::ChatFormat::for_model_type("muse_glimmer");
  CHECK(fmt.kind == server::ChatFormat::Kind::Muse && fmt.template_kwargs() && !fmt.string_content());

  // Direct parser unit checks: cut call dropped; malformed call falls back to content.
  {
    const auto cut = server::parse_output_muse(
        " to=grep<|message|><atem:function_calls>\n<atem:invoke name=\"grep\">\n<atem:parameter name=\"pattern\">foo",
        kTools);
    CHECK(cut.tool_calls.empty());
    const auto bad = server::parse_output_muse(" to=grep<|message|>not an atem block<|eot|>", kTools);
    CHECK(bad.tool_calls.empty());
    CHECK_EQ(bad.content, std::string("not an atem block"));
  }

  Fixture f(argv[1]);

  // 1. Thinking on (reasoning_effort: low): to=self -> reasoning_content, to=user -> content (body & 1-char stream).
  for (bool stream : {false, true}) {
    f.script(" to=self<|message|>Think first.<|eom|><|start|>assistant to=user<|message|>Found it.");
    const Reply r = post(f, {{"model", "muse15"},
                             {"messages", kMessages},
                             {"reasoning_effort", "low"},
                             {"temperature", 0.0},
                             {"stream", stream},
                             {"stream_options", {{"include_usage", true}}}});
    const std::string want = f.tmpl.t.render(kMessages, ojson(), true, {{"reasoning_effort", "low"}});
    CHECK(want.find("Reasoning strength: 8.") != std::string::npos);
    CHECK(want.ends_with("<|start|>assistant"));
    CHECK(f.engine.last_prompt == f.tok.encode(want));
    CHECK_EQ(r.finish, std::string("stop"));
    CHECK_EQ(r.reasoning, std::string("Think first."));
    CHECK_EQ(r.content, std::string("Found it."));
    CHECK(r.reasoning_tokens > 0);
  }

  // 2. Thinking off: prompt ends with " to=user<|message|>", reply goes directly to content.
  for (bool stream : {false, true}) {
    f.script("Direct answer.");
    const Reply r = post(f, {{"model", "muse15"},
                             {"messages", kMessages},
                             {"chat_template_kwargs", {{"enable_thinking", false}}},
                             {"temperature", 0.0},
                             {"stream", stream}});
    const std::string want = f.tmpl.t.render(kMessages, ojson(), false, {{"enable_thinking", false}}) + kAnswerStart;
    CHECK(f.engine.last_prompt == f.tok.encode(want));
    CHECK_EQ(r.finish, std::string("stop"));
    CHECK(r.reasoning.empty());
    CHECK_EQ(r.content, std::string("Direct answer."));
  }

  // 3. Reasoning + commentary + two parallel typed tool calls (body & 1-char stream).
  for (bool stream : {false, true}) {
    f.script(
        " to=self<|message|>Search and read.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking files.<|eom|>"
        "<|start|>assistant to=grep<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"grep\">\n"
        "<atem:parameter name=\"pattern\">foo</atem:parameter>\n"
        "<atem:parameter name=\"limit\">5</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=read<|message|><atem:function_calls>\n"
        "<atem:invoke name=\"read\">\n"
        "<atem:parameter name=\"path\">main.cc</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>");
    const Reply r = post(f, {{"model", "muse15"},
                             {"messages", kMessages},
                             {"tools", kTools},
                             {"temperature", 0.0},
                             {"stream", stream}});
    CHECK_EQ(r.finish, std::string("tool_calls"));
    CHECK_EQ(r.reasoning, std::string("Search and read."));
    CHECK_EQ(r.content, std::string("Checking files."));
    CHECK_EQ(r.calls.size(), size_t(2));
    CHECK_EQ(r.calls.at(0).at("function").at("name").get<std::string>(), std::string("grep"));
    const json a0 = json::parse(r.calls.at(0).at("function").at("arguments").get<std::string>());
    CHECK_EQ(a0.at("pattern").get<std::string>(), std::string("foo"));
    CHECK_EQ(a0.at("limit").get<int>(), 5);
    CHECK_EQ(r.calls.at(1).at("function").at("name").get<std::string>(), std::string("read"));
    const json a1 = json::parse(r.calls.at(1).at("function").at("arguments").get<std::string>());
    CHECK_EQ(a1.at("path").get<std::string>(), std::string("main.cc"));
  }

  // 4. Invalid reasoning_effort -> 400.
  {
    auto client = f.client();
    const json body = {{"model", "muse15"}, {"messages", kMessages}, {"reasoning_effort", "none"}};
    const auto response = client.Post("/v1/chat/completions", body.dump(), "application/json");
    CHECK(response);
    CHECK_EQ(response->status, 400);
  }

  // 5. Image pad expansion with Muse <|image_start|> / <|image_end|> wrap tokens.
  {
    const uint32_t kPad = 200092, kStart = 200080, kEnd = 200081;
    const std::vector<uint32_t> prompt = {10, 20, kPad, 30};
    const auto padded = server::expand_pads(prompt, {4}, kPad, {kStart, kEnd});
    const std::vector<uint32_t> want_ids = {10, 20, kStart, kPad, kPad, kPad, kPad, kEnd, 30};
    CHECK(padded == want_ids);

    server::VisionIface::Image im;
    im.grid_t = 1;
    im.grid_h = 4;
    im.grid_w = 4;
    im.digest.fill(0x5a);
    im.features = std::make_shared<const std::vector<uint16_t>>(4 * 8, uint16_t(0x3f80));
    const server::ImagePrompt ip = server::expand_inkling_images(prompt, {im}, kPad, 2, {kStart, kEnd});
    CHECK(ip.ids == want_ids);
    CHECK(ip.media && ip.media->pos.empty() && ip.media->shift == 0);
    CHECK_EQ(ip.media->rows.size(), size_t(1));
    CHECK_EQ(ip.media->rows[0].at, 3u);  // index 3 = first <|patch|> right after <|image_start|>
  }

  std::puts("muse_server_test OK");
  return 0;
}
