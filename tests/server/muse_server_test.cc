// Muse Glimmer 1.5 chat path over a mock engine (no device, no checkpoint), using the native C++ renderer
// (server/chat_muse.h, NoTemplate in Server) cross-checked byte-for-byte against the vendored chat_template.jinja
// (tests/tokenizer/muse15):
//   - thinking on (default xhigh, and explicit reasoning_effort low): prompt ends "<|start|>assistant"; to=self comes
//     back as reasoning_content, to=user as content;
//   - thinking off (chat_template_kwargs.enable_thinking false): prompt ends " to=user<|message|>", reply goes
//     directly to content with no reasoning;
//   - commentary + parallel <atem:function_calls> tool calls (typed by tool schema), both non-streaming and 1-char
//     streaming, with no <|...|> marker ever reaching the client;
//   - cut call dropped on finish; invalid reasoning_effort rejected with 400;
//   - byte-for-byte parity between server::muse_prompt and chat::Template across escaping, namespaces, deferred tools,
//     tool_call_id lookup without name, ATEM scalar/JSON args, consecutive assistant turns, timestamps, images, and
//     response_format.
//   muse_server_test <tests/tokenizer/muse15>
#include <cstdio>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/chat_muse.h"
#include "server/mock.h"
#include "server/openai.h"
#include "server/server.h"
#include "server/toolcall_muse.h"
#include "tokenizer/chat_template.h"

namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

const std::string kAnswerStart = " to=user<|message|>";

struct NoTemplate : server::TemplateIface {
  std::string render(const ojson&, const ojson&, bool) override {
    throw std::logic_error("Muse must render natively via server/chat_muse.h, not Minja");
  }
  std::string render_with_kwargs(const ojson&, const ojson&, bool, const json&) override {
    throw std::logic_error("Muse must render natively via server/chat_muse.h, not Minja");
  }
};

struct Fixture {
  Fixture() : server({tok, tmpl, engine}, options()) { CHECK(server.start()); }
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
  NoTemplate tmpl;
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
  CHECK(fmt.kind == server::ChatFormat::Kind::Muse && !fmt.template_kwargs() && !fmt.string_content());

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

  // A request without tools: a message to a tool is content, as written.
  {
    server::MuseOutputStream stream(json(nullptr));
    stream.set_parse_calls(false);
    const auto none = server::fold_output(
        stream, " to=grep<|message|><atem:function_calls>\n<atem:invoke name=\"grep\">\n"
                "<atem:parameter name=\"pattern\">foo</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>");
    CHECK(none.tool_calls.empty());
    CHECK(none.content.starts_with("<atem:function_calls>") && none.content.ends_with("</atem:function_calls>"));
  }

  // tool_choice: the call the server writes where the answer starts, read back by the output parser.
  {
    const std::string on = "<|start|>assistant", off = on + kAnswerStart;
    const std::string call =
        "<|start|>assistant to=grep<|message|><atem:function_calls>\n<atem:invoke name=\"grep\">\n";
    const std::string rest = "<atem:parameter name=\"pattern\">foo</atem:parameter>\n</atem:invoke>\n"
                             "</atem:function_calls><|eot|>";
    // thinking off: the open answer message is closed empty, then the call
    server::ToolOpener closed(fmt, off, "grep");
    CHECK(closed.due());
    const std::string closed_text = closed.take();
    CHECK_EQ(closed_text, "<|eom|>" + call);
    const auto a = server::parse_output_muse(closed_text + rest, kTools, /*in_content=*/true);
    CHECK_EQ(a.tool_calls.size(), size_t(1));
    CHECK_EQ(a.tool_calls[0].name, std::string("grep"));
    CHECK(a.content.empty());
    // thinking on: after the reasoning's <|eom|>
    server::ToolOpener after(fmt, on, "grep");
    CHECK(!after.due());
    for (const char* piece : {" to", "=self", "<|message|>", "Think.", "<|eom|>"}) after.push(piece);
    CHECK(after.due());
    CHECK_EQ(after.take(), call);
    const auto b = server::parse_output_muse(" to=self<|message|>Think.<|eom|>" + call + rest, kTools);
    CHECK_EQ(b.reasoning, std::string("Think."));
    CHECK_EQ(b.tool_calls.size(), size_t(1));
    // the model opened another message: its header is closed as an empty message first
    server::ToolOpener other(fmt, on, "grep");
    for (const char* piece : {" to", "=user"}) other.push(piece);
    CHECK(other.due());
    const std::string other_text = other.take();
    CHECK_EQ(other_text, "<|message|><|eom|>" + call);
    const auto c = server::parse_output_muse(" to=user" + other_text + rest, kTools);
    CHECK_EQ(c.tool_calls.size(), size_t(1));
    CHECK(c.content.empty());
    // required, no name: the header is left open for the model's recipient
    server::ToolOpener any(fmt, off, "");
    CHECK_EQ(any.take(), std::string("<|eom|><|start|>assistant to="));
    CHECK(server::tool_call_markers(fmt).empty());
    CHECK(!server::SystemEnd::opens(fmt, "<|begin_of_text|><|start|>system<|message|>"));
  }

  // Reference Jinja oracle (used only for byte-for-byte parity assertions; Server runs with NoTemplate).
  chat::Template ref(argv[1]);
  Fixture f;

  // 1. Thinking on (reasoning_effort: low): to=self -> reasoning_content, to=user -> content (body & 1-char stream).
  for (bool stream : {false, true}) {
    f.script(" to=self<|message|>Think first.<|eom|><|start|>assistant to=user<|message|>Found it.");
    const Reply r = post(f, {{"model", "muse15"},
                             {"messages", kMessages},
                             {"reasoning_effort", "low"},
                             {"temperature", 0.0},
                             {"stream", stream},
                             {"stream_options", {{"include_usage", true}}}});
    const std::string want = ref.render(kMessages, ojson(), true, {{"reasoning_effort", "low"}});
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
    const std::string want = ref.render(kMessages, ojson(), false, {{"enable_thinking", false}}) + kAnswerStart;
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

  // 6. Byte-for-byte parity between native server::muse_prompt and chat_template.jinja across rich edge cases.
  {
    auto check_parity = [&](const char* label, const ojson& msgs, const ojson& tools, const json& kwargs,
                            const json& top_effort = nullptr, bool think = true,
                            std::vector<std::string>* imgs = nullptr) {
      const server::MuseControls ctrl = server::muse_controls(kwargs, top_effort, think);
      const std::string got = server::muse_prompt(msgs, tools, ctrl, imgs);
      json jkw = kwargs.is_object() ? kwargs : json::object();
      if ((!jkw.contains("reasoning_effort") || jkw.at("reasoning_effort").is_null()) && !top_effort.is_null())
        jkw["reasoning_effort"] = top_effort;
      const std::string want = ref.render(msgs, tools, ctrl.enable_thinking, jkw) +
                               (ctrl.enable_thinking ? std::string() : kAnswerStart);
      if (got != want) {
        size_t at = 0;
        while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
        std::fprintf(stderr, "parity mismatch [%s] at byte %zu (got %zu vs want %zu):\n  got : %.120s\n  want: %.120s\n",
                     label, at, got.size(), want.size(), got.substr(at > 20 ? at - 20 : 0).c_str(),
                     want.substr(at > 20 ? at - 20 : 0).c_str());
        CHECK(false);
      }
    };

    // 6a. System effort rewrite, escaping (<|, <image>, <video>, XML attr chars), multi-turn tool calls without name,
    // duplicate tool_call_id (last wins), unmatched tool_call_id fallback, consecutive assistant turns, custom
    // recipient/end_turn, user timestamp, ATEM scalar/bool/null/float/array/object args, multimodal image+video.
    const ojson rich_msgs = ojson::parse(R"([
      {"role":"system","content":"Use Reasoning effort high, reasoning effort low, REASONING EFFORT xhigh, and literal <|eot|> <image> <video>."},
      {"role":"user","render_timestamp":true,"timestamp":"2026-12-20\n14:00","content":[
        {"type":"text","text":"Inspect <|start|> and <image>"},
        {"type":"image_url","image_url":{"url":"https://example.invalid/a.png"}},
        {"type":"video","video_url":{"url":"https://example.invalid/v.mp4"}}
      ]},
      {"role":"assistant","reasoning_content":"Plan <|eom|> step.","content":"Running tools now.","tool_calls":[
        {"id":"call_1","type":"function","function":{"name":"ns.run&\"<>'","arguments":{
          "flag_t":true,"flag_f":false,"empty":null,"n":42,"f":1e15,"f2":1.5,
          "arr":[1,"a<|b",{"k":2.0}],"obj":{"x":"  keep spaces  "},"s":"<image> & <video>"
        }}},
        {"id":"call_2","type":"function","function":{"name":"read","arguments":{"path":"src/a.cc"}}}
      ]},
      {"role":"tool","tool_call_id":"call_1","content":"ok 1"},
      {"role":"tool","tool_call_id":"call_2","content":"ok 2"},
      {"role":"tool","tool_call_id":"unknown_id","content":"fallback id"},
      {"role":"assistant","content":"","reasoning":"Only reasoning, no body"},
      {"role":"assistant","recipient":"commentary","content":"Intermediate update"},
      {"role":"assistant","recipient":"custom_dest","end_turn":true,"content":"Custom eot"},
      {"role":"assistant","content":"Final user reply."},
      {"role":"developer","content":"Mid-dialog developer note."}
    ])");
    const ojson rich_tools = ojson::parse(R"([
      {"type":"function","function":{"name":"empty_fn","description":"No params","parameters":{}}},
      {"type":"function","function":{"name":"keep_ap","description":"Has AP","parameters":{"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":true}}},
      {"type":"function","function":{"name":"def_fn","description":"Deferred loose","defer_loading":true,"parameters":{"type":"object"}}},
      {"type":"namespace","name":"zeta","description":"Zeta ns","defer_loading":true,"tools":[
        {"type":"function","function":{"name":"eager_op","description":"Eager","defer_loading":false,"parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}},
        {"type":"function","function":{"name":"lazy_op","description":"Lazy","parameters":{"type":"object"}}}
      ]},
      {"type":"namespace","name":"alpha","description":"Alpha ns","tools":[
        {"type":"function","function":{"name":"op1","description":"Op 1","parameters":{"type":"object","properties":{"p":{"type":"string"}}}}}
      ]}
    ])");
    std::vector<std::string> imgs;
    check_parity("rich_default", rich_msgs, rich_tools, json::object(), "medium", true, &imgs);
    CHECK_EQ(imgs.size(), size_t(1));
    CHECK_EQ(imgs[0], std::string("https://example.invalid/a.png"));
    check_parity("rich_tool_name_only", rich_msgs, rich_tools,
                 {{"deferred_render_mode", "tool_name_only"}, {"current_date", ""}, {"cutoff_date", "2026-01-01"}},
                 "high", false);
    check_parity("rich_null_date", rich_msgs, rich_tools, {{"current_date", nullptr}}, "xhigh", true);
    check_parity("rich_response_format", rich_msgs, rich_tools,
                 {{"current_date", "2026-12-20"},
                  {"response_format",
                   {{"type", "json_schema"},
                    {"json_schema", {{"schema", {{"type", "object"}, {"properties", {{"ok", {{"type", "boolean"}}}}}}}}}}}},
                 "xhigh", true);

    // 6b. Explicit "reasoning strength:" in system instructions suppresses default strength line.
    const ojson explicit_strength = ojson::parse(R"([
      {"role":"system","content":"Reasoning strength: 128."},
      {"role":"user","content":"Hi"}
    ])");
    check_parity("explicit_strength", explicit_strength, ojson(), json::object(), "low", true);

    // 6c. Tool message with neither name nor tool_call_id raises std::invalid_argument.
    bool threw = false;
    try {
      const ojson bad_tool = ojson::parse(R"([{"role":"tool","content":"orphan"}])");
      (void)server::muse_prompt(bad_tool, ojson(), server::muse_controls(json::object(), nullptr, true));
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }

  std::puts("muse_server_test OK");
  return 0;
}
