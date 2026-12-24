#pragma once

// The Muse Glimmer 1.5 chat format (meta-models/Muse-Glimmer-1.5-30B*): native C++ renderer matching the checkpoint's
// harmony-like chat_template.jinja without loading or executing Minja. Tool-call IDs are indexed once in O(M) instead
// of scanning all messages per tool turn (O(M^2) in Jinja), and caller text escaping runs in a single linear scan.
//
//   reasoning_effort   low (8) | medium (32) | high (256) | xhigh (512, default), written into the system turn as
//                      "Reasoning strength: <n>." unless the system instructions already name "reasoning strength:".
//                      chat_template_kwargs.reasoning_effort wins over the top-level reasoning_effort field.
//   enable_thinking    chat_template_kwargs.enable_thinking (else the request's enable_thinking, default true): true
//                      ends the prompt in "<|start|>assistant" so the model opens its own recipient (" to=self"
//                      reasoning, " to=commentary", " to=NAME", " to=user"); false appends " to=user<|message|>" so
//                      the reply opens directly in user content.
//   images             an image part ({"type": "image"|"input_image"|"image_url", ...}) writes one "<|patch|>" pad
//                      expanded to the image's tokens after tokenization (server/images.h); image_url URLs are
//                      collected in prompt order into `images`.

#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace server {

struct MuseControls {
  std::string effort = "xhigh";
  bool enable_thinking = true;
  std::string cutoff_date = "2026-02-28";
  std::optional<std::string> current_date;   // YYYY-MM-DD (local date when absent; nullopt omits the line)
  std::string deferred_render_mode = "tool_name_and_description";
  nlohmann::ordered_json response_format;    // optional {"type":"json_schema","json_schema":{"schema":{...}}}
};

// Resolve and validate Muse controls from chat_template_kwargs (object or null), top-level reasoning_effort (null:
// absent), and enable_thinking. Throws std::invalid_argument naming the offending field.
MuseControls muse_controls(const nlohmann::json& kwargs, const nlohmann::json& reasoning_effort,
                           bool enable_thinking = true);

// Render `messages` and `tools` (preserving request key order) into Muse's harmony-like prompt string ending with the
// generation prompt ("<|start|>assistant", plus " to=user<|message|>" when enable_thinking is false). Throws
// std::invalid_argument on invalid inputs (unsupported reasoning_effort, non-object tool arguments, tool message with
// neither name nor matching tool_call_id). `images` collects image_url URLs in the order their <|patch|> pads appear.
std::string muse_prompt(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                        const MuseControls& controls, std::vector<std::string>* images = nullptr);

}  // namespace server
