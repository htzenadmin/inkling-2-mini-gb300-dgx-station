#include "serve/openai.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>

namespace {

using ingine::serve::Json;
using ingine::serve::parse_request;
using ingine::text::ChatFormat;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void test_thinking(const ChatFormat& fmt) {
  const Json messages = Json::array({{{"role", "user"}, {"content", "Hi"}}});
  const auto parse = [&](Json options) {
    options["messages"] = messages;
    return parse_request(options, fmt, 4096);
  };

  check(parse(Json::object()).sampling.thinking_enabled, "thinking should be enabled by default");
  check(parse({{"reasoning_effort", "low"}}).sampling.thinking_enabled, "positive effort disabled thinking");

  const auto disabled = parse({{"enable_thinking", false}, {"reasoning_effort", "high"}});
  check(!disabled.sampling.thinking_enabled && disabled.prefill_ids == fmt.no_thinking_prefill(),
        "enable_thinking=false should append the content prefix and disable thinking");
  const std::string disabled_text = fmt.decode(disabled.prompt_ids);
  check(disabled_text.find("Thinking effort level: 0<|end_message|>") != std::string::npos &&
            disabled_text.find("Thinking effort level: 0.9") == std::string::npos,
        "enable_thinking=false should force Thinking effort level: 0");
  const auto disabled_default = parse({{"enable_thinking", false}});
  const std::string disabled_default_text = fmt.decode(disabled_default.prompt_ids);
  check(!disabled_default.sampling.thinking_enabled && disabled_default.prefill_ids == fmt.no_thinking_prefill() &&
            disabled_default_text.find("Thinking effort level: 0<|end_message|>") != std::string::npos &&
            disabled_default_text.find("Thinking effort level: 0.9") == std::string::npos,
        "enable_thinking=false without reasoning_effort should render Thinking effort level: 0");
  const auto nested = parse({{"enable_thinking", true}, {"chat_template_kwargs", {{"enable_thinking", false}}}});
  check(!nested.sampling.thinking_enabled && nested.prefill_ids == fmt.no_thinking_prefill(),
        "chat_template_kwargs.enable_thinking should override the top-level flag");

  for (const Json& effort : {Json(" NONE "), Json(0.0), Json("0.0")}) {
    const auto zero = parse({{"enable_thinking", true}, {"reasoning_effort", effort}});
    check(!zero.sampling.thinking_enabled && zero.prefill_ids.empty(),
          "zero effort should disable thinking without adding the content prefix");
  }
  check(parse({{"reasoning_effort", "low"}, {"chat_template_kwargs", {{"reasoning_effort", "none"}}}})
            .sampling.thinking_enabled,
        "top-level reasoning_effort should override chat_template_kwargs");
  check(!parse({{"chat_template_kwargs", {{"reasoning_effort", "none"}}}}).sampling.thinking_enabled,
        "nested zero effort should disable thinking");
  bool rejected = false;
  try {
    parse({{"reasoning_effort", "off"}});
  } catch (const ingine::text::ChatError& e) {
    rejected = e.param == "reasoning_effort";
  }
  check(rejected, "unsupported reasoning_effort values should retain the existing validation");
  bool rejected_disabled = false;
  try {
    parse({{"enable_thinking", false}, {"reasoning_effort", "off"}});
  } catch (const ingine::text::ChatError& e) {
    rejected_disabled = e.param == "reasoning_effort";
  }
  check(rejected_disabled, "enable_thinking=false should still reject invalid reasoning_effort values");
}

void test_stream_options(const ChatFormat& fmt) {
  const Json messages = Json::array({{{"role", "user"}, {"content", "Hi"}}});
  const auto parse = [&](Json options) {
    options["messages"] = messages;
    return parse_request(options, fmt, 4096);
  };

  const auto def = parse(Json::object());
  check(!def.include_usage && !def.continuous_usage_stats,
        "stream_options defaults should leave usage flags disabled");
  const auto inc_only = parse({{"stream_options", {{"include_usage", true}}}});
  check(inc_only.include_usage && !inc_only.continuous_usage_stats,
        "include_usage alone should leave continuous_usage_stats false");
  const auto both = parse({{"stream_options", {{"include_usage", true}, {"continuous_usage_stats", true}}}});
  check(both.include_usage && both.continuous_usage_stats,
        "continuous_usage_stats=true should be parsed from stream_options");
  const auto explicit_false =
      parse({{"stream_options", {{"include_usage", true}, {"continuous_usage_stats", false}}}});
  check(explicit_false.include_usage && !explicit_false.continuous_usage_stats,
        "continuous_usage_stats=false should disable continuous usage");
  const auto cu_only = parse({{"stream_options", {{"continuous_usage_stats", true}}}});
  check(!cu_only.include_usage && cu_only.continuous_usage_stats,
        "continuous_usage_stats should parse independently of include_usage");
}

}  // namespace

int main(int argc, char** argv) {
  const char* dir = argc > 1 ? argv[1] : std::getenv("INGINE_MODEL_DIR");
  if (!dir || !std::filesystem::is_regular_file(std::filesystem::path(dir) / "tokenizer.json")) {
    std::puts("skip: set INGINE_MODEL_DIR or pass a model directory");
    return 77;
  }
  try {
    const ChatFormat fmt = ChatFormat::load(dir);
    test_thinking(fmt);
    test_stream_options(fmt);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
