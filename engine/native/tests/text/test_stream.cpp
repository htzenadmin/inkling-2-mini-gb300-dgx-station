// StreamParser goldens: per-token Delta sequences, finished flags, finish(), Completion and merge_deltas.
#include "text/chat.h"
#include "text_test.h"

using namespace ingine::text;
using Json = nlohmann::ordered_json;

namespace {

Json to_json(const Delta& d) {
  Json j = Json::object();
  j["reasoning_content"] = d.reasoning_content;
  j["content"] = d.content;
  if (d.tool_call) {
    Json tc = Json::object();
    tc["index"] = d.tool_call->index;
    tc["id"] = d.tool_call->id ? Json(*d.tool_call->id) : Json(nullptr);
    tc["name"] = d.tool_call->name ? Json(*d.tool_call->name) : Json(nullptr);
    tc["arguments"] = d.tool_call->arguments;
    j["tool_call"] = std::move(tc);
  } else {
    j["tool_call"] = nullptr;
  }
  return j;
}

Json to_json(const std::vector<Delta>& ds) {
  Json j = Json::array();
  for (const Delta& d : ds) j.push_back(to_json(d));
  return j;
}

}  // namespace

int main() {
  const auto dir = test::model_dir();
  if (dir.empty()) return test::kSkip;
  const Json golden = test::load_golden("stream.json");
  const ChatFormat fmt = ChatFormat::load(dir);
  test::Checker c;
  for (const Json& cs : golden) {
    const std::string note = cs["note"].get<std::string>();
    std::vector<std::string> stop;
    if (cs["stop"].is_array()) stop = cs["stop"].get<std::vector<std::string>>();
    int counter = 0;
    const auto prefill = cs["prefill"].get<std::vector<int32_t>>();
    StreamParser p = fmt.parser(prefill, stop, [&counter] { return "call_" + std::to_string(counter++); });
    std::vector<Delta> all;
    const auto tokens = cs["tokens"].get<std::vector<int32_t>>();
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const auto ds = p.feed(tokens[i]);
      all.insert(all.end(), ds.begin(), ds.end());
      const Json& step = cs["steps"][i];
      const Json got = to_json(ds);
      c.expect(got == step["deltas"], note + ": step " + std::to_string(i) + "\n  got  " + got.dump() + "\n  want " +
                                          step["deltas"].dump());
      c.expect(p.finished() == step["finished"].get<bool>(), note + ": finished at step " + std::to_string(i));
    }
    const auto fin = p.finish();
    all.insert(all.end(), fin.begin(), fin.end());
    c.expect(to_json(fin) == cs["finish"], note + ": finish\n  got  " + to_json(fin).dump() + "\n  want " +
                                               cs["finish"].dump());
    c.expect(to_json(p.finish()) == cs["finish_again"], note + ": finish again");
    c.expect(p.num_tokens() == cs["num_tokens"].get<int>(), note + ": num_tokens");
    c.expect(p.finished() == cs["finished"].get<bool>(), note + ": finished");
    const Completion r = p.result();
    const Json& want = cs["result"];
    c.expect(r.reasoning_content == want["reasoning_content"].get<std::string>(), note + ": reasoning_content");
    c.expect(r.content == want["content"].get<std::string>(),
             note + ": content got " + test::show(r.content) + " want " + want["content"].dump());
    Json calls = Json::array();
    for (const ToolCall& tc : r.tool_calls) calls.push_back(Json{{"id", tc.id}, {"name", tc.name}, {"arguments", tc.arguments}});
    c.expect(calls == want["tool_calls"], note + ": tool_calls\n  got  " + calls.dump() + "\n  want " +
                                              want["tool_calls"].dump());
    c.expect(r.finish_reason == (want["finish_reason"].is_null() ? std::nullopt
                                                                  : std::optional(want["finish_reason"].get<std::string>())),
             note + ": finish_reason " + r.finish_reason.value_or("null"));
    c.expect(p.finish_reason() == r.finish_reason, note + ": finish_reason accessor");
    c.expect(to_json(merge_deltas(all)) == cs["merged"], note + ": merge_deltas");

    // Non-streaming parse stops at the first finished state and must agree with the stream.
    counter = 0;
    const Completion np = fmt.parse(tokens, prefill, stop, [&counter] { return "call_" + std::to_string(counter++); });
    c.expect(np.content == r.content && np.reasoning_content == r.reasoning_content && np.tool_calls == r.tool_calls &&
                 np.finish_reason == r.finish_reason,
             note + ": parse() agrees with the stream");
  }

  // P2 regression: when primed with no_thinking_prefill(), a subsequent <|content_thinking|> block
  // must stop the stream immediately so neither leaked reasoning nor a duplicate answer is emitted.
  {
    const auto prefill = fmt.no_thinking_prefill();
    const auto dup_tokens = fmt.tokenizer().encode(
        "391<|end_message|><|message_model|><|content_thinking|>The user asks for 17*23.<|end_message|>"
        "<|message_model|><|content_text|>391<|end_message|><|content_model_end_sampling|>",
        true);
    const auto thinking_id = fmt.tokenizer().token_id(CONTENT_THINKING);
    c.expect(thinking_id.has_value(), "no-thinking stop: tokenizer has <|content_thinking|>");
    StreamParser sp = fmt.parser(prefill);
    bool stopped_on_thinking = false;
    for (const int32_t tok : dup_tokens) {
      sp.feed(tok);
      if (thinking_id && tok == *thinking_id) {
        stopped_on_thinking = sp.finished();
        break;
      }
    }
    c.expect(stopped_on_thinking, "no-thinking stop: finished() becomes true on <|content_thinking|>");
    sp.finish();
    const Completion sr = sp.result();
    c.expect(sr.content == "391" && sr.reasoning_content.empty() && sr.tool_calls.empty() &&
                 sr.finish_reason == "stop",
             "no-thinking stop: stream stops cleanly with content '391'");
    const Completion nr = fmt.parse(dup_tokens, prefill);
    c.expect(nr.content == "391" && nr.reasoning_content.empty() && nr.tool_calls.empty() &&
                 nr.finish_reason == "stop",
             "no-thinking stop: parse() stops cleanly with content '391'");

    // Text followed by a tool call under no_thinking_prefill() must still emit the tool call.
    const auto tool_tokens = fmt.tokenizer().encode(
        "Checking<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>"
        "{\"name\":\"get_weather\",\"args\":{\"city\":\"Denver\"}}<|end_message|><|content_model_end_sampling|>",
        true);
    int call_counter = 0;
    const Completion tr =
        fmt.parse(tool_tokens, prefill, {}, [&call_counter] { return "call_" + std::to_string(call_counter++); });
    c.expect(tr.content == "Checking" && tr.reasoning_content.empty() && tr.finish_reason == "tool_calls" &&
                 tr.tool_calls.size() == 1 && tr.tool_calls[0].name == "get_weather" &&
                 tr.tool_calls[0].arguments == "{\"city\":\"Denver\"}",
             "no-thinking text-then-tool: emits text and tool call");

    // A second visible answer block after a completed one (no thinking block, no tool call in between) must
    // not be concatenated onto the first ("391" + "391" -> "391391").
    const auto twice_tokens = fmt.tokenizer().encode(
        "391<|end_message|><|message_model|><|content_text|>391<|end_message|><|content_model_end_sampling|>", true);
    StreamParser tp = fmt.parser(prefill);
    std::string streamed;
    for (const int32_t tok : twice_tokens) {
      if (tp.finished()) break;
      for (const Delta& d : tp.feed(tok))
        streamed += d.content;
    }
    for (const Delta& d : tp.finish())
      streamed += d.content;
    const Completion tw = tp.result();
    c.expect(streamed == "391" && tw.content == "391" && tw.reasoning_content.empty() && tw.finish_reason == "stop",
             "no-thinking second answer block: stream stops cleanly with content '391', got " + test::show(tw.content));
    const Completion tn = fmt.parse(twice_tokens, prefill);
    c.expect(tn.content == "391" && tn.finish_reason == "stop",
             "no-thinking second answer block: parse() stops cleanly with content '391', got " + test::show(tn.content));

    // Text, then a tool call, then more text stays allowed (only text -> text without a tool call is cut).
    const auto ttt_tokens = fmt.tokenizer().encode(
        "Checking<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>"
        "{\"name\":\"get_weather\",\"args\":{\"city\":\"Denver\"}}<|end_message|>"
        "<|message_model|><|content_text|>Done<|end_message|><|content_model_end_sampling|>",
        true);
    call_counter = 0;
    const Completion ttt =
        fmt.parse(ttt_tokens, prefill, {}, [&call_counter] { return "call_" + std::to_string(call_counter++); });
    c.expect(ttt.content == "CheckingDone" && ttt.tool_calls.size() == 1 && ttt.finish_reason == "tool_calls",
             "no-thinking text-tool-text: unchanged behaviour, got " + test::show(ttt.content));

    // Without the no-thinking prefill (thinking enabled) the parser keeps its existing behaviour.
    const auto plain_tokens = fmt.tokenizer().encode(
        "<|message_model|><|content_text|>391<|end_message|><|message_model|><|content_text|>391<|end_message|>"
        "<|content_model_end_sampling|>",
        true);
    const Completion plain = fmt.parse(plain_tokens, {});
    c.expect(plain.content == "391391",
             "thinking enabled: parser behaviour unchanged for repeated text blocks, got " + test::show(plain.content));
  }
  return c.finish("text_stream");
}
