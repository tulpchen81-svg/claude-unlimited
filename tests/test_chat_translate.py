"""chat_translate.py: Anthropic Messages <-> OpenAI Chat Completions, pure."""

import json

from claude_unlimited.chat_translate import ChatResponseTranslator, anthropic_request_to_chat
from claude_unlimited.openai_models import OpenAIModelTarget
from claude_unlimited.openai_translate import assemble_message_from_sse

TARGET = OpenAIModelTarget("vendor/some-model", None)
PNG = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}


def _chat(**body):
    return anthropic_request_to_chat(body, TARGET)


def _events(chunks: list[dict], finish: bool = True) -> list[dict]:
    t = ChatResponseTranslator()
    raw = b"".join(b for c in chunks for b in t.feed(c))
    if finish:
        raw += b"".join(t.finish())
    return [json.loads(line[6:]) for line in raw.decode().split("\n") if line.startswith("data: ")]


def _message(chunks: list[dict]) -> dict:
    """The message a client assembles, after checking the block sequence is
    one Anthropic's own SDK accepts: strictly one open block at a time."""
    events = _events(chunks)
    assert events[0]["type"] == "message_start" and events[-1]["type"] == "message_stop"
    opened = None
    expected_index = 0
    blocks: list[dict] = []
    for e in events:
        if e["type"] == "content_block_start":
            assert opened is None and e["index"] == expected_index
            opened = e["index"]
            blocks.append({**e["content_block"], "_json": ""})
        elif e["type"] == "content_block_delta":
            assert e["index"] == opened
            if e["delta"]["type"] == "text_delta":
                blocks[-1]["text"] += e["delta"]["text"]
            else:
                blocks[-1]["_json"] += e["delta"]["partial_json"]
        elif e["type"] == "content_block_stop":
            assert e["index"] == opened
            opened, expected_index = None, expected_index + 1
    assert opened is None
    for b in blocks:
        partial = b.pop("_json")
        if b["type"] == "tool_use":
            b["input"] = json.loads(partial or "{}")
    delta = next(e for e in events if e["type"] == "message_delta")
    return {"content": blocks, "stop_reason": delta["delta"]["stop_reason"], "usage": delta["usage"],
            "model": events[0]["message"]["model"]}


def _delta(finish=None, **delta) -> dict:
    return {"model": "served", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def _call(index=0, id=None, name=None, args=None, **extra) -> dict:
    out: dict = {"function": {}, **extra}
    if index is not None:
        out["index"] = index
    if id is not None:
        out["id"] = id
    if name is not None:
        out["function"]["name"] = name
    if args is not None:
        out["function"]["arguments"] = args
    return out


# ---- request ----

def test_the_model_is_sent_verbatim_and_usage_is_asked_for():
    chat = _chat(model="claude-opus-5", messages=[{"role": "user", "content": "hi"}], max_tokens=100,
                 temperature=0.5, stop_sequences=["END"])
    assert chat == {"model": "vendor/some-model", "messages": [{"role": "user", "content": "hi"}],
                    "stream": True, "stream_options": {"include_usage": True},
                    "max_tokens": 100, "temperature": 0.5, "stop": ["END"]}


def test_reasoning_effort_is_sent_only_when_chosen():
    body = {"messages": []}
    assert "reasoning_effort" not in anthropic_request_to_chat(body, TARGET)
    assert anthropic_request_to_chat(body, OpenAIModelTarget("m", "high"))["reasoning_effort"] == "high"


def test_the_attribution_line_is_left_out_of_the_system_prompt():
    chat = _chat(system=[{"type": "text", "text": "x-anthropic-billing-header: cc_version=1; cch=ab12"},
                         {"type": "text", "text": "Be brief."}], messages=[])
    assert chat["messages"] == [{"role": "system", "content": "Be brief."}]


def test_a_tool_round_trip_keeps_results_directly_after_their_calls():
    chat = _chat(messages=[
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hm", "signature": "s"},
            {"type": "text", "text": "Looking."},
            {"type": "tool_use", "id": "toolu_a", "name": "Read", "input": {"p": 1}},
            {"type": "tool_use", "id": "toolu_b", "name": "Read", "input": {}}]},
        {"role": "user", "content": [
            {"type": "text", "text": "and hurry"},
            {"type": "tool_result", "tool_use_id": "toolu_a", "content": "A"},
            {"type": "tool_result", "tool_use_id": "toolu_b", "is_error": True,
             "content": [{"type": "text", "text": "B"}]}]},
    ])
    assistant, a, b, user = chat["messages"]
    assert assistant["content"] == "Looking."
    assert [c["function"]["arguments"] for c in assistant["tool_calls"]] == ['{"p": 1}', "{}"]
    assert a == {"role": "tool", "tool_call_id": "toolu_a", "content": "A"}
    assert b == {"role": "tool", "tool_call_id": "toolu_b", "content": "Error: B"}
    assert user == {"role": "user", "content": "and hurry"}


def test_images_become_data_urls_and_leave_tool_results_for_a_user_message():
    chat = _chat(messages=[{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_a", "content": [PNG]},
        {"type": "text", "text": "see"}]}])
    tool, user = chat["messages"]
    assert tool["content"] == "[image attached below]"
    assert user["content"] == [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                               {"type": "text", "text": "see"}]


def test_a_message_with_nothing_this_format_carries_is_skipped():
    assert _chat(messages=[{"role": "assistant", "content": [
        {"type": "thinking", "thinking": "hm", "signature": "s"}]}])["messages"] == []


def test_server_tools_are_dropped_and_a_choice_naming_one_with_them():
    chat = _chat(messages=[], tool_choice={"type": "tool", "name": "web_search"}, tools=[
        {"type": "web_search_20250305", "name": "web_search"},
        {"name": "Read", "description": "d", "input_schema": {"$schema": "x", "type": "object"}}])
    assert chat["tools"] == [{"type": "function", "function": {
        "name": "Read", "description": "d", "parameters": {"type": "object"}}}]
    assert "tool_choice" not in chat


def test_tool_choice_mapping():
    tools = [{"name": "Read", "input_schema": {}}]
    def choice(c):
        return _chat(messages=[], tools=tools, tool_choice=c).get("tool_choice")
    assert choice({"type": "auto"}) is None
    assert choice({"type": "any"}) == "required"
    assert choice({"type": "none"}) == "none"
    assert choice({"type": "tool", "name": "Read"}) == {"type": "function", "function": {"name": "Read"}}


# ---- response ----

def test_plain_text_with_usage_in_a_trailing_chunk():
    msg = _message([
        _delta(role="assistant", content=""), _delta(content="Hel"), _delta(content="lo"), _delta("stop"),
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 7,
                                  "prompt_tokens_details": {"cached_tokens": 60},
                                  "completion_tokens_details": {"reasoning_tokens": 3}}}])
    assert msg["content"] == [{"type": "text", "text": "Hello"}]
    assert msg["stop_reason"] == "end_turn" and msg["model"] == "served"
    assert msg["usage"] == {"input_tokens": 40, "output_tokens": 7, "cache_read_input_tokens": 60,
                            "cache_creation_input_tokens": 0, "reasoning_tokens": 3}


def test_the_existing_assembler_reads_the_stream():
    t = ChatResponseTranslator()
    raw = b"".join(t.feed(_delta("stop", content="ok"))) + b"".join(t.finish())
    assert b'"ok"' in json.dumps(assemble_message_from_sse([raw])).encode()


def test_a_fragmented_tool_call():
    msg = _message([_delta(content="\n\n"), _delta(tool_calls=[_call(id="call_abcdef", name="Read", args="")]),
                    _delta(tool_calls=[_call(args='{"p":')]), _delta(tool_calls=[_call(args='"x"}')]),
                    _delta("tool_calls")])
    # The whitespace before it must not become a text block.
    assert msg["content"] == [{"type": "tool_use", "id": "call_abcdef", "name": "Read", "input": {"p": "x"}}]
    assert msg["stop_reason"] == "tool_use"


def test_interleaved_parallel_calls_come_out_one_after_the_other():
    msg = _message([
        _delta(tool_calls=[_call(0, "call_aaaaaa", "A", '{"a"'), _call(1, "call_bbbbbb", "B", '{"b"')]),
        _delta(tool_calls=[_call(0, args=":1}"), _call(1, args=":2}")]), _delta("tool_calls")])
    assert [(b["name"], b["input"]) for b in msg["content"]] == [("A", {"a": 1}), ("B", {"b": 2})]


def test_complete_calls_that_all_say_index_0_or_give_no_index():
    for index in (0, None):
        msg = _message([_delta(tool_calls=[_call(index, "call_aaaaaa", "A", '{"a":1}')]),
                        _delta(tool_calls=[_call(index, "call_bbbbbb", "B", '{"b":2}')]), _delta("stop")])
        assert [(b["name"], b["input"]) for b in msg["content"]] == [("A", {"a": 1}), ("B", {"b": 2})]
        assert msg["stop_reason"] == "tool_use"   # though the server said "stop"


def test_a_repeated_id_and_name_is_still_the_same_call():
    msg = _message([_delta(tool_calls=[_call(0, "call_aaaaaa", "A", '{"a"')]),
                    _delta(tool_calls=[_call(0, "call_aaaaaa", "A", ":1}")]), _delta("tool_calls")])
    assert [(b["name"], b["input"]) for b in msg["content"]] == [("A", {"a": 1})]


def test_ids_a_claude_account_would_refuse_are_replaced():
    for bad in ("call_0", "functions.Read:0", ""):
        msg = _message([_delta(tool_calls=[_call(0, bad, "Read", "{}")]), _delta("tool_calls")])
        assert msg["content"][0]["id"].startswith("toolu_")


def test_text_after_a_tool_call_is_not_lost():
    msg = _message([_delta(tool_calls=[_call(0, "call_aaaaaa", "A", "{}")]), _delta(content="done"),
                    _delta("tool_calls")])
    assert [b["type"] for b in msg["content"]] == ["tool_use", "text"]


def test_finish_reasons():
    assert _message([_delta("length", content="x")])["stop_reason"] == "max_tokens"
    assert _message([_delta("content_filter", content="x")])["stop_reason"] == "refusal"


def test_reasoning_is_not_shown_as_the_answer():
    msg = _message([_delta(reasoning_content="secret"), _delta("stop", content="answer")])
    assert msg["content"] == [{"type": "text", "text": "answer"}]


def test_an_error_chunk_ends_the_stream_as_an_error():
    events = _events([_delta(content="par"), {"error": {"message": "overloaded"}}])
    assert events[-1] == {"type": "error", "error": {"type": "api_error", "message": "overloaded"}}
    assert not any(e["type"] == "message_stop" for e in events)


def test_what_the_provider_attached_is_replayed_onto_the_same_message():
    t = ChatResponseTranslator()
    sig = {"google": {"thought_signature": "SIG"}}
    list(t.feed(_delta(reasoning_content="why")))
    list(t.feed(_delta("tool_calls", tool_calls=[_call(0, "call_aaaaaa", "A", "{}", extra_content=sig)])))
    list(t.finish())
    anchors, state = t.replay_state()
    history = [{"role": "assistant", "content": [{"type": "tool_use", "id": "call_aaaaaa", "name": "A", "input": {}}]}]
    chat = anthropic_request_to_chat({"messages": history}, TARGET,
                                     replay_lookup=lambda a: state if set(a) & set(anchors) else None)
    assert chat["messages"][0]["reasoning_content"] == "why"
    assert chat["messages"][0]["tool_calls"][0]["extra_content"] == sig
