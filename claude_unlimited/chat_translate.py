"""Pure translation between Anthropic's Messages API and OpenAI's Chat
Completions API, the shape Gemini, NVIDIA, Cloudflare, OpenRouter, Ollama,
LM Studio, vLLM and most other servers speak. No I/O: chat_bridge.py owns the
HTTP call. The Responses API counterpart is openai_translate.py.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Callable, Iterator, Optional

from .openai_models import OpenAIModelTarget
from .openai_translate import (
    TranslatedUsage,
    _extract_system_text,
    _image_part,
    _server_tool_type,
    _tool_result_text,
    assistant_anchors,
)

# Claude Code puts a per-request attribution line in the system prompt. It
# means nothing to another provider, and changing on every request it would
# defeat the provider's prompt cache (gateway._strip_billing_header_body does
# the same for api Profiles).
_BILLING_HEADER_PREFIX = "x-anthropic-billing-header:"

# Anthropic accepts only these characters in a tool_use id, and requires ids to
# be unique within a conversation. A provider's id is kept only when it can
# survive being replayed to a Claude account after a rotation; servers that
# number calls "call_0" on every response cannot.
_SAFE_CALL_ID = re.compile(r"[A-Za-z0-9_-]{9,}\Z")


# ---- Anthropic request -> Chat Completions request ----

def anthropic_request_to_chat(body: dict, target: OpenAIModelTarget, *,
                              replay_lookup: Optional[Callable[[list[str]], Optional[dict]]] = None,
                              ) -> dict:
    """One decoded Anthropic /v1/messages body as a Chat Completions body.

    `target.reasoning_effort` is sent only when set: most models behind this
    format take no such parameter.

    `replay_lookup(anchors)` returns what the provider attached to an earlier
    assistant message that Claude Code cannot carry (see
    ChatResponseTranslator.replay_state): per-call `extra_content`, where
    Gemini puts the thought signature it insists on getting back, and
    `reasoning_content`, which DeepSeek does."""
    messages: list[dict] = []
    system = _system_text(body.get("system"))
    if system:
        messages.append({"role": "system", "content": system})
    for message in body.get("messages") or []:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "assistant":
            replay = replay_lookup(assistant_anchors(message)) if replay_lookup else None
            messages.extend(_assistant_messages(message, replay or {}))
        else:
            messages.extend(_user_messages(message))

    chat: dict = {
        "model": target.model,
        "messages": messages,
        "stream": True,
        # Without this a streamed response reports no token counts at all.
        "stream_options": {"include_usage": True},
    }
    tools = _map_tools(body.get("tools"))
    if tools:
        chat["tools"] = tools
        choice = _map_tool_choice(body.get("tool_choice"), {t["function"]["name"] for t in tools})
        if choice is not None:
            chat["tool_choice"] = choice
    max_tokens = body.get("max_tokens")
    if isinstance(max_tokens, int) and max_tokens > 0:
        # Sent, unlike on the Responses path: some of these servers default to
        # a few hundred tokens when it is missing.
        chat["max_tokens"] = max_tokens
    for name in ("temperature", "top_p"):
        if isinstance(body.get(name), (int, float)):
            chat[name] = body[name]
    stops = body.get("stop_sequences")
    if isinstance(stops, list) and stops:
        chat["stop"] = stops
    if target.reasoning_effort:
        chat["reasoning_effort"] = target.reasoning_effort
    return chat


def _system_text(system) -> str:
    text = _extract_system_text(system)
    if _BILLING_HEADER_PREFIX not in text:
        return text
    return "\n".join(line for line in text.split("\n")
                     if not line.startswith(_BILLING_HEADER_PREFIX)).strip()


def _user_messages(message: dict) -> list[dict]:
    content = message.get("content")
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    if not isinstance(content, list):
        return []
    # Every `tool` message must directly follow the assistant message that made
    # the calls, so results come first and everything else after them.
    results: list[dict] = []
    parts: list[dict] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "tool_result":
            inner = block.get("content")
            text = _tool_result_text(inner)
            images = [_chat_image(b) for b in inner if isinstance(b, dict) and b.get("type") == "image"] \
                if isinstance(inner, list) else []
            if images:
                # A `tool` message is text only; the picture follows as user content.
                text = text or "[image attached below]"
                parts.extend(images)
            if block.get("is_error"):
                text = f"Error: {text}" if text else "Error"
            results.append({"role": "tool", "tool_call_id": block.get("tool_use_id", ""), "content": text})
        elif kind == "text":
            if block.get("text"):
                parts.append({"type": "text", "text": block["text"]})
        elif kind == "image":
            parts.append(_chat_image(block))
        elif kind == "document":
            source = block.get("source") or {}
            text = source.get("data") if source.get("type") == "text" else None
            parts.append({"type": "text",
                          "text": text or "[document omitted: this provider cannot read it]"})
        # Other block types are skipped, as in openai_translate.
    if parts:
        results.append({"role": "user", "content": _collapse(parts)})
    return results


def _collapse(parts: list[dict]):
    """A plain string when there is only text: many local servers' chat
    templates accept nothing else."""
    if all(p["type"] == "text" for p in parts):
        return "\n\n".join(p["text"] for p in parts)
    return parts


def _chat_image(block: dict) -> dict:
    part = _image_part(block)
    if part["type"] == "input_image":
        return {"type": "image_url", "image_url": {"url": part["image_url"]}}
    return {"type": "text", "text": part["text"]}


def _assistant_messages(message: dict, replay: dict) -> list[dict]:
    content = message.get("content")
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    if not isinstance(content, list):
        return []
    text = "".join(b.get("text") or "" for b in content if isinstance(b, dict) and b.get("type") == "text")
    extra = replay.get("extra_content") or {}
    calls = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "tool_use":
            continue
        call = {"id": block.get("id", ""), "type": "function",
                "function": {"name": block.get("name", ""),
                             "arguments": json.dumps(block.get("input") or {})}}
        if call["id"] in extra:
            call["extra_content"] = extra[call["id"]]
        calls.append(call)
    if not text and not calls:
        return []   # only thinking, or only blocks this format cannot carry
    out: dict = {"role": "assistant", "content": text or None}
    if calls:
        out["tool_calls"] = calls
    if "reasoning_content" in replay:
        out["reasoning_content"] = replay["reasoning_content"]
    return [out]


def _map_tools(anthropic_tools) -> list[dict]:
    tools = []
    for t in anthropic_tools if isinstance(anthropic_tools, list) else []:
        # Anthropic's server-side tools have no Chat Completions equivalent;
        # as function tools nothing could execute them.
        if not isinstance(t, dict) or not t.get("name") or _server_tool_type(t)[0]:
            continue
        schema = t.get("input_schema") or {"type": "object", "properties": {}}
        tools.append({"type": "function", "function": {
            "name": t["name"],
            "description": t.get("description", ""),
            # Only a dialect marker, and some strict parsers refuse it.
            "parameters": {k: v for k, v in schema.items() if k != "$schema"},
        }})
    return tools


def _map_tool_choice(choice, names: set):
    """None means "leave it out", which is `auto` everywhere."""
    if not isinstance(choice, dict):
        return None
    kind = choice.get("type")
    if kind == "any":
        return "required"
    if kind == "none":
        return "none"
    if kind == "tool" and choice.get("name") in names:
        return {"type": "function", "function": {"name": choice["name"]}}
    return None


# ---- Chat Completions stream -> Anthropic SSE ----

_STOP_REASONS = {"length": "max_tokens", "content_filter": "refusal"}


class _Call:
    """One tool call being assembled from its fragments."""

    def __init__(self) -> None:
        self.provider_id = ""
        self.id = ""
        self.name = ""
        self.unsent = ""   # argument text not yet forwarded
        self.extra_content = None


class ChatResponseTranslator:
    """Stateful per-response translator. feed() takes one decoded chunk;
    finish() must be called once the stream has ended, because the token
    counts arrive in a chunk AFTER the one carrying finish_reason.

    Text is forwarded as it arrives. So is the first tool call; any further
    parallel call is held until the end, because Anthropic's blocks are
    strictly sequential while these fragments may interleave."""

    def __init__(self, model: str = "") -> None:
        self.model = model
        self.usage = TranslatedUsage()
        self.saw_finish = False
        self.failed = False
        self.text = ""
        self.reasoning = ""
        self._finish_reason: Optional[str] = None
        self._started = False
        self._index = -1
        self._open: Optional[str] = None   # "text" | "tool"
        self._held_space = ""
        self._late_text = ""
        self._calls: list[_Call] = []
        self._by_index: dict[int, _Call] = {}

    # -- input --

    def feed(self, event: dict) -> Iterator[bytes]:
        if self.failed:
            return
        error = event.get("error")
        if error:
            message = error.get("message") if isinstance(error, dict) else error
            yield from self.abort(str(message or "the provider reported an error mid-response")[:2000])
            return
        if event.get("model"):
            self.model = event["model"]
        self._read_usage(event.get("usage"))
        choices = event.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        if choice is None:
            return
        yield from self._start()
        # `message` is what a server that ignored stream:true answers with.
        delta = choice.get("delta") or choice.get("message") or {}
        reasoning = delta.get("reasoning_content")
        if isinstance(reasoning, str):
            self.reasoning += reasoning
        yield from self._text(_delta_text(delta.get("content")))
        for fragment in delta.get("tool_calls") or []:
            if isinstance(fragment, dict):
                yield from self._tool_fragment(fragment)
        if choice.get("finish_reason"):
            self.saw_finish = True
            self._finish_reason = choice["finish_reason"]

    def finish(self) -> Iterator[bytes]:
        if self.failed:
            return
        yield from self._start()
        first = self._calls[0] if self._calls else None
        for call in self._calls:
            if not call.name:
                continue   # nothing a client could execute
            if not (call is first and self._open == "tool"):
                yield from self._open_tool(call)
            yield from self._flush_arguments(call)
            yield from self._close()
        if self._late_text.strip():
            yield from self._emit_text(self._late_text)
        yield from self._close()
        self.saw_finish = True

        stop_reason = _STOP_REASONS.get(self._finish_reason or "")
        if stop_reason is None:
            # Decided by what was produced: servers disagree on whether a
            # response with tool calls finishes as "tool_calls" or "stop".
            stop_reason = "tool_use" if any(c.name for c in self._calls) else "end_turn"
        u = self.usage
        yield _sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                      "cache_read_input_tokens": u.cache_read_input_tokens,
                      "cache_creation_input_tokens": 0,
                      "reasoning_tokens": u.reasoning_tokens},
        })
        yield _sse("message_stop", {"type": "message_stop"})

    def abort(self, message: str) -> Iterator[bytes]:
        """End a broken stream with an `error` event, which is terminal for
        the client. See openai_translate.ResponseTranslator.abort."""
        if self.failed:
            return
        self.failed = True
        yield from self._close()
        yield _sse("error", {"type": "error", "error": {"type": "api_error", "message": message}})

    def replay_state(self) -> tuple[list[str], dict]:
        """(anchors, state) for anthropic_request_to_chat's replay_lookup; an
        empty state when the provider attached nothing."""
        calls = [c for c in self._calls if c.name]
        content: list[dict] = [{"type": "tool_use", "id": c.id} for c in calls]
        content.append({"type": "text", "text": self.text})
        state: dict = {}
        extra = {c.id: c.extra_content for c in calls if c.extra_content}
        if extra:
            state["extra_content"] = extra
        if self.reasoning:
            state["reasoning_content"] = self.reasoning
        return assistant_anchors({"content": content}), state

    # -- output --

    def _start(self) -> Iterator[bytes]:
        if self._started:
            return
        self._started = True
        yield _sse("message_start", {
            "type": "message_start",
            "message": {"id": f"msg_{uuid.uuid4().hex}", "type": "message", "role": "assistant",
                        "content": [], "model": self.model, "stop_reason": None, "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0}},
        })

    def _close(self) -> Iterator[bytes]:
        if self._open is None:
            return
        self._open = None
        yield _sse("content_block_stop", {"type": "content_block_stop", "index": self._index})

    def _text(self, text: str) -> Iterator[bytes]:
        if not text:
            return
        if self._calls:
            # Text after a tool call: it needs a block of its own, and the
            # call's block is still open.
            self._late_text += text
            return
        if self._open is None:
            # A block is opened only for real text. Several models emit "\n\n"
            # before a tool call, and Anthropic refuses a whitespace-only text
            # block when this history is later sent to a Claude account.
            self._held_space += text
            if not self._held_space.strip():
                return
            text, self._held_space = self._held_space, ""
        yield from self._emit_text(text)

    def _emit_text(self, text: str) -> Iterator[bytes]:
        if self._open is None:
            self._index += 1
            self._open = "text"
            yield _sse("content_block_start", {"type": "content_block_start", "index": self._index,
                                               "content_block": {"type": "text", "text": ""}})
        self.text += text
        yield _sse("content_block_delta", {"type": "content_block_delta", "index": self._index,
                                           "delta": {"type": "text_delta", "text": text}})

    def _tool_fragment(self, fragment: dict) -> Iterator[bytes]:
        function = fragment.get("function") or {}
        call = self._call_for(fragment, function)
        if not call.name and function.get("name"):
            call.name = function["name"]
        arguments = function.get("arguments")
        if isinstance(arguments, dict):   # already decoded, as Ollama's own API does
            arguments = json.dumps(arguments)
        call.unsent += arguments or ""
        if fragment.get("extra_content"):
            call.extra_content = fragment["extra_content"]
        if call is not self._calls[0] or not call.name:
            return
        if self._open != "tool":
            yield from self._open_tool(call)
        yield from self._flush_arguments(call)

    def _call_for(self, fragment: dict, function: dict) -> _Call:
        """Which call a fragment belongs to. `index` says so, except that some
        servers leave it out, or send every complete call with index 0."""
        provider_id = fragment.get("id") or ""
        index = fragment.get("index")
        if isinstance(index, int):
            call = self._by_index.get(index)
            is_another = bool(call and provider_id and call.provider_id
                              and provider_id != call.provider_id and function.get("name"))
        else:
            call = next((c for c in self._calls if provider_id and c.provider_id == provider_id), None)
            if call is None and self._calls and not provider_id and not function.get("name"):
                call = self._calls[-1]
            is_another = False
        if call is None or is_another:
            call = _Call()
            call.provider_id = provider_id
            call.id = provider_id if _SAFE_CALL_ID.match(provider_id) else f"toolu_{uuid.uuid4().hex}"
            self._calls.append(call)
            if isinstance(index, int):
                self._by_index[index] = call
        return call

    def _open_tool(self, call: _Call) -> Iterator[bytes]:
        yield from self._close()
        self._index += 1
        self._open = "tool"
        yield _sse("content_block_start", {
            "type": "content_block_start", "index": self._index,
            "content_block": {"type": "tool_use", "id": call.id, "name": call.name, "input": {}}})

    def _flush_arguments(self, call: _Call) -> Iterator[bytes]:
        if not call.unsent:
            return
        unsent, call.unsent = call.unsent, ""
        yield _sse("content_block_delta", {
            "type": "content_block_delta", "index": self._index,
            "delta": {"type": "input_json_delta", "partial_json": unsent}})

    def _read_usage(self, usage) -> None:
        if not isinstance(usage, dict):
            return
        # OpenAI's prompt_tokens INCLUDES the cached part, Anthropic's
        # input_tokens excludes it.
        total = _count(usage.get("prompt_tokens"))
        cached = min(_count((usage.get("prompt_tokens_details") or {}).get("cached_tokens")), total)
        self.usage = TranslatedUsage(
            input_tokens=total - cached,
            output_tokens=_count(usage.get("completion_tokens")),
            cache_read_input_tokens=cached,
            reasoning_tokens=_count((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")),
        )


def _count(value) -> int:
    return int(value) if isinstance(value, (int, float)) and value > 0 else 0


def _delta_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):   # typed parts; only text ones are the answer
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _sse(event_name: str, data: dict) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
