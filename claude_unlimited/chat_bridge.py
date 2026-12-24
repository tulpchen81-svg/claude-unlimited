"""One Claude Code request through a Profile that speaks OpenAI Chat
Completions. openai_bridge.run() hands over here for wire_format
"openai_chat_completions"; the result has the same shape, so gateway.py
treats both alike. Translation itself is chat_translate.py.

Separate from openai_bridge's own path because almost nothing there applies:
no OAuth refresh, no Codex client identity (another provider must not be told
it is talking to the Codex CLI), no model ladder.

"OpenAI-compatible" servers differ in which optional parameters they take.
Rather than a table of providers that would go stale, a refusal naming a
parameter is answered by adjusting that parameter and asking again, and the
adjustment is remembered for that endpoint and model.
"""

from __future__ import annotations

import http.client
import json
import re
import threading
from collections import OrderedDict
from typing import Iterator, Optional
from urllib.parse import urlsplit

from . import gpt_windows, openai_credential, wire_formats
from .config import Profile
from .openai_bridge import (
    CHUNK_READ_SIZE,
    OpenAIBridgeError,
    OpenAIBridgeResult,
    _looks_like_context_overflow,
)
from .openai_models import OpenAIModelTarget
from .upstream import open_connection

# ---- parameters an endpoint refused ----

# How many refusals one request may work through before giving up.
_MAX_ADJUSTMENTS = 4
_OPTIONAL_FIELDS = ("max_completion_tokens", "max_tokens", "stream_options", "reasoning_effort",
                    "temperature", "top_p", "stop", "tool_choice")
_LIMIT_PATTERN = re.compile(
    r"(?:less than or equal to|at most|no more than|cannot exceed|maximum(?: \w+){0,3} is|<=)\D{0,12}(\d+)",
    re.IGNORECASE)
_REPLAY_REASONING = "replay_reasoning"
# (base url, model) -> {field: "drop" | "rename" | <int cap>}. Not persisted:
# an endpoint that gains support is asked again after a restart.
_adjustments: dict[tuple, dict] = {}

# ---- provider state Claude Code cannot carry (chat_translate.replay_state) ----

_MAX_REPLAY_ENTRIES = 2_000
_MAX_REPLAY_BYTES = 32 * 1024 * 1024
_replay: "OrderedDict[tuple, tuple[dict, int]]" = OrderedDict()
_replay_bytes = 0
_lock = threading.Lock()

# Gemini 3 answers 400 for a tool call without its thought signature. A call
# made by another account, or before a restart, never had one here; Google
# documents this value for exactly that case.
_GEMINI_NO_SIGNATURE = {"google": {"thought_signature": "context_engineering_is_the_way_to_go"}}


def _remember_replay(profile_id: str, model: str, anchors: list[str], state: dict) -> None:
    global _replay_bytes
    if not state or not anchors:
        return
    size = len(json.dumps(state))
    with _lock:
        for anchor in anchors:
            key = (profile_id, model, anchor)
            old = _replay.pop(key, None)
            if old:
                _replay_bytes -= old[1]
            _replay[key] = (state, size)
            _replay_bytes += size
        while _replay and (len(_replay) > _MAX_REPLAY_ENTRIES or _replay_bytes > _MAX_REPLAY_BYTES):
            _, (_, dropped) = _replay.popitem(last=False)
            _replay_bytes -= dropped


def _replay_for(profile_id: str, model: str, anchors: list[str], *, with_reasoning: bool) -> dict:
    found: dict = {}
    with _lock:
        for anchor in anchors:
            entry = _replay.get((profile_id, model, anchor))
            if entry:
                found = dict(entry[0])
                break
    # Only for an endpoint that asked for it: others refuse the unknown field.
    if with_reasoning:
        found.setdefault("reasoning_content", "")
    else:
        found.pop("reasoning_content", None)
    return found


def forget_everything() -> None:
    """Tests only."""
    global _replay_bytes
    with _lock:
        _adjustments.clear()
        _replay.clear()
        _replay_bytes = 0


# ---- the request ----

def run(profile: Profile, stored_credential: str, anthropic_body: dict, raw_body: bytes,
        timeout: float) -> OpenAIBridgeResult:
    if not profile.base_url or not profile.codex_model:
        raise OpenAIBridgeError("An OpenAI-compatible profile needs a Base URL and a model.")
    fmt = wire_formats.get(profile.wire_format)
    base = profile.base_url.rstrip("/")
    if base.endswith(fmt.endpoint_path):   # the full endpoint was pasted
        base = base[:-len(fmt.endpoint_path)]
    parts = urlsplit(base + fmt.endpoint_path)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise OpenAIBridgeError("The Base URL must start with http:// or https://.")
    key = openai_credential.decode(stored_credential).access_token
    model = profile.codex_model
    target = OpenAIModelTarget(model, profile.codex_reasoning_effort)
    memory_key = (base, model)
    with _lock:
        adjustments = dict(_adjustments.get(memory_key) or {})
    learned = False
    skip_max_tokens = False   # for this request only, see the overflow case
    attempts_left = _MAX_ADJUSTMENTS

    while True:
        payload = fmt.to_provider(
            anthropic_body, target,
            replay_lookup=lambda anchors: _replay_for(
                profile.id, model, anchors, with_reasoning=_REPLAY_REASONING in adjustments))
        if profile.context_window and "max_tokens" in payload:
            payload["max_tokens"] = min(payload["max_tokens"],
                                        gpt_windows.chat_output_reserve(profile.context_window))
        if parts.hostname.endswith("googleapis.com"):
            _fill_missing_gemini_signatures(payload["messages"])
        _apply(adjustments, payload)
        if skip_max_tokens:
            payload.pop("max_tokens", None)
            payload.pop("max_completion_tokens", None)

        encoded = json.dumps(payload).encode("utf-8")
        conn = open_connection(parts.scheme, parts.hostname, parts.port, timeout)
        try:
            conn.request("POST", parts.path + (f"?{parts.query}" if parts.query else ""), body=encoded, headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "User-Agent": "claude-unlimited",
                "Content-Length": str(len(encoded)),
            })
            resp = conn.getresponse()
            error_raw = None if resp.status < 300 else resp.read()
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            raise OpenAIBridgeError(f"Could not reach {parts.hostname}: {exc}") from exc

        if error_raw is None:
            break
        conn.close()
        message = _error_message(error_raw)
        overflow = resp.status in (400, 413, 422) and _looks_like_context_overflow(message)
        if overflow and not skip_max_tokens and ("max_tokens" in payload or "max_completion_tokens" in payload):
            # Prompt plus reserved reply can exceed a window the prompt alone
            # fits in. True of this request's size, so nothing is remembered.
            skip_max_tokens = True
            continue
        if not overflow and resp.status in (400, 422) and attempts_left > 0:
            change = _adjustment_for(message, payload, adjustments)
            if change:
                adjustments.update(change)
                learned = True
                attempts_left -= 1
                continue
        return _error_result(resp, message, overflow, profile, anthropic_body, raw_body)

    if learned:
        with _lock:
            _adjustments[memory_key] = adjustments
    return OpenAIBridgeResult(status=200, headers=dict(resp.getheaders()),
                              body_chunks=_translated(conn, resp, fmt, profile.id, model))


def _apply(adjustments: dict, payload: dict) -> None:
    # In _OPTIONAL_FIELDS order, reversed, so a renamed max_tokens can itself
    # be capped or dropped under its new name.
    for field in reversed(_OPTIONAL_FIELDS):
        action = adjustments.get(field)
        if action is None or field not in payload:
            continue
        if action == "drop":
            del payload[field]
        elif action == "rename":
            payload["max_completion_tokens"] = payload.pop(field)
        else:
            payload[field] = min(payload[field], action)


def _adjustment_for(message: str, payload: dict, current: dict) -> Optional[dict]:
    """What to change after a refusal, or None when it names nothing that can
    be changed without altering the conversation."""
    if "reasoning_content" in message and _REPLAY_REASONING not in current:
        return {_REPLAY_REASONING: True}
    if "max_tokens" in payload and "max_completion_tokens" in message:
        return {"max_tokens": "rename"}
    for field in _OPTIONAL_FIELDS:
        if field not in payload:
            continue
        # "stop" is an ordinary word; only a quoted one is the parameter.
        pattern = r"['\"`]stop['\"`]" if field == "stop" else rf"(?<!\w){field}(?!\w)"
        if not re.search(pattern, message):
            continue
        if field in ("max_tokens", "max_completion_tokens"):
            limit = _LIMIT_PATTERN.search(message)
            if limit and 0 < int(limit.group(1)) < payload[field]:
                return {field: int(limit.group(1))}
        return {field: "drop"}
    return None


def _fill_missing_gemini_signatures(messages: list[dict]) -> None:
    for message in messages:
        calls = message.get("tool_calls")
        # Google signs only the first of several parallel calls, so one
        # signature anywhere in the message is a complete set.
        if calls and not any("extra_content" in c for c in calls):
            calls[0]["extra_content"] = _GEMINI_NO_SIGNATURE


# ---- errors ----

_ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                404: "not_found_error", 413: "request_too_large", 422: "invalid_request_error",
                429: "rate_limit_error"}


def _error_message(raw: bytes) -> str:
    """The provider's own sentence, from the several envelopes in use."""
    text = raw.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text[:2000]
    if isinstance(parsed, list) and parsed:   # Gemini wraps it in a list
        parsed = parsed[0]
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict):
            found = error.get("message")
            # OpenRouter says only "Provider returned error" here and puts the
            # provider's actual answer in metadata.raw.
            detail = (error.get("metadata") or {}).get("raw") if isinstance(error.get("metadata"), dict) else None
            if isinstance(found, str) and isinstance(detail, str):
                found = f"{found}: {detail}"
        else:
            found = error or parsed.get("message") or parsed.get("detail")
        if isinstance(found, str) and found:
            return found[:2000]
    return text[:2000]


def _error_result(resp, message: str, overflow: bool, profile: Profile,
                  anthropic_body: dict, raw_body: bytes) -> OpenAIBridgeResult:
    status = resp.status
    if overflow:
        # The one wording Claude Code compacts on; any other ends the turn.
        window = gpt_windows.window_for_profile(profile.codex_model, profile)
        stated = re.search(r"(?:context (?:length|window)|maximum)\D{0,40}(\d{4,})", message, re.IGNORECASE)
        limit = int(stated.group(1)) if stated else window.budget
        estimate = gpt_windows.estimate_input_tokens(raw_body, anthropic_body)
        message = gpt_windows.prompt_too_long_message(max(estimate, limit + 1), limit)
        status = 400
    body = json.dumps({"type": "error", "error": {
        "type": _ERROR_TYPES.get(status, "api_error"), "message": message}}).encode("utf-8")
    return OpenAIBridgeResult(status=status, headers=dict(resp.getheaders()), body_chunks=iter([body]))


# ---- the response ----

def _events(resp) -> Iterator[Optional[dict]]:
    """Each decoded `data:` line; None for the closing [DONE]. Read line by
    line, as every chunk is one line of JSON — so CRLF or a missing blank line
    between events does not matter."""
    buffer = b""
    ended = False
    while not ended:
        try:
            chunk = resp.read1(CHUNK_READ_SIZE)
            ended = not chunk
        except http.client.IncompleteRead as exc:
            # Closed without the HTTP terminator. Whether the answer itself
            # was complete is for the caller to judge.
            chunk, ended = exc.partial, True
        buffer += chunk
        if ended:
            buffer += b"\n"
        while b"\n" in buffer:
            line, _, buffer = buffer.partition(b"\n")
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[len(b"data:"):].strip()
            if data == b"[DONE]":
                yield None
                return
            try:
                event = json.loads(data)
            except ValueError:
                continue
            if isinstance(event, dict):
                yield event


def _translated(conn, resp, fmt, profile_id: str, model: str) -> Iterator[bytes]:
    translator = fmt.response_stream()
    translator.model = model
    try:
        headers = {k.lower(): v for k, v in resp.getheaders()}
        done = False
        if "application/json" in headers.get("content-type", ""):
            # stream:true was ignored; the whole answer is one object.
            parsed = json.loads(resp.read())
            yield from translator.feed(parsed if isinstance(parsed, dict) else {"error": "unexpected response"})
        else:
            for event in _events(resp):
                if event is None:
                    done = True
                    break
                yield from translator.feed(event)
                if translator.failed:
                    return
        if done or translator.saw_finish:
            yield from translator.finish()
            if not translator.failed:
                _remember_replay(profile_id, model, *translator.replay_state())
        else:
            yield from translator.abort("the provider closed the connection before the response was complete")
    except Exception as exc:  # noqa: BLE001 - headers are sent; only an SSE error can still reach the client
        yield from translator.abort(f"upstream stream failed: {type(exc).__name__}: {exc}"[:500])
    finally:
        conn.close()
