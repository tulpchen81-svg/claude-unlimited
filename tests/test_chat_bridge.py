"""chat_bridge.py against a scripted server on loopback: real HTTP, no network."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from claude_unlimited import activity, chat_bridge, export_import, gpt_windows, openai_bridge, profiles
from claude_unlimited import gateway as gateway_module
from claude_unlimited.config import Pool, Profile, load_pool, save_pool


class Provider:
    """Answers each request with the next scripted (status, headers, body)."""

    def __init__(self):
        self.script: list[tuple] = []
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                outer.requests.append({"path": self.path, "headers": dict(self.headers), "body": json.loads(raw)})
                status, headers, body = outer.script.pop(0)
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def ok(self, *chunks, done=True, newline="\n"):
        body = "".join(f"data: {json.dumps(c)}{newline}{newline}" for c in chunks)
        if done:
            body += f"data: [DONE]{newline}{newline}"
        self.script.append((200, {"Content-Type": "text/event-stream"}, body.encode()))

    def fail(self, status, message, **headers):
        self.script.append((status, headers, json.dumps({"error": {"message": message}}).encode()))


@pytest.fixture
def provider():
    chat_bridge.forget_everything()
    p = Provider()
    yield p
    p.server.shutdown()
    p.server.server_close()
    chat_bridge.forget_everything()


def _profile(provider, **overrides) -> Profile:
    return Profile(**{**dict(id="p", name="Local", kind="codex", auth_mode="api_key", base_url=provider.url,
                             codex_model="vendor/model-x", wire_format="openai_chat_completions"), **overrides})


def _text(text="ok", finish="stop") -> dict:
    return {"choices": [{"delta": {"content": text}, "finish_reason": finish}]}


def _run(profile, **body):
    payload = {"model": "claude-opus-5", "max_tokens": 32000, "messages": [{"role": "user", "content": "hi"}], **body}
    result = openai_bridge.run(profile, "sk-test-key", json.dumps(payload).encode())
    return result.status, b"".join(result.body_chunks).decode()


def test_a_request_goes_out_plain_http_with_the_key_and_no_codex_identity(provider):
    provider.ok(_text("hello"), newline="\r\n")
    status, body = _run(_profile(provider))
    sent = provider.requests[0]
    assert status == 200 and '"hello"' in body and "message_stop" in body
    assert sent["path"] == "/v1/chat/completions"
    assert sent["body"]["model"] == "vendor/model-x"
    assert sent["headers"]["Authorization"] == "Bearer sk-test-key"
    assert "codex" not in json.dumps(sent["headers"]).lower()


def test_a_pasted_full_endpoint_is_not_doubled(provider):
    provider.ok(_text())
    _run(_profile(provider, base_url=provider.url + "/chat/completions"))
    assert provider.requests[0]["path"] == "/v1/chat/completions"


def test_a_refused_parameter_is_adjusted_once_and_remembered(provider):
    provider.fail(400, "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead.")
    provider.fail(400, "max_completion_tokens must be less than or equal to 8192")
    provider.ok(_text())
    provider.ok(_text())
    assert _run(_profile(provider))[0] == 200
    assert _run(_profile(provider))[0] == 200
    assert len(provider.requests) == 4
    for sent in provider.requests[2:]:
        assert sent["body"]["max_completion_tokens"] == 8192 and "max_tokens" not in sent["body"]


def test_an_unknown_optional_field_is_dropped(provider):
    provider.fail(422, "Extra inputs are not permitted: stream_options")
    provider.ok(_text())
    assert _run(_profile(provider))[0] == 200
    assert "stream_options" not in provider.requests[1]["body"]


def test_an_unrelated_refusal_is_returned_without_retrying(provider):
    provider.fail(400, "please stop sending nonsense")
    status, body = _run(_profile(provider), stop_sequences=["X"])
    assert status == 400 and len(provider.requests) == 1
    assert json.loads(body)["error"] == {"type": "invalid_request_error", "message": "please stop sending nonsense"}


def test_overflow_is_retried_without_the_reply_reservation_then_asks_to_compact(provider):
    message = "This model's maximum context length is 8192 tokens. However, you requested 40000 tokens."
    provider.fail(400, message)
    provider.fail(400, message)
    status, body = _run(_profile(provider))
    assert "max_tokens" not in provider.requests[1]["body"]
    assert status == 400
    assert json.loads(body)["error"]["message"] == "prompt is too long: 8193 tokens > 8192 maximum"


def test_a_rate_limit_keeps_its_status_and_retry_after(provider):
    provider.fail(429, "slow down", **{"Retry-After": "7"})
    result = openai_bridge.run(_profile(provider), "sk-test-key", b'{"messages": []}')
    assert result.status == 429
    assert {k.lower(): v for k, v in result.headers.items()}["retry-after"] == "7"


def test_a_cut_stream_is_an_error_but_a_missing_done_is_not(provider):
    provider.ok(_text("par", finish=None), done=False)
    assert "event: error" in _run(_profile(provider))[1]
    provider.ok(_text("whole"), done=False)
    assert "message_stop" in _run(_profile(provider))[1]


def test_a_server_that_ignores_streaming_still_works(provider):
    provider.script.append((200, {"Content-Type": "application/json"}, json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": "whole"}, "finish_reason": "stop"}]}).encode()))
    body = _run(_profile(provider))[1]
    assert '"whole"' in body and "message_stop" in body


def test_an_unreachable_server_is_a_bridge_error(provider):
    with pytest.raises(openai_bridge.OpenAIBridgeError):
        _run(_profile(provider, base_url="http://127.0.0.1:1/v1"))


def test_reasoning_is_replayed_only_after_the_endpoint_asks_for_it(provider):
    call = {"index": 0, "id": "call_abcdef", "function": {"name": "Read", "arguments": "{}"}}
    provider.ok({"choices": [{"delta": {"reasoning_content": "because"}}]},
                {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]})
    _run(_profile(provider))
    history = [{"role": "user", "content": "hi"},
               {"role": "assistant", "content": [{"type": "tool_use", "id": "call_abcdef", "name": "Read", "input": {}}]},
               {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_abcdef", "content": "x"}]}]
    provider.fail(400, "The `reasoning_content` in the thinking mode must be passed back to the API.")
    provider.ok(_text())
    assert _run(_profile(provider), messages=history)[0] == 200
    assert "reasoning_content" not in provider.requests[1]["body"]["messages"][1]
    assert provider.requests[2]["body"]["messages"][1]["reasoning_content"] == "because"


def test_a_call_gemini_did_not_make_gets_the_documented_placeholder():
    calls = [{"id": "a"}, {"id": "b"}]
    signed = [{"id": "c", "extra_content": {"google": {"thought_signature": "S"}}}, {"id": "d"}]
    chat_bridge._fill_missing_gemini_signatures([{"tool_calls": calls}, {"tool_calls": signed}, {"role": "user"}])
    assert "extra_content" in calls[0] and "extra_content" not in calls[1]
    assert signed[0]["extra_content"]["google"]["thought_signature"] == "S"


def test_a_small_window_caps_the_reply(provider):
    provider.ok(_text())
    _run(_profile(provider, context_window=32_000))
    assert provider.requests[0]["body"]["max_tokens"] == 8_000


# ---- the profile, and the capacity guard ----

@pytest.fixture
def tmp_home(monkeypatch, tmp_path):
    class Store:
        tokens: dict = {}
        def set_token(self, pid, token): self.tokens[pid] = token
        def get_token(self, pid): return self.tokens[pid]
        def has_token(self, pid): return pid in self.tokens
    store = Store()
    monkeypatch.setattr(profiles, "secret_store", store)
    monkeypatch.setattr(export_import, "secret_store", store)
    monkeypatch.setattr("claude_unlimited.config.APP_DIR", tmp_path)
    monkeypatch.setattr("claude_unlimited.config.CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(activity, "APP_DIR", tmp_path)
    monkeypatch.setattr(activity, "ACTIVITY_FILE", tmp_path / "activity.jsonl")


def _create(**overrides):
    return profiles.create_profile(**{**dict(
        name="Local", kind="codex", auth_mode="api_key", credential="sk-test-key", base_url="http://localhost:11434/v1",
        codex_model="qwen", wire_format="openai_chat_completions", context_window=32_000), **overrides})


def test_create_and_update_round_trip(tmp_home):
    created = _create()
    stored = load_pool().profiles[0]
    assert (stored.wire_format, stored.context_window) == ("openai_chat_completions", 32_000)
    profiles.update_profile(created.id, context_window=None, codex_model="other")
    assert load_pool().profiles[0].context_window is None


@pytest.mark.parametrize("bad", [
    {"base_url": None}, {"codex_model": None}, {"codex_model": " "}, {"wire_format": "nope"},
    {"wire_format": ["x"]}, {"context_window": "big"}, {"context_window": 10}, {"kind": "api"},
    {"wire_format": None},   # plain http stays refused for the Codex bridge itself
])
def test_what_is_refused(tmp_home, bad):
    with pytest.raises(profiles.ValidationError):
        _create(**bad)


def test_export_and_import_keep_both_fields(tmp_home):
    _create()
    bundle = export_import.build_export_bundle(include_profiles=True, include_settings=False,
                                               include_activity=False, passphrase="a passphrase")
    save_pool(Pool(profiles=[]))
    export_import.apply_import(export_import.import_bundle(bundle, "a passphrase"), import_profiles=True, import_settings=False)
    stored = load_pool().profiles[0]
    assert (stored.wire_format, stored.context_window) == ("openai_chat_completions", 32_000)


def test_the_guard_sizes_a_small_window_that_the_gpt_floor_would_wave_through(provider):
    small = _profile(provider, context_window=32_000)
    budget = gpt_windows.window_for_profile("m", small).budget
    assert 0 < budget < 32_000
    body = json.dumps({"model": "claude-opus-5", "messages": [{"role": "user", "content": "x" * 150_000}]}).encode()
    assert len(body) < gpt_windows.CERTAINLY_FITS_BYTES
    guard = gateway_module._request_guard(body, None, Pool(profiles=[small]))
    assert guard.fit.over_capacity == frozenset({"p"})
    assert gateway_module._request_guard(b"{}", None, Pool(profiles=[small])) is None


def test_an_unset_window_is_reported_as_an_assumption(provider):
    info = gpt_windows.window_for_profile("m", _profile(provider))
    assert info.window == gpt_windows.CHAT_DEFAULT_WINDOW and info.assumed


def test_a_request_through_the_gateway_is_served(provider, tmp_home, monkeypatch):
    profiles.create_profile(name="Local", kind="codex", auth_mode="api_key", credential="sk-test-key",
                            base_url=provider.url, codex_model="qwen", wire_format="openai_chat_completions")
    monkeypatch.setattr(gateway_module, "secret_store", profiles.secret_store)
    provider.ok(_text("served"))
    result = gateway_module.Gateway().handle(
        "POST", "/v1/messages", {}, json.dumps({"model": "claude-opus-5", "stream": True, "messages": []}).encode())
    assert result.status == 200 and b'"served"' in b"".join(result.body_chunks)


def test_a_pinned_session_labels_every_tier_with_the_one_model(monkeypatch):
    import os
    from claude_unlimited import cli
    for name in list(os.environ):
        if name.startswith("ANTHROPIC_DEFAULT_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    cli._apply_model_labels(Profile(id="p", name="Local", kind="codex", codex_model="qwen",
                                    wire_format="openai_chat_completions"))
    labels = {v for k, v in os.environ.items() if k.startswith("ANTHROPIC_DEFAULT_") and k.endswith("_MODEL_NAME")}
    assert labels == {"qwen"}
