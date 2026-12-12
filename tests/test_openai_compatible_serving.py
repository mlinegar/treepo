"""Mock OpenAI HTTP server tests for OpenAICompatibleChatClient serving features."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any

import pytest

from treepo.llm import ChatCompletionResult, OpenAICompatibleChatClient, build_chat_client


class _MockServer:
    """Thread-safe local OpenAI-compatible mock HTTP server on an ephemeral port."""

    def __init__(self, responder, *, models_delay_s: float = 0.0, model_id: str = "mock-model") -> None:
        self.responder = responder
        self.models_delay_s = float(models_delay_s)
        self.model_id = str(model_id)
        self.lock = threading.Lock()
        self.model_requests = 0
        self.chat_requests: list[dict[str, Any]] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return None

            def do_GET(self) -> None:  # noqa: N802
                if self.path.endswith("/models"):
                    if outer.models_delay_s > 0.0:
                        time.sleep(outer.models_delay_s)
                    with outer.lock:
                        outer.model_requests += 1
                    body = json.dumps({"data": [{"id": outer.model_id}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw) if raw else {}
                with outer.lock:
                    call_idx = len(outer.chat_requests)
                    outer.chat_requests.append(payload)
                status, response_body = outer.responder(payload, call_idx)
                body = json.dumps(response_body).encode("utf-8")
                self.send_response(int(status))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "_MockServer":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def _chat_ok(
    content: str,
    *,
    prompt_tokens: int = 10,
    completion_tokens: int = 4,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
    model: str = "mock-model",
) -> tuple[int, dict[str, Any]]:
    return (
        200,
        {
            "id": "chatcmpl-test",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        },
    )


def test_multiport_round_robin_locked_model_discovery_and_usage_accounting() -> None:
    def responder_a(payload: dict[str, Any], idx: int):
        return _chat_ok(
            f"portA:{idx}",
            prompt_tokens=20 + (idx % 5),
            completion_tokens=7,
            cached_tokens=3,
            reasoning_tokens=2,
        )

    def responder_b(payload: dict[str, Any], idx: int):
        return _chat_ok(
            f"portB:{idx}",
            prompt_tokens=40 + (idx % 5),
            completion_tokens=9,
            cached_tokens=5,
            reasoning_tokens=4,
        )

    with (
        _MockServer(responder_a, models_delay_s=0.015) as srv_a,
        _MockServer(responder_b, models_delay_s=0.015) as srv_b,
    ):
        client = OpenAICompatibleChatClient(
            api_bases=[srv_a.base_url, srv_b.base_url],
            model=None,
            verify_model=True,
            max_retries=2,
            retry_backoff_seconds=0.005,
            pool_size=24,
        )

        def _call(i: int) -> ChatCompletionResult:
            return client.complete_chat_result(
                [{"role": "user", "content": f"msg {i}"}],
                temperature=0.0,
                max_tokens=16,
            )

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(_call, range(32)))

        assert len(results) == 32
        # Locked double-checked discovery resolves /v1/models exactly once per port.
        assert srv_a.model_requests == 1
        assert srv_b.model_requests == 1
        # Exact round-robin splits 32 requests 16 / 16 across the two endpoints.
        assert len(srv_a.chat_requests) == 16
        assert len(srv_b.chat_requests) == 16

        summary = client.usage_summary()
        assert summary["calls"] == 32
        assert summary["retries"] == 0
        assert summary["cached_input_tokens"] == 16 * 3 + 16 * 5
        assert summary["reasoning_tokens"] == 16 * 2 + 16 * 4
        assert summary["completion_tokens"] == 16 * 7 + 16 * 9
        assert summary["peak_prompt_tokens"] == 44
        assert summary["total_tokens"] == summary["prompt_tokens"] + summary["completion_tokens"]

        client.reset_usage()
        reset = client.usage_summary()
        assert reset["calls"] == 0
        assert reset["total_tokens"] == 0
        assert reset["peak_prompt_tokens"] == 0


def test_transient_retry_429_503_and_empty_content_recovery() -> None:
    attempt_counter = {"n": 0}
    lock = threading.Lock()

    def responder(_payload: dict[str, Any], _idx: int):
        with lock:
            attempt_counter["n"] += 1
            n = attempt_counter["n"]
        if n == 1:
            return 429, {"error": "rate_limited"}
        if n == 2:
            return 503, {"error": "service_unavailable"}
        if n == 3:
            return _chat_ok("   ", prompt_tokens=11, completion_tokens=0)
        return _chat_ok(
            "recovered output",
            prompt_tokens=31,
            completion_tokens=9,
            cached_tokens=5,
            reasoning_tokens=4,
        )

    with _MockServer(responder) as srv:
        client = OpenAICompatibleChatClient(
            api_base=srv.base_url,
            model="mock-model",
            max_retries=4,
            retry_backoff_seconds=0.005,
            retry_on_empty=True,
        )
        res = client.complete_chat_result([{"role": "user", "content": "ping"}])
        assert res.text == "recovered output"
        assert res.attempt == 4
        assert res.usage.input_tokens == 31
        assert res.usage.output_tokens == 9
        assert res.usage.cached_input_tokens == 5
        assert res.usage.reasoning_tokens == 4
        summary = client.usage_summary()
        assert summary["calls"] == 1
        assert summary["retries"] == 3


def test_exhausted_retries_and_non_retryable_http_fail_loudly() -> None:
    def always_503(_payload: dict[str, Any], _idx: int):
        return 503, {"error": "still_down"}

    def always_400(_payload: dict[str, Any], _idx: int):
        return 400, {"error": "bad_request"}

    with _MockServer(always_503) as srv_503, _MockServer(always_400) as srv_400:
        client_503 = OpenAICompatibleChatClient(
            api_base=srv_503.base_url,
            model="mock-model",
            max_retries=3,
            retry_backoff_seconds=0.002,
        )
        with pytest.raises(RuntimeError, match="503"):
            client_503.complete_chat_result([{"role": "user", "content": "fail"}])
        assert len(srv_503.chat_requests) == 4
        assert client_503.usage_summary()["retries"] == 3
        assert client_503.usage_summary()["calls"] == 0

        client_400 = OpenAICompatibleChatClient(
            api_base=srv_400.base_url,
            model="mock-model",
            max_retries=3,
            retry_backoff_seconds=0.002,
        )
        with pytest.raises(Exception):
            client_400.complete_chat_result([{"role": "user", "content": "bad"}])
        assert len(srv_400.chat_requests) == 1
        assert client_400.usage_summary()["retries"] == 0


def test_default_extra_body_and_per_call_extra_body_wire_merge() -> None:
    def responder(_payload: dict[str, Any], _idx: int):
        return _chat_ok("ok")

    with _MockServer(responder) as srv:
        client = build_chat_client(
            api_bases=[srv.base_url],
            model="mock-model",
            default_extra_body={
                "seed": 0,
                "chat_template_kwargs": {"enable_thinking": False, "custom_flag": 1},
            },
            max_retries=1,
            retry_backoff_seconds=0.001,
        )
        text = client.complete_chat(
            [{"role": "user", "content": "check wire"}],
            extra_body={
                "presence_penalty": 0.1,
                "chat_template_kwargs": {"extra_nested": True},
            },
        )
        assert text == "ok"
        assert len(srv.chat_requests) == 1
        wire = srv.chat_requests[0]
        assert wire["seed"] == 0
        assert wire["presence_penalty"] == pytest.approx(0.1)
        assert wire["chat_template_kwargs"] == {
            "enable_thinking": False,
            "custom_flag": 1,
            "extra_nested": True,
        }


def test_injected_session_preserved_without_real_network() -> None:
    class _FakeResp:
        status_code = 200

        def __init__(self, body: dict[str, Any]) -> None:
            self._body = body

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return dict(self._body)

    class _FakeSession:
        def __init__(self) -> None:
            self.posts: list[dict[str, Any]] = []

        def get(self, url: str, **_kwargs: Any) -> _FakeResp:
            assert url.endswith("/v1/models")
            return _FakeResp({"data": [{"id": "stub-model"}]})

        def post(self, url: str, *, json: dict[str, Any], **_kwargs: Any) -> _FakeResp:
            self.posts.append({"url": url, "json": json})
            return _FakeResp(_chat_ok("from-session", model="stub-model")[1])

    sess = _FakeSession()
    client = OpenAICompatibleChatClient(
        api_base="http://unused.invalid:9999/v1",
        model="stub-model",
        session=sess,
        verify_model=True,
    )
    assert client.complete_chat([{"role": "user", "content": "hi"}]) == "from-session"
    assert len(sess.posts) == 1
