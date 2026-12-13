"""Shared offline OpenAI-compatible HTTP mock and CLI helpers for tutorials.

Every LLM-backed tutorial in ``examples/tutorials/`` runs out-of-the-box in
under three seconds with zero GPU or external API credentials by starting a
localhost ``ThreadingHTTPServer`` implementing ``GET /v1/models`` and
``POST /v1/chat/completions``.

Pass ``--api-base http://localhost:8000/v1 --model <served-model>`` to any
LLM tutorial to switch seamlessly to a live vLLM, SGLang, or hosted
OpenAI-compatible server without changing a line of code.
"""

from __future__ import annotations

import argparse
import json
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ResponderFn = Callable[[dict[str, Any], int], tuple[int, dict[str, Any]]]


def approx_tokens(text: str) -> int:
    """Rough whitespace/character token estimate for deterministic mock usage."""

    clean = str(text or "")
    if not clean:
        return 1
    return max(1, (len(clean) + 3) // 4)


def ok_completion(
    content: str,
    *,
    model: str = "mock-ctree-7b",
    prompt_tokens: int = 24,
    completion_tokens: int | None = None,
    cached_tokens: int = 4,
) -> tuple[int, dict[str, Any]]:
    """Build a standard OpenAI ``/v1/chat/completions`` JSON response."""

    c_toks = approx_tokens(content) if completion_tokens is None else int(completion_tokens)
    p_toks = max(1, int(prompt_tokens))
    return (
        200,
        {
            "id": "chatcmpl-treepo-tutorial",
            "object": "chat.completion",
            "model": str(model),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": str(content)},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "total_tokens": p_toks + c_toks,
                "prompt_tokens_details": {"cached_tokens": min(p_toks, int(cached_tokens))},
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        },
    )


class MockOpenAIServer:
    """Thread-safe local OpenAI-compatible HTTP server for offline tutorials."""

    def __init__(self, responder: ResponderFn, *, model_id: str = "mock-ctree-7b") -> None:
        self.responder = responder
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
        self.port = int(self._server.server_address[1])
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> "MockOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def add_llm_endpoint_args(
    parser: argparse.ArgumentParser,
    *,
    default_model: str = "mock-ctree-7b",
    default_concurrency: int = 4,
) -> None:
    """Attach standard OpenAI-compatible serving flags to a tutorial CLI."""

    parser.add_argument(
        "--api-base",
        type=str,
        default=None,
        help=(
            "Live OpenAI-compatible /v1 endpoint (e.g., http://localhost:8000/v1 for vLLM "
            "or SGLang). Omit to run against the built-in offline localhost mock server."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default=default_model,
        help="Served model identifier matching /v1/models.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="EMPTY",
        help="Bearer API key for the OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=default_concurrency,
        help="Maximum concurrent LLM calls in execute_llm_trees DAG pool.",
    )


@contextmanager
def open_llm_endpoint(
    args: argparse.Namespace,
    *,
    responder: ResponderFn,
) -> Iterator[tuple[str, str, str, bool, MockOpenAIServer | None]]:
    """Yield ``(api_base, model, api_key, is_offline, server)`` for live or mock runs."""

    if args.api_base:
        yield str(args.api_base), str(args.model), str(args.api_key), False, None
        return
    with MockOpenAIServer(responder, model_id=str(args.model)) as server:
        yield server.base_url, server.model_id, str(args.api_key), True, server


def write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write a formatted UTF-8 JSON artifact and return its path."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
