from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import random
import threading
import time
from typing import Any, Optional

from treepo.llm.json_records import TokenUsage

ChatMessage = Mapping[str, str]

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class ChatCompletionResult:
    """Structured result of one OpenAI-compatible chat completion call."""

    text: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: str = ""
    finish_reason: str | None = None
    response_id: str | None = None
    latency_ms: float = 0.0
    base_url: str = ""
    attempt: int = 1


def render_chat_payload(
    *,
    model: str,
    messages: Sequence[ChatMessage],
    temperature: float = 0.0,
    max_tokens: int = 16,
) -> dict[str, object]:
    return {
        "model": str(model),
        "messages": [dict(message) for message in messages],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }


def _endpoint_url(base_url: str, suffix: str) -> str:
    clean = str(base_url or "").strip().rstrip("/")
    if clean.endswith("/v1"):
        return f"{clean}/{suffix}"
    return f"{clean}/v1/{suffix}"


class OpenAICompatibleChatClient:
    """Thread-safe requests-based client for OpenAI-compatible chat endpoints.

    Supports multi-endpoint round-robin (``api_bases``), thread-local
    ``requests.Session`` connection pooling with ``HTTPAdapter``, locked model
    discovery, bounded jittered retry/backoff on transient HTTP/network/empty
    responses, ``default_extra_body`` forwarding, and cumulative + peak
    :class:`~treepo.llm.json_records.TokenUsage` accounting.
    """

    def __init__(
        self,
        *,
        api_base: Optional[str] = None,
        api_bases: Optional[Sequence[str]] = None,
        model: Optional[str] = None,
        api_key: str = "EMPTY",
        timeout_seconds: float = 120.0,
        session: Optional[Any] = None,
        verify_model: bool = True,
        default_temperature: float = 0.0,
        default_max_tokens: int = 16,
        default_extra_body: Optional[Mapping[str, Any]] = None,
        max_retries: int = 3,
        retry_backoff_seconds: float = 0.5,
        retry_on_empty: bool = True,
        pool_size: int = 32,
    ) -> None:
        raw_bases: list[str] = []
        if api_bases is not None:
            for item in api_bases:
                clean = str(item or "").strip().rstrip("/")
                if clean:
                    raw_bases.append(clean)
        if not raw_bases and api_base is not None:
            clean = str(api_base or "").strip().rstrip("/")
            if clean:
                raw_bases.append(clean)
        if not raw_bases:
            raise ValueError("OpenAI-compatible chat client requires api_base or api_bases")

        self.api_bases: tuple[str, ...] = tuple(raw_bases)
        self.api_base: str = self.api_bases[0]
        self.model = None if model is None else str(model)
        self.api_key = api_key or "EMPTY"
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self._session = session
        self.verify_model = bool(verify_model)
        self.default_temperature = float(default_temperature)
        self.default_max_tokens = int(default_max_tokens)
        self.default_extra_body: dict[str, Any] = dict(default_extra_body or {})
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self.retry_on_empty = bool(retry_on_empty)
        self.pool_size = max(1, int(pool_size))

        self._model_verified = False
        self._model_lock = threading.Lock()
        self._resolved_models: dict[str, str] = {}
        self._rr_lock = threading.Lock()
        self._rr_index = 0
        self._thread_local = threading.local()
        self._usage_lock = threading.Lock()
        self._usage_totals: dict[str, Any] = _empty_usage_totals()

    @property
    def chat_completions_url(self) -> str:
        return _endpoint_url(self.api_base, "chat/completions")

    @property
    def models_url(self) -> str:
        return _endpoint_url(self.api_base, "models")

    def _next_api_base(self) -> str:
        if len(self.api_bases) == 1:
            return self.api_bases[0]
        with self._rr_lock:
            base = self.api_bases[self._rr_index % len(self.api_bases)]
            self._rr_index += 1
            return base

    def _requests(self) -> Any:
        if self._session is not None:
            return self._session
        cached = getattr(self._thread_local, "session", None)
        if cached is not None:
            return cached
        import requests
        from requests.adapters import HTTPAdapter

        sess = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=self.pool_size,
            pool_maxsize=self.pool_size,
        )
        sess.mount("http://", adapter)
        sess.mount("https://", adapter)
        self._thread_local.session = sess
        return sess

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def resolve_model(self, *, base_url: Optional[str] = None) -> str:
        target_base = str(base_url or self.api_base).rstrip("/")
        cached = self._resolved_models.get(target_base)
        if cached is not None:
            return cached
        if self.model and not self.verify_model:
            resolved = str(self.model)
            self._resolved_models[target_base] = resolved
            return resolved
        if self.model and self._model_verified and target_base == self.api_base:
            self._resolved_models[target_base] = self.model
            return self.model

        with self._model_lock:
            cached = self._resolved_models.get(target_base)
            if cached is not None:
                return cached
            if self.model and not self.verify_model:
                resolved = str(self.model)
                self._resolved_models[target_base] = resolved
                return resolved

            response = self._requests().get(
                _endpoint_url(target_base, "models"),
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            data = payload.get("data", [])
            if not data:
                raise RuntimeError("Chat endpoint returned no models")

            served_ids: list[str] = []
            for row in data:
                model_id = str(row.get("id", "")).strip()
                if model_id:
                    served_ids.append(model_id)
            if not served_ids:
                raise RuntimeError("Chat endpoint returned empty model ids")

            if self.model:
                requested = str(self.model).strip()
                if requested in served_ids:
                    resolved = requested
                elif len(served_ids) == 1:
                    resolved = served_ids[0]
                    self.model = resolved
                else:
                    raise RuntimeError(
                        "Requested chat model id not served by endpoint. "
                        f"requested={requested!r} served={served_ids!r}"
                    )
            else:
                resolved = served_ids[0]
                self.model = resolved

            self._resolved_models[target_base] = resolved
            self._model_verified = True
            return resolved

    def _merge_extra_body(self, extra_body: Optional[Mapping[str, Any]]) -> dict[str, Any]:
        merged = dict(self.default_extra_body)
        if extra_body:
            for key, value in dict(extra_body).items():
                if (
                    key == "chat_template_kwargs"
                    and isinstance(value, Mapping)
                    and isinstance(merged.get(key), Mapping)
                ):
                    nested = dict(merged[key])
                    nested.update(dict(value))
                    merged[key] = nested
                else:
                    merged[key] = value
        return merged

    def complete_chat_result(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
    ) -> ChatCompletionResult:
        merged_extra = self._merge_extra_body(extra_body)
        max_attempts = 1 + self.max_retries
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            base_url = self._next_api_base()
            url = _endpoint_url(base_url, "chat/completions")
            resolved_model = str(model or self.resolve_model(base_url=base_url))
            payload = render_chat_payload(
                model=resolved_model,
                messages=messages,
                temperature=(
                    self.default_temperature if temperature is None else float(temperature)
                ),
                max_tokens=(
                    self.default_max_tokens if max_tokens is None else int(max_tokens)
                ),
            )
            if merged_extra:
                payload.update(merged_extra)

            started = time.perf_counter()
            try:
                response = self._requests().post(
                    url,
                    headers=self._headers(),
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                status_code = getattr(response, "status_code", None)
                if isinstance(status_code, int) and status_code in _RETRYABLE_STATUS_CODES:
                    raise _RetryableHTTPError(
                        f"Retryable HTTP {status_code} from {url}",
                        status_code=status_code,
                    )
                response.raise_for_status()
                body = response.json()
                text, finish_reason, response_id, resp_model, usage = _parse_chat_response(
                    body, fallback_model=resolved_model
                )
                if self.retry_on_empty and not text.strip():
                    raise _EmptyCompletionError(
                        f"Chat endpoint returned empty completion text (attempt {attempt})"
                    )
                latency_ms = (time.perf_counter() - started) * 1000.0
                self._record_success(usage=usage, latency_ms=latency_ms)
                return ChatCompletionResult(
                    text=text,
                    usage=usage,
                    model=resp_model,
                    finish_reason=finish_reason,
                    response_id=response_id,
                    latency_ms=latency_ms,
                    base_url=base_url,
                    attempt=attempt,
                )
            except Exception as exc:
                last_exc = exc
                if not _is_retryable_exception(exc) or attempt >= max_attempts:
                    raise
                self._record_retry()
                if self.retry_backoff_seconds > 0.0:
                    delay = self.retry_backoff_seconds * (2 ** (attempt - 1)) * random.uniform(
                        0.5, 1.0
                    )
                    time.sleep(delay)

        assert last_exc is not None  # pragma: no cover
        raise last_exc  # pragma: no cover

    def complete_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
    ) -> str:
        return self.complete_chat_result(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
        ).text

    def predict_text(self, *, messages: Sequence[ChatMessage], config: Any = None, **_: Any) -> str:
        temperature = getattr(config, "temperature", self.default_temperature)
        max_tokens = getattr(config, "max_tokens", self.default_max_tokens)
        return self.complete_chat(messages, temperature=temperature, max_tokens=max_tokens)

    def _record_success(self, *, usage: TokenUsage, latency_ms: float) -> None:
        with self._usage_lock:
            totals = self._usage_totals
            totals["calls"] += 1
            totals["prompt_tokens"] += int(usage.input_tokens)
            totals["completion_tokens"] += int(usage.output_tokens)
            totals["total_tokens"] += int(usage.total_tokens or 0)
            totals["cached_input_tokens"] += int(usage.cached_input_tokens)
            totals["cache_write_input_tokens"] += int(usage.cache_write_input_tokens)
            totals["reasoning_tokens"] += int(usage.reasoning_tokens)
            totals["peak_prompt_tokens"] = max(
                int(totals["peak_prompt_tokens"]), int(usage.input_tokens)
            )
            totals["peak_total_tokens"] = max(
                int(totals["peak_total_tokens"]), int(usage.total_tokens or 0)
            )
            totals["total_latency_ms"] += float(latency_ms)

    def _record_retry(self) -> None:
        with self._usage_lock:
            self._usage_totals["retries"] += 1

    def record_meta_refusal_retry(self, count: int = 1) -> None:
        with self._usage_lock:
            self._usage_totals["meta_refusal_retries"] += max(0, int(count))

    def usage_summary(self) -> dict[str, Any]:
        with self._usage_lock:
            return dict(self._usage_totals)

    def reset_usage(self) -> None:
        with self._usage_lock:
            self._usage_totals = _empty_usage_totals()


class _RetryableHTTPError(RuntimeError):
    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


class _EmptyCompletionError(RuntimeError):
    pass


def _is_retryable_exception(exc: Exception) -> bool:
    if isinstance(exc, (_RetryableHTTPError, _EmptyCompletionError, TimeoutError, ConnectionError)):
        return True
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int):
        return status_code in _RETRYABLE_STATUS_CODES
    # Match requests.RequestException without importing requests at top level.
    exc_module = type(exc).__module__ or ""
    if exc_module.startswith("requests") or exc_module.startswith("urllib3"):
        return True
    return False


def _empty_usage_totals() -> dict[str, Any]:
    return {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_input_tokens": 0,
        "reasoning_tokens": 0,
        "peak_prompt_tokens": 0,
        "peak_total_tokens": 0,
        "retries": 0,
        "meta_refusal_retries": 0,
        "total_latency_ms": 0.0,
    }


def build_chat_client(
    engine: str = "openai_compatible",
    *,
    api_base: Optional[str] = None,
    api_bases: Optional[Sequence[str]] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: str = "EMPTY",
    timeout_seconds: float = 120.0,
    session: Optional[Any] = None,
    verify_model: bool = True,
    default_temperature: float = 0.0,
    default_max_tokens: int = 16,
    default_extra_body: Optional[Mapping[str, Any]] = None,
    max_retries: int = 3,
    retry_backoff_seconds: float = 0.5,
    retry_on_empty: bool = True,
    pool_size: int = 32,
) -> OpenAICompatibleChatClient:
    """Build a chat client for an OpenAI-compatible endpoint."""

    engine_name = str(getattr(engine, "value", engine) or "openai_compatible")
    engine_name = engine_name.strip().lower().replace("-", "_")
    if engine_name not in {"openai", "openai_compatible", "vllm", "sglang"}:
        raise ValueError(f"Unsupported chat engine {engine_name!r}")
    resolved_bases = tuple(str(b).strip() for b in (api_bases or ()) if str(b or "").strip())
    resolved_base = str(api_base or base_url or "").strip() or None
    if not resolved_base and not resolved_bases:
        raise ValueError(f"Chat engine {engine_name!r} requires api_base/base_url or api_bases.")
    return OpenAICompatibleChatClient(
        api_base=resolved_base,
        api_bases=resolved_bases or None,
        model=model,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        session=session,
        verify_model=verify_model,
        default_temperature=default_temperature,
        default_max_tokens=default_max_tokens,
        default_extra_body=default_extra_body,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
        retry_on_empty=retry_on_empty,
        pool_size=pool_size,
    )


def _parse_chat_response(
    payload: Mapping[str, Any],
    *,
    fallback_model: str,
) -> tuple[str, str | None, str | None, str, TokenUsage]:
    text = _chat_completion_text(payload)
    choices = payload.get("choices")
    first = choices[0] if isinstance(choices, Sequence) and choices else {}
    finish_reason = (
        None
        if not isinstance(first, Mapping) or first.get("finish_reason") is None
        else str(first.get("finish_reason"))
    )
    response_id = None if payload.get("id") is None else str(payload.get("id"))
    resp_model = str(payload.get("model") or fallback_model)
    raw_usage = payload.get("usage")
    usage = TokenUsage.from_value(raw_usage) if isinstance(raw_usage, Mapping) else TokenUsage()
    return text, finish_reason, response_id, resp_model, usage


def _chat_completion_text(payload: Mapping[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, Sequence) or not choices:
        raise RuntimeError("Chat completion response did not contain choices")
    first = choices[0]
    if not isinstance(first, Mapping):
        raise RuntimeError("Chat completion choice is not a mapping")
    message = first.get("message")
    if isinstance(message, Mapping):
        content = message.get("content")
        return _content_to_text(content)
    if "text" in first:
        return _content_to_text(first.get("text"))
    raise RuntimeError("Chat completion choice did not contain message.content")


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                text = item.get("text")
                if text is not None:
                    parts.append(str(text))
            elif item is not None:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


__all__ = [
    "ChatCompletionResult",
    "ChatMessage",
    "OpenAICompatibleChatClient",
    "build_chat_client",
    "render_chat_payload",
]
