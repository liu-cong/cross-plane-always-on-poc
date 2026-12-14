"""Deterministic idempotency & mid-LLM suspend replay-retry hook for single-actor harnesses.

Integrates cleanly into:
  1. Hermes (`sitecustomize.py` / `httpx.Client` & `httpx.AsyncClient`), via
     `CPORetryTransport`, `AsyncCPORetryTransport`, or `install_httpx_cpo_hook()`.
  2. OpenCode (`adapter.py` `:8082` loopback proxy) and `mock_actor.py`, via
     `aiohttp_post_with_cpo_retry()`.

How single-actor mid-LLM suspension works without duplicate inference:
  - Every outbound `POST /v1/chat/completions` (or `/v1/responses`) is stamped with
    a deterministic `X-Agent-Call-Id: <session_id>:<turn_seq>:<call_seq>` plus
    `X-Session-Id` and `X-Actor-Name`.
  - When Agent Substrate's `SuspendActor` checkpoints the sandbox mid-LLM-call,
    `atunnel` severs outbound TCP sockets (`RemoteProtocolError`, `ReadError`,
    `ConnectError`, `ConnectionResetError`, `ServerDisconnectedError`), OR CPO
    returns HTTP `503` with `X-CPO-Suspended: true`.
  - Once the actor wakes (via CPO prewarm or resume), this hook transparently
    retries the identical request body with the identical `X-Agent-Call-Id` using
    bounded exponential backoff and receives CPO's stored `200 OK` response
    (`X-CPO-Replay-Hit: true`) in < 2 ms with zero duplicate upstream LLM calls.
  - Non-suspend HTTP errors (`4xx`, `500`, plain `503` without `X-CPO-Suspended`)
    fail hard immediately with zero retries.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import contextlib
import contextvars
from dataclasses import dataclass
import functools
import json
import math
import os
import re
import socket
import threading
import time
from typing import Any
import urllib.parse

import httpx

try:
    import aiohttp  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional when only httpx is installed
    aiohttp = None  # type: ignore[assignment]

_SAFE_HEADER_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_COMPLETION_PATH_SUFFIXES = ("/chat/completions", "/responses")

HEADER_AGENT_CALL_ID = "X-Agent-Call-Id"
HEADER_SESSION_ID = "X-Session-Id"
HEADER_ACTOR_NAME = "X-Actor-Name"
HEADER_CPO_SUSPENDED = "X-CPO-Suspended"
HEADER_CPO_REPLAY_HIT = "X-CPO-Replay-Hit"


class CPORetryValidationError(ValueError):
    """Raised when CPO retry configuration or header inputs fail boundary validation."""


def validate_header_token(value: str, *, field_name: str) -> str:
    """Validate an outbound HTTP header token at the system boundary."""
    if not isinstance(value, str):
        raise CPORetryValidationError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not cleaned or not _SAFE_HEADER_TOKEN_RE.fullmatch(cleaned):
        raise CPORetryValidationError(
            f"Invalid {field_name}: must match ^[A-Za-z0-9._:-]{{1,128}}$, got {value!r}"
        )
    return cleaned


def format_agent_call_id(session_id: str, turn_seq: int, call_seq: int) -> str:
    """Construct a deterministic `X-Agent-Call-Id` (`<session_id>:<turn_seq>:<call_seq>`)."""
    clean_sid = validate_header_token(session_id, field_name="session_id")
    if isinstance(turn_seq, bool) or not isinstance(turn_seq, int) or turn_seq < 1:
        raise CPORetryValidationError(f"turn_seq must be an integer >= 1, got {turn_seq!r}")
    if isinstance(call_seq, bool) or not isinstance(call_seq, int) or call_seq < 1:
        raise CPORetryValidationError(f"call_seq must be an integer >= 1, got {call_seq!r}")
    call_id = f"{clean_sid}:{turn_seq}:{call_seq}"
    if len(call_id) > 128:
        raise CPORetryValidationError(
            f"Generated X-Agent-Call-Id exceeds 128 chars: {len(call_id)}"
        )
    return call_id


@dataclass(frozen=True)
class CPORetryConfig:
    """Immutable boundary-validated configuration for mid-LLM suspend retries."""

    enabled: bool = True
    actor_name: str = ""
    model_base_url: str = ""
    max_retries: int = 8
    initial_backoff_seconds: float = 0.05
    max_backoff_seconds: float = 2.0
    backoff_multiplier: float = 1.6
    max_total_wait_seconds: float = 120.0

    def __post_init__(self) -> None:
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise CPORetryValidationError(
                f"max_retries must be an integer >= 0, got {self.max_retries!r}"
            )
        if not math.isfinite(self.initial_backoff_seconds) or self.initial_backoff_seconds < 0:
            raise CPORetryValidationError(
                f"initial_backoff_seconds must be finite and >= 0, got {self.initial_backoff_seconds!r}"
            )
        if not math.isfinite(self.max_backoff_seconds) or self.max_backoff_seconds < self.initial_backoff_seconds:
            raise CPORetryValidationError(
                f"max_backoff_seconds must be >= initial_backoff_seconds, got {self.max_backoff_seconds!r}"
            )
        if not math.isfinite(self.backoff_multiplier) or self.backoff_multiplier < 1.0:
            raise CPORetryValidationError(
                f"backoff_multiplier must be finite and >= 1.0, got {self.backoff_multiplier!r}"
            )
        if not math.isfinite(self.max_total_wait_seconds) or self.max_total_wait_seconds <= 0:
            raise CPORetryValidationError(
                f"max_total_wait_seconds must be finite and > 0, got {self.max_total_wait_seconds!r}"
            )
        if self.actor_name:
            validate_header_token(self.actor_name, field_name="actor_name")
        if self.model_base_url:
            parsed = urllib.parse.urlsplit(self.model_base_url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise CPORetryValidationError(
                    f"Invalid model_base_url: {self.model_base_url!r}"
                )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "CPORetryConfig":
        src = os.environ if env is None else env

        def _parse_bool(key: str, default: bool) -> bool:
            raw = (src.get(key) or "").strip().lower()
            if not raw:
                return default
            if raw in ("1", "true", "yes", "on"):
                return True
            if raw in ("0", "false", "no", "off"):
                return False
            raise CPORetryValidationError(f"{key} must be boolean, got {raw!r}")

        def _parse_int(key: str, default: int) -> int:
            raw = (src.get(key) or "").strip()
            if not raw:
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise CPORetryValidationError(f"{key} must be an integer, got {raw!r}") from exc

        def _parse_float(key: str, default: float) -> float:
            raw = (src.get(key) or "").strip()
            if not raw:
                return default
            try:
                val = float(raw)
            except ValueError as exc:
                raise CPORetryValidationError(f"{key} must be a number, got {raw!r}") from exc
            if not math.isfinite(val):
                raise CPORetryValidationError(f"{key} must be finite, got {raw!r}")
            return val

        raw_actor = (src.get("ACTOR_NAME") or src.get("HOSTNAME") or "").strip()
        if raw_actor and not _SAFE_HEADER_TOKEN_RE.fullmatch(raw_actor):
            raw_actor = ""
        model_url = (src.get("MODEL_BASE_URL") or src.get("CPO_URL") or "").strip()

        return cls(
            enabled=_parse_bool("CPO_RETRY_ENABLED", True),
            actor_name=raw_actor,
            model_base_url=model_url,
            max_retries=_parse_int("CPO_RETRY_MAX_ATTEMPTS", 8),
            initial_backoff_seconds=_parse_float("CPO_RETRY_INITIAL_BACKOFF_S", 0.05),
            max_backoff_seconds=_parse_float("CPO_RETRY_MAX_BACKOFF_S", 2.0),
            backoff_multiplier=_parse_float("CPO_RETRY_BACKOFF_MULTIPLIER", 1.6),
            max_total_wait_seconds=_parse_float("CPO_RETRY_MAX_WAIT_S", 120.0),
        )


@dataclass
class _TurnCallContext:
    session_id: str
    turn_seq: int
    actor_name: str
    next_call_seq: int = 0


_CURRENT_TURN_CTX: contextvars.ContextVar[_TurnCallContext | None] = (
    contextvars.ContextVar("cpo_current_turn_ctx", default=None)
)


class CallIdSequence:
    """Thread-safe, context-aware deterministic `X-Agent-Call-Id` sequencer."""

    def __init__(self, *, default_actor_name: str = "") -> None:
        if default_actor_name:
            validate_header_token(default_actor_name, field_name="default_actor_name")
        self._default_actor_name = default_actor_name
        self._lock = threading.Lock()
        self._session_turns: dict[str, int] = {}
        self._fallback_turn_seq = 0

    @contextlib.contextmanager
    def turn_context(
        self,
        session_id: str,
        *,
        turn_seq: int | None = None,
        actor_name: str | None = None,
    ):
        """Enter a turn scope so every outbound LLM call gets `<session_id>:<turn_seq>:<call_seq>`."""
        clean_sid = validate_header_token(session_id, field_name="session_id")
        resolved_actor = (
            validate_header_token(actor_name, field_name="actor_name")
            if actor_name
            else self._default_actor_name
        )
        if turn_seq is not None:
            if isinstance(turn_seq, bool) or not isinstance(turn_seq, int) or turn_seq < 1:
                raise CPORetryValidationError(f"turn_seq must be >= 1, got {turn_seq!r}")
            with self._lock:
                self._session_turns[clean_sid] = max(
                    self._session_turns.get(clean_sid, 0), turn_seq
                )
            resolved_turn = turn_seq
        else:
            with self._lock:
                resolved_turn = self._session_turns.get(clean_sid, 0) + 1
                self._session_turns[clean_sid] = resolved_turn

        ctx = _TurnCallContext(
            session_id=clean_sid,
            turn_seq=resolved_turn,
            actor_name=resolved_actor,
        )
        token = _CURRENT_TURN_CTX.set(ctx)
        try:
            yield ctx
        finally:
            _CURRENT_TURN_CTX.reset(token)

    def current_context(self) -> _TurnCallContext | None:
        return _CURRENT_TURN_CTX.get()

    def next_call_metadata(
        self,
        *,
        session_id: str | None = None,
        actor_name: str | None = None,
    ) -> tuple[str, str, str]:
        """Return `(call_id, session_id, actor_name)` for the next outbound LLM call."""
        ctx = _CURRENT_TURN_CTX.get()
        if ctx is not None and (session_id is None or session_id.strip() == ctx.session_id):
            with self._lock:
                ctx.next_call_seq += 1
                call_seq = ctx.next_call_seq
            resolved_actor = (
                validate_header_token(actor_name, field_name="actor_name")
                if actor_name
                else ctx.actor_name
            )
            return (
                format_agent_call_id(ctx.session_id, ctx.turn_seq, call_seq),
                ctx.session_id,
                resolved_actor,
            )

        clean_sid = (
            validate_header_token(session_id, field_name="session_id")
            if session_id
            else "sess-default"
        )
        resolved_actor = (
            validate_header_token(actor_name, field_name="actor_name")
            if actor_name
            else self._default_actor_name
        )
        with self._lock:
            resolved_turn = self._session_turns.get(clean_sid, 0) + 1
            self._session_turns[clean_sid] = resolved_turn
        return format_agent_call_id(clean_sid, resolved_turn, 1), clean_sid, resolved_actor


_DEFAULT_SEQUENCE = CallIdSequence()


def is_llm_completion_request(method: str, path: str) -> bool:
    """Return True when the request targets an OpenAI chat/responses inference path."""
    if str(method).upper() != "POST":
        return False
    clean_path = str(path or "").rstrip("/")
    return any(clean_path.endswith(suffix) for suffix in _COMPLETION_PATH_SUFFIXES)


def is_cpo_suspended_response(status_code: int, headers: Mapping[str, Any]) -> bool:
    """Return True strictly when CPO signals HTTP 503 + `X-CPO-Suspended: true`.

    Non-suspend 4xx, 500, and plain 503 responses return False so callers fail hard.
    """
    if int(status_code) != 503:
        return False
    for key, val in headers.items():
        if str(key).lower() == HEADER_CPO_SUSPENDED.lower():
            return str(val).strip().lower() in ("1", "true", "yes")
    return False


def is_cpo_replay_hit(headers: Mapping[str, Any]) -> bool:
    """Return True when CPO served the response from its idempotent replay store."""
    for key, val in headers.items():
        if str(key).lower() == HEADER_CPO_REPLAY_HIT.lower():
            return str(val).strip().lower() in ("1", "true", "yes")
    return False


def is_suspend_disconnect_error(exc: BaseException) -> bool:
    """Return True when `exc` represents a mid-flight TCP tunnel sever from `SuspendActor`."""
    if isinstance(exc, TimeoutError):
        return False
    disconnect_types: tuple[type[BaseException], ...] = (
        httpx.RemoteProtocolError,
        httpx.ReadError,
        httpx.ConnectError,
        httpx.WriteError,
        httpx.CloseError,
        ConnectionResetError,
        ConnectionAbortedError,
        ConnectionRefusedError,
        BrokenPipeError,
    )
    if isinstance(exc, disconnect_types):
        return True
    if aiohttp is not None:
        # aiohttp.ServerTimeoutError subclasses ClientConnectionError in aiohttp 3.x;
        # exclude timeouts so aiohttp fails hard consistently with httpx.
        if isinstance(exc, aiohttp.ServerTimeoutError):
            return False
        aiohttp_disconnect_types = (
            aiohttp.ClientConnectionError,
            aiohttp.ServerDisconnectedError,
            aiohttp.ClientOSError,
            aiohttp.ClientPayloadError,
        )
        if isinstance(exc, aiohttp_disconnect_types):
            return True
    if isinstance(exc, socket.error) and isinstance(exc, OSError):
        # ECONNRESET / EPIPE / ECONNABORTED / ECONNREFUSED / ENOTCONN
        if getattr(exc, "errno", None) in (32, 54, 57, 61, 104, 107, 111):
            return True
    return False


def compute_backoff_seconds(attempt: int, config: CPORetryConfig) -> float:
    """Compute deterministic bounded exponential backoff for 1-based retry `attempt`."""
    if attempt < 1:
        return 0.0
    delay = config.initial_backoff_seconds * (config.backoff_multiplier ** (attempt - 1))
    return min(config.max_backoff_seconds, max(0.0, delay))


def _header_get_ci(headers: Mapping[str, Any], target_name: str) -> str:
    lower_target = target_name.lower()
    for k, v in headers.items():
        if str(k).lower() == lower_target:
            return str(v).strip()
    return ""


def _stamp_cpo_headers(
    raw_headers: Mapping[str, str],
    *,
    sequence: CallIdSequence,
    config: CPORetryConfig,
    explicit_call_id: str | None = None,
    explicit_session_id: str | None = None,
    explicit_actor_name: str | None = None,
) -> tuple[dict[str, str], str]:
    """Attach deterministic `X-Agent-Call-Id`, `X-Session-Id`, and `X-Actor-Name`."""
    headers = {str(k): str(v) for k, v in raw_headers.items()}
    existing_call_id = explicit_call_id or _header_get_ci(headers, HEADER_AGENT_CALL_ID)
    existing_sid = explicit_session_id or _header_get_ci(headers, HEADER_SESSION_ID)
    existing_actor = (
        explicit_actor_name
        or _header_get_ci(headers, HEADER_ACTOR_NAME)
        or config.actor_name
    )

    if existing_call_id:
        call_id = validate_header_token(existing_call_id, field_name=HEADER_AGENT_CALL_ID)
        ctx = sequence.current_context()
        sid = existing_sid or (ctx.session_id if ctx is not None else "")
        actor = existing_actor or (ctx.actor_name if ctx is not None else "")
    else:
        call_id, sid, actor = sequence.next_call_metadata(
            session_id=existing_sid or None,
            actor_name=existing_actor or None,
        )

    if not _header_get_ci(headers, HEADER_AGENT_CALL_ID):
        headers[HEADER_AGENT_CALL_ID] = call_id
    if sid and not _header_get_ci(headers, HEADER_SESSION_ID):
        headers[HEADER_SESSION_ID] = sid
    if actor and not _header_get_ci(headers, HEADER_ACTOR_NAME):
        headers[HEADER_ACTOR_NAME] = actor

    return headers, call_id


def _clone_httpx_request(
    request: httpx.Request,
    *,
    headers: Mapping[str, str],
    body_bytes: bytes,
) -> httpx.Request:
    filtered_headers = {
        k: v for k, v in headers.items() if str(k).lower() != "content-length"
    }
    return httpx.Request(
        method=request.method,
        url=request.url,
        headers=filtered_headers,
        content=body_bytes,
        extensions=dict(request.extensions),
    )


class CPORetryTransport(httpx.BaseTransport):
    """Sync `httpx` transport that stamps `X-Agent-Call-Id` and retries mid-LLM suspends."""

    def __init__(
        self,
        wrapped: httpx.BaseTransport,
        *,
        config: CPORetryConfig | None = None,
        sequence: CallIdSequence | None = None,
        sleep_fn=time.sleep,
        monotonic_fn=time.monotonic,
    ) -> None:
        self._wrapped = wrapped
        self._config = config if config is not None else CPORetryConfig()
        self._sequence = sequence if sequence is not None else _DEFAULT_SEQUENCE
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if not self._config.enabled or not is_llm_completion_request(
            request.method, request.url.path
        ):
            return self._wrapped.handle_request(request)

        body_bytes = request.read()
        stamped_headers, _call_id = _stamp_cpo_headers(
            request.headers,
            sequence=self._sequence,
            config=self._config,
        )
        deadline = self._monotonic() + self._config.max_total_wait_seconds

        for attempt in range(self._config.max_retries + 1):
            outbound = _clone_httpx_request(
                request, headers=stamped_headers, body_bytes=body_bytes
            )
            try:
                response = self._wrapped.handle_request(outbound)
            except Exception as exc:
                if not is_suspend_disconnect_error(exc) or attempt >= self._config.max_retries:
                    raise
                delay = compute_backoff_seconds(attempt + 1, self._config)
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    raise
                self._sleep(min(delay, remaining))
                continue

            if is_cpo_suspended_response(response.status_code, response.headers):
                if attempt >= self._config.max_retries:
                    return response
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    return response
                response.close()
                delay = compute_backoff_seconds(attempt + 1, self._config)
                self._sleep(min(delay, remaining))
                continue

            return response

        raise RuntimeError("Unreachable retry loop exit")  # pragma: no cover

    def close(self) -> None:
        self._wrapped.close()


class AsyncCPORetryTransport(httpx.AsyncBaseTransport):
    """Async `httpx` transport that stamps `X-Agent-Call-Id` and retries mid-LLM suspends."""

    def __init__(
        self,
        wrapped: httpx.AsyncBaseTransport,
        *,
        config: CPORetryConfig | None = None,
        sequence: CallIdSequence | None = None,
        sleep_fn=asyncio.sleep,
        monotonic_fn=time.monotonic,
    ) -> None:
        self._wrapped = wrapped
        self._config = config if config is not None else CPORetryConfig()
        self._sequence = sequence if sequence is not None else _DEFAULT_SEQUENCE
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not self._config.enabled or not is_llm_completion_request(
            request.method, request.url.path
        ):
            return await self._wrapped.handle_async_request(request)

        body_bytes = await request.aread()
        stamped_headers, _call_id = _stamp_cpo_headers(
            request.headers,
            sequence=self._sequence,
            config=self._config,
        )
        deadline = self._monotonic() + self._config.max_total_wait_seconds

        for attempt in range(self._config.max_retries + 1):
            outbound = _clone_httpx_request(
                request, headers=stamped_headers, body_bytes=body_bytes
            )
            try:
                response = await self._wrapped.handle_async_request(outbound)
            except Exception as exc:
                if not is_suspend_disconnect_error(exc) or attempt >= self._config.max_retries:
                    raise
                delay = compute_backoff_seconds(attempt + 1, self._config)
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    raise
                await self._sleep(min(delay, remaining))
                continue

            if is_cpo_suspended_response(response.status_code, response.headers):
                if attempt >= self._config.max_retries:
                    return response
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    return response
                await response.aclose()
                delay = compute_backoff_seconds(attempt + 1, self._config)
                await self._sleep(min(delay, remaining))
                continue

            return response

        raise RuntimeError("Unreachable async retry loop exit")  # pragma: no cover

    async def aclose(self) -> None:
        await self._wrapped.aclose()


async def aiohttp_post_with_cpo_retry(
    http_session: Any,
    url: str,
    *,
    json_body: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    call_id: str | None = None,
    session_id: str | None = None,
    actor_name: str | None = None,
    config: CPORetryConfig | None = None,
    sequence: CallIdSequence | None = None,
    timeout: Any = None,
    sleep_fn=asyncio.sleep,
    monotonic_fn=time.monotonic,
) -> tuple[int, dict[str, str], bytes, dict[str, Any]]:
    """POST to CPO using `aiohttp.ClientSession` with mid-LLM suspend replay-retry.

    Returns `(status_code, response_headers, response_bytes, retry_meta)`.
    Designed for OpenCode's `:8082` loopback proxy and `mock_actor.py`.
    """
    if raw_body is not None and json_body is not None:
        raise CPORetryValidationError("Provide either json_body or raw_body, not both")
    if raw_body is None:
        body_bytes = json.dumps(json_body if json_body is not None else {}).encode("utf-8")
    else:
        body_bytes = bytes(raw_body)

    cfg = config if config is not None else CPORetryConfig.from_env()
    seq = sequence if sequence is not None else _DEFAULT_SEQUENCE

    base_headers = dict(headers or {})
    if not _header_get_ci(base_headers, "Content-Type"):
        base_headers["Content-Type"] = "application/json"

    stamped_headers, resolved_call_id = _stamp_cpo_headers(
        base_headers,
        sequence=seq,
        config=cfg,
        explicit_call_id=call_id,
        explicit_session_id=session_id,
        explicit_actor_name=actor_name,
    )

    parsed_url = urllib.parse.urlsplit(url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        raise CPORetryValidationError(f"Invalid target URL: {url!r}")

    allow_retry = cfg.enabled and is_llm_completion_request("POST", parsed_url.path)
    max_attempts = (cfg.max_retries + 1) if allow_retry else 1
    deadline = monotonic_fn() + cfg.max_total_wait_seconds
    total_wait_ms = 0.0
    suspend_retries = 0

    for attempt in range(max_attempts):
        try:
            async with http_session.post(
                url,
                data=body_bytes,
                headers=stamped_headers,
                timeout=timeout,
            ) as resp:
                resp_headers = {str(k): str(v) for k, v in resp.headers.items()}
                resp_bytes = await resp.read()
                status_code = int(resp.status)
        except Exception as exc:
            if not allow_retry or not is_suspend_disconnect_error(exc) or attempt >= max_attempts - 1:
                raise
            delay = compute_backoff_seconds(attempt + 1, cfg)
            remaining = deadline - monotonic_fn()
            if remaining <= 0:
                raise
            wait_s = min(delay, remaining)
            suspend_retries += 1
            total_wait_ms += wait_s * 1000.0
            await sleep_fn(wait_s)
            continue

        if allow_retry and is_cpo_suspended_response(status_code, resp_headers):
            if attempt >= max_attempts - 1:
                return (
                    status_code,
                    resp_headers,
                    resp_bytes,
                    {
                        "agent_call_id": resolved_call_id,
                        "attempts": attempt + 1,
                        "suspend_retries": suspend_retries,
                        "replay_hit": False,
                        "retry_wait_ms": round(total_wait_ms, 2),
                    },
                )
            delay = compute_backoff_seconds(attempt + 1, cfg)
            remaining = deadline - monotonic_fn()
            if remaining <= 0:
                return (
                    status_code,
                    resp_headers,
                    resp_bytes,
                    {
                        "agent_call_id": resolved_call_id,
                        "attempts": attempt + 1,
                        "suspend_retries": suspend_retries,
                        "replay_hit": False,
                        "retry_wait_ms": round(total_wait_ms, 2),
                    },
                )
            wait_s = min(delay, remaining)
            suspend_retries += 1
            total_wait_ms += wait_s * 1000.0
            await sleep_fn(wait_s)
            continue

        return (
            status_code,
            resp_headers,
            resp_bytes,
            {
                "agent_call_id": resolved_call_id,
                "attempts": attempt + 1,
                "suspend_retries": suspend_retries,
                "replay_hit": is_cpo_replay_hit(resp_headers),
                "retry_wait_ms": round(total_wait_ms, 2),
            },
        )

    raise RuntimeError("Unreachable aiohttp retry loop exit")  # pragma: no cover


def _normalize_host_port(
    scheme: str, host: str | None, port: int | None
) -> tuple[str, int | None] | None:
    if not host:
        return None
    scheme_l = (scheme or "").lower()
    if port is None:
        if scheme_l == "http":
            port = 80
        elif scheme_l == "https":
            port = 443
    return (host.lower(), port)


def _target_matches_base(url: httpx.URL, base_url: str) -> bool:
    if not base_url:
        return False
    try:
        parsed = urllib.parse.urlsplit(base_url)
        expected = _normalize_host_port(parsed.scheme, parsed.hostname, parsed.port)
    except ValueError:
        return False
    if expected is None:
        return False
    actual = _normalize_host_port(url.scheme, url.host, url.port)
    return actual is not None and actual == expected


def install_httpx_cpo_hook(
    config: CPORetryConfig | None = None,
    *,
    sequence: CallIdSequence | None = None,
    monotonic_fn=time.monotonic,
) -> bool:
    """Install the CPO retry hook into `httpx.Client.send` and `httpx.AsyncClient.send`.

    Designed to be called from Hermes `sitecustomize.py`. Fails closed (does not
    intercept requests) when `config.model_base_url` is unset. Idempotent if called
    multiple times.
    """
    cfg = config if config is not None else CPORetryConfig.from_env()
    seq = sequence if sequence is not None else _DEFAULT_SEQUENCE
    if not cfg.enabled or not cfg.model_base_url:
        return False

    orig_send = httpx.Client.send
    orig_async_send = httpx.AsyncClient.send
    if getattr(orig_send, "_cpo_retry_wrapped", False):
        return True

    @functools.wraps(orig_send)
    def _wrapped_send(self, request: httpx.Request, *args, **kwargs):
        if not _target_matches_base(request.url, cfg.model_base_url) or not is_llm_completion_request(
            request.method, request.url.path
        ):
            return orig_send(self, request, *args, **kwargs)

        body_bytes = request.read()
        stamped_headers, _call_id = _stamp_cpo_headers(
            request.headers, sequence=seq, config=cfg
        )
        deadline = monotonic_fn() + cfg.max_total_wait_seconds
        for attempt in range(cfg.max_retries + 1):
            outbound = _clone_httpx_request(
                request, headers=stamped_headers, body_bytes=body_bytes
            )
            try:
                resp = orig_send(self, outbound, *args, **kwargs)
            except Exception as exc:
                if not is_suspend_disconnect_error(exc) or attempt >= cfg.max_retries:
                    raise
                remaining = deadline - monotonic_fn()
                if remaining <= 0:
                    raise
                time.sleep(min(compute_backoff_seconds(attempt + 1, cfg), remaining))
                continue

            if is_cpo_suspended_response(resp.status_code, resp.headers):
                if attempt >= cfg.max_retries:
                    return resp
                remaining = deadline - monotonic_fn()
                if remaining <= 0:
                    return resp
                resp.close()
                time.sleep(min(compute_backoff_seconds(attempt + 1, cfg), remaining))
                continue

            return resp
        raise RuntimeError("Unreachable httpx sync retry loop exit")  # pragma: no cover

    @functools.wraps(orig_async_send)
    async def _wrapped_async_send(self, request: httpx.Request, *args, **kwargs):
        if not _target_matches_base(request.url, cfg.model_base_url) or not is_llm_completion_request(
            request.method, request.url.path
        ):
            return await orig_async_send(self, request, *args, **kwargs)

        body_bytes = await request.aread()
        stamped_headers, _call_id = _stamp_cpo_headers(
            request.headers, sequence=seq, config=cfg
        )
        deadline = monotonic_fn() + cfg.max_total_wait_seconds
        for attempt in range(cfg.max_retries + 1):
            outbound = _clone_httpx_request(
                request, headers=stamped_headers, body_bytes=body_bytes
            )
            try:
                resp = await orig_async_send(self, outbound, *args, **kwargs)
            except Exception as exc:
                if not is_suspend_disconnect_error(exc) or attempt >= cfg.max_retries:
                    raise
                remaining = deadline - monotonic_fn()
                if remaining <= 0:
                    raise
                await asyncio.sleep(
                    min(compute_backoff_seconds(attempt + 1, cfg), remaining)
                )
                continue

            if is_cpo_suspended_response(resp.status_code, resp.headers):
                if attempt >= cfg.max_retries:
                    return resp
                remaining = deadline - monotonic_fn()
                if remaining <= 0:
                    return resp
                await resp.aclose()
                await asyncio.sleep(
                    min(compute_backoff_seconds(attempt + 1, cfg), remaining)
                )
                continue

            return resp
        raise RuntimeError("Unreachable httpx async retry loop exit")  # pragma: no cover

    _wrapped_send._cpo_retry_wrapped = True  # type: ignore[attr-defined]
    _wrapped_async_send._cpo_retry_wrapped = True  # type: ignore[attr-defined]
    httpx.Client.send = _wrapped_send  # type: ignore[assignment]
    httpx.AsyncClient.send = _wrapped_async_send  # type: ignore[assignment]
    return True
