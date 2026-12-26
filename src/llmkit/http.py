# SPDX-License-Identifier: AGPL-3.0-or-later
"""HTTP surface for the LLMKit-facing provider registry."""

from __future__ import annotations

import contextlib
import hmac
import json
import logging
import os
import signal
import socket
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from llmkit import transports
from llmkit.errors import (
    NormalizedError,
    ServiceBudgetExceededError,
    http_status_for_error,
    normalize_exception,
)
from llmkit.handshake import handshake_document
from llmkit.magic_dispatch import dispatch_magic
from llmkit.registry import get_endpoint
from llmkit.service import Service
from llmkit.state import normalize_client_id, utc_now_iso
from llmkit.transports.clients import ClientPool

_LOG = logging.getLogger(__name__)

# --- Request-body limits and timeouts ----------------------------------------
#
# Malformed or hostile ``Content-Length`` headers must never crash a worker
# thread with a traceback. We cap the declared body size (env-overridable) and
# apply a socket read timeout so a client that declares more bytes than it
# actually sends cannot pin a worker thread forever on ``rfile.read(length)``.

_MAX_REQUEST_BYTES_ENV = "LLMKIT_MAX_REQUEST_BYTES"
_DEFAULT_MAX_REQUEST_BYTES = 64 * 1024 * 1024  # 64 MiB

_REQUEST_TIMEOUT_ENV = "LLMKIT_REQUEST_TIMEOUT_SECONDS"
_DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0


def _max_request_bytes() -> int:
    """Resolve the maximum accepted request body size in bytes (min 1)."""
    raw = os.environ.get(_MAX_REQUEST_BYTES_ENV)
    if raw is None or raw.strip() == "":
        return _DEFAULT_MAX_REQUEST_BYTES
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_MAX_REQUEST_BYTES
    return max(1, value)


def _request_timeout_seconds() -> float:
    """Resolve the per-connection socket read timeout in seconds (min > 0)."""
    raw = os.environ.get(_REQUEST_TIMEOUT_ENV)
    if raw is None or raw.strip() == "":
        return _DEFAULT_REQUEST_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_REQUEST_TIMEOUT_SECONDS
    return value if value > 0 else _DEFAULT_REQUEST_TIMEOUT_SECONDS


# --- Bounded-concurrency guardrail for /api/complete -------------------------
#
# This is the APPLICATION-LEVEL saturation layer (completions in flight). It
# composes with the transport-level WORKER POOL below (see the "TWO-LAYER
# SATURATION MODEL" note near ``serve()``): the worker pool bounds connections/
# threads, this semaphore bounds concurrent completions, and each completion can
# block for up to the provider timeout (~300s). A burst that clears the worker
# pool would otherwise pile provider calls without bound, so we cap in-flight
# completions with a process-wide bounded semaphore and reject the overflow
# *fast* (before any provider work) with a v2 503 envelope whose
# ``details.max_concurrent`` distinguishes it from the worker-pool 503. GET
# endpoints (catalog/usage/healthz/...) are intentionally exempt so health
# probes stay responsive even while all completion slots are saturated.

_MAX_CONCURRENT_ENV = "LLMKIT_MAX_CONCURRENT_COMPLETIONS"
_DEFAULT_MAX_CONCURRENT = 16
# Short, bounded wait so a saturated server sheds load quickly rather than
# queueing connections (and their threads) behind slow provider calls.
_ACQUIRE_TIMEOUT_SECONDS = 2.0

_INFLIGHT_LOCK = threading.Lock()
_inflight_completions = 0
_ACTIVE_COMPLETIONS: dict[str, _CompletionTicket] = {}

_TIME_TO_FIRST_EVENT_ENV = "LLMKIT_TIME_TO_FIRST_EVENT_SECONDS"
_STREAM_STALL_ENV = "LLMKIT_STREAM_STALL_SECONDS"
_COMPLETION_CEILING_ENV = "LLMKIT_COMPLETION_CEILING_SECONDS"
_LEGACY_COMPLETION_HARD_DEADLINE_ENV = "LLMKIT_COMPLETION_HARD_DEADLINE_SECONDS"


def _seconds_from_env(name: str, fallback: float | None) -> float | None:
    """Return a positive timer value; absent/invalid values inherit fallback.

    An explicit zero or negative value disables that timer.  The legacy single
    deadline remains a compatibility fallback for deployments that have not yet
    split their systemd/environment configuration into the three new timers.
    """
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return fallback
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return fallback
    return value if value > 0 else None


@dataclass(frozen=True)
class _CompletionTimerPolicy:
    time_to_first_event_seconds: float | None
    stream_stall_seconds: float | None
    completion_ceiling_seconds: float | None

    def to_dict(self) -> dict[str, float | None]:
        return {
            "time_to_first_event_seconds": self.time_to_first_event_seconds,
            "stream_stall_seconds": self.stream_stall_seconds,
            "completion_ceiling_seconds": self.completion_ceiling_seconds,
        }


def _global_completion_timer_policy() -> _CompletionTimerPolicy:
    legacy = _seconds_from_env(_LEGACY_COMPLETION_HARD_DEADLINE_ENV, None)
    return _CompletionTimerPolicy(
        time_to_first_event_seconds=_seconds_from_env(
            _TIME_TO_FIRST_EVENT_ENV, legacy
        ),
        stream_stall_seconds=_seconds_from_env(_STREAM_STALL_ENV, legacy),
        completion_ceiling_seconds=_seconds_from_env(
            _COMPLETION_CEILING_ENV, legacy
        ),
    )


def _completion_timer_policy(endpoint_id: str | None) -> _CompletionTimerPolicy:
    defaults = _global_completion_timer_policy()
    if not endpoint_id:
        return defaults
    try:
        endpoint = get_endpoint(endpoint_id)
    except KeyError:
        return defaults
    return _CompletionTimerPolicy(
        time_to_first_event_seconds=(
            endpoint.time_to_first_event_seconds
            if endpoint.time_to_first_event_seconds is not None
            else defaults.time_to_first_event_seconds
        ),
        stream_stall_seconds=(
            endpoint.stream_stall_seconds
            if endpoint.stream_stall_seconds is not None
            else defaults.stream_stall_seconds
        ),
        completion_ceiling_seconds=(
            endpoint.completion_ceiling_seconds
            if endpoint.completion_ceiling_seconds is not None
            else defaults.completion_ceiling_seconds
        ),
    )


@dataclass
class _CompletionTicket:
    """One admitted completion, retained until provider work actually ends."""

    request_id: str
    path: str
    endpoint_id: str | None
    model: str | None
    client_id: str | None
    caller_request_id: str | None
    started_at: float
    last_activity_at: float
    thread_name: str
    time_to_first_event_seconds: float | None
    stream_stall_seconds: float | None
    completion_ceiling_seconds: float | None
    first_event_at: float | None = None
    event_count: int = 0
    provider_request_id: str | None = None
    cancellation_requested: bool = False
    released: bool = False

    def touch(self, *, at: float | None = None) -> None:
        with _INFLIGHT_LOCK:
            if not self.released:
                now = time.monotonic() if at is None else at
                if self.first_event_at is None:
                    self.first_event_at = now
                self.last_activity_at = now
                self.event_count += 1

    def observe_sse_event(self, frame: Any, *, at: float | None = None) -> None:
        """Record provider progress while ignoring llm-kit's envelope opener."""
        if _sse_event_name(frame) == "stream.start":
            return
        self.touch(at=at)

    def release(self) -> None:
        """Release registry, counter, and semaphore exactly once."""
        global _inflight_completions
        with _INFLIGHT_LOCK:
            if self.released:
                return
            self.released = True
            _ACTIVE_COMPLETIONS.pop(self.request_id, None)
            if _inflight_completions > 0:
                _inflight_completions -= 1
        _COMPLETION_SEMAPHORE.release()


def _caller_request_id(payload: dict[str, Any] | None) -> str | None:
    """Extract an optional caller id for diagnostics, never as the registry key."""
    if isinstance(payload, dict):
        for value in (
            payload.get("request_id"),
            payload.get("caller_request_id"),
            (payload.get("caller") or {}).get("request_id")
            if isinstance(payload.get("caller"), dict)
            else None,
        ):
            if isinstance(value, str) and value.strip():
                return value.strip()[:160]
    return None


def _completion_target(
    payload: dict[str, Any] | None,
) -> tuple[str | None, str | None]:
    """Extract the resolved endpoint/model from legacy or v2 request shapes."""
    if not isinstance(payload, dict):
        return None, None
    endpoint_id = payload.get("endpoint_id")
    model = payload.get("model")
    endpoint = payload.get("endpoint")
    if isinstance(endpoint, dict):
        endpoint_id = (
            endpoint.get("endpoint_id")
            or endpoint.get("provider_endpoint")
            or endpoint_id
        )
        model = endpoint.get("model_id") or model
    return (
        str(endpoint_id) if isinstance(endpoint_id, str) and endpoint_id else None,
        str(model) if isinstance(model, str) and model else None,
    )


def _sse_event_name(frame: Any) -> str | None:
    """Extract one event name from a serialized SSE frame, if present."""
    if isinstance(frame, bytes):
        text = frame.decode("utf-8", errors="replace")
    elif isinstance(frame, str):
        text = frame
    else:
        return None
    for line in text.splitlines():
        if line.startswith("event:"):
            return line.split(":", 1)[1].strip() or None
    return None


def _max_concurrent_completions() -> int:
    """Resolve the completion concurrency cap from the environment (min 1)."""
    raw = os.environ.get(_MAX_CONCURRENT_ENV)
    if raw is None or raw.strip() == "":
        return _DEFAULT_MAX_CONCURRENT
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_MAX_CONCURRENT
    return max(1, value)


# Sized once at import from the environment. Tests may rebind these module
# globals (together with ``LLMKIT_MAX_CONCURRENT_COMPLETIONS``) to exercise
# saturation. ``_COMPLETION_SLOTS`` captures the size *once* so the advertised
# ``max_concurrent`` (healthz + saturation error details) can never drift from
# the semaphore's actual capacity even if the env var changes after import.
_COMPLETION_SLOTS = _max_concurrent_completions()
_COMPLETION_SEMAPHORE = threading.BoundedSemaphore(_COMPLETION_SLOTS)


def _try_acquire_completion_slot(
    *,
    payload: dict[str, Any] | None = None,
    path: str = "/api/complete",
    client_id: str | None = None,
) -> _CompletionTicket | None:
    """Acquire and register an in-flight completion, or return ``None``."""
    global _inflight_completions
    if not _COMPLETION_SEMAPHORE.acquire(timeout=_ACQUIRE_TIMEOUT_SECONDS):
        return None
    now = time.monotonic()
    request_id = f"gw_{uuid.uuid4().hex}"
    endpoint_id, model = _completion_target(payload)
    timer_policy = _completion_timer_policy(endpoint_id)
    ticket = _CompletionTicket(
        request_id=request_id,
        path=path,
        endpoint_id=endpoint_id,
        model=model,
        client_id=client_id,
        caller_request_id=_caller_request_id(payload),
        started_at=now,
        last_activity_at=now,
        thread_name=threading.current_thread().name,
        time_to_first_event_seconds=timer_policy.time_to_first_event_seconds,
        stream_stall_seconds=timer_policy.stream_stall_seconds,
        completion_ceiling_seconds=timer_policy.completion_ceiling_seconds,
    )
    with _INFLIGHT_LOCK:
        _inflight_completions += 1
        _ACTIVE_COMPLETIONS[request_id] = ticket
    return ticket


def _release_completion_slot(ticket: _CompletionTicket | None = None) -> None:
    """Release a completion slot; ticketed releases are idempotent."""
    if ticket is not None:
        ticket.release()
        return
    # Compatibility path for embedded callers/tests that acquired without
    # retaining the returned ticket. HTTP request paths always pass a ticket.
    global _inflight_completions
    with _INFLIGHT_LOCK:
        if _inflight_completions > 0:
            _inflight_completions -= 1
    _COMPLETION_SEMAPHORE.release()


def _current_inflight_completions() -> int:
    with _INFLIGHT_LOCK:
        return _inflight_completions


def _completion_overdue_reason(
    ticket: _CompletionTicket, *, now: float
) -> str | None:
    age = max(0.0, now - ticket.started_at)
    if ticket.event_count == 0:
        ttfe = ticket.time_to_first_event_seconds
        if ttfe is not None and age >= ttfe:
            return "time_to_first_event"
    else:
        stall = ticket.stream_stall_seconds
        idle = max(0.0, now - ticket.last_activity_at)
        if stall is not None and idle >= stall:
            return "stream_stall"
    ceiling = ticket.completion_ceiling_seconds
    if ceiling is not None and age >= ceiling:
        return "completion_ceiling"
    return None


def _completion_health_snapshot() -> dict[str, Any]:
    """Return additive, prompt-free request lifecycle diagnostics."""
    now = time.monotonic()
    defaults = _global_completion_timer_policy()
    with _INFLIGHT_LOCK:
        active = sorted(_ACTIVE_COMPLETIONS.values(), key=lambda item: item.started_at)
        rows: list[dict[str, Any]] = []
        for item in active:
            overdue_reason = _completion_overdue_reason(item, now=now)
            rows.append(
                {
                    "request_id": item.request_id,
                    "path": item.path,
                    "endpoint_id": item.endpoint_id,
                    "model": item.model,
                    "client_id": item.client_id,
                    "caller_request_id": item.caller_request_id,
                    "age_seconds": round(max(0.0, now - item.started_at), 3),
                    "idle_seconds": round(max(0.0, now - item.last_activity_at), 3),
                    "event_count": item.event_count,
                    "first_event_received": item.first_event_at is not None,
                    "time_to_first_event_seconds": item.time_to_first_event_seconds,
                    "stream_stall_seconds": item.stream_stall_seconds,
                    "completion_ceiling_seconds": item.completion_ceiling_seconds,
                    "overdue_reason": overdue_reason,
                    "thread_name": item.thread_name,
                    "provider_request_id": item.provider_request_id,
                    "cancellation_requested": item.cancellation_requested,
                }
            )
    overdue_reasons = {
        row["request_id"]: row["overdue_reason"]
        for row in rows
        if row["overdue_reason"] is not None
    }
    return {
        "oldest_completion_age_seconds": rows[0]["age_seconds"] if rows else None,
        "completion_timer_defaults": defaults.to_dict(),
        "overdue_completion_count": len(overdue_reasons),
        "overdue_completion_ids": list(overdue_reasons),
        "overdue_completion_reasons": overdue_reasons,
        "active_completions": rows,
    }


# --- Per-client fairness sub-limit (phase 2b, opt-in) ------------------------
#
# A single greedy client (e.g. long streaming tool loops) can otherwise occupy
# most of the global slots and shed everyone else. Optionally we bound the number
# of concurrent completions PER CLIENT *within* the global cap: a small map of
# per-client ``BoundedSemaphore``s, created lazily and guarded by a lock. The
# limit is unset by default (env ``LLMKIT_MAX_CONCURRENT_PER_CLIENT`` or a
# per-client ``max_concurrent`` in quotas.json), so with no config NO sub-
# semaphore is ever created and the global path is byte-identical.
#
# The client identity used here is resolvable *pre-dispatch* from transport-level
# signals only — the ``X-LLMKIT-Client`` header or an authenticated bearer token
# — so http.py never parses the request body for fairness. Callers that declare
# identity only in ``caller.*`` (in-body) bypass fairness until they also send the
# header; that is a deliberate, documented limitation.

_MAX_CONCURRENT_PER_CLIENT_ENV = "LLMKIT_MAX_CONCURRENT_PER_CLIENT"
_CLIENT_CONCURRENCY_EXEMPT_PREFIXES_ENV = "LLMKIT_CLIENT_CONCURRENCY_EXEMPT_PREFIXES"

_CLIENT_SLOTS_LOCK = threading.Lock()
# client_id -> (semaphore, limit). The limit is tracked so a changed env/config
# limit rebuilds the semaphore; the acquired object itself is returned to the
# caller so release always targets the exact semaphore that was acquired even if
# the map is rebuilt in between.
_client_semaphores: dict[str, tuple[threading.BoundedSemaphore, int]] = {}


def _env_max_concurrent_per_client() -> int | None:
    """Resolve the global per-client concurrency default from the environment.

    Unset/blank/invalid -> ``None`` (fairness off). A non-positive value also
    disables it. Read per request (like the global cap) so tests can toggle it.
    """
    raw = os.environ.get(_MAX_CONCURRENT_PER_CLIENT_ENV)
    if raw is None or raw.strip() == "":
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _resolve_client_concurrency_limit(
    service: Service, client_id: str | None
) -> int | None:
    """Resolve the effective per-client concurrency limit, or ``None`` (off).

    Precedence:
      * a per-client ``max_concurrent`` in quotas.json wins for that client;
      * server-configured identity prefixes can be exempted from the inherited
        per-client default (the shared completion ceiling still applies);
      * otherwise, when the client identity is KNOWN (header/token present), the
        global ``LLMKIT_MAX_CONCURRENT_PER_CLIENT`` env default applies;
      * an UNKNOWN client (no header/token) is only capped when explicitly
        configured via a ``clients.unknown.max_concurrent`` entry — the env
        default never silently throttles all unattributed traffic into one bucket.
    """
    state = getattr(service, "state", None)
    if state is None:
        # A minimal service without a state store cannot carry per-client config,
        # so fairness is simply off (keeps the concurrency layer usable with bare
        # service stubs, and is a no-op for the real Service).
        return None
    if client_id is None:
        # No transport-level identity: only an explicit unknown-bucket config caps it.
        return state.client_max_concurrent("unknown")
    configured = state.client_max_concurrent(client_id)
    if configured is not None:
        return configured
    prefixes = (part.strip() for part in os.environ.get(_CLIENT_CONCURRENCY_EXEMPT_PREFIXES_ENV, "").split(","))
    if any(prefix and client_id.startswith(prefix) for prefix in prefixes):
        return None
    return _env_max_concurrent_per_client()


def _try_acquire_client_slot(
    client_id: str, limit: int
) -> threading.BoundedSemaphore | None:
    """Non-blocking acquire of a per-client slot; returns the semaphore or None.

    The returned semaphore is the exact object acquired, so the caller can release
    that same object later regardless of a concurrent limit change rebuilding the
    map. Fast-fail (no wait) so an over-limit client is shed immediately with the
    same posture as the global fast-503.
    """
    with _CLIENT_SLOTS_LOCK:
        entry = _client_semaphores.get(client_id)
        if entry is None or entry[1] != limit:
            semaphore = threading.BoundedSemaphore(limit)
            _client_semaphores[client_id] = (semaphore, limit)
        else:
            semaphore = entry[0]
        return semaphore if semaphore.acquire(blocking=False) else None


def _release_client_slot(semaphore: threading.BoundedSemaphore) -> None:
    """Release a per-client slot exactly once (over-release is swallowed)."""
    # BoundedSemaphore raises ValueError on over-release; swallow it defensively.
    with contextlib.suppress(ValueError):  # pragma: no cover - defensive guard
        semaphore.release()


def _client_saturation_error(client_id: str, limit: int) -> NormalizedError:
    """v2 error for a request rejected at its per-client concurrency sub-limit."""
    return NormalizedError(
        type="unknown",
        source="llmkit",
        retryability="maybe_retryable",
        safe_message="client at per-client concurrency limit",
        http_status=None,
        provider_error_code=None,
        raw_ref=None,
        details={"client": client_id, "max_concurrent_client": limit},
    )


def _saturation_error() -> NormalizedError:
    """Build the v2 error for a request rejected at the concurrency limit.

    The v2 error-type enum has no dedicated "overloaded"/"unavailable" member,
    so we use the schema-valid ``unknown`` type with a saturation-specific safe
    message and mark it ``maybe_retryable`` (the caller may succeed once a slot
    frees up).
    """
    return NormalizedError(
        type="unknown",
        source="llmkit",
        retryability="maybe_retryable",
        safe_message="gateway at concurrency limit",
        http_status=None,
        provider_error_code=None,
        raw_ref=None,
        details={"max_concurrent": _COMPLETION_SLOTS},
    )


def _capacity_error() -> NormalizedError:
    """Build the v2 error for a request shed at the transport WORKER-POOL cap.

    This is the connection/thread layer (``LLMKIT_WORKER_POOL_SIZE`` +
    ``LLMKIT_ACCEPT_QUEUE_DEPTH``), one layer *below* the completion semaphore.
    Like the completion-slot 503 it is ``unknown``/``maybe_retryable`` (the v2
    enum has no ``overloaded`` member) and 503, but its ``details.reason`` is
    ``worker_pool_saturated`` so a caller (or an operator reading logs) can tell
    a transport-saturation shed apart from a completion-slot shed
    (``details.max_concurrent``) and a per-client shed
    (``details.max_concurrent_client``).
    """
    return NormalizedError(
        type="unknown",
        source="llmkit",
        retryability="maybe_retryable",
        safe_message="gateway at capacity; retry shortly",
        http_status=int(HTTPStatus.SERVICE_UNAVAILABLE),
        provider_error_code=None,
        raw_ref=None,
        details={"reason": "worker_pool_saturated"},
    )


class _SlotBoundStream:
    """Wrap an SSE payload iterator so its completion slot outlives the handler.

    The completion slot is acquired synchronously in ``handle_stream`` (so a
    saturated server can reject with a fast 503 *before* opening a stream), but
    the payload iterator is consumed later by the HTTP layer. This wrapper ties
    the slot's lifetime to the stream and releases it *exactly once* on every
    terminal path:

    * normal exhaustion — ``__next__`` re-raising ``StopIteration``;
    * an error raised mid-stream — ``__next__`` re-raising it;
    * ``close()`` — consumer disconnect, whether or not iteration ever started.

    A plain generator's ``finally`` would *not* run if the generator were closed
    before it was ever started, which would leak the slot; a class with an
    idempotent release avoids that hazard.
    """

    __slots__ = (
        "_iterator",
        "_inner",
        "_released",
        "_releases",
        "_on_activity",
    )

    def __init__(
        self,
        stream: Any,
        *,
        releases: tuple[Callable[[], None], ...] | None = None,
        on_activity: Callable[[Any], None] | None = None,
    ) -> None:
        self._inner = stream
        self._iterator = iter(stream)
        self._released = False
        # Slot-release callables invoked once, in order, on the first terminal
        # path. Defaults to just the global slot so existing callers are
        # unchanged; the streaming fairness path passes (client, global) so a
        # streamed completion holds BOTH its client and global slot until drained.
        self._releases = releases if releases is not None else (_release_completion_slot,)
        self._on_activity = on_activity

    def __iter__(self) -> _SlotBoundStream:
        return self

    def __next__(self) -> Any:
        try:
            value = next(self._iterator)
            if self._on_activity is not None:
                self._on_activity(value)
            return value
        except BaseException:
            # Covers StopIteration (normal end) and any mid-stream error.
            self._release()
            raise

    def close(self) -> None:
        self._release()
        inner_close = getattr(self._inner, "close", None)
        if callable(inner_close):
            inner_close()

    def _release(self) -> None:
        if not self._released:
            self._released = True
            for release in self._releases:
                release()


class API:
    """A tiny JSON API wrapper around :class:`Service`."""

    def __init__(self, service: Service | None = None) -> None:
        self.service = service or Service()
        # Optional callable returning additive /healthz backpressure fields
        # (worker_pool_size, queue_depth, in_flight, rejected_total). Set by
        # ``serve()`` when running under the bounded worker pool; ``None`` for
        # direct/embedded use so /healthz keeps only the application-level
        # completion-semaphore fields.
        self.metrics_provider: Callable[[], dict[str, Any]] | None = None

    def handle(
        self,
        method: str,
        raw_path: str,
        body: bytes | None = None,
        headers: Any | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        parsed = urlparse(raw_path)
        path = parsed.path
        query = parse_qs(parsed.query, keep_blank_values=False)

        # Optional bearer-token gate (phase 3). No-op when unconfigured; when
        # configured, every /api/* path except /healthz needs a valid token.
        auth_client, auth_error = self._authenticate(path, headers)
        if auth_error is not None:
            return auth_error

        try:
            if method == "GET" and path in _HANDSHAKE_PATHS:
                # Connect-time version handshake. Discovery only, so it is
                # exempt from auth (see ``_authenticate``) and O(1)/cheap — no
                # endpoint overlay/health work. Its truthful operations/features
                # are the SOLE capability source (capability-parity law); the
                # per-endpoint flags live at /api/endpoints, which the document
                # points at rather than recomputing.
                return self._json_response(HTTPStatus.OK, handshake_document(self.service))
            if method == "GET" and path == "/api/catalog":
                payload = self.service.catalog(
                    refresh_models=_is_true(query.get("refresh")),
                    run_smoke=_is_true(query.get("smoke")),
                )
                return self._json_response(HTTPStatus.OK, payload)
            if method == "GET" and path in {"/api/endpoints", "/api/routes"}:
                payload = {
                    "generated_at": utc_now_iso(),
                    "endpoints": self.service.endpoints(
                        refresh_models=_is_true(query.get("refresh")),
                        run_smoke=_is_true(query.get("smoke")),
                    ),
                }
                return self._json_response(HTTPStatus.OK, payload)
            if method == "GET" and path == "/api/models":
                endpoint_id = _first(query.get("endpoint_id"))
                payload = {
                    "generated_at": utc_now_iso(),
                    "models": self.service.models(
                        endpoint_id=endpoint_id,
                        refresh=_is_true(query.get("refresh")),
                    ),
                }
                return self._json_response(HTTPStatus.OK, payload)
            if method == "GET" and path == "/api/pricing":
                endpoint_id = _first(query.get("endpoint_id"))
                payload = {
                    "generated_at": utc_now_iso(),
                    "pricing": self.service.pricing(
                        endpoint_id=endpoint_id,
                        refresh=_is_true(query.get("refresh")),
                    ),
                }
                return self._json_response(HTTPStatus.OK, payload)
            if method == "GET" and path == "/api/usage":
                return self._json_response(
                    HTTPStatus.OK,
                    self.service.usage(client=_first(query.get("client"))),
                )
            if method == "GET" and path == "/api/budgets":
                return self._json_response(HTTPStatus.OK, self.service.budgets())
            if method == "GET" and path == "/api/quota":
                return self._json_response(HTTPStatus.OK, self.service.quota())
            if method == "GET" and path == "/api/providers":
                return self._json_response(HTTPStatus.OK, self.service.providers())
            if method == "GET" and path == "/api/auth/status":
                return self._json_response(HTTPStatus.OK, self.service.auth_status())
            if method == "GET" and path == "/api/auth/accounts":
                return self._json_response(HTTPStatus.OK, self.service.auth_accounts())
            if method == "GET" and path == "/api/balance":
                endpoint_id = _first(query.get("endpoint_id")) or "deepseek-intl-openai"
                return self._json_response(
                    HTTPStatus.OK,
                    {
                        "generated_at": utc_now_iso(),
                        "endpoint_id": endpoint_id,
                        "balance_health": self.service.check_balance(endpoint_id).to_dict(),
                    },
                )
            if method == "POST" and path == "/api/auth/login/start":
                params = _json_object_body(body, path)
                provider = params.get("provider")
                if not isinstance(provider, str) or not provider:
                    raise ValueError("provider is required")
                method_name = params.get("method")
                if method_name is not None and not isinstance(method_name, str):
                    raise ValueError("method must be a string")
                return self._json_response(
                    HTTPStatus.OK, self.service.auth_login_start(provider, method_name)
                )
            if method == "POST" and path == "/api/auth/login/poll":
                params = _json_object_body(body, path)
                session_id = params.get("session_id")
                if not isinstance(session_id, str) or not session_id:
                    raise ValueError("session_id is required")
                return self._json_response(HTTPStatus.OK, self.service.auth_login_poll(session_id))
            if method == "POST" and path == "/api/auth/login/submit":
                params = _json_object_body(body, path)
                session_id = params.get("session_id")
                input_text = params.get("input")
                if not isinstance(session_id, str) or not session_id:
                    raise ValueError("session_id is required")
                if not isinstance(input_text, str):
                    raise ValueError("input is required")
                return self._json_response(
                    HTTPStatus.OK, self.service.auth_login_submit(session_id, input_text)
                )
            if method == "POST" and path == "/api/auth/login/cancel":
                params = _json_object_body(body, path)
                session_id = params.get("session_id")
                if not isinstance(session_id, str) or not session_id:
                    raise ValueError("session_id is required")
                return self._json_response(HTTPStatus.OK, self.service.auth_login_cancel(session_id))
            if method == "POST" and path == "/api/auth/logout":
                params = _json_object_body(body, path)
                provider = params.get("provider")
                setting_id = params.get("setting_id")
                if provider is not None and not isinstance(provider, str):
                    raise ValueError("provider must be a string")
                if setting_id is not None and not isinstance(setting_id, str):
                    raise ValueError("setting_id must be a string")
                return self._json_response(
                    HTTPStatus.OK, self.service.auth_logout(provider, setting_id=setting_id)
                )
            if method == "POST" and path == "/api/endpoint/configure":
                params = _json_object_body(body, path)
                return self._json_response(
                    HTTPStatus.OK, self.service.endpoint_configure(params)
                )
            if method == "POST" and path == "/api/complete":
                if body is None:
                    raise ValueError("POST /api/complete requires a JSON request body.")
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Request body must be a JSON object.")
                # Raw HTTP headers do not reach the service layer, so surface the
                # X-LLMKIT-Client fallback identity by injecting it into the
                # parsed request dict (the service resolves it after caller.*).
                # Also binds an authenticated token identity when present.
                _inject_client_header(payload, headers)
                if auth_client is not None:
                    payload["_llmkit_auth_client"] = auth_client
                # Bound in-flight completions. Reject the overflow fast (no
                # provider work) so a burst cannot exhaust worker threads.
                completion_ticket = _try_acquire_completion_slot(
                    payload=payload,
                    path=path,
                    client_id=self._pre_dispatch_client_id(auth_client, headers),
                )
                if completion_ticket is None:
                    return self._saturation_response()
                # Optional per-client fairness sub-limit within the global cap.
                fairness_client = self._pre_dispatch_client_id(auth_client, headers)
                client_limit = _resolve_client_concurrency_limit(
                    self.service, fairness_client
                )
                client_slot: threading.BoundedSemaphore | None = None
                if client_limit is not None:
                    bucket = fairness_client or "unknown"
                    client_slot = _try_acquire_client_slot(bucket, client_limit)
                    if client_slot is None:
                        completion_ticket.release()
                        return self._client_saturation_response(bucket, client_limit)
                try:
                    response_payload = self.service.complete(payload)
                    if response_payload.get("ok") is False and isinstance(
                        response_payload.get("error"), dict
                    ):
                        return self._json_response(
                            http_status_for_error(response_payload["error"]),
                            response_payload,
                        )
                    return self._json_response(HTTPStatus.OK, response_payload)
                finally:
                    # Held only for the synchronous (non-streaming) call; the
                    # response body is already fully materialized here. Release
                    # the client slot first, mirroring the acquire order.
                    if client_slot is not None:
                        _release_client_slot(client_slot)
                    completion_ticket.release()
            if method == "POST" and path == "/api/execute":
                if body is None:
                    raise ValueError("POST /api/execute requires a JSON request body.")
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Request body must be a JSON object.")
                # Same header-derived client/auth identity injection as /api/complete;
                # the service resolves the dispatched completion's client after it.
                _inject_client_header(payload, headers)
                if auth_client is not None:
                    payload["_llmkit_auth_client"] = auth_client
                # Bound in-flight work with the same completion semaphore + per-client
                # fairness sub-limit that wraps /api/complete.
                completion_ticket = _try_acquire_completion_slot(
                    payload=payload,
                    path=path,
                    client_id=self._pre_dispatch_client_id(auth_client, headers),
                )
                if completion_ticket is None:
                    return self._saturation_response()
                fairness_client = self._pre_dispatch_client_id(auth_client, headers)
                client_limit = _resolve_client_concurrency_limit(
                    self.service, fairness_client
                )
                client_slot: threading.BoundedSemaphore | None = None
                if client_limit is not None:
                    bucket = fairness_client or "unknown"
                    client_slot = _try_acquire_client_slot(bucket, client_limit)
                    if client_slot is None:
                        completion_ticket.release()
                        return self._client_saturation_response(bucket, client_limit)
                try:
                    receipt = self.service.execute(payload)
                    if receipt.get("ok") is False and isinstance(receipt.get("error"), dict):
                        return self._json_response(
                            http_status_for_error(receipt["error"]),
                            receipt,
                        )
                    return self._json_response(HTTPStatus.OK, receipt)
                finally:
                    if client_slot is not None:
                        _release_client_slot(client_slot)
                    completion_ticket.release()
            if method == "POST" and path in {"/dispatch", "/api/dispatch"}:
                if body is None:
                    raise ValueError("POST /dispatch requires a JSON request body.")
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Request body must be a JSON object.")
                _inject_client_header(payload, headers)
                if auth_client is not None:
                    payload["_llmkit_auth_client"] = auth_client
                completion_ticket = _try_acquire_completion_slot(
                    payload=payload,
                    path=path,
                    client_id=self._pre_dispatch_client_id(auth_client, headers),
                )
                if completion_ticket is None:
                    return self._saturation_response()
                fairness_client = self._pre_dispatch_client_id(auth_client, headers)
                client_limit = _resolve_client_concurrency_limit(
                    self.service, fairness_client
                )
                client_slot: threading.BoundedSemaphore | None = None
                if client_limit is not None:
                    bucket = fairness_client or "unknown"
                    client_slot = _try_acquire_client_slot(bucket, client_limit)
                    if client_slot is None:
                        completion_ticket.release()
                        return self._client_saturation_response(bucket, client_limit)
                try:
                    # Magic semantic refusals are HTTP 200 terminal receipts.
                    return self._json_response(
                        HTTPStatus.OK, dispatch_magic(self.service, payload)
                    )
                finally:
                    if client_slot is not None:
                        _release_client_slot(client_slot)
                    completion_ticket.release()
            if method == "GET" and path == "/healthz":
                payload = {
                    "ok": True,
                    "in_flight_completions": _current_inflight_completions(),
                    "max_concurrent_completions": _COMPLETION_SLOTS,
                }
                payload.update(_completion_health_snapshot())
                # Additively merge the transport-layer worker-pool metrics when
                # running under ``serve()``; embedded use leaves them absent.
                if self.metrics_provider is not None:
                    payload.update(self.metrics_provider())
                return self._json_response(HTTPStatus.OK, payload)
        except ServiceBudgetExceededError as exc:
            # Budget errors carry their own v2 type via the shared normalizer.
            return self._error_response(normalize_exception(exc))
        except json.JSONDecodeError as exc:
            return self._error_response(
                _request_error(f"Invalid JSON body: {exc.msg}"),
                status=HTTPStatus.BAD_REQUEST,
            )
        except ValueError as exc:
            return self._error_response(
                _request_error(str(exc) or "Malformed request."),
                status=HTTPStatus.BAD_REQUEST,
            )
        except KeyError as exc:
            return self._error_response(
                _request_error(f"Unknown resource: {exc.args[0]}"),
                status=HTTPStatus.NOT_FOUND,
            )
        except Exception as exc:  # pragma: no cover - defensive API boundary
            return self._error_response(
                normalize_exception(exc),
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

        return self._error_response(
            _request_error(f"No endpoint for {method} {path}"),
            status=HTTPStatus.NOT_FOUND,
        )

    def handle_stream(
        self,
        method: str,
        raw_path: str,
        body: bytes | None = None,
        headers: Any | None = None,
    ) -> tuple[int, dict[str, str], Any] | None:
        parsed = urlparse(raw_path)
        if method != "POST" or parsed.path != "/api/complete" or body is None:
            return None
        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict) or not _is_stream_payload(payload):
            return None
        # Bearer-token gate for the streaming path (this method dispatches before
        # ``handle``, so an unauthenticated stream must be rejected right here).
        auth_client, auth_error = self._authenticate(parsed.path, headers)
        if auth_error is not None:
            status, err_headers, err_body = auth_error
            return status, err_headers, iter((err_body,))
        # Same X-LLMKIT-Client fallback identity injection as the buffered path.
        _inject_client_header(payload, headers)
        if auth_client is not None:
            payload["_llmkit_auth_client"] = auth_client
        # Resolve the fairness identity from the ORIGINAL request headers before
        # ``headers`` is rebound to the SSE response headers below.
        fairness_client = self._pre_dispatch_client_id(auth_client, headers)
        # The streaming body has no Content-Length, so under HTTP/1.1 the
        # connection must be closed at end-of-stream or the client would hang
        # waiting for more bytes. Signal close explicitly.
        response_headers = {
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "close",
        }
        # Same bounded-concurrency guardrail as the non-streaming path. A
        # streaming completion holds its slot for the whole life of the stream,
        # so the slot must not be released until the SSE generator is drained or
        # closed (see ``_SlotBoundStream``).
        completion_ticket = _try_acquire_completion_slot(
            payload=payload,
            path=parsed.path,
            client_id=fairness_client,
        )
        if completion_ticket is None:
            status, err_headers, err_body = self._saturation_response()
            return status, err_headers, iter((err_body,))
        # Optional per-client fairness sub-limit; the client slot rides the same
        # stream lifetime as the global slot (released together by the wrapper).
        client_limit = _resolve_client_concurrency_limit(self.service, fairness_client)
        client_slot: threading.BoundedSemaphore | None = None
        if client_limit is not None:
            bucket = fairness_client or "unknown"
            client_slot = _try_acquire_client_slot(bucket, client_limit)
            if client_slot is None:
                completion_ticket.release()
                status, err_headers, err_body = self._client_saturation_response(
                    bucket, client_limit
                )
                return status, err_headers, iter((err_body,))
        try:
            stream = self.service.stream_complete_sse(payload)
        except BaseException:
            # Defensive: ``stream_complete_sse`` is lazy today, but never leak a
            # slot if constructing the generator ever fails eagerly.
            if client_slot is not None:
                _release_client_slot(client_slot)
            completion_ticket.release()
            raise
        if client_slot is not None:
            slot = client_slot
            releases: tuple[Callable[[], None], ...] = (
                lambda: _release_client_slot(slot),
                completion_ticket.release,
            )
        else:
            releases = (completion_ticket.release,)
        return HTTPStatus.OK, response_headers, _SlotBoundStream(
            stream,
            releases=releases,
            on_activity=completion_ticket.observe_sse_event,
        )

    def _authenticate(
        self, path: str, headers: Any | None
    ) -> tuple[str | None, tuple[int, dict[str, str], bytes] | None]:
        """Enforce optional bearer-token auth for a request path.

        Returns ``(client_id, error_response)`` where exactly one side is
        meaningful. When auth is unconfigured, or the path is exempt (``/healthz``
        and anything not under ``/api/``), returns ``(None, None)`` — no binding,
        no gate. When configured, a valid token yields ``(client_id, None)`` and
        an absent/invalid token yields ``(None, <401 envelope>)``.
        """
        tokens = _load_auth_tokens()
        if tokens is None:
            return None, None  # auth disabled — today's behavior
        if (
            path == "/healthz"
            or path in _HANDSHAKE_PATHS
            or (not path.startswith("/api/") and path != "/dispatch")
        ):
            # Health probe, the connect-time discovery handshake (must work
            # whether or not auth is configured), and unknown paths stay open.
            return None, None
        provided = _bearer_token(headers)
        if provided is None:
            return None, self._error_response(
                _auth_error("authentication required: missing bearer token"),
                status=HTTPStatus.UNAUTHORIZED,
            )
        client = _match_token(tokens, provided)
        if client is None:
            return None, self._error_response(
                _auth_error("invalid bearer token"),
                status=HTTPStatus.UNAUTHORIZED,
            )
        return client, None

    def _pre_dispatch_client_id(
        self, auth_client: str | None, headers: Any | None
    ) -> str | None:
        """Resolve the fairness identity from transport-level signals only.

        An authenticated token identity wins; otherwise the ``X-LLMKIT-Client``
        header. Never parses the request body, so callers that declare identity
        only in ``caller.*`` bypass fairness until they send the header. Returns a
        normalized token or ``None`` when no transport-level identity is present.
        """
        if auth_client:
            normalized = normalize_client_id(auth_client)
            if normalized:
                return normalized
        header = _header_value(headers, _CLIENT_HEADER)
        if header:
            normalized = normalize_client_id(header)
            if normalized:
                return normalized
        return None

    def capacity_error_response(self) -> tuple[int, dict[str, str], bytes]:
        """v2 503 envelope emitted when the transport WORKER POOL is saturated.

        This is the *transport-level* backpressure layer (bounded connections /
        threads), distinct from the *application-level* completion-slot
        saturation (:meth:`_saturation_response`). Reuses the shared error path
        so a rejected caller receives the same ``{ok: false, error: {...}}``
        shape, and carries ``details.reason == "worker_pool_saturated"`` so the
        two 503 sources stay distinguishable on the wire.
        """
        return self._error_response(
            _capacity_error(),
            status=HTTPStatus.SERVICE_UNAVAILABLE,
        )

    def _saturation_response(self) -> tuple[int, dict[str, str], bytes]:
        """v2 503 envelope for a request rejected at the concurrency limit."""
        return self._error_response(
            _saturation_error(),
            status=HTTPStatus.SERVICE_UNAVAILABLE,
        )

    def _client_saturation_response(
        self, client_id: str, limit: int
    ) -> tuple[int, dict[str, str], bytes]:
        """v2 503 envelope for a request rejected at its per-client sub-limit."""
        return self._error_response(
            _client_saturation_error(client_id, limit),
            status=HTTPStatus.SERVICE_UNAVAILABLE,
        )

    def _json_response(
        self,
        status: int | HTTPStatus,
        payload: dict[str, Any],
    ) -> tuple[int, dict[str, str], bytes]:
        return _build_json_response(status, payload)

    def _error_response(
        self,
        error: NormalizedError | dict[str, Any],
        *,
        status: int | HTTPStatus | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        """Emit a v2 error envelope ({ok: false, error: {...}}) for the catch-all.

        Mirrors ``Service._completion_error`` so consumers receive the
        same structured shape as provider errors instead of a bare string.
        """
        return _build_error_response(error, status=status)


class _RequestHandler(BaseHTTPRequestHandler):
    """stdlib HTTP handler for the LLMKit API.

    Bound to a concrete :class:`API` per server via the ``api`` class
    attribute (see :func:`serve`). Every response write is guarded against a
    client disconnect — a peer that hangs up mid-response is *normal* operation,
    not an error worth a traceback, so :class:`BrokenPipeError` /
    :class:`ConnectionResetError` are swallowed (debug log at most) and the
    connection is simply marked closed rather than propagating to the stdlib
    ``ThreadingHTTPServer`` handler (which prints a full traceback per event).
    """

    # Every JSON response carries an explicit Content-Length, and the streaming
    # path forces Connection: close (below), so HTTP/1.1 keep-alive is safe for
    # the non-streaming endpoints the consumer polls.
    protocol_version = "HTTP/1.1"
    # Applied to the connection socket by ``StreamRequestHandler.setup``. Without
    # it, a client that declares a Content-Length larger than the bytes it
    # actually sends would pin this worker thread forever inside
    # ``rfile.read(length)``. A finite timeout lets the read fail cleanly (the
    # stdlib ``handle_one_request`` turns socket timeouts into a closed
    # connection) instead of leaking a thread per truncated request.
    timeout = _request_timeout_seconds()

    # Bound per-server in ``serve``.
    api: API

    def do_GET(self) -> None:  # noqa: N802
        self._handle_request("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle_request("POST")

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return

    def _handle_request(self, method: str) -> None:
        body, error_response = self._read_request_body(method)
        if error_response is not None:
            self._emit_response(*error_response)
            return
        stream_response = self.api.handle_stream(method, self.path, body, self.headers)
        if stream_response is not None:
            status, headers, payload_iter = stream_response
            # No Content-Length on the stream: close the connection at the end
            # so an HTTP/1.1 client stops reading rather than hanging.
            self.close_connection = True
            if not self._emit_headers(int(status), headers):
                self._close_stream(payload_iter)
                return
            try:
                for chunk in payload_iter:
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                # Consumer disconnected mid-stream. Close the generator so the
                # underlying provider stream is released promptly, and keep the
                # traceback out of the stdlib handler.
                self._on_client_disconnect("stream")
                self._close_stream(payload_iter)
            return
        status, headers, payload = self.api.handle(method, self.path, body, self.headers)
        self._emit_response(status, headers, payload)

    def _read_request_body(
        self, method: str
    ) -> tuple[bytes | None, tuple[int, dict[str, str], bytes] | None]:
        """Read and validate the request body.

        Returns ``(body, error_response)`` where exactly one side is meaningful:
        on success ``error_response`` is ``None``; on a malformed/oversized
        ``Content-Length`` it is a ready-to-emit v2 error tuple and ``body`` is
        ``None``. Never raises on hostile headers.

        Content-Length policy:
        * absent on POST -> 411 Length Required (we require an explicit length so
          a truncated body is detectable rather than read as an empty request);
        * non-integer or negative -> 400 v2 envelope;
        * larger than ``LLMKIT_MAX_REQUEST_BYTES`` (default 64 MiB) -> 413.
        """
        raw = self.headers.get("Content-Length")
        if raw is None or str(raw).strip() == "":
            if method == "POST":
                return None, _build_error_response(
                    _request_error("Content-Length header is required for POST."),
                    status=HTTPStatus.LENGTH_REQUIRED,
                )
            return None, None
        try:
            length = int(str(raw).strip())
        except (TypeError, ValueError):
            return None, _build_error_response(
                _request_error(f"Invalid Content-Length header: {str(raw)!r}."),
                status=HTTPStatus.BAD_REQUEST,
            )
        if length < 0:
            return None, _build_error_response(
                _request_error("Content-Length must not be negative."),
                status=HTTPStatus.BAD_REQUEST,
            )
        max_bytes = _max_request_bytes()
        if length > max_bytes:
            return None, _build_error_response(
                _request_error(
                    f"Request body of {length} bytes exceeds the "
                    f"{max_bytes}-byte limit."
                ),
                status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
        if length == 0:
            return None, None
        return self.rfile.read(length), None

    def _emit_headers(self, status: int, headers: dict[str, str]) -> bool:
        """Send status line + headers, tolerating a client disconnect.

        Returns ``True`` if the headers were written, ``False`` if the peer had
        already hung up (in which case the caller should abandon the body).
        """
        try:
            self.send_response(status)
            for header_name, header_value in headers.items():
                self.send_header(header_name, header_value)
            self.end_headers()
            return True
        except (BrokenPipeError, ConnectionResetError):
            self._on_client_disconnect("headers")
            return False

    def _emit_response(
        self, status: int, headers: dict[str, str], payload: bytes
    ) -> None:
        """Write a complete non-streaming response, tolerating a disconnect.

        Guards every socket write (the header flush in ``end_headers`` and the
        body write/flush) so a client that vanishes before or during the write
        never escalates to a stdlib traceback.
        """
        try:
            self.send_response(int(status))
            for header_name, header_value in headers.items():
                self.send_header(header_name, header_value)
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self._on_client_disconnect("response")

    def _on_client_disconnect(self, where: str) -> None:
        """A disconnected client is normal: close quietly, no traceback."""
        self.close_connection = True
        _LOG.debug("client disconnected before %s write completed", where)

    @staticmethod
    def _close_stream(payload_iter: Any) -> None:
        close = getattr(payload_iter, "close", None)
        if callable(close):
            close()


# --- Bounded worker pool + graceful drain (transport layer) ------------------
#
# TWO-LAYER SATURATION MODEL
# --------------------------
# The gateway sheds load at two independent, composed layers:
#
#   1. WORKER POOL (transport level, this section). ``serve()`` runs a single
#      accept loop (no thread-per-connection) that dispatches each accepted
#      connection into a fixed ``ThreadPoolExecutor`` of ``LLMKIT_WORKER_POOL_SIZE``
#      (default 32) workers. A ``BoundedSemaphore(pool_size + queue_depth)``
#      caps in-flight + queued CONNECTIONS; past that cap ``process_request``
#      fast-503s straight to the socket with ``details.reason ==
#      "worker_pool_saturated"``. This bounds threads/FDs/memory so a connection
#      burst cannot exhaust the box.
#
#   2. COMPLETION SEMAPHORE (application level, ``_COMPLETION_SEMAPHORE`` above,
#      plus the per-client fairness sub-limit). Bounds concurrent *completions*
#      (provider calls) within a worker; its 503 carries ``details.max_concurrent``
#      (or ``details.max_concurrent_client``). GET endpoints (healthz/catalog/…)
#      never touch this layer, so probes stay live under completion saturation.
#
# Both layers stay in force. A request must first win a worker slot (layer 1),
# then a completion slot (layer 2). The two 503s are distinguishable by
# ``error.details`` so a caller/operator can tell transport backpressure from
# application backpressure.
#
# GRACEFUL DRAIN
# --------------
# SIGTERM/SIGINT -> stop accepting, let in-flight requests finish up to
# ``LLMKIT_DRAIN_TIMEOUT_SECONDS`` (default 30), close the pooled provider
# clients, then ``os._exit(0)``. systemd's ``TimeoutStopSec`` MUST exceed the
# drain timeout (e.g. drain 30 -> ``TimeoutStopSec=45``) so this clean exit wins
# before systemd escalates to SIGKILL and severs in-flight requests.

_WORKER_POOL_SIZE_ENV = "LLMKIT_WORKER_POOL_SIZE"
_DEFAULT_WORKER_POOL_SIZE = 32
_ACCEPT_QUEUE_DEPTH_ENV = "LLMKIT_ACCEPT_QUEUE_DEPTH"
_DRAIN_TIMEOUT_ENV = "LLMKIT_DRAIN_TIMEOUT_SECONDS"
_DEFAULT_DRAIN_TIMEOUT_SECONDS = 30.0
_CLIENT_POOL_CLOSE_TIMEOUT_ENV = "LLMKIT_CLIENT_POOL_CLOSE_TIMEOUT_SECONDS"
_DEFAULT_CLIENT_POOL_CLOSE_TIMEOUT_SECONDS = 2.0


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


def _mark_active_cancellation_requested() -> None:
    with _INFLIGHT_LOCK:
        for ticket in _ACTIVE_COMPLETIONS.values():
            ticket.cancellation_requested = True


def _close_client_pool_bounded(timeout: float) -> bool:
    """Attempt provider-pool shutdown without pinning the main shutdown path.

    Closing a shared synchronous ``httpx.Client`` while worker threads are using
    it can itself block.  The old shutdown path called it inline after closing
    the listener, which could prevent ``serve`` from ever reaching ``os._exit``.
    Use a daemon closer and a strict join bound; process exit remains the final
    cancellation primitive for synchronous provider calls that do not unwind.
    """
    done = threading.Event()

    def close() -> None:
        try:
            transports.close_client_pool()
        finally:
            done.set()

    closer = threading.Thread(
        target=close,
        name="llmkit-provider-pool-close",
        daemon=True,
    )
    closer.start()
    closer.join(timeout=max(0.0, timeout))
    return done.is_set()


class _ServerMetrics:
    """Thread-safe worker-pool counters surfaced additively via /healthz."""

    def __init__(self, pool_size: int) -> None:
        self._lock = threading.Lock()
        self._pool_size = pool_size
        self._queued = 0
        self._running = 0
        self._rejected = 0

    def enter_queue(self) -> None:
        with self._lock:
            self._queued += 1

    def leave_queue(self) -> None:
        with self._lock:
            self._queued -= 1

    def begin(self) -> None:
        with self._lock:
            self._queued -= 1
            self._running += 1

    def end(self) -> None:
        with self._lock:
            self._running -= 1

    def reject(self) -> None:
        with self._lock:
            self._rejected += 1

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._running

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "in_flight": self._running,
                "queue_depth": max(self._queued, 0),
                "worker_pool_size": self._pool_size,
                "rejected_total": self._rejected,
            }


class _BoundedHTTPServer(HTTPServer):
    """Single-accept-loop HTTP server that dispatches into a bounded pool.

    Unlike ``ThreadingHTTPServer`` (unbounded thread-per-connection), accepted
    connections are handed to a fixed ``ThreadPoolExecutor``. A semaphore caps
    in-flight + queued work; once the cap is reached, connections are rejected
    immediately with the worker-pool-saturation 503 envelope instead of queueing
    without bound (which would defeat the point of the cap).
    """

    # Keep the accept loop responsive; the listen backlog absorbs short bursts.
    request_queue_size = 128
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        *,
        api: API,
        executor: ThreadPoolExecutor,
        metrics: _ServerMetrics,
        max_inflight: int,
    ) -> None:
        super().__init__(server_address, handler)
        self._api = api
        self._executor = executor
        self._metrics = metrics
        self._slots = threading.BoundedSemaphore(max_inflight)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._slots.acquire(blocking=False):
            self._metrics.reject()
            self._reject(request)
            self.shutdown_request(request)
            return
        self._metrics.enter_queue()
        try:
            self._executor.submit(self._run, request, client_address)
        except RuntimeError:
            # Executor is shutting down (drain in progress): reject cleanly and
            # give the slot back so the accounting never drifts.
            self._metrics.leave_queue()
            self._slots.release()
            self._reject(request)
            self.shutdown_request(request)

    def _run(self, request: Any, client_address: Any) -> None:
        self._metrics.begin()
        try:
            self.finish_request(request, client_address)
        except Exception:  # pragma: no cover - defensive per-connection guard
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)
            self._metrics.end()
            self._slots.release()

    def _reject(self, request: Any) -> None:
        try:
            status, headers, body = self._api.capacity_error_response()
            _write_raw_response(request, status, headers, body)
        except OSError:  # pragma: no cover - client already gone
            pass


def _write_raw_response(
    sock: socket.socket,
    status: int,
    headers: dict[str, str],
    body: bytes,
) -> None:
    """Write a minimal HTTP/1.1 response straight to a socket (fast-reject path).

    Used only for worker-pool saturation, where no handler has been instantiated
    yet, so there is no ``wfile`` to write through — we frame the bytes directly.
    """
    status = int(status)
    try:
        phrase = HTTPStatus(status).phrase
    except ValueError:  # pragma: no cover - only known statuses are emitted here
        phrase = ""
    lines = [f"HTTP/1.1 {status} {phrase}".rstrip()]
    merged = dict(headers)
    merged.setdefault("Connection", "close")
    for name, value in merged.items():
        lines.append(f"{name}: {value}")
    head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
    with contextlib.suppress(OSError):
        sock.sendall(head + body)
    # Best-effort, NON-BLOCKING drain of whatever request bytes the peer already
    # put on the wire, so the follow-up socket ``close()`` sends a clean FIN
    # rather than a RST that would truncate the 503 we just wrote. Non-blocking
    # so the accept loop is never stalled: a peer still mid-upload may still be
    # RST-dropped (a shed connection is ``maybe_retryable`` by contract), but the
    # common small-request case is delivered intact.
    with contextlib.suppress(OSError):
        sock.setblocking(False)
        while sock.recv(65536):
            pass


def _build_server(
    api: API, *, host: str, port: int
) -> tuple[_BoundedHTTPServer, ThreadPoolExecutor, _ServerMetrics, float]:
    """Construct the bounded server, its worker pool, metrics, and client pool.

    Wires ``api.metrics_provider`` to the metrics snapshot and installs the
    process-wide pooled httpx clients. Returns everything ``serve()`` (or a test)
    needs to run and later drain the server. Kept separate from ``serve()`` so
    the drain path can be exercised in-process without ``os._exit``.
    """
    pool_size = _int_env(_WORKER_POOL_SIZE_ENV, _DEFAULT_WORKER_POOL_SIZE) or 1
    queue_depth = _int_env(_ACCEPT_QUEUE_DEPTH_ENV, pool_size)
    drain_timeout = _float_env(_DRAIN_TIMEOUT_ENV, _DEFAULT_DRAIN_TIMEOUT_SECONDS)
    max_inflight = max(pool_size + queue_depth, 1)

    metrics = _ServerMetrics(pool_size)
    api.metrics_provider = metrics.snapshot

    transports.install_client_pool(ClientPool())

    executor = ThreadPoolExecutor(
        max_workers=pool_size, thread_name_prefix="llmkit-worker"
    )

    class _Handler(_RequestHandler):
        pass

    _Handler.api = api

    server = _BoundedHTTPServer(
        (host, port),
        _Handler,
        api=api,
        executor=executor,
        metrics=metrics,
        max_inflight=max_inflight,
    )
    return server, executor, metrics, drain_timeout


def _drain_and_close(
    server: _BoundedHTTPServer,
    executor: ThreadPoolExecutor,
    metrics: _ServerMetrics,
    drain_timeout: float,
    api: API,
) -> None:
    """Stop accepting, let in-flight work finish (bounded), then release.

    Must be called OFF the accept thread (it calls ``server.shutdown()``). Does
    NOT exit the process — ``serve()`` owns the ``os._exit(0)`` so this stays
    unit-testable in-process.
    """
    # 1. Stop accepting new connections and close the listen socket.
    server.shutdown()
    server.server_close()
    # 2. Give in-flight requests up to the drain window to complete.
    deadline = time.monotonic() + drain_timeout
    while metrics.in_flight > 0 and time.monotonic() < deadline:
        time.sleep(0.05)
    # 3. Ask outstanding work to stop and release the worker pool. Python cannot
    #    kill a running synchronous worker thread, so closing the provider pool
    #    is the cooperative cancellation attempt; serve() then terminates the
    #    process after this bounded helper returns.
    if metrics.in_flight > 0:
        _mark_active_cancellation_requested()
    executor.shutdown(wait=False, cancel_futures=True)
    close_timeout = _float_env(
        _CLIENT_POOL_CLOSE_TIMEOUT_ENV,
        _DEFAULT_CLIENT_POOL_CLOSE_TIMEOUT_SECONDS,
    )
    if not _close_client_pool_bounded(close_timeout):
        _LOG.error(
            "provider client pool did not close within %.3fs; "
            "continuing bounded shutdown",
            close_timeout,
        )
    api.metrics_provider = None


def serve(api: API, *, host: str, port: int) -> None:
    """Serve the LLMKit API using a bounded worker pool with graceful drain."""
    server, executor, metrics, drain_timeout = _build_server(api, host=host, port=port)

    stop_event = threading.Event()
    xai_balance_thread = threading.Thread(
        target=api.service._poll_xai_subscription_balances,
        args=(stop_event,),
        name="llmkit-xai-balance",
        daemon=True,
    )
    xai_balance_thread.start()

    def _on_signal(signum: int, frame: Any) -> None:  # pragma: no cover - signal path
        stop_event.set()

    # Signal handlers can only be installed on the main thread; when ``serve()``
    # is driven from a worker thread we silently skip them (SIGTERM handling is a
    # production-only concern) and rely on KeyboardInterrupt below.
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):  # pragma: no cover - non-main-thread path
            pass

    accept_thread = threading.Thread(
        target=server.serve_forever, name="llmkit-accept", daemon=True
    )
    accept_thread.start()
    exit_code = 0
    try:
        while not stop_event.wait(timeout=0.5):
            health = _completion_health_snapshot()
            overdue = health["overdue_completion_ids"]
            if overdue:
                # Synchronous provider work cannot be killed safely in-place.
                # Fail the process so systemd restarts a clean worker set rather
                # than allowing overdue calls to occupy every completion slot.
                _LOG.critical(
                    "completion lifecycle timer exceeded; recycling gateway; requests=%s",
                    ",".join(
                        f"{request_id}:{health['overdue_completion_reasons'][request_id]}"
                        for request_id in overdue
                    ),
                )
                exit_code = 70
                stop_event.set()
    except KeyboardInterrupt:  # pragma: no cover - interactive path
        pass
    finally:
        stop_event.set()
        _drain_and_close(server, executor, metrics, drain_timeout, api)
    # SIGTERM contract: after a bounded drain, exit 0 promptly regardless of any
    # worker still parked in a long provider call (executor threads are
    # non-daemon and would otherwise block interpreter shutdown). systemd's
    # TimeoutStopSec MUST exceed LLMKIT_DRAIN_TIMEOUT_SECONDS so this clean exit
    # wins over SIGKILL.
    os._exit(exit_code)  # pragma: no cover - process-terminating call


def serve_unix(
    api: API,
    socket_path: str | os.PathLike[str],
    **kwargs: Any,
) -> None:
    """Serve the LLMKit API over an ``AF_UNIX`` socket (the local sidecar).

    Thin entry point onto :func:`llmkit.unix_socket.serve_unix` so the UDS
    surface is reachable from the same module as the TCP :func:`serve`. Imported
    lazily to avoid an import cycle (``unix_socket`` imports the request handler
    from this module). The wire contract is identical to the TCP surface; the
    socket is created ``0o600`` (owner-only) so OS file permissions are the local
    authorization control.
    """
    from llmkit.unix_socket import serve_unix as _serve_unix

    _serve_unix(api, socket_path, **kwargs)


def _build_json_response(
    status: int | HTTPStatus,
    payload: dict[str, Any],
) -> tuple[int, dict[str, str], bytes]:
    body = json.dumps(payload, sort_keys=True).encode("utf-8")
    return (
        int(status),
        {"Content-Type": "application/json", "Content-Length": str(len(body))},
        body,
    )


def _build_error_response(
    error: NormalizedError | dict[str, Any],
    *,
    status: int | HTTPStatus | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Build a v2 error envelope ({ok: false, error: {...}}) response tuple."""
    error_dict = error.to_dict() if isinstance(error, NormalizedError) else error
    status_code = (
        int(status) if status is not None else http_status_for_error(error_dict)
    )
    envelope = {
        "ok": False,
        "schema_version": 1,
        "trace": {"trace_id": "", "llmkit_request_id": "", "caller_request_id": ""},
        "endpoint": _unknown_endpoint_block(),
        "error": error_dict,
    }
    return _build_json_response(status_code, envelope)


def _request_error(message: str) -> NormalizedError:
    """Build a non-retryable v2 error for request-parsing/routing failures.

    These are the caller's fault (malformed body, unknown resource), so they
    are classified as non-retryable and sourced to llmkit rather than being
    left to the consumer to heuristically misclassify as a retryable provider
    error.
    """
    return NormalizedError(
        type="unknown",
        source="llmkit",
        retryability="not_retryable",
        safe_message=message,
        http_status=None,
        provider_error_code=None,
        raw_ref=None,
        details={"reason": message},
    )


def _unknown_endpoint_block() -> dict[str, Any]:
    return {
        "endpoint_id": "",
        "provider_id": "",
        "model_id": "",
        "resolved_model_id": "",
        "wire_format": "custom",
        "dialect_id": "unknown",
        "known_divergences": [],
    }


_CLIENT_HEADER = "X-LLMKIT-Client"

# Discovery routes for the connect-time version handshake. Both are aliases so a
# client can probe either; they return the identical ``handshake_document()`` and
# are exempt from the optional bearer-token gate (discovery must always work).
_HANDSHAKE_PATHS = {"/api/handshake", "/api/version"}

# --- Optional static bearer-token auth (phase 3) -----------------------------
#
# SECURITY NOTE: this is deliberately minimal STATIC-TOKEN auth intended only for
# TRUSTED-NETWORK deployments (loopback / a private segment behind a reverse
# proxy). Tokens are long-lived shared secrets carried in a header with no
# rotation, no expiry, and no per-request nonce; they are NOT a substitute for
# real authentication on a public interface. When ANY token source is configured,
# every /api/* endpoint except /healthz requires ``Authorization: Bearer <token>``
# and a valid token BINDS the request's client identity (overriding the header and
# any caller-declared id). When no token source is configured there is no auth at
# all — today's behavior.

_AUTH_TOKENS_ENV = "LLMKIT_AUTH_TOKENS"  # "tok1:clientA,tok2:clientB"
_AUTH_TOKENS_FILE_ENV = "LLMKIT_AUTH_TOKENS_FILE"  # lines of "token:client_id"

# Reserved request-body keys the http layer sets from TRUSTED transport signals
# (a validated token / the client header). Any caller-supplied value under these
# keys is stripped before the trusted value is (re)injected, so identity binding
# can never be spoofed from the request body.
_RESERVED_IDENTITY_KEYS = ("_llmkit_auth_client", "_llmkit_client_header")


def _parse_token_map(text: str) -> dict[str, str]:
    """Parse ``token:client_id`` pairs (one per comma/line) into a map.

    Blank entries and lines starting with ``#`` are ignored; an entry with no
    colon or an empty token/client is skipped. Later entries win on token clash.
    """
    tokens: dict[str, str] = {}
    for chunk in text.replace(",", "\n").splitlines():
        line = chunk.strip()
        if not line or line.startswith("#"):
            continue
        token, sep, client = line.partition(":")
        token = token.strip()
        client = client.strip()
        if not sep or not token or not client:
            continue
        tokens[token] = client
    return tokens


def _load_auth_tokens() -> dict[str, str] | None:
    """Load the configured token->client_id map, or ``None`` when auth is off.

    Sources are unioned: ``LLMKIT_AUTH_TOKENS`` (inline) and
    ``LLMKIT_AUTH_TOKENS_FILE`` (a file of ``token:client_id`` lines). Auth is
    considered ON when EITHER env var is set (even if it parses to zero usable
    tokens — a misconfigured allow-list must fail closed, not open). Read per
    request for simplicity; acceptable for the handful of tokens a trusted-network
    deployment uses.
    """
    inline = os.environ.get(_AUTH_TOKENS_ENV)
    file_path = os.environ.get(_AUTH_TOKENS_FILE_ENV)
    if (inline is None or inline.strip() == "") and (
        file_path is None or file_path.strip() == ""
    ):
        return None
    tokens: dict[str, str] = {}
    if inline:
        tokens.update(_parse_token_map(inline))
    if file_path and file_path.strip():
        try:
            tokens.update(_parse_token_map(_read_text_file(file_path.strip())))
        except OSError as exc:  # pragma: no cover - config error path
            _LOG.warning("could not read LLMKIT_AUTH_TOKENS_FILE: %s", exc)
    return tokens


def _read_text_file(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _bearer_token(headers: Any | None) -> str | None:
    """Extract the bearer token from an Authorization header, or ``None``."""
    value = _header_value(headers, "Authorization")
    if value is None:
        return None
    scheme, sep, token = value.partition(" ")
    if not sep or scheme.strip().lower() != "bearer":
        return None
    token = token.strip()
    return token or None


def _match_token(tokens: dict[str, str], provided: str) -> str | None:
    """Constant-time-compare ``provided`` against every known token.

    Iterates the whole map (no early break) using :func:`hmac.compare_digest` so
    the match does not leak *which* token matched via timing.
    """
    matched: str | None = None
    for known, client in tokens.items():
        if hmac.compare_digest(provided, known):
            matched = client
    return matched


def _auth_error(message: str) -> NormalizedError:
    """v2 error for a rejected/absent bearer token (bound to HTTP 401)."""
    return NormalizedError(
        type="auth_failure",
        source="llmkit",
        retryability="not_retryable",
        safe_message=message,
        http_status=401,
        provider_error_code=None,
        raw_ref=None,
        details={"reason": message},
    )


def _header_value(headers: Any | None, name: str) -> str | None:
    """Read a header value from a mapping-like headers object, tolerating None."""
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    value = getter(name)
    return value if isinstance(value, str) and value.strip() else None


def _inject_client_header(payload: dict[str, Any], headers: Any | None) -> None:
    """Fold the X-LLMKIT-Client header into the parsed request dict.

    Raw HTTP headers never reach ``Service``; the service resolves client
    identity from the request dict alone, so the header (a fallback after
    ``caller.client_id``/``caller.source``) is surfaced under a reserved key.

    First strips any caller-supplied reserved identity keys so a request body can
    never spoof the header/token binding; only trusted transport signals set them.
    """
    for key in _RESERVED_IDENTITY_KEYS:
        payload.pop(key, None)
    value = _header_value(headers, _CLIENT_HEADER)
    if value is not None:
        payload["_llmkit_client_header"] = value


def _first(values: list[str] | None) -> str | None:
    if not values:
        return None
    return values[0]


def _json_object_body(body: bytes | None, path: str) -> dict[str, Any]:
    if body is None:
        raise ValueError(f"POST {path} requires a JSON request body.")
    payload = json.loads(body.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    return payload


def _is_true(values: list[str] | None) -> bool:
    value = _first(values)
    if value is None:
        return False
    return value.lower() in {"1", "true", "yes", "on"}


def _is_stream_payload(payload: dict[str, Any]) -> bool:
    generation = payload.get("generation")
    if isinstance(generation, dict):
        return bool(generation.get("stream"))
    return bool(payload.get("stream"))
