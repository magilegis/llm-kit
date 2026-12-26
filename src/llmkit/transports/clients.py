# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pooled, long-lived httpx clients keyed by transport family.

Every provider call used to build a fresh ``httpx.Client``, which forces a new
TCP + TLS handshake per request and prevents HTTP keep-alive reuse. This module
holds one long-lived, thread-safe ``httpx.Client`` per transport family so that
connections are pooled and reused across requests.

The pool is *installed* by the long-running server (``serve()`` in ``http.py``)
via :func:`llmkit.transports.install_client_pool`. When no pool is
installed (unit tests, direct ``Service`` use) the transports fall back
to per-call client construction, preserving both the pre-existing behavior and
the ``transports.httpx.Client`` monkeypatch seam the test-suite relies on (see
``shared._request_json`` / ``shared._client_stream``).
"""

from __future__ import annotations

import os
import threading

import httpx

# Transport families. Each family gets its own long-lived client so that
# family-specific connection limits/timeouts can diverge later without cross
# contamination, while httpx still pools connections per-host inside a client.
TRANSPORT_FAMILIES = ("openai-compat", "anthropic", "gemini", "codex")

DEFAULT_TIMEOUT = 300.0


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _family_for_provider(provider: str) -> str:
    """Best-effort classification of a provider id into a transport family.

    Used by the shared non-streaming ``_request_json`` helper, which only knows
    the provider id (not the transport object). Streaming call sites pass their
    family explicitly. Misclassification only affects which family bucket holds a
    host's pooled connections (httpx still pools per-host inside a client), never
    correctness.
    """
    name = (provider or "").lower()
    if "anthropic" in name or "claude" in name:
        return "anthropic"
    if "gemini" in name or "google" in name:
        return "gemini"
    if "codex" in name:
        return "codex"
    return "openai-compat"


class ClientPool:
    """Thread-safe holder of one long-lived ``httpx.Client`` per family.

    ``httpx.Client`` is documented as thread-safe, so a single instance can be
    shared across the worker pool. Clients are created lazily on first use and
    all closed together on drain. The client class is resolved through the
    (possibly monkeypatched) ``httpx`` module at *construction* time, so a test
    that patches ``httpx.Client`` before installing a pool still gets the patched
    class; in practice tests do not install a pool at all and hit the per-call
    fallback in ``shared``.
    """

    def __init__(
        self,
        *,
        max_keepalive: int | None = None,
        max_connections: int | None = None,
        keepalive_expiry: float | None = None,
        base_timeout: float | None = None,
    ) -> None:
        self._max_keepalive = (
            max_keepalive
            if max_keepalive is not None
            else _int_env("LLMKIT_HTTP_MAX_KEEPALIVE", 32)
        )
        self._max_connections = (
            max_connections
            if max_connections is not None
            else _int_env("LLMKIT_HTTP_MAX_CONNECTIONS", 128)
        )
        self._keepalive_expiry = (
            keepalive_expiry
            if keepalive_expiry is not None
            else _float_env("LLMKIT_HTTP_KEEPALIVE_EXPIRY", 90.0)
        )
        self._base_timeout = (
            base_timeout
            if base_timeout is not None
            else _float_env("LLMKIT_HTTP_BASE_TIMEOUT", DEFAULT_TIMEOUT)
        )
        self._clients: dict[str, httpx.Client] = {}
        self._lock = threading.Lock()
        self._closed = False

    def _build_client(self) -> httpx.Client:
        limits = httpx.Limits(
            max_keepalive_connections=self._max_keepalive,
            max_connections=self._max_connections,
            keepalive_expiry=self._keepalive_expiry,
        )
        return httpx.Client(limits=limits, timeout=httpx.Timeout(self._base_timeout))

    def client_for(self, family: str) -> httpx.Client:
        key = family if family in TRANSPORT_FAMILIES else "openai-compat"
        with self._lock:
            if self._closed:
                raise RuntimeError("ClientPool is closed")
            client = self._clients.get(key)
            if client is None:
                client = self._build_client()
                self._clients[key] = client
            return client

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"families_open": len(self._clients)}

    def close(self) -> None:
        with self._lock:
            self._closed = True
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            try:
                client.close()
            except Exception:  # pragma: no cover - defensive cleanup
                pass
