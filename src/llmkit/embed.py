# SPDX-License-Identifier: AGPL-3.0-or-later
"""Embeddable, in-process library API for llm-kit.

llm-kit runs equally well as a standalone HTTP server (``python -m
llmkit`` / the ``llmkit`` entry point) or *embedded* directly in
an application process. Both modes drive the exact same
:class:`~llmkit.service.Service`, so behaviour, the v2 request/
response contract, usage accounting, budgets, quotas, and credential rotation
are identical — the only difference is whether requests cross an HTTP boundary.

:class:`LLMKit` is a thin, ergonomic facade over ``Service``. It builds
the versioned v2 request envelope for you (callers pass ``messages`` / ``model``
/ ``endpoint`` and generation kwargs rather than hand-assembling
``schema_version`` / ``caller`` / ``endpoint`` dicts) and mirrors the HTTP read
endpoints (``endpoints()`` / ``catalog()`` / ``usage()`` / ``quota()``).

Embed vs. server:

* **Embed** when a single application owns the process, wants no network hop, and
  is happy to share one Python process with llm-kit (shared usage journal,
  shared pooled HTTP clients). Lowest latency, no serialization.
* **Run the server** when you need multiple/remote clients, a language-agnostic
  boundary, or process isolation between the caller and provider credentials.

Thread-safety: ``Service`` is already driven concurrently by the threaded
HTTP server, so a single :class:`LLMKit` instance is safe to share across
threads. Construct one and call ``complete`` / ``stream`` from many threads.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from llmkit import transports as _transports
from llmkit.handshake import (
    LLMKIT_VERSION,
    PROTOCOL_VERSIONS,
    handshake_document,
)
from llmkit.registry_overrides import REGISTRY_FILE_ENV
from llmkit.service import Service
from llmkit.state import StateStore, utc_now_iso
from llmkit.transports.clients import ClientPool

__all__ = ["LLMKit", "LLMKIT_VERSION", "PROTOCOL_VERSIONS"]


class LLMKit:
    """Embed llm-kit as an in-process library.

    Example::

        from llmkit import LLMKit

        gw = LLMKit()
        resp = gw.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="deepseek-v4-flash",
            endpoint="deepseek-intl-openai",
            max_tokens=64,
        )
        print(resp["response"]["content"])

        for event in gw.stream(
            messages=[{"role": "user", "content": "hi"}],
            model="deepseek-v4-flash",
            endpoint="deepseek-intl-openai",
        ):
            ...

    The returned dicts are the same v2 envelopes the HTTP layer emits.
    """

    def __init__(
        self,
        *,
        state_dir: str | os.PathLike[str] | None = None,
        registry_file: str | os.PathLike[str] | None = None,
        transports: Mapping[str, Any] | None = None,
        client_id: str | None = None,
        service: Service | None = None,
        use_pooled_clients: bool = True,
        exchange_log_path: str | os.PathLike[str] | None = None,
        magic_environment: Mapping[str, Any] | None = None,
    ) -> None:
        """Construct an embedded llm-kit instance.

        Args:
            state_dir: Directory backing the usage journal, health, budgets, and
                quota files. Defaults to llm-kit's standard state directory
                (``$LLMKIT_DIR`` / ``~/.llmkit``).
            registry_file: Path to a ``registry.json`` endpoint-catalog override.
                Sets ``LLMKIT_REGISTRY_FILE``. NOTE: the endpoint registry is
                resolved once per process at import time, so for a custom file to
                take effect it must be visible before ``llmkit`` is first
                imported — prefer setting the env var at process startup. Passing
                it here records the intent (and configures any subprocess that
                re-reads the env) but does not reload an already-frozen registry.
            transports: Optional per-family transport overrides, keyed by
                ``"openai"`` / ``"anthropic"`` / ``"gemini"`` / ``"codex"``.
                Mainly for tests and advanced callers; omit for real providers.
            client_id: Default client identity attributed to every call for usage
                accounting and per-client controls. A per-call ``client_id=``
                overrides it. Mirrors the HTTP ``X-LLMKIT-Client`` / ``caller``
                identity.
            service: An already-constructed :class:`Service` to wrap. When
                given, ``state_dir`` / ``transports`` / ``exchange_log_path`` are
                ignored (the caller owns service construction).
            use_pooled_clients: When true (default) and no process-wide pooled
                HTTP client holder is installed yet, install one so embedded
                completions reuse connections like the server does. It is closed
                by :meth:`close` / context-manager exit only if this instance
                installed it (an existing pool owned by a running server is left
                untouched).
            exchange_log_path: Explicit opt-in to full-content provider-exchange
                JSONL retention at this path (or set ``LLMKIT_EXCHANGE_LOG=1``).
                Ordinary usage accounting and diagnostic receipts are always kept.
        """
        self.client_id = client_id
        if service is not None:
            self._service = service
        else:
            if registry_file is not None:
                os.environ[REGISTRY_FILE_ENV] = str(Path(registry_file).expanduser())
            self._service = self._build_service(
                state_dir=state_dir,
                transports=transports,
                exchange_log_path=exchange_log_path,
                magic_environment=magic_environment,
            )
        # Install a pooled-client holder for connection reuse unless one already
        # exists (e.g. a server is running in this process). Track ownership so we
        # only tear down a pool we created.
        self._owns_pool = False
        if use_pooled_clients and _transports.current_client_pool() is None:
            _transports.install_client_pool(ClientPool())
            self._owns_pool = True

    @staticmethod
    def _build_service(
        *,
        state_dir: str | os.PathLike[str] | None,
        transports: Mapping[str, Any] | None,
        exchange_log_path: str | os.PathLike[str] | None,
        magic_environment: Mapping[str, Any] | None,
    ) -> Service:
        kwargs: dict[str, Any] = {}
        if state_dir is not None:
            kwargs["state_store"] = StateStore(Path(state_dir))
        if exchange_log_path is not None:
            kwargs["exchange_log_path"] = Path(exchange_log_path)
        if magic_environment is not None:
            kwargs["magic_environment"] = dict(magic_environment)
        overrides = dict(transports or {})
        for family, service_kwarg in (
            ("openai", "openai_transport"),
            ("anthropic", "anthropic_transport"),
            ("gemini", "gemini_transport"),
            ("codex", "codex_transport"),
            ("xai", "xai_transport"),
            ("antigravity", "antigravity_transport"),
            ("google_interactions", "google_interactions_transport"),
        ):
            if family in overrides:
                kwargs[service_kwarg] = overrides[family]
        return Service(**kwargs)

    # -- underlying service -------------------------------------------------

    @property
    def service(self) -> Service:
        """The wrapped :class:`Service` (shared server/embed instance)."""
        return self._service

    # -- envelope construction ----------------------------------------------

    def build_envelope(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        model: str,
        endpoint: str,
        client_id: str | None = None,
        provider_id: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
        caller_request_id: str | None = None,
        caller: Mapping[str, Any] | None = None,
        stream: bool = False,
        **generation: Any,
    ) -> dict[str, Any]:
        """Build the v2 request envelope this facade would send for these args.

        Exposed so advanced callers can inspect/modify the exact payload and pass
        it to :meth:`complete_envelope` / :meth:`stream_envelope`.
        """
        generation_block: dict[str, Any] = dict(generation)
        if stream:
            generation_block["stream"] = True
        caller_block: dict[str, Any] = dict(caller or {})
        effective_client = client_id if client_id is not None else self.client_id
        if effective_client is not None and "client_id" not in caller_block:
            caller_block["client_id"] = effective_client
        endpoint_block: dict[str, Any] = {
            "endpoint_id": endpoint,
            "model_id": model,
        }
        if provider_id is not None:
            endpoint_block["provider_id"] = provider_id
        payload: dict[str, Any] = {
            "schema_version": 1,
            "endpoint": endpoint_block,
            "messages": [dict(message) for message in messages],
            "generation": generation_block,
            "tools": [dict(tool) for tool in (tools or ())],
            "metadata": dict(metadata or {}),
        }
        if caller_block:
            payload["caller"] = caller_block
        if trace_id is not None:
            payload["trace_id"] = trace_id
        if caller_request_id is not None:
            payload["caller_request_id"] = caller_request_id
        return payload

    # -- completions --------------------------------------------------------

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        model: str,
        endpoint: str,
        client_id: str | None = None,
        provider_id: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
        caller_request_id: str | None = None,
        caller: Mapping[str, Any] | None = None,
        **generation: Any,
    ) -> dict[str, Any]:
        """Run a non-streaming completion and return the normalized v2 envelope.

        Generation options (``max_tokens``, ``temperature``, ``json_mode``,
        ``tool_choice``, ``extra_body``, and any provider passthrough) are given
        as keyword arguments and folded into the request's ``generation`` block.
        """
        payload = self.build_envelope(
            messages=messages,
            model=model,
            endpoint=endpoint,
            client_id=client_id,
            provider_id=provider_id,
            tools=tools,
            metadata=metadata,
            trace_id=trace_id,
            caller_request_id=caller_request_id,
            caller=caller,
            stream=False,
            **generation,
        )
        return self._service.complete(payload)

    def complete_envelope(
        self, payload: Mapping[str, Any], *, record_usage: bool = True
    ) -> dict[str, Any]:
        """Passthrough: run a completion for a fully-formed v2 request payload."""
        return self._service.complete(dict(payload), record_usage=record_usage)

    def dispatch(self, bundle: Mapping[str, Any], *, record_usage: bool = True) -> dict[str, Any]:
        """Execute one ``magic.dispatch/1`` bundle through the shared core."""
        from llmkit.magic_dispatch import dispatch_magic
        return dispatch_magic(self._service, dict(bundle), record_usage=record_usage)

    def capacity(self, tier: str, *, tiers: Mapping[str, Any] | None = None,
                 environment: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Return ranked capacity facts for a Magic tier without network I/O."""
        from llmkit.magic_dispatch import capacity_magic
        return capacity_magic(self._service, tier, tiers=tiers, environment=environment)

    def tokenize(self, text: str, *, tier: str | None = None, binding: str | None = None,
                 environment: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Measure text for Magic chunk/capacity planning."""
        from llmkit.magic_dispatch import tokenize_magic
        return tokenize_magic(text, tier=tier, binding=binding, environment=environment)

    def execute(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        candidates: Sequence[Mapping[str, Any]] | None = None,
        endpoint: str | None = None,
        model: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
        client_id: str | None = None,
        magic_event_id: str | None = None,
        caller_trace_id: str | None = None,
        request_id: str | None = None,
        output_contract: Mapping[str, Any] | None = None,
        caller: Mapping[str, Any] | None = None,
        **generation: Any,
    ) -> dict[str, Any]:
        """Resolve a ranked candidate chain and dispatch it, returning a receipt.

        Pass either a ranked ``candidates`` chain of ``{endpoint_id, model_id}``
        entries or a single ``endpoint=`` + ``model=`` binding (a 1-element chain).
        Generation options (``max_tokens``, ``temperature``, ``tool_choice``,
        ``thinking_enabled``, ...) are given as keyword arguments and folded into
        the request's ``generation`` block. Returns the execution receipt dict.
        """
        request = self.build_execute_request(
            messages=messages,
            candidates=candidates,
            endpoint=endpoint,
            model=model,
            tools=tools,
            metadata=metadata,
            client_id=client_id,
            magic_event_id=magic_event_id,
            caller_trace_id=caller_trace_id,
            request_id=request_id,
            output_contract=output_contract,
            caller=caller,
            **generation,
        )
        return self._service.execute(request)

    def build_execute_request(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        candidates: Sequence[Mapping[str, Any]] | None = None,
        endpoint: str | None = None,
        model: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
        client_id: str | None = None,
        magic_event_id: str | None = None,
        caller_trace_id: str | None = None,
        request_id: str | None = None,
        output_contract: Mapping[str, Any] | None = None,
        caller: Mapping[str, Any] | None = None,
        **generation: Any,
    ) -> dict[str, Any]:
        """Build the Magic execute request dict this facade would send."""
        if not candidates and not (endpoint and model):
            raise ValueError(
                "execute() requires a 'candidates' chain or an 'endpoint=' + 'model=' pair."
            )
        caller_block: dict[str, Any] = dict(caller or {})
        effective_client = client_id if client_id is not None else self.client_id
        if effective_client is not None and "client_id" not in caller_block:
            caller_block["client_id"] = effective_client
        request: dict[str, Any] = {
            "schema_version": 1,
            "operation": "complete",
            "messages": [dict(message) for message in messages],
            "generation": dict(generation),
            "tools": [dict(tool) for tool in (tools or ())],
            "metadata": dict(metadata or {}),
        }
        if candidates:
            request["candidates"] = [dict(candidate) for candidate in candidates]
        else:
            request["endpoint"] = {"endpoint_id": endpoint, "model_id": model}
        correlation: dict[str, Any] = {}
        if magic_event_id is not None:
            correlation["magic_event_id"] = magic_event_id
        if caller_trace_id is not None:
            correlation["caller_trace_id"] = caller_trace_id
        if correlation:
            request["correlation"] = correlation
        if request_id is not None:
            request["request_id"] = request_id
        if output_contract is not None:
            request["output_contract"] = dict(output_contract)
        if caller_block:
            request["caller"] = caller_block
        return request

    def stream(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        model: str,
        endpoint: str,
        client_id: str | None = None,
        provider_id: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
        trace_id: str | None = None,
        caller_request_id: str | None = None,
        caller: Mapping[str, Any] | None = None,
        **generation: Any,
    ) -> Iterator[dict[str, Any]]:
        """Stream a completion, yielding normalized ``{"event", "data"}`` dicts.

        Mirrors the SSE stream the HTTP server emits (``stream.start`` /
        ``content.delta`` / ``usage.update`` / ``stream.end`` / ``stream.error``)
        but as plain dicts instead of ``text/event-stream`` bytes.
        """
        payload = self.build_envelope(
            messages=messages,
            model=model,
            endpoint=endpoint,
            client_id=client_id,
            provider_id=provider_id,
            tools=tools,
            metadata=metadata,
            trace_id=trace_id,
            caller_request_id=caller_request_id,
            caller=caller,
            stream=True,
            **generation,
        )
        return self.stream_envelope(payload)

    def stream_envelope(
        self, payload: Mapping[str, Any], *, record_usage: bool = True
    ) -> Iterator[dict[str, Any]]:
        """Passthrough: stream normalized event dicts for a v2 request payload."""
        for event in self._service.stream_complete(
            dict(payload), record_usage=record_usage
        ):
            yield event.to_dict()

    def stream_sse(
        self, payload: Mapping[str, Any], *, record_usage: bool = True
    ) -> Iterator[bytes]:
        """Passthrough: stream raw Server-Sent-Event bytes (as the HTTP layer does)."""
        yield from self._service.stream_complete_sse(
            dict(payload), record_usage=record_usage
        )

    # -- discovery ----------------------------------------------------------

    def handshake(self) -> dict[str, Any]:
        """Return the connect-time version handshake (mirrors GET /api/handshake).

        Embedded callers get the SAME discovery document as the HTTP and UDS
        surfaces — the truthful operations/features set that is the sole
        capability source. Per-endpoint capability flags are discovered via
        :meth:`endpoints` (the document points there rather than recomputing).
        """
        return handshake_document(self._service)

    # -- read accessors (mirror the HTTP GETs) ------------------------------

    def models(self, *, endpoint_id: str | None = None, refresh: bool = False) -> dict[str, Any]:
        """Configured models (mirrors the models view of /api/catalog)."""
        rows = self._service.models(endpoint_id=endpoint_id, refresh=refresh)
        return {"generated_at": utc_now_iso(), "models": rows}

    def endpoints(
        self, *, refresh_models: bool = False, run_smoke: bool = False
    ) -> dict[str, Any]:
        """Routable endpoints with health/budget overlay (mirrors GET /api/endpoints)."""
        return {
            "generated_at": utc_now_iso(),
            "endpoints": self._service.endpoints(
                refresh_models=refresh_models, run_smoke=run_smoke
            ),
        }

    def catalog(
        self, *, refresh_models: bool = False, run_smoke: bool = False
    ) -> dict[str, Any]:
        """Full provider/endpoint/model/pricing/usage catalog (mirrors GET /api/catalog)."""
        return self._service.catalog(
            refresh_models=refresh_models, run_smoke=run_smoke
        )

    def usage(self, *, client: str | None = None) -> dict[str, Any]:
        """Usage summary with quota digest (mirrors GET /api/usage)."""
        return self._service.usage(client=client)

    def quota(self) -> dict[str, Any]:
        """Per-endpoint/credential quota windows and 429s (mirrors GET /api/quota)."""
        return self._service.quota()

    def budgets(self) -> dict[str, Any]:
        """Per-endpoint budget policies and current spend (mirrors GET /api/budgets)."""
        return self._service.budgets()

    # -- provider onboarding / passive authentication -----------------------

    def providers(self) -> dict[str, Any]:
        """Provider descriptors with auth state and model availability."""
        return self._service.providers()

    def auth_status(self) -> dict[str, Any]:
        """Passive credential inspection; never refreshes or writes credentials."""
        return self._service.auth_status()

    def auth_accounts(self) -> dict[str, Any]:
        """Configured account/credential slots without secret values."""
        return self._service.auth_accounts()

    def auth_login_start(self, provider: str, method: str | None = None) -> dict[str, Any]:
        """Start an OAuth device/browser login session."""
        return self._service.auth_login_start(provider, method)

    def auth_login_poll(self, session_id: str) -> dict[str, Any]:
        """Advance one login session when its polling interval has elapsed."""
        return self._service.auth_login_poll(session_id)

    def auth_login_submit(self, session_id: str, input_text: str) -> dict[str, Any]:
        """Submit a pasted authorization code/redirect URL for browser login."""
        return self._service.auth_login_submit(session_id, input_text)

    def auth_login_cancel(self, session_id: str) -> dict[str, Any]:
        """Cancel an active login session."""
        return self._service.auth_login_cancel(session_id)

    def auth_logout(self, provider: str | None = None, *, setting_id: str | None = None) -> dict[str, Any]:
        """Remove llm-kit-owned credentials, preserving external app stores."""
        return self._service.auth_logout(provider, setting_id=setting_id)

    def endpoint_configure(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Configure a local/custom endpoint or an API-key credential without inference."""
        return self._service.endpoint_configure(dict(payload))

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        """Close pooled HTTP clients this instance installed. Idempotent."""
        if self._owns_pool:
            _transports.close_client_pool()
            self._owns_pool = False

    def __enter__(self) -> LLMKit:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
