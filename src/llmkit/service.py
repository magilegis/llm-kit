# SPDX-License-Identifier: AGPL-3.0-or-later
"""LLMKit service layer: registry, budgets, health, and normalized execution."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from llmkit._provider_base import LLMMessage, RateLimitError
from llmkit._tokens import count_tokens
from llmkit.capabilities import completion_capabilities
from llmkit.codex_auth import (
    CODEX_ACCOUNT_SETTING_ID,
    CODEX_AUTH_SETTING_ID,
    codex_login_instruction,
    load_codex_access_token,
)
from llmkit.endpoints import (
    endpoint_catalog_overlay,
    endpoint_metadata,
    resolve_model_id,
    streaming_mode_for_endpoint,
)
from llmkit.onboarding import configure_endpoint, provider_descriptors
from llmkit.provider_auth import (
    all_credential_statuses,
    endpoint_credential_status,
    login_cancel,
    login_poll,
    login_start,
    login_submit,
    logout,
    oauth_status,
    resolve_setting_value,
)
from llmkit.errors import (
    MalformedProviderResponseError,
    RequestValidationError,
    ServiceBudgetExceededError,
    normalize_exception,
)
from llmkit.receipt import build_execute_receipt
from llmkit.registry import (
    LAST_VERIFIED_ON,
    get_endpoint,
    get_endpoints,
    list_providers,
    list_setting_env_candidates,
)
from llmkit.resolver import (
    CandidateRef,
    apply_provider_defaults,
    as_magic_request,
    evaluate_candidate,
    resolve,
)
from llmkit.state import (
    DEFAULT_CLIENT_ID,
    StateStore,
    normalize_client_id,
    utc_now_iso,
)
from llmkit.tools_ir import to_canonical_tools
from llmkit.tool_contract import TRANSPORTS
from llmkit.trace import TraceIdentity, new_trace_identity
from llmkit.transports import (
    DEFAULT_TIMEOUT,
    TRANSPORT_RATE_LIMIT_WAIT_CAP_SECONDS,
    AnthropicCompatTransport,
    AntigravityAcpTransport,
    CodexResponsesTransport,
    GoogleInteractionsTransport,
    GeminiDirectRestTransport,
    MidStreamDisconnectError,
    OpenAICompatTransport,
    XAIResponsesTransport,
    fetch_gemini_models,
    fetch_public_openrouter_models,
    is_pre_response_transport_error,
    is_stream_disconnect_error,
    transport_retry_attempts,
    transport_retry_backoff_seconds,
)
from llmkit.types import (
    EndpointModel,
    ProviderEndpoint,
    BudgetPolicy,
    CompletionRequest,
    CompletionStreamEvent,
    HealthState,
    NormalizedResponse,
    PricingMetadata,
)
from llmkit.xai_auth import (
    XAI_AUTH_SETTING_ID,
    load_xai_access_token,
    xai_login_instruction,
)
from llmkit.verification import (
    credential_fingerprint,
    endpoint_config_fingerprint,
    health_matches_configuration,
    verification_details,
)
from llmkit.xai_billing import XAISubscriptionBalanceProbe

# Cooldown deprioritization (default on, pure evidence): a credential whose most
# recent observed 429 is still inside its cooldown window is rotated to the END of
# the order. An observed ``retry_after`` sets the window (bounded by the cap so a
# pathological value cannot cool a credential forever); with no ``retry_after`` a
# conservative default is used.
CREDENTIAL_COOLDOWN_RETRY_AFTER_CAP_SECONDS = 120.0
CREDENTIAL_COOLDOWN_DEFAULT_SECONDS = 30.0


def _provider_transport_timeout(endpoint: Any) -> float:
    """Keep the HTTP inactivity timeout outside the endpoint lifecycle windows.

    The lifecycle watchdog owns phase-aware expiry.  The underlying synchronous
    HTTP transport cannot change its read timeout after the first event, so use
    the largest configured pre-event/stall window.  Endpoints without explicit
    overrides retain the historical 300-second transport timeout.
    """
    configured = (
        getattr(endpoint, "time_to_first_event_seconds", None),
        getattr(endpoint, "stream_stall_seconds", None),
    )
    return max(
        (
            DEFAULT_TIMEOUT,
            *(float(value) for value in configured if value is not None),
        )
    )


class BudgetExceededError(ServiceBudgetExceededError):
    """Raised when a request exceeds an enforced budget policy."""


class Service:
    """High-level LLMKit service used by the HTTP API and CLI server command."""

    def __init__(
        self,
        *,
        state_store: StateStore | None = None,
        openai_transport: OpenAICompatTransport | None = None,
        anthropic_transport: AnthropicCompatTransport | None = None,
        gemini_transport: GeminiDirectRestTransport | None = None,
        codex_transport: CodexResponsesTransport | None = None,
        xai_transport: XAIResponsesTransport | None = None,
        antigravity_transport: AntigravityAcpTransport | None = None,
        google_interactions_transport: GoogleInteractionsTransport | None = None,
        exchange_log_path: Path | None = None,
        magic_environment: dict[str, Any] | None = None,
    ) -> None:
        self.state = state_store or StateStore()
        self.magic_environment = deepcopy(magic_environment) if isinstance(magic_environment, dict) else None
        self.openai_transport = openai_transport or OpenAICompatTransport()
        self.anthropic_transport = anthropic_transport or AnthropicCompatTransport()
        self.gemini_transport = gemini_transport or GeminiDirectRestTransport()
        self.codex_transport = codex_transport or CodexResponsesTransport()
        self.xai_transport = xai_transport or XAIResponsesTransport()
        self.antigravity_transport = antigravity_transport or AntigravityAcpTransport()
        self.google_interactions_transport = google_interactions_transport or GoogleInteractionsTransport()
        self.exchange_log_path = exchange_log_path or (self.state.root / "provider-exchanges.jsonl")
        # Full-content provider exchange retention is opt-in. Explicitly passing
        # ``exchange_log_path=`` or setting LLMKIT_EXCHANGE_LOG=1 opts in; ordinary
        # usage accounting and diagnostic call receipts remain always available.
        self.exchange_log_enabled = exchange_log_path is not None or _exchange_log_enabled()
        self._xai_balance_probe = XAISubscriptionBalanceProbe(
            self.state.root / "private" / "xai-subscription-balances.json"
        )
        # Serialize provider-exchange appends with their size-based rotation so a
        # rotate + append pair is atomic across concurrent completions.
        self._exchange_log_lock = threading.Lock()
        # Running byte size of the active exchange log, initialized lazily from a
        # single stat() so the hot path never stats per append.
        self._exchange_log_size: int | None = None
        # Per-(endpoint_id, model_id) static pricing cache. The non-refresh model
        # set is the immutable endpoint registry, so the resolved PricingMetadata
        # never changes for a given pair — cache it and skip the per-request
        # linear model scan under _estimate_actual_cost. ``None`` is a cached
        # "no pricing for this pair" answer.
        self._pricing_cache: dict[tuple[str, str], PricingMetadata | None] = {}

    def catalog(self, *, refresh_models: bool = False, run_smoke: bool = False) -> dict[str, Any]:
        return {
            "generated_at": utc_now_iso(),
            "last_verified_on": LAST_VERIFIED_ON,
            "providers": list_providers(),
            "endpoints": self.endpoints(refresh_models=refresh_models, run_smoke=run_smoke),
            "models": self.models(refresh=refresh_models),
            "pricing": self.pricing(refresh=refresh_models),
            "usage": self.usage(),
            "budgets": self.budgets(),
        }

    def endpoints(
        self,
        *,
        refresh_models: bool = False,
        run_smoke: bool = False,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        # Read the persisted health map once per invocation instead of
        # re-reading health.json from disk for every endpoint. When smoke tests
        # run they rewrite health, so fall back to per-endpoint fresh reads.
        health_states = None if run_smoke else self.state.read_health()
        # Read the budget-override file once for the whole listing instead of
        # re-reading and re-parsing budgets.json once per endpoint.
        budget_overrides = self.state.read_budget_overrides()
        for endpoint in get_endpoints():
            if run_smoke:
                self.smoke_test(endpoint.id)
            health = self.health_for_endpoint(endpoint.id, health_states=health_states)
            budget = self.state.budget_for_endpoint(endpoint.id, overrides=budget_overrides)
            endpoint_dict = endpoint.to_dict()
            endpoint_dict.update(endpoint_catalog_overlay(endpoint))
            if refresh_models:
                endpoint_dict["models"] = [
                    model.to_dict()
                    for model in self._models_for_endpoint(endpoint.id, refresh=True)
                ]
            endpoint_dict["health"] = health.to_dict()
            endpoint_dict["auth"] = endpoint_credential_status(endpoint)
            if endpoint.provider_id == "deepseek":
                endpoint_dict["balance_health"] = self.balance_health_for_endpoint(
                    endpoint.id, health_states=health_states
                ).to_dict()
            endpoint_dict["budget_policy"] = budget.to_dict()
            rows.append(endpoint_dict)
        return rows

    def models(
        self, *, endpoint_id: str | None = None, refresh: bool = False
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        endpoints = [get_endpoint(endpoint_id)] if endpoint_id else list(get_endpoints())
        for endpoint in endpoints:
            for model in self._models_for_endpoint(endpoint.id, refresh=refresh):
                row = model.to_dict()
                row["endpoint_id"] = endpoint.id
                row["provider_id"] = endpoint.provider_id
                row["region"] = endpoint.region
                rows.append(row)
        if rows:
            from llmkit.onboarding import model_rows_with_availability

            rows = model_rows_with_availability(self, rows)
        return rows

    def providers(self) -> dict[str, Any]:
        """Provider onboarding descriptors over the existing endpoint registry."""
        return provider_descriptors(self)

    def auth_status(self) -> dict[str, Any]:
        """Passive credential status (no refresh, login, or external writes)."""
        return all_credential_statuses()

    def auth_accounts(self) -> dict[str, Any]:
        """List configured account/credential slots without exposing secrets."""
        from llmkit.provider_auth import OAUTH_PROVIDERS

        accounts: list[dict[str, Any]] = []
        for provider_id in sorted(OAUTH_PROVIDERS):
            status = oauth_status(provider_id)
            if status.get("configured") or status.get("expired") or status.get("source"):
                accounts.append(
                    {
                        "provider_id": provider_id,
                        "kind": "oauth",
                        "active": bool(status.get("configured")),
                        "state": status.get("state"),
                        "source": status.get("source"),
                        "account_id": status.get("account_id"),
                        "expires_at": status.get("expires_at"),
                    }
                )
        statuses = all_credential_statuses()
        for setting_id, status in sorted(statuses.get("settings", {}).items()):
            if status.get("kind") != "api_key" or not status.get("configured"):
                continue
            accounts.append(
                {
                    "provider_id": None,
                    "kind": "api_key",
                    "setting_id": setting_id,
                    "active": True,
                    "state": status.get("state"),
                    "source": status.get("source"),
                }
            )
        return {
            "generated_at": utc_now_iso(),
            "passive": True,
            "accounts": accounts,
        }

    def auth_login_start(self, provider: str, method: str | None = None) -> dict[str, Any]:
        return login_start(provider, method)

    def auth_login_poll(self, session_id: str) -> dict[str, Any]:
        return login_poll(session_id)

    def auth_login_submit(self, session_id: str, input_text: str) -> dict[str, Any]:
        return login_submit(session_id, input_text)

    def auth_login_cancel(self, session_id: str) -> dict[str, Any]:
        return login_cancel(session_id)

    def auth_logout(self, provider: str | None = None, *, setting_id: str | None = None) -> dict[str, Any]:
        return logout(provider, setting_id=setting_id)

    def endpoint_configure(self, payload: dict[str, Any]) -> dict[str, Any]:
        return configure_endpoint(self, payload)

    def pricing(
        self,
        *,
        endpoint_id: str | None = None,
        refresh: bool = False,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        endpoints = [get_endpoint(endpoint_id)] if endpoint_id else list(get_endpoints())
        for endpoint in endpoints:
            for model in self._models_for_endpoint(endpoint.id, refresh=refresh):
                rows.append(
                    {
                        "endpoint_id": endpoint.id,
                        "provider_id": endpoint.provider_id,
                        "region": endpoint.region,
                        "model": model.id,
                        "pricing": model.pricing.to_dict(),
                    }
                )
        return rows

    def usage(self, *, client: str | None = None) -> dict[str, Any]:
        summary = self.state.summarize_usage(client=client)
        # Additive compact quota digest (endpoint aggregates); the full per-window,
        # per-credential view lives at GET /api/quota.
        summary["quota"] = self.state.quota_summary()
        return summary

    def quota(self) -> dict[str, Any]:
        """Per-endpoint (and per-credential) quota windows, limits, and 429s."""
        return self.state.quota_report()

    def _poll_xai_subscription_balances(self, stop_event: threading.Event) -> None:
        """Run the private xAI balance poller; no data enters public quota APIs."""
        self._xai_balance_probe.run(stop_event)

    def budgets(self) -> dict[str, Any]:
        records = self.state.read_usage()
        now = datetime.now(UTC)
        day_prefix = now.date().isoformat()
        month_prefix = f"{now.year:04d}-{now.month:02d}"

        endpoint_rows: list[dict[str, Any]] = []
        budget_overrides = self.state.read_budget_overrides()
        for endpoint in get_endpoints():
            budget = self.state.budget_for_endpoint(endpoint.id, overrides=budget_overrides)
            day_cost = 0.0
            month_cost = 0.0
            for record in records:
                if record.endpoint_id != endpoint.id or record.estimated_cost_usd is None:
                    continue
                if record.timestamp.startswith(day_prefix):
                    day_cost += record.estimated_cost_usd
                if record.timestamp.startswith(month_prefix):
                    month_cost += record.estimated_cost_usd
            endpoint_rows.append(
                {
                    "endpoint_id": endpoint.id,
                    "provider_id": endpoint.provider_id,
                    "budget_policy": budget.to_dict(),
                    "current_usage": {
                        "day_cost_usd": round(day_cost, 12),
                        "month_cost_usd": round(month_cost, 12),
                    },
                }
            )

        return {
            "generated_at": utc_now_iso(),
            "endpoints": endpoint_rows,
        }

    def complete(self, payload: dict[str, Any], *, record_usage: bool = True) -> dict[str, Any]:
        trace = new_trace_identity(payload)
        request: CompletionRequest | None = None
        endpoint = None
        model_id = self._extract_payload_model_id(payload)

        try:
            request = self._parse_completion_request(payload)
            model_id = request.model
            endpoint = get_endpoint(request.endpoint_id)
            if not endpoint.available:
                raise ValueError(
                    f"Endpoint '{endpoint.id}' is currently unavailable: {endpoint.notes or 'not enabled'}"
                )

            validate = getattr(self._transport_for_endpoint(endpoint), "validate_request", None)
            if validate is not None:
                validate(endpoint, request)
            credential_options = self._request_credentials(endpoint, request)
            if self._endpoint_requires_credential(endpoint) and not credential_options:
                raise ValueError(self._missing_credential_message(endpoint))

            endpoint_budget = self.state.budget_for_endpoint(endpoint.id)
            effective_budget = self._merge_budget(endpoint_budget, request.budget_policy)
            estimated_preflight_cost = self._estimate_request_cost(
                endpoint.id, request.model, request.messages, request.max_tokens
            )
            estimate_unavailable_reason = (
                "max_tokens was omitted, so llmkit cannot estimate max output-token cost before "
                "the provider responds."
                if request.max_tokens is None
                else None
            )
            budget_messages = self._enforce_budget(
                endpoint_id=endpoint.id,
                budget=effective_budget,
                estimated_request_cost=estimated_preflight_cost,
                estimate_unavailable_reason=estimate_unavailable_reason,
                client_id=request.client_id,
            )

            response = self._call_transport(endpoint, request, record_usage=record_usage)
            response = self._ensure_normalized_response(response)
            cache_tokens = self._extract_cache_tokens(response)
            actual_cost = self._response_actual_cost(
                endpoint.id,
                response.model or request.model,
                response.input_tokens,
                response.output_tokens,
                response.cost_breakdown,
                cached_input_tokens=cache_tokens["cached_input_tokens"] or 0,
                cache_miss_input_tokens=cache_tokens["cache_miss_tokens"],
            )
            # Subscription/quota endpoints: per-token real cost is Not Applicable,
            # so null-and-flag it (billing marker) and, if a virtual reference rate
            # is declared, surface a comparison-only virtual cost. Never budget math.
            billing = self._billing_marker(endpoint)
            virtual_cost: float | None = None
            if billing is not None:
                virtual_cost = self._virtual_cost(
                    endpoint,
                    response.model or request.model,
                    response.input_tokens,
                    response.output_tokens,
                    cached_input_tokens=cache_tokens["cached_input_tokens"] or 0,
                    cache_miss_input_tokens=cache_tokens["cache_miss_tokens"],
                )
                actual_cost = None
            elif actual_cost is None:
                budget_messages.append(
                    "Exact post-call cost could not be estimated from the configured "
                    "pricing metadata."
                )

            raw_refs = self._record_provider_exchange(
                trace=trace,
                endpoint=endpoint,
                request=request,
                normalized_response=response,
                normalized_error=None,
            )

            if record_usage:
                # FINALIZE (success): supersede the dispatched attempt's preflight
                # estimate with the provider's actual usage/cost.
                self.state.append_finalize(
                    call_id=self._response_call_id(response),
                    endpoint_id=endpoint.id,
                    provider_id=endpoint.provider_id,
                    model=response.model or request.model,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    actual_cost_usd=actual_cost,
                    result="success",
                    finish_reason=response.finish_reason,
                    prompt_preview=self._prompt_preview(request.messages),
                    request_id=response.request_id or trace.llmkit_request_id,
                    client=request.client_id,
                    cached_input_tokens=cache_tokens["cached_input_tokens"],
                    cache_write_tokens=cache_tokens["cache_write_tokens"],
                    cache_savings_usd=(
                        None
                        if billing is not None
                        else self._cache_savings_usd(
                            endpoint,
                            response,
                            cache_tokens["cached_input_tokens"] or 0,
                            cache_tokens["cache_write_tokens"] or 0,
                        )
                    ),
                    auth_secret_id=self._response_auth_secret_id(response),
                    billing=billing,
                    virtual_cost_usd=virtual_cost,
                )

            return self._completion_success(
                trace=trace,
                endpoint=endpoint,
                request=request,
                response=response,
                actual_cost=actual_cost,
                raw_refs=raw_refs,
                budget_warnings=budget_messages,
                attempts=_attempts_from_response(response),
                billing=billing,
                virtual_cost=virtual_cost,
            )
        except Exception as exc:
            raw_refs = self._record_provider_exchange(
                trace=trace,
                endpoint=endpoint,
                request=request,
                normalized_response=None,
                normalized_error=exc,
            )
            # FINALIZE (error): if a provider dispatch actually happened it left a
            # preflight keyed on this call_id; supersede it with a zero-cost error
            # finalize so the orphan does not linger as visible estimated spend.
            if record_usage and endpoint is not None and request is not None:
                call_id = getattr(exc, "llmkit_call_id", None)
                if call_id is not None:
                    self._finalize_error(endpoint, request, trace, exc, str(call_id))
            normalized_error = normalize_exception(exc, raw_ref=raw_refs["provider_response_ref"])
            return self._completion_error(
                trace=trace,
                endpoint=endpoint,
                model_id=model_id,
                error=normalized_error.to_dict(),
                attempts=_attempts_from_exception(exc),
            )

    def stream_complete(
        self,
        payload: dict[str, Any],
        *,
        record_usage: bool = True,
    ) -> Any:
        """Yield v2 completion stream events for a streaming request."""
        trace = new_trace_identity(payload)
        request: CompletionRequest | None = None
        endpoint = None
        model_id = self._extract_payload_model_id(payload)
        started = False

        try:
            request = self._parse_completion_request(payload)
            request = replace(request, stream=True)
            model_id = request.model
            endpoint = get_endpoint(request.endpoint_id)
            if not endpoint.available:
                raise ValueError(
                    f"Endpoint '{endpoint.id}' is currently unavailable: {endpoint.notes or 'not enabled'}"
                )

            validate = getattr(self._transport_for_endpoint(endpoint), "validate_request", None)
            if validate is not None:
                validate(endpoint, request)
            credential_options = self._request_credentials(endpoint, request)
            if self._endpoint_requires_credential(endpoint) and not credential_options:
                raise ValueError(self._missing_credential_message(endpoint))

            endpoint_budget = self.state.budget_for_endpoint(endpoint.id)
            effective_budget = self._merge_budget(endpoint_budget, request.budget_policy)
            budget_messages = self._enforce_budget(
                endpoint_id=endpoint.id,
                budget=effective_budget,
                estimated_request_cost=self._estimate_request_cost(
                    endpoint.id,
                    request.model,
                    request.messages,
                    request.max_tokens,
                ),
                estimate_unavailable_reason=(
                    "max_tokens was omitted, so llmkit cannot estimate max output-token "
                    "cost before the provider responds."
                    if request.max_tokens is None
                    else None
                ),
                client_id=request.client_id,
            )

            yield self._stream_start_event(trace, endpoint, request)
            started = True
            mode = streaming_mode_for_endpoint(endpoint)
            if mode == "disabled":
                raise ValueError(f"Streaming is disabled for endpoint '{endpoint.id}'.")

            if mode == "simulated" or not hasattr(
                self._transport_for_endpoint(endpoint),
                "stream_complete",
            ):
                response = self._call_transport(endpoint, request, record_usage=record_usage)
                response = self._ensure_normalized_response(response)
                if response.output_text:
                    yield CompletionStreamEvent(
                        event="content.delta",
                        data={
                            "delta": response.output_text,
                            "accumulated_length": len(response.output_text),
                            "simulated": True,
                        },
                    )
            else:
                response = yield from self._native_stream_events(
                    endpoint, request, record_usage=record_usage
                )

            cache_tokens = self._extract_cache_tokens(response)
            actual_cost = self._response_actual_cost(
                endpoint.id,
                response.model or request.model,
                response.input_tokens,
                response.output_tokens,
                response.cost_breakdown,
                cached_input_tokens=cache_tokens["cached_input_tokens"] or 0,
                cache_miss_input_tokens=cache_tokens["cache_miss_tokens"],
            )
            # Subscription/quota: null-and-flag real cost; optional virtual cost.
            billing = self._billing_marker(endpoint)
            virtual_cost: float | None = None
            if billing is not None:
                virtual_cost = self._virtual_cost(
                    endpoint,
                    response.model or request.model,
                    response.input_tokens,
                    response.output_tokens,
                    cached_input_tokens=cache_tokens["cached_input_tokens"] or 0,
                    cache_miss_input_tokens=cache_tokens["cache_miss_tokens"],
                )
                actual_cost = None
            raw_refs = self._record_provider_exchange(
                trace=trace,
                endpoint=endpoint,
                request=request,
                normalized_response=response,
                normalized_error=None,
            )
            if record_usage:
                # FINALIZE (success): supersede the streamed attempt's preflight
                # estimate with the provider's actual usage/cost.
                self.state.append_finalize(
                    call_id=self._response_call_id(response),
                    endpoint_id=endpoint.id,
                    provider_id=endpoint.provider_id,
                    model=response.model or request.model,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    actual_cost_usd=actual_cost,
                    result="success",
                    finish_reason=response.finish_reason,
                    prompt_preview=self._prompt_preview(request.messages),
                    request_id=response.request_id or trace.llmkit_request_id,
                    client=request.client_id,
                    cached_input_tokens=cache_tokens["cached_input_tokens"],
                    cache_write_tokens=cache_tokens["cache_write_tokens"],
                    cache_savings_usd=(
                        None
                        if billing is not None
                        else self._cache_savings_usd(
                            endpoint,
                            response,
                            cache_tokens["cached_input_tokens"] or 0,
                            cache_tokens["cache_write_tokens"] or 0,
                        )
                    ),
                    auth_secret_id=self._response_auth_secret_id(response),
                    billing=billing,
                    virtual_cost_usd=virtual_cost,
                )
            yield CompletionStreamEvent(
                event="usage.update",
                data=self._completion_usage(
                    endpoint, response, actual_cost, billing=billing, virtual_cost=virtual_cost
                ),
            )
            stream_end_data = {
                "finish_reason": response.finish_reason,
                "endpoint": _strip_schema_version(
                    endpoint_metadata(
                        endpoint,
                        request.model,
                        resolved_model_id=response.model
                        or resolve_model_id(endpoint, request.model),
                    )
                ),
                "capabilities": completion_capabilities(endpoint, request.model),
                "usage": self._completion_usage(
                    endpoint, response, actual_cost, billing=billing, virtual_cost=virtual_cost
                ),
                "raw_refs": raw_refs,
                "provider_metadata": self._provider_metadata(response, budget_messages),
            }
            continuity_blocks = self._response_provider_continuity_blocks(response)
            if continuity_blocks:
                stream_end_data["provider_continuity_blocks"] = continuity_blocks
            yield CompletionStreamEvent(
                event="stream.end",
                data=stream_end_data,
            )
        except Exception as exc:
            raw_refs = self._record_provider_exchange(
                trace=trace,
                endpoint=endpoint,
                request=request,
                normalized_response=None,
                normalized_error=exc,
            )
            # FINALIZE (error): a mid-stream disconnect streamed (and billed)
            # partial tokens, so finalize with that partial usage; other
            # dispatched failures finalize at zero cost. Both supersede the
            # attempt's preflight estimate so it does not linger as spend.
            if record_usage and endpoint is not None and request is not None:
                if isinstance(exc, MidStreamDisconnectError):
                    partial = exc.partial_usage
                    partial_input = _int_or_none(partial.get("input_tokens")) or 0
                    partial_output = _int_or_none(partial.get("output_tokens")) or 0
                    partial_cost = self._response_actual_cost(
                        endpoint.id, request.model, partial_input, partial_output, {}
                    )
                    self.state.append_finalize(
                        call_id=exc.call_id,
                        endpoint_id=endpoint.id,
                        provider_id=endpoint.provider_id,
                        model=request.model,
                        input_tokens=partial_input,
                        output_tokens=partial_output,
                        actual_cost_usd=partial_cost,
                        result="error",
                        finish_reason=exc.finish_reason,
                        prompt_preview=self._prompt_preview(request.messages),
                        request_id=trace.llmkit_request_id,
                        error_type=exc.__class__.__name__,
                        client=request.client_id,
                    )
                else:
                    call_id = getattr(exc, "llmkit_call_id", None)
                    if call_id is not None:
                        self._finalize_error(endpoint, request, trace, exc, str(call_id))
            normalized_error = normalize_exception(exc, raw_ref=raw_refs["provider_response_ref"])
            if not started:
                yield CompletionStreamEvent(
                    event="stream.start",
                    data={
                        "trace_id": trace.trace_id,
                        "llmkit_request_id": trace.llmkit_request_id,
                        "caller_request_id": trace.caller_request_id,
                        "endpoint": (
                            self._unknown_endpoint_metadata(model_id)
                            if endpoint is None
                            else _strip_schema_version(endpoint_metadata(endpoint, model_id))
                        ),
                    },
                )
            error_data: dict[str, Any] = {
                "trace": trace.to_dict(),
                "endpoint": (
                    self._unknown_endpoint_metadata(model_id)
                    if endpoint is None
                    else _strip_schema_version(endpoint_metadata(endpoint, model_id))
                ),
                "error": normalized_error.to_dict(),
            }
            # Mid-stream disconnect fidelity: deltas were streamed and billed, so
            # the terminal event must carry the partial usage rather than a bare
            # error. These fields are additive; the consumer still stops on
            # stream.error and ignores unknown keys.
            if isinstance(exc, MidStreamDisconnectError):
                error_data["finish_reason"] = exc.finish_reason
                error_data["content_delta_count"] = exc.content_delta_count
                error_data["partial_usage"] = dict(exc.partial_usage)
                error_data["call_id"] = exc.call_id
            stream_attempts = _attempts_from_exception(exc)
            if stream_attempts:
                error_data["attempts"] = stream_attempts
                error_data["attempts_count"] = len(stream_attempts)
            yield CompletionStreamEvent(
                event="stream.error",
                data=error_data,
            )

    def stream_complete_sse(self, payload: dict[str, Any], *, record_usage: bool = True) -> Any:
        """Yield Server-Sent Event bytes for an HTTP streaming binding."""
        for event in self.stream_complete(payload, record_usage=record_usage):
            yield _sse_event(event)

    # -- Magic-ready execute() --------------------------------------------

    def execute(self, request: dict[str, Any], *, record_usage: bool = True) -> dict[str, Any]:
        """Resolve a ranked candidate chain and dispatch the first compatible one.

        Takes an authored Magic request (semantic request + ranked candidate
        chain), resolves the first candidate that can honor it WITHOUT weakening
        the request, dispatches it via the EXISTING ``complete()`` machinery, and
        returns an execution RECEIPT (a plain JSON-serializable dict Magic embeds
        verbatim). Additive: ``complete()`` is untouched.

        Behaviour:

        * No statically compatible candidate -> ``candidate_exhausted`` error
          receipt with NO provider I/O (the candidates ledger records every skip).
        * A compatible candidate is dispatched. If it fails at dispatch for a
          provider-side quota/cooldown/rate-limit reason and further candidates
          remain, it is recorded as a dispatch-time skip and the next candidate is
          tried (candidate-level fallback).
        * Otherwise the receipt carries the dispatched response, usage, the full
          candidates ledger, provider attempts, applied provider defaults, and the
          registry/configuration revisions.
        """
        parsed = self._parse_magic_request(request)
        magic = as_magic_request(
            {
                "messages": parsed["messages"],
                "tools": parsed["tools"],
                "generation": parsed["generation"],
                "output_contract": parsed["output_contract"],
            }
        )
        candidates: list[CandidateRef] = parsed["candidates"]
        correlation: dict[str, Any] = parsed["correlation"]
        request_id: str = parsed["request_id"]
        config_overlay = self._execute_config_overlay()

        # A pure static pass supplies the requirements and confirms whether any
        # candidate is compatible at all; the dispatch loop below re-uses the
        # requirements so the two never diverge.
        static = resolve(magic, candidates)
        requirements = static.requirements

        ledger: list[dict[str, Any]] = []
        applied_defaults: list[dict[str, Any]] = []
        # Envelopes for compatible candidates that FAILED at dispatch with a
        # provider error (rate-limit/quota). Retained so an exhausted chain can
        # surface the real structured provider error instead of a flat
        # candidate_exhausted that would erase the 429 evidence.
        dispatch_failures: list[dict[str, Any]] = []

        for ref in candidates:
            endpoint = self._safe_endpoint(ref.endpoint_id)
            model = endpoint.model_by_id(ref.model_id) if endpoint is not None else None
            if endpoint is None or (model is None and not endpoint.allow_custom_model):
                ledger.append(self._ledger_unresolved(ref, endpoint))
                continue
            verdict = evaluate_candidate(endpoint, model, magic, requirements)
            if not verdict.compatible:
                ledger.append(
                    {
                        "endpoint_id": ref.endpoint_id,
                        "model_id": ref.model_id,
                        "outcome": "skipped",
                        "reason": verdict.conflict.to_dict() if verdict.conflict else None,
                    }
                )
                continue

            # Compatible: preserve authored options, add recorded provider defaults.
            outbound_generation, applied_defaults = apply_provider_defaults(
                endpoint, model, magic.generation
            )
            payload = self._build_execute_dispatch_payload(
                ref, parsed, outbound_generation, request_id, correlation
            )
            envelope = self.complete(payload, record_usage=record_usage)

            if envelope.get("ok"):
                ledger.append(
                    {
                        "endpoint_id": ref.endpoint_id,
                        "model_id": ref.model_id,
                        "outcome": "selected",
                    }
                )
                return build_execute_receipt(
                    ok=True,
                    request_id=request_id,
                    selected_binding=self._selected_binding(ref, envelope),
                    candidates_ledger=ledger,
                    completion_envelope=envelope,
                    applied_provider_defaults=applied_defaults,
                    correlation=correlation,
                    config_overlay=config_overlay,
                )

            # Dispatch failed. If it is a provider quota/cooldown/rate-limit the
            # credential engine already exhausted, fall through to the next
            # candidate; otherwise surface it as a terminal error receipt.
            reason = self._dispatch_fallback_reason(envelope)
            if reason is not None:
                ledger.append(
                    {
                        "endpoint_id": ref.endpoint_id,
                        "model_id": ref.model_id,
                        "outcome": "skipped",
                        "reason": reason,
                    }
                )
                dispatch_failures.append(envelope)
                continue
            ledger.append(
                {
                    "endpoint_id": ref.endpoint_id,
                    "model_id": ref.model_id,
                    "outcome": "selected",
                }
            )
            return build_execute_receipt(
                ok=False,
                request_id=request_id,
                selected_binding=self._selected_binding(ref, envelope),
                candidates_ledger=ledger,
                completion_envelope=envelope,
                applied_provider_defaults=applied_defaults,
                correlation=correlation,
                config_overlay=config_overlay,
                error=envelope.get("error"),
            )

        # No candidate could be selected. Distinguish the exhaustion cause:
        #  * At least one COMPATIBLE candidate reached dispatch and failed with a
        #    provider error -> a real (often retryable) provider condition
        #    occurred; surface the STRUCTURED provider error, not a flat
        #    candidate_exhausted that would erase the 429/network evidence. The
        #    ledger + provider_attempts keep the whole fallback story visible.
        #  * No candidate was ever statically compatible -> genuine
        #    candidate_exhausted (llmkit, not_retryable), with no provider I/O.
        if dispatch_failures:
            terminal_envelope = self._terminal_dispatch_failure(dispatch_failures)
            return build_execute_receipt(
                ok=False,
                request_id=request_id,
                selected_binding=None,
                candidates_ledger=ledger,
                completion_envelope=terminal_envelope,
                applied_provider_defaults=[],
                correlation=correlation,
                config_overlay=config_overlay,
                error=terminal_envelope.get("error"),
            )
        return build_execute_receipt(
            ok=False,
            request_id=request_id,
            selected_binding=None,
            candidates_ledger=ledger,
            completion_envelope=None,
            applied_provider_defaults=[],
            correlation=correlation,
            config_overlay=config_overlay,
            error={
                "type": "candidate_exhausted",
                "source": "llmkit",
                "retryability": "not_retryable",
                "safe_message": "No configured candidate can honor the request.",
            },
        )

    def stream_execute(self, request: dict[str, Any], *, record_usage: bool = True) -> Any:
        """Streaming sibling of :meth:`execute` for the naturally-streaming case.

        Statically resolves the candidate chain, then streams the selected
        candidate through the existing ``stream_complete`` machinery, yielding the
        normalized ``{"event", "data"}`` dicts and a final ``execute.receipt``
        event carrying the assembled receipt.

        SCOPED OUT (handled by sibling milestones): dispatch-time candidate
        fallback while streaming, and provider-mandated stream COLLECTION for a
        ``stream:false`` request (that non-streaming collection path is a separate
        task; ``execute()`` with stream false/absent returns a single receipt).
        """
        parsed = self._parse_magic_request(request)
        magic = as_magic_request(
            {
                "messages": parsed["messages"],
                "tools": parsed["tools"],
                "generation": parsed["generation"],
                "output_contract": parsed["output_contract"],
            }
        )
        candidates: list[CandidateRef] = parsed["candidates"]
        correlation: dict[str, Any] = parsed["correlation"]
        request_id: str = parsed["request_id"]
        config_overlay = self._execute_config_overlay()

        static = resolve(magic, candidates)
        ledger: list[dict[str, Any]] = []
        for verdict in static.verdicts:
            if verdict.compatible:
                break
            ledger.append(
                {
                    "endpoint_id": verdict.ref.endpoint_id,
                    "model_id": verdict.ref.model_id,
                    "outcome": "skipped",
                    "reason": verdict.conflict.to_dict() if verdict.conflict else None,
                }
            )

        if static.exhausted or static.selected_endpoint is None:
            yield CompletionStreamEvent(
                event="execute.receipt",
                data=build_execute_receipt(
                    ok=False,
                    request_id=request_id,
                    selected_binding=None,
                    candidates_ledger=ledger,
                    completion_envelope=None,
                    applied_provider_defaults=[],
                    correlation=correlation,
                    config_overlay=config_overlay,
                    error={
                        "type": "candidate_exhausted",
                        "source": "llmkit",
                        "retryability": "not_retryable",
                        "safe_message": "No configured candidate can honor the request.",
                    },
                ),
            )
            return

        ref = CandidateRef(static.selected_endpoint.id, static.selected_model.id)
        outbound_generation, applied_defaults = apply_provider_defaults(
            static.selected_endpoint, static.selected_model, magic.generation
        )
        outbound_generation.setdefault("stream", True)
        payload = self._build_execute_dispatch_payload(
            ref, parsed, outbound_generation, request_id, correlation
        )

        terminal: dict[str, Any] = {}
        errored = False
        for event in self.stream_complete(payload, record_usage=record_usage):
            if event.event == "stream.end":
                terminal = dict(event.data)
            elif event.event == "stream.error":
                terminal = dict(event.data)
                errored = True
            yield event

        ledger.append(
            {
                "endpoint_id": ref.endpoint_id,
                "model_id": ref.model_id,
                "outcome": "selected",
            }
        )
        # Reshape the streamed terminal event into a completion-shaped envelope so
        # the shared receipt builder can consume it.
        pseudo_envelope = self._stream_terminal_to_envelope(terminal, errored)
        yield CompletionStreamEvent(
            event="execute.receipt",
            data=build_execute_receipt(
                ok=not errored,
                request_id=request_id,
                selected_binding=self._selected_binding(ref, pseudo_envelope),
                candidates_ledger=ledger,
                completion_envelope=pseudo_envelope,
                applied_provider_defaults=applied_defaults,
                correlation=correlation,
                config_overlay=config_overlay,
                error=terminal.get("error") if errored else None,
            ),
        )

    # -- execute() helpers ------------------------------------------------

    def _parse_magic_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Parse a Magic request into the pieces execute() drives.

        Accepts either an explicit ``candidates`` chain of ``{endpoint_id,
        model_id}`` entries or a single ``endpoint`` binding (treated as a
        1-element chain). Generates ``request_id`` when absent.
        """
        if not isinstance(request, dict):
            raise ValueError("Magic request must be a JSON object.")
        candidates_raw = request.get("candidates")
        candidates: list[CandidateRef] = []
        if isinstance(candidates_raw, list) and candidates_raw:
            for entry in candidates_raw:
                if not isinstance(entry, dict):
                    continue
                endpoint_id = entry.get("endpoint_id")
                model_id = entry.get("model_id")
                if isinstance(endpoint_id, str) and isinstance(model_id, str):
                    candidates.append(CandidateRef(endpoint_id, model_id))
        else:
            endpoint_block = request.get("endpoint")
            if isinstance(endpoint_block, dict):
                endpoint_id = endpoint_block.get("endpoint_id")
                model_id = endpoint_block.get("model_id")
                if isinstance(endpoint_id, str) and isinstance(model_id, str):
                    candidates.append(CandidateRef(endpoint_id, model_id))
        if not candidates:
            raise ValueError(
                "Magic request requires a non-empty 'candidates' chain or a single "
                "'endpoint' binding of {endpoint_id, model_id}."
            )

        generation = request.get("generation")
        if not isinstance(generation, dict):
            generation = {}
        messages = request.get("messages")
        if not isinstance(messages, list):
            raise ValueError("'messages' must be an array.")
        tools = request.get("tools")
        if not isinstance(tools, list):
            tools = []
        metadata = request.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        output_contract = request.get("output_contract")
        caller = request.get("caller")
        if not isinstance(caller, dict):
            caller = {}

        correlation_in = request.get("correlation")
        if not isinstance(correlation_in, dict):
            correlation_in = {}
        correlation = {
            "caller_trace_id": (
                correlation_in.get("caller_trace_id")
                or request.get("caller_trace_id")
                or request.get("trace_id")
            ),
            "magic_event_id": (
                correlation_in.get("magic_event_id") or request.get("magic_event_id")
            ),
        }

        request_id = request.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            request_id = f"magic_req_{uuid.uuid4().hex}"

        return {
            "operation": request.get("operation", "complete"),
            "request_id": request_id,
            "candidates": candidates,
            "messages": [dict(m) for m in messages if isinstance(m, dict)],
            "tools": [dict(t) for t in tools if isinstance(t, dict)],
            "generation": dict(generation),
            "output_contract": (
                dict(output_contract) if isinstance(output_contract, dict) else None
            ),
            "metadata": dict(metadata),
            "identity": {k: request[k] for k in ("_llmkit_auth_client", "_llmkit_client_header") if k in request},
            "caller": dict(caller),
            "correlation": correlation,
        }

    def _build_execute_dispatch_payload(
        self,
        ref: CandidateRef,
        parsed: dict[str, Any],
        outbound_generation: dict[str, Any],
        request_id: str,
        correlation: dict[str, Any],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": 1,
            "endpoint": {"endpoint_id": ref.endpoint_id, "model_id": ref.model_id},
            "messages": [dict(m) for m in parsed["messages"]],
            "tools": [dict(t) for t in parsed["tools"]],
            "generation": dict(outbound_generation),
            "metadata": dict(parsed["metadata"]),
            **parsed.get("identity", {}),
            "caller_request_id": request_id,
        }
        if correlation.get("caller_trace_id"):
            payload["trace_id"] = correlation["caller_trace_id"]
        if parsed["caller"]:
            payload["caller"] = dict(parsed["caller"])
        return payload

    @staticmethod
    def _safe_endpoint(endpoint_id: str) -> Any | None:
        try:
            return get_endpoint(endpoint_id)
        except KeyError:
            return None

    @staticmethod
    def _ledger_unresolved(ref: CandidateRef, endpoint: Any | None) -> dict[str, Any]:
        field = "endpoint.endpoint_id" if endpoint is None else "endpoint.model_id"
        detail = (
            f"No configured endpoint '{ref.endpoint_id}'."
            if endpoint is None
            else f"No configured model '{ref.model_id}' on '{ref.endpoint_id}'."
        )
        return {
            "endpoint_id": ref.endpoint_id,
            "model_id": ref.model_id,
            "outcome": "skipped",
            "reason": {
                "type": "capability_conflict",
                "conflicts": [field],
                "detail": detail,
            },
        }

    @staticmethod
    def _dispatch_fallback_reason(envelope: dict[str, Any]) -> dict[str, Any] | None:
        """Map a failed completion envelope to a candidate-level skip reason.

        Returns a ledger reason dict when the failure is a provider-side
        quota/cooldown/rate-limit the credential engine already handled (so the
        candidate should be skipped and the next tried); ``None`` for a terminal
        error that should surface as-is.
        """
        error = envelope.get("error")
        error_type = error.get("type") if isinstance(error, dict) else None
        attempts = envelope.get("attempts") if isinstance(envelope.get("attempts"), list) else []
        cooldown = any(
            isinstance(a, dict) and a.get("rotation_reason") == "cooldown" for a in attempts
        )
        # Only an actual rate-limit outcome may fall through. A prior
        # quota_exhausted_skip attempt does not establish that a later timeout
        # or malformed response is safe to retry on another provider: that
        # request may already have executed and been charged.
        if error_type == "rate_limit":
            reason_type = "cooldown" if cooldown else "quota_exhausted"
            reason: dict[str, Any] = {
                "type": reason_type,
                "details": {
                    "error_type": error_type,
                    "attempts": [dict(a) for a in attempts if isinstance(a, dict)],
                },
            }
            # Preserve the normalized STRUCTURED error verbatim on the skip reason
            # so the ledger keeps the http_status/retryability/raw_ref evidence
            # (errors are structured data, not a type label). Fields are copied
            # faithfully from the completion envelope's error; none are synthesized.
            provider_error = Service._provider_error_evidence(error)
            if provider_error is not None:
                reason["provider_error"] = provider_error
            return reason
        return None

    @staticmethod
    def _terminal_dispatch_failure(failures: list[dict[str, Any]]) -> dict[str, Any]:
        """Pick the completion envelope that best represents an exhausted chain.

        Every element is a failed-dispatch envelope for a COMPATIBLE candidate.
        Prefers the last one whose normalized error is retryable (so a chain that
        429s reads as a retryable condition, per the charter) and otherwise falls
        back to the last error seen. Retryability is read straight off the
        normalized error — the system-wide retryability constants are untouched.
        """
        for envelope in reversed(failures):
            error = envelope.get("error")
            if isinstance(error, dict) and error.get("retryability") in (
                "retryable",
                "maybe_retryable",
            ):
                return envelope
        return failures[-1]

    @staticmethod
    def _provider_error_evidence(error: Any) -> dict[str, Any] | None:
        """Extract the structured provider-error block from a completion error.

        Returns the charter-shaped ``provider_error`` evidence (``{type, source,
        http_status, retryability, safe_message, raw_ref, provider_error_code}``)
        copied verbatim from the normalized error, or ``None`` when no structured
        error is present.
        """
        if not isinstance(error, dict) or not error:
            return None
        return {
            "type": error.get("type"),
            "source": error.get("source"),
            "http_status": error.get("http_status"),
            "retryability": error.get("retryability"),
            "safe_message": error.get("safe_message"),
            "raw_ref": error.get("raw_ref"),
            "provider_error_code": error.get("provider_error_code"),
        }

    @staticmethod
    def _selected_binding(ref: CandidateRef, envelope: dict[str, Any]) -> dict[str, Any]:
        binding: dict[str, Any] = {
            "endpoint_id": ref.endpoint_id,
            "model_id": ref.model_id,
        }
        response = envelope.get("response")
        provider_metadata = (
            response.get("provider_metadata") if isinstance(response, dict) else None
        )
        auth = provider_metadata.get("auth") if isinstance(provider_metadata, dict) else None
        if isinstance(auth, dict) and auth.get("auth_secret_id"):
            binding["credential_scope"] = auth.get("auth_secret_id")
        return binding

    def _execute_config_overlay(self) -> dict[str, Any]:
        """Operator runtime config that affects dispatch (for configuration_revision)."""
        try:
            quota_config = self.state.read_quota_config()
        except Exception:
            quota_config = {}
        return {"quota_config": quota_config}

    @staticmethod
    def _stream_terminal_to_envelope(terminal: dict[str, Any], errored: bool) -> dict[str, Any]:
        """Reshape a stream.end / stream.error terminal event into an envelope."""
        if errored:
            return {
                "ok": False,
                "trace": terminal.get("trace", {}),
                "response": {},
                "raw_refs": {},
                "error": terminal.get("error"),
            }
        usage = terminal.get("usage", {})
        return {
            "ok": True,
            "trace": {
                "llmkit_request_id": (terminal.get("endpoint") or {}).get("llmkit_request_id"),
            },
            "response": {
                "content": terminal.get("content"),
                "reasoning": terminal.get("reasoning"),
                "tool_calls": terminal.get("tool_calls", []),
                "finish_reason": terminal.get("finish_reason"),
                "usage": usage,
                "provider_continuity_blocks": terminal.get("provider_continuity_blocks"),
                "provider_metadata": terminal.get("provider_metadata", {}),
            },
            "raw_refs": terminal.get("raw_refs", {}),
        }

    def _call_transport(
        self,
        endpoint: Any,
        request: CompletionRequest,
        *,
        record_usage: bool = False,
    ) -> NormalizedResponse:
        runtime_headers = self._runtime_headers(endpoint.id)
        transport = self._transport_for_endpoint(endpoint)
        if transport is None:
            raise ValueError(f"Unsupported endpoint protocol: {endpoint.protocol}")

        credential_options = self._request_credentials(endpoint, request)
        if not credential_options:
            credential_options = [{"value": "", "id": None, "tier": None, "priority": None}]
        # Quota-aware rotation seam: materialize the credential order once, here,
        # before the attempt loop. Single-credential (or empty) lists are returned
        # unchanged with no rotation metadata so default behavior is byte-identical.
        credential_options = self._order_credentials(
            endpoint, credential_options, record_usage=record_usage
        )
        attempts: list[dict[str, Any]] = []
        last_rate_limit: RateLimitError | None = None

        def _invoke(credential: dict[str, Any]) -> NormalizedResponse:
            return transport.complete(
                endpoint,
                request,
                api_key=str(credential.get("value") or ""),
                runtime_headers=runtime_headers,
                timeout=_provider_transport_timeout(endpoint),
            )

        # The last credential that will actually be dispatched (exhaustion-skipped
        # credentials never dispatch, so the terminal single-credential rate-limit
        # wait-retry must key off the last ATTEMPTABLE credential, not the last one).
        attemptable = [
            idx for idx, cred in enumerate(credential_options) if not cred.get("_rotation_skip")
        ]
        last_attemptable_index = attemptable[-1] if attemptable else None

        for index, credential in enumerate(credential_options):
            # EXHAUSTION GUARD: a hard-exhausted credential is rotated past WITHOUT
            # dispatching. This runs before _complete_with_transport_retry (hence
            # before any _emit_preflight), so no preflight is written and no
            # zero-cost finalize is needed.
            if credential.get("_rotation_skip"):
                attempts.append(self._attempt_record(credential, result="quota_exhausted_skip"))
                continue
            is_last_credential = index == last_attemptable_index
            try:
                response = self._complete_with_transport_retry(
                    _invoke,
                    credential,
                    attempts,
                    endpoint=endpoint,
                    request=request,
                    record_usage=record_usage,
                )
                return self._with_auth_metadata(response, credential, attempts)
            except RateLimitError as exc:
                attempts.append(
                    self._attempt_record(
                        credential, result="rate_limit", retry_after_seconds=exc.retry_after
                    )
                )
                self._observe_rate_limit(endpoint, credential, exc, record_usage=record_usage)
                last_rate_limit = exc
                # This attempt is abandoned (we rotate to another credential or
                # wait-retry a fresh attempt), so finalize its preflight at zero
                # cost. The terminal rate limit is finalized again by the caller
                # via exc.llmkit_call_id; a repeat finalize is idempotent.
                if record_usage:
                    rl_call_id = getattr(exc, "llmkit_call_id", None)
                    if rl_call_id is not None:
                        self._finalize_abandoned(
                            endpoint, request, str(rl_call_id), "rate_limit_rotation"
                        )
                # No other credential to rotate to: honor the provider's
                # retry_after once (bounded) and retry the same credential.
                if is_last_credential and exc.retry_after is not None:
                    wait = min(float(exc.retry_after), TRANSPORT_RATE_LIMIT_WAIT_CAP_SECONDS)
                    attempts.append(
                        self._attempt_record(
                            credential, result="rate_limit_wait_retry", wait_seconds=wait
                        )
                    )
                    time.sleep(wait)
                    try:
                        response = self._complete_with_transport_retry(
                            _invoke,
                            credential,
                            attempts,
                            endpoint=endpoint,
                            request=request,
                            record_usage=record_usage,
                        )
                        return self._with_auth_metadata(response, credential, attempts)
                    except RateLimitError as retry_exc:
                        attempts.append(
                            self._attempt_record(
                                credential,
                                result="rate_limit",
                                retry_after_seconds=retry_exc.retry_after,
                            )
                        )
                        self._observe_rate_limit(
                            endpoint, credential, retry_exc, record_usage=record_usage
                        )
                        last_rate_limit = retry_exc
                continue
            except Exception as exc:
                raise self._attach_attempts(exc, attempts)

        if last_rate_limit is not None:
            raise self._attach_attempts(last_rate_limit, attempts)
        raise ValueError(f"Unsupported endpoint protocol: {endpoint.protocol}")

    def _rotation_policy_maximize(self, endpoint_id: str) -> bool:
        """Whether quota-maximizing rotation is opted in for ``endpoint_id``.

        Activated by ``"rotation_policy": "maximize"`` at the top level of
        quotas.json (applies to every endpoint) or per-endpoint under
        ``"endpoints": {"<id>": {"rotation_policy": "maximize"}}``.
        """
        config = self.state.read_quota_config()
        if config.get("rotation_policy") == "maximize":
            return True
        endpoints = config.get("endpoints")
        if isinstance(endpoints, dict):
            entry = endpoints.get(endpoint_id)
            if isinstance(entry, dict) and entry.get("rotation_policy") == "maximize":
                return True
        return False

    def _order_credentials(
        self,
        endpoint: Any,
        credentials: list[dict[str, Any]],
        *,
        record_usage: bool,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Order credentials for quota-aware rotation and annotate each in place.

        Ordering (applied to the registry-priority order the caller passes in):

        1. COOLDOWN DEPRIORITIZATION (default on, pure evidence): a credential
           still inside the cooldown window of its most-recent observed 429 is
           moved to the END (never skipped). Cooling credentials are ordered by
           soonest cooldown expiry so an all-cooling endpoint still attempts the
           one likeliest to have recovered first.
        2. QUOTA-MAXIMIZING ORDER (opt-in via quotas.json ``rotation_policy``):
           non-cooling credentials are ordered by descending remaining-quota
           fraction (registry order breaks ties). Cooldown still wins on top.
        3. EXHAUSTION GUARD (same opt-in flag): a hard-exhausted credential
           (remaining fraction 0 on any configured window) is marked to be rotated
           past without dispatching; but if ALL credentials are exhausted none is
           skipped — the least-exhausted is attempted and marked instead.

        Annotations written onto each credential dict: ``_rotation_rank`` (0-based
        final position), ``_rotation_reason`` (only when reordered), and the
        control flags ``_rotation_skip`` / ``_quota_exceeded``. Single-credential
        (or empty) lists are returned unchanged with no annotation, keeping the
        default hot path byte-identical and free of any quota computation.
        """
        if len(credentials) <= 1:
            return credentials
        now = now or datetime.now(UTC)
        registry_index = {id(cred): position for position, cred in enumerate(credentials)}
        cred_ids = [cred.get("id") for cred in credentials if cred.get("id") is not None]

        # --- Cooldown evidence (default on): compute each credential's live
        #     cooldown expiry from its most-recent observed 429. ---
        last_429 = self.state.credential_last_429(endpoint.id, cred_ids, now=now)
        cooldown_expiry: dict[int, datetime] = {}
        for cred in credentials:
            info = last_429.get(cred.get("id")) if cred.get("id") is not None else None
            if not info:
                continue
            retry_after = info.get("retry_after")
            if retry_after is not None:
                cooldown = min(float(retry_after), CREDENTIAL_COOLDOWN_RETRY_AFTER_CAP_SECONDS)
            else:
                cooldown = CREDENTIAL_COOLDOWN_DEFAULT_SECONDS
            expiry = info["last_429"] + timedelta(seconds=cooldown)
            if now < expiry:
                cooldown_expiry[id(cred)] = expiry

        # --- Quota-maximizing policy (opt-in only): one per-request computation
        #     for the whole credential set, kept off the hot path otherwise. ---
        maximize = self._rotation_policy_maximize(endpoint.id)
        fractions: dict[int, float] = {}
        if maximize:
            frac_map = self.state.credential_quota_fractions(endpoint.id, cred_ids, now=now)
            for cred in credentials:
                cid = cred.get("id")
                fractions[id(cred)] = frac_map.get(cid, 1.0) if cid is not None else 1.0
        exhausted = {key: value == 0.0 for key, value in fractions.items()}
        all_exhausted = (
            maximize
            and bool(credentials)
            and all(exhausted.get(id(cred), False) for cred in credentials)
        )

        def sort_key(cred: dict[str, Any]) -> tuple[int, float, int]:
            reg = registry_index[id(cred)]
            if id(cred) in cooldown_expiry:
                # Cooling group: last, soonest expiry first, registry tiebreak.
                return (1, cooldown_expiry[id(cred)].timestamp(), reg)
            if maximize:
                # Non-cooling: descending remaining fraction, registry tiebreak.
                return (0, -fractions[id(cred)], reg)
            return (0, 0.0, reg)

        ordered = sorted(credentials, key=sort_key)

        # Whether the quota policy actually reordered the non-cooling group (so the
        # "quota_remaining" reason is only stamped when the order genuinely moved).
        quota_reordered = False
        if maximize:
            non_cooling_final = [c for c in ordered if id(c) not in cooldown_expiry]
            non_cooling_registry = [c for c in credentials if id(c) not in cooldown_expiry]
            quota_reordered = non_cooling_final != non_cooling_registry

        for rank, cred in enumerate(ordered):
            cred["_rotation_rank"] = rank
            cred.pop("_rotation_reason", None)
            skip = maximize and exhausted.get(id(cred), False) and not all_exhausted
            cred["_rotation_skip"] = skip
            if skip:
                cred["_rotation_reason"] = "quota_exhausted_skip"
            elif id(cred) in cooldown_expiry:
                cred["_rotation_reason"] = "cooldown"
            elif quota_reordered:
                cred["_rotation_reason"] = "quota_remaining"
            # All credentials hard-exhausted: nothing is skipped, but every
            # dispatched attempt is marked so the record shows the config overrun.
            cred["_quota_exceeded"] = bool(all_exhausted)
        return ordered

    def _complete_with_transport_retry(
        self,
        invoke: Any,
        credential: dict[str, Any],
        attempts: list[dict[str, Any]],
        *,
        endpoint: Any,
        request: CompletionRequest,
        record_usage: bool = False,
    ) -> NormalizedResponse:
        """Invoke the transport, retrying only provably pre-response failures."""
        max_attempts = transport_retry_attempts()
        attempt_number = 0
        while True:
            attempt_number += 1
            call_id = _new_call_id()
            # PREFLIGHT: record intent to dispatch BEFORE the provider call so a
            # crash mid-flight leaves an orphaned preflight (visible spend).
            if record_usage:
                self._emit_preflight(endpoint, request, call_id, credential, attempt_number)
            try:
                response = invoke(credential)
            except RateLimitError as exc:
                # Provider-semantic; handled by the credential/wait loop above.
                exc.llmkit_call_id = call_id  # type: ignore[attr-defined]
                raise
            except Exception as exc:
                retryable = is_pre_response_transport_error(exc)
                has_budget = attempt_number < max_attempts
                will_retry = retryable and has_budget
                attempts.append(
                    self._attempt_record(
                        credential,
                        result="transport_retry" if will_retry else "transport_error",
                        call_id=call_id,
                        error_class=exc.__class__.__name__,
                    )
                )
                if will_retry:
                    # This attempt is abandoned for a fresh one; finalize its
                    # preflight at zero cost so the estimate does not linger.
                    if record_usage:
                        self._finalize_abandoned(endpoint, request, call_id, "transport_retry")
                    time.sleep(transport_retry_backoff_seconds(attempt_number))
                    continue
                exc.llmkit_call_id = call_id  # type: ignore[attr-defined]
                raise
            return self._tag_response_call_id(response, call_id)

    def _attempt_record(
        self,
        credential: dict[str, Any],
        *,
        result: str,
        call_id: str | None = None,
        retry_after_seconds: float | None = None,
        wait_seconds: float | None = None,
        error_class: str | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "auth_secret_id": credential.get("id"),
            "tier": credential.get("tier"),
            "priority": credential.get("priority"),
            "result": result,
            # A stable per-attempt id for the forthcoming two-phase usage journal
            # (preflight/finalize records will be keyed on this call_id).
            "call_id": call_id or _new_call_id(),
        }
        if result in {"rate_limit", "rate_limit_wait_retry"}:
            record["retry_after_seconds"] = retry_after_seconds
        if wait_seconds is not None:
            record["wait_seconds"] = wait_seconds
        if error_class is not None:
            record["error_class"] = error_class
        # Additive rotation observability. Present only for multi-credential
        # endpoints (single-credential rotation annotates nothing), so per-attempt
        # records for single-key endpoints stay byte-identical to before.
        rotation_rank = credential.get("_rotation_rank")
        if rotation_rank is not None:
            record["rotation_rank"] = rotation_rank
        rotation_reason = credential.get("_rotation_reason")
        if rotation_reason is not None:
            record["rotation_reason"] = rotation_reason
        if credential.get("_quota_exceeded"):
            record["quota_exceeded_attempt"] = True
        return record

    @staticmethod
    def _attach_attempts(exc: BaseException, attempts: list[dict[str, Any]]) -> BaseException:
        if attempts:
            exc.llmkit_transport_attempts = list(attempts)  # type: ignore[attr-defined]
        return exc

    def _emit_preflight(
        self,
        endpoint: Any,
        request: CompletionRequest,
        call_id: str,
        credential: dict[str, Any],
        attempt_number: int,
    ) -> None:
        """Append the PREFLIGHT journal record for one dispatched attempt.

        Reuses the existing preflight cost estimator so budget enforcement and
        the journal agree on the pre-call estimate.
        """
        estimated_input_tokens = _estimate_message_tokens(request.messages)
        estimated_cost = self._estimate_request_cost(
            endpoint.id, request.model, request.messages, request.max_tokens
        )
        self.state.append_preflight(
            call_id=call_id,
            endpoint_id=endpoint.id,
            provider_id=endpoint.provider_id,
            model=request.model,
            estimated_input_tokens=estimated_input_tokens,
            estimated_cost_usd=estimated_cost,
            client=request.client_id,
            attempt={
                "attempt_number": attempt_number,
                "auth_secret_id": credential.get("id"),
                "tier": credential.get("tier"),
                "priority": credential.get("priority"),
            },
        )

    def _finalize_error(
        self,
        endpoint: Any,
        request: CompletionRequest,
        trace: TraceIdentity,
        exc: BaseException,
        call_id: str,
    ) -> None:
        """Settle a failed attempt, retaining validated usage when supplied."""
        reported = getattr(exc, "reported_usage", None) or {}
        inputs = reported.get("input_tokens", 0)
        outputs = reported.get("output_tokens", 0)
        cost = self._response_actual_cost(endpoint.id, request.model, inputs, outputs, {}) if reported else 0.0
        self.state.append_finalize(
            call_id=call_id,
            endpoint_id=endpoint.id,
            provider_id=endpoint.provider_id,
            model=request.model,
            input_tokens=inputs,
            output_tokens=outputs,
            actual_cost_usd=cost,
            result="error",
            finish_reason="error",
            prompt_preview=self._prompt_preview(request.messages),
            request_id=trace.llmkit_request_id,
            error_type=exc.__class__.__name__,
            client=request.client_id,
        )

    def _finalize_abandoned(
        self,
        endpoint: Any,
        request: CompletionRequest,
        call_id: str,
        error_type: str,
    ) -> None:
        """Zero-cost error finalize for an attempt abandoned mid-dispatch.

        A pre-response transport retry, a rate-limit credential rotation, or a
        rate-limit wait-retry each emit a PREFLIGHT for an attempt that is then
        discarded in favor of a fresh attempt. Without a matching finalize that
        preflight's estimate lingers as phantom spend forever. This supersedes it
        at zero cost so the pending-estimate map drains and only real attempts
        (success actuals or the terminal error) count toward the budget window.
        """
        self.state.append_finalize(
            call_id=call_id,
            endpoint_id=endpoint.id,
            provider_id=endpoint.provider_id,
            model=request.model,
            input_tokens=0,
            output_tokens=0,
            actual_cost_usd=0.0,
            result="error",
            finish_reason="error",
            prompt_preview=self._prompt_preview(request.messages),
            error_type=error_type,
            client=request.client_id,
        )

    @staticmethod
    def _response_call_id(response: NormalizedResponse) -> str | None:
        """Return the terminal dispatched attempt's call_id tagged on a response."""
        raw = getattr(response, "raw_response", None)
        if isinstance(raw, dict):
            metadata = raw.get("_llmkit")
            if isinstance(metadata, dict) and metadata.get("call_id") is not None:
                return str(metadata["call_id"])
        return None

    @staticmethod
    def _response_auth_secret_id(response: NormalizedResponse) -> str | None:
        """Return the responding credential's auth_secret_id, if the attempt tagged one.

        The credential/fallback loop stamps ``_llmkit.auth.auth_secret_id`` on the
        winning response; the quota engine keys per-credential usage on it.
        """
        raw = getattr(response, "raw_response", None)
        if isinstance(raw, dict):
            metadata = raw.get("_llmkit")
            if isinstance(metadata, dict):
                auth = metadata.get("auth")
                if isinstance(auth, dict) and auth.get("auth_secret_id") is not None:
                    return str(auth["auth_secret_id"])
        return None

    def _observe_rate_limit(
        self,
        endpoint: Any,
        credential: dict[str, Any],
        exc: RateLimitError,
        *,
        record_usage: bool,
    ) -> None:
        """Passively record an observed provider 429 for empirical rate-limit learning.

        Gated on ``record_usage`` so health/smoke probes (record_usage=False) never
        pollute the observation log. Best-effort; never raises.
        """
        if not record_usage:
            return
        try:
            self.state.record_rate_limit_observation(
                endpoint_id=endpoint.id,
                auth_secret_id=credential.get("id"),
                retry_after=getattr(exc, "retry_after", None),
            )
        except Exception:  # pragma: no cover - observation must never break a request
            pass

    @staticmethod
    def _billing_marker(endpoint: Any) -> str | None:
        """Return the non-per-token billing marker ("subscription"/"quota"), else None."""
        pricing_mode = getattr(endpoint, "pricing_mode", "per_token")
        if pricing_mode in ("subscription", "quota"):
            return pricing_mode
        return None

    def _virtual_cost(
        self,
        endpoint: Any,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        *,
        cached_input_tokens: int = 0,
        cache_miss_input_tokens: int | None = None,
    ) -> float | None:
        """Optional comparison-only virtual cost from a model's virtual_pricing.

        Never real spend, never budget-enforced. Returns None unless the resolved
        model declares a ``virtual_pricing`` reference rate.
        """
        model = endpoint.model_by_id(model_id)
        if model is None:
            resolved = resolve_model_id(endpoint, model_id)
            model = endpoint.model_by_id(resolved)
        if model is None:
            model = endpoint.model_by_id(endpoint.default_model)
        virtual = getattr(model, "virtual_pricing", None) if model is not None else None
        if virtual is None:
            return None
        return virtual.estimate_cost(
            input_tokens,
            output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_miss_input_tokens=cache_miss_input_tokens,
        )

    def _tag_response_call_id(self, response: Any, call_id: str) -> Any:
        """Stamp the dispatched attempt's call_id onto the response for finalize."""
        if not isinstance(response, NormalizedResponse):
            return response
        raw_response = dict(response.raw_response)
        metadata = raw_response.get("_llmkit")
        metadata = dict(metadata) if isinstance(metadata, dict) else {}
        metadata["call_id"] = call_id
        raw_response["_llmkit"] = metadata
        return replace(response, raw_response=raw_response)

    def _native_stream_events(
        self,
        endpoint: Any,
        request: CompletionRequest,
        *,
        record_usage: bool = False,
    ) -> Any:
        runtime_headers = self._runtime_headers(endpoint.id)
        transport = self._transport_for_endpoint(endpoint)
        if transport is None or not hasattr(transport, "stream_complete"):
            raise ValueError(
                f"Streaming is not supported by endpoint protocol: {endpoint.protocol}"
            )
        credential_options = self._request_credentials(endpoint, request)
        credential = (
            credential_options[0]
            if credential_options
            else {"value": "", "id": None, "tier": None, "priority": None}
        )
        attempts: list[dict[str, Any]] = []
        max_attempts = transport_retry_attempts()
        attempt_number = 0

        while True:
            attempt_number += 1
            call_id = _new_call_id()
            # PREFLIGHT: record intent to dispatch BEFORE opening the provider
            # stream so a crash mid-stream leaves an orphaned preflight.
            if record_usage:
                self._emit_preflight(endpoint, request, call_id, credential, attempt_number)
            generator = transport.stream_complete(
                endpoint,
                request,
                api_key=str(credential.get("value") or ""),
                runtime_headers=runtime_headers,
                timeout=_provider_transport_timeout(endpoint),
            )
            # Per-attempt stream bookkeeping. content_delta_count / observed
            # usage make a mid-stream disconnect faithful; emitted gates whether
            # a pre-response retry is still safe (no bytes reached the consumer).
            content_delta_count = 0
            reasoning_delta_count = 0
            tool_call_delta_count = 0
            emitted = 0
            observed_input: int | None = None
            observed_output: int | None = None
            try:
                while True:
                    try:
                        item = next(generator)
                    except StopIteration as done:
                        response = done.value
                        if not isinstance(response, NormalizedResponse):
                            raise MalformedProviderResponseError(
                                "Provider stream did not return a normalized response.",
                                details={"response_class": response.__class__.__name__},
                            ) from None
                        return self._with_auth_metadata(
                            self._tag_response_call_id(response, call_id),
                            credential,
                            attempts,
                        )
                    if isinstance(item, CompletionStreamEvent):
                        event = item
                    elif isinstance(item, dict):
                        event = CompletionStreamEvent(
                            event=str(item.get("event", "content.delta")),
                            data=dict(item.get("data", {})),
                        )
                    else:
                        continue
                    emitted += 1
                    if event.event == "content.delta":
                        content_delta_count += 1
                    elif event.event == "reasoning.delta":
                        reasoning_delta_count += 1
                    elif event.event in ("tool_call.delta", "tool_call.complete"):
                        tool_call_delta_count += 1
                    elif event.event == "usage.update":
                        observed_input = _first_int_or_none(
                            event.data.get("input_tokens"),
                            event.data.get("total_input_tokens"),
                            observed_input,
                        )
                        maybe_output = _int_or_none(event.data.get("output_tokens"))
                        if maybe_output is not None:
                            observed_output = maybe_output
                    yield event
            except Exception as exc:
                # Nothing reached the consumer yet and the failure is provably
                # pre-response: a fresh attempt cannot double-bill or duplicate
                # content, so retry within budget.
                if (
                    emitted == 0
                    and is_pre_response_transport_error(exc)
                    and attempt_number < max_attempts
                ):
                    attempts.append(
                        self._attempt_record(
                            credential,
                            result="transport_retry",
                            call_id=call_id,
                            error_class=exc.__class__.__name__,
                        )
                    )
                    # Abandoned for a fresh stream attempt; finalize its preflight
                    # at zero cost so the estimate does not linger as phantom spend.
                    if record_usage:
                        self._finalize_abandoned(endpoint, request, call_id, "transport_retry")
                    time.sleep(transport_retry_backoff_seconds(attempt_number))
                    continue
                # Any billed-work delta was already streamed (content, reasoning,
                # or tool-call): never retry. Carry the partial usage so the
                # caller can emit a faithful stream.error instead of pretending
                # the tokens never happened. Gating on content deltas alone would
                # drop billed reasoning/tool-only streams into a zero-cost error.
                billed_delta_count = (
                    content_delta_count + reasoning_delta_count + tool_call_delta_count
                )
                if billed_delta_count > 0 and is_stream_disconnect_error(exc):
                    input_tokens = (
                        observed_input
                        if observed_input is not None
                        else _estimate_message_tokens(request.messages)
                    )
                    raise MidStreamDisconnectError(
                        str(exc) or "Provider stream disconnected mid-response.",
                        partial_usage={
                            "input_tokens": input_tokens,
                            "output_tokens": observed_output,
                        },
                        content_delta_count=content_delta_count,
                        call_id=call_id,
                    ) from exc
                exc.llmkit_call_id = call_id  # type: ignore[attr-defined]
                raise self._attach_attempts(exc, attempts)

    def _transport_for_endpoint(self, endpoint: Any) -> Any | None:
        binding = TRANSPORTS.get(endpoint.protocol)
        return getattr(self, binding.attribute) if binding else None

    def _stream_start_event(
        self,
        trace: TraceIdentity,
        endpoint: Any,
        request: CompletionRequest,
    ) -> CompletionStreamEvent:
        return CompletionStreamEvent(
            event="stream.start",
            data={
                "trace_id": trace.trace_id,
                "llmkit_request_id": trace.llmkit_request_id,
                "caller_request_id": trace.caller_request_id,
                "endpoint": {
                    "endpoint_id": endpoint.id,
                    "provider_id": endpoint.provider_id,
                    "model_id": request.model,
                    "wire_format": endpoint_metadata(endpoint, request.model)["wire_format"],
                    "dialect_id": endpoint_metadata(endpoint, request.model)["dialect_id"],
                },
            },
        )

    def _ensure_normalized_response(self, response: Any) -> NormalizedResponse:
        if not isinstance(response, NormalizedResponse):
            raise MalformedProviderResponseError(
                "Provider transport returned a non-normalized response.",
                details={"response_class": response.__class__.__name__},
            )
        return response

    def _completion_success(
        self,
        *,
        trace: TraceIdentity,
        endpoint: Any,
        request: CompletionRequest,
        response: NormalizedResponse,
        actual_cost: float | None,
        raw_refs: dict[str, str],
        budget_warnings: list[str],
        attempts: list[dict[str, Any]] | None = None,
        billing: str | None = None,
        virtual_cost: float | None = None,
    ) -> dict[str, Any]:
        resolved_model_id = response.model or resolve_model_id(endpoint, request.model)
        if resolved_model_id == request.model:
            resolved_model_id = resolve_model_id(endpoint, request.model)
        provider_metadata = self._provider_metadata(response, budget_warnings)
        response_payload = {
            "content": response.output_text,
            "reasoning": self._response_reasoning(response),
            "tool_calls": [self._completion_tool_call(item) for item in response.tool_calls],
            "finish_reason": response.finish_reason,
            "usage": self._completion_usage(
                endpoint, response, actual_cost, billing=billing, virtual_cost=virtual_cost
            ),
            "provider_metadata": provider_metadata,
        }
        continuity_blocks = self._response_provider_continuity_blocks(response)
        if continuity_blocks:
            response_payload["provider_continuity_blocks"] = continuity_blocks
        # Additive generated-media surface (image output, Phase A; see
        # docs/reviews/2026-07-21-capability-evolution.md §2.2). Emitted ONLY when
        # the transport normalized generated image blocks, so text completions
        # keep a byte-identical envelope; ``content`` stays a string either way.
        if response.media:
            response_payload["media"] = [deepcopy(block) for block in response.media]
        envelope: dict[str, Any] = {
            "ok": True,
            "schema_version": 1,
            "trace": trace.to_dict(),
            "endpoint": _strip_schema_version(
                endpoint_metadata(endpoint, request.model, resolved_model_id=resolved_model_id)
            ),
            "capabilities": completion_capabilities(endpoint, request.model),
            "response": response_payload,
            "raw_refs": raw_refs,
        }
        _apply_attempts(envelope, attempts)
        return envelope

    def _completion_error(
        self,
        *,
        trace: TraceIdentity,
        endpoint: Any | None,
        model_id: str,
        error: dict[str, Any],
        attempts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if endpoint is not None:
            endpoint_block = _strip_schema_version(endpoint_metadata(endpoint, model_id))
        else:
            endpoint_block = self._unknown_endpoint_metadata(model_id)
        envelope: dict[str, Any] = {
            "ok": False,
            "schema_version": 1,
            "trace": trace.to_dict(),
            "endpoint": endpoint_block,
            "error": error,
        }
        _apply_attempts(envelope, attempts)
        return envelope

    @staticmethod
    def _extract_cache_tokens(response: NormalizedResponse) -> dict[str, int | None]:
        """Pull provider-neutral cache token counts off a normalized response.

        Handles both the Anthropic-style names (``cache_read_input_tokens`` /
        ``cache_creation_input_tokens``) and the DeepSeek/OpenAI-compat prefix
        names (``prompt_cache_hit_tokens`` / ``prompt_cache_miss_tokens``). Shared
        by the streamed/non-streamed usage envelope and the finalize journal so
        the two never drift.
        """
        details = response.usage_details
        cost_breakdown = response.cost_breakdown
        return {
            "cached_input_tokens": _first_int_or_none(
                details.get("cached_input_tokens"),
                details.get("cache_read_input_tokens"),
                details.get("prompt_cache_hit_tokens"),
                cost_breakdown.get("input_cache_hit_tokens"),
            ),
            "cache_miss_tokens": _first_int_or_none(
                details.get("cache_miss_tokens"),
                details.get("prompt_cache_miss_tokens"),
                cost_breakdown.get("input_cache_miss_tokens"),
            ),
            "uncached_input_tokens": _first_int_or_none(
                details.get("uncached_input_tokens"),
                details.get("cache_miss_tokens"),
                details.get("prompt_cache_miss_tokens"),
                cost_breakdown.get("input_cache_miss_tokens"),
            ),
            "cache_write_tokens": _first_int_or_none(
                details.get("cache_write_tokens"),
                details.get("cache_creation_input_tokens"),
            ),
        }

    def _cache_savings_usd(
        self,
        endpoint: Any,
        response: NormalizedResponse,
        cached_input_tokens: int,
        cache_write_tokens: int,
    ) -> float | None:
        """Finalize-time delta between full-input-price cost and cache-aware cost.

        Positive means caching saved money on this call. Nets the cache-read
        discount against any cache-write premium (Anthropic-style providers bill
        writes above the base input rate). Returns None when the model has no
        numeric pricing or the call had no cache activity.
        """
        if not cached_input_tokens and not cache_write_tokens:
            return None
        pricing = self._pricing_for(endpoint.id, response.model or endpoint.default_model)
        if pricing is None or pricing.input is None:
            return None
        cached_rate = pricing.cached_input if pricing.cached_input is not None else pricing.input
        write_rate = pricing.cache_write if pricing.cache_write is not None else pricing.input
        read_savings = cached_input_tokens * (pricing.input - cached_rate)
        write_premium = cache_write_tokens * (write_rate - pricing.input)
        return round((read_savings - write_premium) / 1_000_000, 12)

    def _completion_usage(
        self,
        endpoint: Any,
        response: NormalizedResponse,
        actual_cost: float | None,
        *,
        billing: str | None = None,
        virtual_cost: float | None = None,
    ) -> dict[str, Any]:
        details = response.usage_details
        cache_tokens = self._extract_cache_tokens(response)
        cached_input_tokens = cache_tokens["cached_input_tokens"]
        cache_miss_tokens = cache_tokens["cache_miss_tokens"]
        uncached_input_tokens = cache_tokens["uncached_input_tokens"]
        cache_write_tokens = cache_tokens["cache_write_tokens"]
        total_input_tokens = _first_int_or_none(
            details.get("total_input_tokens"),
            response.input_tokens,
        )
        reasoning_tokens = (
            _int_or_none(details.get("reasoning_tokens")) if "reasoning_tokens" in details else None
        )
        # Subscription/quota endpoints: real cost is Not Applicable -> null cost
        # and null cost breakdown, plus an explicit ``billing`` marker. An optional
        # virtual reference cost is shown for comparison only (never real spend).
        if billing is not None:
            cost_breakdown: dict[str, Any] = {
                "cached_input_cost_usd": None,
                "uncached_input_cost_usd": None,
                "output_cost_usd": None,
                "reasoning_cost_usd": None,
            }
        else:
            cost_breakdown = self._completion_cost_breakdown(
                endpoint, response, cached_input_tokens
            )
        usage: dict[str, Any] = {
            "input_tokens": response.input_tokens,
            "total_input_tokens": total_input_tokens,
            "cached_input_tokens": cached_input_tokens,
            "cache_miss_tokens": cache_miss_tokens,
            "uncached_input_tokens": uncached_input_tokens,
            "cache_write_tokens": cache_write_tokens,
            "output_tokens": response.output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "cost_usd": actual_cost,
            "cost_breakdown": cost_breakdown,
        }
        if billing is not None:
            usage["billing"] = billing
            usage["virtual_cost_usd"] = virtual_cost
        return usage

    def _completion_cost_breakdown(
        self,
        endpoint: Any,
        response: NormalizedResponse,
        cached_input_tokens: int | None,
    ) -> dict[str, Any]:
        cached_cost = _first_float_or_none(
            response.cost_breakdown.get("cached_input_cost_usd"),
            response.cost_breakdown.get("input_cache_hit_cost_usd"),
        )
        uncached_cost = _first_float_or_none(
            response.cost_breakdown.get("uncached_input_cost_usd"),
            response.cost_breakdown.get("input_cache_miss_cost_usd"),
        )
        output_cost = _float_or_none(response.cost_breakdown.get("output_cost_usd"))
        reasoning_cost = _float_or_none(response.cost_breakdown.get("reasoning_cost_usd"))

        if cached_cost is not None or uncached_cost is not None or output_cost is not None:
            return {
                "cached_input_cost_usd": cached_cost,
                "uncached_input_cost_usd": uncached_cost,
                "output_cost_usd": output_cost,
                "reasoning_cost_usd": reasoning_cost,
            }

        model = endpoint.model_by_id(response.model) if response.model else None
        if model is None and response.model:
            resolved = resolve_model_id(endpoint, response.model)
            model = endpoint.model_by_id(resolved)
        if model is None:
            model = endpoint.model_by_id(endpoint.default_model)
        pricing = model.pricing if model is not None else None
        if pricing is None or pricing.input is None or pricing.output is None:
            return {
                "cached_input_cost_usd": None,
                "uncached_input_cost_usd": None,
                "output_cost_usd": None,
                "reasoning_cost_usd": None,
            }

        cached_tokens = cached_input_tokens if cached_input_tokens is not None else 0
        uncached_tokens = max(0, response.input_tokens - cached_tokens)
        cached_price = pricing.cached_input if pricing.cached_input is not None else pricing.input
        return {
            "cached_input_cost_usd": (
                round(cached_tokens * cached_price / 1_000_000, 12)
                if cached_input_tokens is not None
                else None
            ),
            "uncached_input_cost_usd": round(uncached_tokens * pricing.input / 1_000_000, 12),
            "output_cost_usd": round(response.output_tokens * pricing.output / 1_000_000, 12),
            "reasoning_cost_usd": None,
        }

    def _provider_metadata(
        self,
        response: NormalizedResponse,
        budget_warnings: list[str],
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {}
        if response.request_id:
            metadata["provider_request_id"] = response.request_id
        if response.system_fingerprint:
            metadata["system_fingerprint"] = response.system_fingerprint
        if isinstance(response.raw_response, dict):
            version = response.raw_response.get("modelVersion")
            if isinstance(version, str) and version:
                metadata["provider_model_version"] = version
        if response.mode:
            metadata["mode"] = response.mode
        warnings = [*response.warnings, *budget_warnings]
        if warnings:
            metadata["warnings"] = warnings
        if response.usage_details:
            metadata["usage_details"] = dict(response.usage_details)
        llmkit_metadata = (
            response.raw_response.get("_llmkit")
            if isinstance(response.raw_response, dict)
            else None
        )
        if isinstance(llmkit_metadata, dict) and isinstance(llmkit_metadata.get("auth"), dict):
            metadata["auth"] = dict(llmkit_metadata["auth"])
        return metadata

    def _response_reasoning(self, response: NormalizedResponse) -> str | None:
        parts = [
            str(block.get("text", ""))
            for block in response.content_blocks
            if isinstance(block, dict) and block.get("type") == "reasoning"
        ]
        text = "".join(parts).strip()
        return text or None

    def _response_provider_continuity_blocks(
        self,
        response: NormalizedResponse,
    ) -> list[dict[str, Any]]:
        return [deepcopy(block) for block in response.provider_continuity_blocks]

    def _completion_tool_call(self, item: dict[str, Any]) -> dict[str, Any]:
        tool_call = {
            "id": item.get("id"),
            "name": item.get("name"),
            "arguments": item.get("arguments", {}),
        }
        provider_metadata = item.get("provider_metadata")
        if isinstance(provider_metadata, dict) and provider_metadata:
            tool_call["provider_metadata"] = dict(provider_metadata)
        return tool_call

    def _record_provider_exchange(
        self,
        *,
        trace: TraceIdentity,
        endpoint: Any | None,
        request: CompletionRequest | None,
        normalized_response: NormalizedResponse | None,
        normalized_error: BaseException | None,
    ) -> dict[str, str]:
        """Return stable provider refs and optionally retain the full exchange.

        Full-content ``provider-exchanges.jsonl`` retention is **opt-in** via the
        Service ``exchange_log_path`` argument or ``LLMKIT_EXCHANGE_LOG=1``.
        With the default configuration this returns the same diagnostic refs
        used by receipts without writing request, response, or error content.
        """
        request_ref = f"provider_req_{trace.llmkit_request_id}"
        response_ref = f"provider_resp_{trace.llmkit_request_id}"
        if not self.exchange_log_enabled:
            return {
                "provider_request_ref": request_ref,
                "provider_response_ref": response_ref,
            }
        record = {
            "timestamp": utc_now_iso(),
            "provider_request_ref": request_ref,
            "provider_response_ref": response_ref,
            "trace": trace.to_dict(),
            "endpoint_id": endpoint.id
            if endpoint is not None
            else (request.endpoint_id if request else None),
            "provider_id": endpoint.provider_id if endpoint is not None else None,
            "model_id": request.model if request is not None else None,
            "request": self._exchange_request_summary(request),
            "normalized_response": (
                normalized_response.to_dict() if normalized_response is not None else None
            ),
            "normalized_error": (
                _exception_record(normalized_error) if normalized_error is not None else None
            ),
        }
        line = json.dumps(record, sort_keys=True, default=str) + "\n"
        self._append_exchange_line(line)
        return {
            "provider_request_ref": request_ref,
            "provider_response_ref": response_ref,
        }

    def _append_exchange_line(self, line: str) -> None:
        """Append one JSONL exchange record, rotating the log by size first.

        Rotation semantics: before an append that would push the active log past
        ``LLMKIT_EXCHANGE_LOG_MAX_MB`` (default 256), the current log is renamed
        to ``<name>.1`` (atomically replacing any existing predecessor — exactly
        one generation is kept), and the append lands in a fresh empty log. The
        running byte size is cached and only stat()'d once, so the check is O(1)
        per append. Rotation and append share one lock so they stay atomic.
        """
        data_len = len(line.encode("utf-8"))
        try:
            with self._exchange_log_lock:
                self.exchange_log_path.parent.mkdir(parents=True, exist_ok=True)
                if self._exchange_log_size is None:
                    try:
                        self._exchange_log_size = self.exchange_log_path.stat().st_size
                    except OSError:
                        self._exchange_log_size = 0
                max_bytes = _exchange_log_max_bytes()
                if (
                    max_bytes > 0
                    and self._exchange_log_size > 0
                    and self._exchange_log_size + data_len > max_bytes
                ):
                    predecessor = self.exchange_log_path.with_name(
                        self.exchange_log_path.name + ".1"
                    )
                    try:
                        os.replace(self.exchange_log_path, predecessor)
                        self._exchange_log_size = 0
                    except OSError:
                        # Rotation failed (e.g. missing file); fall through and
                        # keep appending to the current log rather than dropping.
                        pass
                with self.exchange_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                try:
                    os.chmod(self.exchange_log_path, 0o600)
                except OSError:
                    pass
                self._exchange_log_size += data_len
        except Exception:
            pass

    def _exchange_request_summary(self, request: CompletionRequest | None) -> dict[str, Any] | None:
        if request is None:
            return None
        return {
            "endpoint_id": request.endpoint_id,
            "model": request.model,
            "message_count": len(request.messages),
            "tool_count": len(request.tools),
            "max_tokens": request.max_tokens,
            "stream": request.stream,
            "json_mode": request.json_mode,
        }

    def _unknown_endpoint_metadata(self, model_id: str) -> dict[str, Any]:
        return {
            "endpoint_id": "",
            "provider_id": "",
            "model_id": model_id,
            "resolved_model_id": model_id,
            "wire_format": "custom",
            "dialect_id": "unknown",
            "known_divergences": [],
        }

    def _extract_payload_model_id(self, payload: dict[str, Any]) -> str:
        endpoint_payload = payload.get("endpoint")
        if isinstance(endpoint_payload, dict) and isinstance(endpoint_payload.get("model_id"), str):
            return str(endpoint_payload["model_id"])
        if isinstance(payload.get("model"), str):
            return str(payload["model"])
        return ""

    def smoke_test(self, endpoint_id: str, model_id: str | None = None) -> HealthState:
        endpoint = get_endpoint(endpoint_id)
        tested_model_id = model_id or endpoint.default_model
        tested_model = endpoint.model_by_id(tested_model_id)
        endpoint_fp = endpoint_config_fingerprint(endpoint)

        def bound_details() -> dict[str, Any]:
            return {
                "verification": verification_details(
                    endpoint,
                    tested_model_id,
                    tested_model,
                    passive=True,
                    endpoint_fingerprint=endpoint_fp,
                )
            }

        if not endpoint.available:
            state = HealthState(
                status="unavailable",
                message=endpoint.notes or "Endpoint unavailable",
                details=bound_details(),
            )
            self.state.set_health(endpoint_id, state)
            return state
        if tested_model is None and not endpoint.allow_custom_model:
            state = HealthState(
                status="error",
                message=f"Model '{tested_model_id}' is not registered on endpoint '{endpoint_id}'.",
                checked_at=utc_now_iso(),
                details=bound_details(),
            )
            self.state.set_health(endpoint_id, state)
            return state

        auth_secret = endpoint.auth_secret_id
        api_key = self._resolve_setting(auth_secret) if auth_secret else None
        if endpoint.auth_secret_id and not api_key:
            state = HealthState(
                status="missing_secret",
                message=self._missing_credential_message(endpoint),
                details=bound_details(),
            )
            self.state.set_health(endpoint_id, state)
            return state

        try:
            started = datetime.now(UTC)
            probe_for = getattr(self._transport_for_endpoint(endpoint), "smoke_probe", None)
            probe = (probe_for(endpoint) if probe_for else None) or {
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 8, "temperature": 0.0,
            }
            payload = self.complete(
                {
                    "endpoint_id": endpoint_id,
                    "model": tested_model_id,
                    **probe,
                    "budget": {"mode": "warn", "max_estimated_cost_usd": 0.01},
                },
                record_usage=False,
            )
            if not payload.get("ok", False):
                error = payload.get("error", {})
                safe_message = (
                    str(error.get("safe_message"))
                    if isinstance(error, dict)
                    else "Smoke test failed."
                )
                raise RuntimeError(safe_message)
            latency_ms = int((datetime.now(UTC) - started).total_seconds() * 1000)
            state = HealthState(
                status="healthy",
                message="Smoke test passed.",
                checked_at=utc_now_iso(),
                latency_ms=latency_ms,
                details=bound_details(),
            )
        except Exception as exc:  # pragma: no cover - network-specific fallback
            state = HealthState(
                status="error",
                message=str(exc),
                checked_at=utc_now_iso(),
                details=bound_details(),
            )
        self.state.set_health(endpoint_id, state)
        return state

    def health_for_endpoint(
        self,
        endpoint_id: str,
        *,
        health_states: dict[str, HealthState] | None = None,
    ) -> HealthState:
        endpoint = get_endpoint(endpoint_id)
        if not endpoint.available:
            return HealthState(
                status="unavailable", message=endpoint.notes or "Endpoint unavailable"
            )

        auth_status = endpoint_credential_status(endpoint)
        if auth_status.get("authentication_required"):
            return HealthState(
                status="missing_secret",
                message=self._missing_credential_message(endpoint),
            )

        states = health_states if health_states is not None else self.state.read_health()
        persisted = states.get(endpoint_id)
        if persisted is not None:
            matches, mismatch = health_matches_configuration(
                persisted,
                endpoint=endpoint,
                model_id=endpoint.default_model,
                model=endpoint.model_by_id(endpoint.default_model),
            )
            if matches:
                return persisted
            return HealthState(
                status="configured",
                message=mismatch or "Configuration changed since last verification; verify again.",
            )
        return HealthState(
            status="configured",
            message="Credential configured. Smoke test has not run yet.",
        )

    def balance_health_for_endpoint(
        self,
        endpoint_id: str,
        *,
        health_states: dict[str, HealthState] | None = None,
    ) -> HealthState:
        endpoint = get_endpoint(endpoint_id)
        if endpoint.provider_id != "deepseek":
            return HealthState(
                status="unsupported",
                message="Balance checks are only supported for DeepSeek endpoints.",
            )
        states = health_states if health_states is not None else self.state.read_health()
        persisted = states.get(f"{endpoint_id}:balance")
        if persisted is not None:
            return persisted
        if endpoint_credential_status(endpoint).get("authentication_required"):
            return HealthState(
                status="missing_secret",
                message=self._missing_credential_message(endpoint),
            )
        return HealthState(
            status="not_checked",
            message="DeepSeek balance has not been checked this session.",
        )

    def check_balance(self, endpoint_id: str) -> HealthState:
        endpoint = get_endpoint(endpoint_id)
        if endpoint.provider_id != "deepseek":
            raise ValueError("Balance checks are only supported for DeepSeek endpoints.")
        auth_secret = endpoint.auth_secret_id
        api_key = self._resolve_setting(auth_secret) if auth_secret else None
        if endpoint.auth_secret_id and not api_key:
            state = HealthState(
                status="missing_secret",
                message=self._missing_credential_message(endpoint),
            )
            self.state.set_health(f"{endpoint_id}:balance", state)
            return state

        started = datetime.now(UTC)
        data = self.openai_transport.deepseek_balance(endpoint, api_key=api_key or "")
        latency_ms = int((datetime.now(UTC) - started).total_seconds() * 1000)
        balance_infos = data.get("balance_infos")
        details = {
            "is_available": data.get("is_available"),
            "balance_infos": balance_infos if isinstance(balance_infos, list) else [],
        }
        available = bool(data.get("is_available"))
        state = HealthState(
            status="healthy" if available else "degraded",
            message=(
                "DeepSeek balance endpoint is available."
                if available
                else "DeepSeek reports balance unavailable."
            ),
            checked_at=utc_now_iso(),
            latency_ms=latency_ms,
            details=details,
        )
        self.state.set_health(f"{endpoint_id}:balance", state)
        return state

    def _models_for_endpoint(self, endpoint_id: str, *, refresh: bool = False) -> tuple[Any, ...]:
        endpoint = get_endpoint(endpoint_id)
        if not refresh:
            return endpoint.models
        observed = self._discover_models(endpoint)
        if observed is None:
            return endpoint.models
        # A provider listing is a point-in-time observation. It cannot revoke a
        # reviewed route (e.g. Spark), grant entitlement or prove a successful call.
        live = {model.id: model for model in observed}
        reviewed = {model.id: model for model in endpoint.models}
        return tuple(
            replace(model, metadata={
                **model.metadata,
                "inventory": {"reviewed": slug in reviewed, "discovered": slug in live},
            })
            for slug, model in (reviewed | live).items()
        )

    def _discover_models(self, endpoint: ProviderEndpoint) -> tuple[EndpointModel, ...] | None:
        if endpoint.provider_id == "openrouter":
            try:
                models = fetch_public_openrouter_models()
                return models
            except Exception:
                return None
        if TRANSPORTS.get(endpoint.protocol) and TRANSPORTS[endpoint.protocol].attribute == "gemini_transport":
            credential_options = self._endpoint_credential_options(endpoint)
            if not credential_options:
                return None
            try:
                models = fetch_gemini_models(
                    endpoint=endpoint,
                    base_url=endpoint.base_url,
                    api_key=str(credential_options[0].get("value") or ""),
                    auth_error_statuses=endpoint.auth_error_statuses,
                    api_key_400_is_auth=endpoint.auth_error_on_api_key_400,
                    static_models=endpoint.models,
                )
                return models
            except Exception:
                return None
        if endpoint.provider_id == "openai-codex":
            try:
                models = self.codex_transport.fetch_models(
                    endpoint,
                    static_models=endpoint.models,
                )
                return models
            except Exception:
                return None
        if endpoint.provider_id == "xai-oauth" and endpoint.supports_model_listing:
            api_key = self._resolve_setting(endpoint.auth_secret_id)
            if not api_key:
                return None
            try:
                models = self.openai_transport.fetch_models(
                    endpoint,
                    api_key=api_key,
                    static_models=endpoint.models,
                    runtime_headers=self._runtime_headers(endpoint.id),
                )
                return models
            except Exception:
                return None
        if endpoint.protocol == "openai-chat" and endpoint.supports_model_listing:
            credential_options = self._endpoint_credential_options(endpoint)
            if endpoint.auth_secret_id and not credential_options:
                return None
            try:
                models = self.openai_transport.fetch_models(
                    endpoint,
                    api_key=str(credential_options[0].get("value") or "")
                    if credential_options
                    else "",
                    static_models=endpoint.models,
                    runtime_headers=self._runtime_headers(endpoint.id),
                )
                return models
            except Exception:
                return None
        return None

    def _endpoint_requires_credential(self, endpoint: Any) -> bool:
        return bool(endpoint.auth_secret_id or getattr(endpoint, "auth_secret_refs", ()))

    def _request_credentials(self, endpoint: Any, request: CompletionRequest) -> list[dict[str, Any]]:
        """Eligibility precedes quota ordering and every provider attempt."""
        options = self._endpoint_credential_options(endpoint)
        policy = request.metadata.get("credential_policy", "configured")
        if policy == "configured":
            return options
        if policy != "free_only" or endpoint.provider_id != "gemini":
            raise ValueError("Unsupported credential policy for endpoint")
        # A slot name alone cannot establish project billing. Only include slots
        # explicitly confirmed free by the operator. Aliases cannot add eligibility.
        import os
        verified = set(os.environ.get("LLMKIT_VERIFIED_FREE_GEMINI_SLOTS", "").split(","))
        eligible = [o for o in options if o["tier"] == "free" and o["id"] in verified]
        if not eligible:
            raise ValueError("No verified free Gemini credential is configured")
        return eligible

    def _endpoint_credential_options(self, endpoint: Any) -> list[dict[str, Any]]:
        refs = sorted(
            getattr(endpoint, "auth_secret_refs", ()) or (),
            key=lambda item: (item.priority, item.id),
        )
        options: list[dict[str, Any]] = []
        for ref in refs:
            value = self._resolve_setting(ref.id)
            if value:
                options.append(
                    {
                        "id": ref.id,
                        "tier": ref.tier,
                        "priority": ref.priority,
                        "quota_scope": ref.quota_scope,
                        "value": value,
                    }
                )
        if options:
            return options
        auth_secret = endpoint.auth_secret_id
        value = self._resolve_setting(auth_secret) if auth_secret else None
        if value:
            return [
                {
                    "id": auth_secret,
                    "tier": "default",
                    "priority": 100,
                    "quota_scope": None,
                    "value": value,
                }
            ]
        return []

    def _endpoint_credential_env_candidates(self, endpoint: Any) -> list[str]:
        env_names: list[str] = []
        refs = getattr(endpoint, "auth_secret_refs", ()) or ()
        for ref in refs:
            env_names.extend(list_setting_env_candidates(ref.id))
        if endpoint.auth_secret_id:
            env_names.extend(list_setting_env_candidates(endpoint.auth_secret_id))
        return sorted(set(env_names))

    def _missing_credential_message(self, endpoint: Any) -> str:
        if endpoint.auth_secret_id == CODEX_AUTH_SETTING_ID:
            return (
                f"Missing credential for endpoint '{endpoint.id}'. "
                "Run `codex login` or sign in through llm-kit provider authentication."
            )
        if endpoint.auth_secret_id == XAI_AUTH_SETTING_ID:
            return (
                f"Missing credential for endpoint '{endpoint.id}'. "
                "Sign in through llm-kit provider authentication."
            )
        candidates = self._endpoint_credential_env_candidates(endpoint)
        if candidates:
            return (
                f"Missing credential for endpoint '{endpoint.id}'. "
                f"Set one of: {', '.join(candidates)}"
            )
        return f"Missing credential for endpoint '{endpoint.id}'."

    def _with_auth_metadata(
        self,
        response: NormalizedResponse,
        credential: dict[str, Any],
        attempts: list[dict[str, Any]],
    ) -> Any:
        if not isinstance(response, NormalizedResponse):
            return response
        if credential.get("id") is None and not attempts:
            return response
        raw_response = dict(response.raw_response)
        llmkit_metadata = raw_response.get("_llmkit")
        if not isinstance(llmkit_metadata, dict):
            llmkit_metadata = {}
        auth_metadata = {
            "auth_secret_id": credential.get("id"),
            "tier": credential.get("tier"),
            "priority": credential.get("priority"),
            "quota_scope": credential.get("quota_scope"),
        }
        if attempts:
            auth_metadata["fallback_attempts"] = list(attempts)
        llmkit_metadata["auth"] = auth_metadata
        if attempts:
            # Surface the full attempt history (transport retries, rate-limit
            # waits, credential fallbacks) so the envelope can expose it.
            llmkit_metadata["transport_attempts"] = list(attempts)
        raw_response["_llmkit"] = llmkit_metadata
        return replace(response, raw_response=raw_response)

    def _resolve_setting(self, setting_id: str | None) -> str | None:
        value, _source = resolve_setting_value(setting_id)
        return value

    def _runtime_headers(self, endpoint_id: str) -> dict[str, str]:
        endpoint = get_endpoint(endpoint_id)
        headers: dict[str, str] = {}
        for header_name, setting_id in endpoint.runtime_header_ids.items():
            value = self._resolve_setting(setting_id)
            if value:
                headers[header_name] = value
        metadata = getattr(endpoint, "metadata", None)
        if isinstance(metadata, dict) and metadata.get("requires_kimi_headers"):
            from llmkit.oauth_flows import kimi_common_headers

            headers.update(kimi_common_headers())
        if endpoint.provider_id == "github-copilot" or (
            isinstance(metadata, dict) and metadata.get("requires_copilot_headers")
        ):
            headers.update(
                {
                    "User-Agent": "copilot/1.0.82",
                    "Editor-Version": "copilot/1.0.82",
                    "Copilot-Integration-Id": "copilot-chat",
                    "Copilot-Harness-Id": "copilot-sdk",
                    "Openai-Intent": "conversation-agent",
                    "X-GitHub-Api-Version": "2026-08-01",
                    "X-Initiator": "user",
                }
            )
        return headers

    def _parse_completion_request(self, payload: dict[str, Any]) -> CompletionRequest:
        try:
            if payload.get("schema_version") == 1 or isinstance(payload.get("endpoint"), dict):
                return self._parse_v2_completion_request(payload)
            return self._parse_legacy_completion_request(payload)
        except ValueError as exc:
            raise RequestValidationError(str(exc)) from exc

    def _parse_v2_completion_request(self, payload: dict[str, Any]) -> CompletionRequest:
        forbidden = {
            "conversation_id",
            "max_tool_calls",
            "chain_state",
            "operator_preferences",
            "tool_loop_budget",
            "gateway_run_lifecycle",
        }
        present_forbidden = sorted(key for key in forbidden if key in payload)
        if present_forbidden:
            raise ValueError(
                "CompletionRequest v2 must not include gateway-owned fields: "
                + ", ".join(present_forbidden)
            )

        endpoint_payload = payload.get("endpoint")
        if not isinstance(endpoint_payload, dict):
            raise ValueError("'endpoint' is required.")
        # v2 callers pass a resolved route plus a model name. endpoint_id is
        # a full llmkit route such as "minimax-global-anthropic", while
        # model_id is only the provider model such as "MiniMax-M3"; consumer
        # gateways translate their (provider, model, api_format) inputs to
        # this pair before calling llmkit.
        endpoint_id = endpoint_payload.get("endpoint_id")
        model = endpoint_payload.get("model_id")
        if not isinstance(endpoint_id, str) or not endpoint_id:
            raise ValueError("'endpoint.endpoint_id' is required.")
        if not isinstance(model, str) or not model:
            raise ValueError("'endpoint.model_id' is required.")

        messages = self._parse_messages(payload.get("messages"))
        generation = payload.get("generation", {})
        if generation is None:
            generation = {}
        if not isinstance(generation, dict):
            raise ValueError("'generation' must be an object when provided.")

        max_tokens = _parse_output_limit(generation)

        tools = to_canonical_tools(payload.get("tools", ()))
        tool_choice = generation.get("tool_choice", payload.get("tool_choice"))
        extra_body = generation.get("extra_body", {})
        if not isinstance(extra_body, dict):
            extra_body = {}
        for key, value in generation.items():
            if key not in {
                "max_tokens",
                "max_output_tokens",
                "temperature",
                "stream",
                "json_mode",
                "tool_choice",
                "extra_body",
            }:
                extra_body.setdefault(key, value)
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}

        return CompletionRequest(
            endpoint_id=endpoint_id,
            model=model,
            messages=tuple(messages),
            max_tokens=max_tokens,
            temperature=(
                float(generation["temperature"])
                if generation.get("temperature") is not None
                else None
            ),
            stream=bool(generation.get("stream", False)),
            json_mode=bool(generation.get("json_mode", False)),
            tools=tools,
            tool_choice=tool_choice if isinstance(tool_choice, (str, dict)) else None,
            extra_body=extra_body,
            budget_policy=None,
            metadata=metadata,
            client_id=_resolve_client_id(payload),
        )

    def _parse_legacy_completion_request(self, payload: dict[str, Any]) -> CompletionRequest:
        endpoint_id = payload.get("endpoint_id")
        model = payload.get("model")
        if not isinstance(endpoint_id, str) or not endpoint_id:
            raise ValueError("'endpoint_id' is required.")
        if not isinstance(model, str) or not model:
            raise ValueError("'model' is required.")

        messages: list[LLMMessage] = []
        if isinstance(payload.get("messages"), list):
            messages = self._parse_messages(payload.get("messages"))
        else:
            system_prompt = payload.get("system")
            if isinstance(system_prompt, str) and system_prompt:
                messages.append(LLMMessage(role="system", content=system_prompt))
            input_content = payload.get("input")
            if input_content is not None:
                messages.append(LLMMessage(role="user", content=self._parse_content(input_content)))

        if not messages:
            raise ValueError("At least one message is required.")

        max_tokens = _parse_output_limit(payload)

        tools = to_canonical_tools(payload.get("tools", ()))
        tool_choice = payload.get("tool_choice")
        extra_body = payload.get("extra_body", {})
        if not isinstance(extra_body, dict):
            extra_body = {}
        budget_policy = self._parse_budget(payload.get("budget"))

        return CompletionRequest(
            endpoint_id=endpoint_id,
            model=model,
            messages=tuple(messages),
            max_tokens=max_tokens,
            temperature=(
                float(payload["temperature"]) if payload.get("temperature") is not None else None
            ),
            stream=bool(payload.get("stream", False)),
            json_mode=bool(payload.get("json_mode", False)),
            tools=tools,
            tool_choice=tool_choice if isinstance(tool_choice, (str, dict)) else None,
            extra_body=extra_body,
            budget_policy=budget_policy,
            metadata=(
                payload.get("metadata", {}) if isinstance(payload.get("metadata"), dict) else {}
            ),
            client_id=_resolve_client_id(payload),
        )

    def _parse_messages(self, payload: Any) -> list[LLMMessage]:
        if not isinstance(payload, list):
            raise ValueError("'messages' must be an array.")
        messages = [self._parse_message(item) for item in payload]
        if not messages:
            raise ValueError("At least one message is required.")
        return messages

    def _parse_message(self, payload: Any) -> LLMMessage:
        if not isinstance(payload, dict):
            raise ValueError("Each message must be an object.")
        role = payload.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("Each message requires a string 'role'.")
        return LLMMessage(
            role=role,
            content=self._parse_content(payload.get("content", "")),
            tool_call_id=(
                str(payload["tool_call_id"]) if payload.get("tool_call_id") is not None else None
            ),
            tool_calls=(
                [dict(item) for item in payload["tool_calls"] if isinstance(item, dict)]
                if isinstance(payload.get("tool_calls"), list)
                else None
            ),
            name=str(payload["name"]) if payload.get("name") is not None else None,
            reasoning_content=(
                str(payload["reasoning_content"])
                if payload.get("reasoning_content") is not None
                else None
            ),
            prefix=bool(payload["prefix"]) if payload.get("prefix") is not None else None,
        )

    def _parse_content(self, content: Any) -> str | list[dict[str, Any]]:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            blocks: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    raise ValueError("Content blocks must be objects.")
                blocks.append(dict(block))
            return blocks
        raise ValueError("Message content must be a string or a list of content blocks.")

    def _parse_budget(self, payload: Any) -> BudgetPolicy | None:
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise ValueError("'budget' must be an object when provided.")
        return BudgetPolicy(
            mode=str(payload.get("mode", "warn")),
            max_estimated_cost_usd=_float_or_none(payload.get("max_estimated_cost_usd")),
            daily_cost_usd=_float_or_none(payload.get("daily_cost_usd")),
            monthly_cost_usd=_float_or_none(payload.get("monthly_cost_usd")),
            notes=str(payload["notes"]) if payload.get("notes") is not None else None,
        )

    def _merge_budget(
        self,
        endpoint_budget: BudgetPolicy,
        request_budget: BudgetPolicy | None,
    ) -> BudgetPolicy:
        if request_budget is None:
            return endpoint_budget
        merged = endpoint_budget
        if request_budget.mode:
            merged = replace(merged, mode=request_budget.mode)
        if request_budget.max_estimated_cost_usd is not None:
            merged = replace(merged, max_estimated_cost_usd=request_budget.max_estimated_cost_usd)
        if request_budget.daily_cost_usd is not None:
            merged = replace(merged, daily_cost_usd=request_budget.daily_cost_usd)
        if request_budget.monthly_cost_usd is not None:
            merged = replace(merged, monthly_cost_usd=request_budget.monthly_cost_usd)
        if request_budget.notes is not None:
            merged = replace(merged, notes=request_budget.notes)
        return merged

    def _estimate_request_cost(
        self,
        endpoint_id: str,
        model_id: str,
        messages: tuple[LLMMessage, ...],
        max_tokens: int | None,
    ) -> float | None:
        # Subscription/quota endpoints have no per-token real cost, so there is
        # nothing to estimate for budget enforcement (usage is tracked against
        # quota windows instead, never dollar budgets).
        try:
            if get_endpoint(endpoint_id).pricing_mode != "per_token":
                return None
        except KeyError:
            pass
        if max_tokens is None:
            # No output estimate is needed if the output rate is explicitly zero.
            pricing = self._pricing_for(endpoint_id, model_id)
            if pricing is None or pricing.input is None or pricing.output != 0:
                return None
            max_tokens = 0
        input_tokens = _estimate_message_tokens(messages)
        return self._estimate_actual_cost(endpoint_id, model_id, input_tokens, max_tokens)

    def _pricing_for(self, endpoint_id: str, model_id: str) -> PricingMetadata | None:
        """Return the static PricingMetadata for a pair, or None; memoized.

        The non-refresh model set is the immutable endpoint registry, so this
        answer is stable for the process lifetime. Caching it removes a linear
        model scan from every cost estimate on the request hot path.
        """
        key = (endpoint_id, model_id)
        cached = self._pricing_cache.get(key, _UNSET)
        if cached is not _UNSET:
            return cached  # type: ignore[return-value]
        pricing: PricingMetadata | None = None
        for model in self._models_for_endpoint(endpoint_id, refresh=False):
            if model.id == model_id:
                pricing = model.pricing
                break
        self._pricing_cache[key] = pricing
        return pricing

    def _estimate_actual_cost(
        self,
        endpoint_id: str,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        *,
        cached_input_tokens: int = 0,
        cache_miss_input_tokens: int | None = None,
    ) -> float | None:
        pricing = self._pricing_for(endpoint_id, model_id)
        if pricing is None or pricing.currency != "USD":
            return None
        return pricing.estimate_cost(
            input_tokens,
            output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_miss_input_tokens=cache_miss_input_tokens,
        )

    def _response_actual_cost(
        self,
        endpoint_id: str,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        cost_breakdown: dict[str, Any],
        *,
        cached_input_tokens: int = 0,
        cache_miss_input_tokens: int | None = None,
    ) -> float | None:
        # Prefer the provider/normalized envelope's own cache-aware total; only
        # fall back to re-estimating from pricing when it is absent, and make
        # that fallback cache-aware too (discounted cache-hit input rate) instead
        # of billing every input token at the full rate.
        if cost_breakdown.get("total_cost_usd") is not None:
            return float(cost_breakdown["total_cost_usd"])
        return self._estimate_actual_cost(
            endpoint_id,
            model_id,
            input_tokens,
            output_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_miss_input_tokens=cache_miss_input_tokens,
        )

    def _enforce_budget(
        self,
        *,
        endpoint_id: str,
        budget: BudgetPolicy,
        estimated_request_cost: float | None,
        estimate_unavailable_reason: str | None = None,
        client_id: str | None = None,
    ) -> list[str]:
        """Enforce the global endpoint budget and any per-client budget.

        Both layers apply and the most restrictive wins: the endpoint (global)
        ceiling protects the shared provider account, while an optional per-client
        budget (quotas.json ``clients`` section) can further cap or merely warn a
        single client. An ``enforce`` breach on either layer raises
        :class:`BudgetExceededError`; a ``warn`` breach is annotated on the
        response envelope. With no client config the client layer is a complete
        no-op, so default behavior is byte-identical.
        """
        warnings = self._enforce_endpoint_budget(
            endpoint_id=endpoint_id,
            budget=budget,
            estimated_request_cost=estimated_request_cost,
            estimate_unavailable_reason=estimate_unavailable_reason,
        )
        self._enforce_client_budget(client_id, estimated_request_cost, warnings)
        return warnings

    def _enforce_client_budget(
        self,
        client_id: str | None,
        estimated_request_cost: float | None,
        warnings: list[str],
    ) -> None:
        """Layer an optional per-client cost budget over the global endpoint cap.

        Reads the per-client day/month spend from the same aggregate the usage
        journal already maintains (cache-aware actuals). Opt-in: absent a
        configured ``clients`` entry for this client this is a no-op that never
        touches the usage aggregate. ``enforce`` mode raises with a client-scoped
        message; ``warn`` mode appends to the same warning channel as the global
        budget. "unknown"-client traffic is capped too when configured for it.
        """
        if not client_id:
            return
        policy = self.state.client_budget(client_id)
        if policy is None:
            return
        daily = policy.daily_cost_usd
        monthly = policy.monthly_cost_usd
        if daily is None and monthly is None:
            return

        day_cost, month_cost = self.state.client_cost_window(client_id)
        reasons: list[str] = []
        if estimated_request_cost is None:
            if daily is not None and day_cost >= daily:
                reasons.append(
                    f"client '{client_id}' accumulated daily cost ${day_cost:.6f} already "
                    f"meets or exceeds daily_cost_usd ${daily:.6f} and this request's "
                    f"additional cost could not be estimated"
                )
            if monthly is not None and month_cost >= monthly:
                reasons.append(
                    f"client '{client_id}' accumulated monthly cost ${month_cost:.6f} already "
                    f"meets or exceeds monthly_cost_usd ${monthly:.6f} and this request's "
                    f"additional cost could not be estimated"
                )
        else:
            if daily is not None and day_cost + estimated_request_cost > daily:
                reasons.append(
                    f"client '{client_id}' projected daily cost "
                    f"${day_cost + estimated_request_cost:.6f} exceeds daily_cost_usd "
                    f"${daily:.6f}"
                )
            if monthly is not None and month_cost + estimated_request_cost > monthly:
                reasons.append(
                    f"client '{client_id}' projected monthly cost "
                    f"${month_cost + estimated_request_cost:.6f} exceeds monthly_cost_usd "
                    f"${monthly:.6f}"
                )

        if reasons:
            message = "; ".join(reasons)
            if policy.mode == "enforce":
                raise BudgetExceededError(message)
            warnings.extend(reasons)

    def _enforce_endpoint_budget(
        self,
        *,
        endpoint_id: str,
        budget: BudgetPolicy,
        estimated_request_cost: float | None,
        estimate_unavailable_reason: str | None = None,
    ) -> list[str]:
        warnings: list[str] = []
        reasons: list[str] = []

        has_cost_budget = (
            budget.max_estimated_cost_usd is not None
            or budget.daily_cost_usd is not None
            or budget.monthly_cost_usd is not None
        )
        # No cost limits are in effect, so there is nothing to check against
        # historical usage. Short-circuit before touching the usage aggregate.
        if not has_cost_budget:
            return warnings

        # Only the rolling day/month limits need historical spend; the
        # per-request ceiling is evaluated against this request alone.
        if budget.daily_cost_usd is not None or budget.monthly_cost_usd is not None:
            day_cost, month_cost = self.state.usage_cost_window(endpoint_id)
        else:
            day_cost = 0.0
            month_cost = 0.0

        if estimated_request_cost is None:
            if has_cost_budget:
                warnings.append(
                    estimate_unavailable_reason
                    or (
                        "Budget is configured, but the endpoint lacks numeric pricing metadata "
                        "for this model."
                    )
                )
            # The per-request estimate is unavailable, but the rolling day/month
            # ceilings are a property of accumulated history and are knowable
            # without it. Treat the unknown increment as >= 0 and reject when
            # history alone already meets-or-exceeds a configured cap; only the
            # estimate-dependent headroom check is skipped.
            if budget.daily_cost_usd is not None and day_cost >= budget.daily_cost_usd:
                reasons.append(
                    f"accumulated daily cost ${day_cost:.6f} already meets or exceeds "
                    f"daily_cost_usd ${budget.daily_cost_usd:.6f} and this request's "
                    f"additional cost could not be estimated"
                )
            if budget.monthly_cost_usd is not None and month_cost >= budget.monthly_cost_usd:
                reasons.append(
                    f"accumulated monthly cost ${month_cost:.6f} already meets or exceeds "
                    f"monthly_cost_usd ${budget.monthly_cost_usd:.6f} and this request's "
                    f"additional cost could not be estimated"
                )
        else:
            if (
                budget.max_estimated_cost_usd is not None
                and estimated_request_cost > budget.max_estimated_cost_usd
            ):
                reasons.append(
                    f"estimated request cost ${estimated_request_cost:.6f} exceeds "
                    f"max_estimated_cost_usd ${budget.max_estimated_cost_usd:.6f}"
                )
            if (
                budget.daily_cost_usd is not None
                and day_cost + estimated_request_cost > budget.daily_cost_usd
            ):
                reasons.append(
                    f"projected daily cost ${day_cost + estimated_request_cost:.6f} "
                    f"exceeds daily_cost_usd ${budget.daily_cost_usd:.6f}"
                )
            if (
                budget.monthly_cost_usd is not None
                and month_cost + estimated_request_cost > budget.monthly_cost_usd
            ):
                reasons.append(
                    f"projected monthly cost ${month_cost + estimated_request_cost:.6f} "
                    f"exceeds monthly_cost_usd ${budget.monthly_cost_usd:.6f}"
                )

        if reasons:
            message = "; ".join(reasons)
            if budget.mode == "enforce":
                raise BudgetExceededError(message)
            warnings.extend(reasons)

        return warnings

    def _prompt_preview(self, messages: tuple[LLMMessage, ...]) -> str:
        snippets: list[str] = []
        for message in messages:
            if message.role != "user":
                continue
            if isinstance(message.content, str):
                snippets.append(message.content)
            else:
                for block in message.content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        snippets.append(str(block.get("text", "")))
        joined = " ".join(snippets).replace("\n", " ").replace("\t", " ").strip()
        return joined[:120]


def _apply_attempts(envelope: dict[str, Any], attempts: list[dict[str, Any]] | None) -> None:
    """Additively expose transport attempt history on success and error envelopes."""
    if not attempts:
        return
    envelope["attempts"] = list(attempts)
    envelope["attempts_count"] = len(attempts)


def _exchange_log_enabled() -> bool:
    """Whether full-content provider-exchange retention is explicitly enabled."""
    raw = os.environ.get("LLMKIT_EXCHANGE_LOG", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _exchange_log_max_bytes() -> int:
    """Max active provider-exchange log size in bytes before rotation.

    Configured by ``LLMKIT_EXCHANGE_LOG_MAX_MB`` (default 256). A non-positive
    or unparseable value disables rotation (returns 0).
    """
    raw = os.environ.get("LLMKIT_EXCHANGE_LOG_MAX_MB", "256")
    try:
        max_mb = float(raw)
    except (TypeError, ValueError):
        max_mb = 256.0
    if max_mb <= 0:
        return 0
    return int(max_mb * 1024 * 1024)


def _new_call_id() -> str:
    """A per-attempt id the two-phase usage journal will later key on."""
    return f"call_{uuid.uuid4().hex}"


def _resolve_client_id(payload: dict[str, Any]) -> str:
    """Resolve the client id for usage attribution and per-client controls.

    Resolution order (first that yields a usable token wins):
      1. ``_llmkit_auth_client`` — an AUTHENTICATED identity bound by the http
         layer from a valid bearer token (phase 3). When present it overrides
         every declared source: a token binds identity, so the caller cannot
         re-declare it. The http layer strips this reserved key from the inbound
         body before (re)setting it, so it can never be spoofed from a request.
      2. ``caller.client_id`` (the consumer's declared identity slot),
      3. ``caller.source`` (a coarser declared origin),
      4. the ``X-LLMKIT-Client`` HTTP header, injected by the http layer into
         ``_llmkit_client_header`` since raw headers do not reach the service,
      5. otherwise ``"unknown"``.

    NOTE ON PRECEDENCE: the phase-1 declared chain shipped as
    caller.client_id > caller.source > header, and that order is preserved here so
    already-shipped attribution behavior does not change. Authentication (phase 3)
    only *adds* a new top rank; when auth is unconfigured this function is
    byte-identical to phase 1.
    """
    caller = payload.get("caller")
    candidates: list[Any] = [payload.get("_llmkit_auth_client")]
    if isinstance(caller, dict):
        candidates.append(caller.get("client_id"))
        candidates.append(caller.get("source"))
    candidates.append(payload.get("_llmkit_client_header"))
    for candidate in candidates:
        token = normalize_client_id(candidate)
        if token:
            return token
    return DEFAULT_CLIENT_ID


def _attempts_from_response(response: NormalizedResponse) -> list[dict[str, Any]]:
    raw = getattr(response, "raw_response", None)
    if not isinstance(raw, dict):
        return []
    llmkit_metadata = raw.get("_llmkit")
    if not isinstance(llmkit_metadata, dict):
        return []
    attempts = llmkit_metadata.get("transport_attempts")
    return list(attempts) if isinstance(attempts, list) else []


def _attempts_from_exception(exc: BaseException | None) -> list[dict[str, Any]]:
    attempts = getattr(exc, "llmkit_transport_attempts", None)
    return list(attempts) if isinstance(attempts, list) else []


def _parse_output_limit(generation: dict[str, Any]) -> int | None:
    values = [generation[key] for key in ("max_tokens", "max_output_tokens") if generation.get(key) is not None]
    if any(type(value) is not int or value <= 0 for value in values):
        raise RequestValidationError("max_tokens/max_output_tokens must be positive integers.")
    if len(set(values)) > 1:
        raise RequestValidationError("Conflicting max_tokens and max_output_tokens values; provide one explicit limit.")
    return values[0] if values else None


def _estimate_message_tokens(messages: tuple[LLMMessage, ...]) -> int:
    total = 0
    for message in messages:
        total += count_tokens(message.role)
        if isinstance(message.content, str):
            total += count_tokens(message.content)
            continue
        for block in message.content:
            if not isinstance(block, dict):
                total += count_tokens(str(block))
                continue
            if block.get("type") == "text":
                total += count_tokens(str(block.get("text", "")))
            elif block.get("type") in {"image", "image_url"}:
                total += 1_000
            else:
                total += count_tokens(str(block))
    return total


# Sentinel distinguishing "not yet cached" from a cached ``None`` (a pair with
# no pricing) in the per-(endpoint, model) pricing memo.
_UNSET = object()


def _float_or_none(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _first_float_or_none(*values: object) -> float | None:
    for value in values:
        if value is None:
            continue
        parsed = _float_or_none(value)
        if parsed is not None:
            return parsed
    return None


def _int_or_none(value: object) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _first_int_or_none(*values: object) -> int | None:
    for value in values:
        if value is None:
            continue
        parsed = _int_or_none(value)
        if parsed is not None:
            return parsed
    return None


def _strip_schema_version(payload: dict[str, Any]) -> dict[str, Any]:
    data = dict(payload)
    data.pop("schema_version", None)
    return data


def _sse_event(event: CompletionStreamEvent) -> bytes:
    data = json.dumps(event.data, sort_keys=True, separators=(",", ":"), default=str)
    return f"event: {event.event}\ndata: {data}\n\n".encode()


def _exception_record(exc: BaseException) -> dict[str, Any]:
    record: dict[str, Any] = {
        "class": exc.__class__.__name__,
        "message": str(exc),
    }
    for attr in ("details", "status_code", "provider", "retry_after", "model", "reported_usage"):
        value = getattr(exc, attr, None)
        if value is not None:
            record[attr] = value
    return record
