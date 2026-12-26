# SPDX-License-Identifier: AGPL-3.0-or-later
"""Types shared by llmkit's LLMKit-facing provider registry."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

from llmkit._provider_base import LLMMessage


def _sorted_unique(values: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted(set(values)))


@dataclass(frozen=True, slots=True)
class PricingMetadata:
    """Normalized pricing metadata for a endpoint model."""

    currency: str = "USD"
    unit: str = "per_1m_tokens"
    input: float | None = None
    output: float | None = None
    cached_input: float | None = None
    cache_write: float | None = None
    request: float | None = None
    image: float | None = None
    notes: str | None = None
    source_url: str | None = None

    def estimate_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        *,
        cached_input_tokens: int = 0,
        cache_miss_input_tokens: int | None = None,
    ) -> float | None:
        """Estimate request cost when token pricing is available."""
        if self.input is None or self.output is None:
            return None
        if cached_input_tokens > 0 and self.cached_input is not None:
            miss_tokens = (
                cache_miss_input_tokens
                if cache_miss_input_tokens is not None
                else max(0, input_tokens - cached_input_tokens)
            )
            total = (
                cached_input_tokens * self.cached_input
                + miss_tokens * self.input
                + output_tokens * self.output
            ) / 1_000_000
        else:
            total = (input_tokens * self.input + output_tokens * self.output) / 1_000_000
        return round(total, 12)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BudgetPolicy:
    """Budget limits applied before executing a request."""

    mode: str = "warn"
    max_estimated_cost_usd: float | None = None
    daily_cost_usd: float | None = None
    monthly_cost_usd: float | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AuthSecretRef:
    """Ordered credential reference for a provider endpoint."""

    id: str
    tier: str = "default"
    priority: int = 100
    quota_scope: str | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EndpointModel:
    """A model exposed through a specific stable endpoint."""

    # Contract boundary: this is the model name only, for example
    # "MiniMax-M3"; region and API format live on ProviderEndpoint.
    id: str
    display_name: str
    context_window_tokens: int | None = None
    max_output_tokens: int | None = None
    default_output_tokens: int | None = None
    capabilities: tuple[str, ...] = ()
    pricing: PricingMetadata = field(default_factory=PricingMetadata)
    # Optional VIRTUAL pricing: an API-equivalent *reference* rate used only to
    # produce a ``virtual_cost_usd`` for comparison/reporting on subscription and
    # quota endpoints. It is NEVER counted as real spend and NEVER enters budget
    # enforcement. Same shape as ``pricing`` (a PricingMetadata) and defaults to
    # None, which means "no virtual reference rate declared".
    #
    # This is intentionally left None in the registry: DO NOT invent rates. To
    # enable a virtual reference cost for a subscription/quota model (the
    # openai-codex ``gpt-5.x`` rows are the intended target), the operator fills a
    # ``virtual_pricing=_pricing(input=..., output=...)`` on that ModelDecl using
    # the equivalent public API list price. A virtual_pricing set on a
    # ``per_token`` endpoint is a misconfiguration (the consistency lint errors on
    # it), because per-token endpoints already carry real pricing.
    virtual_pricing: PricingMetadata | None = None
    notes: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Typed behavior flags (see docs/reviews/2026-07-14-provider-ergonomics.md §4.3).
    # These replace per-provider/per-model-name conditionals that the transports
    # package previously hardcoded. They drive runtime behavior; the declared
    # divergences in endpoints.py are derived from them (single source of truth).
    #
    # thinking_dialect selects the reasoning/thinking payload-adjustment dialect
    # for the OpenAI-compatible transport ("moonshot_kimi" applies the Kimi
    # thinking-mode syntax + default-enabled thinking). None means
    # the plain OpenAI chat contract with no thinking adjustments.
    thinking_dialect: str | None = None
    # Historical recommendation only; never overrides an authored output cap.
    thinking_token_floor: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "capabilities", _sorted_unique(self.capabilities))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["pricing"] = self.pricing.to_dict()
        # Behavior flags are internal drivers, not part of the serialized catalog
        # surface; keep the model catalog envelope byte-identical to pre-flag output.
        data.pop("thinking_dialect", None)
        data.pop("thinking_token_floor", None)
        # ``virtual_pricing`` is additive: emit it only when a reference rate is
        # declared, so every existing (None) row stays byte-identical to before.
        if self.virtual_pricing is None:
            data.pop("virtual_pricing", None)
        else:
            data["virtual_pricing"] = self.virtual_pricing.to_dict()
        return data


@dataclass(frozen=True, slots=True)
class ProviderEndpoint:
    """A stable LLMKit-visible execution endpoint."""

    # Contract boundary: id is the fully resolved route, for example
    # "minimax-global-anthropic", not a bare provider name. A callable target
    # is the pair (endpoint_id, model_id), surfaced as model_endpoint_id
    # "{endpoint_id}:{model_id}". Consumer layers resolve their own
    # (provider, model, api_format) vocabulary to this pair before calling
    # llmkit; they do not pin llmkit endpoint IDs from client requests.
    id: str
    provider_id: str
    display_name: str
    protocol: str
    region: str
    base_url: str
    auth_secret_id: str | None
    models: tuple[EndpointModel, ...]
    default_model: str
    capabilities: tuple[str, ...] = ()
    notes: str | None = None
    source_urls: tuple[str, ...] = ()
    available: bool = True
    allow_custom_model: bool = False
    supports_model_listing: bool = False
    runtime_header_ids: dict[str, str] = field(default_factory=dict)
    auth_secret_refs: tuple[AuthSecretRef, ...] = ()
    default_budget_policy: BudgetPolicy = field(default_factory=BudgetPolicy)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Optional endpoint-specific completion lifecycle timers. ``None`` inherits
    # the process-wide default resolved by the HTTP server.  They are emitted in
    # the catalog only when explicitly configured, so every existing endpoint's
    # serialized shape remains unchanged.
    time_to_first_event_seconds: float | None = None
    stream_stall_seconds: float | None = None
    completion_ceiling_seconds: float | None = None
    # Pricing/accounting mode for this endpoint (additive; default preserves
    # today's behavior for every existing row):
    #   * "per_token"    -- metered per-token API billing (real cost tracked).
    #   * "subscription" -- flat-rate plan (e.g. ChatGPT-plan Codex OAuth); real
    #     per-token cost is Not Applicable and is emitted as null-and-flagged.
    #   * "quota"        -- coding-plan / quota endpoint (e.g. the Z.AI and GLM
    #     coding-plan secrets); per-token cost is likewise N/A, usage is tracked
    #     against plan quota windows instead.
    # For "subscription"/"quota", real cost fields become null and a ``billing``
    # marker is emitted; an optional VIRTUAL reference cost may be shown for
    # comparison but never counts as spend and never enters budget enforcement.
    pricing_mode: str = "per_token"
    # Typed behavior flags (see docs/reviews/2026-07-14-provider-ergonomics.md §4.3).
    # These replace the transports package's inline ``provider_id == "..."``
    # conditionals and per-provider constants. They drive runtime behavior and the
    # declared divergences in endpoints.py are derived from them.
    #
    # chat_dialect selects an OpenAI-compatible sub-dialect code path in
    # OpenAICompatTransport ("deepseek" routes to the DeepSeek request builder,
    # prefix-cache usage details, and cost breakdown). None is the plain contract.
    chat_dialect: str | None = None
    # strips_reasoning_content_in_history drops ``reasoning_content`` from assistant
    # history messages (Groq rejects it on follow-up tool turns).
    strips_reasoning_content_in_history: bool = False
    # auth_error_statuses is the set of HTTP status codes mapped to an
    # AuthenticationError by the shared transport error handler. 401 is universal;
    # ChatGPT-backed Codex and Gemini also treat 403 as an auth failure.
    auth_error_statuses: tuple[int, ...] = (401,)
    # auth_error_on_api_key_400 maps an HTTP 400 whose body mentions API_KEY to an
    # AuthenticationError (Gemini reports invalid keys as 400 API_KEY_INVALID).
    auth_error_on_api_key_400: bool = False
    # Registry-readable transport-divergence facts promoted from the transports
    # package so the Magic-ready resolver can decide compatibility BEFORE dispatch
    # (the transport enforcement stays in place as the backstop). Additive typed
    # fields following the thinking_dialect/chat_dialect pattern; they are internal
    # runtime/resolver drivers and are intentionally NOT emitted by ``to_dict`` so
    # the serialized catalog envelope stays byte-identical.
    #
    # requires_streaming: the provider backend only serves a streamed transport
    # (Codex ChatGPT Responses, xAI SuperGrok Responses); a non-streaming caller is
    # served by collecting the stream, so this is informational for the resolver.
    requires_streaming: bool = False
    # rejects_explicit_max_tokens: the backend rejects an explicit output-token cap
    # (Codex ChatGPT Responses). Under the NON-WEAKENING law an authored
    # ``generation.max_tokens`` on such a route is a candidate capability_conflict
    # (the old bug silently OMITTED it); the resolver skips the candidate instead.
    rejects_explicit_max_tokens: bool = False
    # reasoning_with_forced_tool_choice_supported: whether reasoning/thinking and a
    # forced (required) tool choice are provably supported TOGETHER on this route.
    # Capability tuples advertise "reasoning" and "tool_use" independently but do
    # not prove the combination works; DeepSeek accepts each alone yet 400s on
    # thinking + required tool choice (the DeepSeek incident). Default True (proven
    # for the general OpenAI/Anthropic contract); set False on routes where the
    # combination is known-unsupported so the resolver skips rather than dispatches.
    reasoning_with_forced_tool_choice_supported: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "capabilities", _sorted_unique(self.capabilities))
        for field_name in (
            "time_to_first_event_seconds",
            "stream_stall_seconds",
            "completion_ceiling_seconds",
        ):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value <= 0
            ):
                raise ValueError(f"{field_name} must be a positive number or null")

    def model_by_id(self, model_id: str) -> EndpointModel | None:
        for model in self.models:
            if model.id == model_id:
                return model
        return None

    def to_dict(self) -> dict[str, Any]:
        data = {
            "id": self.id,
            "provider_id": self.provider_id,
            "display_name": self.display_name,
            "protocol": self.protocol,
            "region": self.region,
            "base_url": self.base_url,
            "auth_secret_id": self.auth_secret_id,
            "default_model": self.default_model,
            "pricing_mode": self.pricing_mode,
            "capabilities": list(self.capabilities),
            "notes": self.notes,
            "source_urls": list(self.source_urls),
            "available": self.available,
            "allow_custom_model": self.allow_custom_model,
            "supports_model_listing": self.supports_model_listing,
            "runtime_header_ids": dict(self.runtime_header_ids),
            "auth_secret_refs": [item.to_dict() for item in self.auth_secret_refs],
            "default_budget_policy": self.default_budget_policy.to_dict(),
            "metadata": dict(self.metadata),
            "models": [model.to_dict() for model in self.models],
        }
        for field_name in (
            "time_to_first_event_seconds",
            "stream_stall_seconds",
            "completion_ceiling_seconds",
        ):
            value = getattr(self, field_name)
            if value is not None:
                data[field_name] = value
        return data


@dataclass(frozen=True, slots=True)
class HealthState:
    """Current health and smoke-test status for a endpoint."""

    status: str
    message: str
    checked_at: str | None = None
    latency_ms: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class UsageRecord:
    """A persisted LLMKit request usage record."""

    timestamp: str
    endpoint_id: str
    provider_id: str
    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float | None
    finish_reason: str
    prompt_preview: str
    request_id: str | None = None
    # Declared client identity for multi-client usage attribution. Absent on
    # legacy records, which read back as "unknown".
    client: str = "unknown"
    # Cache accounting (additive; absent on legacy/pre-cache-fidelity records,
    # which read back as 0 / None). ``cached_input_tokens`` are prompt tokens the
    # provider served from its prefix cache (billed at the discounted cache-read
    # rate); ``cache_write_tokens`` are tokens the provider wrote INTO its cache
    # (billed at a write premium on Anthropic-style providers, absent/zero on
    # implicit-cache providers). ``cache_savings_usd`` is the finalize-time delta
    # between the full-input-price cost and the realized cache-aware cost.
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_savings_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class NormalizedResponse:
    """Normalized LLMKit response payload."""

    request_id: str | None
    model: str
    finish_reason: str
    output_text: str
    content_blocks: tuple[dict[str, Any], ...]
    tool_calls: tuple[dict[str, Any], ...]
    input_tokens: int
    output_tokens: int
    raw_response: dict[str, Any]
    usage_details: dict[str, Any] = field(default_factory=dict)
    cost_breakdown: dict[str, Any] = field(default_factory=dict)
    system_fingerprint: str | None = None
    mode: str | None = None
    warnings: tuple[str, ...] = ()
    provider_continuity_blocks: tuple[dict[str, Any], ...] = ()
    # Generated (output) media blocks, e.g. images a model emits alongside its
    # text (see docs/reviews/2026-07-21-capability-evolution.md §2). Additive and
    # default-empty so every existing text response stays byte-identical: the
    # envelope's ``response.media`` key is emitted ONLY when this is non-empty.
    # ``response.content`` is NEVER promoted to an array (contract rule 4.1(3));
    # images ride here as sibling blocks of shape
    # ``{"type": "image", "mime_type": str, "source": {"kind": "base64",
    # "data": str}}`` plus optional ``width``/``height``/``seed``/``revised_prompt``.
    media: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        usage = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
        }
        usage.update(self.usage_details)
        payload = {
            "request_id": self.request_id,
            "model": self.model,
            "finish_reason": self.finish_reason,
            "output_text": self.output_text,
            "content_blocks": [dict(block) for block in self.content_blocks],
            "tool_calls": [dict(tool_call) for tool_call in self.tool_calls],
            "usage": usage,
            "cost_breakdown": dict(self.cost_breakdown),
            "system_fingerprint": self.system_fingerprint,
            "mode": self.mode,
            "warnings": list(self.warnings),
            "raw_response": self.raw_response,
        }
        if self.provider_continuity_blocks:
            payload["provider_continuity_blocks"] = [
                deepcopy(block) for block in self.provider_continuity_blocks
            ]
        if self.media:
            payload["media"] = [deepcopy(block) for block in self.media]
        return payload


@dataclass(frozen=True, slots=True)
class CompletionRequest:
    """LLMKit completion request."""

    endpoint_id: str
    model: str
    messages: tuple[LLMMessage, ...]
    max_tokens: int | None = None
    temperature: float | None = None
    stream: bool = False
    json_mode: bool = False
    tools: tuple[dict[str, Any], ...] = ()
    tool_choice: str | dict[str, Any] | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    budget_policy: BudgetPolicy | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Declared client identity (see gateway multi-client phase 1). Resolved from
    # the request's ``caller`` object or the X-LLMKIT-Client header; defaults to
    # "unknown" when no client is declared.
    client_id: str = "unknown"


@dataclass(frozen=True, slots=True)
class CompletionStreamEvent:
    """Transport-neutral completion stream event."""

    event: str
    data: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": self.event,
            "data": dict(self.data),
        }
