# SPDX-License-Identifier: AGPL-3.0-or-later
"""Endpoint metadata and provider-dialect overlay helpers."""

from __future__ import annotations

from typing import Any

from llmkit.types import EndpointModel, ProviderEndpoint


def endpoint_metadata(
    endpoint: ProviderEndpoint,
    model_id: str,
    *,
    resolved_model_id: str | None = None,
) -> dict[str, Any]:
    """Build v2 endpoint metadata for a configured model endpoint."""
    resolved = resolved_model_id or resolve_model_id(endpoint, model_id)
    return {
        "schema_version": 1,
        "endpoint_id": endpoint.id,
        "provider_id": endpoint.provider_id,
        "model_id": model_id,
        "resolved_model_id": resolved,
        "wire_format": wire_format_for_protocol(endpoint.protocol),
        "dialect_id": dialect_id_for_endpoint(endpoint),
        "known_divergences": known_divergences_for_endpoint(endpoint, model_id),
    }


def endpoint_catalog_overlay(endpoint: ProviderEndpoint) -> dict[str, Any]:
    """Build endpoint-level v2 overlay fields for catalog/listing responses."""
    return {
        "wire_format": wire_format_for_protocol(endpoint.protocol),
        "dialect_id": dialect_id_for_endpoint(endpoint),
        "known_divergences": known_divergences_for_endpoint(endpoint, endpoint.default_model),
        "streaming_mode": streaming_mode_for_endpoint(endpoint),
    }


def provider_overlay(endpoint: ProviderEndpoint, model_id: str) -> dict[str, Any]:
    """Build a semi-structured provider overlay record."""
    return {
        "schema_version": 1,
        "endpoint_id": endpoint.id,
        "provider_id": endpoint.provider_id,
        "model_id": model_id,
        "wire_format": wire_format_for_protocol(endpoint.protocol),
        "dialect_id": dialect_id_for_endpoint(endpoint),
        "known_divergences": known_divergences_for_endpoint(endpoint, model_id),
        "overlay_source": {
            "source": "llmkit_registry",
            "confidence": "configured_verified",
        },
    }


def wire_format_for_protocol(protocol: str) -> str:
    if protocol == "openai-chat":
        return "openai_compatible"
    if protocol == "anthropic-messages":
        return "anthropic_compatible"
    if protocol in {"gemini-direct-rest", "gemini-decisions"}:
        return "google_generative_language"
    if protocol == "codex-responses":
        return "openai_responses"
    if protocol == "xai-responses":
        return "xai_responses"
    if protocol == "antigravity-acp":
        return "antigravity_acp"
    if protocol == "google-interactions":
        return "google_interactions"
    return "custom"


def dialect_id_for_endpoint(endpoint: ProviderEndpoint) -> str:
    provider_key = _dialect_provider_key(endpoint)
    wire_format = wire_format_for_protocol(endpoint.protocol)
    if endpoint.protocol == "gemini-decisions":
        return "gemini_decisions"
    if endpoint.protocol == "xai-responses":
        return "xai_oauth_responses"
    if endpoint.protocol == "antigravity-acp":
        return "antigravity_cli_acp"
    if endpoint.protocol == "google-interactions":
        return "google_ai_ultra_interactions"
    if wire_format == "openai_compatible":
        return f"{provider_key}_openai_compat"
    if wire_format == "anthropic_compatible":
        return f"{provider_key}_anthropic_compat"
    if wire_format == "google_generative_language":
        return f"{provider_key}_direct_rest"
    if wire_format == "openai_responses":
        return f"{provider_key}_codex_responses"
    return f"{provider_key}_custom"


def resolve_model_id(endpoint: ProviderEndpoint, model_id: str) -> str:
    model = endpoint.model_by_id(model_id)
    alias = _metadata_string(model, "alias_for")
    return alias or model_id


def streaming_mode_for_endpoint(endpoint: ProviderEndpoint) -> str:
    value = endpoint.metadata.get("streaming_mode")
    if value in {"native", "simulated", "disabled"}:
        return str(value)
    return "native"


def known_divergences_for_endpoint(endpoint: ProviderEndpoint, model_id: str) -> list[dict[str, Any]]:
    """Return observed behavior differences from the nominal wire format."""
    wire_format = wire_format_for_protocol(endpoint.protocol)
    divergences: list[dict[str, Any]] = []

    if wire_format == "openai_compatible":
        affects = ["tool_use", "error_mapping"]
        if endpoint.provider_id in {"moonshot", "dashscope", "glm"}:
            affects.append("vision_input_format")
        if endpoint.chat_dialect == "deepseek":
            affects.extend(["thinking", "usage_details"])
        divergences.append(
            {
                "id": "openai_wire_format_not_behavioral_equivalence",
                "affects": _unique(affects),
                "evidence": _openai_divergence_evidence(endpoint),
            }
        )
    elif wire_format == "anthropic_compatible":
        divergences.append(
            {
                "id": "anthropic_wire_format_not_behavioral_equivalence",
                "affects": _unique(["tool_use", "streaming", "error_mapping"]),
                "evidence": _anthropic_divergence_evidence(endpoint),
            }
        )

    if endpoint.protocol == "gemini-direct-rest":
        divergences.append(
            {
                "id": "gemini_native_generate_content_wire_format",
                "affects": ["request.contents", "tools", "streaming", "usage", "error_mapping"],
                "evidence": (
                    "Gemini direct REST uses generateContent/streamGenerateContent with "
                    "contents, generationConfig, tools, and usageMetadata rather than an "
                    "OpenAI- or Anthropic-compatible chat envelope."
                ),
            }
        )
        divergences.append(
            {
                "id": "gemini_thought_signature_required_for_tool_history",
                "affects": [
                    "tool_use",
                    "message_history",
                    "response.tool_calls.provider_metadata",
                ],
                "evidence": (
                    "Gemini 3 function-call parts can include thoughtSignature values "
                    "that must be replayed with assistant tool-call history before "
                    "sending functionResponse tool results."
                ),
            }
        )

    if endpoint.provider_id == "openai-codex":
        divergences.append(
            {
                "id": "chatgpt_codex_backend_not_platform_api",
                "affects": ["auth", "endpoint_url", "model_catalog", "streaming"],
                "evidence": (
                    "Codex ChatGPT OAuth uses chatgpt.com/backend-api/codex/responses "
                    "with a ChatGPT account id header and mandatory streaming; the same "
                    "token is not a normal OpenAI Platform API key for /v1/models or "
                    "/v1/chat/completions."
                ),
            }
        )
        divergences.append(
            {
                "id": "codex_responses_rejects_explicit_output_token_caps",
                "affects": ["generation.max_tokens", "generation.max_output_tokens"],
                "evidence": (
                    "Live ChatGPT-backed Codex Responses probes returned unsupported "
                    "parameter errors for explicit max output token fields, so llmkit "
                    "rejects explicit caller token caps rather than silently removing them."
                ),
            }
        )

    if endpoint.chat_dialect == "deepseek":
        divergences.append(
            {
                "id": "automatic_prefix_caching_affects_usage_and_cost",
                "affects": [
                    "usage.cached_input_tokens",
                    "usage.cost_breakdown",
                    "pricing",
                ],
                "handled_by": "registry_flag",
                "evidence": (
                    "DeepSeek reports automatic prefix-cache hit/miss usage fields and "
                    "llmkit maps them into cached input token and cost facts."
                ),
            }
        )

    thinking_model = endpoint.model_by_id(model_id)
    if thinking_model is not None and thinking_model.thinking_dialect == "moonshot_kimi":
        divergences.append(
            {
                "id": f"moonshot_kimi_fixed_temperature_for_{model_id}",
                "affects": ["generation.temperature", "generation.thinking"],
                "handled_by": "registry_flag",
                "evidence": (
                    "Kimi K2.5/K2.6 thinking mode requires provider-fixed sampling "
                    "parameters; explicit caller values are preserved, so the provider "
                    "can reject unsupported values rather than receive rewritten ones."
                ),
            }
        )
        divergences.append(
            {
                "id": f"moonshot_reasoning_tokens_share_max_tokens_for_{model_id}",
                "affects": ["generation.max_tokens", "response.reasoning", "response.content"],
                "handled_by": "registry_flag",
                "evidence": (
                    "Moonshot reasoning_content is counted inside max_tokens, so short "
                    "caps can produce reasoning without visible content. llmkit records "
                    "the shared budget behavior. A recommended thinking budget is "
                    "guidance, not an enforced output floor."
                ),
            }
        )

    if endpoint.provider_id == "minimax" and model_id.startswith("MiniMax-M2"):
        divergences.append(
            {
                "id": f"direct_image_input_false_for_{model_id}",
                "affects": ["capabilities.direct.image_input"],
                "public_capability_effect": {"image_input": False},
                "evidence": (
                    f"Configured {model_id} endpoint does not directly accept image input."
                ),
            }
        )
        divergences.append(
            {
                "id": "provider_internal_vlm_not_gateway_surface",
                "affects": [
                    "capabilities.direct.image_input",
                    "gateway_tool_registry",
                    "client_selectable_capabilities",
                ],
                "public_capability_effect": {
                    "image_input": False,
                    "gateway_tool": False,
                    "client_selectable": False,
                },
                "evidence": (
                    "Any provider-internal VLM/helper behavior is not a gateway-executed "
                    "tool and is not exposed as a client-selectable capability."
                ),
            }
        )
        divergences.append(
            {
                "id": "minimax_unknown_model_may_not_error",
                "affects": ["error_mapping", "endpoint.model_id"],
                "evidence": (
                    "Live MiniMax Anthropic-compatible test accepted a nonexistent "
                    "model id and returned a normal completion instead of a model "
                    "not found error; callers should validate against the endpoint catalog."
                ),
            }
        )
        divergences.append(
            {
                "id": "minimax_interleaved_thinking_requires_history_preservation",
                "affects": ["response.reasoning", "message_history", "tool_use"],
                "evidence": (
                    "MiniMax M2 tool-use documentation requires preserving thinking "
                    "blocks or inline think tags in assistant history across tool turns."
                ),
            }
        )

    if endpoint.strips_reasoning_content_in_history:
        divergences.append(
            {
                "id": "groq_rejects_reasoning_content_in_assistant_tool_history",
                "affects": ["message_history", "response.reasoning", "tool_use"],
                "handled_by": "registry_flag",
                "evidence": (
                    "Live Groq tool-loop verification rejected assistant history "
                    "messages containing reasoning_content, so llmkit strips that "
                    "field for Groq follow-up tool turns."
                ),
            }
        )

    return divergences


def _dialect_provider_key(endpoint: ProviderEndpoint) -> str:
    if endpoint.id.startswith("zai-"):
        return "zai"
    if endpoint.id.startswith("glm-"):
        return "glm"
    return endpoint.provider_id.replace("-", "_")


def _metadata_string(model: EndpointModel | None, key: str) -> str | None:
    if model is None:
        return None
    value = model.metadata.get(key)
    return value if isinstance(value, str) and value else None


def _openai_divergence_evidence(endpoint: ProviderEndpoint) -> str:
    if endpoint.provider_id == "deepseek":
        return "DeepSeek OpenAI-compatible transport maps thinking, tools, and cache usage fields."
    if endpoint.provider_id == "moonshot":
        return "Moonshot OpenAI-compatible surface has model-specific behavior."
    if endpoint.provider_id == "dashscope":
        return (
            "DashScope OpenAI-compatible endpoint has provider-specific model "
            "and error semantics."
        )
    if endpoint.provider_id == "openai-codex":
        return (
            "OpenAI via Codex uses the ChatGPT-backed Codex Responses surface "
            "with Codex CLI OAuth credential and quota semantics."
        )
    return f"{endpoint.display_name} is not behaviorally identical to OpenAI."


def _anthropic_divergence_evidence(endpoint: ProviderEndpoint) -> str:
    if endpoint.provider_id == "minimax":
        return "MiniMax Anthropic-compatible endpoint is not behaviorally identical to Anthropic."
    return f"{endpoint.display_name} has provider-specific Anthropic-compatible behavior."


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))
