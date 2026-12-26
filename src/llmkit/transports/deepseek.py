# SPDX-License-Identifier: AGPL-3.0-or-later
"""DeepSeek-specific transport helpers (model resolution, thinking/FIM payload shaping, prefix-cache usage/cost). The DeepSeek request path is still dispatched from OpenAICompatTransport (see openai_compat.py); promoting that dispatch is a later wave."""

from __future__ import annotations

from llmkit.errors import RequestValidationError

import json
import os
import random
import re
from contextlib import suppress
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from llmkit.codex_auth import load_codex_model_cache
from llmkit.types import (
    CompletionRequest,
    CompletionStreamEvent,
    EndpointModel,
    NormalizedResponse,
    PricingMetadata,
    ProviderEndpoint,
)
from llmkit._provider_base import (
    AuthenticationError,
    LLMProvider,
    ModelNotFoundError,
    ProviderError,
    RateLimitError,
)

from llmkit.transports.shared import *  # noqa: F401,F403

__all__ = [
    'DEEPSEEK_V4_MODELS',
    'DEEPSEEK_LEGACY_ALIASES',
    'DEEPSEEK_THINKING_EFFORT_MAP',
    'DEEPSEEK_CONTROL_KEYS',
    '_deepseek_resolve_model',
    '_deepseek_thinking_enabled',
    '_deepseek_reasoning_effort',
    '_deepseek_fim_payload',
    '_deepseek_beta_base_url',
    '_deepseek_tools',
    '_validate_deepseek_stop_sequences',
    '_deepseek_usage_details',
    '_deepseek_cost_breakdown',
]

DEEPSEEK_V4_MODELS = {"deepseek-flash", "deepseek-v4-flash", "deepseek-v4-flash-vision-exp", "deepseek-v4-pro"}
DEEPSEEK_LEGACY_ALIASES = {
    "deepseek-chat": ("deepseek-v4-flash", False),
    "deepseek-reasoner": ("deepseek-v4-flash", True),
}
DEEPSEEK_THINKING_EFFORT_MAP = {
    "low": "high",
    "medium": "high",
    "high": "high",
    "max": "max",
    "xhigh": "max",
}
DEEPSEEK_CONTROL_KEYS = {
    "fim",
    "fim_prompt",
    "fim_suffix",
    "thinking",
    "thinking_enabled",
    "thinking_mode",
    "reasoning_effort",
    "strict_tools",
    "prefix_completion",
    "prefix",
    "model_selection",
    "deepseek_model_endpoint",
}


def _deepseek_resolve_model(model: str) -> tuple[str, bool, list[str]]:
    alias = DEEPSEEK_LEGACY_ALIASES.get(model)
    if alias is None:
        return model, model in DEEPSEEK_V4_MODELS, []
    resolved_model, thinking_enabled = alias
    mode = "thinking" if thinking_enabled else "non-thinking"
    return (
        resolved_model,
        thinking_enabled,
        [
            (
                f"{model} is a DeepSeek compatibility alias for {resolved_model} "
                f"({mode}) and is scheduled for deprecation on 2026-07-24."
            )
        ],
    )


def _deepseek_thinking_enabled(extra_body: dict[str, Any], default: bool) -> bool:
    if isinstance(extra_body.get("thinking"), dict):
        value = str((extra_body.get("thinking") or {}).get("type") or "").lower()
        if value == "enabled":
            return True
        if value == "disabled":
            return False
    if isinstance(extra_body.get("thinking_mode"), str):
        value = str(extra_body["thinking_mode"]).lower()
        if value in {"enabled", "thinking", "on", "true"}:
            return True
        if value in {"disabled", "non_thinking", "off", "false"}:
            return False
    if extra_body.get("thinking_enabled") is not None:
        return bool(extra_body["thinking_enabled"])
    return default


def _deepseek_reasoning_effort(value: Any) -> str:
    return DEEPSEEK_THINKING_EFFORT_MAP.get(str(value or "high").lower(), "high")


def _deepseek_fim_payload(extra_body: dict[str, Any]) -> dict[str, Any] | None:
    fim = extra_body.get("fim")
    if isinstance(fim, dict):
        return dict(fim)
    if extra_body.get("fim_prompt") is not None:
        payload = {"prompt": extra_body.get("fim_prompt")}
        if extra_body.get("fim_suffix") is not None:
            payload["suffix"] = extra_body.get("fim_suffix")
        return payload
    return None


def _deepseek_beta_base_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/beta"):
        return base
    return f"{base}/beta"


def _deepseek_tools(tools: tuple[dict[str, Any], ...], *, strict: bool) -> list[dict[str, Any]]:
    # DeepSeek speaks the OpenAI ``function`` tool dialect. Post-parse the input
    # is canonical (``{"name", "description", "input_schema"}``); map that to the
    # OpenAI shape here. Already-OpenAI-shaped descriptors fall through to the
    # historical deep-copy passthrough so callers reaching this formatter
    # directly (and the live fixtures that pin the wire body) are unchanged.
    normalized: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, dict) and isinstance(tool.get("input_schema"), dict) and isinstance(
            tool.get("name"), str
        ):
            function: dict[str, Any] = {
                "name": tool["name"],
                "description": str(tool.get("description") or ""),
                "parameters": tool["input_schema"],
            }
            if strict:
                function["strict"] = True
            normalized.append({"type": "function", "function": function})
            continue
        item = json.loads(json.dumps(tool))
        if strict and isinstance(item.get("function"), dict):
            item["function"]["strict"] = True
        normalized.append(item)
    return normalized


def _validate_deepseek_stop_sequences(stop: Any) -> None:
    if isinstance(stop, list) and len(stop) > 16:
        raise RequestValidationError("DeepSeek supports at most 16 stop sequences.")


def _deepseek_usage_details(usage: Any) -> dict[str, Any]:
    if not isinstance(usage, dict):
        return {}
    completion_details = usage.get("completion_tokens_details")
    if not isinstance(completion_details, dict):
        completion_details = {}
    prompt_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    completion_tokens = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
    cache_hit = (
        _int_or_none(usage.get("prompt_cache_hit_tokens"))
        if "prompt_cache_hit_tokens" in usage
        else None
    )
    cache_miss = (
        _int_or_none(usage.get("prompt_cache_miss_tokens"))
        if "prompt_cache_miss_tokens" in usage
        else None
    )
    if cache_miss is None and cache_hit is not None:
        cache_miss = max(0, prompt_tokens - cache_hit)
    reasoning_tokens = int(completion_details.get("reasoning_tokens", 0) or 0)
    answer_tokens = max(0, completion_tokens - reasoning_tokens)
    details: dict[str, Any] = {
        "total_input_tokens": prompt_tokens,
        "reasoning_tokens": reasoning_tokens,
        "answer_tokens": answer_tokens,
    }
    cache_total = 0
    if cache_hit is not None:
        details["prompt_cache_hit_tokens"] = cache_hit
        details["cached_input_tokens"] = cache_hit
        cache_total += cache_hit
    if cache_miss is not None:
        details["prompt_cache_miss_tokens"] = cache_miss
        details["cache_miss_tokens"] = cache_miss
        details["uncached_input_tokens"] = cache_miss
        cache_total += cache_miss
    cache_hit_count = cache_hit if cache_hit is not None else 0
    details["cache_hit_ratio"] = (
        round(cache_hit_count / cache_total, 6) if cache_total else None
    )
    return details


def _deepseek_cost_breakdown(
    endpoint: ProviderEndpoint,
    model_id: str,
    usage: Any,
) -> dict[str, Any]:
    if not isinstance(usage, dict):
        return {}
    model = endpoint.model_by_id(model_id)
    if model is None and model_id in DEEPSEEK_LEGACY_ALIASES:
        model = endpoint.model_by_id(DEEPSEEK_LEGACY_ALIASES[model_id][0])
    if model is None:
        return {}
    pricing = model.pricing
    if pricing.input is None or pricing.output is None:
        return {}
    details = _deepseek_usage_details(usage)
    prompt_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    output_tokens = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
    cache_hit = _int_or_none(details.get("prompt_cache_hit_tokens"))
    if cache_hit is None:
        cache_hit = 0
    cache_miss = _int_or_none(details.get("prompt_cache_miss_tokens"))
    if cache_miss is None:
        cache_miss = max(0, prompt_tokens - cache_hit)
    cached_price = pricing.cached_input if pricing.cached_input is not None else pricing.input
    input_cache_hit_cost = cache_hit * cached_price / 1_000_000
    input_cache_miss_cost = cache_miss * pricing.input / 1_000_000
    output_cost = output_tokens * pricing.output / 1_000_000
    total = input_cache_hit_cost + input_cache_miss_cost + output_cost
    return {
        "currency": pricing.currency,
        "unit": pricing.unit,
        "input_cache_hit_tokens": cache_hit,
        "input_cache_miss_tokens": cache_miss,
        "output_tokens": output_tokens,
        "input_cache_hit_cost_usd": round(input_cache_hit_cost, 12),
        "input_cache_miss_cost_usd": round(input_cache_miss_cost, 12),
        "output_cost_usd": round(output_cost, 12),
        "total_cost_usd": round(total, 12),
    }
