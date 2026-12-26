# SPDX-License-Identifier: AGPL-3.0-or-later
"""Translate explicit settings for reviewed models at the native wire boundary."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..errors import RequestValidationError
from ..types import CompletionRequest, ProviderEndpoint


def _merge_option(extra: dict[str, Any], group: str, key: str, value: str) -> None:
    native = extra.get(group, {})
    if not isinstance(native, dict) or native.get(key, value) != value:
        raise RequestValidationError(f"Conflicting {group}.{key} and reasoning_effort")
    extra[group] = {**native, key: value}


def _choice(choice: Any, protocol: str) -> Any:
    """Convert neutral named selections without changing native options."""
    if isinstance(choice, dict):
        function = choice.get("function")
        if choice.get("type") == "function" and isinstance(function, dict):
            choice = function.get("name")
        else:
            return choice
    if choice is None or choice in ("auto", "none", "required", "any"):
        return "required" if choice == "any" else choice
    if protocol == "openai-chat":
        return {"type": "function", "function": {"name": choice}}
    if protocol in ("codex-responses", "xai-responses"):
        return {"type": "function", "name": choice}
    return choice


def prepare_options(endpoint: ProviderEndpoint, request: CompletionRequest) -> CompletionRequest:
    model = endpoint.model_by_id(request.model)
    if not model or not model.metadata.get("reviewed_options"):
        # A named tool selection belongs to the protocol, independent of
        # model-specific generation settings. Preserve native option objects.
        if request.tools and request.tool_choice is not None:
            return replace(request, tool_choice=_choice(request.tool_choice, endpoint.protocol))
        return request
    meta = model.metadata
    extra = dict(request.extra_body)
    for key in ("model", "messages", "stream", "tool_choice", "tools"):
        if key in extra:
            raise RequestValidationError(f"Use the canonical {key} field instead of extra_body.{key}")
    choice = _choice(request.tool_choice, endpoint.protocol)
    if meta.get("tool_choice_modes") == ["auto"] and choice not in (None, "auto", {"type": "auto"}):
        raise RequestValidationError("This MiniMax Messages model supports only automatic tool choice.")
    thinking = extra.get("thinking")
    if meta.get("thinking_required") and (
        thinking is False or extra.get("thinking_enabled") is False
        or extra.get("enable_thinking") is False
        or (isinstance(thinking, dict) and thinking.get("type") == "disabled")
    ):
        raise RequestValidationError("Thinking cannot be disabled on this model.")
    effort = extra.get("reasoning_effort")
    if effort is not None and effort not in meta.get("reasoning_efforts", []):
        raise RequestValidationError(f"Unsupported reasoning effort for {model.id}")
    if endpoint.provider_id == "minimax":
        if request.temperature not in (None, 1) or extra.get("top_p") not in (None, 0.95):
            raise RequestValidationError("MiniMax fixes temperature at 1 and top_p at 0.95.")
        if effort is not None and endpoint.protocol == "anthropic-messages":
            _merge_option(extra, "output_config", "effort", extra.pop("reasoning_effort"))
    if endpoint.provider_id == "gemini":
        # Normalize native forms before enforcing caps. A later payload overlay
        # must not silently overwrite validated caller settings.
        config = extra.pop("generationConfig", {})
        if not isinstance(config, dict):
            raise RequestValidationError("generationConfig must be an object.")
        config = dict(config)
        for key in ("thinking_config", "thinkingConfig"):
            if key in extra:
                if "thinkingConfig" in config and extra[key] != config["thinkingConfig"]:
                    raise RequestValidationError("Conflicting Gemini thinking controls")
                config["thinkingConfig"] = extra.pop(key)
        if effort is not None:
            _merge_option(config, "thinkingConfig", "thinkingLevel", extra.pop("reasoning_effort").upper())
        if "maxOutputTokens" in config:
            limit = config.pop("maxOutputTokens")
            if request.max_tokens is not None and limit != request.max_tokens:
                raise RequestValidationError("Conflicting Gemini output limits")
            request = replace(request, max_tokens=limit)
        if config:
            extra["generationConfig"] = config
    if endpoint.provider_id in ("openai-codex", "xai-oauth") and effort is not None:
        _merge_option(extra, "reasoning", "effort", effort)
    return replace(request, extra_body=extra, tool_choice=choice)
