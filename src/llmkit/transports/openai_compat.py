# SPDX-License-Identifier: AGPL-3.0-or-later
"""OpenAI-compatible chat transport (also hosts the Moonshot thinking helpers and the in-class DeepSeek dispatch, which is preserved verbatim)."""

from __future__ import annotations

from ..tool_contract import verify_wire_tools

from .model_options import prepare_options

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
from llmkit.errors import RequestValidationError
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
from llmkit.transports.deepseek import *  # noqa: F401,F403
from llmkit import transports as _rt

__all__ = [
    "OpenAICompatTransport",
    "_moonshot_payload_adjustments",
    "_moonshot_thinking_state",
    "fetch_public_openrouter_models",
    "_openai_usage_details",
    "_openai_cost_breakdown",
    "_stream_openai_chat_completion",
    "_usage_event_data",
    "_openai_tool_delta_events",
    "_extract_openai_message_text",
    "_extract_openai_image_media",
    "_openai_image_media_block",
    "_extract_reasoning_details",
    "_normalize_openai_tool_call",
    "_openai_tools",
]


def _openai_tools(tools: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    """Map canonical tool descriptors to the OpenAI ``function`` wire shape.

    ``CompletionRequest.tools`` is canonical after the parse boundary
    (``{"name", "description", "input_schema"}``); this maps that to the OpenAI
    ``{"type": "function", "function": {"name", "description", "parameters"}}``
    dialect. Already-OpenAI-shaped (or otherwise unrecognized) descriptors are
    passed through unchanged as a defensive fallback, preserving the historical
    behaviour for callers that reach a transport formatter directly.
    """

    formatted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if isinstance(tool.get("input_schema"), dict) and isinstance(tool.get("name"), str):
            function: dict[str, Any] = {
                "name": tool["name"],
                "description": str(tool.get("description") or ""),
                "parameters": tool["input_schema"],
            }
            if tool.get("strict") is not None:
                function["strict"] = bool(tool["strict"])
            formatted.append({"type": "function", "function": function})
            continue
        formatted.append(tool)
    return formatted


def _apply_request_qos(
    endpoint: ProviderEndpoint,
    request: CompletionRequest,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Apply trusted endpoint-local QoS after arbitrary provider passthrough.

    QoS is opt-in through endpoint metadata. The transport overwrites any
    caller-supplied priority so untrusted requests cannot promote themselves.
    Unknown clients enter the disposable experiment lane by default.
    """

    config = endpoint.metadata.get("request_qos")
    if not isinstance(config, dict):
        return payload
    priorities = config.get("priorities")
    if not isinstance(priorities, dict):
        return payload

    interactive_clients = {
        str(value) for value in config.get("interactive_clients", ()) if value
    }
    background_clients = {
        str(value) for value in config.get("background_clients", ()) if value
    }
    client_id = str(request.client_id or "unknown")
    if client_id in interactive_clients:
        workload_class = "interactive"
    elif client_id in background_clients:
        workload_class = "background"
    else:
        workload_class = "experiment"

    priority = priorities.get(workload_class)
    if isinstance(priority, int) and not isinstance(priority, bool):
        payload["priority"] = priority

    if workload_class == "experiment" and config.get("disable_experiment_offload", True):
        transfer = payload.get("kv_transfer_params")
        transfer = deepcopy(transfer) if isinstance(transfer, dict) else {}
        transfer["max_offload_tokens"] = 0
        payload["kv_transfer_params"] = transfer
    return payload


class OpenAICompatTransport:
    """Transport for OpenAI-compatible chat APIs."""

    def fetch_models(
        self,
        endpoint: ProviderEndpoint,
        *,
        api_key: str,
        static_models: tuple[EndpointModel, ...] = (),
        runtime_headers: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> tuple[EndpointModel, ...]:
        """Fetch provider-visible models and preserve registry metadata when possible."""
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        if runtime_headers:
            headers.update(runtime_headers)
        data = _rt._request_json(
            "GET",
            f"{endpoint.base_url.rstrip('/')}/models",
            headers=headers,
            body=None,
            timeout=timeout,
            provider=endpoint.provider_id,
        )
        items = data.get("data")
        if not isinstance(items, list):
            return ()
        live_ids = {
            str(item.get("id"))
            for item in items
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        }
        if static_models:
            return tuple(
                replace(
                    model,
                    metadata={
                        **model.metadata,
                        "provider_models_endpoint_observed": True,
                        "model_listing_policy": "validated_static_compatibility_overlay",
                    },
                )
                for model in static_models
                if model.id in live_ids
            )
        return tuple(
            EndpointModel(
                id=model_id,
                display_name=model_id,
                capabilities=("chat", "streaming"),
                metadata={"source": "provider_models_endpoint"},
            )
            for model_id in sorted(live_ids)
        )

    def deepseek_balance(
        self,
        endpoint: ProviderEndpoint,
        *,
        api_key: str,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> dict[str, Any]:
        """Fetch DeepSeek account balance through the provider health path."""
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        return _rt._request_json(
            "GET",
            f"{endpoint.base_url.rstrip('/')}/user/balance",
            headers=headers,
            body=None,
            timeout=timeout,
            provider=endpoint.provider_id,
        )

    def complete(
        self,
        endpoint: ProviderEndpoint,
        request: CompletionRequest,
        *,
        api_key: str,
        runtime_headers: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> NormalizedResponse:
        request = prepare_options(endpoint, request)
        if endpoint.chat_dialect == "deepseek":
            return self._complete_deepseek(
                endpoint,
                request,
                api_key=api_key,
                runtime_headers=runtime_headers,
                timeout=timeout,
            )

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if runtime_headers:
            headers.update(runtime_headers)

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": self._format_messages(endpoint, request.messages),
            "stream": False,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if request.tools:
            payload["tools"] = _openai_tools(request.tools)
        if request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice
        if request.extra_body:
            payload.update(request.extra_body)
        payload = _apply_request_qos(endpoint, request, payload)
        payload, token_policy_metadata = _apply_output_token_payload_policy(
            endpoint,
            request,
            payload,
            required=False,
        )
        if endpoint.provider_id == "minimax" and request.model in ("MiniMax-M4", "MiniMax-M3.1-Flash") and "max_tokens" in payload:
            payload["max_completion_tokens"] = payload.pop("max_tokens")
        payload, transport_warnings, transport_mode = _moonshot_payload_adjustments(
            endpoint,
            request,
            payload,
        )

        url = f"{endpoint.base_url.rstrip('/')}/chat/completions"
        verify_wire_tools(endpoint, request, payload)
        _rt._log_provider_request(
            provider=endpoint.provider_id,
            model=request.model,
            transport_type=endpoint.protocol,
            api_surface="openai_chat_completions",
            url=url,
            auth_present=bool(api_key),
            messages=payload["messages"],
            body=payload,
        )

        data = _rt._request_json(
            "POST",
            url,
            headers=headers,
            body=payload,
            timeout=timeout,
            provider=endpoint.provider_id,
        )
        response = self._parse_response(data, request.model, endpoint=endpoint)
        return _with_transport_decision_metadata(
            response,
            warnings=transport_warnings,
            mode=transport_mode,
            metadata=token_policy_metadata,
        )

    def stream_complete(
        self,
        endpoint: ProviderEndpoint,
        request: CompletionRequest,
        *,
        api_key: str,
        runtime_headers: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> Any:
        """Stream an OpenAI-compatible chat completion as normalized events."""
        request = prepare_options(endpoint, request)
        if endpoint.chat_dialect == "deepseek":
            response = yield from self._stream_deepseek(
                endpoint,
                request,
                api_key=api_key,
                runtime_headers=runtime_headers,
                timeout=timeout,
            )
            return response

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if runtime_headers:
            headers.update(runtime_headers)

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": self._format_messages(endpoint, request.messages),
            "stream": True,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if request.tools:
            payload["tools"] = _openai_tools(request.tools)
        if request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice
        if request.extra_body:
            payload.update(request.extra_body)
        payload = _apply_request_qos(endpoint, request, payload)
        stream_options = payload.get("stream_options")
        if isinstance(stream_options, dict):
            stream_options.setdefault("include_usage", True)
        else:
            payload["stream_options"] = {"include_usage": True}
        payload, token_policy_metadata = _apply_output_token_payload_policy(
            endpoint,
            request,
            payload,
            required=False,
        )
        if endpoint.provider_id == "minimax" and request.model in ("MiniMax-M4", "MiniMax-M3.1-Flash") and "max_tokens" in payload:
            payload["max_completion_tokens"] = payload.pop("max_tokens")
        payload, transport_warnings, transport_mode = _moonshot_payload_adjustments(
            endpoint,
            request,
            payload,
        )

        url = f"{endpoint.base_url.rstrip('/')}/chat/completions"
        verify_wire_tools(endpoint, request, payload)
        _rt._log_provider_request(
            provider=endpoint.provider_id,
            model=request.model,
            transport_type=endpoint.protocol,
            api_surface="openai_chat_completions_stream",
            url=url,
            auth_present=bool(api_key),
            messages=payload["messages"],
            body=payload,
        )
        response = yield from _stream_openai_chat_completion(
            "POST",
            url,
            headers=headers,
            body=payload,
            timeout=timeout,
            provider=endpoint.provider_id,
            fallback_model=request.model,
            endpoint=endpoint,
        )
        return _with_transport_decision_metadata(
            response,
            warnings=transport_warnings,
            mode=transport_mode,
            metadata=token_policy_metadata,
        )

    def _stream_deepseek(
        self,
        endpoint: ProviderEndpoint,
        request: CompletionRequest,
        *,
        api_key: str,
        runtime_headers: dict[str, str] | None,
        timeout: float,
    ) -> Any:
        extra_body = dict(request.extra_body or {})
        if _deepseek_fim_payload(extra_body) is not None:
            response = self._complete_deepseek(
                endpoint,
                replace(request, stream=False),
                api_key=api_key,
                runtime_headers=runtime_headers,
                timeout=timeout,
            )
            if response.output_text:
                yield CompletionStreamEvent(
                    event="content.delta",
                    data={
                        "delta": response.output_text,
                        "accumulated_length": len(response.output_text),
                        "simulated": True,
                    },
                )
            return response

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if runtime_headers:
            headers.update(runtime_headers)

        model, default_thinking, warnings = _deepseek_resolve_model(request.model)
        request, token_policy_metadata = _apply_output_token_request_policy(
            endpoint,
            request,
            model_id=model,
            required=False,
        )
        thinking_enabled = _deepseek_thinking_enabled(extra_body, default_thinking)
        reasoning_effort = _deepseek_reasoning_effort(extra_body.get("reasoning_effort"))
        strict_tools = bool(extra_body.get("strict_tools"))
        prefix_completion = bool(extra_body.get("prefix_completion") or extra_body.get("prefix"))
        use_beta_url = strict_tools or prefix_completion
        payload, mode = self._build_deepseek_chat_payload(
            request=request,
            model=model,
            thinking_enabled=thinking_enabled,
            reasoning_effort=reasoning_effort,
            strict_tools=strict_tools,
            prefix_completion=prefix_completion,
            extra_body=extra_body,
        )
        payload["stream"] = True
        base_url = (
            _deepseek_beta_base_url(endpoint.base_url)
            if use_beta_url
            else endpoint.base_url.rstrip("/")
        )
        url = f"{base_url}/chat/completions"
        verify_wire_tools(endpoint, request, payload)
        _rt._log_provider_request(
            provider=endpoint.provider_id,
            model=model,
            transport_type=endpoint.protocol,
            api_surface="deepseek_chat_completions_stream",
            url=url,
            auth_present=bool(api_key),
            messages=payload["messages"],
            body=payload,
        )
        response = yield from _stream_openai_chat_completion(
            "POST",
            url,
            headers=headers,
            body=payload,
            timeout=timeout,
            provider=endpoint.provider_id,
            fallback_model=model,
            endpoint=endpoint,
        )
        raw_response = dict(response.raw_response)
        llmkit_metadata = raw_response.get("_llmkit")
        if not isinstance(llmkit_metadata, dict):
            llmkit_metadata = {}
        llmkit_metadata.update(
            {
                "mode": mode,
                "warnings": list(warnings),
                "usage_details": response.usage_details,
                "cost_breakdown": response.cost_breakdown,
            }
        )
        _merge_llmkit_metadata(llmkit_metadata, token_policy_metadata)
        raw_response["_llmkit"] = llmkit_metadata
        return replace(
            response,
            raw_response=raw_response,
            mode=mode,
            warnings=(
                *response.warnings,
                *tuple(warnings),
                *_metadata_warnings(token_policy_metadata),
            ),
        )

    def _complete_deepseek(
        self,
        endpoint: ProviderEndpoint,
        request: CompletionRequest,
        *,
        api_key: str,
        runtime_headers: dict[str, str] | None,
        timeout: float,
    ) -> NormalizedResponse:
        extra_body = dict(request.extra_body or {})
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if runtime_headers:
            headers.update(runtime_headers)

        model, default_thinking, warnings = _deepseek_resolve_model(request.model)
        fim_payload = _deepseek_fim_payload(extra_body)
        policy_endpoint = endpoint
        if fim_payload is not None:
            # FIM is a different API surface with a 4096 native output ceiling,
            # not the chat model's larger limit. Resolve it before defaults.
            policy_endpoint = replace(endpoint, models=tuple(
                replace(row, max_output_tokens=4096) if row.id == model else row
                for row in endpoint.models
            ))
        request, token_policy_metadata = _apply_output_token_request_policy(
            policy_endpoint,
            request,
            model_id=model,
            required=False,
        )
        if fim_payload is not None:
            payload, mode = self._build_deepseek_fim_payload(
                request=request,
                model=model,
                fim_payload=fim_payload,
                extra_body=extra_body,
            )
            url = f"{_deepseek_beta_base_url(endpoint.base_url)}/completions"
            verify_wire_tools(endpoint, request, payload)
            _rt._log_provider_request(
                provider=endpoint.provider_id,
                model=model,
                transport_type=endpoint.protocol,
                api_surface="deepseek_beta_fim_completions",
                url=url,
                auth_present=bool(api_key),
                messages=[{"role": "user", "content": payload.get("prompt", "")}],
                body=payload,
            )
            data = _rt._request_json(
                "POST",
                url,
                headers=headers,
                body=payload,
                timeout=timeout,
                provider=endpoint.provider_id,
            )
            return self._parse_deepseek_fim_response(
                data,
                fallback_model=model,
                mode=mode,
                warnings=tuple(warnings),
                endpoint=endpoint,
                metadata=token_policy_metadata,
            )

        thinking_enabled = _deepseek_thinking_enabled(extra_body, default_thinking)
        reasoning_effort = _deepseek_reasoning_effort(extra_body.get("reasoning_effort"))
        strict_tools = bool(extra_body.get("strict_tools"))
        prefix_completion = bool(extra_body.get("prefix_completion") or extra_body.get("prefix"))
        use_beta_url = strict_tools or prefix_completion
        payload, mode = self._build_deepseek_chat_payload(
            request=request,
            model=model,
            thinking_enabled=thinking_enabled,
            reasoning_effort=reasoning_effort,
            strict_tools=strict_tools,
            prefix_completion=prefix_completion,
            extra_body=extra_body,
        )
        base_url = (
            _deepseek_beta_base_url(endpoint.base_url)
            if use_beta_url
            else endpoint.base_url.rstrip("/")
        )
        url = f"{base_url}/chat/completions"
        verify_wire_tools(endpoint, request, payload)
        _rt._log_provider_request(
            provider=endpoint.provider_id,
            model=model,
            transport_type=endpoint.protocol,
            api_surface="deepseek_chat_completions",
            url=url,
            auth_present=bool(api_key),
            messages=payload["messages"],
            body=payload,
        )
        data = _rt._request_json(
            "POST",
            url,
            headers=headers,
            body=payload,
            timeout=timeout,
            provider=endpoint.provider_id,
        )
        return self._parse_deepseek_chat_response(
            data,
            fallback_model=model,
            mode=mode,
            warnings=tuple(warnings),
            endpoint=endpoint,
            metadata=token_policy_metadata,
        )

    def _build_deepseek_chat_payload(
        self,
        *,
        request: CompletionRequest,
        model: str,
        thinking_enabled: bool,
        reasoning_effort: str,
        strict_tools: bool,
        prefix_completion: bool,
        extra_body: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        if request.json_mode and request.tools:
            raise RequestValidationError("DeepSeek JSON mode is incompatible with tool calls.")
        if len(request.tools) > 128:
            raise RequestValidationError("DeepSeek supports at most 128 tools per request.")
        _validate_deepseek_stop_sequences(extra_body.get("stop"))
        if thinking_enabled and (
            extra_body.get("logprobs") is not None or extra_body.get("top_logprobs") is not None
        ):
            raise RequestValidationError("DeepSeek logprobs/top_logprobs are incompatible with thinking mode.")

        messages = [
            self._format_deepseek_message(msg, thinking_enabled=thinking_enabled)
            for msg in request.messages
        ]
        if prefix_completion:
            if not messages or messages[-1].get("role") != "assistant":
                raise RequestValidationError(
                    "DeepSeek prefix completion requires the last message to be assistant."
                )
            messages[-1]["prefix"] = True

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "thinking": {"type": "enabled" if thinking_enabled else "disabled"},
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if thinking_enabled:
            payload["reasoning_effort"] = reasoning_effort
        else:
            if request.temperature is not None:
                payload["temperature"] = request.temperature
            for key in ("top_p", "frequency_penalty", "presence_penalty"):
                if extra_body.get(key) is not None:
                    payload[key] = extra_body[key]

        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if request.tools:
            payload["tools"] = _deepseek_tools(request.tools, strict=strict_tools)
            payload["tool_choice"] = (
                request.tool_choice if request.tool_choice is not None else "auto"
            )
        elif request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice

        for key, value in extra_body.items():
            if key in DEEPSEEK_CONTROL_KEYS:
                continue
            if thinking_enabled and key in {
                "temperature",
                "top_p",
                "frequency_penalty",
                "presence_penalty",
            }:
                continue
            if key in payload:
                continue
            payload[key] = value

        if prefix_completion:
            mode = "prefix"
        elif thinking_enabled:
            mode = f"thinking_{reasoning_effort}"
        else:
            mode = "non_thinking"
        return payload, mode

    def _build_deepseek_fim_payload(
        self,
        *,
        request: CompletionRequest,
        model: str,
        fim_payload: dict[str, Any],
        extra_body: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        if request.tools:
            raise RequestValidationError("DeepSeek FIM completion is incompatible with tool calls.")
        if request.json_mode:
            raise RequestValidationError("DeepSeek FIM completion is incompatible with JSON mode.")
        _validate_deepseek_stop_sequences(extra_body.get("stop"))
        prompt = fim_payload.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise RequestValidationError("DeepSeek FIM requires a non-empty prompt.")

        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
        }
        if request.max_tokens is not None:
            # Shared native-limit validation rejects unsupported values. Never
            # shrink an explicit FIM request before that validation can see it.
            payload["max_tokens"] = request.max_tokens
        suffix = fim_payload.get("suffix")
        if isinstance(suffix, str):
            payload["suffix"] = suffix
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        for key in (
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "logprobs",
            "echo",
        ):
            if extra_body.get(key) is not None:
                payload[key] = extra_body[key]
        return payload, "fim"

    def _format_deepseek_message(self, message: Any, *, thinking_enabled: bool) -> dict[str, Any]:
        formatted = self._format_message(message)
        if thinking_enabled and formatted.get("role") == "assistant":
            reasoning = formatted.get("reasoning_content")
            formatted["reasoning_content"] = reasoning if isinstance(reasoning, str) else ""
        return formatted

    def _parse_deepseek_chat_response(
        self,
        data: dict[str, Any],
        *,
        fallback_model: str,
        mode: str,
        warnings: tuple[str, ...],
        endpoint: ProviderEndpoint,
        metadata: dict[str, Any] | None = None,
    ) -> NormalizedResponse:
        response = self._parse_response(data, fallback_model)
        usage_details = _deepseek_usage_details(data.get("usage"))
        cost_breakdown = _deepseek_cost_breakdown(
            endpoint,
            response.model or fallback_model,
            data.get("usage"),
        )
        raw_response = dict(response.raw_response)
        raw_response["_llmkit"] = {
            "mode": mode,
            "usage_details": usage_details,
            "cost_breakdown": cost_breakdown,
            "warnings": list(warnings),
        }
        _merge_llmkit_metadata(raw_response["_llmkit"], metadata)
        return NormalizedResponse(
            request_id=response.request_id,
            model=response.model,
            finish_reason=response.finish_reason,
            output_text=response.output_text,
            content_blocks=response.content_blocks,
            tool_calls=response.tool_calls,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            raw_response=raw_response,
            usage_details=usage_details,
            cost_breakdown=cost_breakdown,
            system_fingerprint=(
                str(data["system_fingerprint"])
                if data.get("system_fingerprint") is not None
                else None
            ),
            mode=mode,
            warnings=(*warnings, *_metadata_warnings(metadata)),
            media=response.media,
        )

    def _parse_deepseek_fim_response(
        self,
        data: dict[str, Any],
        *,
        fallback_model: str,
        mode: str,
        warnings: tuple[str, ...],
        endpoint: ProviderEndpoint,
        metadata: dict[str, Any] | None = None,
    ) -> NormalizedResponse:
        choice: dict[str, Any] = {}
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
        text = str(choice.get("text") or "")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        usage_details = _deepseek_usage_details(usage)
        cost_breakdown = _deepseek_cost_breakdown(
            endpoint,
            str(data.get("model") or fallback_model),
            usage,
        )
        raw_response = dict(data)
        raw_response["_llmkit"] = {
            "mode": mode,
            "usage_details": usage_details,
            "cost_breakdown": cost_breakdown,
            "warnings": list(warnings),
        }
        _merge_llmkit_metadata(raw_response["_llmkit"], metadata)
        return NormalizedResponse(
            request_id=str(data["id"]) if data.get("id") is not None else None,
            model=str(data.get("model", fallback_model)),
            finish_reason=_normalize_finish_reason(choice.get("finish_reason") or "stop"),
            output_text=text,
            content_blocks=({"type": "text", "text": text},) if text else (),
            tool_calls=(),
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            raw_response=raw_response,
            usage_details=usage_details,
            cost_breakdown=cost_breakdown,
            system_fingerprint=(
                str(data["system_fingerprint"])
                if data.get("system_fingerprint") is not None
                else None
            ),
            mode=mode,
            warnings=(*warnings, *_metadata_warnings(metadata)),
        )

    def _format_message(self, message: Any) -> dict[str, Any]:
        if not hasattr(message, "role") or not hasattr(message, "content"):
            raise TypeError("message must be an LLMMessage-like object")
        extra: dict[str, Any] = {}
        if getattr(message, "tool_call_id", None):
            extra["tool_call_id"] = message.tool_call_id
        if getattr(message, "tool_calls", None):
            extra["tool_calls"] = message.tool_calls
        if getattr(message, "name", None):
            extra["name"] = message.name
        if getattr(message, "reasoning_content", None):
            extra["reasoning_content"] = message.reasoning_content
        if getattr(message, "prefix", None) is not None:
            extra["prefix"] = bool(message.prefix)
        if isinstance(message.content, str):
            return {"role": message.role, "content": message.content, **extra}

        parts: list[dict[str, Any]] = []
        for block in message.content:
            if not isinstance(block, dict):
                parts.append({"type": "text", "text": str(block)})
                continue
            block_type = block.get("type")
            if block_type == "text":
                parts.append({"type": "text", "text": str(block.get("text", ""))})
            elif block_type == "image_url":
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": str(block.get("url", ""))},
                    }
                )
            elif block_type == "image":
                media_type = str(block.get("media_type", "image/png"))
                data = str(block.get("data", ""))
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{data}"},
                    }
                )
            else:
                parts.append(dict(block))
        return {"role": message.role, "content": parts, **extra}

    def _format_messages(self, endpoint: ProviderEndpoint, messages: Any) -> list[dict[str, Any]]:
        formatted = [self._format_message(msg) for msg in messages]
        if endpoint.strips_reasoning_content_in_history:
            for message in formatted:
                if message.get("role") == "assistant":
                    message.pop("reasoning_content", None)
        return formatted

    def _parse_response(
        self,
        data: dict[str, Any],
        fallback_model: str,
        *,
        endpoint: ProviderEndpoint | None = None,
    ) -> NormalizedResponse:
        choice: dict[str, Any] = {}
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                choice = first

        message = choice.get("message", {})
        if not isinstance(message, dict):
            message = {}

        blocks: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        output_text = _extract_openai_message_text(message, blocks)

        reasoning_content = message.get("reasoning_content", message.get("reasoning"))
        if isinstance(reasoning_content, str) and reasoning_content.strip():
            blocks.insert(0, {"type": "reasoning", "text": reasoning_content})
        for reasoning_detail in _extract_reasoning_details(message.get("reasoning_details")):
            blocks.insert(0, {"type": "reasoning", "text": reasoning_detail})

        raw_tool_calls = message.get("tool_calls", [])
        if isinstance(raw_tool_calls, list):
            for raw_tool_call in raw_tool_calls:
                normalized = _normalize_openai_tool_call(raw_tool_call)
                if normalized is not None:
                    tool_calls.append(normalized)

        media = _extract_openai_image_media(message)

        finish_reason = choice.get("finish_reason")
        usage = data.get("usage", {})
        if not isinstance(usage, dict):
            usage = {}
        usage_details = _openai_usage_details(usage)
        cost_breakdown = (
            _openai_cost_breakdown(endpoint, str(data.get("model", fallback_model)), usage)
            if endpoint is not None and usage
            else {}
        )

        return NormalizedResponse(
            request_id=str(data["id"]) if data.get("id") is not None else None,
            model=str(data.get("model", fallback_model)),
            finish_reason=_normalize_finish_reason(finish_reason or "stop"),
            output_text=output_text,
            content_blocks=tuple(blocks),
            tool_calls=tuple(tool_calls),
            input_tokens=int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0),
            output_tokens=int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0),
            raw_response=data,
            usage_details=usage_details,
            cost_breakdown=cost_breakdown,
            media=tuple(media),
        )


def _moonshot_payload_adjustments(
    endpoint: ProviderEndpoint,
    request: CompletionRequest,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...], str | None]:
    model_id = str(payload.get("model") or request.model)
    model_row = endpoint.model_by_id(model_id)
    if model_row is None or model_row.thinking_dialect != "moonshot_kimi":
        return payload, (), None

    adjusted = dict(payload)
    warnings: list[str] = []
    for key in ("thinking_enabled", "thinking_mode"):
        adjusted.pop(key, None)

    thinking_state = _moonshot_thinking_state(request.extra_body, adjusted.get("thinking"))
    explicit_thinking_state = thinking_state is not None
    if thinking_state is None:
        thinking_state = "enabled"
        warnings.append(
            "Moonshot Kimi thinking was not specified; the provider default is enabled "
            "and llmkit preserved that default."
        )
    else:
        adjusted["thinking"] = {"type": thinking_state}

    # Keep authored sampling and token limits verbatim. Native restrictions
    # may reject them, but compatibility is not permission to silently replace
    # them. In particular a thinking recommendation is not a mandatory floor.
    suffix = thinking_state if explicit_thinking_state else f"{thinking_state}_provider_default"
    return adjusted, tuple(warnings), f"moonshot_thinking_{suffix}"


def _moonshot_thinking_state(extra_body: dict[str, Any], value: Any) -> str | None:
    if isinstance(value, dict):
        raw_type = str(value.get("type") or "").lower()
        if raw_type in {"enabled", "disabled"}:
            return raw_type
    if isinstance(extra_body.get("thinking"), dict):
        raw_type = str((extra_body.get("thinking") or {}).get("type") or "").lower()
        if raw_type in {"enabled", "disabled"}:
            return raw_type
    if isinstance(extra_body.get("thinking_mode"), str):
        raw_mode = str(extra_body["thinking_mode"]).lower()
        if raw_mode in {"enabled", "thinking", "on", "true"}:
            return "enabled"
        if raw_mode in {"disabled", "non_thinking", "off", "false"}:
            return "disabled"
    if extra_body.get("thinking_enabled") is not None:
        return "enabled" if bool(extra_body["thinking_enabled"]) else "disabled"
    return None


def fetch_public_openrouter_models(timeout: float = 30.0) -> tuple[EndpointModel, ...]:
    """Fetch the live OpenRouter model catalog."""
    data = _rt._request_json(
        "GET",
        "https://openrouter.ai/api/v1/models",
        headers={},
        body=None,
        timeout=timeout,
        provider="openrouter",
    )
    rows = data.get("data", [])
    if not isinstance(rows, list):
        return ()

    models: list[EndpointModel] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        model_id = row.get("id")
        if not isinstance(model_id, str):
            continue
        name = row.get("name")
        pricing = row.get("pricing", {})
        if not isinstance(pricing, dict):
            pricing = {}
        architecture = row.get("architecture", {})
        if not isinstance(architecture, dict):
            architecture = {}
        input_modalities = architecture.get("input_modalities", [])
        if not isinstance(input_modalities, list):
            input_modalities = []

        prompt_price = _float_or_none(pricing.get("prompt"))
        completion_price = _float_or_none(pricing.get("completion"))
        cached_price = _float_or_none(pricing.get("cached_prompt"))
        supported_parameters = row.get("supported_parameters", [])
        if not isinstance(supported_parameters, list):
            supported_parameters = []
        supported = {str(value) for value in supported_parameters}
        # Tool-capable text routes require chat, streaming, and tool use.  The
        # public OpenRouter inventory is authoritative for parameter support;
        # do not turn any unrelated supported parameter into a tool-use claim.
        if not ({"tools", "tool_choice"} & supported):
            continue

        capabilities: list[str] = ["chat", "streaming", "tool_use"]
        if "image" in input_modalities:
            capabilities.append("vision")
        if {"response_format", "structured_outputs"} & supported:
            capabilities.append("json")
        if {"reasoning", "include_reasoning"} & supported:
            capabilities.append("reasoning")

        models.append(
            EndpointModel(
                id=model_id,
                display_name=str(name or model_id),
                context_window_tokens=_int_or_none(row.get("context_length")),
                max_output_tokens=_int_or_none(
                    row.get("top_provider", {}).get("max_completion_tokens")
                    if isinstance(row.get("top_provider"), dict)
                    else None
                ),
                capabilities=tuple(capabilities),
                pricing=PricingMetadata(
                    input=prompt_price * 1_000_000 if prompt_price is not None else None,
                    output=completion_price * 1_000_000 if completion_price is not None else None,
                    cached_input=cached_price * 1_000_000 if cached_price is not None else None,
                    source_url="https://openrouter.ai/api/v1/models",
                ),
                notes="Live OpenRouter catalog entry.",
                metadata={
                    "source": "openrouter_public_models_endpoint",
                    "supported_parameters": sorted(supported),
                    "supported_input_modalities": sorted(str(value) for value in input_modalities),
                },
            )
        )

    return tuple(sorted(models, key=lambda model: model.id))


def _openai_usage_details(usage: dict[str, Any]) -> dict[str, Any]:
    details: dict[str, Any] = {}
    input_tokens = _int_or_none(usage.get("prompt_tokens", usage.get("input_tokens")))
    if input_tokens is not None:
        details["total_input_tokens"] = input_tokens

    prompt_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_details, dict):
        cached_tokens = _int_or_none(prompt_details.get("cached_tokens"))
        if cached_tokens is not None:
            details["cached_input_tokens"] = cached_tokens
            details["prompt_tokens_details"] = dict(prompt_details)

    completion_details = usage.get("completion_tokens_details")
    if isinstance(completion_details, dict):
        reasoning_tokens = completion_details.get("reasoning_tokens")
        if reasoning_tokens is not None:
            details["reasoning_tokens"] = int(reasoning_tokens or 0)
    return details


def _openai_cost_breakdown(
    endpoint: ProviderEndpoint,
    model_id: str,
    usage: Any,
) -> dict[str, Any]:
    """Cache-aware cost breakdown for the OpenAI-compat (non-DeepSeek) dialects.

    Mirrors ``_deepseek_cost_breakdown``: prices cache-hit input at the cached
    rate and cache-miss input at the full rate, and sets
    ``total_cost_usd = Σ(components)`` so the ledger's ``cost_usd`` reflects the
    *discounted* total rather than billing every input token at full price. The
    cached-token count comes from the OpenAI-style
    ``prompt_tokens_details.cached_tokens`` (with the ``cached_input_tokens`` /
    ``prompt_cache_hit_tokens`` fallbacks other dialects use). This closes the
    zai / minimax OpenAI-compat cost overcount (audit 2026-07-21 rec 1) while
    the per-token math stays identical to ``PricingMetadata.estimate_cost`` for
    the no-cache path, so uncached calls are byte-identical.
    """
    if not isinstance(usage, dict) or not usage:
        return {}
    model = endpoint.model_by_id(model_id)
    # A custom or newly served model cannot inherit another model’s price.
    if model is None:
        return {}
    pricing = model.pricing
    if pricing.input is None or pricing.output is None:
        return {}
    prompt_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    output_tokens = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
    prompt_details = usage.get("prompt_tokens_details")
    nested_cached = (
        prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
    )
    cache_hit = _int_or_none(
        _first_non_none(
            usage.get("cached_input_tokens"),
            usage.get("prompt_cache_hit_tokens"),
            nested_cached,
        )
    )
    if cache_hit is None:
        cache_hit = 0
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


def _stream_openai_chat_completion(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout: float,
    provider: str,
    fallback_model: str,
    endpoint: ProviderEndpoint,
) -> Any:
    raw_chunks: list[dict[str, Any]] = []
    content_parts: list[str] = []
    content_length = 0
    reasoning_parts: list[str] = []
    tool_buffers: dict[int, dict[str, Any]] = {}
    emitted_tool_complete: set[int] = set()
    finish_reason: str | None = None
    response_id: str | None = None
    model = fallback_model
    usage: dict[str, Any] = {}

    with _rt._client_stream(
        "openai-compat", method, url, headers=headers, body=body, timeout=timeout
    ) as response:
        _raise_for_status(
            response,
            provider,
            auth_error_statuses=endpoint.auth_error_statuses,
            api_key_400_is_auth=endpoint.auth_error_on_api_key_400,
        )
        for payload in _rt._iter_sse_json(response):
            if payload is None:
                break
            raw_chunks.append(payload)
            if payload.get("id") is not None:
                response_id = str(payload.get("id"))
            if payload.get("model") is not None:
                model = str(payload.get("model"))
            if isinstance(payload.get("usage"), dict):
                usage = dict(payload["usage"])
                yield CompletionStreamEvent(
                    event="usage.update",
                    data=_usage_event_data(usage),
                )

            choices = payload.get("choices")
            if not isinstance(choices, list):
                continue
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                finish = choice.get("finish_reason")
                if isinstance(finish, str) and finish:
                    finish_reason = finish
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    continue

                content = delta.get("content")
                if isinstance(content, str) and content:
                    content_parts.append(content)
                    content_length += len(content)
                    yield CompletionStreamEvent(
                        event="content.delta",
                        data={
                            "delta": content,
                            "accumulated_length": content_length,
                        },
                    )

                reasoning = delta.get("reasoning_content", delta.get("reasoning"))
                if isinstance(reasoning, str) and reasoning:
                    reasoning_parts.append(reasoning)
                    yield CompletionStreamEvent(
                        event="reasoning.delta",
                        data={"delta": reasoning},
                    )

                yield from _openai_tool_delta_events(delta, tool_buffers)

            yield from _complete_openai_tools(
                tool_buffers,
                emitted_tool_complete,
                force=finish_reason in {"tool_calls", "tool_use", "stop", "length"},
            )

    output_text = "".join(content_parts)
    blocks: list[dict[str, Any]] = []
    reasoning_text = "".join(reasoning_parts)
    if reasoning_text:
        blocks.append({"type": "reasoning", "text": reasoning_text})
    if output_text:
        blocks.append({"type": "text", "text": output_text})

    usage_details = (
        _deepseek_usage_details(usage)
        if endpoint.chat_dialect == "deepseek"
        else _openai_usage_details(usage)
    )
    cost_breakdown = (
        _deepseek_cost_breakdown(endpoint, model, usage)
        if endpoint.chat_dialect == "deepseek" and usage
        else (_openai_cost_breakdown(endpoint, model, usage) if usage else {})
    )
    return NormalizedResponse(
        request_id=response_id,
        model=model,
        finish_reason=_normalize_finish_reason(finish_reason or "stop"),
        output_text=output_text,
        content_blocks=tuple(blocks),
        tool_calls=tuple(_tool_call_from_buffer(item) for item in tool_buffers.values()),
        input_tokens=int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0),
        output_tokens=int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0),
        raw_response={
            "id": response_id,
            "model": model,
            "stream_chunks": raw_chunks,
        },
        usage_details=usage_details,
        cost_breakdown=cost_breakdown,
    )


def _usage_event_data(usage: dict[str, Any]) -> dict[str, Any]:
    input_tokens = _int_or_none(usage.get("prompt_tokens", usage.get("input_tokens")))
    prompt_details = usage.get("prompt_tokens_details")
    nested_cached = (
        prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
    )
    cache_read = (
        usage.get("cache_read_input_tokens") if "cache_read_input_tokens" in usage else None
    )
    cache_creation = (
        usage.get("cache_creation_input_tokens") if "cache_creation_input_tokens" in usage else None
    )
    cached = _first_non_none(
        usage.get("cached_input_tokens"),
        usage.get("prompt_cache_hit_tokens"),
        cache_read,
        nested_cached,
    )
    cache_miss = _first_non_none(
        usage.get("cache_miss_tokens"),
        usage.get("prompt_cache_miss_tokens"),
    )
    cache_write = _first_non_none(usage.get("cache_write_tokens"), cache_creation)
    anthropic_cache_reported = (
        "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage
    )
    uncached = input_tokens if anthropic_cache_reported else _int_or_none(cache_miss)
    total_input_tokens = input_tokens
    cache_read_tokens = _int_or_none(cache_read)
    cache_creation_tokens = _int_or_none(cache_creation)
    if anthropic_cache_reported and input_tokens is not None:
        cache_read_count = cache_read_tokens if cache_read_tokens is not None else 0
        cache_creation_count = cache_creation_tokens if cache_creation_tokens is not None else 0
        total_input_tokens = input_tokens + cache_read_count + cache_creation_count
    return {
        "input_tokens": input_tokens,
        "total_input_tokens": total_input_tokens,
        "output_tokens": _int_or_none(usage.get("completion_tokens", usage.get("output_tokens"))),
        "cached_input_tokens": _int_or_none(cached),
        "cache_miss_tokens": _int_or_none(cache_miss),
        "cache_write_tokens": _int_or_none(cache_write),
        "uncached_input_tokens": uncached,
    }


def _openai_tool_delta_events(
    delta: dict[str, Any],
    tool_buffers: dict[int, dict[str, Any]],
) -> list[CompletionStreamEvent]:
    raw_tool_calls = delta.get("tool_calls")
    if not isinstance(raw_tool_calls, list):
        return []

    events: list[CompletionStreamEvent] = []
    for default_index, raw_tool in enumerate(raw_tool_calls):
        if not isinstance(raw_tool, dict):
            continue
        index = _int_or_none(raw_tool.get("index"))
        if index is None:
            index = default_index
        buffer = tool_buffers.setdefault(
            index,
            {
                "id": None,
                "type": "function",
                "name": None,
                "arguments_text": "",
            },
        )
        if raw_tool.get("id") is not None:
            buffer["id"] = raw_tool["id"]
        if raw_tool.get("type") is not None:
            buffer["type"] = raw_tool["type"]
        function = raw_tool.get("function")
        if not isinstance(function, dict):
            function = {}
        if function.get("name") is not None:
            buffer["name"] = str(function["name"])
        arguments_delta = function.get("arguments")
        if isinstance(arguments_delta, str) and arguments_delta:
            buffer["arguments_text"] = str(buffer.get("arguments_text", "")) + arguments_delta
        if function.get("name") is not None or arguments_delta:
            events.append(
                CompletionStreamEvent(
                    event="tool_call.delta",
                    data={
                        "tool_call_index": index,
                        "name": buffer.get("name"),
                        "arguments_delta": arguments_delta or "",
                    },
                )
            )
    return events


def _extract_openai_message_text(message: dict[str, Any], blocks: list[dict[str, Any]]) -> str:
    content = message.get("content", "")
    parts: list[str] = []
    if isinstance(content, str):
        visible, reasoning_parts = _split_think_blocks(content)
        for reasoning in reasoning_parts:
            blocks.append({"type": "reasoning", "text": reasoning})
        if visible:
            blocks.append({"type": "text", "text": visible})
            parts.append(visible)
        return "".join(parts)

    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "text":
                text = str(item.get("text", ""))
                visible, reasoning_parts = _split_think_blocks(text)
                for reasoning in reasoning_parts:
                    blocks.append({"type": "reasoning", "text": reasoning})
                if visible:
                    blocks.append({"type": "text", "text": visible})
                    parts.append(visible)
            elif item_type in {"reasoning", "thinking"}:
                text = str(item.get("text") or item.get("thinking") or "")
                if text:
                    blocks.append({"type": "reasoning", "text": text})
            else:
                blocks.append(dict(item))
    return "".join(parts)


def _extract_openai_image_media(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize OpenAI-compatible generated-image parts into media blocks.

    Handles the two shapes providers use to return generated images inside a
    chat completion (see docs/reviews/2026-07-21-capability-evolution.md §2.5):
    a top-level ``message.images`` list, and ``image_url`` parts embedded in a
    structured ``message.content`` array. Each may carry the image as a ``data:``
    URL or a raw ``b64_json`` payload. Providers that never return images yield
    an empty list, so the text path is completely unchanged and every existing
    envelope stays byte-identical.
    """
    media: list[dict[str, Any]] = []
    images = message.get("images")
    if isinstance(images, list):
        for item in images:
            block = _openai_image_media_block(item)
            if block is not None:
                media.append(block)
    content = message.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "image_url":
                block = _openai_image_media_block(item)
                if block is not None:
                    media.append(block)
    return media


def _openai_image_media_block(item: Any) -> dict[str, Any] | None:
    """Build one ``{"type": "image", ...}`` media block from an OpenAI image part.

    Returns ``None`` when the part carries no base64 image bytes (e.g. a remote
    URL with no data we can inline, or a malformed part), so only genuine
    generated-image bytes surface as media.
    """
    if not isinstance(item, dict):
        return None
    data = ""
    mime_type = "image/png"

    raw_url: Any = None
    image_url = item.get("image_url")
    if isinstance(image_url, dict):
        raw_url = image_url.get("url")
    elif isinstance(image_url, str):
        raw_url = image_url
    elif isinstance(item.get("url"), str):
        raw_url = item.get("url")
    if isinstance(raw_url, str) and raw_url.startswith("data:"):
        header, separator, encoded = raw_url.partition(",")
        if separator:
            mime_type = header[5:].split(";", 1)[0] or mime_type
            data = encoded

    if not data:
        b64 = item.get("b64_json", item.get("data"))
        if isinstance(b64, str) and b64:
            data = b64
            declared = item.get("mime_type", item.get("media_type"))
            if isinstance(declared, str) and declared:
                mime_type = declared

    if not data:
        return None

    block: dict[str, Any] = {
        "type": "image",
        "mime_type": mime_type,
        "source": {"kind": "base64", "data": data},
    }
    for key in ("width", "height", "seed", "revised_prompt"):
        value = item.get(key)
        if value is not None:
            block[key] = value
    return block


def _extract_reasoning_details(details: Any) -> list[str]:
    if details is None:
        return []
    if isinstance(details, str):
        return [details] if details else []
    collected: list[str] = []
    if isinstance(details, list):
        for item in details:
            collected.extend(_extract_reasoning_details(item))
        return collected
    if isinstance(details, dict):
        for key in ("text", "content", "summary", "reasoning", "thinking"):
            value = details.get(key)
            if isinstance(value, str) and value:
                collected.append(value)
    return collected


def _normalize_openai_tool_call(raw_tool_call: Any) -> dict[str, Any] | None:
    if not isinstance(raw_tool_call, dict):
        return None
    function = raw_tool_call.get("function", {})
    if not isinstance(function, dict):
        function = {}
    arguments = function.get("arguments")
    parsed_arguments: Any = arguments
    if isinstance(arguments, str):
        try:
            parsed_arguments = json.loads(arguments)
        except json.JSONDecodeError:
            parsed_arguments = arguments
    return {
        "id": raw_tool_call.get("id"),
        "type": raw_tool_call.get("type", "function"),
        "name": function.get("name"),
        "arguments": parsed_arguments,
    }
