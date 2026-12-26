# SPDX-License-Identifier: AGPL-3.0-or-later
"""Anthropic-compatible Messages transport and helpers."""

from __future__ import annotations

from ..errors import PreDispatchValidationError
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
from llmkit import transports as _rt

__all__ = [
    'AnthropicCompatTransport',
    '_anthropic_effective_role',
    '_apply_anthropic_cache_control',
    '_anthropic_tools',
    '_anthropic_tool_choice',
    '_anthropic_content_blocks',
    '_merge_anthropic_content',
    '_anthropic_tool_use_block',
    '_anthropic_required_max_tokens',
    '_anthropic_usage',
    '_stream_anthropic_messages',
    '_anthropic_usage_event_data',
    '_provider_continuity_blocks',
    '_anthropic_content_block_start',
    '_anthropic_delta_events',
    '_anthropic_stream_block',
    '_anthropic_stream_continuity_blocks',
    '_anthropic_tool_complete',
]



def _anthropic_request_headers(api_key: str, runtime_headers: dict[str, str] | None = None) -> dict[str, str]:
    """Build Messages API headers, including Claude Code OAuth shaping when applicable."""
    if "sk-ant-oat" in api_key:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
            "anthropic-beta": "claude-code-20250219,oauth-2025-04-20,interleaved-thinking-2025-05-14",
            "anthropic-dangerous-direct-browser-access": "true",
            "User-Agent": "claude-cli/2.1.0",
            "x-app": "cli",
        }
    else:
        headers = {
            "x-api-key": api_key,
            "Authorization": f"Bearer {api_key}",
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
    if runtime_headers:
        headers.update(runtime_headers)
    return headers


class AnthropicCompatTransport:
    """Transport for Anthropic-compatible Messages APIs."""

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
        system_prompt, raw_conversation = LLMProvider._extract_system_prompt(list(request.messages))
        conversation = self._format_conversation(raw_conversation)
        extra_body = dict(request.extra_body or {})

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": conversation,
            "stream": False,
        }

        if system_prompt:
            payload["system"] = system_prompt
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.json_mode:
            json_hint = (
                "Respond only with valid JSON. Do not wrap the response in markdown fences "
                "and do not include prose before or after the JSON."
            )
            if isinstance(payload.get("system"), str):
                payload["system"] = str(payload["system"]) + "\n\n" + json_hint
            else:
                payload["system"] = json_hint
        if request.tools:
            payload["tools"] = _anthropic_tools(request.tools)
        if request.tool_choice is not None:
            payload["tool_choice"] = _anthropic_tool_choice(request.tool_choice)
        if extra_body:
            payload.update(extra_body)
        _apply_anthropic_cache_control(payload, request)
        payload, token_policy_metadata = _apply_output_token_payload_policy(
            endpoint,
            request,
            payload,
            required=True,
            required_reason=(
                "Anthropic-compatible Messages APIs require max_tokens; llmkit cannot omit it "
                "on this provider API surface."
            ),
        )

        headers = _anthropic_request_headers(api_key, runtime_headers)

        url = f"{endpoint.base_url.rstrip('/')}/v1/messages"
        verify_wire_tools(endpoint, request, payload)
        _rt._log_provider_request(
            provider=endpoint.provider_id,
            model=request.model,
            transport_type=endpoint.protocol,
            api_surface="anthropic_messages",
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
        response = self._parse_response(data)
        return _with_transport_decision_metadata(
            response,
            warnings=(),
            mode=None,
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
        """Stream an Anthropic-compatible Messages response as normalized events."""
        request = prepare_options(endpoint, request)
        system_prompt, raw_conversation = LLMProvider._extract_system_prompt(list(request.messages))
        conversation = self._format_conversation(raw_conversation)
        extra_body = dict(request.extra_body or {})

        payload: dict[str, Any] = {
            "model": request.model,
            "messages": conversation,
            "stream": True,
        }
        if system_prompt:
            payload["system"] = system_prompt
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.json_mode:
            json_hint = (
                "Respond only with valid JSON. Do not wrap the response in markdown fences "
                "and do not include prose before or after the JSON."
            )
            if isinstance(payload.get("system"), str):
                payload["system"] = str(payload["system"]) + "\n\n" + json_hint
            else:
                payload["system"] = json_hint
        if request.tools:
            payload["tools"] = _anthropic_tools(request.tools)
        if request.tool_choice is not None:
            payload["tool_choice"] = _anthropic_tool_choice(request.tool_choice)
        if extra_body:
            payload.update(extra_body)
        _apply_anthropic_cache_control(payload, request)
        payload, token_policy_metadata = _apply_output_token_payload_policy(
            endpoint,
            request,
            payload,
            required=True,
            required_reason=(
                "Anthropic-compatible Messages APIs require max_tokens; llmkit cannot omit it "
                "on this provider API surface."
            ),
        )

        headers = _anthropic_request_headers(api_key, runtime_headers)

        url = f"{endpoint.base_url.rstrip('/')}/v1/messages"
        verify_wire_tools(endpoint, request, payload)
        _rt._log_provider_request(
            provider=endpoint.provider_id,
            model=request.model,
            transport_type=endpoint.protocol,
            api_surface="anthropic_messages_stream",
            url=url,
            auth_present=bool(api_key),
            messages=payload["messages"],
            body=payload,
        )
        response = yield from _stream_anthropic_messages(
            "POST",
            url,
            headers=headers,
            body=payload,
            timeout=timeout,
            provider=endpoint.provider_id,
            fallback_model=request.model,
        )
        return _with_transport_decision_metadata(
            response,
            warnings=(),
            mode=None,
            metadata=token_policy_metadata,
        )

    def _format_conversation(self, messages: list[Any]) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for message in messages:
            item = self._format_message(message)
            if item["role"] == "tool":
                item = {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": item.get("tool_call_id"),
                            "content": item.get("content", ""),
                        }
                    ],
                }
            if formatted and formatted[-1].get("role") == item.get("role"):
                formatted[-1]["content"] = _merge_anthropic_content(
                    formatted[-1].get("content", ""),
                    item.get("content", ""),
                )
            else:
                formatted.append(item)
        return formatted

    def _format_message(self, message: Any) -> dict[str, Any]:
        if not hasattr(message, "role") or not hasattr(message, "content"):
            raise TypeError("message must be an LLMMessage-like object")
        extra: dict[str, Any] = {}
        if getattr(message, "tool_call_id", None):
            extra["tool_call_id"] = message.tool_call_id

        role = message.role
        if isinstance(message.content, str):
            content: str | list[dict[str, Any]] = message.content
        else:
            content = self._format_content_blocks(message.content)

        if role == "assistant":
            assistant_blocks = _anthropic_content_blocks(content)
            reasoning = getattr(message, "reasoning_content", None)
            if isinstance(reasoning, str) and reasoning:
                assistant_blocks.insert(0, {"type": "thinking", "thinking": reasoning})
            tool_calls = getattr(message, "tool_calls", None)
            if isinstance(tool_calls, list):
                for tool_call in tool_calls:
                    block = _anthropic_tool_use_block(tool_call)
                    if block is not None:
                        assistant_blocks.append(block)
            if assistant_blocks:
                content = assistant_blocks

        return {"role": role, "content": content, **extra}

    def _format_content_blocks(self, content: list[Any]) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                blocks.append({"type": "text", "text": str(block)})
                continue
            block_type = block.get("type")
            if block_type == "text":
                blocks.append({"type": "text", "text": str(block.get("text", ""))})
            elif block_type == "image":
                blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": str(block.get("media_type", "image/png")),
                            "data": str(block.get("data", "")),
                        },
                    }
                )
            elif block_type == "image_url":
                blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "url",
                            "url": str(block.get("url", "")),
                        },
                    }
                )
            else:
                blocks.append(dict(block))
        return blocks

    def _parse_response(self, data: dict[str, Any]) -> NormalizedResponse:
        raw_blocks = data.get("content", [])
        provider_continuity_blocks = _provider_continuity_blocks(raw_blocks)
        blocks: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        output_parts: list[str] = []

        if isinstance(raw_blocks, list):
            for raw_block in raw_blocks:
                if not isinstance(raw_block, dict):
                    continue
                block_type = raw_block.get("type")
                if block_type == "text":
                    text = str(raw_block.get("text", ""))
                    visible, thinking_parts = _split_think_blocks(text)
                    for thinking in thinking_parts:
                        blocks.append({"type": "reasoning", "text": thinking})
                    if visible:
                        blocks.append({"type": "text", "text": visible})
                        output_parts.append(visible)
                elif block_type in ("thinking", "reasoning"):
                    blocks.append(
                        {
                            "type": "reasoning",
                            "text": str(raw_block.get("thinking", raw_block.get("text", ""))),
                        }
                    )
                elif block_type == "tool_use":
                    tool_calls.append(
                        {
                            "id": raw_block.get("id"),
                            "name": raw_block.get("name"),
                            "arguments": raw_block.get("input", {}),
                        }
                    )
                else:
                    blocks.append(dict(raw_block))

        usage = data.get("usage", {})
        if not isinstance(usage, dict):
            usage = {}
        input_tokens, output_tokens, usage_details = _anthropic_usage(usage)

        return NormalizedResponse(
            request_id=str(data["id"]) if data.get("id") is not None else None,
            model=str(data.get("model", "")),
            finish_reason=_normalize_finish_reason(data.get("stop_reason", "stop")),
            output_text="".join(output_parts),
            content_blocks=tuple(blocks),
            tool_calls=tuple(tool_calls),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            raw_response=data,
            usage_details=usage_details,
            provider_continuity_blocks=provider_continuity_blocks,
        )


def _anthropic_effective_role(message: Any) -> str:
    role = str(getattr(message, "role", "") or "")
    return "user" if role == "tool" else role


def _apply_anthropic_cache_control(payload: dict[str, Any], request: CompletionRequest) -> None:
    """Place a cache_control breakpoint at the caller-declared stable prefix.

    ``request.metadata["cache_stable_prefix_count"]`` is the number of leading
    request messages (system included) that the caller keeps byte-stable
    across calls. One breakpoint caches everything before it: tool
    definitions, system prompt, and the stable messages. Prompt caching is GA
    on anthropic-version 2023-06-01; no beta header is required. Providers
    with implicit prefix caching ignore this metadata entirely.
    """
    metadata = request.metadata if isinstance(request.metadata, dict) else {}
    count = metadata.get("cache_stable_prefix_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        return
    messages = list(request.messages)
    stable = messages[: min(count, len(messages))]
    stable_non_system = [m for m in stable if str(getattr(m, "role", "")) != "system"]
    conversation = payload.get("messages")
    if stable_non_system and isinstance(conversation, list) and conversation:
        non_system = [m for m in messages if str(getattr(m, "role", "")) != "system"]
        # Locate the formatted index of the last stable message by simulating
        # _format_conversation's merge rule (tool -> user, consecutive
        # same-role messages collapse into one entry).
        formatted_index = -1
        previous_role: str | None = None
        last_stable_raw = len(stable_non_system) - 1
        boundary_clean = True
        for raw_index, message in enumerate(non_system):
            role = _anthropic_effective_role(message)
            if role != previous_role:
                formatted_index += 1
                previous_role = role
            if raw_index == last_stable_raw:
                if raw_index + 1 < len(non_system) and _anthropic_effective_role(non_system[raw_index + 1]) == previous_role:
                    # The next (volatile) message merges into the same
                    # formatted entry; marking it would cache volatile bytes
                    # and never hit. Fall back to the system breakpoint.
                    boundary_clean = False
                break
        if boundary_clean and 0 <= formatted_index < len(conversation):
            target = conversation[formatted_index]
            blocks = _anthropic_content_blocks(target.get("content", ""))
            if blocks:
                blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
                target["content"] = blocks
                return
    system_value = payload.get("system")
    if isinstance(system_value, str) and system_value:
        payload["system"] = [{"type": "text", "text": system_value, "cache_control": {"type": "ephemeral"}}]


def _anthropic_tools(tools: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        # Canonical descriptor (primary path post-parse): Anthropic emits the
        # provider-neutral input_schema shape verbatim.
        if isinstance(tool.get("input_schema"), dict) and isinstance(tool.get("name"), str):
            normalized.append(json.loads(json.dumps(tool)))
            continue
        # OpenAI-shape fallback (defensive; direct-formatter callers).
        function = tool.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(function.get("parameters"), dict):
            raise PreDispatchValidationError("Missing canonical tool schema")
        normalized.append(
            {
                "name": name,
                "description": str(function.get("description") or ""),
                "input_schema": dict(function["parameters"]),
            }
        )
    return normalized


def _anthropic_tool_choice(tool_choice: str | dict[str, Any]) -> str | dict[str, Any]:
    if isinstance(tool_choice, dict):
        return dict(tool_choice)
    if tool_choice == "required":
        return {"type": "any"}
    if tool_choice in {"auto", "any", "none"}:
        return {"type": tool_choice}
    return {"type": "tool", "name": tool_choice}


def _anthropic_content_blocks(content: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(content, str):
        if not content:
            return []
        return [{"type": "text", "text": content}]
    return [dict(block) for block in content if isinstance(block, dict)]


def _merge_anthropic_content(left: Any, right: Any) -> list[dict[str, Any]]:
    return _anthropic_content_blocks(left) + _anthropic_content_blocks(right)


def _anthropic_tool_use_block(tool_call: Any) -> dict[str, Any] | None:
    if not isinstance(tool_call, dict):
        return None
    name = tool_call.get("name")
    arguments = tool_call.get("arguments", {})
    if name is None and isinstance(tool_call.get("function"), dict):
        function = tool_call["function"]
        name = function.get("name")
        arguments = function.get("arguments", arguments)
    if not isinstance(name, str) or not name:
        return None
    return {
        "type": "tool_use",
        "id": tool_call.get("id"),
        "name": name,
        "input": _parse_arguments(arguments),
    }


def _anthropic_required_max_tokens(
    endpoint: ProviderEndpoint,
    request: CompletionRequest,
    extra_body: dict[str, Any],
) -> tuple[Any, dict[str, Any] | None]:
    if request.max_tokens is not None:
        return request.max_tokens, None
    if "max_tokens" in extra_body:
        return extra_body["max_tokens"], None

    value = _transport_required_max_tokens(endpoint, request.model)
    reason = (
        "Anthropic-compatible Messages APIs require max_tokens; llmkit cannot omit it "
        "on this provider API surface."
    )
    return value, {
        "field": "max_tokens",
        "value": value,
        "reason": reason,
        "source": "transport_required_default",
    }


def _anthropic_usage(usage: dict[str, Any]) -> tuple[int, int, dict[str, Any]]:
    input_tokens = int(usage.get("input_tokens", 0) or 0)
    output_tokens = int(usage.get("output_tokens", 0) or 0)
    cache_read = (
        _int_or_none(usage.get("cache_read_input_tokens"))
        if "cache_read_input_tokens" in usage
        else None
    )
    cache_creation = (
        _int_or_none(usage.get("cache_creation_input_tokens"))
        if "cache_creation_input_tokens" in usage
        else None
    )
    cache_read_count = cache_read if cache_read is not None else 0
    cache_creation_count = cache_creation if cache_creation is not None else 0

    details: dict[str, Any] = {
        "uncached_input_tokens": input_tokens,
        "total_input_tokens": input_tokens + cache_read_count + cache_creation_count,
    }
    if cache_read is not None:
        details["cache_read_input_tokens"] = cache_read
        details["cached_input_tokens"] = cache_read
    if cache_creation is not None:
        details["cache_creation_input_tokens"] = cache_creation
        details["cache_write_tokens"] = cache_creation
    return input_tokens, output_tokens, details


def _stream_anthropic_messages(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout: float,
    provider: str,
    fallback_model: str,
) -> Any:
    raw_chunks: list[dict[str, Any]] = []
    content_parts: list[str] = []
    content_length = [0]
    reasoning_parts: list[str] = []
    tool_buffers: dict[int, dict[str, Any]] = {}
    provider_continuity_blocks: dict[int, dict[str, Any]] = {}
    response_id: str | None = None
    model = fallback_model
    finish_reason = "stop"
    usage: dict[str, Any] = {}

    with _rt._client_stream(
        "anthropic", method, url, headers=headers, body=body, timeout=timeout
    ) as response:
            _raise_for_status(response, provider)
            for event_name, payload in _iter_named_sse_json(response):
                raw_chunks.append({"event": event_name, "data": payload})
                if event_name == "message_start":
                    message = payload.get("message")
                    if isinstance(message, dict):
                        if message.get("id") is not None:
                            response_id = str(message.get("id"))
                        if message.get("model") is not None:
                            model = str(message.get("model"))
                        if isinstance(message.get("usage"), dict):
                            usage.update(message["usage"])
                elif event_name == "content_block_start":
                    _anthropic_content_block_start(
                        payload,
                        tool_buffers,
                        provider_continuity_blocks,
                    )
                elif event_name == "content_block_delta":
                    for stream_event in _anthropic_delta_events(
                        payload,
                        content_parts,
                        reasoning_parts,
                        tool_buffers,
                        provider_continuity_blocks,
                        content_length,
                    ):
                        yield stream_event
                elif event_name == "content_block_stop":
                    stream_event = _anthropic_tool_complete(payload, tool_buffers)
                    if stream_event is not None:
                        yield stream_event
                elif event_name == "message_delta":
                    delta = payload.get("delta")
                    if isinstance(delta, dict) and isinstance(delta.get("stop_reason"), str):
                        finish_reason = str(delta["stop_reason"])
                    if isinstance(payload.get("usage"), dict):
                        usage.update(payload["usage"])
                        yield CompletionStreamEvent(
                            event="usage.update",
                            data=_anthropic_usage_event_data(usage),
                        )
                elif event_name == "message_stop":
                    break

    input_tokens, output_tokens, usage_details = _anthropic_usage(usage)
    output_text = "".join(content_parts)
    blocks: list[dict[str, Any]] = []
    reasoning_text = "".join(reasoning_parts)
    if reasoning_text:
        blocks.append({"type": "reasoning", "text": reasoning_text})
    if output_text:
        blocks.append({"type": "text", "text": output_text})
    return NormalizedResponse(
        request_id=response_id,
        model=model,
        finish_reason=_normalize_finish_reason(finish_reason),
        output_text=output_text,
        content_blocks=tuple(blocks),
        tool_calls=tuple(_tool_call_from_buffer(item) for item in tool_buffers.values()),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        raw_response={
            "id": response_id,
            "model": model,
            "stream_chunks": raw_chunks,
        },
        usage_details=usage_details,
        provider_continuity_blocks=_anthropic_stream_continuity_blocks(
            provider_continuity_blocks,
            tool_buffers,
        ),
    )


def _anthropic_usage_event_data(usage: dict[str, Any]) -> dict[str, Any]:
    input_tokens, output_tokens, details = _anthropic_usage(usage)
    return {
        "input_tokens": input_tokens,
        "total_input_tokens": details.get("total_input_tokens"),
        "output_tokens": output_tokens,
        "cached_input_tokens": details.get("cached_input_tokens"),
        "cache_miss_tokens": None,
        "cache_write_tokens": details.get("cache_write_tokens"),
        "uncached_input_tokens": details.get("uncached_input_tokens"),
    }


def _provider_continuity_blocks(raw_blocks: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(raw_blocks, list):
        return ()
    return tuple(deepcopy(block) for block in raw_blocks if isinstance(block, dict))


def _anthropic_content_block_start(
    payload: dict[str, Any],
    tool_buffers: dict[int, dict[str, Any]],
    provider_continuity_blocks: dict[int, dict[str, Any]] | None = None,
) -> None:
    index = _int_or_none(payload.get("index")) or 0
    block = payload.get("content_block")
    if isinstance(block, dict) and provider_continuity_blocks is not None:
        provider_continuity_blocks[index] = deepcopy(block)
    if not isinstance(block, dict) or block.get("type") != "tool_use":
        return
    tool_buffers[index] = {
        "id": block.get("id"),
        "name": block.get("name"),
        "arguments_text": "",
        "arguments": block.get("input") if isinstance(block.get("input"), dict) else None,
    }


def _anthropic_delta_events(
    payload: dict[str, Any],
    content_parts: list[str],
    reasoning_parts: list[str],
    tool_buffers: dict[int, dict[str, Any]],
    provider_continuity_blocks: dict[int, dict[str, Any]] | None = None,
    content_length: list[int] | None = None,
) -> list[CompletionStreamEvent]:
    if content_length is None:
        content_length = [sum(len(part) for part in content_parts)]
    index = _int_or_none(payload.get("index")) or 0
    delta = payload.get("delta")
    if not isinstance(delta, dict):
        return []
    events: list[CompletionStreamEvent] = []
    text = delta.get("text")
    if isinstance(text, str) and text:
        content_parts.append(text)
        content_length[0] += len(text)
        block = _anthropic_stream_block(provider_continuity_blocks, index, "text")
        if block is not None:
            block["text"] = str(block.get("text", "")) + text
        events.append(
            CompletionStreamEvent(
                event="content.delta",
                data={
                    "delta": text,
                    "accumulated_length": content_length[0],
                },
            )
        )
    thinking = delta.get("thinking")
    if isinstance(thinking, str) and thinking:
        reasoning_parts.append(thinking)
        block = _anthropic_stream_block(provider_continuity_blocks, index, "thinking")
        if block is not None:
            block["thinking"] = str(block.get("thinking", "")) + thinking
        events.append(CompletionStreamEvent(event="reasoning.delta", data={"delta": thinking}))
    signature = delta.get("signature")
    if isinstance(signature, str) and signature:
        block = _anthropic_stream_block(provider_continuity_blocks, index, "thinking")
        if block is not None:
            block["signature"] = str(block.get("signature", "")) + signature
    partial_json = delta.get("partial_json")
    if isinstance(partial_json, str):
        buffer = tool_buffers.setdefault(
            index,
            {"id": None, "name": None, "arguments_text": "", "arguments": None},
        )
        buffer["arguments_text"] = str(buffer.get("arguments_text", "")) + partial_json
        _anthropic_stream_block(provider_continuity_blocks, index, "tool_use")
        events.append(
            CompletionStreamEvent(
                event="tool_call.delta",
                data={
                    "tool_call_index": index,
                    "name": buffer.get("name"),
                    "arguments_delta": partial_json,
                },
            )
        )
    return events


def _anthropic_stream_block(
    provider_continuity_blocks: dict[int, dict[str, Any]] | None,
    index: int,
    block_type: str,
) -> dict[str, Any] | None:
    if provider_continuity_blocks is None:
        return None
    block = provider_continuity_blocks.setdefault(index, {"type": block_type})
    if "type" not in block:
        block["type"] = block_type
    return block


def _anthropic_stream_continuity_blocks(
    provider_continuity_blocks: dict[int, dict[str, Any]],
    tool_buffers: dict[int, dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    blocks: list[dict[str, Any]] = []
    indexes = sorted(set(provider_continuity_blocks) | set(tool_buffers))
    for index in indexes:
        block = deepcopy(provider_continuity_blocks.get(index, {"type": "tool_use"}))
        if block.get("type") == "tool_use" and index in tool_buffers:
            buffer = tool_buffers[index]
            if buffer.get("id") is not None:
                block["id"] = buffer.get("id")
            if buffer.get("name") is not None:
                block["name"] = buffer.get("name")
            arguments = buffer.get("arguments")
            arguments_text = buffer.get("arguments_text", "")
            if isinstance(arguments_text, str) and arguments_text:
                arguments = _parse_arguments(arguments_text)
            if arguments is not None:
                block["input"] = deepcopy(arguments)
        blocks.append(block)
    return tuple(blocks)


def _anthropic_tool_complete(
    payload: dict[str, Any],
    tool_buffers: dict[int, dict[str, Any]],
) -> CompletionStreamEvent | None:
    index = _int_or_none(payload.get("index")) or 0
    if index not in tool_buffers:
        return None
    tool_call = _tool_call_from_buffer(tool_buffers[index])
    return CompletionStreamEvent(
        event="tool_call.complete",
        data={
            "tool_call_index": index,
            "id": tool_call.get("id"),
            "name": tool_call.get("name"),
            "arguments": tool_call.get("arguments", {}),
        },
    )
