# SPDX-License-Identifier: AGPL-3.0-or-later
"""SuperGrok OAuth transport for xAI's OpenAI Responses-compatible API."""

from __future__ import annotations

from ..errors import PreDispatchValidationError
from ..tool_contract import verify_wire_tools

from .model_options import prepare_options

import hashlib
import json
from typing import Any

from llmkit import transports as _rt
from llmkit._provider_base import ProviderError
from llmkit.errors import RequestValidationError
from llmkit.transports.shared import (
    DEFAULT_TIMEOUT,
    _apply_output_token_request_policy,
    _complete_openai_tools,
    _int_or_none,
    _iter_named_sse_json,
    _raise_for_status,
    _summarize_block,
    _tool_call_from_buffer,
    _with_transport_decision_metadata,
)
from llmkit.types import (
    CompletionRequest,
    CompletionStreamEvent,
    NormalizedResponse,
    ProviderEndpoint,
)

__all__ = ["XAIResponsesTransport", "_build_xai_responses_payload"]

_XAI_NO_REASONING_MODELS = frozenset(
    {
        "grok-4.20-0309-non-reasoning",
        "grok-composer-2.5-fast",
    }
)
_XAI_NO_REASONING_EFFORT_MODELS = frozenset(
    {
        "grok-build",
        "grok-build-0.1",
        "grok-4.20-0309-reasoning",
    }
)
_XAI_INTERNAL_METADATA_KEYS = frozenset(
    {
        "provider_round",
        "tool_calls_used",
        "cache_stable_prefix_count",
    }
)
_XAI_PROMPT_CACHE_KEY_PREFIX_CAP = 2


class XAIResponsesTransport:
    """Transport for the SuperGrok subscription's xAI Responses surface."""

    def complete(
        self,
        endpoint: ProviderEndpoint,
        request: CompletionRequest,
        *,
        api_key: str,
        runtime_headers: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> NormalizedResponse:
        generator = self.stream_complete(
            endpoint,
            request,
            api_key=api_key,
            runtime_headers=runtime_headers,
            timeout=timeout,
        )
        while True:
            try:
                next(generator)
            except StopIteration as done:
                response = done.value
                if isinstance(response, NormalizedResponse):
                    return response
                raise ProviderError(
                    "xAI Responses stream did not return a normalized response.",
                    provider=endpoint.provider_id,
                    details=str(type(response)),
                ) from None

    def stream_complete(
        self,
        endpoint: ProviderEndpoint,
        request: CompletionRequest,
        *,
        api_key: str,
        runtime_headers: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> Any:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if runtime_headers:
            for key, value in runtime_headers.items():
                if key.lower() != "authorization":
                    headers[key] = value
        conversation_id = _xai_prompt_cache_key(request)
        if conversation_id:
            headers["x-grok-conv-id"] = conversation_id

        request, token_policy = _apply_output_token_request_policy(endpoint, request, required=False)
        request = prepare_options(endpoint, request)
        payload, warnings, metadata = _build_xai_responses_payload(request)
        metadata.update(token_policy)
        url = f"{endpoint.base_url.rstrip('/')}/responses"
        verify_wire_tools(endpoint, request, payload)
        _rt._log_provider_request(
            provider=endpoint.provider_id,
            model=request.model,
            transport_type=endpoint.protocol,
            api_surface="xai_oauth_responses_stream",
            url=url,
            auth_present=bool(api_key),
            messages=_xai_input_log_messages(payload.get("input")),
            body=payload,
        )
        response = yield from _stream_xai_responses(
            "POST",
            url,
            headers=headers,
            body=payload,
            timeout=timeout,
            provider=endpoint.provider_id,
            fallback_model=request.model,
            auth_error_statuses=endpoint.auth_error_statuses,
            api_key_400_is_auth=endpoint.auth_error_on_api_key_400,
            client_pool_key="xai-oauth",
        )
        return _with_transport_decision_metadata(
            response,
            warnings=tuple(warnings),
            mode="xai_oauth_responses",
            metadata=metadata,
        )


def _build_xai_responses_payload(
    request: CompletionRequest,
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Map the normalized completion contract to xAI's Responses dialect."""
    instructions, input_items = _xai_responses_input(request.messages)
    warnings: list[str] = []
    metadata: dict[str, Any] = {
        "api_surface": "xai_oauth_responses",
        "streaming_required": True,
    }
    payload: dict[str, Any] = {
        "model": request.model,
        "instructions": instructions or "You are a helpful assistant.",
        "input": input_items,
        "stream": True,
        "store": False,
        "parallel_tool_calls": True,
    }
    if request.max_tokens is not None:
        if type(request.max_tokens) is not int or request.max_tokens <= 0:
            raise RequestValidationError("max_output_tokens must be a positive integer.")
        payload["max_output_tokens"] = request.max_tokens
    if request.temperature is not None:
        payload["temperature"] = request.temperature
    if request.json_mode:
        payload["text"] = {"format": {"type": "json_object"}}
    if request.tools:
        payload["tools"] = _xai_responses_tools(request.tools)
        payload["tool_choice"] = request.tool_choice or "auto"
    elif request.tool_choice is not None:
        payload["tool_choice"] = request.tool_choice

    extra = dict(request.extra_body or {})
    reasoning = _xai_reasoning_config(extra)
    if request.model in _XAI_NO_REASONING_MODELS:
        if reasoning:
            warnings.append(
                f"{request.model} is non-reasoning; llmkit omitted reasoning parameters."
            )
        reasoning = {}
    else:
        reasoning.pop("encrypted_content", None)
        if (
            request.model in _XAI_NO_REASONING_EFFORT_MODELS
            and reasoning.pop("effort", None) is not None
        ):
            warnings.append(
                f"{request.model} reasons natively but rejects reasoning.effort; "
                "llmkit omitted it."
            )
        if request.model == "grok-4.5" and reasoning.pop("summary", None) is not None:
            warnings.append("grok-4.5 rejects reasoning.summary; llmkit omitted it.")
    if reasoning:
        payload["reasoning"] = reasoning

    for source_key, target_key in (
        ("previous_response_id", "previous_response_id"),
        ("truncation", "truncation"),
        ("metadata", "metadata"),
        ("text", "text"),
        ("parallel_tool_calls", "parallel_tool_calls"),
    ):
        if source_key not in extra or extra[source_key] is None:
            continue
        value = extra[source_key]
        if source_key == "metadata":
            value = _sanitize_forwarded_metadata(value)
            if isinstance(value, dict) and not value:
                continue
        payload[target_key] = value

    return payload, warnings, metadata


# Kept local deliberately: xAI and Codex share a Responses-shaped wire today,
# but each provider owns its event set and may evolve independently.
def _sanitize_forwarded_metadata(metadata: Any) -> Any:
    """Drop llm-kit-internal keys from a caller-forwarded metadata object.

    Non-dict values are returned unchanged (the caller controls the wire shape);
    dict values are filtered to genuinely caller-intended passthrough keys.
    """
    if not isinstance(metadata, dict):
        return metadata
    return {key: value for key, value in metadata.items() if key not in _XAI_INTERNAL_METADATA_KEYS}


def _xai_message_cache_repr(message: Any) -> dict[str, Any]:
    """A deterministic, serialization-stable projection of a message.

    Only the fields that define prompt identity are included; ``None`` optional
    fields are omitted so their presence/absence never perturbs the hash.
    """
    repr_dict: dict[str, Any] = {
        "role": str(getattr(message, "role", "user") or "user"),
        "content": getattr(message, "content", ""),
    }
    for attr in ("tool_call_id", "tool_calls", "name"):
        value = getattr(message, attr, None)
        if value is not None:
            repr_dict[attr] = value
    return repr_dict


def _xai_prompt_cache_key(request: Any) -> str | None:
    """Resolve the codex Responses ``prompt_cache_key`` for a request.

    Priority order:
      (a) a caller-supplied ``request.metadata["prompt_cache_key"]`` string is
          returned verbatim (it wins and is never mutated);
      (b) else, if ``request.metadata["cache_stable_prefix_count"]`` is present,
          derive a stable short hash of the first ``min(count, 2)`` messages
          (see ``_XAI_PROMPT_CACHE_KEY_PREFIX_CAP`` for the conversation-stability
          rationale);
      (c) else derive from the first message alone, if any;
      (d) no messages -> ``None`` (the parameter is omitted).

    The hash is process-stable: ``sort_keys`` + fixed separators + utf-8.
    """
    metadata = request.metadata if isinstance(getattr(request, "metadata", None), dict) else {}
    caller_key = metadata.get("prompt_cache_key")
    if isinstance(caller_key, str) and caller_key:
        return caller_key

    messages = list(getattr(request, "messages", ()) or ())
    if not messages:
        return None

    count = metadata.get("cache_stable_prefix_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        prefix_len = 1
    else:
        prefix_len = min(count, _XAI_PROMPT_CACHE_KEY_PREFIX_CAP)
    prefix_len = min(prefix_len, len(messages))

    prefix = [_xai_message_cache_repr(message) for message in messages[:prefix_len]]
    serialized = json.dumps(
        prefix,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def _xai_responses_input(messages: tuple[Any, ...]) -> tuple[str, list[dict[str, Any]]]:
    instructions: list[str] = []
    input_items: list[dict[str, Any]] = []
    for message in messages:
        role = str(getattr(message, "role", "user") or "user")
        content = getattr(message, "content", "")
        if role in {"system", "developer"}:
            text = _xai_content_text(content)
            if text:
                instructions.append(text)
            continue
        if role == "tool":
            call_id = getattr(message, "tool_call_id", None)
            if call_id:
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": str(call_id),
                        "output": _xai_content_text(content),
                    }
                )
            continue
        if role == "assistant":
            text = _xai_content_text(content)
            if text:
                input_items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                    }
                )
            tool_calls = getattr(message, "tool_calls", None)
            if isinstance(tool_calls, list):
                for raw_tool in tool_calls:
                    item = _xai_function_call_input_item(raw_tool)
                    if item is not None:
                        input_items.append(item)
            continue
        input_items.append(
            {
                "type": "message",
                "role": role if role in {"user", "assistant"} else "user",
                "content": _xai_input_content_blocks(content),
            }
        )
    return "\n\n".join(instructions), input_items


def _xai_function_call_input_item(raw_tool: Any) -> dict[str, Any] | None:
    if not isinstance(raw_tool, dict):
        return None
    name = raw_tool.get("name")
    arguments = raw_tool.get("arguments")
    call_id = raw_tool.get("id") or raw_tool.get("call_id")
    function = raw_tool.get("function")
    if isinstance(function, dict):
        name = function.get("name", name)
        arguments = function.get("arguments", arguments)
    if not name or not call_id:
        return None
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments or {}, sort_keys=True, separators=(",", ":"))
    return {
        "type": "function_call",
        "call_id": str(call_id),
        "name": str(name),
        "arguments": arguments,
    }


def _xai_input_content_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "input_text", "text": content}]
    if not isinstance(content, list):
        return [{"type": "input_text", "text": str(content)}]
    blocks: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            blocks.append({"type": "input_text", "text": str(block)})
            continue
        block_type = block.get("type")
        if block_type == "text":
            blocks.append({"type": "input_text", "text": str(block.get("text", ""))})
        elif block_type == "image_url":
            image_url = block.get("image_url")
            url = image_url.get("url") if isinstance(image_url, dict) else block.get("url")
            blocks.append({"type": "input_image", "image_url": str(url or "")})
        elif block_type == "image":
            media_type = str(block.get("media_type", "image/png"))
            data = str(block.get("data", ""))
            blocks.append({"type": "input_image", "image_url": f"data:{media_type};base64,{data}"})
        else:
            blocks.append(dict(block))
    return blocks or [{"type": "input_text", "text": ""}]


def _xai_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if isinstance(block.get("text"), str):
                    parts.append(str(block["text"]))
                elif isinstance(block.get("content"), str):
                    parts.append(str(block["content"]))
            else:
                parts.append(str(block))
        return "\n".join(part for part in parts if part)
    return str(content)


def _xai_responses_tools(tools: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        # Service normalizes function.parameters to input_schema.
        # Direct callers may still supply a Responses or OpenAI descriptor.
        parameters = function.get("input_schema")
        if not isinstance(parameters, dict):
            parameters = function.get("parameters")
        if not isinstance(parameters, dict):
            raise PreDispatchValidationError("Missing canonical tool schema")
        formatted.append(
            {
                "type": "function",
                "name": name,
                "description": str(function.get("description") or ""),
                "parameters": parameters,
            }
        )
    return formatted


def _xai_reasoning_config(extra_body: dict[str, Any]) -> dict[str, Any]:
    raw = extra_body.get("reasoning")
    if isinstance(raw, dict):
        return dict(raw)
    effort = extra_body.get("reasoning_effort") or extra_body.get("model_reasoning_effort")
    if isinstance(effort, str) and effort:
        config: dict[str, Any] = {"effort": effort}
        summary = extra_body.get("reasoning_summary") or extra_body.get("model_reasoning_summary")
        if isinstance(summary, str) and summary:
            config["summary"] = summary
        return config
    return {}


def _xai_input_log_messages(input_items: Any) -> list[dict[str, Any]]:
    if not isinstance(input_items, list):
        return []
    messages: list[dict[str, Any]] = []
    for item in input_items:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type", "object"))
        message = {
            "role": str(item.get("role", item_type)),
            "block_count": 0,
            "blocks": [],
        }
        content = item.get("content")
        if isinstance(content, list):
            message["block_count"] = len(content)
            message["blocks"] = [
                _summarize_block(block) for block in content if isinstance(block, dict)
            ]
        elif item.get("output") is not None:
            message["block_count"] = 1
            message["blocks"] = [
                {
                    "type": "function_call_output",
                    "text_char_count": len(str(item.get("output") or "")),
                }
            ]
        elif item.get("arguments") is not None:
            message["block_count"] = 1
            message["blocks"] = [
                {
                    "type": "function_call",
                    "argument_char_count": len(str(item.get("arguments") or "")),
                }
            ]
        messages.append(message)
    return messages


def _stream_xai_responses(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout: float,
    provider: str,
    fallback_model: str,
    auth_error_statuses: tuple[int, ...] = (401,),
    api_key_400_is_auth: bool = False,
    client_pool_key: str = "codex",
) -> Any:
    raw_chunks: list[dict[str, Any]] = []
    content_parts: list[str] = []
    content_length = 0
    reasoning_parts: list[str] = []
    tool_buffers: dict[int, dict[str, Any]] = {}
    item_to_index: dict[str, int] = {}
    emitted_tools: set[int] = set()
    response_id: str | None = None
    model = fallback_model
    usage: dict[str, Any] = {}
    status = "completed"
    finish_reason = "stop"

    with _rt._client_stream(
        client_pool_key, method, url, headers=headers, body=body, timeout=timeout
    ) as response:
        _raise_for_status(
            response,
            provider,
            auth_error_statuses=auth_error_statuses,
            api_key_400_is_auth=api_key_400_is_auth,
        )
        for event_name, payload in _iter_named_sse_json(response):
            if payload is None:
                break
            raw_chunks.append({"event": event_name, "data": payload})
            response_payload = payload.get("response")
            if isinstance(response_payload, dict):
                if response_payload.get("id") is not None:
                    response_id = str(response_payload["id"])
                if response_payload.get("model") is not None:
                    model = str(response_payload["model"])
                if response_payload.get("status") is not None:
                    status = str(response_payload["status"])
                if isinstance(response_payload.get("usage"), dict):
                    usage = dict(response_payload["usage"])
                    yield CompletionStreamEvent(
                        event="usage.update",
                        data=_xai_usage_event_data(usage),
                    )
                incomplete = response_payload.get("incomplete_details")
                if isinstance(incomplete, dict) and incomplete.get("reason"):
                    finish_reason = _xai_finish_reason(str(incomplete["reason"]))

            if event_name == "response.output_text.delta":
                delta = payload.get("delta")
                if isinstance(delta, str) and delta:
                    content_parts.append(delta)
                    content_length += len(delta)
                    yield CompletionStreamEvent(
                        event="content.delta",
                        data={
                            "delta": delta,
                            "accumulated_length": content_length,
                        },
                    )
            elif event_name in {
                "response.reasoning_text.delta",
                "response.reasoning_summary_text.delta",
            }:
                delta = payload.get("delta")
                if isinstance(delta, str) and delta:
                    reasoning_parts.append(delta)
                    yield CompletionStreamEvent(event="reasoning.delta", data={"delta": delta})
            elif event_name == "response.output_item.added":
                _xai_track_output_item(payload, tool_buffers, item_to_index)
            elif event_name == "response.function_call_arguments.delta":
                event = _xai_tool_arguments_delta(payload, tool_buffers, item_to_index)
                if event is not None:
                    yield event
            elif event_name == "response.function_call_arguments.done":
                _xai_tool_arguments_done(payload, tool_buffers, item_to_index)
            elif event_name == "response.output_item.done":
                completed = _xai_output_item_done(payload, tool_buffers, item_to_index)
                if completed is not None and completed not in emitted_tools:
                    emitted_tools.add(completed)
                    tool_call = _tool_call_from_buffer(tool_buffers[completed])
                    yield CompletionStreamEvent(
                        event="tool_call.complete",
                        data={
                            "tool_call_index": completed,
                            "id": tool_call.get("id"),
                            "name": tool_call.get("name"),
                            "arguments": tool_call.get("arguments", {}),
                            **(
                                {"provider_metadata": tool_call["provider_metadata"]}
                                if isinstance(tool_call.get("provider_metadata"), dict)
                                else {}
                            ),
                        },
                    )
            elif event_name in {"response.incomplete", "response.failed"}:
                finish_reason = _xai_finish_reason(event_name)

    if tool_buffers:
        finish_reason = "tool_calls"
        yield from _complete_openai_tools(tool_buffers, emitted_tools, force=True)
    elif status == "incomplete" and finish_reason == "stop":
        finish_reason = "length"

    output_text = "".join(content_parts)
    reasoning_text = "".join(reasoning_parts)
    blocks: list[dict[str, Any]] = []
    if reasoning_text:
        blocks.append({"type": "reasoning", "text": reasoning_text})
    if output_text:
        blocks.append({"type": "text", "text": output_text})
    usage_details = _xai_usage_details(usage)
    return NormalizedResponse(
        request_id=response_id,
        model=model,
        finish_reason=finish_reason,
        output_text=output_text,
        content_blocks=tuple(blocks),
        tool_calls=tuple(_tool_call_from_buffer(item) for item in tool_buffers.values()),
        input_tokens=int(usage.get("input_tokens", 0) or 0),
        output_tokens=int(usage.get("output_tokens", 0) or 0),
        raw_response={
            "id": response_id,
            "model": model,
            "stream_chunks": raw_chunks,
        },
        usage_details=usage_details,
    )


def _xai_track_output_item(
    payload: dict[str, Any],
    tool_buffers: dict[int, dict[str, Any]],
    item_to_index: dict[str, int],
) -> None:
    item = payload.get("item")
    if not isinstance(item, dict) or item.get("type") != "function_call":
        return
    index = _int_or_none(payload.get("output_index"))
    if index is None:
        index = len(tool_buffers)
    item_id = str(item.get("id") or "")
    if item_id:
        item_to_index[item_id] = index
    buffer = tool_buffers.setdefault(
        index,
        {
            "id": None,
            "type": "function",
            "name": None,
            "arguments_text": "",
            "provider_metadata": {},
        },
    )
    if item.get("call_id") is not None:
        buffer["id"] = str(item["call_id"])
    if item.get("name") is not None:
        buffer["name"] = str(item["name"])
    if item.get("arguments") is not None:
        buffer["arguments_text"] = str(item["arguments"])
    provider_metadata = buffer.get("provider_metadata")
    if not isinstance(provider_metadata, dict):
        provider_metadata = {}
    if item_id:
        provider_metadata["item_id"] = item_id
    buffer["provider_metadata"] = provider_metadata


def _xai_tool_arguments_delta(
    payload: dict[str, Any],
    tool_buffers: dict[int, dict[str, Any]],
    item_to_index: dict[str, int],
) -> CompletionStreamEvent | None:
    item_id = str(payload.get("item_id") or "")
    index = item_to_index.get(item_id)
    if index is None:
        index = _int_or_none(payload.get("output_index"))
    if index is None:
        index = len(tool_buffers)
    buffer = tool_buffers.setdefault(
        index,
        {
            "id": None,
            "type": "function",
            "name": None,
            "arguments_text": "",
            "provider_metadata": {},
        },
    )
    if item_id:
        item_to_index[item_id] = index
        provider_metadata = buffer.get("provider_metadata")
        if not isinstance(provider_metadata, dict):
            provider_metadata = {}
        provider_metadata["item_id"] = item_id
        buffer["provider_metadata"] = provider_metadata
    delta = payload.get("delta")
    if isinstance(delta, str) and delta:
        buffer["arguments_text"] = str(buffer.get("arguments_text", "")) + delta
    return CompletionStreamEvent(
        event="tool_call.delta",
        data={
            "tool_call_index": index,
            "name": buffer.get("name"),
            "arguments_delta": delta or "",
        },
    )


def _xai_tool_arguments_done(
    payload: dict[str, Any],
    tool_buffers: dict[int, dict[str, Any]],
    item_to_index: dict[str, int],
) -> None:
    item_id = str(payload.get("item_id") or "")
    index = item_to_index.get(item_id)
    if index is None:
        index = _int_or_none(payload.get("output_index"))
    if index is None:
        return
    buffer = tool_buffers.setdefault(
        index,
        {"id": None, "type": "function", "name": None, "arguments_text": ""},
    )
    arguments = payload.get("arguments")
    if isinstance(arguments, str):
        buffer["arguments_text"] = arguments


def _xai_output_item_done(
    payload: dict[str, Any],
    tool_buffers: dict[int, dict[str, Any]],
    item_to_index: dict[str, int],
) -> int | None:
    item = payload.get("item")
    if not isinstance(item, dict) or item.get("type") != "function_call":
        return None
    item_id = str(item.get("id") or "")
    index = item_to_index.get(item_id)
    if index is None:
        index = _int_or_none(payload.get("output_index"))
    if index is None:
        index = len(tool_buffers)
    item_to_index[item_id] = index
    buffer = tool_buffers.setdefault(
        index,
        {
            "id": None,
            "type": "function",
            "name": None,
            "arguments_text": "",
            "provider_metadata": {},
        },
    )
    if item.get("call_id") is not None:
        buffer["id"] = str(item["call_id"])
    if item.get("name") is not None:
        buffer["name"] = str(item["name"])
    if item.get("arguments") is not None:
        buffer["arguments_text"] = str(item["arguments"])
    provider_metadata = buffer.get("provider_metadata")
    if not isinstance(provider_metadata, dict):
        provider_metadata = {}
    if item_id:
        provider_metadata["item_id"] = item_id
    buffer["provider_metadata"] = provider_metadata
    return index


def _xai_usage_event_data(usage: dict[str, Any]) -> dict[str, Any]:
    details = usage.get("input_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    input_tokens = _int_or_none(usage.get("input_tokens"))
    return {
        "input_tokens": input_tokens,
        "total_input_tokens": input_tokens,
        "output_tokens": _int_or_none(usage.get("output_tokens")),
        "cached_input_tokens": _int_or_none(cached),
        "cache_miss_tokens": None,
        "cache_write_tokens": None,
        "uncached_input_tokens": None,
    }


def _xai_usage_details(usage: dict[str, Any]) -> dict[str, Any]:
    details: dict[str, Any] = {}
    input_tokens = _int_or_none(usage.get("input_tokens"))
    if input_tokens is not None:
        details["total_input_tokens"] = input_tokens
    input_details = usage.get("input_tokens_details")
    if isinstance(input_details, dict) and input_details.get("cached_tokens") is not None:
        cached_tokens = _int_or_none(input_details.get("cached_tokens"))
        if cached_tokens is not None:
            details["cached_input_tokens"] = cached_tokens
            details["input_tokens_details"] = dict(input_details)
    output_details = usage.get("output_tokens_details")
    if isinstance(output_details, dict) and output_details.get("reasoning_tokens") is not None:
        details["reasoning_tokens"] = int(output_details.get("reasoning_tokens") or 0)
    return details


def _xai_finish_reason(value: str) -> str:
    return {
        "max_output_tokens": "length",
        "response.incomplete": "length",
        "response.failed": "provider_error",
    }.get(value, "stop")
