# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gemini GenerateContent and Decisions (Google Generative Language) transport and helpers."""

from __future__ import annotations

from ..errors import PreDispatchValidationError, MalformedProviderResponseError, RequestValidationError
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
from urllib.parse import urlencode, urlparse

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
    ContentFilterError,
    LLMProvider,
    ModelNotFoundError,
    ProviderError,
    RateLimitError,
)

from llmkit.transports.shared import *  # noqa: F401,F403
from llmkit import transports as _rt

__all__ = [
    "GEMINI_GENERATION_CONFIG_KEYS",
    "GEMINI_TOP_LEVEL_EXTRA_KEYS",
    "GeminiDirectRestTransport",
    "fetch_gemini_models",
    "_stream_gemini_generate_content",
    "_parse_gemini_response",
    "_gemini_usage",
    "_gemini_usage_event_data",
    "_normalize_gemini_finish_reason",
    "_gemini_role",
    "_gemini_image_url_part",
    "_gemini_inline_image_media",
    "_gemini_function_declarations",
    "_gemini_function_call_part",
    "_gemini_tool_config",
    "_gemini_top_level_key",
]

GEMINI_GENERATION_CONFIG_KEYS = {
    "candidate_count": "candidateCount",
    "candidateCount": "candidateCount",
    "max_output_tokens": "maxOutputTokens",
    "maxOutputTokens": "maxOutputTokens",
    "presence_penalty": "presencePenalty",
    "presencePenalty": "presencePenalty",
    "frequency_penalty": "frequencyPenalty",
    "frequencyPenalty": "frequencyPenalty",
    "response_mime_type": "responseMimeType",
    "responseMimeType": "responseMimeType",
    "response_schema": "responseSchema",
    "responseSchema": "responseSchema",
    "seed": "seed",
    "stop": "stopSequences",
    "stop_sequences": "stopSequences",
    "stopSequences": "stopSequences",
    "thinking_config": "thinkingConfig",
    "thinkingConfig": "thinkingConfig",
    "top_k": "topK",
    "topK": "topK",
    "top_p": "topP",
    "topP": "topP",
}
GEMINI_TOP_LEVEL_EXTRA_KEYS = {
    "cachedContent",
    "cached_content",
    "safetySettings",
    "safety_settings",
    "serviceTier",
    "service_tier",
    "store",
    "toolConfig",
    "tool_config",
}


class GeminiDirectRestTransport:
    """Transport for Google Gemini's direct Generative Language REST API."""

    @staticmethod
    def smoke_probe(endpoint: ProviderEndpoint) -> dict[str, Any] | None:
        if endpoint.protocol != "gemini-decisions":
            return None
        return {"messages": [
            {"role": "system", "content": json.dumps({
                "https": {"type": "noul", "instructions": "Does this URL use HTTPS?"}
            })},
            {"role": "user", "content": endpoint.base_url},
        ]}

    @staticmethod
    def validate_request(endpoint: ProviderEndpoint, request: CompletionRequest) -> None:
        if endpoint.protocol == "gemini-decisions":
            _decision_payload(endpoint, request)

    def complete(
        self,
        endpoint: ProviderEndpoint,
        request: CompletionRequest,
        *,
        api_key: str,
        runtime_headers: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> NormalizedResponse:
        headers = self._headers(api_key, runtime_headers)
        if endpoint.protocol == "gemini-decisions":
            payload = _decision_payload(endpoint, request)
            questions = payload["questions"]
            url = endpoint.base_url.rstrip("/") + "/decisions"
            _rt._log_provider_request(
                provider=endpoint.provider_id, model=request.model, transport_type=endpoint.protocol,
                api_surface="gemini_decisions", url=url, auth_present=bool(api_key),
                messages=payload["input"], body=payload,
            )
            try:
                data = _rt._request_json(
                    "POST", url, headers=headers, body=payload, timeout=timeout, provider=endpoint.provider_id,
                    auth_error_statuses=endpoint.auth_error_statuses,
                    api_key_400_is_auth=endpoint.auth_error_on_api_key_400,
                )
            except ProviderError as exc:
                if exc.status_code == 400:
                    _check_decision_error(exc)
                raise
            return _decision_response(data, request.model, questions)
        payload, token_policy_metadata = self._build_payload(endpoint, request)
        url = self._url(endpoint, request.model, "generateContent")
        verify_wire_tools(endpoint, request, payload)
        _rt._log_provider_request(
            provider=endpoint.provider_id,
            model=request.model,
            transport_type=endpoint.protocol,
            api_surface="gemini_generate_content",
            url=url,
            auth_present=bool(api_key),
            messages=payload["contents"],
            body=payload,
        )
        data = _rt._request_json(
            "POST",
            url,
            headers=headers,
            body=payload,
            timeout=timeout,
            provider=endpoint.provider_id,
            auth_error_statuses=endpoint.auth_error_statuses,
            api_key_400_is_auth=endpoint.auth_error_on_api_key_400,
        )
        response = self._parse_response(data, request.model)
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
        if endpoint.protocol == "gemini-decisions":
            raise PreDispatchValidationError("Decisions requires simulated streaming")
        headers = self._headers(api_key, runtime_headers)
        payload, token_policy_metadata = self._build_payload(endpoint, request)
        url = self._url(endpoint, request.model, "streamGenerateContent", query="alt=sse")
        verify_wire_tools(endpoint, request, payload)
        _rt._log_provider_request(
            provider=endpoint.provider_id,
            model=request.model,
            transport_type=endpoint.protocol,
            api_surface="gemini_stream_generate_content",
            url=url,
            auth_present=bool(api_key),
            messages=payload["contents"],
            body=payload,
        )
        response = yield from _stream_gemini_generate_content(
            "POST",
            url,
            headers=headers,
            body=payload,
            timeout=timeout,
            provider=endpoint.provider_id,
            fallback_model=request.model,
            auth_error_statuses=endpoint.auth_error_statuses,
            api_key_400_is_auth=endpoint.auth_error_on_api_key_400,
        )
        return _with_transport_decision_metadata(
            response,
            warnings=(),
            mode=None,
            metadata=token_policy_metadata,
        )

    def _headers(
        self,
        api_key: str,
        runtime_headers: dict[str, str] | None,
    ) -> dict[str, str]:
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        if runtime_headers:
            headers.update(runtime_headers)
        return headers

    def _url(
        self,
        endpoint: ProviderEndpoint,
        model_id: str,
        method: str,
        *,
        query: str | None = None,
    ) -> str:
        model = model_id if model_id.startswith("models/") else f"models/{model_id}"
        url = f"{endpoint.base_url.rstrip('/')}/{model}:{method}"
        return f"{url}?{query}" if query else url

    def _build_payload(
        self,
        endpoint: ProviderEndpoint,
        request: CompletionRequest,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        request = prepare_options(endpoint, request)
        system_parts: list[dict[str, Any]] = []
        contents: list[dict[str, Any]] = []
        for message in request.messages:
            content = self._format_content(message)
            if message.role == "system":
                system_parts.extend(content["parts"])
            else:
                contents.append(content)

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        generation_config, token_policy_metadata = self._generation_config(endpoint, request)
        if generation_config:
            payload["generationConfig"] = generation_config
        if request.tools:
            declarations = _gemini_function_declarations(request.tools)
            if declarations:
                payload["tools"] = [{"function_declarations": declarations}]
        tool_config = _gemini_tool_config(request.tool_choice)
        if tool_config:
            payload["toolConfig"] = tool_config

        for key, value in (request.extra_body or {}).items():
            if key == "generationConfig" and isinstance(value, dict):
                payload.setdefault("generationConfig", {}).update(value)
            elif key == "tools":
                payload[key] = value
            elif key in GEMINI_TOP_LEVEL_EXTRA_KEYS:
                payload[_gemini_top_level_key(key)] = value
        return payload, token_policy_metadata

    def _generation_config(
        self,
        endpoint: ProviderEndpoint,
        request: CompletionRequest,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        config: dict[str, Any] = {}
        if request.max_tokens is not None:
            config["maxOutputTokens"] = request.max_tokens
        if request.temperature is not None:
            config["temperature"] = request.temperature
        if request.json_mode:
            config["responseMimeType"] = "application/json"
        for key, value in (request.extra_body or {}).items():
            target = GEMINI_GENERATION_CONFIG_KEYS.get(key)
            if target is not None and value is not None:
                config[target] = value
        token_payload: dict[str, Any] = {"model": request.model}
        if "maxOutputTokens" in config:
            token_payload["max_tokens"] = config["maxOutputTokens"]
        adjusted_tokens, token_policy_metadata = _apply_output_token_payload_policy(
            endpoint,
            request,
            token_payload,
            required=False,
        )
        if "max_tokens" in adjusted_tokens:
            config["maxOutputTokens"] = adjusted_tokens["max_tokens"]
        return config, token_policy_metadata

    def _format_content(self, message: Any) -> dict[str, Any]:
        if not hasattr(message, "role") or not hasattr(message, "content"):
            raise TypeError("message must be an LLMMessage-like object")
        role = _gemini_role(message.role)
        if message.role == "tool":
            return {"role": role, "parts": [self._format_tool_result(message)]}

        parts = self._format_parts(message.content)
        tool_calls = getattr(message, "tool_calls", None)
        if isinstance(tool_calls, list):
            for tool_call in tool_calls:
                part = _gemini_function_call_part(tool_call)
                if part is not None:
                    parts.append(part)
        return {"role": role, "parts": parts}

    def _format_parts(self, content: Any) -> list[dict[str, Any]]:
        if isinstance(content, str):
            return [{"text": content}]
        parts: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                parts.append({"text": str(block)})
                continue
            block_type = block.get("type")
            if block_type == "text":
                parts.append({"text": str(block.get("text", ""))})
            elif block_type == "image":
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": str(block.get("media_type", "image/png")),
                            "data": str(block.get("data", "")),
                        }
                    }
                )
            elif block_type == "image_url":
                parts.append(_gemini_image_url_part(block))
            else:
                parts.append(dict(block))
        return parts

    def _format_tool_result(self, message: Any) -> dict[str, Any]:
        name = getattr(message, "name", None) or getattr(message, "tool_call_id", None) or "tool"
        content = getattr(message, "content", "")
        response = _parse_arguments(content) if isinstance(content, str) else content
        if not isinstance(response, dict):
            response = {"result": response}
        return {"functionResponse": {"name": str(name), "response": response}}

    def _parse_response(
        self,
        data: dict[str, Any],
        fallback_model: str,
    ) -> NormalizedResponse:
        return _parse_gemini_response(data, fallback_model)


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise RequestValidationError("Duplicate JSON field in system message")
    return values


def _decision_payload(endpoint: ProviderEndpoint, request: CompletionRequest) -> dict[str, Any]:
    if endpoint.model_by_id(request.model) is None:
        raise RequestValidationError("Unknown decision model")
    if request.tools or request.tool_choice is not None:
        raise PreDispatchValidationError("Decisions accepts no tools")
    if (request.max_tokens not in (None, 1) or request.temperature is not None
            or request.extra_body or request.json_mode):
        raise RequestValidationError("Unsupported generation options for Decisions")
    messages = request.messages
    if not messages or messages[0].role != "system" or not isinstance(messages[0].content, str):
        raise RequestValidationError("Expected a leading JSON system message")
    if messages[0].tool_calls or messages[0].tool_call_id:
        raise RequestValidationError("Tool history is unsupported")
    try:
        questions = json.loads(messages[0].content, object_pairs_hook=_unique_fields)
        # Reject non-finite numbers and lone surrogates before HTTP serialization.
        json.dumps(questions, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise RequestValidationError("Invalid system message JSON") from exc
    if not isinstance(questions, dict) or not questions:
        raise RequestValidationError("Expected a nonempty questions object")
    for key, entry in questions.items():
        if not key or not isinstance(entry, dict):
            raise RequestValidationError("Expected named question objects")
        if not isinstance(entry.get("type"), str) or not entry["type"]:
            raise RequestValidationError("Missing question type")
        if not isinstance(entry.get("instructions"), (str, dict, list)) or not entry["instructions"]:
            raise RequestValidationError("Expected question instructions")
    return {"model": request.model, "questions": questions, "input": _decision_input(messages[1:])}


def _decision_input(messages: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Preserve block order. Decisions has no privileged message roles."""
    parts = []
    evidence = False
    for i, message in enumerate(messages):
        if message.tool_calls or message.tool_call_id or message.role not in (
            "user", "assistant"
        ):
            raise RequestValidationError("Unsupported Decisions message role or tool history")
        if len(messages) > 1 or message.role != "user":
            prefix = "\n\n" if i else ""
            parts.append({"type": "text", "text": f"{prefix}{message.role}:\n"})
        blocks = message.content
        if isinstance(blocks, str):
            blocks = [{"type": "text", "text": blocks}]
        for block in blocks:
            kind = block.get("type")
            if kind == "text" and isinstance(block.get("text"), str):
                if block["text"]:
                    evidence |= message.role == "user" and bool(block["text"].strip())
                    parts.append({"type": "text", "text": block["text"]})
                continue
            if kind == "image_url":
                resolution = block.get("resolution")
                kind = "image"
                if block.get("mime_type"):
                    block = dict(block, media_type=block["mime_type"])
                block = next(iter(_gemini_image_url_part(block).values()))
                if resolution is not None:
                    block["resolution"] = resolution
            if kind not in {"image", "audio", "video", "document"}:
                raise RequestValidationError("Unsupported Decisions content block")
            mime = block.get("mime_type") or block.get("media_type")
            data = block.get("data")
            uri = block.get("uri") or block.get("file_uri")
            if not isinstance(mime, str) or not mime or bool(data) == bool(uri):
                raise RequestValidationError("Media requires MIME type and either data or URI")
            part = {"type": kind, "mime_type": mime, "data" if data else "uri": data or uri}
            if "resolution" in block:
                resolution = block["resolution"]
                if kind == "audio" or not (
                    resolution in ("low", "medium", "high")
                    or (kind == "image" and resolution == "ultra_high")
                ):
                    raise RequestValidationError("Invalid resolution for media type")
                part["resolution"] = resolution
            if "processing" in block:
                part["processing"] = block["processing"]
            if kind == "audio":
                for field in ("channels", "sample_rate"):
                    if field in block:
                        if mime.lower() != "audio/l16":
                            raise RequestValidationError("channels and sample_rate require audio/l16")
                        if type(block[field]) is not int or block[field] <= 0:
                            raise RequestValidationError("Expected positive integer audio parameters")
                        part[field] = block[field]
            if kind == "video" and "name" in block:
                if not isinstance(block["name"], str):
                    raise RequestValidationError("Invalid video name")
                part["name"] = block["name"]
            if not isinstance(data or uri, str) or not (data or uri).strip():
                raise RequestValidationError("Invalid media data or URI")
            evidence |= message.role == "user"
            parts.append(part)
    if not evidence:
        raise RequestValidationError("Missing shared input")
    return parts


def _check_decision_error(exc: ProviderError) -> None:
    try:
        body = json.loads(exc.details or "")
    except (ValueError, TypeError):
        return
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and error.get("code") in (
        "safety", "blocklist", "prohibited_content", "image_safety", "content_blocked"
    ):
        blocked = ContentFilterError(exc.provider, details=exc.details)
        blocked.status_code = exc.status_code
        raise blocked from exc


def _decision_response(data: dict[str, Any], model: str, questions: dict[str, Any]) -> NormalizedResponse:
    if not isinstance(data, dict):
        raise MalformedProviderResponseError("Invalid Decisions response")
    usage = data.get("usage")
    valid_usage = isinstance(usage, dict) and all(
        type(usage.get(k)) is int and usage[k] >= 0
        for k in ("total_input_tokens", "total_output_tokens", "total_tokens")
    ) and usage["total_output_tokens"] == 0 and usage["total_tokens"] == usage["total_input_tokens"]
    try:
        feedback = data.get("prompt_feedback")
        if isinstance(feedback, dict) and feedback.get("block_reason"):
            raise ContentFilterError("gemini", details=json.dumps({
                "code": feedback["block_reason"], "prompt_feedback": feedback,
            }))
        if not valid_usage:
            raise MalformedProviderResponseError("Invalid Decisions usage")
        answers = data.get("answers")
        if not isinstance(answers, dict) or answers.keys() != questions.keys():
            raise MalformedProviderResponseError("Mismatched decision identifiers")
        if any(not isinstance(answer, dict) or not answer for answer in answers.values()):
            raise MalformedProviderResponseError("Expected nonempty decision answer objects")
        try:
            text = json.dumps(answers, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            text.encode("utf-8")
        except (ValueError, RecursionError) as exc:
            raise MalformedProviderResponseError("Invalid decision answer JSON") from exc
    except (ContentFilterError, MalformedProviderResponseError) as exc:
        if valid_usage:
            exc.reported_usage = {
                "input_tokens": usage["total_input_tokens"],
                "output_tokens": usage["total_output_tokens"],
                "usage_details": dict(usage),
            }
        raise
    return NormalizedResponse(
        model=model, request_id=data.get("response_id"), finish_reason="stop",
        output_text=text, content_blocks=({"type": "text", "text": text},), tool_calls=(),
        input_tokens=usage["total_input_tokens"], output_tokens=usage["total_output_tokens"],
        raw_response=data, usage_details=dict(usage),
    )


def fetch_gemini_models(
    *,
    base_url: str,
    api_key: str,
    timeout: float = 30.0,
    auth_error_statuses: tuple[int, ...] = (401,),
    api_key_400_is_auth: bool = False,
    static_models: tuple[EndpointModel, ...] = (),
    endpoint: ProviderEndpoint | None = None,
) -> tuple[EndpointModel, ...]:
    """Fetch Gemini inventory and overlay it onto compatible static rows.

    The provider inventory contains embeddings, image/video generation, audio,
    realtime, and other protocol-specific identities.  When ``static_models``
    is supplied it is the compatibility boundary for this text/tool transport;
    live data refreshes names and limits without silently admitting a model that
    this transport cannot serve.
    """
    url = f"{base_url.rstrip('/')}/models"
    rows = []
    seen: set[str] = set()
    token = None
    while True:
        page = _rt._request_json(
            "GET",
            url if token is None else url + "?" + urlencode({"pageToken": token}),
            headers={"x-goog-api-key": api_key},
            body=None,
            timeout=timeout,
            provider="gemini",
            auth_error_statuses=auth_error_statuses,
            api_key_400_is_auth=api_key_400_is_auth,
        )
        if not isinstance(page.get("models"), list):
            raise ValueError("Malformed Gemini model page")
        rows.extend(page["models"])
        token = page.get("nextPageToken")
        if not token:
            break
        if not isinstance(token, str) or token in seen or len(seen) >= 100:
            raise ValueError("Invalid or cyclic Gemini pagination")
        seen.add(token)

    method = endpoint.metadata.get("standard_method") if endpoint else None
    decisions = method == "createDecision"
    supported = {"createDecision"} if decisions else {"generateContent", "streamGenerateContent"}
    live_rows: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw_name = row.get("name")
        if not isinstance(raw_name, str) or not raw_name:
            continue
        model_id = raw_name.removeprefix("models/")
        methods = row.get("supportedGenerationMethods", [])
        if not isinstance(methods, list):
            methods = []
        method_set = {str(method) for method in methods}
        if not (supported & method_set):
            continue

        live_rows[model_id] = row

    if static_models:
        models: list[EndpointModel] = []
        for model in static_models:
            row = live_rows.get(model.id)
            if row is None:
                continue
            methods = row.get("supportedGenerationMethods", [])
            method_set = {str(method) for method in methods} if isinstance(methods, list) else set()
            input_limit = _int_or_none(row.get("inputTokenLimit"))
            output_limit = 1 if decisions else _int_or_none(row.get("outputTokenLimit"))
            models.append(
                replace(
                    model,
                    display_name=str(row.get("displayName") or model.display_name),
                    context_window_tokens=input_limit or model.context_window_tokens,
                    max_output_tokens=output_limit or model.max_output_tokens,
                    default_output_tokens=(
                        min(model.default_output_tokens, output_limit)
                        if output_limit and model.default_output_tokens
                        else model.default_output_tokens
                    ),
                    metadata={
                        **model.metadata,
                        "raw_name": row.get("name"),
                        "version": row.get("version"),
                        "supported_generation_methods": sorted(method_set),
                        "description": row.get("description"),
                        "source": "live_gemini_models_endpoint_static_overlay",
                    },
                )
            )
        return tuple(models)

    models = []
    for model_id in sorted(live_rows):
        row = live_rows[model_id]
        methods = row.get("supportedGenerationMethods", [])
        method_set = {str(method) for method in methods} if isinstance(methods, list) else set()

        # ``streamGenerateContent`` is the streaming form of generateContent,
        # even when the inventory reports only the latter method.
        capabilities = ["chat", "streaming"]
        if "embedContent" in method_set:
            capabilities.append("embedding")
        lower_id = model_id.lower()
        if "2.5" in lower_id or "3" in lower_id:
            capabilities.append("reasoning")
        if "image" in lower_id or "vision" in lower_id or "gemini" in lower_id:
            capabilities.append("vision")
        if "generateContent" in method_set:
            capabilities.extend(["json", "tool_use"])

        input_limit = _int_or_none(row.get("inputTokenLimit"))
        output_limit = _int_or_none(row.get("outputTokenLimit"))
        models.append(
            EndpointModel(
                id=model_id,
                display_name=str(row.get("displayName") or model_id),
                context_window_tokens=input_limit,
                max_output_tokens=output_limit,
                default_output_tokens=min(8_192, output_limit) if output_limit else 8_192,
                capabilities=tuple(capabilities),
                notes="Live Gemini Generative Language catalog entry.",
                metadata={
                    "raw_name": raw_name,
                    "version": row.get("version"),
                    "supported_generation_methods": sorted(method_set),
                    "description": row.get("description"),
                    "source": "live_gemini_models_endpoint",
                },
            )
        )

    return tuple(models)


def _stream_gemini_generate_content(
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
) -> Any:
    raw_chunks: list[dict[str, Any]] = []
    content_parts: list[str] = []
    content_length = 0
    blocks: list[dict[str, Any]] = []
    tool_buffers: dict[int, dict[str, Any]] = {}
    emitted_tools: set[int] = set()
    response_id: str | None = None
    finish_reason = "stop"
    usage: dict[str, Any] = {}
    model_version: str | None = None

    with _rt._client_stream(
        "gemini", method, url, headers=headers, body=body, timeout=timeout
    ) as response:
        _raise_for_status(
            response,
            provider,
            auth_error_statuses=auth_error_statuses,
            api_key_400_is_auth=api_key_400_is_auth,
        )
        for payload in _rt._iter_sse_json(response):
            if payload is None:
                break
            raw_chunks.append(payload)
            if payload.get("responseId") is not None:
                response_id = str(payload.get("responseId"))
            if payload.get("modelVersion") is not None:
                model_version = str(payload.get("modelVersion"))
            if isinstance(payload.get("usageMetadata"), dict):
                usage = dict(payload["usageMetadata"])
                yield CompletionStreamEvent(
                    event="usage.update",
                    data=_gemini_usage_event_data(usage),
                )

            candidates = payload.get("candidates")
            if not isinstance(candidates, list):
                continue
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                if candidate.get("finishReason") is not None:
                    finish_reason = str(candidate.get("finishReason"))
                content = candidate.get("content")
                if not isinstance(content, dict):
                    continue
                parts = content.get("parts")
                if not isinstance(parts, list):
                    continue
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    text = part.get("text")
                    if isinstance(text, str) and text:
                        if part.get("thought") is True:
                            blocks.append({"type": "reasoning", "text": text})
                            yield CompletionStreamEvent(
                                event="reasoning.delta",
                                data={"delta": text},
                            )
                        else:
                            content_parts.append(text)
                            content_length += len(text)
                            yield CompletionStreamEvent(
                                event="content.delta",
                                data={
                                    "delta": text,
                                    "accumulated_length": content_length,
                                },
                            )
                    function_call = part.get("functionCall", part.get("function_call"))
                    if isinstance(function_call, dict):
                        # Gemini functionCall parts carry no id and are complete
                        # within a single chunk, but the within-chunk part index
                        # is not stable across chunks. Append a fresh, stream-
                        # stable buffer index for every functionCall part so
                        # parallel calls split across chunks never collide.
                        index = len(tool_buffers)
                        buffer = tool_buffers.setdefault(
                            index,
                            {"id": None, "name": None, "arguments": {}},
                        )
                        if function_call.get("id") is not None:
                            buffer["id"] = str(function_call["id"])
                        if function_call.get("name") is not None:
                            buffer["name"] = str(function_call["name"])
                        if isinstance(function_call.get("args"), dict):
                            buffer["arguments"] = dict(function_call["args"])
                        thought_signature = part.get("thoughtSignature") or part.get(
                            "thought_signature"
                        )
                        if thought_signature is not None:
                            provider_metadata = buffer.get("provider_metadata")
                            if not isinstance(provider_metadata, dict):
                                provider_metadata = {}
                            provider_metadata["thought_signature"] = str(thought_signature)
                            buffer["provider_metadata"] = provider_metadata
                        yield CompletionStreamEvent(
                            event="tool_call.delta",
                            data={
                                "tool_call_index": index,
                                "name": buffer.get("name"),
                                "arguments_delta": json.dumps(
                                    buffer.get("arguments", {}),
                                    sort_keys=True,
                                    separators=(",", ":"),
                                ),
                            },
                        )

                force_tools = finish_reason in {"STOP", "MAX_TOKENS", "SAFETY", "OTHER"}
                yield from _complete_openai_tools(
                    tool_buffers,
                    emitted_tools,
                    force=force_tools,
                )

    output_text = "".join(content_parts)
    if output_text:
        blocks.append({"type": "text", "text": output_text})
    input_tokens, output_tokens, usage_details = _gemini_usage(usage)
    normalized_finish_reason = _normalize_gemini_finish_reason(finish_reason)
    if tool_buffers and normalized_finish_reason == "stop":
        # Gemini reports finishReason "STOP" even for pure tool-call turns; match
        # the Codex/OpenAI/Anthropic transports and surface "tool_calls".
        normalized_finish_reason = "tool_calls"
    return NormalizedResponse(
        request_id=response_id,
        model=fallback_model,
        finish_reason=normalized_finish_reason,
        output_text=output_text,
        content_blocks=tuple(blocks),
        tool_calls=tuple(_tool_call_from_buffer(item) for item in tool_buffers.values()),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        raw_response={
            "id": response_id,
            "model": fallback_model,
            "modelVersion": model_version,
            "stream_chunks": raw_chunks,
        },
        usage_details=usage_details,
        system_fingerprint=model_version,
    )


def _parse_gemini_response(data: dict[str, Any], fallback_model: str) -> NormalizedResponse:
    candidates = data.get("candidates")
    candidate: dict[str, Any] = {}
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
        candidate = candidates[0]

    blocks: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    media: list[dict[str, Any]] = []
    output_parts: list[str] = []
    content = candidate.get("content")
    if isinstance(content, dict) and isinstance(content.get("parts"), list):
        for part in content["parts"]:
            if not isinstance(part, dict):
                continue
            text = part.get("text")
            if isinstance(text, str) and text:
                if part.get("thought") is True:
                    blocks.append({"type": "reasoning", "text": text})
                else:
                    blocks.append({"type": "text", "text": text})
                    output_parts.append(text)
            image_media = _gemini_inline_image_media(part)
            if image_media is not None:
                media.append(image_media)
            function_call = part.get("functionCall", part.get("function_call"))
            if isinstance(function_call, dict):
                tool_call_id = function_call.get("id") or part.get("id")
                provider_metadata: dict[str, Any] = {}
                thought_signature = part.get("thoughtSignature") or part.get("thought_signature")
                if thought_signature is not None:
                    provider_metadata["thought_signature"] = str(thought_signature)
                tool_calls.append(
                    {
                        "id": str(tool_call_id) if tool_call_id is not None else None,
                        "type": "function",
                        "name": function_call.get("name"),
                        "arguments": (
                            dict(function_call.get("args"))
                            if isinstance(function_call.get("args"), dict)
                            else {}
                        ),
                        **({"provider_metadata": provider_metadata} if provider_metadata else {}),
                    }
                )

    usage = data.get("usageMetadata")
    if not isinstance(usage, dict):
        usage = {}
    input_tokens, output_tokens, usage_details = _gemini_usage(usage)
    model_version = str(data["modelVersion"]) if data.get("modelVersion") is not None else None
    return NormalizedResponse(
        request_id=str(data["responseId"]) if data.get("responseId") is not None else None,
        model=fallback_model,
        finish_reason=_normalize_gemini_finish_reason(candidate.get("finishReason", "STOP")),
        output_text="".join(output_parts),
        content_blocks=tuple(blocks),
        tool_calls=tuple(tool_calls),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        raw_response=data,
        usage_details=usage_details,
        system_fingerprint=model_version,
        media=tuple(media),
    )


def _gemini_usage(usage: dict[str, Any]) -> tuple[int, int, dict[str, Any]]:
    input_tokens = int(usage.get("promptTokenCount", 0) or 0)
    output_tokens = int(usage.get("candidatesTokenCount", 0) or 0)
    details: dict[str, Any] = {}
    cached = _int_or_none(usage.get("cachedContentTokenCount"))
    if cached is not None:
        details["cached_input_tokens"] = cached
    thoughts = _int_or_none(usage.get("thoughtsTokenCount"))
    if thoughts is not None:
        details["reasoning_tokens"] = thoughts
    total = _int_or_none(usage.get("totalTokenCount"))
    if total is not None:
        details["total_tokens"] = total
    tool_tokens = _int_or_none(usage.get("toolUsePromptTokenCount"))
    if tool_tokens is not None:
        details["tool_use_prompt_tokens"] = tool_tokens
    for field in (
        "promptTokensDetails",
        "cacheTokensDetails",
        "candidatesTokensDetails",
        "toolUsePromptTokensDetails",
    ):
        if isinstance(usage.get(field), list):
            details[field] = usage[field]
    return input_tokens, output_tokens, details


def _gemini_usage_event_data(usage: dict[str, Any]) -> dict[str, Any]:
    input_tokens, output_tokens, details = _gemini_usage(usage)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": details.get("cached_input_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
    }


def _normalize_gemini_finish_reason(value: Any) -> str:
    raw = str(value or "STOP")
    return {
        "STOP": "stop",
        "MAX_TOKENS": "length",
        "SAFETY": "content_filter",
        "RECITATION": "content_filter",
        "PROHIBITED_CONTENT": "content_filter",
        "SPII": "content_filter",
        "MALFORMED_FUNCTION_CALL": "tool_calls",
        "UNEXPECTED_TOOL_CALL": "tool_calls",
        "OTHER": "other",
        "FINISH_REASON_UNSPECIFIED": "stop",
    }.get(raw.upper(), raw.lower())


def _gemini_role(role: str) -> str:
    if role == "assistant":
        return "model"
    if role == "tool":
        return "user"
    if role == "system":
        return "user"
    return role


def _gemini_image_url_part(block: dict[str, Any]) -> dict[str, Any]:
    raw_url = block.get("url", block.get("image_url", ""))
    if isinstance(raw_url, dict):
        raw_url = raw_url.get("url", "")
    url = str(raw_url)
    if url.startswith("data:"):
        header, separator, data = url.partition(",")
        media_type = header[5:].split(";", 1)[0] if separator else "image/png"
        return {"inline_data": {"mime_type": media_type or "image/png", "data": data}}
    return {
        "file_data": {
            "mime_type": str(block.get("media_type", "image/png")),
            "file_uri": url,
        }
    }


def _gemini_inline_image_media(part: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a Gemini ``inlineData`` image part into a media block.

    Gemini native image generation returns generated images as inline-data
    parts on ``generateContent`` candidates (see
    docs/reviews/2026-07-21-capability-evolution.md §2.5). This mirrors the
    inbound ``_format_parts`` image handling in reverse: a
    ``{"inlineData": {"mimeType": "image/png", "data": "<b64>"}}`` part becomes
    ``{"type": "image", "mime_type": "image/png",
    "source": {"kind": "base64", "data": "<b64>"}}``. Accepts both the REST
    camelCase (``inlineData``/``mimeType``) and snake_case (``inline_data``/
    ``mime_type``) spellings. Non-image parts return ``None`` so text/tool parsing
    is untouched and image-free responses stay byte-identical.
    """
    inline = part.get("inlineData", part.get("inline_data"))
    if not isinstance(inline, dict):
        return None
    data = inline.get("data")
    if not isinstance(data, str) or not data:
        return None
    mime_type = inline.get("mimeType", inline.get("mime_type"))
    if not isinstance(mime_type, str) or not mime_type:
        mime_type = "image/png"
    if not mime_type.startswith("image/"):
        # Only surface generated images here; other inline modalities (audio,
        # etc.) are out of scope for Phase A and stay on the raw response.
        return None
    return {
        "type": "image",
        "mime_type": mime_type,
        "source": {"kind": "base64", "data": data},
    }


def _gemini_function_declarations(
    tools: tuple[dict[str, Any], ...],
) -> list[dict[str, Any]]:
    declarations: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        existing = tool.get("function_declarations", tool.get("functionDeclarations"))
        if isinstance(existing, list):
            declarations.extend(dict(item) for item in existing if isinstance(item, dict))
            continue
        # Canonical descriptor (primary path post-parse): input_schema -> parameters.
        if isinstance(tool.get("input_schema"), dict) and isinstance(tool.get("name"), str):
            declarations.append(
                {
                    "name": tool["name"],
                    "description": str(tool.get("description") or ""),
                    "parameters": dict(tool["input_schema"]),
                }
            )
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
        declaration = {
            "name": name,
            "description": str(function.get("description") or ""),
            "parameters": dict(function["parameters"]),
        }
        declarations.append(declaration)
    return declarations


def _gemini_function_call_part(tool_call: Any) -> dict[str, Any] | None:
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
    function_call = {
        "name": name,
        "args": _parse_arguments(arguments),
    }
    tool_call_id = tool_call.get("id")
    if tool_call_id is not None:
        function_call["id"] = str(tool_call_id)

    part: dict[str, Any] = {
        "functionCall": {
            **function_call,
        }
    }
    provider_metadata = tool_call.get("provider_metadata")
    if isinstance(provider_metadata, dict):
        thought_signature = provider_metadata.get("thought_signature") or provider_metadata.get(
            "thoughtSignature"
        )
        if thought_signature is not None:
            part["thoughtSignature"] = str(thought_signature)
    return part


def _gemini_tool_config(tool_choice: str | dict[str, Any] | None) -> dict[str, Any]:
    if tool_choice is None:
        return {}
    if isinstance(tool_choice, dict):
        if isinstance(tool_choice.get("functionCallingConfig"), dict):
            return {"functionCallingConfig": dict(tool_choice["functionCallingConfig"])}
        if isinstance(tool_choice.get("function_calling_config"), dict):
            return {"functionCallingConfig": dict(tool_choice["function_calling_config"])}
        function = tool_choice.get("function")
        if tool_choice.get("type") == "function" and isinstance(function, dict):
            name = function.get("name")
            if isinstance(name, str) and name:
                return {
                    "functionCallingConfig": {
                        "mode": "ANY",
                        "allowedFunctionNames": [name],
                    }
                }
        return dict(tool_choice)

    choice = str(tool_choice)
    if choice == "auto":
        return {"functionCallingConfig": {"mode": "AUTO"}}
    if choice == "none":
        return {"functionCallingConfig": {"mode": "NONE"}}
    if choice in {"any", "required"}:
        return {"functionCallingConfig": {"mode": "ANY"}}
    return {
        "functionCallingConfig": {
            "mode": "ANY",
            "allowedFunctionNames": [choice],
        }
    }


def _gemini_top_level_key(key: str) -> str:
    return {
        "cached_content": "cachedContent",
        "safety_settings": "safetySettings",
        "service_tier": "serviceTier",
        "tool_config": "toolConfig",
    }.get(key, key)
