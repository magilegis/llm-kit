# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared transport infrastructure: retry policy, SSE parsing, request/response logging, output-token policy, and scalar helpers used across provider families."""

from __future__ import annotations

import json
import os
import random
import re
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from llmkit.codex_auth import load_codex_model_cache
from llmkit.output_limits import native_output_limit
from llmkit.errors import RequestValidationError
from llmkit.transports.clients import ClientPool, _family_for_provider
from llmkit._config import LLMKIT_DIR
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


__all__ = [
    'ANTHROPIC_VERSION',
    'DEFAULT_TIMEOUT',
    'TRANSPORT_REQUIRED_MAX_TOKENS',
    'TRANSPORT_RETRY_ATTEMPTS',
    'TRANSPORT_RETRY_BASE_SECONDS',
    'TRANSPORT_RETRY_CAP_SECONDS',
    'TRANSPORT_RATE_LIMIT_WAIT_CAP_SECONDS',
    'MidStreamDisconnectError',
    'transport_retry_attempts',
    'transport_retry_backoff_seconds',
    'is_pre_response_transport_error',
    'is_stream_disconnect_error',
    'PROVIDER_REQUEST_LOG_PATH',
    'THINK_BLOCK_RE',
    '_transport_required_max_tokens',
    '_apply_output_token_request_policy',
    '_apply_output_token_payload_policy',
    '_record_output_token_decision',
    '_append_metadata_item',
    '_with_transport_required_default',
    '_with_transport_decision_metadata',
    '_merge_llmkit_metadata',
    '_metadata_warnings',
    'install_client_pool',
    'current_client_pool',
    'close_client_pool',
    '_client_stream',
    '_iter_sse_json',
    '_iter_named_sse_json',
    '_complete_openai_tools',
    '_tool_call_from_buffer',
    '_parse_arguments',
    '_request_json',
    '_log_provider_request',
    '_summarize_messages',
    '_sanitize_provider_body',
    '_summarize_content',
    '_summarize_block',
    '_summarize_media_block',
    '_summarize_data_or_remote_url',
    '_raise_for_status',
    '_split_think_blocks',
    '_normalize_finish_reason',
    '_float_or_none',
    '_int_or_none',
    '_first_non_none',
]


ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_TIMEOUT = 300.0
# Deprecated import compatibility only; never used to invent a response cap.
TRANSPORT_REQUIRED_MAX_TOKENS: int | None = None


# --- Pooled, long-lived httpx clients ----------------------------------------
#
# Installed by the long-running server (``serve()`` in ``http.py``) so provider
# connections are reused across requests via HTTP keep-alive. When ``None``
# (unit tests, direct ``Service`` use) every call builds a fresh client,
# preserving the historical behavior AND the ``transports.httpx.Client``
# monkeypatch seam the test-suite relies on: the fallback constructs the client
# from the module-level ``httpx`` attribute, which is the same module object a
# test patches (``T.httpx.Client = FakeClient``).
_CLIENT_POOL: ClientPool | None = None


def install_client_pool(pool: ClientPool | None) -> None:
    """Install the process-wide pooled-client holder (called by ``serve()``)."""
    global _CLIENT_POOL
    _CLIENT_POOL = pool


def current_client_pool() -> ClientPool | None:
    """Return the installed pool, or ``None`` when running pool-less (tests)."""
    return _CLIENT_POOL


def close_client_pool() -> None:
    """Close and detach the installed pool; a no-op when none is installed."""
    global _CLIENT_POOL
    pool = _CLIENT_POOL
    _CLIENT_POOL = None
    if pool is not None:
        pool.close()


@contextmanager
def _client_stream(
    family: str,
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout: float,
) -> Iterator[httpx.Response]:
    """Open a streaming provider response, reusing a pooled client if installed.

    The response is always closed on exit (normal or exceptional). When no pool
    is installed we fall back to the original per-call ``httpx.Client`` built via
    the module attribute — the exact seam tests monkeypatch — and its
    ``client.stream(...)`` is called WITHOUT a per-request timeout so the
    ``FakeClient.stream(method, url, *, headers, json)`` doubles keep working.
    """
    pool = _CLIENT_POOL
    if pool is None:
        with (
            httpx.Client(timeout=timeout) as client,
            client.stream(method, url, headers=headers, json=body) as response,
        ):
            yield response
    else:
        client = pool.client_for(family)
        with client.stream(
            method, url, headers=headers, json=body, timeout=timeout
        ) as response:
            yield response

# --- Transport-level retry policy (pre-response transport errors only) -------
# llm-kit owns retries ONLY for failures that are provably pre-response, i.e.
# no request bytes reached the provider so a retry cannot double-bill an LLM
# POST. The downstream gateway separately retries structured retryable
# envelopes; we deliberately never retry provider-semantic errors here.
# Retry environment knobs do not set generation limits.
TRANSPORT_RETRY_ATTEMPTS = int(os.environ.get("LLMKIT_TRANSPORT_RETRY_ATTEMPTS", "3"))
TRANSPORT_RETRY_BASE_SECONDS = float(os.environ.get("LLMKIT_TRANSPORT_RETRY_BASE_SECONDS", "0.4"))
TRANSPORT_RETRY_CAP_SECONDS = 5.0
# One extra attempt after honoring a provider retry_after, capped so a hostile
# retry_after cannot pin a worker.
TRANSPORT_RATE_LIMIT_WAIT_CAP_SECONDS = 15.0


class MidStreamDisconnectError(httpx.TransportError):
    """A provider stream disconnected AFTER content deltas were already emitted.

    These are never retried (the tokens were streamed and billed); instead the
    partial usage accumulated so far is carried on the exception so the gateway
    can emit a faithful terminal ``stream.error`` rather than pretending the
    streamed-and-billed tokens never happened.
    """

    def __init__(
        self,
        message: str,
        *,
        partial_usage: dict[str, Any],
        content_delta_count: int,
        call_id: str,
        finish_reason: str = "disconnect",
    ) -> None:
        super().__init__(message)
        self.partial_usage = dict(partial_usage)
        self.content_delta_count = content_delta_count
        self.call_id = call_id
        self.finish_reason = finish_reason


def transport_retry_attempts() -> int:
    """Total number of provider-call attempts allowed (>= 1)."""
    return max(1, TRANSPORT_RETRY_ATTEMPTS)


def transport_retry_backoff_seconds(attempt_number: int) -> float:
    """Full-jitter exponential backoff before retry ``attempt_number`` (1-based)."""
    exponent = max(0, attempt_number - 1)
    ceiling = min(TRANSPORT_RETRY_CAP_SECONDS, TRANSPORT_RETRY_BASE_SECONDS * (2**exponent))
    if ceiling <= 0:
        return 0.0
    return random.uniform(0.0, ceiling)


def is_pre_response_transport_error(exc: BaseException) -> bool:
    """True only for connect-phase failures that are provably pre-response.

    TLS handshake failures surface as ``httpx.ConnectError``. Read-phase errors
    (``ReadError``/``RemoteProtocolError``/``ReadTimeout``) happen after the
    request was sent and are intentionally NOT retried here — on an LLM POST
    they carry a double-billing risk, so we classify conservatively.
    """
    return isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))


def is_stream_disconnect_error(exc: BaseException) -> bool:
    """True for a transport-level break in an already-flowing provider stream."""
    return isinstance(exc, httpx.TransportError)
# Default provider-request log location under the gateway state dir
# (~/.llmkit). Deployments that must write elsewhere (e.g. a
# dedicated log volume) set LLMKIT_PROVIDER_REQUEST_LOG_PATH, which is
# honored by the reader in _log_provider_request().
PROVIDER_REQUEST_LOG_PATH = LLMKIT_DIR / "logs" / "provider-requests.jsonl"
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def _transport_required_max_tokens(endpoint: ProviderEndpoint, model_id: str) -> int:
    model = endpoint.model_by_id(model_id)
    if model is not None and model.max_output_tokens and model.max_output_tokens > 0:
        return model.max_output_tokens
    raise RequestValidationError("This API requires max_tokens but the selected model's maximum is unknown; specify an explicit limit.")


def _apply_output_token_request_policy(
    endpoint: ProviderEndpoint,
    request: CompletionRequest,
    *,
    model_id: str | None = None,
    required: bool,
    required_reason: str | None = None,
) -> tuple[CompletionRequest, dict[str, Any]]:
    payload: dict[str, Any] = {}
    if request.max_tokens is not None:
        payload["max_tokens"] = request.max_tokens
    elif "max_tokens" in request.extra_body:
        payload["max_tokens"] = request.extra_body["max_tokens"]

    payload, metadata = _apply_output_token_payload_policy(
        endpoint,
        request,
        payload,
        model_id=model_id,
        required=required,
        required_reason=required_reason,
    )
    if "max_tokens" not in payload:
        return request, metadata
    adjusted = _int_or_none(payload.get("max_tokens"))
    if adjusted is None:
        return request, metadata
    return replace(request, max_tokens=adjusted), metadata


def _apply_output_token_payload_policy(
    endpoint: ProviderEndpoint,
    request: CompletionRequest,
    payload: dict[str, Any],
    *,
    model_id: str | None = None,
    required: bool,
    required_reason: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model_id = model_id or str(payload.get("model") or request.model)
    model = endpoint.model_by_id(model_id)
    if model and request.stream and model.metadata.get("stream_max_output_tokens"):
        ceiling = model.metadata["stream_max_output_tokens"]
        model = replace(model, max_output_tokens=min(model.max_output_tokens or ceiling, ceiling))
    adjusted = dict(payload)
    metadata: dict[str, Any] = {}
    authored = adjusted.get("max_tokens")
    if authored is not None and (type(authored) is not int or authored <= 0):
        raise RequestValidationError("max_tokens must be a positive integer, not a boolean, zero, or a coercible string.")
    current = authored
    if current is not None and model is not None and model.max_output_tokens and current > model.max_output_tokens:
        raise RequestValidationError(f"Requested max_tokens {current} exceeds model max_output_tokens {model.max_output_tokens}; the explicit value was not rewritten.")
    if current is not None:
        _append_metadata_item(metadata, "output_token_policy", {
            "field": "max_tokens", "source": "explicit_request", "value": current,
            "reason": "Preserved the explicit request limit; caller intent is not inferred from its numeric value.",
        })
    if current is None and not endpoint.rejects_explicit_max_tokens:
        # Opt-in only for engines whose omitted-limit behavior was verified.
        # A generic token estimate cannot safely fill an exact context window:
        # chat templates/tools may differ even by a single token.
        if (not required and endpoint.protocol == "openai-chat"
                and endpoint.metadata.get("output_limit_policy") == "engine_exact_remaining_context"):
            adjusted.pop("max_tokens", None)
            _append_metadata_item(metadata, "output_token_policy", {
                "field": "max_tokens", "source": "engine_exact_remaining_context",
                "value": None,
                "reason": "Omitted user limit preserved; this endpoint's engine computes remaining context with its exact tokenizer.",
            })
            return adjusted, metadata
        # Gemini's catalog reports an INPUT limit independently of its output
        # limit. Subtracting output from it would invent a smaller window.
        value, resolution = native_output_limit(model, request, combined_context=(endpoint.provider_id != "gemini" or bool(model and model.metadata.get("context_accounting") == "combined")))
        if value is not None:
            adjusted["max_tokens"] = value
            _record_output_token_decision(
                metadata,
                {
                    "field": "max_tokens",
                    **resolution,
                    "value": value,
                    "reason": "No user output cap; use the native model ceiling within available context.",
                },
                f"No user output cap; resolved model output allowance to {value} tokens.",
            )
        elif required:
            raise RequestValidationError("This API requires max_tokens but the selected model's maximum is unknown; specify an explicit limit.")

    return adjusted, metadata


def _record_output_token_decision(
    metadata: dict[str, Any],
    decision: dict[str, Any],
    warning: str,
) -> None:
    _append_metadata_item(metadata, "output_token_policy", decision)
    _append_metadata_item(metadata, "warnings", warning)


def _append_metadata_item(metadata: dict[str, Any], key: str, value: Any) -> None:
    items = metadata.get(key)
    if not isinstance(items, list):
        items = []
    items.append(value)
    metadata[key] = items


def _with_transport_required_default(
    response: NormalizedResponse,
    default_metadata: dict[str, Any],
) -> NormalizedResponse:
    warning = (
        f"{default_metadata['field']} was omitted; llmkit inserted "
        f"{default_metadata['value']} because {default_metadata['reason']}"
    )
    raw_response = dict(response.raw_response)
    llmkit_metadata = raw_response.get("_llmkit")
    if not isinstance(llmkit_metadata, dict):
        llmkit_metadata = {}
    transport_defaults = llmkit_metadata.get("transport_required_defaults")
    if not isinstance(transport_defaults, list):
        transport_defaults = []
    transport_defaults.append(dict(default_metadata))

    warnings = (
        list(llmkit_metadata.get("warnings", []))
        if isinstance(llmkit_metadata.get("warnings"), list)
        else []
    )
    warnings.append(warning)
    llmkit_metadata["transport_required_defaults"] = transport_defaults
    llmkit_metadata["warnings"] = warnings
    raw_response["_llmkit"] = llmkit_metadata
    return replace(
        response,
        raw_response=raw_response,
        warnings=(*response.warnings, warning),
    )


def _with_transport_decision_metadata(
    response: NormalizedResponse,
    *,
    warnings: tuple[str, ...],
    mode: str | None,
    metadata: dict[str, Any] | None = None,
) -> NormalizedResponse:
    if not warnings and mode is None and not metadata:
        return response
    raw_response = dict(response.raw_response)
    llmkit_metadata = raw_response.get("_llmkit")
    if not isinstance(llmkit_metadata, dict):
        llmkit_metadata = {}
    existing_warnings = (
        list(llmkit_metadata.get("warnings", []))
        if isinstance(llmkit_metadata.get("warnings"), list)
        else []
    )
    existing_warnings.extend(warnings)
    if existing_warnings:
        llmkit_metadata["warnings"] = existing_warnings
    if mode is not None:
        llmkit_metadata["mode"] = mode
    _merge_llmkit_metadata(llmkit_metadata, metadata)
    raw_response["_llmkit"] = llmkit_metadata
    return replace(
        response,
        raw_response=raw_response,
        mode=mode or response.mode,
        warnings=(*response.warnings, *warnings, *_metadata_warnings(metadata)),
    )


def _merge_llmkit_metadata(
    target: dict[str, Any],
    incoming: dict[str, Any] | None,
) -> None:
    if not incoming:
        return
    for key, value in incoming.items():
        if isinstance(value, list):
            existing = target.get(key)
            if not isinstance(existing, list):
                existing = []
            existing.extend(value)
            target[key] = existing
        elif isinstance(value, dict):
            existing_dict = target.get(key)
            merged = dict(existing_dict) if isinstance(existing_dict, dict) else {}
            merged.update(value)
            target[key] = merged
        else:
            target[key] = value


def _metadata_warnings(metadata: dict[str, Any] | None) -> tuple[str, ...]:
    if not metadata or not isinstance(metadata.get("warnings"), list):
        return ()
    return tuple(str(item) for item in metadata["warnings"])


def _iter_sse_json(response: httpx.Response) -> Any:
    for event_name, payload in _iter_named_sse_json(response):
        del event_name
        yield payload


def _iter_named_sse_json(response: httpx.Response) -> Any:
    event_name = "message"
    data_lines: list[str] = []
    for line in response.iter_lines():
        if line is None:
            continue
        line = line.rstrip("\r")
        if not line:
            if data_lines:
                raw_data = "\n".join(data_lines)
                data_lines = []
                if raw_data.strip() == "[DONE]":
                    yield event_name, None
                    return
                try:
                    payload = json.loads(raw_data)
                except json.JSONDecodeError:
                    event_name = "message"
                    continue
                yield event_name, payload
            # Reset on every frame boundary — including data-less frames (e.g. a
            # bare ``event: ping``) — so an event name never leaks onto the next
            # data-only frame.
            event_name = "message"
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip() or "message"
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip())
    # Flush a final frame that the source ended without a trailing blank line.
    # Providers without a [DONE]/message_stop sentinel (Gemini, Codex Responses)
    # carry usageMetadata + finishReason in exactly this last frame.
    if data_lines:
        raw_data = "\n".join(data_lines)
        if raw_data.strip() == "[DONE]":
            yield event_name, None
        else:
            try:
                payload = json.loads(raw_data)
            except json.JSONDecodeError:
                return
            yield event_name, payload


def _complete_openai_tools(
    tool_buffers: dict[int, dict[str, Any]],
    emitted: set[int],
    *,
    force: bool,
) -> list[CompletionStreamEvent]:
    if not force:
        return []
    events: list[CompletionStreamEvent] = []
    for index, buffer in tool_buffers.items():
        if index in emitted:
            continue
        emitted.add(index)
        tool_call = _tool_call_from_buffer(buffer)
        events.append(
            CompletionStreamEvent(
                event="tool_call.complete",
                data={
                    "tool_call_index": index,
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
        )
    return events


def _tool_call_from_buffer(buffer: dict[str, Any]) -> dict[str, Any]:
    arguments = buffer.get("arguments")
    arguments_text = buffer.get("arguments_text", "")
    if isinstance(arguments_text, str) and arguments_text:
        arguments = _parse_arguments(arguments_text)
    elif arguments is None:
        arguments = _parse_arguments(arguments_text)
    tool_call = {
        "id": buffer.get("id"),
        "name": buffer.get("name"),
        "arguments": arguments,
    }
    provider_metadata = buffer.get("provider_metadata")
    if isinstance(provider_metadata, dict) and provider_metadata:
        tool_call["provider_metadata"] = dict(provider_metadata)
    return tool_call


def _parse_arguments(value: Any) -> Any:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value:
        return {}
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _request_json(
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any] | None,
    timeout: float,
    provider: str,
    auth_error_statuses: tuple[int, ...] = (401,),
    api_key_400_is_auth: bool = False,
) -> dict[str, Any]:
    pool = _CLIENT_POOL
    if pool is None:
        # Pool-less fallback: build a fresh client via the (monkeypatchable)
        # module httpx attribute, exactly as before the pool existed.
        with httpx.Client(timeout=timeout) as client:
            response = client.request(method, url, headers=headers, json=body)
            _raise_for_status(
                response,
                provider,
                auth_error_statuses=auth_error_statuses,
                api_key_400_is_auth=api_key_400_is_auth,
            )
            return response.json()  # type: ignore[no-any-return]
    client = pool.client_for(_family_for_provider(provider))
    response = client.request(method, url, headers=headers, json=body, timeout=timeout)
    try:
        _raise_for_status(
            response,
            provider,
            auth_error_statuses=auth_error_statuses,
            api_key_400_is_auth=api_key_400_is_auth,
        )
        return response.json()  # type: ignore[no-any-return]
    finally:
        response.close()


def _log_provider_request(
    *,
    provider: str,
    model: str,
    transport_type: str,
    api_surface: str,
    url: str,
    auth_present: bool,
    messages: Any,
    body: dict[str, Any] | None = None,
) -> None:
    if os.environ.get("LLMKIT_PROVIDER_REQUEST_LOG", "").lower() not in {"1", "true", "yes", "on"}:
        return

    parsed = urlparse(url)
    message_summaries = _summarize_messages(messages)
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "provider": provider,
        "model": model,
        "transport_type": transport_type,
        "api_surface": api_surface,
        "provider_url_host": parsed.netloc,
        "provider_url_path": parsed.path,
        "auth_present": auth_present,
        "message_count": len(message_summaries),
        "messages": message_summaries,
    }
    if (
        body is not None
        and os.environ.get("LLMKIT_PROVIDER_REQUEST_LOG_BODY", "").lower()
        in {"1", "true", "yes", "on"}
    ):
        record["body"] = _sanitize_provider_body(body)

    try:
        log_path = Path(
            os.environ.get(
                "LLMKIT_PROVIDER_REQUEST_LOG_PATH",
                str(PROVIDER_REQUEST_LOG_PATH),
            )
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
    except Exception:
        return


def _summarize_messages(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list):
        return []

    summaries: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        blocks = _summarize_content(message.get("content", ""))
        summary: dict[str, Any] = {
            "role": str(message.get("role", "")),
            "block_count": len(blocks),
            "blocks": blocks,
        }
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            summary["tool_call_count"] = len(tool_calls)
        if message.get("tool_call_id") is not None:
            summary["has_tool_call_id"] = True
        summaries.append(summary)
    return summaries


def _sanitize_provider_body(body: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(body, ensure_ascii=False, default=str))


def _summarize_content(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text_char_count": len(content)}]
    if isinstance(content, list):
        return [_summarize_block(block) for block in content if isinstance(block, dict)]
    return [{"type": type(content).__name__}]


def _summarize_block(block: dict[str, Any]) -> dict[str, Any]:
    block_type = str(block.get("type", "object"))
    if block_type == "text":
        return {"type": "text", "text_char_count": len(str(block.get("text", "")))}
    if block_type in {"image_url", "input_image"}:
        raw_image_url = block.get("image_url", block.get("url", ""))
        if isinstance(raw_image_url, dict):
            raw_image_url = raw_image_url.get("url", "")
        summary = {"type": block_type}
        summary.update(_summarize_data_or_remote_url(str(raw_image_url)))
        return summary
    if block_type in {"image", "document", "input_file", "file"}:
        return _summarize_media_block(block, block_type)

    safe_keys = sorted(
        str(key)
        for key in block
        if key not in {"text", "data", "url", "image_url", "file_data", "source"}
    )
    return {"type": block_type, "field_names": safe_keys}


def _summarize_media_block(block: dict[str, Any], block_type: str) -> dict[str, Any]:
    summary: dict[str, Any] = {"type": block_type}
    media_type = block.get("media_type")
    if isinstance(media_type, str) and media_type:
        summary["media_type"] = media_type

    data = block.get("data")
    if isinstance(data, str) and data:
        summary["encoded_char_count"] = len(data)

    source = block.get("source")
    if isinstance(source, dict):
        source_type = source.get("type")
        if isinstance(source_type, str) and source_type:
            summary["source_type"] = source_type
        source_media_type = source.get("media_type")
        if isinstance(source_media_type, str) and source_media_type:
            summary["media_type"] = source_media_type
        source_data = source.get("data")
        if isinstance(source_data, str) and source_data:
            summary["encoded_char_count"] = len(source_data)
        source_url = source.get("url")
        if isinstance(source_url, str) and source_url:
            summary.update(_summarize_data_or_remote_url(source_url))

    file_data = block.get("file_data")
    if isinstance(file_data, str) and file_data:
        summary.update(_summarize_data_or_remote_url(file_data))
    return summary


def _summarize_data_or_remote_url(value: str) -> dict[str, Any]:
    if value.startswith("data:"):
        header, separator, encoded = value.partition(",")
        media_type = header[5:].split(";", 1)[0] if separator else ""
        return {
            "url_kind": "data_url",
            "media_type": media_type or None,
            "encoded_char_count": len(encoded) if separator else 0,
        }
    if value:
        return {"url_kind": "remote_url"}
    return {"url_kind": "empty"}


def _raise_for_status(
    response: httpx.Response,
    provider: str,
    *,
    auth_error_statuses: tuple[int, ...] = (401,),
    api_key_400_is_auth: bool = False,
) -> None:
    if response.is_success:
        return

    status = response.status_code
    with suppress(Exception):
        response.read()
    try:
        payload = response.json()
    except Exception:
        payload = {"error": {"message": response.text}}

    error_body = payload.get("error", payload)
    message = "Unknown provider error"
    if isinstance(error_body, dict):
        raw_message = error_body.get("message")
        if isinstance(raw_message, str):
            message = raw_message
    elif isinstance(error_body, str):
        message = error_body
    error_status = ""
    error_code = ""
    if isinstance(error_body, dict):
        raw_status = error_body.get("status")
        raw_code = error_body.get("code")
        error_status = str(raw_status) if raw_status is not None else ""
        error_code = str(raw_code) if raw_code is not None else ""

    if status in auth_error_statuses:
        raise AuthenticationError(provider, details=message)
    if api_key_400_is_auth and status == 400 and (
        "API_KEY" in message.upper()
        or "API_KEY" in error_status.upper()
        or "API_KEY" in error_code.upper()
    ):
        raise AuthenticationError(provider, details=message)
    if status == 404:
        raise ModelNotFoundError("unknown", provider, details=message)
    if status == 429:
        retry_after = response.headers.get("retry-after")
        raise RateLimitError(
            provider,
            retry_after=float(retry_after) if retry_after else None,
            details=message,
        )
    raise ProviderError(
        f"{provider} API error ({status}): {message}",
        provider=provider,
        status_code=status,
        details=json.dumps(payload),
    )


def _split_think_blocks(text: str) -> tuple[str, list[str]]:
    reasoning = [item.strip() for item in THINK_BLOCK_RE.findall(text) if item.strip()]
    visible = THINK_BLOCK_RE.sub("", text)
    return visible, reasoning


def _normalize_finish_reason(value: Any) -> str:
    raw = str(value or "stop")
    return {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "tool_use": "tool_calls",
    }.get(raw, raw)


def _float_or_none(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _int_or_none(value: object) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _first_non_none(*values: object) -> object | None:
    for value in values:
        if value is not None:
            return value
    return None
