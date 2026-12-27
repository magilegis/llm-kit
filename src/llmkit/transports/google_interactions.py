# SPDX-License-Identifier: AGPL-3.0-or-later
"""Google AI Ultra Gemini Interactions API transport (per-user quota)."""

from __future__ import annotations

import json
from typing import Any

import httpx

from llmkit._provider_base import AuthenticationError, LLMProvider, ProviderError
from llmkit.errors import RequestValidationError
from llmkit.types import CompletionRequest, NormalizedResponse, ProviderEndpoint

DEFAULT_TIMEOUT = 300.0
_INTERACTIONS_PATH = "/interactions:createPerUserQuota"


def _content_parts(content: Any, *, supports_images: bool = True) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content.strip() else []
    parts: list[dict[str, Any]] = []
    if not isinstance(content, list):
        return parts
    for block in content:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str):
            if block["text"].strip():
                parts.append({"type": "text", "text": block["text"]})
        elif kind == "image" and supports_images:
            data = block.get("data")
            mime = block.get("media_type") or block.get("mime_type")
            if isinstance(data, str) and isinstance(mime, str):
                parts.append({"type": "image", "mime_type": mime, "data": data})
    return parts


def _interaction_steps(request: CompletionRequest) -> tuple[str | None, list[dict[str, Any]]]:
    system, messages = LLMProvider._extract_system_prompt(list(request.messages))
    steps: list[dict[str, Any]] = []
    for message in messages:
        if message.role in {"user", "system"}:
            content = _content_parts(message.content)
            if content:
                steps.append({"type": "user_input", "content": content})
        elif message.role == "assistant":
            content = _content_parts(message.content)
            text = "\n".join(part["text"] for part in content if part.get("type") == "text")
            if text.strip():
                steps.append({"type": "model_output", "content": [{"type": "text", "text": text}]})
        elif message.role == "tool":
            content = _content_parts(message.content)
            text = "\n".join(part["text"] for part in content if part.get("type") == "text")
            steps.append(
                {
                    "type": "function_result",
                    "call_id": message.tool_call_id or "",
                    "name": message.name or "tool",
                    "result": text,
                    "is_error": False,
                }
            )
    return system, steps


class GoogleInteractionsTransport:
    """Minimal Gemini Interactions transport for Google AI Ultra text turns."""

    def validate_request(self, endpoint: ProviderEndpoint, request: CompletionRequest) -> None:
        if request.tools:
            raise RequestValidationError(
                "Google AI Ultra Interactions transport does not expose tool calls yet."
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
        if not api_key:
            raise AuthenticationError(endpoint.provider_id, details="Google AI Ultra requires sign-in.")
        system, steps = _interaction_steps(request)
        generation: dict[str, Any] = {}
        if request.max_tokens is not None:
            generation["max_output_tokens"] = request.max_tokens
        body: dict[str, Any] = {
            "model": request.model,
            "store": False,
            "stream": True,
            "input": steps or [{"type": "user_input", "content": [{"type": "text", "text": ""}]}],
            "generation_config": generation,
        }
        if system:
            body["system_instruction"] = system
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": "llm-kit/0.3.3.1",
        }
        if runtime_headers:
            headers.update(runtime_headers)
        url = f"{endpoint.base_url.rstrip('/')}{_INTERACTIONS_PATH}"

        text_parts: list[str] = []
        thought_parts: list[str] = []
        completed_status: str | None = None
        errors: list[Any] = []
        usage_payload: dict[str, Any] = {}

        def handle_event(event: dict[str, Any]) -> None:
            nonlocal completed_status, errors, usage_payload
            etype = event.get("event_type")
            if etype == "step.start":
                step = event.get("step")
                if isinstance(step, dict):
                    if step.get("type") == "model_output":
                        for item in step.get("content") or []:
                            if isinstance(item, dict) and isinstance(item.get("text"), str):
                                text_parts.append(item["text"])
                    elif step.get("type") == "thought":
                        for item in step.get("summary") or []:
                            if isinstance(item, dict) and isinstance(item.get("text"), str):
                                thought_parts.append(item["text"])
            elif etype == "step.delta":
                delta = event.get("delta")
                if isinstance(delta, dict):
                    if delta.get("type") == "text" and isinstance(delta.get("text"), str):
                        text_parts.append(delta["text"])
                    elif delta.get("type") == "thought_summary":
                        content = delta.get("content")
                        if isinstance(content, dict) and isinstance(content.get("text"), str):
                            thought_parts.append(content["text"])
            elif etype == "interaction.completed":
                interaction = event.get("interaction")
                if isinstance(interaction, dict):
                    completed_status = str(interaction.get("status") or "completed")
                    if isinstance(interaction.get("usage"), dict):
                        usage_payload = interaction["usage"]
                    if isinstance(interaction.get("errors"), list):
                        errors = interaction["errors"]
            elif etype == "error":
                error = event.get("error")
                message = error.get("message") if isinstance(error, dict) else str(error)
                raise ProviderError(f"Gemini stream error: {message}", provider=endpoint.provider_id)

        try:
            with httpx.stream(
                "POST",
                url,
                headers=headers,
                json=body,
                timeout=httpx.Timeout(30.0, read=float(timeout), write=30.0, pool=30.0),
            ) as response:
                if response.status_code >= 400:
                    body_text = response.read().decode("utf-8", errors="replace")
                    detail = body_text[:500]
                    try:
                        parsed = json.loads(body_text)
                        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                            detail = str(parsed["error"].get("message") or detail)
                    except Exception:
                        pass
                    raise ProviderError(
                        f"Gemini API error ({response.status_code}): {detail}",
                        provider=endpoint.provider_id,
                        status_code=response.status_code,
                    )
                for raw_line in response.iter_lines():
                    line = raw_line.strip() if isinstance(raw_line, str) else raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        continue
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    if not line or line == "[DONE]":
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(event, dict):
                        handle_event(event)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(f"Google AI Ultra request failed: {exc}", provider=endpoint.provider_id) from exc

        if completed_status is None:
            raise ProviderError(
                "Gemini stream ended before interaction.completed",
                provider=endpoint.provider_id,
            )
        if completed_status not in {"completed", "incomplete", "requires_action"}:
            detail = "; ".join(
                str(err.get("message") if isinstance(err, dict) else err) for err in errors
            )
            raise ProviderError(
                f"Gemini interaction ended with status {completed_status}"
                + (f": {detail}" if detail else ""),
                provider=endpoint.provider_id,
            )
        finish_reason = {
            "completed": "stop",
            "incomplete": "length",
            "requires_action": "tool_calls",
        }.get(completed_status, completed_status)
        input_tokens = int(usage_payload.get("total_input_tokens") or 0)
        output_tokens = int(usage_payload.get("total_output_tokens") or 0)
        usage_details: dict[str, Any] = {}
        if usage_payload.get("total_cached_tokens") is not None:
            usage_details["cached_input_tokens"] = int(usage_payload["total_cached_tokens"] or 0)
        if usage_payload.get("total_thought_tokens") is not None:
            usage_details["reasoning_tokens"] = int(usage_payload["total_thought_tokens"] or 0)
        output_text = "".join(text_parts)
        reasoning = "".join(thought_parts)
        content_blocks = tuple(
            ([{"type": "text", "text": output_text}] if output_text else [])
            + ([{"type": "reasoning", "reasoning": reasoning}] if reasoning else [])
        )
        raw_response: dict[str, Any] = {
            "provider": "google-ai-ultra",
            "status": completed_status,
            "usage": dict(usage_payload),
        }
        if reasoning:
            raw_response["reasoning"] = reasoning
        return NormalizedResponse(
            request_id=None,
            model=request.model,
            finish_reason=finish_reason,
            output_text=output_text,
            content_blocks=content_blocks,
            tool_calls=(),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            raw_response=raw_response,
            usage_details=usage_details,
        )
