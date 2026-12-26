# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native output ceilings, not application-selected response budgets."""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from ._tokens import count_tokens
from .errors import PreDispatchValidationError
from .types import CompletionRequest, EndpointModel


def _prompt_estimate(request: CompletionRequest) -> tuple[int | None, str]:
    # asdict makes a counting copy; never change the actual input or image bytes.
    messages = [{key: value for key, value in asdict(message).items() if value is not None}
                for message in request.messages]
    image_tokens = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            media = part.get("media_type") or part.get("mime_type") or ""
            if not (part.get("type") in ("image", "image_url", "input_image") or
                    part.get("type") == "file" and isinstance(media, str) and media.startswith("image/")):
                continue
            width, height = part.get("width"), part.get("height")
            if not (type(width) is int and type(height) is int and width > 0 and height > 0):
                # A URL/base64 length is not a vision-token count. Without a
                # qualified size, leave context enforcement to the provider.
                return None, "image_dimensions_unavailable_provider_context_validation"
            # Same explicit approximation as Core preparation, not a native
            # vision tokenizer or a guaranteed bound for arbitrary providers.
            image_tokens += ((width + 13) // 14) * ((height + 13) // 14) + 4096
            for key in ("data", "data_base64", "url", "image_url", "source"):
                part.pop(key, None)
    prompt = count_tokens(json.dumps({"messages": messages, "tools": request.tools}, ensure_ascii=False))
    prompt += 8 * len(messages) + image_tokens
    basis = "text_token_image_area_estimate_not_provider_exact" if image_tokens else "llmkit_token_estimate_not_provider_exact"
    return prompt, basis


def native_output_limit(model: EndpointModel | None, request: CompletionRequest, *, combined_context: bool = True) -> tuple[int | None, dict[str, Any]]:
    """Keep all input; use the model ceiling bounded by estimated context room.

    This is not an exact provider tokenizer or a content selection policy.
    Record the estimate and let the provider enforce its actual tokenization.
    Unknown limits remain unknown; no fixed 8k fallback is manufactured.
    """
    if model is None:
        return None, {}
    limit = model.max_output_tokens if model.max_output_tokens and model.max_output_tokens > 0 else None
    if limit is None:
        return None, {}
    details: dict[str, Any] = {"source": "model_max_output_tokens", "model": model.id}
    if combined_context and model.context_window_tokens and model.context_window_tokens > 0:
        prompt, basis = _prompt_estimate(request)
        details.update(prompt_tokens_estimate=prompt, context_window_tokens=model.context_window_tokens,
                       estimate_provenance=basis)
        if prompt is None:
            return limit, details
        remaining = model.context_window_tokens - prompt
        if remaining <= 0:
            raise PreDispatchValidationError("The full prompt is estimated to exceed this model's context window; no input was truncated.")
        if remaining < limit:
            limit = remaining
            details["source"] = "remaining_model_context_estimate"
    return limit, details
