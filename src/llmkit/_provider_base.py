# SPDX-License-Identifier: AGPL-3.0-or-later
"""LLMKit-local provider base types.

Vendored EXACTLY from ``llmkit.providers.base`` so the llm-kit package has no
runtime dependency on the rest of ``llmkit``. All llm-kit modules import these
symbols from here so that the exception classes and ``LLMMessage`` dataclass are
the SAME objects everywhere (no isinstance mismatch across the boundary).

Contains only the symbols llm-kit uses:
    - ``LLMMessage`` (dataclass)
    - the ``ProviderError`` exception hierarchy
      (``ProviderError``, ``AuthenticationError``, ``RateLimitError``,
       ``ModelNotFoundError``, ``ContentFilterError``, and their base
       ``LLMKitError``)
    - ``LLMProvider._extract_system_prompt`` (the one staticmethod used by the
      anthropic transport)
"""

from __future__ import annotations

from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------


class LLMKitError(Exception):
    """Base exception for all llmkit errors."""

    def __init__(self, message: str, *, details: str | None = None) -> None:
        self.details = details
        super().__init__(message)


class ProviderError(LLMKitError):
    """Raised when a provider returns an error (API error, network issue, etc.)."""

    def __init__(
        self,
        message: str,
        *,
        provider: str = "",
        status_code: int | None = None,
        details: str | None = None,
    ) -> None:
        self.provider = provider
        self.status_code = status_code
        super().__init__(message, details=details)


class AuthenticationError(ProviderError):
    """Raised when API authentication fails (invalid/missing key)."""

    def __init__(self, provider: str, *, details: str | None = None) -> None:
        super().__init__(
            f"Authentication failed for {provider}. "
            f"Check your API key configuration.",
            provider=provider,
            status_code=401,
            details=details,
        )


class RateLimitError(ProviderError):
    """Raised when the provider returns a rate-limit (429) response."""

    def __init__(
        self,
        provider: str,
        *,
        retry_after: float | None = None,
        details: str | None = None,
    ) -> None:
        self.retry_after = retry_after
        msg = f"Rate limited by {provider}."
        if retry_after is not None:
            msg += f" Retry after {retry_after:.1f}s."
        super().__init__(msg, provider=provider, status_code=429, details=details)


class ModelNotFoundError(ProviderError):
    """Raised when the requested model is not available."""

    def __init__(self, model: str, provider: str, *, details: str | None = None) -> None:
        self.model = model
        super().__init__(
            f"Model '{model}' not found on {provider}.",
            provider=provider,
            status_code=404,
            details=details,
        )


class ContentFilterError(ProviderError):
    """Raised when content is blocked by provider safety filters."""

    def __init__(self, provider: str, *, details: str | None = None) -> None:
        super().__init__(
            f"Content blocked by {provider} safety filters.",
            provider=provider,
            details=details,
        )


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """A single message in a conversation.

    Attributes:
        role: One of 'system', 'user', 'assistant'.
        content: Plain text string, or a list of content blocks for multimodal
                 messages (e.g. text + images). Each block is a dict following
                 provider-agnostic conventions:
                   {"type": "text", "text": "..."}
                   {"type": "image", "media_type": "image/png",
                    "data": "<base64>"}
                   {"type": "image_url", "url": "https://..."}
    """

    role: str
    content: str | list[dict]
    tool_call_id: str | None = None
    tool_calls: list[dict] | None = None
    name: str | None = None
    reasoning_content: str | None = None
    prefix: bool | None = None


# ---------------------------------------------------------------------------
# Provider helper
# ---------------------------------------------------------------------------


class LLMProvider:
    """Provider helper carrier.

    llm-kit only uses the ``_extract_system_prompt`` staticmethod (called by
    the anthropic transport). The full abstract provider contract lives in the
    upstream ``llmkit.providers.base`` and is intentionally not vendored here.
    """

    @staticmethod
    def _extract_system_prompt(messages: list[LLMMessage]) -> tuple[str | None, list[LLMMessage]]:
        """Separate the system prompt from conversation messages.

        Returns a tuple of (system_text_or_None, remaining_messages).
        """
        system_parts: list[str] = []
        remaining: list[LLMMessage] = []

        for msg in messages:
            if msg.role == "system":
                if isinstance(msg.content, str):
                    system_parts.append(msg.content)
                else:
                    # Multimodal system — extract text blocks only
                    for block in msg.content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            system_parts.append(block["text"])
            else:
                remaining.append(msg)

        system_text = "\n\n".join(system_parts) if system_parts else None
        return system_text, remaining
