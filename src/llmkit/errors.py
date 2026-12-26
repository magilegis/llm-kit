# SPDX-License-Identifier: AGPL-3.0-or-later
"""Structured error normalization for the llm-kit v2 contract."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from json import JSONDecodeError
from typing import Any

import httpx

from llmkit._provider_base import (
    AuthenticationError,
    ContentFilterError,
    ModelNotFoundError,
    ProviderError,
    RateLimitError,
)

ERROR_TYPES = {
    "invalid_request",
    "timeout",
    "auth_failure",
    "rate_limit",
    "model_not_found",
    "provider_error",
    "malformed_response",
    "network_error",
    "content_filter",
    "budget_exceeded_service",
    "unknown",
}

RETRYABILITY_BY_TYPE = {
    "invalid_request": "not_retryable",
    "timeout": "maybe_retryable",
    "auth_failure": "not_retryable",
    "rate_limit": "maybe_retryable",
    "model_not_found": "not_retryable",
    "provider_error": "maybe_retryable",
    "malformed_response": "unknown",
    "network_error": "maybe_retryable",
    "content_filter": "not_retryable",
    "budget_exceeded_service": "not_retryable",
    "unknown": "unknown",
}

SAFE_MESSAGES = {
    "invalid_request": "The request is invalid; inspect the validation details.",
    "timeout": "Provider request timed out.",
    "auth_failure": "Provider authentication failed.",
    "rate_limit": "Provider rate limit exceeded.",
    "model_not_found": "Requested model was not found at the provider.",
    "provider_error": "Provider returned an error.",
    "malformed_response": "Provider returned a response llm-kit could not normalize.",
    "network_error": "Could not reach provider.",
    "content_filter": "Provider refused the content.",
    "budget_exceeded_service": "Service or provider account budget was exceeded.",
    "unknown": "llm-kit could not classify the error.",
}


@dataclass(frozen=True, slots=True)
class NormalizedError:
    """The v2 structured error block."""

    type: str
    source: str
    retryability: str
    safe_message: str
    http_status: int | None = None
    provider_error_code: str | None = None
    raw_ref: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "source": self.source,
            "retryability": self.retryability,
            "safe_message": self.safe_message,
            "http_status": self.http_status,
            "provider_error_code": self.provider_error_code,
            "raw_ref": self.raw_ref,
            "details": dict(self.details),
        }


class MalformedProviderResponseError(RuntimeError):
    """Raised when a provider transport returns an unnormalizable object."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        self.details = details or {}
        super().__init__(message)


class ServiceBudgetExceededError(RuntimeError):
    """Raised when llm-kit service-side budget policy blocks a call."""


class RequestValidationError(ValueError):
    """Invalid authored request, distinct from internal/configuration failures."""


class PreDispatchValidationError(RequestValidationError):
    """Local request preparation rejected the input before provider I/O."""


def normalize_exception(exc: BaseException, *, raw_ref: str | None = None) -> NormalizedError:
    """Convert provider, transport, and service exceptions to v2 error data."""
    if isinstance(exc, RateLimitError):
        return _error(
            "rate_limit",
            source="provider",
            http_status=429,
            raw_ref=raw_ref,
            details={"retry_after_seconds": exc.retry_after},
            provider_error_code=_provider_error_code(exc.details),
        )
    if isinstance(exc, AuthenticationError):
        return _error(
            "auth_failure",
            source="provider",
            http_status=401,
            raw_ref=raw_ref,
            provider_error_code=_provider_error_code(exc.details),
        )
    if isinstance(exc, ModelNotFoundError):
        return _error(
            "model_not_found",
            source="provider",
            http_status=404,
            raw_ref=raw_ref,
            details={"model": exc.model},
            provider_error_code=_provider_error_code(exc.details),
        )
    if isinstance(exc, ContentFilterError):
        return _error(
            "content_filter",
            source="provider",
            http_status=getattr(exc, "status_code", None),
            raw_ref=raw_ref,
            provider_error_code=_provider_error_code(exc.details),
        )
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return _error("timeout", source="network", raw_ref=raw_ref)
    if isinstance(exc, httpx.TransportError):
        return _error(
            "network_error",
            source="network",
            raw_ref=raw_ref,
            details={"transport_error": exc.__class__.__name__},
        )
    if isinstance(exc, MalformedProviderResponseError):
        return _error(
            "malformed_response",
            source="llmkit",
            http_status=200,
            raw_ref=raw_ref,
            details=dict(exc.details),
        )
    if isinstance(exc, (JSONDecodeError, TypeError)):
        return _error("malformed_response", source="llmkit", raw_ref=raw_ref)
    if isinstance(exc, ServiceBudgetExceededError):
        return _error(
            "budget_exceeded_service",
            source="llmkit",
            raw_ref=raw_ref,
            details={"reason": str(exc)},
        )
    if isinstance(exc, ProviderError):
        return _provider_error(exc, raw_ref=raw_ref)
    if isinstance(exc, RequestValidationError):
        return _error(
            "invalid_request",
            source="llmkit",
            raw_ref=raw_ref,
            details={"reason": str(exc), **({
                "execution_outcome": "not_started",
                "execution_stage": "request_preparation",
            } if isinstance(exc, PreDispatchValidationError) else {})},
        )
    if isinstance(exc, ValueError):
        return _error("unknown", source="llmkit", raw_ref=raw_ref, details={"reason": str(exc)})
    return _error(
        "unknown",
        source="llmkit",
        raw_ref=raw_ref,
        details={"exception_class": exc.__class__.__name__},
    )


def http_status_for_error(error: dict[str, Any]) -> int:
    """Return the HTTP binding status for a structured v2 completion error."""
    error_type = str(error.get("type") or "unknown")
    if error_type == "invalid_request":
        return 400
    provider_status = error.get("http_status")
    if error_type in {"rate_limit", "auth_failure", "model_not_found"} and isinstance(
        provider_status, int
    ):
        return provider_status
    if error_type == "timeout":
        return 504
    if error_type == "budget_exceeded_service":
        return 409
    if error_type in {"provider_error", "malformed_response", "network_error"}:
        return 502
    if error_type == "content_filter":
        return 422
    return 500


def _provider_error(exc: ProviderError, *, raw_ref: str | None) -> NormalizedError:
    status = exc.status_code
    details = _details_from_provider_exception(exc)
    if status in {408, 504}:
        return _error(
            "timeout",
            source="provider",
            http_status=status,
            raw_ref=raw_ref,
            details=details,
        )
    if status == 429:
        return _error(
            "rate_limit",
            source="provider",
            http_status=status,
            raw_ref=raw_ref,
            details=details,
        )
    if status in {401, 403}:
        return _error(
            "auth_failure",
            source="provider",
            http_status=status,
            raw_ref=raw_ref,
            details=details,
            provider_error_code=details.get("provider_error_code"),
        )
    if status == 404 or _looks_like_model_not_found(exc):
        return _error(
            "model_not_found",
            source="provider",
            http_status=status,
            raw_ref=raw_ref,
            details=details,
            provider_error_code=details.get("provider_error_code"),
        )
    if _looks_like_budget_error(exc):
        return _error(
            "budget_exceeded_service",
            source="provider",
            http_status=status,
            raw_ref=raw_ref,
            details=details,
        )
    if _looks_like_content_filter(exc):
        return _error(
            "content_filter",
            source="provider",
            http_status=status,
            raw_ref=raw_ref,
            details=details,
            provider_error_code=details.get("provider_error_code"),
        )
    if status in {400, 422}:
        return _error("invalid_request", source="provider", http_status=status,
                      raw_ref=raw_ref, details=details,
                      provider_error_code=details.get("provider_error_code"))
    return _error(
        "provider_error",
        source="provider",
        http_status=status,
        raw_ref=raw_ref,
        details=details,
        provider_error_code=details.get("provider_error_code"),
    )


def _error(
    error_type: str,
    *,
    source: str,
    http_status: int | None = None,
    raw_ref: str | None = None,
    provider_error_code: str | None = None,
    details: dict[str, Any] | None = None,
) -> NormalizedError:
    return NormalizedError(
        type=error_type,
        source=source,
        retryability=RETRYABILITY_BY_TYPE[error_type],
        safe_message=SAFE_MESSAGES[error_type],
        http_status=http_status,
        provider_error_code=provider_error_code,
        raw_ref=raw_ref,
        details=details or {},
    )


def _provider_error_code(details: str | None) -> str | None:
    if not details:
        return None
    try:
        payload = json.loads(details)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    error = payload.get("error", payload)
    if not isinstance(error, dict):
        return None
    for key in ("code", "type", "error_code"):
        value = error.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _details_from_provider_exception(exc: ProviderError) -> dict[str, Any]:
    details: dict[str, Any] = {}
    provider = getattr(exc, "provider", "")
    if provider:
        details["provider"] = provider
    code = _provider_error_code(exc.details)
    if code:
        details["provider_error_code"] = code
    return details


def _looks_like_budget_error(exc: ProviderError) -> bool:
    haystack = f"{exc} {exc.details or ''}".lower()
    return any(
        phrase in haystack
        for phrase in ("insufficient balance", "quota exceeded", "credit", "budget")
    )


def _looks_like_model_not_found(exc: ProviderError) -> bool:
    haystack = f"{exc} {exc.details or ''}".lower()
    return any(
        phrase in haystack
        for phrase in (
            "unknown model",
            "model not found",
            "model does not exist",
            "model names are",
            "does not support model",
            "模型不存在",
        )
    )


def _looks_like_content_filter(exc: ProviderError) -> bool:
    haystack = f"{exc} {exc.details or ''}".lower()
    return any(phrase in haystack for phrase in ("content filter", "safety", "blocked"))
