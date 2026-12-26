# SPDX-License-Identifier: AGPL-3.0-or-later
"""Execution RECEIPT assembly for the Magic-ready ``execute()`` core.

A receipt is a plain, JSON-serializable dict that Magic embeds verbatim. It
ASSEMBLES evidence already produced by the resolver and the existing dispatch
machinery (the per-attempt credential journal, the normalized response, the raw
exchange refs) — it does not recompute any of it.

Shape (charter):
    {ok, schema_version, request_id, selected_binding, candidates[],
     provider_attempts[], applied_provider_defaults[], response, usage,
     correlation, raw_refs, registry_revision, configuration_revision, error?}

Two invariants worth calling out:

* ``registry_revision`` / ``configuration_revision`` are stable sha256 hashes over
  the serialized registry (including the promoted resolver typed facts) and the
  operator config overlay. They are computed WITHOUT shelling out to git.
* Missing usage is surfaced as ``null`` (never ``0``) so a caller can tell "the
  provider reported zero" apart from "the provider reported nothing".
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from llmkit.registry import get_endpoints
from llmkit.types import ProviderEndpoint

RECEIPT_SCHEMA_VERSION = 1

_REGISTRY_REVISION_CACHE: dict[str, str] = {}


def _endpoint_revision_row(endpoint: ProviderEndpoint) -> dict[str, Any]:
    """Canonical per-endpoint row for the revision hash.

    Uses the serialized catalog row plus the promoted resolver typed facts that
    ``to_dict`` intentionally omits, so a change to a resolver-relevant fact moves
    the revision even though it never touches the public catalog envelope.
    """
    row = endpoint.to_dict()
    row["_resolver_facts"] = {
        "requires_streaming": endpoint.requires_streaming,
        "rejects_explicit_max_tokens": endpoint.rejects_explicit_max_tokens,
        "reasoning_with_forced_tool_choice_supported": (
            endpoint.reasoning_with_forced_tool_choice_supported
        ),
    }
    return row


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def registry_revision() -> str:
    """Stable sha256 over the resolved endpoint registry (git-independent)."""
    endpoints = get_endpoints()
    cache_key = str(id(endpoints))
    cached = _REGISTRY_REVISION_CACHE.get(cache_key)
    if cached is not None:
        return cached
    rows = [_endpoint_revision_row(endpoint) for endpoint in endpoints]
    digest = "sha256:" + hashlib.sha256(_canonical(rows).encode("utf-8")).hexdigest()
    _REGISTRY_REVISION_CACHE[cache_key] = digest
    return digest


def configuration_revision(config_overlay: dict[str, Any] | None = None) -> str:
    """Stable sha256 over the registry revision plus the operator config overlay.

    ``config_overlay`` is any runtime operator configuration that affects dispatch
    (e.g. the quota/rotation config). ``None`` collapses to a registry-only hash.
    """
    payload = {
        "registry_revision": registry_revision(),
        "config_overlay": config_overlay or {},
    }
    return "sha256:" + hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _usage_block(envelope_usage: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize the completion usage block, surfacing MISSING usage as null.

    A token count that the provider did not report is emitted as ``null`` rather
    than ``0``. "Missing" is inferred when input, output, and total are all absent
    or zero AND there is no cost/cache signal (the only case where 0 is genuinely
    ambiguous); otherwise the reported numbers pass through verbatim.
    """
    usage = dict(envelope_usage or {})
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    cost = usage.get("cost_usd")
    cache_signal = any(
        usage.get(key)
        for key in (
            "cached_input_tokens",
            "cache_write_tokens",
            "reasoning_tokens",
            "total_input_tokens",
        )
    )
    reported_any = bool(input_tokens) or bool(output_tokens) or cost is not None or cache_signal
    total = (input_tokens or 0) + (output_tokens or 0)
    if not reported_any:
        usage["input_tokens"] = None
        usage["output_tokens"] = None
        usage["total_tokens"] = None
        usage.setdefault("note", "unavailable")
    else:
        usage.setdefault("total_tokens", total)
    return usage


def build_execute_receipt(
    *,
    ok: bool,
    request_id: str,
    selected_binding: dict[str, Any] | None,
    candidates_ledger: list[dict[str, Any]],
    completion_envelope: dict[str, Any] | None,
    applied_provider_defaults: list[dict[str, Any]],
    correlation: dict[str, Any],
    config_overlay: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a charter receipt from resolve + dispatch evidence.

    ``completion_envelope`` is the v2 envelope the existing ``complete()`` path
    returned for the dispatched candidate (``None`` when no dispatch happened, e.g.
    candidate exhaustion before any provider I/O).
    """
    envelope = completion_envelope or {}
    response_in = envelope.get("response") if isinstance(envelope.get("response"), dict) else {}
    trace = envelope.get("trace") if isinstance(envelope.get("trace"), dict) else {}
    attempts = envelope.get("attempts") if isinstance(envelope.get("attempts"), list) else []

    provider_attempt_ids = [
        attempt.get("call_id")
        for attempt in attempts
        if isinstance(attempt, dict) and attempt.get("call_id")
    ]

    correlation_block = {
        "caller_trace_id": correlation.get("caller_trace_id"),
        "magic_event_id": correlation.get("magic_event_id"),
        "llmkit_request_id": trace.get("llmkit_request_id"),
        "provider_attempt_ids": provider_attempt_ids,
    }

    receipt: dict[str, Any] = {
        "ok": ok,
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "request_id": request_id,
        "selected_binding": selected_binding,
        "candidates": candidates_ledger,
        "provider_attempts": [dict(a) for a in attempts if isinstance(a, dict)],
        "applied_provider_defaults": applied_provider_defaults,
        "response": _response_block(response_in) if completion_envelope else None,
        "usage": _usage_block(response_in.get("usage")) if completion_envelope else None,
        "correlation": correlation_block,
        "raw_refs": envelope.get("raw_refs", {}) if completion_envelope else {},
        "registry_revision": registry_revision(),
        "configuration_revision": configuration_revision(config_overlay),
    }
    if error is not None:
        receipt["error"] = error
    return receipt


def _response_block(response: dict[str, Any]) -> dict[str, Any]:
    """Normalize the dispatched response into the receipt's response shape."""
    continuation = response.get("provider_continuity_blocks")
    return {
        "content": response.get("content"),
        "reasoning": response.get("reasoning"),
        "tool_calls": response.get("tool_calls", []),
        "media": response.get("media", []),
        "finish_reason": response.get("finish_reason"),
        "continuation_state": continuation if continuation else None,
    }
