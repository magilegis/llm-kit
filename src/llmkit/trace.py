# SPDX-License-Identifier: AGPL-3.0-or-later
"""Trace identity helpers for the llm-kit v2 contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class TraceIdentity:
    """Trace join IDs carried in every completion response."""

    trace_id: str
    llmkit_request_id: str
    caller_request_id: str

    def to_dict(self) -> dict[str, str]:
        return {
            "trace_id": self.trace_id,
            "llmkit_request_id": self.llmkit_request_id,
            "caller_request_id": self.caller_request_id,
        }


def new_trace_identity(payload: dict[str, Any] | None = None) -> TraceIdentity:
    """Build trace identity from caller payload, generating missing IDs."""
    payload = payload or {}
    trace_id = _string_or_none(payload.get("trace_id")) or _new_id("trace")
    caller_request_id = _string_or_none(payload.get("caller_request_id")) or _new_id(
        "caller_req"
    )
    return TraceIdentity(
        trace_id=trace_id,
        llmkit_request_id=_new_id("llmkit_req"),
        caller_request_id=caller_request_id,
    )


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def _string_or_none(value: object) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None
