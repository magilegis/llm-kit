# SPDX-License-Identifier: AGPL-3.0-or-later
"""Private SuperGrok subscription-balance polling.

This module deliberately does not participate in the public quota contract.
Provider-reported balances are retained verbatim and independently because the
monthly/default and credits views can describe different billing windows.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from llmkit.xai_auth import load_xai_access_token

_XAI_BILLING_URL = "https://cli-chat-proxy.grok.com/v1/billing"
_XAI_BILLING_HEADERS = {
    "Accept": "application/json",
    "X-XAI-Token-Auth": "xai-grok-cli",
}


class XAISubscriptionBalanceProbe:
    """Poll and privately retain xAI's two provider-reported billing views."""

    def __init__(self, path: Path, *, interval_seconds: float = 300.0) -> None:
        self.path = path
        self.interval_seconds = interval_seconds
        self._lock = threading.Lock()
        self._views: dict[str, dict[str, Any]] = {}

    def poll_once(self, access_token: str) -> dict[str, dict[str, Any]]:
        """Poll both views independently; one failure never erases the other."""
        headers = {**_XAI_BILLING_HEADERS, "Authorization": f"Bearer {access_token}"}
        for view_format, query in (("monthly", None), ("credits", {"format": "credits"})):
            polled_at = datetime.now(UTC).isoformat()
            try:
                response = httpx.get(
                    _XAI_BILLING_URL,
                    headers=headers,
                    params=query,
                    timeout=15.0,
                )
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ValueError("billing response was not a JSON object")
                view = _normalize_balance_view(view_format, payload, polled_at)
            except Exception as exc:
                with self._lock:
                    previous = dict(self._views.get(view_format, {}))
                view = {
                    **previous,
                    "format": view_format,
                    "source": "provider_poll",
                    "last_attempt_at": polled_at,
                    "last_error": str(exc),
                }
            with self._lock:
                self._views[view_format] = view
        with self._lock:
            snapshot = {key: dict(value) for key, value in self._views.items()}
        _atomic_private_json_write(
            self.path,
            {
                "provider": "xai-oauth",
                "generated_at": datetime.now(UTC).isoformat(),
                "views": snapshot,
            },
        )
        return snapshot

    def run(self, stop_event: threading.Event) -> None:
        """Poll immediately, then on a bounded cadence until server shutdown."""
        while not stop_event.is_set():
            status = load_xai_access_token()
            if status.token:
                self.poll_once(status.token)
            if stop_event.wait(self.interval_seconds):
                return


def _normalize_balance_view(
    view_format: str,
    payload: dict[str, Any],
    polled_at: str,
) -> dict[str, Any]:
    config = payload.get("config")
    if not isinstance(config, dict):
        config = payload
    current_period = _find_mapping(config, "currentPeriod") or config
    if view_format == "credits":
        limit = _first_number(config, "onDemandCap")
        used = _first_number(config, "onDemandUsed")
        prepaid_balance = _first_number(config, "prepaidBalance")
    else:
        limit = _first_number(config, "monthlyLimit", "limit")
        used = _first_number(config, "used")
        prepaid_balance = None
    remaining = limit - used if limit is not None and used is not None else prepaid_balance
    return {
        "format": view_format,
        "unit": "provider_credit",
        "limit": limit,
        "used": used,
        "remaining": remaining,
        "prepaid_balance": prepaid_balance,
        "window_start": _first_string(
            current_period,
            "billingPeriodStart",
            "start",
        )
        or _first_string(config, "billingPeriodStart"),
        "window_end": _first_string(
            current_period,
            "billingPeriodEnd",
            "end",
        )
        or _first_string(config, "billingPeriodEnd"),
        "source": "provider_poll",
        "polled_at": polled_at,
        "raw": payload,
        "last_error": None,
    }


def _find_mapping(payload: Any, key: str) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    value = payload.get(key)
    if isinstance(value, dict):
        return value
    for nested in payload.values():
        found = _find_mapping(nested, key)
        if found is not None:
            return found
    return None


def _unwrap_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        return _unwrap_number(value.get("val"))
    return None


def _first_number(payload: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = _unwrap_number(payload.get(key))
        if value is not None:
            return value
    return None


def _first_string(payload: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _atomic_private_json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        os.chmod(path, 0o600)
    except Exception:
        with suppress(OSError):
            os.close(fd)
        temporary_path.unlink(missing_ok=True)
        raise
