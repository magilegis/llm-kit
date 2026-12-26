# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fingerprint-bound endpoint verification evidence.

A successful smoke test is evidence for one concrete configuration, not for
every model that happens to share an endpoint id.  This module computes
non-secret fingerprints for the endpoint configuration, the model definition,
and the configured credential material, and checks persisted health records
against the current values.  Any mismatch invalidates the evidence; no secret
value is ever stored or emitted.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from llmkit.provider_auth import resolve_setting_value

VERIFICATION_VERSION = 2


def _digest(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def endpoint_config_fingerprint(endpoint: Any) -> str:
    """Fingerprint the connection/auth configuration, excluding model rows."""
    data = endpoint.to_dict()
    data.pop("models", None)
    return _digest({"kind": "endpoint", "version": VERIFICATION_VERSION, "config": data})


def model_config_fingerprint(model_id: str, model: Any | None = None) -> str:
    """Fingerprint one model definition (or a custom model id)."""
    if model is None:
        return _digest(
            {
                "kind": "model",
                "version": VERIFICATION_VERSION,
                "id": model_id,
                "custom": True,
            }
        )
    return _digest(
        {
            "kind": "model",
            "version": VERIFICATION_VERSION,
            "id": model_id,
            "definition": model.to_dict(),
        }
    )


def _credential_setting_ids(endpoint: Any) -> tuple[list[str], bool]:
    """Return setting ids relevant to runtime identity and whether auth is required."""
    auth_ids: list[str] = []
    for ref in sorted(
        getattr(endpoint, "auth_secret_refs", ()) or (),
        key=lambda item: (item.priority, item.id),
    ):
        if ref.id not in auth_ids:
            auth_ids.append(ref.id)
    auth_secret = getattr(endpoint, "auth_secret_id", None)
    if isinstance(auth_secret, str) and auth_secret and auth_secret not in auth_ids:
        auth_ids.append(auth_secret)
    requires_auth = bool(auth_ids)
    header_ids: list[str] = []
    for setting_id in (getattr(endpoint, "runtime_header_ids", {}) or {}).values():
        if isinstance(setting_id, str) and setting_id and setting_id not in header_ids:
            header_ids.append(setting_id)
    return [*auth_ids, *header_ids], requires_auth


def credential_fingerprint(endpoint: Any, *, passive: bool = True) -> str | None:
    """Fingerprint configured credential/header material without storing values.

    Returns ``"none"`` when the endpoint requires no credential or runtime
    header secret, and ``None`` when a required credential is not currently
    resolvable (so an unverified/missing credential cannot match stored
    verification evidence).
    """
    setting_ids, requires_auth = _credential_setting_ids(endpoint)
    if not setting_ids:
        return "none"
    entries: list[dict[str, Any]] = []
    configured_auth = False
    for setting_id in setting_ids:
        value, source = resolve_setting_value(setting_id, refresh=not passive)
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest() if value else None
        if value:
            configured_auth = True
        entries.append({"id": setting_id, "source": source, "value_sha256": digest})
    if requires_auth and not configured_auth:
        return None
    return _digest({"kind": "credentials", "version": VERIFICATION_VERSION, "entries": entries})


def verification_details(
    endpoint: Any,
    model_id: str,
    model: Any | None = None,
    *,
    passive: bool = True,
    endpoint_fingerprint: str | None = None,
    credential_fingerprint_value: str | None = None,
) -> dict[str, Any]:
    """Build the non-secret evidence block stored on a HealthState."""
    return {
        "version": VERIFICATION_VERSION,
        "endpoint_fingerprint": endpoint_fingerprint
        if endpoint_fingerprint is not None
        else endpoint_config_fingerprint(endpoint),
        "model_id": model_id,
        "model_fingerprint": model_config_fingerprint(model_id, model),
        "credential_fingerprint": credential_fingerprint_value
        if credential_fingerprint_value is not None
        else credential_fingerprint(endpoint, passive=passive),
    }


def health_matches_configuration(
    health_state: Any,
    *,
    endpoint: Any,
    model_id: str,
    model: Any | None = None,
    endpoint_fingerprint: str | None = None,
    credential_fingerprint_value: str | None = None,
) -> tuple[bool, str | None]:
    """Return whether persisted health evidence applies to this exact configuration."""
    if health_state is None:
        return False, None
    details = getattr(health_state, "details", None)
    record = details.get("verification") if isinstance(details, dict) else None
    if not isinstance(record, dict) or record.get("version") != VERIFICATION_VERSION:
        return False, "Verification evidence predates configuration-bound checks; verify again."
    current_endpoint = (
        endpoint_fingerprint
        if endpoint_fingerprint is not None
        else endpoint_config_fingerprint(endpoint)
    )
    current_model = model_config_fingerprint(model_id, model)
    current_credential = (
        credential_fingerprint_value
        if credential_fingerprint_value is not None
        else credential_fingerprint(endpoint, passive=True)
    )
    if record.get("endpoint_fingerprint") != current_endpoint:
        return False, "Endpoint configuration changed since last verification; verify again."
    if record.get("model_id") != model_id or record.get("model_fingerprint") != current_model:
        return False, "Model configuration changed or was not the verified model; verify again."
    if record.get("credential_fingerprint") != current_credential:
        return False, "Credential identity changed since last verification; verify again."
    return True, None
