# SPDX-License-Identifier: AGPL-3.0-or-later
"""Codex CLI OAuth credential loading for the ChatGPT-backed Codex transport."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

CODEX_AUTH_SETTING_ID = "openai_codex_access_token"
CODEX_ACCOUNT_SETTING_ID = "openai_codex_account_id"
DEFAULT_CODEX_AUTH_PATH = Path.home() / ".codex" / "auth.json"
DEFAULT_CODEX_MODELS_PATH = Path.home() / ".codex" / "models_cache.json"
CODEX_OAUTH_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
CODEX_OAUTH_TOKEN_URL = "https://auth.openai.com/oauth/token"


@dataclass(frozen=True, slots=True)
class CodexAuthStatus:
    token: str | None
    account_id: str | None
    error: str | None
    path: Path
    expires_at: datetime | None = None


def load_codex_access_token(
    *,
    path: Path | None = None,
    now: datetime | None = None,
    refresh_expired: bool = True,
) -> CodexAuthStatus:
    """Load the Codex CLI ChatGPT OAuth access token without logging it.

    With ``refresh_expired=False`` this is a passive read: an expired token is
    reported as unavailable and no token endpoint or file write is touched.
    """
    auth_path = path or Path.home() / ".codex" / "auth.json"
    if not auth_path.exists():
        return CodexAuthStatus(
            token=None,
            account_id=None,
            error=f"Codex auth file is missing at {auth_path}.",
            path=auth_path,
        )

    try:
        data = json.loads(auth_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return CodexAuthStatus(
            token=None,
            account_id=None,
            error=f"Codex auth file at {auth_path} could not be parsed: {exc}.",
            path=auth_path,
        )

    tokens = data.get("tokens")
    token = tokens.get("access_token") if isinstance(tokens, dict) else None
    if not isinstance(token, str) or not token:
        return CodexAuthStatus(
            token=None,
            account_id=None,
            error=f"Codex auth file at {auth_path} does not contain tokens.access_token.",
            path=auth_path,
        )

    expires_at = _jwt_expiration(token)
    current = now or datetime.now(UTC)
    if expires_at is not None and current >= expires_at:
        if refresh_expired and isinstance(tokens, dict) and isinstance(tokens.get("refresh_token"), str):
            refreshed = _refresh_codex_tokens(auth_path, data, str(tokens["refresh_token"]))
            if refreshed.error is None and refreshed.token:
                return refreshed
        return CodexAuthStatus(
            token=None,
            account_id=_extract_account_id(data, token),
            error=(
                f"Codex access token in {auth_path} expired at "
                f"{expires_at.isoformat()}."
            ),
            path=auth_path,
            expires_at=expires_at,
        )

    return CodexAuthStatus(
        token=token,
        account_id=_extract_account_id(data, token),
        error=None,
        path=auth_path,
        expires_at=expires_at,
    )


def codex_login_instruction(status: CodexAuthStatus | None = None) -> str:
    """Return the operator-facing remediation for missing/expired Codex OAuth."""
    reason = status.error if status is not None and status.error else "Codex OAuth token is unavailable."
    return f"{reason} Run `codex login` to refresh ~/.codex/auth.json."


def load_codex_model_cache(*, path: Path | None = None) -> list[dict[str, Any]]:
    """Load the Codex CLI model cache without invoking the CLI."""
    cache_path = path or Path.home() / ".codex" / "models_cache.json"
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    models = data.get("models") if isinstance(data, dict) else None
    return [dict(model) for model in models if isinstance(model, dict)] if isinstance(models, list) else []


def _refresh_codex_tokens(
    auth_path: Path,
    data: dict[str, Any],
    refresh_token: str,
) -> CodexAuthStatus:
    try:
        response = httpx.post(
            CODEX_OAUTH_TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "client_id": CODEX_OAUTH_CLIENT_ID,
                "refresh_token": refresh_token,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30.0,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        return CodexAuthStatus(
            token=None,
            account_id=None,
            error=f"Codex access token refresh failed: {exc}.",
            path=auth_path,
        )

    tokens = data.get("tokens")
    if not isinstance(tokens, dict):
        tokens = {}
    access_token = payload.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        return CodexAuthStatus(
            token=None,
            account_id=None,
            error="Codex access token refresh response did not include access_token.",
            path=auth_path,
        )
    tokens["access_token"] = access_token
    if isinstance(payload.get("refresh_token"), str) and payload["refresh_token"]:
        tokens["refresh_token"] = payload["refresh_token"]
    if isinstance(payload.get("id_token"), str) and payload["id_token"]:
        tokens["id_token"] = payload["id_token"]
    account_id = _extract_account_id({"tokens": tokens}, access_token)
    if account_id:
        tokens["account_id"] = account_id
    data["tokens"] = tokens
    data["last_refresh"] = datetime.now(UTC).isoformat()

    try:
        auth_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    except Exception as exc:
        return CodexAuthStatus(
            token=None,
            account_id=account_id,
            error=f"Codex access token refreshed but could not be written to {auth_path}: {exc}.",
            path=auth_path,
        )

    return CodexAuthStatus(
        token=access_token,
        account_id=account_id,
        error=None,
        path=auth_path,
        expires_at=_jwt_expiration(access_token),
    )


def _jwt_expiration(token: str) -> datetime | None:
    parts = token.split(".")
    if len(parts) < 2:
        return None
    try:
        payload = _base64url_json(parts[1])
    except Exception:
        return None
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)):
        return None
    return datetime.fromtimestamp(float(exp), UTC)


def codex_account_id_from_token(token: str) -> str | None:
    """Extract the ChatGPT account id from a Codex access token JWT, if present."""
    return _extract_account_id({}, token)


def _extract_account_id(data: dict[str, Any], token: str) -> str | None:
    tokens = data.get("tokens")
    if isinstance(tokens, dict) and isinstance(tokens.get("account_id"), str):
        return str(tokens["account_id"])
    parts = token.split(".")
    if len(parts) < 2:
        return None
    try:
        payload = _base64url_json(parts[1])
    except Exception:
        return None
    auth = payload.get("https://api.openai.com/auth")
    if isinstance(auth, dict) and isinstance(auth.get("chatgpt_account_id"), str):
        return str(auth["chatgpt_account_id"])
    return None


def _base64url_json(value: str) -> dict[str, Any]:
    padded = value + "=" * (-len(value) % 4)
    decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
    payload = json.loads(decoded)
    return payload if isinstance(payload, dict) else {}
