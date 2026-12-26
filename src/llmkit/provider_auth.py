# SPDX-License-Identifier: AGPL-3.0-or-later
"""Passive credential inspection and provider authentication flows.

This module extends llm-kit's existing credential resolution rather than
introducing a second provider registry.  Provider identities, credential
settings and login methods are derived from :mod:`llmkit.registry` and the
existing Codex/xAI credential readers.

Two private stores are owned by llm-kit:

* ``~/.llmkit/credentials.json`` (mode 0600) stores API keys entered through
  guided setup and OAuth credentials created by llm-kit's own login flows.
* External Codex CLI and Oh My Pi credential files remain read-only during
  inspection.  ``auth/status`` never refreshes tokens, creates lock files,
  writes databases or mutates another application's credential store.

No function in this module returns a secret value in a status document.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import secrets
import tempfile
import threading
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from llmkit._config import LLMKIT_DIR
from llmkit.codex_auth import (
    CODEX_ACCOUNT_SETTING_ID,
    CODEX_AUTH_SETTING_ID,
    CODEX_OAUTH_CLIENT_ID,
    CODEX_OAUTH_TOKEN_URL,
    codex_account_id_from_token,
    load_codex_access_token,
)
from llmkit.xai_auth import (
    XAI_AUTH_SETTING_ID,
    XAI_OAUTH_CLIENT_ID,
    XAI_OAUTH_DISCOVERY_URL,
    inspect_xai_access_token,
    load_xai_access_token,
)

CODEX_PROVIDER_ID = "openai-codex"
XAI_PROVIDER_ID = "xai-oauth"
ANTIGRAVITY_PROVIDER_ID = "antigravity-cli"
ZAI_CODING_PROVIDER_ID = "zai-coding-plan"
KIMI_GLOBAL_PROVIDER_ID = "kimi-code-global"
KIMI_CN_PROVIDER_ID = "kimi-code"
ANTIGRAVITY_AUTH_SETTING_ID = "antigravity_cli_oauth_access_token"
ZAI_CODING_OAUTH_SETTING_ID = "zai_coding_oauth_access_token"
KIMI_GLOBAL_OAUTH_SETTING_ID = "kimi_code_global_oauth_access_token"
KIMI_CN_OAUTH_SETTING_ID = "kimi_code_oauth_access_token"
ANTHROPIC_PROVIDER_ID = "anthropic"
ANTHROPIC_AUTH_SETTING_ID = "anthropic_oauth_access_token"
OPENROUTER_PROVIDER_ID = "openrouter"
OPENROUTER_AUTH_SETTING_ID = "openrouter_api_key"
GOOGLE_AI_ULTRA_PROVIDER_ID = "google-ai-ultra"
GOOGLE_AI_ULTRA_AUTH_SETTING_ID = "google_ai_ultra_oauth_access_token"
GITHUB_COPILOT_PROVIDER_ID = "github-copilot"
GITHUB_COPILOT_AUTH_SETTING_ID = "github_copilot_oauth_access_token"
CURSOR_PROVIDER_ID = "cursor"
CURSOR_AUTH_SETTING_ID = "cursor_oauth_access_token"
DEVIN_PROVIDER_ID = "devin"
DEVIN_AUTH_SETTING_ID = "devin_oauth_access_token"
KIRO_PROVIDER_ID = "kiro"
KIRO_AUTH_SETTING_ID = "kiro_oauth_access_token"

OAUTH_PROVIDERS: dict[str, dict[str, Any]] = {
    CODEX_PROVIDER_ID: {
        "display_name": "OpenAI Codex (ChatGPT subscription)",
        "login_methods": ["device_code", "browser"],
        "setting_id": CODEX_AUTH_SETTING_ID,
        "env_candidates": [],
    },
    XAI_PROVIDER_ID: {
        "display_name": "xAI Grok (SuperGrok subscription)",
        "login_methods": ["device_code"],
        "setting_id": XAI_AUTH_SETTING_ID,
        "env_candidates": [],
    },
    ANTIGRAVITY_PROVIDER_ID: {
        "display_name": "Google Antigravity CLI (official agy ACP sign-in)",
        "login_methods": ["browser"],
        "setting_id": ANTIGRAVITY_AUTH_SETTING_ID,
        "env_candidates": [],
    },
    ZAI_CODING_PROVIDER_ID: {
        "display_name": "Z.ai GLM Coding Plan (sign-in)",
        "login_methods": ["browser"],
        "setting_id": ZAI_CODING_OAUTH_SETTING_ID,
        "env_candidates": [],
    },
    KIMI_GLOBAL_PROVIDER_ID: {
        "display_name": "Kimi Code Global (kimi.ai subscription)",
        "login_methods": ["device_code"],
        "setting_id": KIMI_GLOBAL_OAUTH_SETTING_ID,
        "env_candidates": ["KIMI_CODE_GLOBAL_API_KEY"],
    },
    KIMI_CN_PROVIDER_ID: {
        "display_name": "Kimi Code China (kimi.com subscription)",
        "login_methods": ["device_code"],
        "setting_id": KIMI_CN_OAUTH_SETTING_ID,
        "env_candidates": ["KIMI_API_KEY", "KIMI_CODE_API_KEY"],
    },
    ANTHROPIC_PROVIDER_ID: {
        "display_name": "Anthropic Claude Pro/Max",
        "login_methods": ["browser"],
        "setting_id": ANTHROPIC_AUTH_SETTING_ID,
        "env_candidates": ["ANTHROPIC_API_KEY"],
    },
    OPENROUTER_PROVIDER_ID: {
        "display_name": "OpenRouter (OAuth sign-in)",
        "login_methods": ["browser"],
        "setting_id": OPENROUTER_AUTH_SETTING_ID,
        "env_candidates": ["OPENROUTER_API_KEY"],
        "result_kind": "api_key",
    },
    GOOGLE_AI_ULTRA_PROVIDER_ID: {
        "display_name": "Google AI Ultra (DPoP-bound sign-in)",
        "login_methods": ["browser"],
        "setting_id": GOOGLE_AI_ULTRA_AUTH_SETTING_ID,
        "env_candidates": [],
    },
    GITHUB_COPILOT_PROVIDER_ID: {
        "display_name": "GitHub Copilot",
        "login_methods": ["device_code"],
        "setting_id": GITHUB_COPILOT_AUTH_SETTING_ID,
        "env_candidates": ["COPILOT_GITHUB_TOKEN"],
    },
    CURSOR_PROVIDER_ID: {
        "display_name": "Cursor",
        "login_methods": ["device_code"],
        "setting_id": CURSOR_AUTH_SETTING_ID,
        "env_candidates": ["CURSOR_ACCESS_TOKEN"],
    },
    DEVIN_PROVIDER_ID: {
        "display_name": "Devin",
        "login_methods": ["browser"],
        "setting_id": DEVIN_AUTH_SETTING_ID,
        "env_candidates": ["DEVIN_API_KEY"],
    },
    KIRO_PROVIDER_ID: {
        "display_name": "Kiro",
        "login_methods": ["device_code"],
        "setting_id": KIRO_AUTH_SETTING_ID,
        "env_candidates": ["KIRO_API_KEY"],
    },
}

OAUTH_MIXED_API_KEY_PROVIDERS = {
    provider
    for provider, config in OAUTH_PROVIDERS.items()
    if config.get("result_kind") == "api_key"
}

OAUTH_SETTING_TO_PROVIDER: dict[str, str] = {
    str(config["setting_id"]): provider
    for provider, config in OAUTH_PROVIDERS.items()
}
OAUTH_SETTING_TO_PROVIDER[CODEX_ACCOUNT_SETTING_ID] = CODEX_PROVIDER_ID

CODEX_AUTHORIZE_URL = "https://auth.openai.com/oauth/authorize"
CODEX_DEVICE_USER_CODE_URL = "https://auth.openai.com/api/accounts/deviceauth/usercode"
CODEX_DEVICE_TOKEN_URL = "https://auth.openai.com/api/accounts/deviceauth/token"
CODEX_DEVICE_VERIFICATION_URI = "https://auth.openai.com/codex/device"
CODEX_DEVICE_REDIRECT_URI = "https://auth.openai.com/deviceauth/callback"
CODEX_BROWSER_REDIRECT_URI = "http://localhost:1455/auth/callback"
CODEX_OAUTH_SCOPE = "openid profile email offline_access"
XAI_DEVICE_CODE_URL = "https://auth.x.ai/oauth2/device/code"
XAI_TOKEN_URL = "https://auth.x.ai/oauth2/token"
XAI_SCOPE = "openid profile email offline_access grok-cli:access api:access"

_CREDENTIALS_LOCK = threading.RLock()
_SESSION_LOCK = threading.RLock()
_LOGIN_SESSIONS: dict[str, dict[str, Any]] = {}


class CredentialStoreError(ValueError):
    """Raised when the private llm-kit credential store cannot be used."""


def credentials_path() -> Path:
    """Return the private llm-kit credentials file path."""
    configured = os.environ.get("LLMKIT_CREDENTIALS_FILE")
    if configured:
        return Path(configured).expanduser()
    return LLMKIT_DIR / "credentials.json"


def _empty_store() -> dict[str, Any]:
    return {"version": 1, "api_keys": {}, "oauth": {}}


def _normalize_store(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise CredentialStoreError("llm-kit credentials file must contain a JSON object")
    api_keys = raw.get("api_keys")
    oauth = raw.get("oauth")
    if api_keys is None:
        api_keys = {}
    if oauth is None:
        oauth = {}
    if not isinstance(api_keys, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in api_keys.items()
    ):
        raise CredentialStoreError("credentials.api_keys must map setting ids to strings")
    if not isinstance(oauth, dict) or not all(
        isinstance(k, str) and isinstance(v, dict) for k, v in oauth.items()
    ):
        raise CredentialStoreError("credentials.oauth must map provider ids to objects")
    return {"version": 1, "api_keys": dict(api_keys), "oauth": dict(oauth)}


def read_store() -> dict[str, Any]:
    """Read the private store without creating files or directories."""
    path = credentials_path()
    if not path.exists():
        return _empty_store()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CredentialStoreError(f"llm-kit credentials file could not be parsed: {exc}") from exc
    return _normalize_store(raw)


def _write_store(document: dict[str, Any]) -> None:
    path = credentials_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with suppress(OSError):
        os.chmod(path.parent, 0o700)
    lock_path = path.with_name(f".{path.name}.lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        sys_fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        temporary_path = Path(temporary_name)
        try:
            os.fchmod(sys_fd, 0o600)
            with os.fdopen(sys_fd, "w", encoding="utf-8") as handle:
                json.dump(document, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
            os.chmod(path, 0o600)
        except Exception:
            with suppress(OSError):
                os.close(sys_fd)
            temporary_path.unlink(missing_ok=True)
            raise
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _update_store(mutator: Any) -> dict[str, Any]:
    with _CREDENTIALS_LOCK:
        try:
            store = read_store()
        except CredentialStoreError:
            store = _empty_store()
        result = mutator(store)
        _write_store(store)
        return result if isinstance(result, dict) else store


def _env_candidates(setting_id: str) -> list[str]:
    from llmkit.registry import list_setting_env_candidates

    return list(list_setting_env_candidates(setting_id))


def resolve_api_key(setting_id: str) -> tuple[str | None, str | None]:
    """Return ``(value, safe_source)`` for an API-key setting (internal use)."""
    for env_name in _env_candidates(setting_id):
        value = os.environ.get(env_name)
        if value:
            return value, f"environment:{env_name}"
    try:
        store = read_store()
    except CredentialStoreError:
        store = _empty_store()
    stored = store["api_keys"].get(setting_id)
    if isinstance(stored, str) and stored:
        return stored, "llm-kit"
    return None, None


def set_api_key(setting_id: str, value: str) -> dict[str, Any]:
    """Persist an API key in llm-kit's private credentials file."""
    if not isinstance(setting_id, str) or not setting_id.strip():
        raise ValueError("setting_id must be a non-empty string")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("api_key must be a non-empty string")
    setting = setting_id.strip()

    def mutate(store: dict[str, Any]) -> None:
        store["api_keys"][setting] = value.strip()

    _update_store(mutate)
    return api_key_status(setting)


def remove_api_key(setting_id: str) -> bool:
    """Remove a stored API key; environment credentials are never touched."""
    removed = False

    def mutate(store: dict[str, Any]) -> None:
        nonlocal removed
        removed = setting_id in store["api_keys"]
        store["api_keys"].pop(setting_id, None)

    _update_store(mutate)
    return removed


def api_key_status(setting_id: str) -> dict[str, Any]:
    """Describe an API-key setting without exposing its value."""
    env_candidates = _env_candidates(setting_id)
    value, source = resolve_api_key(setting_id)
    stored = False
    store_error = None
    try:
        stored = bool(read_store()["api_keys"].get(setting_id))
    except CredentialStoreError as exc:
        store_error = str(exc)
    result: dict[str, Any] = {
        "setting_id": setting_id,
        "kind": "api_key",
        "configured": bool(value),
        "state": "configured" if value else ("error" if store_error else "missing"),
        "source": source,
        "env_candidates": env_candidates,
        "stored": stored,
        "expired": False,
        "refreshable": False,
    }
    if store_error:
        result["error"] = store_error
    return result


def _epoch_from_iso(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _iso_from_epoch(value: Any) -> str | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        return datetime.fromtimestamp(float(value), UTC).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def _stored_oauth_entry(provider: str) -> dict[str, Any] | None:
    try:
        entry = read_store()["oauth"].get(provider)
    except CredentialStoreError:
        return None
    return dict(entry) if isinstance(entry, dict) else None


def _stored_entry_valid(entry: dict[str, Any] | None, *, now: float) -> bool:
    if not isinstance(entry, dict):
        return False
    token = entry.get("access_token")
    if not isinstance(token, str) or not token:
        return False
    expires = entry.get("expires_at")
    if isinstance(expires, (int, float)) and not isinstance(expires, bool):
        return float(expires) > now
    expires_iso = _epoch_from_iso(entry.get("expires_at_iso"))
    return expires_iso is None or expires_iso > now


def _stored_status(provider: str, entry: dict[str, Any] | None, *, now: float) -> dict[str, Any]:
    if entry is None:
        return {"present": False, "configured": False, "state": "missing"}
    token = entry.get("access_token")
    if not isinstance(token, str) or not token:
        return {"present": True, "configured": False, "state": "missing"}
    expires = entry.get("expires_at")
    if not isinstance(expires, (int, float)) or isinstance(expires, bool):
        expires = _epoch_from_iso(entry.get("expires_at_iso"))
    expires_at = _iso_from_epoch(expires)
    expired = isinstance(expires, (int, float)) and not isinstance(expires, bool) and float(expires) <= now
    refreshable = bool(isinstance(entry.get("refresh_token"), str) and entry.get("refresh_token"))
    account_id = entry.get("account_id")
    email = entry.get("email")
    result = {
        "present": True,
        "configured": not expired,
        "state": "expired" if expired else "configured",
        "expired": expired,
        "refreshable": refreshable,
        "expires_at": expires_at,
        "account_id": account_id if isinstance(account_id, str) and account_id else None,
        "source": "llm-kit",
    }
    if isinstance(email, str) and email:
        result["email"] = email
    return result


def _env_oauth_token(provider: str) -> tuple[str | None, str | None]:
    config = OAUTH_PROVIDERS.get(provider, {})
    for env_name in config.get("env_candidates", []) or []:
        value = os.environ.get(env_name)
        if value:
            return value, f"environment:{env_name}"
    return None, None


def _external_oauth_status(provider: str, *, now: float) -> dict[str, Any]:
    """Passive read of an existing external credential or explicit env token."""
    del now
    env_token, env_source = _env_oauth_token(provider)
    if env_token:
        return {
            "present": False,
            "configured": True,
            "state": "configured",
            "expired": False,
            "refreshable": False,
            "expires_at": None,
            "account_id": None,
            "source": env_source,
        }
    now = time.time()
    if provider == CODEX_PROVIDER_ID:
        status = load_codex_access_token(refresh_expired=False)
        path = "~/.codex/auth.json"
        # Determine expiry from the passive reader without asking it to refresh.
        if status.token:
            return {
                "present": True,
                "configured": True,
                "state": "configured",
                "expired": False,
                "refreshable": True,
                "expires_at": status.expires_at.isoformat() if status.expires_at else None,
                "account_id": status.account_id,
                "source": f"external:{path}",
            }
        expired = status.expires_at is not None and status.expires_at.timestamp() <= now
        path_exists = status.path.exists()
        return {
            "present": path_exists,
            "configured": False,
            "state": ("expired" if expired else "error") if path_exists else "missing",
            "expired": expired,
            "refreshable": bool(expired and path_exists),
            "expires_at": status.expires_at.isoformat() if status.expires_at else None,
            "account_id": status.account_id,
            "source": f"external:{path}" if path_exists else None,
            "error": status.error if path_exists else None,
        }
    if provider == XAI_PROVIDER_ID:
        status = inspect_xai_access_token(now=datetime.now(UTC))
        path = "~/.omp/agent/agent.db"
        if status.token:
            return {
                "present": True,
                "configured": True,
                "state": "configured",
                "expired": False,
                "refreshable": True,
                "expires_at": status.expires_at.isoformat() if status.expires_at else None,
                "account_id": None,
                "source": f"external:{path}",
            }
        expired = status.expires_at is not None and status.expires_at.timestamp() <= now
        path_exists = status.path.exists()
        return {
            "present": path_exists,
            "configured": False,
            "state": ("expired" if expired else "error") if path_exists else "missing",
            "expired": expired,
            "refreshable": bool(expired and path_exists),
            "expires_at": status.expires_at.isoformat() if status.expires_at else None,
            "account_id": None,
            "source": f"external:{path}" if path_exists else None,
            "error": status.error if path_exists else None,
        }
    return {
        "present": False,
        "configured": False,
        "state": "missing",
        "expired": False,
        "refreshable": False,
        "expires_at": None,
        "account_id": None,
        "source": None,
    }


def oauth_status(provider: str, *, now: float | None = None) -> dict[str, Any]:
    """Return a passive (no refresh, no write) status for an OAuth provider."""
    current = time.time() if now is None else now
    config = OAUTH_PROVIDERS.get(provider)
    if config is None:
        return {
            "setting_id": None,
            "kind": "oauth",
            "configured": False,
            "state": "unsupported",
            "source": None,
            "expired": False,
            "refreshable": False,
            "login_methods": [],
            "login_available": False,
        }
    if provider in OAUTH_MIXED_API_KEY_PROVIDERS:
        setting_id = str(config["setting_id"])
        api_status = api_key_status(setting_id)
        active = {
            "provider": provider,
            "display_name": config["display_name"],
            "setting_id": setting_id,
            "kind": "api_key",
            "configured": bool(api_status.get("configured")),
            "state": api_status.get("state"),
            "source": api_status.get("source"),
            "expired": False,
            "refreshable": False,
            "login_methods": list(config["login_methods"]),
            "login_available": True,
        }
        return active
    stored_entry = _stored_oauth_entry(provider)
    stored = _stored_status(provider, stored_entry, now=current)
    external = _external_oauth_status(provider, now=current)
    if stored.get("configured"):
        active = dict(stored)
        active["external_present"] = bool(external.get("present"))
    else:
        # Prefer an explicit expired stored credential for truthful remediation,
        # while exposing the external passive state alongside it.
        if stored.get("present"):
            active = dict(stored)
            active["external_present"] = bool(external.get("present"))
            active["external_state"] = external.get("state")
        else:
            active = dict(external)
    active.update(
        {
            "provider": provider,
            "display_name": config["display_name"],
            "setting_id": config["setting_id"],
            "kind": "oauth",
            "login_methods": list(config["login_methods"]),
            "login_available": True,
        }
    )
    active.pop("present", None)
    return active


def setting_status(setting_id: str) -> dict[str, Any]:
    if setting_id == CODEX_ACCOUNT_SETTING_ID:
        status = oauth_status(CODEX_PROVIDER_ID)
        return {
            "setting_id": setting_id,
            "kind": "oauth_account",
            "configured": bool(status.get("configured") and status.get("account_id")),
            "state": status.get("state"),
            "source": status.get("source"),
            "expired": bool(status.get("expired")),
            "refreshable": bool(status.get("refreshable")),
        }
    provider = OAUTH_SETTING_TO_PROVIDER.get(setting_id)
    if provider is not None:
        if provider in OAUTH_MIXED_API_KEY_PROVIDERS:
            return api_key_status(setting_id)
        status = dict(oauth_status(provider))
        status["setting_id"] = setting_id
        return status
    return api_key_status(setting_id)


def load_stored_oauth_entry(provider: str) -> dict[str, Any] | None:
    """Return a private copy of the stored OAuth entry for runtime transports."""
    return _stored_oauth_entry(provider)


def _store_oauth_entry(provider: str, entry: dict[str, Any]) -> None:
    updated = {**entry, "updated_at": datetime.now(UTC).isoformat()}

    def mutate(store: dict[str, Any]) -> None:
        store["oauth"][provider] = updated

    _update_store(mutate)


def _refresh_antigravity_stored(entry: dict[str, Any]) -> dict[str, Any]:
    from llmkit.antigravity_cli import AntigravityCliError, refresh_antigravity_token

    try:
        refreshed = refresh_antigravity_token(str(entry.get("refresh_token") or ""))
    except AntigravityCliError as exc:
        raise ValueError(str(exc)) from exc
    updated = {
        **entry,
        "access_token": refreshed["access_token"],
        "refresh_token": refreshed["refresh_token"],
        "expires_at": refreshed["expires_at"],
    }
    if refreshed.get("email"):
        updated["email"] = refreshed["email"]
    if refreshed.get("account_id"):
        updated["account_id"] = refreshed["account_id"]
    _store_oauth_entry(ANTIGRAVITY_PROVIDER_ID, updated)
    return {
        "access_token": updated["access_token"],
        "account_id": updated.get("account_id"),
        "email": updated.get("email"),
        "source": "llm-kit",
        "error": None,
    }


def _refresh_zai_stored(entry: dict[str, Any]) -> dict[str, Any]:
    from llmkit.oauth_flows import refresh_zai_token

    refreshed = refresh_zai_token(entry)
    updated = {**entry, **refreshed}
    _store_oauth_entry(ZAI_CODING_PROVIDER_ID, updated)
    return {
        "access_token": updated["access_token"],
        "account_id": updated.get("account_id"),
        "email": updated.get("email"),
        "source": "llm-kit",
        "error": None,
    }


def _refresh_kimi_stored(provider: str, entry: dict[str, Any]) -> dict[str, Any]:
    from llmkit.oauth_flows import KIMI_CN_AUTH_BASE, KIMI_GLOBAL_AUTH_BASE, refresh_kimi_token

    auth_base = KIMI_GLOBAL_AUTH_BASE if provider == KIMI_GLOBAL_PROVIDER_ID else KIMI_CN_AUTH_BASE
    refreshed = refresh_kimi_token(entry, auth_base=auth_base)
    updated = {**entry, **refreshed}
    _store_oauth_entry(provider, updated)
    return {
        "access_token": updated["access_token"],
        "account_id": updated.get("account_id"),
        "email": updated.get("email"),
        "source": "llm-kit",
        "error": None,
    }


def _refresh_generic_stored(provider: str, entry: dict[str, Any], upstream_builder: Any) -> dict[str, Any]:
    updated = upstream_builder(entry)
    _store_oauth_entry(provider, updated)
    result = {
        "access_token": updated.get("access_token"),
        "account_id": updated.get("account_id"),
        "source": "llm-kit",
        "error": None,
    }
    if updated.get("email"):
        result["email"] = updated.get("email")
    return result


def _refresh_anthropic_stored(entry: dict[str, Any]) -> dict[str, Any]:
    from llmkit.oauth_flows import refresh_anthropic_token

    return _refresh_generic_stored(ANTHROPIC_PROVIDER_ID, entry, refresh_anthropic_token)


def _refresh_google_ai_ultra_stored(entry: dict[str, Any]) -> dict[str, Any]:
    from llmkit.oauth_flows import refresh_google_ai_ultra_token

    return _refresh_generic_stored(GOOGLE_AI_ULTRA_PROVIDER_ID, entry, refresh_google_ai_ultra_token)


def _refresh_cursor_stored(entry: dict[str, Any]) -> dict[str, Any]:
    from llmkit.oauth_flows import refresh_cursor_token

    return _refresh_generic_stored(CURSOR_PROVIDER_ID, entry, refresh_cursor_token)


def _refresh_devin_stored(entry: dict[str, Any]) -> dict[str, Any]:
    from llmkit.oauth_flows import refresh_devin_token

    return _refresh_generic_stored(DEVIN_PROVIDER_ID, entry, refresh_devin_token)


def _refresh_kiro_stored(entry: dict[str, Any]) -> dict[str, Any]:
    from llmkit.oauth_flows import refresh_kiro_token

    return _refresh_generic_stored(KIRO_PROVIDER_ID, entry, refresh_kiro_token)


def _refresh_github_copilot_stored(entry: dict[str, Any]) -> dict[str, Any]:
    token = entry.get("refresh_token") or entry.get("access_token")
    if not isinstance(token, str) or not token:
        raise ValueError("GitHub Copilot credential has no token")
    updated = {
        **entry,
        "access_token": token,
        "refresh_token": token,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    _store_oauth_entry(GITHUB_COPILOT_PROVIDER_ID, updated)
    return {"access_token": token, "account_id": None, "source": "llm-kit", "error": None}


def resolve_oauth_credential(
    provider: str, *, refresh: bool = True
) -> dict[str, Any]:
    """Resolve a usable OAuth credential internally (never returned in status)."""
    if provider in OAUTH_MIXED_API_KEY_PROVIDERS:
        config = OAUTH_PROVIDERS[provider]
        value, source = resolve_api_key(str(config["setting_id"]))
        return {"access_token": value, "account_id": None, "source": source, "error": None if value else "API key is not configured"}
    stored_entry = _stored_oauth_entry(provider)
    now = time.time()
    if stored_entry is not None:
        # An explicit llm-kit credential is authoritative. If it is present but
        # expired, invalid, or fails to refresh, never silently switch to an
        # external application account or environment token: the user selected
        # this credential source, and account substitution could send a request
        # or consume quota under a different identity.
        if _stored_entry_valid(stored_entry, now=now):
            result = {
                "access_token": str(stored_entry["access_token"]),
                "account_id": stored_entry.get("account_id"),
                "source": "llm-kit",
                "error": None,
            }
            if stored_entry.get("email"):
                result["email"] = stored_entry.get("email")
            return result
        stored_error = "OAuth access token expired"
        if (
            isinstance(stored_entry.get("access_token"), str)
            and stored_entry.get("access_token")
            and isinstance(stored_entry.get("refresh_token"), str)
            and stored_entry.get("refresh_token")
        ):
            if refresh:
                try:
                    if provider == CODEX_PROVIDER_ID:
                        refreshed = _refresh_codex_stored(stored_entry)
                    elif provider == XAI_PROVIDER_ID:
                        refreshed = _refresh_xai_stored(stored_entry)
                    elif provider == ANTIGRAVITY_PROVIDER_ID:
                        refreshed = _refresh_antigravity_stored(stored_entry)
                    elif provider == ZAI_CODING_PROVIDER_ID:
                        refreshed = _refresh_zai_stored(stored_entry)
                    elif provider in {KIMI_GLOBAL_PROVIDER_ID, KIMI_CN_PROVIDER_ID}:
                        refreshed = _refresh_kimi_stored(provider, stored_entry)
                    elif provider == ANTHROPIC_PROVIDER_ID:
                        refreshed = _refresh_anthropic_stored(stored_entry)
                    elif provider == GOOGLE_AI_ULTRA_PROVIDER_ID:
                        refreshed = _refresh_google_ai_ultra_stored(stored_entry)
                    elif provider == GITHUB_COPILOT_PROVIDER_ID:
                        refreshed = _refresh_github_copilot_stored(stored_entry)
                    elif provider == CURSOR_PROVIDER_ID:
                        refreshed = _refresh_cursor_stored(stored_entry)
                    elif provider == DEVIN_PROVIDER_ID:
                        refreshed = _refresh_devin_stored(stored_entry)
                    elif provider == KIRO_PROVIDER_ID:
                        refreshed = _refresh_kiro_stored(stored_entry)
                    else:
                        raise ValueError(f"unsupported OAuth provider: {provider}")
                    return refreshed
                except Exception as exc:
                    stored_error = f"OAuth refresh failed: {exc}"
        elif not isinstance(stored_entry.get("access_token"), str) or not stored_entry.get("access_token"):
            stored_error = "OAuth credential entry is invalid"
        return {
            "access_token": None,
            "account_id": stored_entry.get("account_id"),
            "source": None,
            "error": stored_error,
        }

    if provider == CODEX_PROVIDER_ID:
        external = load_codex_access_token(refresh_expired=refresh)
        if external.token:
            return {
                "access_token": external.token,
                "account_id": external.account_id,
                "source": "external:~/.codex/auth.json",
                "error": None,
            }
        return {
            "access_token": None,
            "account_id": external.account_id,
            "source": None,
            "error": external.error,
        }
    if provider == XAI_PROVIDER_ID:
        external = load_xai_access_token(refresh_expired=refresh)
        if external.token:
            return {
                "access_token": external.token,
                "account_id": None,
                "source": "external:~/.omp/agent/agent.db",
                "error": None,
            }
        return {
            "access_token": None,
            "account_id": None,
            "source": None,
            "error": external.error,
        }
    if provider in OAUTH_PROVIDERS:
        env_token, env_source = _env_oauth_token(provider)
        if env_token:
            return {
                "access_token": env_token,
                "account_id": None,
                "source": env_source,
                "error": None,
            }
        return {
            "access_token": None,
            "account_id": None,
            "source": None,
            "error": "OAuth credential is not configured",
        }
    return {"access_token": None, "account_id": None, "source": None, "error": "unsupported OAuth provider"}


def resolve_setting_value(
    setting_id: str | None, *, refresh: bool = True
) -> tuple[str | None, str | None]:
    """Internal resolver used by Service; returns ``(value, source)``.

    ``refresh=False`` performs a strictly passive resolution (no token refresh
    or writes) for status/verification checks.
    """
    if setting_id is None:
        return None, None
    if setting_id == CODEX_ACCOUNT_SETTING_ID:
        result = resolve_oauth_credential(CODEX_PROVIDER_ID, refresh=refresh)
        return result["account_id"], result["source"]
    provider = OAUTH_SETTING_TO_PROVIDER.get(setting_id)
    if provider is not None:
        if provider in OAUTH_MIXED_API_KEY_PROVIDERS:
            return resolve_api_key(setting_id)
        result = resolve_oauth_credential(provider, refresh=refresh)
        return result["access_token"], result["source"]
    return resolve_api_key(setting_id)


def endpoint_credential_status(endpoint: Any) -> dict[str, Any]:
    """Describe all credentials that can serve one endpoint, without values."""
    from llmkit.types import AuthSecretRef

    refs: list[AuthSecretRef] = sorted(
        getattr(endpoint, "auth_secret_refs", ()) or (),
        key=lambda item: (item.priority, item.id),
    )
    settings: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ref in refs:
        if ref.id in seen:
            continue
        seen.add(ref.id)
        status = setting_status(ref.id)
        status = {
            **status,
            "tier": ref.tier,
            "priority": ref.priority,
            "quota_scope": ref.quota_scope,
            "role": "ref",
        }
        settings.append(status)
    auth_secret = getattr(endpoint, "auth_secret_id", None)
    if isinstance(auth_secret, str) and auth_secret and auth_secret not in seen:
        seen.add(auth_secret)
        settings.append({**setting_status(auth_secret), "role": "primary"})
    if not settings:
        return {
            "required": False,
            "configured": True,
            "state": "not_required",
            "source": None,
            "settings": [],
            "authentication_required": False,
        }
    configured = [item for item in settings if item.get("configured")]
    expired = [item for item in settings if item.get("state") == "expired"]
    errored = [item for item in settings if item.get("state") == "error"]
    if configured:
        state = "configured"
    elif expired:
        state = "expired"
    elif errored:
        state = "error"
    else:
        state = "missing"
    return {
        "required": True,
        "configured": bool(configured),
        "state": state,
        "source": configured[0].get("source") if configured else None,
        "settings": settings,
        "authentication_required": not bool(configured),
    }


def all_credential_statuses() -> dict[str, Any]:
    """Build the complete passive ``auth/status`` document."""
    from llmkit.registry import get_endpoints

    settings: dict[str, dict[str, Any]] = {}
    endpoints: dict[str, dict[str, Any]] = {}
    for endpoint in get_endpoints():
        summary = endpoint_credential_status(endpoint)
        endpoints[endpoint.id] = {
            "required": summary["required"],
            "configured": summary["configured"],
            "state": summary["state"],
            "source": summary.get("source"),
            "authentication_required": summary["authentication_required"],
        }
        for item in summary["settings"]:
            setting_id = item.get("setting_id")
            if isinstance(setting_id, str):
                existing = settings.get(setting_id)
                safe = {key: value for key, value in item.items() if key not in {"tier", "priority", "quota_scope", "role"}}
                if existing is None:
                    settings[setting_id] = safe
                elif safe.get("configured") and not existing.get("configured"):
                    settings[setting_id] = safe
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "passive": True,
        "refresh_performed": False,
        "credential_store_modified": False,
        "providers": {
            provider: {
                **oauth_status(provider),
            }
            for provider in OAUTH_PROVIDERS
        },
        "settings": settings,
        "endpoints": endpoints,
    }


# --------------------------------------------------------------------------- #
# OAuth refresh (only for llm-kit's own stored credentials)
# --------------------------------------------------------------------------- #


def _token_expiry(expires_in: Any, *, skew: float = 300.0) -> float:
    if not isinstance(expires_in, (int, float)) or isinstance(expires_in, bool) or expires_in <= 0:
        expires_in = 3600
    return time.time() + float(expires_in) - skew


def _refresh_codex_stored(entry: dict[str, Any]) -> dict[str, Any]:
    refresh_token = entry.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token:
        raise ValueError("stored Codex credential has no refresh token")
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
    access = payload.get("access_token") if isinstance(payload, dict) else None
    if not isinstance(access, str) or not access:
        raise ValueError("Codex refresh response did not include access_token")
    new_refresh = payload.get("refresh_token") if isinstance(payload, dict) else None
    if not isinstance(new_refresh, str) or not new_refresh:
        new_refresh = refresh_token
    expires_at = _token_expiry(payload.get("expires_in") if isinstance(payload, dict) else None)
    account_id = codex_account_id_from_token(access) or entry.get("account_id")
    updated = {
        **entry,
        "access_token": access,
        "refresh_token": new_refresh,
        "expires_at": expires_at,
        "account_id": account_id,
        "updated_at": datetime.now(UTC).isoformat(),
    }

    def mutate(store: dict[str, Any]) -> None:
        store["oauth"][CODEX_PROVIDER_ID] = updated

    _update_store(mutate)
    return {
        "access_token": access,
        "account_id": account_id,
        "source": "llm-kit",
        "error": None,
    }


def _validated_xai_url(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"xAI OAuth discovery response has no {field}")
    parsed = urlparse(value)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (host == "x.ai" or host.endswith(".x.ai")):
        raise ValueError(f"xAI OAuth {field} must use HTTPS on x.ai")
    return value


def _refresh_xai_stored(entry: dict[str, Any]) -> dict[str, Any]:
    refresh_token = entry.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token:
        raise ValueError("stored xAI credential has no refresh token")
    discovery = httpx.get(XAI_OAUTH_DISCOVERY_URL, timeout=15.0)
    discovery.raise_for_status()
    discovery_payload = discovery.json()
    token_url = _validated_xai_url(
        discovery_payload.get("token_endpoint")
        if isinstance(discovery_payload, dict)
        else None,
        "token_endpoint",
    )
    response = httpx.post(
        token_url,
        data={
            "grant_type": "refresh_token",
            "client_id": XAI_OAUTH_CLIENT_ID,
            "refresh_token": refresh_token,
        },
        headers={"Accept": "application/json"},
        timeout=20.0,
    )
    response.raise_for_status()
    payload = response.json()
    access = payload.get("access_token") if isinstance(payload, dict) else None
    if not isinstance(access, str) or not access:
        raise ValueError("xAI refresh response did not include access_token")
    rotated = payload.get("refresh_token") if isinstance(payload, dict) else None
    if not isinstance(rotated, str) or not rotated:
        rotated = refresh_token
    expires_at = _token_expiry(payload.get("expires_in") if isinstance(payload, dict) else None)
    updated = {
        **entry,
        "access_token": access,
        "refresh_token": rotated,
        "expires_at": expires_at,
        "updated_at": datetime.now(UTC).isoformat(),
    }

    def mutate(store: dict[str, Any]) -> None:
        store["oauth"][XAI_PROVIDER_ID] = updated

    _update_store(mutate)
    return {
        "access_token": access,
        "account_id": None,
        "source": "llm-kit",
        "error": None,
    }


# --------------------------------------------------------------------------- #
# Interactive login flow sessions
# --------------------------------------------------------------------------- #


def _session_public(session: dict[str, Any]) -> dict[str, Any]:
    public = {
        "session_id": session["session_id"],
        "provider": session["provider"],
        "method": session["method"],
        "status": session["status"],
        "interval": session.get("interval", 5),
        "expires_at": _iso_from_epoch(session.get("expires_at")),
        "created_at": session.get("created_at"),
    }
    for key in ("user_code", "verification_uri", "verification_uri_complete", "auth_url", "instructions"):
        if session.get(key):
            public[key] = session[key]
    if session.get("error"):
        public["error"] = session["error"]
    if session.get("status") == "complete":
        public["auth_status"] = oauth_status(session["provider"])
    return public


def _safe_oauth_error(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except Exception:
        payload = None
    if isinstance(payload, dict):
        code = payload.get("error")
        description = payload.get("error_description")
        if isinstance(code, str) and code:
            if isinstance(description, str) and description:
                return f"{code}: {description[:200]}"
            return code
    return f"HTTP {response.status_code}"


def _post_form(url: str, data: dict[str, str], *, timeout: float = 20.0) -> httpx.Response:
    return httpx.post(
        url,
        data=data,
        headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
        timeout=timeout,
    )


def _start_xai_device() -> dict[str, Any]:
    response = _post_form(
        XAI_DEVICE_CODE_URL,
        {
            "client_id": XAI_OAUTH_CLIENT_ID,
            "scope": XAI_SCOPE,
            "referrer": "llm-kit",
        },
    )
    if not response.is_success:
        raise ValueError(f"xAI device authorization failed: {_safe_oauth_error(response)}")
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("xAI device authorization returned invalid JSON")
    device_code = payload.get("device_code")
    user_code = payload.get("user_code")
    verification_uri = payload.get("verification_uri")
    if not all(isinstance(v, str) and v for v in (device_code, user_code, verification_uri)):
        raise ValueError("xAI device authorization response missing required fields")
    parsed = urlparse(str(verification_uri))
    if parsed.scheme != "https":
        raise ValueError("xAI verification URI must use HTTPS")
    interval = payload.get("interval")
    expires_in = payload.get("expires_in")
    interval_seconds = int(interval) if isinstance(interval, (int, float)) and interval > 0 else 5
    expires_seconds = int(expires_in) if isinstance(expires_in, (int, float)) and expires_in > 0 else 600
    complete_uri = payload.get("verification_uri_complete")
    if isinstance(complete_uri, str) and complete_uri:
        if urlparse(complete_uri).scheme != "https":
            complete_uri = None
    else:
        complete_uri = None
    return {
        "provider": XAI_PROVIDER_ID,
        "method": "device_code",
        "status": "pending",
        "device_code": str(device_code),
        "user_code": str(user_code),
        "verification_uri": str(verification_uri),
        "verification_uri_complete": complete_uri,
        "interval": interval_seconds,
        "expires_at": time.time() + expires_seconds,
        "next_poll_at": time.time() + interval_seconds,
    }


def _start_codex_device() -> dict[str, Any]:
    response = httpx.post(
        CODEX_DEVICE_USER_CODE_URL,
        json={"client_id": CODEX_OAUTH_CLIENT_ID},
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=20.0,
    )
    if not response.is_success:
        raise ValueError(f"OpenAI Codex device authorization failed: {_safe_oauth_error(response)}")
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("OpenAI Codex device authorization returned invalid JSON")
    device_auth_id = payload.get("device_auth_id")
    user_code = payload.get("user_code")
    interval = payload.get("interval")
    if isinstance(interval, str):
        try:
            interval = float(interval.strip())
        except ValueError:
            interval = None
    if not isinstance(device_auth_id, str) or not device_auth_id:
        raise ValueError("OpenAI Codex device authorization missing device_auth_id")
    if not isinstance(user_code, str) or not user_code:
        raise ValueError("OpenAI Codex device authorization missing user_code")
    interval_seconds = int(interval) if isinstance(interval, (int, float)) and interval > 0 else 5
    return {
        "provider": CODEX_PROVIDER_ID,
        "method": "device_code",
        "status": "pending",
        "device_auth_id": device_auth_id,
        "user_code": user_code,
        "verification_uri": CODEX_DEVICE_VERIFICATION_URI,
        "interval": interval_seconds,
        "expires_at": time.time() + 15 * 60,
        "next_poll_at": time.time() + interval_seconds,
    }


def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _start_codex_browser() -> dict[str, Any]:
    verifier, challenge = _pkce_pair()
    state = secrets.token_hex(16)
    params = {
        "response_type": "code",
        "client_id": CODEX_OAUTH_CLIENT_ID,
        "redirect_uri": CODEX_BROWSER_REDIRECT_URI,
        "scope": CODEX_OAUTH_SCOPE,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": state,
        "id_token_add_organizations": "true",
        "codex_cli_simplified_flow": "true",
        "originator": "llm-kit",
    }
    query = urlencode(params)
    return {
        "provider": CODEX_PROVIDER_ID,
        "method": "browser",
        "status": "awaiting_input",
        "auth_url": f"{CODEX_AUTHORIZE_URL}?{query}",
        "instructions": (
            "Open the authorization URL, complete sign-in, then paste the full "
            "redirect URL (or authorization code) into auth/login/submit."
        ),
        "code_verifier": verifier,
        "state": state,
        "redirect_uri": CODEX_BROWSER_REDIRECT_URI,
        "expires_at": time.time() + 15 * 60,
    }


def _store_oauth_tokens(
    provider: str,
    *,
    access_token: str,
    refresh_token: str | None,
    expires_in: Any,
    account_id: str | None = None,
) -> None:
    expires_at = _token_expiry(expires_in)
    entry: dict[str, Any] = {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "expires_at": expires_at,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    if account_id:
        entry["account_id"] = account_id

    def mutate(store: dict[str, Any]) -> None:
        store["oauth"][provider] = entry

    _update_store(mutate)


def _complete_codex_code(code: str, verifier: str, redirect_uri: str) -> dict[str, Any]:
    response = _post_form(
        CODEX_OAUTH_TOKEN_URL,
        {
            "grant_type": "authorization_code",
            "client_id": CODEX_OAUTH_CLIENT_ID,
            "code": code,
            "code_verifier": verifier,
            "redirect_uri": redirect_uri,
        },
    )
    if not response.is_success:
        raise ValueError(f"OpenAI Codex token exchange failed: {_safe_oauth_error(response)}")
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("OpenAI Codex token exchange returned invalid JSON")
    access = payload.get("access_token")
    refresh = payload.get("refresh_token")
    if not isinstance(access, str) or not access:
        raise ValueError("OpenAI Codex token response missing access_token")
    if not isinstance(refresh, str) or not refresh:
        refresh = None
    account_id = codex_account_id_from_token(access)
    if not account_id:
        raise ValueError("OpenAI Codex access token did not contain a ChatGPT account id")
    _store_oauth_tokens(
        CODEX_PROVIDER_ID,
        access_token=access,
        refresh_token=refresh,
        expires_in=payload.get("expires_in"),
        account_id=account_id,
    )
    return oauth_status(CODEX_PROVIDER_ID)


def _parse_codex_manual_input(value: str) -> tuple[str | None, str | None]:
    text = value.strip()
    if not text:
        return None, None
    try:
        parsed = urlparse(text)
        if parsed.scheme in {"http", "https"} and parsed.query:
            query = parse_qs(parsed.query)
            return (query.get("code", [None])[0], query.get("state", [None])[0])
    except Exception:
        pass
    if "#" in text:
        code, state = text.split("#", 1)
        return code or None, state or None
    if "code=" in text:
        query = parse_qs(text)
        return query.get("code", [None])[0], query.get("state", [None])[0]
    return text, None


def _poll_xai(session: dict[str, Any]) -> None:
    response = _post_form(
        XAI_TOKEN_URL,
        {
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            "client_id": XAI_OAUTH_CLIENT_ID,
            "device_code": session["device_code"],
        },
    )
    payload: Any = None
    try:
        payload = response.json()
    except Exception:
        payload = None
    if response.is_success and isinstance(payload, dict):
        access = payload.get("access_token")
        if not isinstance(access, str) or not access:
            raise ValueError("xAI token response missing access_token")
        refresh = payload.get("refresh_token")
        _store_oauth_tokens(
            XAI_PROVIDER_ID,
            access_token=access,
            refresh_token=refresh if isinstance(refresh, str) and refresh else None,
            expires_in=payload.get("expires_in"),
        )
        session["status"] = "complete"
        session.pop("error", None)
        return
    error = payload.get("error") if isinstance(payload, dict) else None
    if error == "authorization_pending":
        session["status"] = "pending"
        return
    if error == "slow_down":
        session["status"] = "pending"
        interval = payload.get("interval") if isinstance(payload, dict) else None
        if isinstance(interval, (int, float)) and interval > 0:
            session["interval"] = int(interval)
        else:
            session["interval"] = min(int(session.get("interval", 5)) + 5, 60)
        return
    if error in {"access_denied", "authorization_denied"}:
        session["status"] = "failed"
        session["error"] = "xAI device authorization was denied"
        return
    if error == "expired_token":
        session["status"] = "expired"
        session["error"] = "xAI device code expired"
        return
    raise ValueError(f"xAI device token polling failed: {_safe_oauth_error(response)}")


def _poll_codex_device(session: dict[str, Any]) -> None:
    response = httpx.post(
        CODEX_DEVICE_TOKEN_URL,
        json={
            "device_auth_id": session["device_auth_id"],
            "user_code": session["user_code"],
        },
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=20.0,
    )
    if response.status_code in {403, 404}:
        session["status"] = "pending"
        return
    payload: Any = None
    try:
        payload = response.json()
    except Exception:
        payload = None
    if response.is_success and isinstance(payload, dict):
        code = payload.get("authorization_code")
        verifier = payload.get("code_verifier")
        if not isinstance(code, str) or not code or not isinstance(verifier, str) or not verifier:
            raise ValueError("OpenAI Codex device token response missing authorization_code/code_verifier")
        status = _complete_codex_code(code, verifier, CODEX_DEVICE_REDIRECT_URI)
        session["status"] = "complete"
        session["auth_status"] = status
        session.pop("error", None)
        return
    error_code = None
    if isinstance(payload, dict):
        error = payload.get("error")
        error_code = error.get("code") if isinstance(error, dict) else error
    if error_code in {"deviceauth_authorization_pending", "authorization_pending"}:
        session["status"] = "pending"
        return
    if error_code == "slow_down":
        session["status"] = "pending"
        session["interval"] = min(int(session.get("interval", 5)) + 5, 60)
        return
    raise ValueError(f"OpenAI Codex device auth failed: {_safe_oauth_error(response)}")


def login_start(provider: str, method: str | None = None) -> dict[str, Any]:
    """Start an interactive login flow and return user-facing instructions."""
    if provider not in OAUTH_PROVIDERS:
        raise ValueError(f"Provider '{provider}' does not support interactive login")
    methods = list(OAUTH_PROVIDERS[provider]["login_methods"])
    chosen = method or (
        "device_code" if "device_code" in methods else "browser" if "browser" in methods else methods[0]
    )
    if chosen not in methods:
        raise ValueError(f"Provider '{provider}' supports login methods: {', '.join(methods)}")
    if provider == XAI_PROVIDER_ID:
        if chosen != "device_code":
            raise ValueError("xAI login supports device_code only")
        session = _start_xai_device()
    elif provider == CODEX_PROVIDER_ID:
        session = _start_codex_device() if chosen == "device_code" else _start_codex_browser()
    elif provider == ANTIGRAVITY_PROVIDER_ID:
        from llmkit.oauth_flows import start_antigravity_login

        if chosen != "browser":
            raise ValueError("Antigravity CLI login uses browser/manual-code input")
        session = start_antigravity_login()
    elif provider == ZAI_CODING_PROVIDER_ID:
        from llmkit.oauth_flows import start_zai_browser

        if chosen != "browser":
            raise ValueError("Z.ai sign-in uses browser/manual-code input")
        session = start_zai_browser()
    elif provider in {KIMI_GLOBAL_PROVIDER_ID, KIMI_CN_PROVIDER_ID}:
        from llmkit.oauth_flows import start_kimi_device

        if chosen != "device_code":
            raise ValueError("Kimi Code login uses device_code")
        session = start_kimi_device(global_deployment=provider == KIMI_GLOBAL_PROVIDER_ID)
    elif provider == ANTHROPIC_PROVIDER_ID:
        from llmkit.oauth_flows import start_anthropic_browser

        if chosen != "browser":
            raise ValueError("Anthropic login uses browser/manual-code input")
        session = start_anthropic_browser()
    elif provider == OPENROUTER_PROVIDER_ID:
        from llmkit.oauth_flows import start_openrouter_browser

        if chosen != "browser":
            raise ValueError("OpenRouter login uses browser/manual-code input")
        session = start_openrouter_browser()
    elif provider == GOOGLE_AI_ULTRA_PROVIDER_ID:
        from llmkit.oauth_flows import start_google_ai_ultra

        if chosen != "browser":
            raise ValueError("Google AI Ultra login uses browser/manual-code input")
        session = start_google_ai_ultra()
    elif provider == GITHUB_COPILOT_PROVIDER_ID:
        from llmkit.oauth_flows import start_github_copilot_device

        if chosen != "device_code":
            raise ValueError("GitHub Copilot login uses device_code")
        session = start_github_copilot_device()
    elif provider == CURSOR_PROVIDER_ID:
        from llmkit.oauth_flows import start_cursor_browser

        if chosen != "device_code":
            raise ValueError("Cursor login uses device_code polling")
        session = start_cursor_browser()
    elif provider == DEVIN_PROVIDER_ID:
        from llmkit.oauth_flows import start_devin_browser

        if chosen != "browser":
            raise ValueError("Devin login uses browser/manual-code input")
        session = start_devin_browser()
    elif provider == KIRO_PROVIDER_ID:
        from llmkit.oauth_flows import start_kiro_builder

        if chosen != "device_code":
            raise ValueError("Kiro login uses Builder ID device_code")
        session = start_kiro_builder()
    else:  # pragma: no cover - guarded by OAUTH_PROVIDERS
        raise ValueError(f"Unsupported login provider: {provider}")
    session["provider"] = provider
    session.setdefault("method", chosen)
    session["session_id"] = f"auth_{secrets.token_hex(12)}"
    session["created_at"] = datetime.now(UTC).isoformat()
    with _SESSION_LOCK:
        _LOGIN_SESSIONS[session["session_id"]] = session
    return _session_public(session)


def login_submit(session_id: str, input_text: str) -> dict[str, Any]:
    """Submit a pasted authorization code/redirect URL for a browser flow."""
    with _SESSION_LOCK:
        session = _LOGIN_SESSIONS.get(session_id)
        if session is None:
            raise ValueError("Unknown or expired login session")
        if session["status"] not in {"awaiting_input", "pending"}:
            return _session_public(session)
        if session["method"] != "browser":
            raise ValueError("This login session does not accept pasted authorization input")
        if time.time() >= float(session.get("expires_at", 0)):
            session["status"] = "expired"
            session["error"] = "Login session expired"
            return _session_public(session)
        provider = session["provider"]
        try:
            if provider == CODEX_PROVIDER_ID:
                code, state = _parse_codex_manual_input(input_text)
                if state is not None and state != session.get("state"):
                    session["status"] = "failed"
                    session["error"] = "OAuth state mismatch; restart login"
                    return _session_public(session)
                if not code:
                    raise ValueError("Missing authorization code")
                status = _complete_codex_code(code, session["code_verifier"], session["redirect_uri"])
            elif provider == ZAI_CODING_PROVIDER_ID:
                from llmkit.oauth_flows import submit_zai_code

                entry = submit_zai_code(session, input_text)
                _store_oauth_entry(ZAI_CODING_PROVIDER_ID, entry)
                status = oauth_status(ZAI_CODING_PROVIDER_ID)
            elif provider == ANTIGRAVITY_PROVIDER_ID:
                from llmkit.oauth_flows import submit_antigravity_login

                entry = submit_antigravity_login(session, input_text)
                _store_oauth_entry(ANTIGRAVITY_PROVIDER_ID, entry)
                session.pop("process", None)
                session.pop("temp_dir", None)
                status = oauth_status(ANTIGRAVITY_PROVIDER_ID)
            elif provider == ANTHROPIC_PROVIDER_ID:
                from llmkit.oauth_flows import submit_anthropic_code

                entry = submit_anthropic_code(session, input_text)
                _store_oauth_entry(ANTHROPIC_PROVIDER_ID, entry)
                status = oauth_status(ANTHROPIC_PROVIDER_ID)
            elif provider == OPENROUTER_PROVIDER_ID:
                from llmkit.oauth_flows import submit_openrouter_code

                result = submit_openrouter_code(session, input_text)
                set_api_key(OPENROUTER_AUTH_SETTING_ID, result["api_key"])
                status = oauth_status(OPENROUTER_PROVIDER_ID)
            elif provider == GOOGLE_AI_ULTRA_PROVIDER_ID:
                from llmkit.oauth_flows import submit_google_ai_ultra_code

                entry = submit_google_ai_ultra_code(session, input_text)
                _store_oauth_entry(GOOGLE_AI_ULTRA_PROVIDER_ID, entry)
                status = oauth_status(GOOGLE_AI_ULTRA_PROVIDER_ID)
            elif provider == DEVIN_PROVIDER_ID:
                from llmkit.oauth_flows import submit_devin_code

                entry = submit_devin_code(session, input_text)
                _store_oauth_entry(DEVIN_PROVIDER_ID, entry)
                status = oauth_status(DEVIN_PROVIDER_ID)
            else:
                raise ValueError(f"Provider '{provider}' does not accept manual authorization input")
            session["status"] = "complete"
            session["auth_status"] = status
            session.pop("error", None)
        except Exception as exc:
            session["status"] = "failed"
            session["error"] = str(exc)
            if provider == ANTIGRAVITY_PROVIDER_ID:
                from llmkit.oauth_flows import cleanup_login_session

                cleanup_login_session(session)
                session.pop("process", None)
                session.pop("temp_dir", None)
        return _session_public(session)


def login_poll(session_id: str) -> dict[str, Any]:
    """Advance one device-code login session and return its public state."""
    with _SESSION_LOCK:
        session = _LOGIN_SESSIONS.get(session_id)
        if session is None:
            raise ValueError("Unknown or expired login session")
        if session["status"] in {"complete", "failed", "expired", "cancelled"}:
            return _session_public(session)
        if session["method"] != "device_code":
            return _session_public(session)
        if time.time() >= float(session.get("expires_at", 0)):
            session["status"] = "expired"
            session["error"] = "Login session expired"
            return _session_public(session)
        now = time.time()
        if now < float(session.get("next_poll_at", 0)):
            return _session_public(session)
        try:
            provider = session["provider"]
            if provider == XAI_PROVIDER_ID:
                _poll_xai(session)
            elif provider == CODEX_PROVIDER_ID:
                _poll_codex_device(session)
            elif provider in {KIMI_GLOBAL_PROVIDER_ID, KIMI_CN_PROVIDER_ID}:
                from llmkit.oauth_flows import poll_kimi_device

                status, entry, error = poll_kimi_device(session)
                if status == "complete" and entry is not None:
                    _store_oauth_entry(provider, entry)
                    session["status"] = "complete"
                    session["auth_status"] = oauth_status(provider)
                    session.pop("error", None)
                elif status == "pending":
                    session["status"] = "pending"
                else:
                    session["status"] = status
                    session["error"] = error or "Kimi login failed"
            elif provider == GITHUB_COPILOT_PROVIDER_ID:
                from llmkit.oauth_flows import poll_github_copilot_device

                status, entry, error = poll_github_copilot_device(session)
                if status == "complete" and entry is not None:
                    _store_oauth_entry(provider, entry)
                    session["status"] = "complete"
                    session["auth_status"] = oauth_status(provider)
                    session.pop("error", None)
                elif status == "pending":
                    session["status"] = "pending"
                else:
                    session["status"] = status
                    session["error"] = error or "GitHub Copilot login failed"
            elif provider == CURSOR_PROVIDER_ID:
                from llmkit.oauth_flows import poll_cursor_device

                status, entry, error = poll_cursor_device(session)
                if status == "complete" and entry is not None:
                    _store_oauth_entry(provider, entry)
                    session["status"] = "complete"
                    session["auth_status"] = oauth_status(provider)
                    session.pop("error", None)
                elif status == "pending":
                    session["status"] = "pending"
                else:
                    session["status"] = status
                    session["error"] = error or "Cursor login failed"
            elif provider == KIRO_PROVIDER_ID:
                from llmkit.oauth_flows import poll_kiro_builder

                status, entry, error = poll_kiro_builder(session)
                if status == "complete" and entry is not None:
                    _store_oauth_entry(provider, entry)
                    session["status"] = "complete"
                    session["auth_status"] = oauth_status(provider)
                    session.pop("error", None)
                elif status == "pending":
                    session["status"] = "pending"
                else:
                    session["status"] = status
                    session["error"] = error or "Kiro login failed"
            else:
                raise ValueError(f"Unsupported device-code provider: {provider}")
        except Exception as exc:
            session["status"] = "failed"
            session["error"] = str(exc)
            return _session_public(session)
        if session["status"] == "pending":
            session["next_poll_at"] = time.time() + float(session.get("interval", 5))
        return _session_public(session)


def login_cancel(session_id: str) -> dict[str, Any]:
    """Cancel and forget an active login session."""
    with _SESSION_LOCK:
        session = _LOGIN_SESSIONS.pop(session_id, None)
        if session is None:
            raise ValueError("Unknown or expired login session")
        if session["provider"] == ANTIGRAVITY_PROVIDER_ID:
            from llmkit.oauth_flows import cleanup_login_session

            cleanup_login_session(session)
        session["status"] = "cancelled"
        return _session_public(session)


def logout(provider: str | None = None, *, setting_id: str | None = None) -> dict[str, Any]:
    """Remove llm-kit-owned credentials without touching external app stores."""
    removed_settings: list[str] = []
    removed_oauth: list[str] = []
    if provider in OAUTH_PROVIDERS and setting_id is None:
        target_provider = provider
    else:
        target_provider = None
    target_setting = setting_id

    def mutate(store: dict[str, Any]) -> None:
        nonlocal target_setting
        if target_provider is not None:
            if target_provider in store["oauth"]:
                store["oauth"].pop(target_provider, None)
                removed_oauth.append(target_provider)
        if provider in OAUTH_MIXED_API_KEY_PROVIDERS:
            setting = str(OAUTH_PROVIDERS[provider]["setting_id"])
            if setting in store["api_keys"]:
                store["api_keys"].pop(setting, None)
                removed_settings.append(setting)
        if target_setting is not None:
            if target_setting in store["api_keys"]:
                store["api_keys"].pop(target_setting, None)
                removed_settings.append(target_setting)
        elif target_provider is None and provider is not None:
            # API-key provider logout removes stored keys for that provider's
            # declared credential settings. Environment credentials stay intact.
            from llmkit.registry import get_endpoints

            ids: set[str] = set()
            for endpoint in get_endpoints():
                if endpoint.provider_id != provider:
                    continue
                if endpoint.auth_secret_id:
                    ids.add(endpoint.auth_secret_id)
                for ref in endpoint.auth_secret_refs or ():
                    ids.add(ref.id)
            for key in sorted(ids):
                oauth_provider = OAUTH_SETTING_TO_PROVIDER.get(key)
                if oauth_provider is not None:
                    if oauth_provider in store["oauth"]:
                        store["oauth"].pop(oauth_provider, None)
                        removed_oauth.append(oauth_provider)
                    continue
                if key in store["api_keys"]:
                    store["api_keys"].pop(key, None)
                    removed_settings.append(key)

    _update_store(mutate)
    remaining: dict[str, Any] = {}
    if provider in OAUTH_PROVIDERS:
        external = _external_oauth_status(provider, now=time.time())
        remaining = oauth_status(provider)
        remaining["external_preserved"] = bool(external.get("present"))
        remaining["external_state"] = external.get("state")
    elif provider is not None:
        from llmkit.registry import get_endpoints

        statuses: list[dict[str, Any]] = []
        for endpoint in get_endpoints():
            if endpoint.provider_id != provider:
                continue
            summary = endpoint_credential_status(endpoint)
            statuses.append(
                {
                    "endpoint_id": endpoint.id,
                    "state": summary["state"],
                    "configured": summary["configured"],
                }
            )
        remaining = {"endpoint_credentials": statuses}
    return {
        "provider": provider,
        "setting_id": setting_id,
        "removed_oauth": removed_oauth,
        "removed_settings": removed_settings,
        "external_stores_preserved": True,
        "remaining": remaining,
    }
