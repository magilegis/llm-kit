# SPDX-License-Identifier: AGPL-3.0-or-later
"""Provider onboarding views derived from the existing endpoint registry.

This module does not define a second provider registry.  It projects the active
:mod:`llmkit.registry` endpoints into user-facing provider descriptors, separates
catalogue membership from credential/reachability/quota availability, and writes
local/custom endpoints through the existing ``registry.json`` override format.
"""

from __future__ import annotations

import re
import time
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

from llmkit.provider_auth import (
    OAUTH_MIXED_API_KEY_PROVIDERS,
    OAUTH_PROVIDERS,
    endpoint_credential_status,
    setting_status,
    set_api_key,
)
from llmkit.registry import get_endpoint, get_endpoints, reload_registry
from llmkit.registry_overrides import upsert_endpoint_override
from llmkit.verification import (
    credential_fingerprint,
    endpoint_config_fingerprint,
    health_matches_configuration,
)

AVAILABILITY_VALUES = (
    "verified",
    "usable",
    "authentication_required",
    "quota_exhausted",
    "unavailable",
    "error",
)

_SETTING_LABELS = {
    "alibaba_coding_plan_api_key": "Alibaba Coding Plan · International",
    "alibaba_coding_plan_cn_api_key": "Alibaba Coding Plan · China",
    "alibaba_token_plan_api_key": "QwenCloud Token Plan · International",
    "alibaba_token_plan_cn_api_key": "QwenCloud Token Plan · China",
    "antigravity_cli_oauth_access_token": "Antigravity CLI Google sign-in",
    "anthropic_oauth_access_token": "Anthropic Claude Pro/Max sign-in or ANTHROPIC_API_KEY",
    "google_ai_ultra_oauth_access_token": "Google AI Ultra DPoP sign-in",
    "github_copilot_oauth_access_token": "GitHub Copilot sign-in or token",
    "cursor_oauth_access_token": "Cursor sign-in",
    "devin_oauth_access_token": "Devin sign-in or API key",
    "kiro_oauth_access_token": "Kiro Builder ID sign-in or API key",
    "hunyuan_api_key": "Tencent Hunyuan API key",
    "kimi_code_global_oauth_access_token": "Kimi Code Global · sign-in or API key",
    "kimi_code_oauth_access_token": "Kimi Code China · sign-in or API key",
    "minimax_code_api_key": "MiniMax Token Plan · International",
    "minimax_code_cn_api_key": "MiniMax Token Plan · China",
    "qianfan_api_key": "Baidu Qianfan API key",
    "qwen_portal_api_key": "Qwen Portal token / API key",
    "siliconflow_api_key": "SiliconFlow · Global",
    "siliconflow_cn_api_key": "SiliconFlow · China",
    "stepfun_api_key": "StepFun API key",
    "xiaomi_api_key": "Xiaomi MiMo · pay-as-you-go",
    "xiaomi_token_plan_sgp_api_key": "Xiaomi Token Plan · Singapore",
    "xiaomi_token_plan_ams_api_key": "Xiaomi Token Plan · Europe",
    "xiaomi_token_plan_cn_api_key": "Xiaomi Token Plan · China",
    "zai_coding_oauth_access_token": "Z.ai GLM Coding Plan · sign-in",
    "zenmux_api_key": "ZenMux API key",
    "ark_api_key": "Volcengine Ark API key",
}

# Cosmetic provider labels only; provider identities still come from endpoints.
_DISPLAY_NAMES = {
    "alibaba-coding-plan": "Alibaba Coding Plan",
    "anthropic": "Anthropic Claude Pro/Max",
    "cursor": "Cursor",
    "devin": "Devin",
    "github-copilot": "GitHub Copilot",
    "google-ai-ultra": "Google AI Ultra",
    "kiro": "Kiro",
    "alibaba-token-plan": "QwenCloud Token Plan",
    "antigravity-cli": "Google Antigravity CLI",
    "cerebras": "Cerebras",
    "deepseek": "DeepSeek",
    "dashscope": "Alibaba DashScope / Qwen",
    "gemini": "Google Gemini",
    "glm": "GLM / BigModel China",
    "groq": "Groq",
    "kimi-code": "Kimi Code China",
    "kimi-code-global": "Kimi Code Global",
    "minimax": "MiniMax",
    "minimax-code": "MiniMax Token Plan",
    "minimax-code-cn": "MiniMax Token Plan China",
    "moonshot": "Moonshot / Kimi",
    "openai-codex": "OpenAI Codex (ChatGPT subscription)",
    "openrouter": "OpenRouter",
    "qianfan": "Baidu Qianfan",
    "qwen-portal": "Qwen Portal",
    "siliconflow": "SiliconFlow Global",
    "siliconflow-cn": "SiliconFlow China",
    "stepfun": "StepFun",
    "tencent-hunyuan": "Tencent Hunyuan",
    "volcengine-ark": "ByteDance Volcengine Ark (Doubao)",
    "xai-oauth": "xAI Grok (SuperGrok subscription)",
    "xiaomi": "Xiaomi MiMo",
    "xiaomi-token-plan-ams": "Xiaomi Token Plan (Europe)",
    "xiaomi-token-plan-cn": "Xiaomi Token Plan (China)",
    "xiaomi-token-plan-sgp": "Xiaomi Token Plan (Singapore)",
    "zai": "Z.ai / GLM",
    "zai-coding-plan": "Z.ai GLM Coding Plan (sign-in)",
    "zenmux": "ZenMux",
}

_LOCAL_DEFAULTS = {
    "llamacpp": {
        "display_name": "llama.cpp (local)",
        "base_url": "http://127.0.0.1:8080/v1",
    },
    "ollama": {
        "display_name": "Ollama (local)",
        "base_url": "http://127.0.0.1:11434/v1",
    },
    "lmstudio": {
        "display_name": "LM Studio (local)",
        "base_url": "http://127.0.0.1:1234/v1",
    },
}


def local_defaults() -> dict[str, dict[str, str]]:
    """Return canonical local server defaults for guided setup."""
    return {key: dict(value) for key, value in _LOCAL_DEFAULTS.items()}


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _model_availability_context(service: Any) -> dict[str, Any]:
    from llmkit.provider_auth import all_credential_statuses

    status_doc = all_credential_statuses()
    state = service.state
    quota_files = (
        getattr(state, "usage_log_path", None),
        getattr(state, "quotas_path", None),
        getattr(state, "rate_limits_path", None),
    )
    if any(path is not None and path.exists() for path in quota_files):
        try:
            quota_doc = state.quota_report()
        except Exception:
            quota_doc = {"endpoints": []}
    else:
        quota_doc = {"endpoints": []}
    quota_by_endpoint = {
        row.get("endpoint_id"): row
        for row in quota_doc.get("endpoints", [])
        if isinstance(row, dict) and isinstance(row.get("endpoint_id"), str)
    }
    health: dict[str, Any] = {}
    if getattr(service.state, "health_path", None) and service.state.health_path.exists():
        try:
            health = service.state.read_health()
        except Exception:
            health = {}
    return {
        "status_doc": status_doc,
        "quota_by_endpoint": quota_by_endpoint,
        "health": health,
    }


def _windows_exhausted(windows: Any) -> tuple[bool, str | None]:
    if not isinstance(windows, list):
        return False, None
    resets: list[str] = []
    exhausted = False
    for window in windows:
        if not isinstance(window, dict):
            continue
        requests_limit = window.get("limit_requests")
        tokens_limit = window.get("limit_tokens")
        hit = False
        if requests_limit is not None and window.get("remaining_requests") == 0:
            hit = True
        if tokens_limit is not None and window.get("remaining_tokens") == 0:
            hit = True
        if hit:
            exhausted = True
            reset = window.get("reset_at")
            if isinstance(reset, str) and reset:
                resets.append(reset)
    return exhausted, min(resets) if resets else None


def _quota_exhaustion(
    endpoint: Any,
    quota_row: dict[str, Any] | None,
    settings_status: dict[str, Any],
) -> tuple[bool, str | None]:
    if not quota_row:
        return False, None
    credential_ids: list[str] = []
    for ref in getattr(endpoint, "auth_secret_refs", ()) or ():
        if ref.id not in credential_ids:
            credential_ids.append(ref.id)
    if endpoint.auth_secret_id and endpoint.auth_secret_id not in credential_ids:
        credential_ids.append(endpoint.auth_secret_id)
    configured_ids = [
        cid
        for cid in credential_ids
        if isinstance(settings_status.get(cid), dict) and settings_status[cid].get("configured")
    ]
    if credential_ids and not configured_ids:
        return False, None
    per_credential = bool(quota_row.get("per_credential"))
    if per_credential and configured_ids:
        credential_rows = {
            row.get("auth_secret_id"): row
            for row in quota_row.get("credentials", [])
            if isinstance(row, dict)
        }
        all_exhausted = True
        resets: list[str] = []
        saw_any = False
        for cid in configured_ids:
            row = credential_rows.get(cid)
            if not isinstance(row, dict):
                all_exhausted = False
                continue
            exhausted, reset = _windows_exhausted(row.get("windows"))
            saw_any = True
            if not exhausted:
                all_exhausted = False
            elif reset:
                resets.append(reset)
        if saw_any and all_exhausted:
            return True, min(resets) if resets else None
        return False, None
    return _windows_exhausted(quota_row.get("windows"))


def _endpoint_availability(
    endpoint: Any,
    contexts: dict[str, Any],
    *,
    model: Any | None = None,
) -> dict[str, Any]:
    status_doc = contexts["status_doc"]
    endpoint_status = status_doc["endpoints"].get(endpoint.id)
    if not isinstance(endpoint_status, dict):
        summary = endpoint_credential_status(endpoint)
        endpoint_status = {
            "required": summary["required"],
            "configured": summary["configured"],
            "state": summary["state"],
            "source": summary.get("source"),
            "authentication_required": summary["authentication_required"],
        }
    raw_health_state = contexts["health"].get(endpoint.id)
    health_state = None
    if raw_health_state is not None:
        cache = contexts.setdefault("_verification_cache", {})
        if endpoint.id not in cache:
            cache[endpoint.id] = (
                endpoint_config_fingerprint(endpoint),
                credential_fingerprint(endpoint, passive=True),
            )
        endpoint_fp, credential_fp = cache[endpoint.id]
        model_id = model.id if model is not None else endpoint.default_model
        current_model = model if model is not None else endpoint.model_by_id(model_id)
        matched, _mismatch = health_matches_configuration(
            raw_health_state,
            endpoint=endpoint,
            model_id=model_id,
            model=current_model,
            endpoint_fingerprint=endpoint_fp,
            credential_fingerprint_value=credential_fp,
        )
        if matched:
            health_state = raw_health_state
    health_status = str(getattr(health_state, "status", "") or "")
    health_message = str(getattr(health_state, "message", "") or "")
    quota_row = contexts["quota_by_endpoint"].get(endpoint.id)
    exhausted, quota_reset = _quota_exhaustion(
        endpoint, quota_row, status_doc.get("settings", {})
    )
    credential_required = bool(endpoint_status.get("required"))
    credential_configured = bool(endpoint_status.get("configured"))
    authentication_required = bool(endpoint_status.get("authentication_required"))
    verified = health_status == "healthy"
    reachable: bool | None = None
    if health_status == "healthy":
        reachable = True
    elif health_status == "error":
        reachable = False

    if not endpoint.available:
        availability = "unavailable"
        reason = endpoint.notes or "Endpoint is disabled."
    elif authentication_required:
        availability = "authentication_required"
        credential_state = str(endpoint_status.get("state") or "missing")
        if credential_state == "expired":
            reason = "Credential expired; authenticate again."
        elif credential_state == "error":
            reason = "Credential source could not be read."
        else:
            reason = "Credential is not configured."
    elif exhausted:
        availability = "quota_exhausted"
        reason = "Configured quota window is exhausted."
    elif verified:
        availability = "verified"
        reason = health_message or "Last verification succeeded."
    elif health_status == "error":
        availability = "error"
        reason = health_message or "Last verification failed."
    else:
        availability = "usable"
        reason = (
            "Credential configured; not verified yet."
            if credential_required
            else "Endpoint needs no credential; not verified yet."
        )
    credential_state = (
        "not_required"
        if not credential_required
        else "configured"
        if credential_configured
        else str(endpoint_status.get("state") or "missing")
    )
    row: dict[str, Any] = {
        "catalogued": True,
        "availability": availability,
        "usable": availability in {"usable", "verified"},
        "verified": verified,
        "reachable": reachable,
        "credential_required": credential_required,
        "credential_configured": credential_configured,
        "credential_status": credential_state,
        "authentication_required": authentication_required,
        "quota_exhausted": exhausted,
        "quota_resets_at": quota_reset,
        "availability_reason": reason,
        "last_health_status": health_status or None,
    }
    return row


def model_rows_with_availability(service: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add availability facts to raw model rows without network I/O."""
    if not rows:
        return rows
    contexts = _model_availability_context(service)
    endpoint_cache: dict[str, Any] = {}
    output: list[dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        endpoint_id = row.get("endpoint_id")
        endpoint = None
        if isinstance(endpoint_id, str):
            if endpoint_id not in endpoint_cache:
                try:
                    endpoint_cache[endpoint_id] = get_endpoint(endpoint_id)
                except KeyError:
                    endpoint_cache[endpoint_id] = None
            endpoint = endpoint_cache[endpoint_id]
        if endpoint is not None:
            facts = _endpoint_availability(
                endpoint,
                contexts,
                model=endpoint.model_by_id(str(row.get("id", ""))),
            )
            row.update(facts)
        else:
            row.update(
                {
                    "catalogued": True,
                    "availability": "unavailable",
                    "usable": False,
                    "verified": False,
                    "reachable": None,
                    "credential_required": False,
                    "credential_configured": False,
                    "credential_status": "unknown",
                    "authentication_required": False,
                    "quota_exhausted": False,
                    "quota_resets_at": None,
                    "availability_reason": "Endpoint is not registered.",
                    "last_health_status": None,
                }
            )
        output.append(row)
    return output


def _provider_display_name(provider_id: str, endpoints: list[Any]) -> str:
    if provider_id in _DISPLAY_NAMES:
        return _DISPLAY_NAMES[provider_id]
    if endpoints:
        return str(endpoints[0].display_name)
    return provider_id


def _provider_kind(provider_id: str, endpoints: list[Any]) -> str:
    if provider_id in OAUTH_PROVIDERS and provider_id not in OAUTH_MIXED_API_KEY_PROVIDERS:
        return "oauth"
    onboarding_kinds = {
        (endpoint.metadata.get("onboarding") or {}).get("kind")
        for endpoint in endpoints
        if isinstance(getattr(endpoint, "metadata", {}), dict)
        and isinstance(endpoint.metadata.get("onboarding"), dict)
    }
    if "local" in onboarding_kinds or provider_id.startswith("local"):
        return "local"
    if "custom" in onboarding_kinds or provider_id.startswith("custom"):
        return "custom"
    if any(
        (endpoint.auth_secret_id or getattr(endpoint, "auth_secret_refs", ()))
        for endpoint in endpoints
    ):
        return "api_key"
    return "none"


def _provider_auth_summary(
    provider_id: str,
    endpoints: list[Any],
    status_doc: dict[str, Any],
) -> dict[str, Any]:
    if provider_id in OAUTH_PROVIDERS and provider_id not in OAUTH_MIXED_API_KEY_PROVIDERS:
        status = dict(status_doc.get("providers", {}).get(provider_id, {}))
        result = {
            "kind": "oauth",
            "configured": bool(status.get("configured")),
            "state": status.get("state", "missing"),
            "source": status.get("source"),
            "expired": bool(status.get("expired")),
            "refreshable": bool(status.get("refreshable")),
            "expires_at": status.get("expires_at"),
            "account_id": status.get("account_id"),
            "login_methods": list(OAUTH_PROVIDERS[provider_id]["login_methods"]),
            "login_available": True,
            "manual_key_supported": False,
            "settings": [],
            "env_candidates": [],
        }
        if status.get("email"):
            result["email"] = status.get("email")
        return result
    setting_ids: list[str] = []
    for endpoint in endpoints:
        for ref in getattr(endpoint, "auth_secret_refs", ()) or ():
            if ref.id not in setting_ids:
                setting_ids.append(ref.id)
        if endpoint.auth_secret_id and endpoint.auth_secret_id not in setting_ids:
            setting_ids.append(endpoint.auth_secret_id)
    if not setting_ids:
        return {
            "kind": "none",
            "configured": True,
            "state": "not_required",
            "source": None,
            "expired": False,
            "refreshable": False,
            "login_methods": [],
            "login_available": False,
            "manual_key_supported": True,
            "settings": [],
            "env_candidates": [],
        }
    settings: list[dict[str, Any]] = []
    sources: list[str] = []
    env_candidates: list[str] = []
    configured = False
    expired = False
    errored = False
    for setting_id in setting_ids:
        status = status_doc.get("settings", {}).get(setting_id)
        if not isinstance(status, dict):
            status = setting_status(setting_id)
        safe = {
            "setting_id": setting_id,
            "label": _SETTING_LABELS.get(setting_id, setting_id),
            "configured": bool(status.get("configured")),
            "state": status.get("state"),
            "source": status.get("source"),
            "expired": bool(status.get("expired")),
            "env_candidates": list(status.get("env_candidates", []) or []),
        }
        settings.append(safe)
        configured = configured or safe["configured"]
        expired = expired or status.get("state") == "expired"
        errored = errored or status.get("state") == "error"
        if safe["source"] and safe["source"] not in sources:
            sources.append(str(safe["source"]))
        for candidate in safe["env_candidates"]:
            if candidate not in env_candidates:
                env_candidates.append(str(candidate))
    result = {
        "kind": "api_key",
        "configured": configured,
        "state": "configured" if configured else ("expired" if expired else ("error" if errored else "missing")),
        "source": sources[0] if sources else None,
        "sources": sources,
        "expired": expired and not configured,
        "refreshable": False,
        "login_methods": [],
        "login_available": False,
        "manual_key_supported": True,
        "settings": settings,
        "env_candidates": sorted(env_candidates),
    }
    if provider_id in OAUTH_PROVIDERS:
        result["login_methods"] = list(OAUTH_PROVIDERS[provider_id]["login_methods"])
        result["login_available"] = True
    return result


def provider_descriptors(service: Any) -> dict[str, Any]:
    """Return provider onboarding descriptors derived from the live registry."""
    endpoints = list(get_endpoints())
    status_doc = _model_availability_context(service)["status_doc"]
    raw_rows = service.models()
    grouped: dict[str, list[Any]] = {}
    for endpoint in endpoints:
        grouped.setdefault(endpoint.provider_id, []).append(endpoint)
    rows_by_endpoint: dict[str, list[dict[str, Any]]] = {}
    for row in raw_rows:
        endpoint_id = row.get("endpoint_id")
        if isinstance(endpoint_id, str):
            rows_by_endpoint.setdefault(endpoint_id, []).append(row)

    providers: list[dict[str, Any]] = []
    for provider_id in sorted(grouped):
        provider_endpoints = grouped[provider_id]
        auth = _provider_auth_summary(provider_id, provider_endpoints, status_doc)
        kind = _provider_kind(provider_id, provider_endpoints)
        categories = []
        if kind == "local":
            categories.append("local")
        elif kind == "custom":
            categories.append("custom")
        elif kind == "oauth":
            categories.append("subscription")
        if auth["manual_key_supported"] and kind not in {"local", "custom"}:
            categories.append("api_key")
        if not categories:
            categories.append(kind)
        endpoint_rows: list[dict[str, Any]] = []
        totals = {
            "catalogued_models": 0,
            "usable_models": 0,
            "verified_models": 0,
            "authentication_required_models": 0,
            "quota_exhausted_models": 0,
            "unavailable_models": 0,
            "error_models": 0,
        }
        field_for_availability = {
            "usable": "usable_models",
            "verified": "verified_models",
            "authentication_required": "authentication_required_models",
            "quota_exhausted": "quota_exhausted_models",
            "unavailable": "unavailable_models",
            "error": "error_models",
        }
        for endpoint in provider_endpoints:
            endpoint_models = rows_by_endpoint.get(endpoint.id, [])
            counts = {key: 0 for key in field_for_availability.values()}
            for model in endpoint_models:
                availability = str(model.get("availability", "unavailable"))
                counts[field_for_availability.get(availability, "unavailable_models")] += 1
            endpoint_auth = status_doc.get("endpoints", {}).get(endpoint.id)
            if not isinstance(endpoint_auth, dict):
                summary = endpoint_credential_status(endpoint)
                endpoint_auth = {
                    "required": summary["required"],
                    "configured": summary["configured"],
                    "state": summary["state"],
                    "source": summary.get("source"),
                    "authentication_required": summary["authentication_required"],
                }
            endpoint_availability = (
                "unavailable"
                if not endpoint.available
                else "authentication_required"
                if endpoint_auth.get("authentication_required")
                else "verified"
                if any(model.get("availability") == "verified" for model in endpoint_models)
                else "usable"
                if any(model.get("availability") == "usable" for model in endpoint_models)
                else "quota_exhausted"
                if any(model.get("availability") == "quota_exhausted" for model in endpoint_models)
                else "error"
                if any(model.get("availability") == "error" for model in endpoint_models)
                else "usable"
            )
            endpoint_row = {
                "id": endpoint.id,
                "display_name": endpoint.display_name,
                "protocol": endpoint.protocol,
                "region": endpoint.region,
                "base_url": endpoint.base_url,
                "pricing_mode": endpoint.pricing_mode,
                "auth_secret_id": endpoint.auth_secret_id,
                "auth_secret_ids": [
                    ref.id for ref in getattr(endpoint, "auth_secret_refs", ()) or ()
                ],
                "auth": endpoint_auth,
                "availability": endpoint_availability,
                "models_count": len(endpoint_models),
                **counts,
            }
            metadata = getattr(endpoint, "metadata", {}) or {}
            onboarding_meta = metadata.get("onboarding") if isinstance(metadata, dict) else None
            if isinstance(onboarding_meta, dict):
                endpoint_row["onboarding"] = dict(onboarding_meta)
            endpoint_rows.append(endpoint_row)
            totals["catalogued_models"] += counts["catalogued_models"] if "catalogued_models" in counts else len(endpoint_models)
            totals["usable_models"] += counts["usable_models"]
            totals["verified_models"] += counts["verified_models"]
            totals["authentication_required_models"] += counts["authentication_required_models"]
            totals["quota_exhausted_models"] += counts["quota_exhausted_models"]
            totals["unavailable_models"] += counts["unavailable_models"]
            totals["error_models"] += counts["error_models"]
        providers.append(
            {
                "id": provider_id,
                "display_name": _provider_display_name(provider_id, provider_endpoints),
                "kind": kind,
                "categories": categories,
                "auth": auth,
                "endpoints": endpoint_rows,
                "available": totals["usable_models"] + totals["verified_models"] > 0,
                "login_methods": list(auth.get("login_methods", [])),
                **totals,
            }
        )
    represented = {provider["id"] for provider in providers}
    for provider_id, config in OAUTH_PROVIDERS.items():
        if provider_id in represented:
            continue
        auth = _provider_auth_summary(provider_id, [], status_doc)
        providers.append(
            {
                "id": provider_id,
                "display_name": _DISPLAY_NAMES.get(provider_id, str(config.get("display_name", provider_id))),
                "kind": "oauth",
                "categories": ["subscription", "auth_only"],
                "auth": auth,
                "endpoints": [],
                "available": False,
                "login_methods": list(auth.get("login_methods", [])),
                "catalogued_models": 0,
                "usable_models": 0,
                "verified_models": 0,
                "authentication_required_models": 0,
                "quota_exhausted_models": 0,
                "unavailable_models": 0,
                "error_models": 0,
                "auth_only": True,
                "notes": "Sign-in and credential inspection are supported; inference transport is not yet available in llm-kit.",
            }
        )
    providers.sort(key=lambda item: str(item["id"]))
    return {
        "generated_at": _now_iso(),
        "passive": True,
        "providers": providers,
        "local_defaults": local_defaults(),
    }


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", value.strip().lower()).strip("-._")
    return slug[:64] or "endpoint"


def _validate_endpoint_id(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", value):
        raise ValueError(
            "endpoint_id must be 1-64 lowercase letters, digits, dots, underscores or hyphens"
        )
    return value


def _validate_base_url(value: Any, *, kind: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("base_url is required")
    url = value.strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("base_url must be an http(s) URL with a host")
    host = parsed.hostname.lower()
    loopback = host in {"localhost", "127.0.0.1", "::1"}
    if parsed.scheme == "http" and kind != "local" and not loopback:
        raise ValueError("custom endpoints must use https (http is allowed for loopback)")
    return url


def _endpoint_public_row(endpoint: Any, service: Any) -> dict[str, Any]:
    contexts = _model_availability_context(service)
    facts = _endpoint_availability(endpoint, contexts)
    return {
        "id": endpoint.id,
        "provider_id": endpoint.provider_id,
        "display_name": endpoint.display_name,
        "protocol": endpoint.protocol,
        "base_url": endpoint.base_url,
        "default_model": endpoint.default_model,
        "auth_secret_id": endpoint.auth_secret_id,
        "models": [model.id for model in endpoint.models],
        **facts,
    }


def configure_endpoint(service: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Configure a credential or a local/custom endpoint without inference."""
    if not isinstance(payload, dict):
        raise ValueError("endpoint/configure requires an object")
    api_key = payload.get("api_key")
    if api_key is not None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("api_key must be a non-empty string")
        api_key = api_key.strip()
    endpoint_id = payload.get("endpoint_id") or payload.get("id")
    kind = payload.get("kind")
    credential_only = api_key is not None and not kind and not payload.get("base_url")

    if credential_only:
        if payload.get("setting_id"):
            setting_id = str(payload["setting_id"])
            status = set_api_key(setting_id, api_key)
            return {
                "ok": True,
                "action": "credential_configured",
                "setting_id": setting_id,
                "auth_status": status,
            }
        if isinstance(endpoint_id, str):
            endpoint = get_endpoint(endpoint_id)
            setting_id = endpoint.auth_secret_id
            if not setting_id:
                raise ValueError(f"endpoint '{endpoint_id}' does not declare an API-key setting")
            status = set_api_key(setting_id, api_key)
            return {
                "ok": True,
                "action": "credential_configured",
                "endpoint": _endpoint_public_row(endpoint, service),
                "setting_id": setting_id,
                "auth_status": status,
            }
        provider_id = payload.get("provider_id")
        if isinstance(provider_id, str):
            settings: list[str] = []
            for endpoint in get_endpoints():
                if endpoint.provider_id != provider_id:
                    continue
                for ref in getattr(endpoint, "auth_secret_refs", ()) or ():
                    if ref.id not in settings:
                        settings.append(ref.id)
                if endpoint.auth_secret_id and endpoint.auth_secret_id not in settings:
                    settings.append(endpoint.auth_secret_id)
            if len(settings) != 1:
                raise ValueError(
                    "Select an endpoint_id or auth_secret_id for this provider "
                    f"(available settings: {', '.join(settings) or 'none'})"
                )
            status = set_api_key(settings[0], api_key)
            return {
                "ok": True,
                "action": "credential_configured",
                "provider_id": provider_id,
                "setting_id": settings[0],
                "auth_status": status,
            }
        raise ValueError("api_key requires endpoint_id, provider_id, or setting_id")

    if kind not in {"local", "custom"}:
        if api_key is not None:
            raise ValueError("api_key requires endpoint_id, provider_id, or setting_id")
        raise ValueError("kind must be 'local' or 'custom' when configuring an endpoint")
    if not isinstance(kind, str):
        raise ValueError("kind must be 'local' or 'custom'")
    raw_id = endpoint_id
    if raw_id is None:
        if kind == "local":
            raw_id = f"local-{payload.get('local_kind') or 'model'}"
        else:
            model_hint = payload.get("model_id") or payload.get("model")
            raw_id = f"custom-{_slug(str(model_hint or 'endpoint'))}"
    safe_id = _validate_endpoint_id(raw_id)
    protocol = payload.get("protocol") or "openai-chat"
    if protocol not in {"openai-chat", "anthropic-messages"}:
        raise ValueError("protocol must be openai-chat or anthropic-messages")
    base_url = _validate_base_url(payload.get("base_url"), kind=kind)
    model_id = payload.get("model_id") or payload.get("model")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id is required and must be a non-empty string")
    model_id = model_id.strip()
    display_name = payload.get("display_name") or model_id
    if not isinstance(display_name, str) or not display_name.strip():
        raise ValueError("display_name must be a non-empty string")
    display_name = display_name.strip()
    model_display = payload.get("model_display_name") or display_name
    if not isinstance(model_display, str) or not model_display.strip():
        model_display = model_id
    capabilities_input = payload.get("capabilities")
    if capabilities_input is None:
        capabilities = ["chat", "streaming", "json"]
    elif isinstance(capabilities_input, list) and all(isinstance(x, str) for x in capabilities_input):
        capabilities = list(capabilities_input)
    else:
        raise ValueError("capabilities must be a list of strings")
    context_window = payload.get("context_window_tokens")
    max_output = payload.get("max_output_tokens")
    for field_name, value in (
        ("context_window_tokens", context_window),
        ("max_output_tokens", max_output),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            raise ValueError(f"{field_name} must be a positive integer or null")
    auth_secret_id = payload.get("auth_secret_id")
    if auth_secret_id is not None and (
        not isinstance(auth_secret_id, str) or not auth_secret_id.strip()
    ):
        raise ValueError("auth_secret_id must be a non-empty string or null")
    if api_key is not None and not auth_secret_id:
        auth_secret_id = f"{re.sub(r'[^a-z0-9]+', '_', safe_id)}_api_key"
    provider_id = payload.get("provider_id")
    if provider_id is not None and (
        not isinstance(provider_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", provider_id)
    ):
        raise ValueError("provider_id must be a lowercase identifier")
    if not provider_id:
        provider_id = safe_id if kind == "custom" else f"local-{payload.get('local_kind') or 'model'}"
        provider_id = _slug(provider_id)
    region = payload.get("region") or ("local" if kind == "local" else "custom")
    if not isinstance(region, str) or not region:
        region = "local" if kind == "local" else "custom"
    allow_custom_model = payload.get("allow_custom_model")
    allow_custom_model = True if allow_custom_model is None else bool(allow_custom_model)
    supports_model_listing = bool(payload.get("supports_model_listing", False))
    metadata: dict[str, Any] = {
        "onboarding": {
            "kind": kind,
            "local_kind": payload.get("local_kind") if kind == "local" else None,
            "configured_at": _now_iso(),
        }
    }
    new_model = {
        "id": model_id,
        "display_name": model_display,
        "context_window_tokens": context_window,
        "max_output_tokens": max_output,
        "capabilities": capabilities,
        "pricing": {},
    }
    existed = False
    existing = None
    try:
        existing = get_endpoint(safe_id)
        existed = existing is not None
    except KeyError:
        existing = None
    merged_existing = False
    model_added = False
    models_list = [new_model]
    default_model = model_id
    if (
        existing is not None
        and isinstance(existing.metadata.get("onboarding"), dict)
        and existing.metadata.get("onboarding", {}).get("kind") == kind
        and existing.protocol == protocol
        and existing.base_url.rstrip("/") == base_url
        and existing.provider_id == provider_id
    ):
        merged_existing = True
        existing_models = [m.to_dict() for m in existing.models]
        model_added = not any(m.get("id") == model_id for m in existing_models)
        models_list = [
            new_model if m.get("id") == model_id else m for m in existing_models
        ]
        if model_added:
            models_list.append(new_model)
        default_model = (
            model_id
            if payload.get("make_default") is True
            else (existing.default_model if existing.default_model else model_id)
        )
    endpoint_doc: dict[str, Any] = {
        "id": safe_id,
        "provider_id": provider_id,
        "display_name": display_name,
        "protocol": protocol,
        "region": region,
        "base_url": base_url,
        "auth_secret_id": auth_secret_id,
        "default_model": default_model,
        "capabilities": capabilities,
        "available": True,
        "allow_custom_model": allow_custom_model,
        "supports_model_listing": supports_model_listing,
        "metadata": metadata,
        "models": models_list,
    }
    path, _document = upsert_endpoint_override(endpoint_doc)
    reload_registry()
    endpoint = get_endpoint(safe_id)
    auth_status = None
    if api_key is not None and auth_secret_id:
        auth_status = set_api_key(auth_secret_id, api_key)
    result: dict[str, Any] = {
        "ok": True,
        "action": "endpoint_configured",
        "created": not existed,
        "updated": bool(existed and merged_existing),
        "model_added": bool(model_added),
        "replaced": bool(existed and not merged_existing),
        "registry_file": str(path),
        "endpoint": _endpoint_public_row(endpoint, service),
    }
    if auth_status is not None:
        result["auth_status"] = auth_status
    return result
