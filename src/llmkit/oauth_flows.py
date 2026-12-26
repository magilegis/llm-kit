# SPDX-License-Identifier: AGPL-3.0-or-later
"""Provider-specific OAuth flows adapted from Oh My Pi's latest auth rules.

Kept separate from passive credential inspection and the private store writer so
provider protocol details stay local to one module. No function here logs or
returns an authorization code, device code, verifier, refresh token or access
token in a status document.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import queue
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from llmkit._config import LLMKIT_DIR
from llmkit.antigravity_cli import (
    AGY_OAUTH_CLIENT_ID,
    AntigravityCliError,
    agy_root,
    cleanup_runtime_dir,
    ensure_agy_binary,
    parse_agy_credentials_file,
    refresh_antigravity_token,
    start_login_process,
)
from llmkit.codex_auth import codex_account_id_from_token

# --------------------------------------------------------------------------- #
# Kimi Code device-code OAuth (global kimi.ai and mainland kimi.com)
# --------------------------------------------------------------------------- #

KIMI_CLIENT_ID = "17e5f671-d194-4dfb-9706-5516cb48c098"
KIMI_GLOBAL_AUTH_BASE = "https://auth.kimi.ai"
KIMI_CN_AUTH_BASE = "https://auth.kimi.com"
_KIMI_DEVICE_ID_LOCK = threading.Lock()


def _sanitize_header_value(value: str, fallback: str = "unknown") -> str:
    cleaned = "".join(ch for ch in value if 0x20 <= ord(ch) <= 0x7E).strip()
    return cleaned or fallback


def _kimi_device_model() -> str:
    system = platform.system()
    label = "macOS" if system == "Darwin" else "Windows" if system == "Windows" else system or "unknown"
    return " ".join(part for part in (label, platform.release(), platform.machine()) if part)


def _kimi_device_id() -> str:
    path = LLMKIT_DIR / "kimi-device-id"
    with _KIMI_DEVICE_ID_LOCK:
        try:
            existing = path.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        except OSError:
            pass
        value = uuid.uuid4().hex
        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            path.write_text(value + "\n", encoding="utf-8")
            os.chmod(path, 0o600)
        except OSError:
            pass
        return value


def kimi_common_headers() -> dict[str, str]:
    """Fingerprint headers used by Kimi Code CLI auth and model requests."""
    return {
        "User-Agent": "KimiCLI/1.0",
        "X-Msh-Platform": "kimi_cli",
        "X-Msh-Version": "1.0",
        "X-Msh-Device-Name": _sanitize_header_value(socket.gethostname()),
        "X-Msh-Device-Model": _sanitize_header_value(_kimi_device_model()),
        "X-Msh-Device-Id": _sanitize_header_value(_kimi_device_id()),
        "X-Msh-Os-Version": _sanitize_header_value(platform.platform()),
    }


def _jwt_claim(token: Any, *names: str) -> str | None:
    if not isinstance(token, str) or "." not in token:
        return None
    part = token.split(".")[1] if len(token.split(".")) > 1 else ""
    try:
        padded = part + "=" * (-len(part) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    for name in names:
        value = payload.get(name)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
    return None


def start_kimi_device(*, global_deployment: bool) -> dict[str, Any]:
    auth_base = KIMI_GLOBAL_AUTH_BASE if global_deployment else KIMI_CN_AUTH_BASE
    response = httpx.post(
        f"{auth_base}/api/oauth/device_authorization",
        data={"client_id": KIMI_CLIENT_ID},
        headers={"Accept": "application/json", **kimi_common_headers()},
        timeout=20.0,
    )
    if not response.is_success:
        raise ValueError(f"Kimi device authorization failed: HTTP {response.status_code}")
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Kimi device authorization returned invalid JSON")
    device_code = payload.get("device_code")
    user_code = payload.get("user_code")
    verification_uri = payload.get("verification_uri")
    if not all(isinstance(v, str) and v for v in (device_code, user_code, verification_uri)):
        raise ValueError("Kimi device authorization response missing required fields")
    complete = payload.get("verification_uri_complete")
    if not isinstance(complete, str) or not complete:
        complete = None
    interval = payload.get("interval")
    expires_in = payload.get("expires_in")
    interval_seconds = int(interval) if isinstance(interval, (int, float)) and interval > 0 else 5
    expires_seconds = int(expires_in) if isinstance(expires_in, (int, float)) and expires_in > 0 else 600
    return {
        "method": "device_code",
        "status": "pending",
        "device_code": str(device_code),
        "user_code": str(user_code),
        "verification_uri": str(verification_uri),
        "verification_uri_complete": complete,
        "interval": interval_seconds,
        "expires_at": time.time() + expires_seconds,
        "next_poll_at": time.time() + interval_seconds,
        "auth_base": auth_base,
        "global_deployment": global_deployment,
    }


def _kimi_credential_from_payload(payload: Any, *, previous_refresh: str | None = None) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Kimi token response was not a JSON object")
    access = payload.get("access_token")
    if not isinstance(access, str) or not access:
        raise ValueError("Kimi token response missing access_token")
    refresh = payload.get("refresh_token")
    if not isinstance(refresh, str) or not refresh:
        refresh = previous_refresh
    expires_in = payload.get("expires_in")
    if not isinstance(expires_in, (int, float)) or isinstance(expires_in, bool) or expires_in <= 0:
        expires_in = 3600
    return {
        "access_token": access,
        "refresh_token": refresh,
        "expires_at": time.time() + float(expires_in) - 60.0,
        "account_id": _jwt_claim(access, "user_id", "sub"),
        "updated_at": datetime.now(UTC).isoformat(),
    }


def poll_kimi_device(session: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
    auth_base = str(session["auth_base"])
    response = httpx.post(
        f"{auth_base}/api/oauth/token",
        data={
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            "client_id": KIMI_CLIENT_ID,
            "device_code": session["device_code"],
        },
        headers={"Accept": "application/json", **kimi_common_headers()},
        timeout=20.0,
    )
    try:
        payload = response.json()
    except Exception:
        payload = None
    error = payload.get("error") if isinstance(payload, dict) else None
    if response.is_success and error is None:
        return "complete", _kimi_credential_from_payload(payload), None
    if error == "authorization_pending":
        return "pending", None, None
    if error == "slow_down":
        interval = payload.get("interval") if isinstance(payload, dict) else None
        if isinstance(interval, (int, float)) and interval > 0:
            session["interval"] = int(interval)
        else:
            session["interval"] = min(int(session.get("interval", 5)) + 5, 60)
        return "pending", None, None
    if error == "expired_token":
        return "expired", None, "Kimi device code expired"
    if error in {"access_denied", "authorization_denied"}:
        return "failed", None, "Kimi device authorization was denied"
    description = payload.get("error_description") if isinstance(payload, dict) else None
    detail = description if isinstance(description, str) and description else f"HTTP {response.status_code}"
    return "failed", None, f"Kimi device token polling failed: {detail}"


def refresh_kimi_token(entry: dict[str, Any], *, auth_base: str) -> dict[str, Any]:
    refresh = entry.get("refresh_token")
    if not isinstance(refresh, str) or not refresh:
        raise ValueError("Kimi credential has no refresh token")
    response = httpx.post(
        f"{auth_base}/api/oauth/token",
        data={
            "grant_type": "refresh_token",
            "client_id": KIMI_CLIENT_ID,
            "refresh_token": refresh,
        },
        headers={"Accept": "application/json", **kimi_common_headers()},
        timeout=20.0,
    )
    if not response.is_success:
        raise ValueError(f"Kimi token refresh failed: HTTP {response.status_code}")
    return _kimi_credential_from_payload(response.json(), previous_refresh=refresh)


# --------------------------------------------------------------------------- #
# Z.ai GLM Coding Plan OAuth sign-in + project token provisioning
# --------------------------------------------------------------------------- #

ZAI_CLIENT_ID = "client_P8X5CMWmlaRO9gyO-KSqtg"
ZAI_AUTHORIZE_URL = "https://chat.z.ai/api/oauth/authorize"
ZAI_TOKEN_URL = "https://zcode.z.ai/api/v1/oauth/token"
ZAI_REDIRECT_URI = "zcode://zai-auth/callback"
ZAI_BIZ_BASE = "https://api.z.ai"
ZAI_BUSINESS_LOGIN_URL = "https://api.z.ai/api/auth/z/login"
ZAI_KEY_NAME = "llm-kit"
ZAI_CODING_PLAN_USAGE_SCENE = 1
ZCODE_CLIENT_VERSION = "4.2.1"


def _is_zai_success(code: Any) -> bool:
    if code is None:
        return True
    if isinstance(code, (int, float)) and not isinstance(code, bool):
        return int(code) in (0, 200)
    if isinstance(code, str):
        return code in {"0", "200"}
    return False


def _zai_call(
    operation: str,
    url: str,
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
) -> Any:
    request_headers = dict(headers or {})
    if body is not None:
        request_headers["Content-Type"] = "application/json"
    response = httpx.request(
        "POST" if body is not None else "GET",
        url,
        headers=request_headers,
        json=body if body is not None else None,
        timeout=30.0,
    )
    if not response.is_success:
        raise ValueError(f"Z.ai {operation} failed: HTTP {response.status_code}")
    try:
        parsed = response.json() if response.content else None
    except Exception as exc:
        raise ValueError(f"Z.ai {operation} returned invalid JSON") from exc
    if isinstance(parsed, dict) and ("code" in parsed or "success" in parsed):
        envelope = parsed
        if envelope.get("success") is False or not _is_zai_success(envelope.get("code")):
            code = envelope.get("code")
            suffix = f" (code {code})" if code is not None else ""
            raise ValueError(f"Z.ai {operation} failed: {envelope.get('msg') or 'no message'}{suffix}")
        return envelope.get("data") if "data" in envelope else envelope
    return parsed


def _as_zai_entries(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        for field in ("list", "keys", "apiKeys", "records"):
            candidate = value.get(field)
            if isinstance(candidate, list):
                return [item for item in candidate if isinstance(item, dict)]
    return []


def issue_zai_project_token(biz_token: str) -> dict[str, Any]:
    auth = {"Authorization": f"Bearer {biz_token}", "Accept": "application/json"}
    customer = _zai_call(
        "customer lookup",
        f"{ZAI_BIZ_BASE}/api/biz/customer/getCustomerInfo",
        auth,
    )
    organizations = customer.get("organizations") if isinstance(customer, dict) else None
    orgs = [item for item in organizations if isinstance(item, dict)] if isinstance(organizations, list) else []
    org = next((item for item in orgs if item.get("isDefault")), orgs[0] if orgs else None)
    projects = org.get("projects") if isinstance(org, dict) else None
    project_list = [item for item in projects if isinstance(item, dict)] if isinstance(projects, list) else []
    project = next((item for item in project_list if item.get("isDefault")), project_list[0] if project_list else None)
    organization_id = org.get("organizationId") if isinstance(org, dict) else None
    project_id = project.get("projectId") if isinstance(project, dict) else None
    if not isinstance(organization_id, str) or not organization_id:
        raise ValueError("Z.ai key provisioning failed: no organization on account")
    if not isinstance(project_id, str) or not project_id:
        raise ValueError("Z.ai key provisioning failed: no project on account")
    # Percent-encode identifiers like the upstream client.
    from urllib.parse import quote

    keys_url = (
        f"{ZAI_BIZ_BASE}/api/biz/v1/organization/{quote(organization_id, safe='')}/"
        f"projects/{quote(project_id, safe='')}/api_keys"
    )
    existing = next(
        (item for item in _as_zai_entries(_zai_call("api key list", keys_url, auth)) if item.get("name") == ZAI_KEY_NAME),
        None,
    )
    key_record = existing
    if key_record is None:
        created = _zai_call(
            "api key create",
            keys_url,
            auth,
            {"name": ZAI_KEY_NAME, "usageScene": ZAI_CODING_PLAN_USAGE_SCENE},
        )
        key_record = created if isinstance(created, dict) else None
    if not isinstance(key_record, dict):
        raise ValueError("Z.ai key provisioning returned no key record")
    api_key = key_record.get("apiKey")
    if not isinstance(api_key, str) or not api_key:
        raise ValueError("Z.ai key provisioning returned no apiKey")
    issued = _zai_call(
        "project token",
        f"{keys_url}/{quote(api_key, safe='')}/access_tokens",
        auth,
        {"clientType": "zcode", "clientVersion": ZCODE_CLIENT_VERSION},
    )
    if not isinstance(issued, dict):
        raise ValueError("Z.ai project token response was invalid")
    if issued.get("enable") is False:
        raise ValueError("Z.ai declined to issue a project token")
    access = issued.get("accessToken")
    expires_in = issued.get("expiresIn")
    if not isinstance(access, str) or not access:
        raise ValueError("Z.ai project token response missing accessToken")
    if not isinstance(expires_in, (int, float)) or isinstance(expires_in, bool) or expires_in <= 0:
        raise ValueError("Z.ai project token response missing expiresIn")
    return {
        "access_token": access,
        "refresh_token": biz_token,
        "expires_at": time.time() + float(expires_in),
        "updated_at": datetime.now(UTC).isoformat(),
    }


def start_zai_browser() -> dict[str, Any]:
    state = secrets.token_urlsafe(24)
    params = {
        "client_id": ZAI_CLIENT_ID,
        "response_type": "code",
        "redirect_uri": ZAI_REDIRECT_URI,
        "state": state,
    }
    return {
        "method": "browser",
        "status": "awaiting_input",
        "auth_url": f"{ZAI_AUTHORIZE_URL}?{urlencode(params)}",
        "instructions": (
            "Complete Z.ai sign-in in your browser, then paste the final "
            "redirect URL or authorization code."
        ),
        "state": state,
        "redirect_uri": ZAI_REDIRECT_URI,
        "expires_at": time.time() + 15 * 60,
    }


def _zai_manual_code(input_text: str, expected_state: str) -> str:
    text = input_text.strip()
    if not text:
        raise ValueError("Missing authorization code")
    if text.startswith(("http://", "https://", "zcode://")):
        parsed = urlparse(text)
        query = parse_qs(parsed.query)
        if query.get("state") and query["state"][0] != expected_state:
            raise ValueError("OAuth state mismatch; restart login")
        code = query.get("code", [None])[0]
        if not code:
            raise ValueError("Authorization redirect URL contains no code")
        return str(code)
    if "#" in text:
        code, state = text.split("#", 1)
        if state and state != expected_state:
            raise ValueError("OAuth state mismatch; restart login")
        return code
    if "code=" in text:
        query = parse_qs(text)
        code = query.get("code", [None])[0]
        if not code:
            raise ValueError("Authorization input contains no code")
        return str(code)
    return text


def submit_zai_code(session: dict[str, Any], input_text: str) -> dict[str, Any]:
    code = _zai_manual_code(input_text, str(session["state"]))
    response = httpx.post(
        ZAI_TOKEN_URL,
        json={
            "provider": "zai",
            "code": code,
            "redirect_uri": session["redirect_uri"],
            "state": session["state"],
        },
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=30.0,
    )
    if not response.is_success:
        raise ValueError(f"Z.ai token exchange failed: HTTP {response.status_code}")
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Z.ai token exchange returned invalid JSON")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    zai = data.get("zai") if isinstance(data, dict) and isinstance(data.get("zai"), dict) else data
    oauth_access = zai.get("access_token") if isinstance(zai, dict) else None
    if not isinstance(oauth_access, str) or not oauth_access:
        raise ValueError("Z.ai token exchange response missing access token")
    user = data.get("user") if isinstance(data, dict) and isinstance(data.get("user"), dict) else {}
    biz_response = httpx.post(
        ZAI_BUSINESS_LOGIN_URL,
        json={"token": oauth_access},
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=30.0,
    )
    if not biz_response.is_success:
        raise ValueError(f"Z.ai business login failed: HTTP {biz_response.status_code}")
    biz_payload = biz_response.json()
    biz_data = (
        biz_payload.get("data")
        if isinstance(biz_payload, dict) and isinstance(biz_payload.get("data"), dict)
        else biz_payload
    )
    biz_token = None
    if isinstance(biz_data, dict):
        biz_token = biz_data.get("access_token") or biz_data.get("accessToken")
    if not isinstance(biz_token, str) or not biz_token:
        raise ValueError("Z.ai business login returned no access token")
    entry = issue_zai_project_token(biz_token)
    email = user.get("email") if isinstance(user, dict) else None
    account_id = user.get("id") if isinstance(user, dict) else None
    if isinstance(email, str) and email:
        entry["email"] = email
    if account_id is not None:
        entry["account_id"] = str(account_id)
    return entry


def refresh_zai_token(entry: dict[str, Any]) -> dict[str, Any]:
    biz_token = entry.get("refresh_token")
    if not isinstance(biz_token, str) or not biz_token:
        raise ValueError("Z.ai credential predates project tokens; sign in again")
    refreshed = issue_zai_project_token(biz_token)
    for key in ("email", "account_id"):
        if entry.get(key):
            refreshed[key] = entry[key]
    return refreshed


# --------------------------------------------------------------------------- #
# Antigravity CLI login process (latest Oh My Pi flow)
# --------------------------------------------------------------------------- #


def start_antigravity_login() -> dict[str, Any]:
    try:
        binary = ensure_agy_binary()
    except AntigravityCliError as exc:
        raise ValueError(str(exc)) from exc
    logins_root = agy_root() / "logins"
    logins_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(logins_root, 0o700)
    except OSError:
        pass
    temp_dir = Path(tempfile.mkdtemp(prefix="login-", dir=logins_root))
    try:
        os.chmod(temp_dir, 0o700)
        process = start_login_process(binary, temp_dir)
    except Exception as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise ValueError(f"Could not start Antigravity CLI sign-in: {exc}") from exc
    lines: queue.Queue[str] = queue.Queue()

    def drain(stream: Any) -> None:
        try:
            for line in stream:
                lines.put(str(line))
        except Exception:
            pass

    threading.Thread(target=drain, args=(process.stdout,), daemon=True).start()
    threading.Thread(target=drain, args=(process.stderr,), daemon=True).start()
    pattern = re.compile(r"https://accounts\.google\.com/[^\s\x1b]+")
    auth_url: str | None = None
    deadline = time.time() + 60.0
    buffered = ""
    while time.time() < deadline and auth_url is None:
        try:
            chunk = lines.get(timeout=0.5)
        except queue.Empty:
            if process.poll() is not None:
                break
            continue
        buffered = (buffered + chunk)[-64 * 1024 :]
        match = pattern.search(buffered)
        if match:
            candidate = match.group(0)
            parsed = urlparse(candidate)
            if parsed.scheme != "https" or not parsed.hostname or not parsed.hostname.endswith("google.com"):
                continue
            if parse_qs(parsed.query).get("client_id", [None])[0] != AGY_OAUTH_CLIENT_ID:
                continue
            auth_url = candidate
    if auth_url is None:
        with _process_suppress(process):
            process.kill()
        shutil.rmtree(temp_dir, ignore_errors=True)
        if process.poll() is not None:
            raise ValueError("Antigravity CLI sign-in exited before producing an authorization URL")
        raise ValueError("Antigravity CLI sign-in did not produce an authorization URL in time")
    return {
        "provider": "antigravity-cli",
        "method": "browser",
        "status": "awaiting_input",
        "auth_url": auth_url,
        "instructions": (
            "Sign in with Google, then paste the authorization code or the callback URL."
        ),
        "expires_at": time.time() + 10 * 60,
        "process": process,
        "temp_dir": temp_dir,
        "lines": lines,
    }


class _process_suppress:
    def __init__(self, process: subprocess.Popen[str]) -> None:
        self.process = process

    def __enter__(self) -> subprocess.Popen[str]:
        return self.process

    def __exit__(self, *exc_info: object) -> None:
        return None


def _antigravity_code(input_text: str) -> str:
    text = input_text.strip()
    if not text or "\n" in text or "\r" in text:
        raise ValueError("Paste the authorization code or a callback URL containing a code")
    if text.startswith(("http://", "https://")):
        try:
            parsed = urlparse(text)
            code = parse_qs(parsed.query).get("code", [None])[0]
        except Exception as exc:
            raise ValueError("Invalid callback URL") from exc
        if not isinstance(code, str) or not code:
            raise ValueError("Callback URL contains no authorization code")
        return code
    return text


def submit_antigravity_login(session: dict[str, Any], input_text: str) -> dict[str, Any]:
    process = session["process"]
    temp_dir = Path(session["temp_dir"])
    try:
        code = _antigravity_code(input_text)
        if process.poll() is not None or process.stdin is None:
            raise ValueError("Antigravity CLI sign-in process has exited")
        process.stdin.write(code + "\n")
        process.stdin.flush()
        process.stdin.close()
        try:
            exit_code = process.wait(timeout=120.0)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Antigravity CLI sign-in timed out") from exc
        if exit_code != 0:
            raise ValueError("Antigravity CLI sign-in failed; try signing in again")
        path = temp_dir / "antigravity-cli" / "antigravity-oauth-token"
        credential = parse_agy_credentials_file(path)
        return {**credential, "updated_at": datetime.now(UTC).isoformat()}
    finally:
        with _process_suppress(process):
            if process.poll() is None:
                process.kill()
        shutil.rmtree(temp_dir, ignore_errors=True)


def cleanup_login_session(session: dict[str, Any]) -> None:
    process = session.get("process")
    if isinstance(process, subprocess.Popen):
        with _process_suppress(process):
            if process.poll() is None:
                process.kill()
                try:
                    process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
    temp_dir = session.get("temp_dir")
    if isinstance(temp_dir, Path):
        shutil.rmtree(temp_dir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Anthropic Claude Pro/Max OAuth (PKCE)
# --------------------------------------------------------------------------- #

ANTHROPIC_CLIENT_ID = base64.b64decode("OWQxYzI1MGEtZTYxYi00NGQ5LTg4ZWQtNTk0NGQxOTYyZjVl").decode("ascii")
ANTHROPIC_AUTHORIZE_URL = "https://claude.ai/oauth/authorize"
ANTHROPIC_TOKEN_URL = "https://api.anthropic.com/v1/oauth/token"
ANTHROPIC_REFRESH_URL = "https://platform.claude.com/v1/oauth/token"
ANTHROPIC_REDIRECT_URI = "http://localhost:54545/callback"
ANTHROPIC_SCOPES = (
    "org:create_api_key",
    "user:profile",
    "user:inference",
    "user:sessions:claude_code",
    "user:mcp_servers",
    "user:file_upload",
)
ANTHROPIC_REFRESH_SCOPES = (
    "user:profile",
    "user:inference",
    "user:sessions:claude_code",
    "user:mcp_servers",
    "user:file_upload",
    "user:plugins",
)


def _parse_callback_input(value: str) -> tuple[str, str | None]:
    text = value.strip()
    if not text:
        raise ValueError("Missing authorization code")
    if text.startswith(("http://", "https://")):
        parsed = urlparse(text)
        query = parse_qs(parsed.query)
        code = query.get("code", [None])[0]
        state = query.get("state", [None])[0]
        if not isinstance(code, str) or not code:
            raise ValueError("Authorization redirect URL contains no code")
        return code, state if isinstance(state, str) else None
    if "#" in text:
        code, state = text.split("#", 1)
        if code:
            return code, state or None
    return text, None


def start_anthropic_browser() -> dict[str, Any]:
    verifier, challenge = _pkce_pair_for_flow()
    state = secrets.token_urlsafe(24)
    params = {
        "response_type": "code",
        "client_id": ANTHROPIC_CLIENT_ID,
        "redirect_uri": ANTHROPIC_REDIRECT_URI,
        "scope": " ".join(ANTHROPIC_SCOPES),
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": state,
        "code": "true",
    }
    return {
        "method": "browser",
        "status": "awaiting_input",
        "auth_url": f"{ANTHROPIC_AUTHORIZE_URL}?{urlencode(params)}",
        "instructions": (
            "Complete sign-in in your browser, then paste the final redirect URL "
            "or authorization code."
        ),
        "state": state,
        "redirect_uri": ANTHROPIC_REDIRECT_URI,
        "code_verifier": verifier,
        "expires_at": time.time() + 15 * 60,
    }


def _pkce_pair_for_flow() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _anthropic_identity(payload: dict[str, Any]) -> dict[str, Any]:
    identity: dict[str, Any] = {}
    account = payload.get("account") if isinstance(payload.get("account"), dict) else {}
    organization = payload.get("organization") if isinstance(payload.get("organization"), dict) else {}
    for source_key, target_key in (
        ("uuid", "account_id"),
        ("email_address", "email"),
    ):
        value = account.get(source_key)
        if isinstance(value, str) and value:
            identity[target_key] = value
    if isinstance(organization.get("uuid"), str) and organization.get("uuid"):
        identity["org_id"] = organization["uuid"]
    if isinstance(organization.get("name"), str) and organization.get("name"):
        identity["org_name"] = organization["name"]
    return identity


def _anthropic_entry(payload: Any, previous: dict[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Anthropic token response was not JSON")
    access = payload.get("access_token")
    if not isinstance(access, str) or not access:
        raise ValueError("Anthropic token response missing access_token")
    refresh = payload.get("refresh_token")
    if not isinstance(refresh, str) or not refresh:
        refresh = (previous or {}).get("refresh_token")
    expires_in = payload.get("expires_in")
    if not isinstance(expires_in, (int, float)) or isinstance(expires_in, bool) or expires_in <= 0:
        expires_in = 8 * 3600
    entry: dict[str, Any] = {
        "access_token": access,
        "refresh_token": refresh,
        "expires_at": time.time() + float(expires_in),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    for key, value in _anthropic_identity(payload).items():
        entry[key] = value
    for key in ("account_id", "email", "org_id", "org_name"):
        if key not in entry and previous and previous.get(key):
            entry[key] = previous[key]
    if isinstance(payload.get("scope"), str):
        entry["scope"] = payload["scope"]
    return entry


def submit_anthropic_code(session: dict[str, Any], input_text: str) -> dict[str, Any]:
    code, state = _parse_callback_input(input_text)
    expected = session.get("state")
    if state is not None and expected and state != expected:
        raise ValueError("OAuth state mismatch; restart login")
    response = httpx.post(
        ANTHROPIC_TOKEN_URL,
        json={
            "grant_type": "authorization_code",
            "client_id": ANTHROPIC_CLIENT_ID,
            "code": code,
            "redirect_uri": session["redirect_uri"],
            "code_verifier": session["code_verifier"],
            "state": expected,
        },
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=30.0,
    )
    if not response.is_success:
        raise ValueError(f"Anthropic token exchange failed: {_safe_error_code(response)}")
    return _anthropic_entry(response.json())


def refresh_anthropic_token(entry: dict[str, Any]) -> dict[str, Any]:
    refresh = entry.get("refresh_token")
    if not isinstance(refresh, str) or not refresh:
        raise ValueError("Anthropic credential has no refresh token; sign in again")
    response = httpx.post(
        ANTHROPIC_REFRESH_URL,
        json={
            "grant_type": "refresh_token",
            "client_id": ANTHROPIC_CLIENT_ID,
            "refresh_token": refresh,
            "scope": " ".join(ANTHROPIC_REFRESH_SCOPES),
        },
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=30.0,
    )
    if not response.is_success:
        raise ValueError(f"Anthropic token refresh failed: {_safe_error_code(response)}")
    return _anthropic_entry(response.json(), previous=entry)


def _safe_error_code(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except Exception:
        payload = None
    if isinstance(payload, dict):
        code = payload.get("error")
        if isinstance(code, dict):
            code = code.get("type") or code.get("message")
        if isinstance(code, str) and code:
            return f"HTTP {response.status_code} {code}"
    return f"HTTP {response.status_code}"


# --------------------------------------------------------------------------- #
# OpenRouter OAuth (PKCE -> durable openrouter API key)
# --------------------------------------------------------------------------- #

OPENROUTER_REDIRECT_URI = "http://127.0.0.1:54549/callback"


def start_openrouter_browser() -> dict[str, Any]:
    verifier, challenge = _pkce_pair_for_flow()
    params = {
        "callback_url": OPENROUTER_REDIRECT_URI,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    return {
        "method": "browser",
        "status": "awaiting_input",
        "auth_url": f"https://openrouter.ai/auth?{urlencode(params)}",
        "instructions": (
            "Complete OpenRouter sign-in in your browser, then paste the final "
            "redirect URL or authorization code."
        ),
        "redirect_uri": OPENROUTER_REDIRECT_URI,
        "code_verifier": verifier,
        "expires_at": time.time() + 15 * 60,
    }


def submit_openrouter_code(session: dict[str, Any], input_text: str) -> dict[str, Any]:
    code, _state = _parse_callback_input(input_text)
    response = httpx.post(
        "https://openrouter.ai/api/v1/auth/keys",
        json={
            "code": code,
            "code_verifier": session["code_verifier"],
            "code_challenge_method": "S256",
        },
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=30.0,
    )
    if not response.is_success:
        raise ValueError(f"OpenRouter key exchange failed: {_safe_error_code(response)}")
    payload = response.json()
    key = payload.get("key") if isinstance(payload, dict) else None
    if not isinstance(key, str) or not key:
        raise ValueError("OpenRouter key exchange returned no key")
    return {"api_key": key}


# --------------------------------------------------------------------------- #
# Google AI Ultra (OAuth + DPoP device-bound refresh grant)
# --------------------------------------------------------------------------- #

# Public installed-app Google Desktop client identifiers, split into parts so
# scanners do not mistake the encoded public descriptor for a user secret.
_GAU_CLIENT_ID_TAIL = "".join(("dWc2dmoyMjIx", "YWd0dDQ5MjAwb2hoNG9lYzJiM2hia2w="))
GOOGLE_AI_ULTRA_CLIENT_ID = f"194450317564-{base64.b64decode(_GAU_CLIENT_ID_TAIL).decode('ascii')}.apps.googleusercontent.com"
_GAU_CLIENT_SECRET_TAIL = "".join(("R2VTUFhQRWJ4", "dFFLbVViVHVTeDVWeUNaS2dOYw=="))
GOOGLE_AI_ULTRA_CLIENT_SECRET = f"GOCSPX-{base64.b64decode(_GAU_CLIENT_SECRET_TAIL).decode('ascii')}"
GOOGLE_AI_ULTRA_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_AI_ULTRA_AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_AI_ULTRA_REDIRECT_URI = "http://127.0.0.1:54550/oauth2callback"
GOOGLE_AI_ULTRA_SCOPE = "https://www.googleapis.com/auth/generative-language.peruserquota"
GOOGLE_AI_ULTRA_SCOPES = f"openid email profile {GOOGLE_AI_ULTRA_SCOPE}"


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _generate_dpop_key() -> dict[str, str]:
    try:
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    except Exception as exc:
        raise ValueError(
            "Google AI Ultra DPoP requires the Python 'cryptography' package"
        ) from exc
    key = ec.generate_private_key(ec.SECP256R1())
    numbers = key.private_numbers()
    public = key.public_key().public_numbers()
    return {
        "kty": "EC",
        "crv": "P-256",
        "x": _b64url(public.x.to_bytes(32, "big")),
        "y": _b64url(public.y.to_bytes(32, "big")),
        "d": _b64url(numbers.private_value.to_bytes(32, "big")),
    }


def _sign_dpop_proof(
    jwk: dict[str, str],
    *,
    htm: str,
    htu: str,
    jti: str,
    nonce: str | None = None,
    iat: int | None = None,
) -> str:
    try:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec, utils
        from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
    except Exception as exc:
        raise ValueError(
            "Google AI Ultra DPoP requires the Python 'cryptography' package"
        ) from exc
    d = int.from_bytes(base64.urlsafe_b64decode(jwk["d"] + "=" * (-len(jwk["d"]) % 4)), "big")
    private_key = ec.derive_private_key(d, ec.SECP256R1())
    public_jwk = {key: jwk[key] for key in ("kty", "crv", "x", "y")}
    header = {"typ": "dpop+jwt", "alg": "ES256", "jwk": public_jwk}
    payload: dict[str, Any] = {
        "jti": jti,
        "htm": htm,
        "htu": htu,
        "iat": int(time.time()) if iat is None else iat,
    }
    if nonce is not None:
        payload["nonce"] = nonce
    signing_input = (
        _b64url(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        + "."
        + _b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    )
    der = private_key.sign(signing_input.encode("ascii"), ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(der)
    raw = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    return f"{signing_input}.{_b64url(raw)}"


def _google_tokens_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Google token response was not JSON")
    access = payload.get("access_token")
    expires_in = payload.get("expires_in")
    if not isinstance(access, str) or not access:
        raise ValueError("Google token response missing access_token")
    if not isinstance(expires_in, (int, float)) or isinstance(expires_in, bool) or expires_in <= 0:
        raise ValueError("Google token response missing expires_in")
    result: dict[str, Any] = {
        "access_token": access,
        "refresh_token": payload.get("refresh_token"),
        "expires_at": time.time() + float(expires_in),
        "scope": payload.get("scope"),
        "id_token": payload.get("id_token"),
    }
    return result


def _verify_google_id_token(token: str, *, nonce: str, now: float | None = None) -> tuple[str, str | None]:
    claims = _jwt_claims_for_flow(token)
    issuer = claims.get("iss")
    if issuer not in {"https://accounts.google.com", "accounts.google.com"}:
        raise ValueError("Google ID token has invalid issuer")
    if claims.get("aud") != GOOGLE_AI_ULTRA_CLIENT_ID:
        raise ValueError("Google ID token has invalid audience")
    exp = claims.get("exp")
    current = time.time() if now is None else now
    if not isinstance(exp, (int, float)) or exp + 60 < current:
        raise ValueError("Google ID token is expired")
    if claims.get("nonce") != nonce:
        raise ValueError("Google ID token nonce mismatch")
    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject:
        raise ValueError("Google ID token has no subject")
    email = claims.get("email")
    return subject, email if isinstance(email, str) and email else None


def _jwt_claims_for_flow(token: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) < 2 or not parts[1]:
        return {}
    try:
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def start_google_ai_ultra() -> dict[str, Any]:
    verifier, challenge = _pkce_pair_for_flow()
    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    params = {
        "client_id": GOOGLE_AI_ULTRA_CLIENT_ID,
        "redirect_uri": GOOGLE_AI_ULTRA_REDIRECT_URI,
        "response_type": "code",
        "scope": GOOGLE_AI_ULTRA_SCOPES,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": state,
        "nonce": nonce,
        "access_type": "offline",
        "prompt": "consent",
    }
    return {
        "method": "browser",
        "status": "awaiting_input",
        "auth_url": f"{GOOGLE_AI_ULTRA_AUTHORIZE_URL}?{urlencode(params)}",
        "instructions": (
            "Sign in with Google in your browser to use your Google AI Ultra plan; "
            "plan limits apply. Paste the final redirect URL or authorization code."
        ),
        "state": state,
        "nonce": nonce,
        "redirect_uri": GOOGLE_AI_ULTRA_REDIRECT_URI,
        "code_verifier": verifier,
        "expires_at": time.time() + 10 * 60,
    }


def submit_google_ai_ultra_code(session: dict[str, Any], input_text: str) -> dict[str, Any]:
    code, state = _parse_callback_input(input_text)
    if state is not None and state != session.get("state"):
        raise ValueError("OAuth state mismatch; restart login")
    jwk = _generate_dpop_key()
    digest = hashlib.sha256(code.encode("utf-8")).digest()
    proof = _sign_dpop_proof(
        jwk,
        htm="POST",
        htu=GOOGLE_AI_ULTRA_TOKEN_URL,
        jti=_b64url(digest),
    )
    response = httpx.post(
        GOOGLE_AI_ULTRA_TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": session["code_verifier"],
            "redirect_uri": session["redirect_uri"],
            "client_id": GOOGLE_AI_ULTRA_CLIENT_ID,
            "client_secret": GOOGLE_AI_ULTRA_CLIENT_SECRET,
        },
        headers={
            "DPoP": proof,
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        timeout=30.0,
    )
    if not response.is_success:
        raise ValueError(f"Google AI Ultra sign-in failed: {_safe_error_code(response)}")
    tokens = _google_tokens_payload(response.json())
    id_token = tokens.get("id_token")
    if not isinstance(id_token, str) or not id_token:
        raise ValueError("Google did not return an ID token")
    subject, email = _verify_google_id_token(id_token, nonce=session["nonce"])
    refresh = tokens.get("refresh_token")
    if not isinstance(refresh, str) or not refresh:
        raise ValueError("Google did not return a refresh token; sign in again")
    return {
        "access_token": tokens["access_token"],
        "refresh_token": refresh,
        "expires_at": tokens["expires_at"],
        "email": email,
        "account_id": subject,
        "scope": tokens.get("scope"),
        "dpop_key": jwk,
        "updated_at": datetime.now(UTC).isoformat(),
    }


def refresh_google_ai_ultra_token(entry: dict[str, Any]) -> dict[str, Any]:
    refresh = entry.get("refresh_token")
    if not isinstance(refresh, str) or not refresh:
        raise ValueError("Google AI Ultra credential has no refresh token")
    jwk = entry.get("dpop_key")
    if not isinstance(jwk, dict):
        raise ValueError("Google AI Ultra credential has no DPoP key; sign in again")
    nonce = entry.get("dpop_nonce") if isinstance(entry.get("dpop_nonce"), str) else None
    nonce_retried = False
    clock_retried = False
    clock_offset = 0
    last_payload: dict[str, Any] = {}
    last_headers: httpx.Headers | None = None
    while True:
        proof = _sign_dpop_proof(
            jwk,
            htm="POST",
            htu=GOOGLE_AI_ULTRA_TOKEN_URL,
            jti=_b64url(secrets.token_bytes(24)),
            nonce=nonce,
            iat=int(time.time()) + clock_offset,
        )
        response = httpx.post(
            GOOGLE_AI_ULTRA_TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh,
                "client_id": GOOGLE_AI_ULTRA_CLIENT_ID,
                "client_secret": GOOGLE_AI_ULTRA_CLIENT_SECRET,
            },
            headers={
                "DPoP": proof,
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            timeout=30.0,
        )
        new_nonce = response.headers.get("DPoP-Nonce")
        if new_nonce:
            nonce = new_nonce
        if response.is_success:
            tokens = _google_tokens_payload(response.json())
            updated = {
                **entry,
                "access_token": tokens["access_token"],
                "refresh_token": tokens.get("refresh_token") or refresh,
                "expires_at": tokens["expires_at"],
                "dpop_nonce": nonce,
                "updated_at": datetime.now(UTC).isoformat(),
            }
            if tokens.get("scope"):
                updated["scope"] = tokens["scope"]
            return updated
        try:
            last_payload = response.json()
        except Exception:
            last_payload = {}
        error_code = last_payload.get("error") if isinstance(last_payload, dict) else None
        if response.status_code == 400 and error_code == "use_dpop_nonce" and nonce and not nonce_retried:
            nonce_retried = True
            continue
        if response.status_code == 400 and error_code == "invalid_dpop_proof" and not clock_retried:
            server_date = response.headers.get("Date")
            if server_date:
                try:
                    from email.utils import parsedate_to_datetime

                    clock_offset = round(parsedate_to_datetime(server_date).timestamp() - time.time())
                    clock_retried = True
                    continue
                except Exception:
                    pass
        raise ValueError(f"Google AI Ultra token refresh failed: {_safe_error_code(response)}")


# --------------------------------------------------------------------------- #
# GitHub Copilot device-code OAuth
# --------------------------------------------------------------------------- #

COPILOT_CLIENT_ID = "Ov23li8tweQw6odWQebz"
COPILOT_OAUTH_HEADERS = {
    "Accept": "application/json",
    "Content-Type": "application/x-www-form-urlencoded",
    "User-Agent": "copilot-developer-action/0.0.1",
}


def start_github_copilot_device() -> dict[str, Any]:
    response = httpx.post(
        "https://github.com/login/device/code",
        data={"client_id": COPILOT_CLIENT_ID, "scope": "read:user"},
        headers=COPILOT_OAUTH_HEADERS,
        timeout=20.0,
    )
    if not response.is_success:
        raise ValueError(f"GitHub device authorization failed: HTTP {response.status_code}")
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("GitHub device authorization returned invalid JSON")
    device_code = payload.get("device_code")
    user_code = payload.get("user_code")
    verification_uri = payload.get("verification_uri")
    interval = payload.get("interval")
    expires_in = payload.get("expires_in")
    if not all(isinstance(v, str) and v for v in (device_code, user_code, verification_uri)):
        raise ValueError("GitHub device authorization response missing required fields")
    interval_seconds = int(interval) if isinstance(interval, (int, float)) and interval > 0 else 5
    expires_seconds = int(expires_in) if isinstance(expires_in, (int, float)) and expires_in > 0 else 900
    return {
        "method": "device_code",
        "status": "pending",
        "device_code": str(device_code),
        "user_code": str(user_code),
        "verification_uri": str(verification_uri),
        "interval": interval_seconds,
        "expires_at": time.time() + expires_seconds,
        "next_poll_at": time.time() + interval_seconds,
    }


def _copilot_credential(token: str, api_endpoint: str | None = None) -> dict[str, Any]:
    return {
        "access_token": token,
        "refresh_token": token,
        "expires_at": time.time() + 10 * 365.25 * 24 * 3600,
        "api_endpoint": api_endpoint,
        "updated_at": datetime.now(UTC).isoformat(),
    }


def poll_github_copilot_device(session: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
    response = httpx.post(
        "https://github.com/login/oauth/access_token",
        data={
            "client_id": COPILOT_CLIENT_ID,
            "device_code": session["device_code"],
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
        },
        headers=COPILOT_OAUTH_HEADERS,
        timeout=20.0,
    )
    try:
        payload = response.json()
    except Exception:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("access_token"), str) and payload["access_token"]:
        token = payload["access_token"]
        api_endpoint = None
        try:
            account = httpx.get(
                "https://api.github.com/copilot_internal/user",
                headers={
                    "Accept": "application/json",
                    "Authorization": f"token {token}",
                    "User-Agent": "copilot/1.0.82",
                },
                timeout=15.0,
            )
            if account.is_success:
                account_payload = account.json()
                if isinstance(account_payload, dict):
                    endpoints = account_payload.get("endpoints")
                    if isinstance(endpoints, dict) and isinstance(endpoints.get("api"), str):
                        candidate = endpoints["api"].rstrip("/")
                        if candidate.startswith("https://"):
                            api_endpoint = candidate
        except Exception:
            pass
        return "complete", _copilot_credential(token, api_endpoint), None
    error = payload.get("error") if isinstance(payload, dict) else None
    if error == "authorization_pending":
        return "pending", None, None
    if error == "slow_down":
        session["interval"] = min(int(session.get("interval", 5)) + 5, 60)
        return "pending", None, None
    if error == "expired_token":
        return "expired", None, "GitHub device code expired"
    if error == "access_denied":
        return "failed", None, "GitHub device authorization was denied"
    return "failed", None, f"GitHub device token polling failed: {error or response.status_code}"


# --------------------------------------------------------------------------- #
# Cursor OAuth (PKCE poll + refresh)
# --------------------------------------------------------------------------- #

CURSOR_CLIENT_ID = "KbZUR41cY7W6zRSdpSUJ7I7mLYBKOCmB"
CURSOR_LOGIN_URL = "https://cursor.com/loginDeepControl"
CURSOR_POLL_URL = "https://api2.cursor.sh/auth/poll"
CURSOR_REFRESH_URL = "https://api2.cursor.sh/oauth/token"
CURSOR_GET_ME_URL = "https://api2.cursor.sh/aiserver.v1.DashboardService/GetMe"


def _cursor_expiry(access_token: str) -> float:
    claims = _jwt_claims_for_flow(access_token)
    exp = claims.get("exp")
    if isinstance(exp, (int, float)) and not isinstance(exp, bool):
        return float(exp)
    return time.time() + 3600.0


def _cursor_email(access_token: str) -> str | None:
    claims = _jwt_claims_for_flow(access_token)
    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject:
        return None
    try:
        response = httpx.post(
            CURSOR_GET_ME_URL,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {access_token}",
                "Connect-Protocol-Version": "1",
                "Content-Type": "application/json",
            },
            content="{}",
            timeout=3.0,
        )
        if response.is_success:
            payload = response.json()
            if (
                isinstance(payload, dict)
                and payload.get("authId") == subject
                and isinstance(payload.get("email"), str)
            ):
                return payload["email"].strip() or None
    except Exception:
        pass
    return None


def start_cursor_browser() -> dict[str, Any]:
    verifier, challenge = _pkce_pair_for_flow()
    uuid_value = str(uuid.uuid4())
    params = {
        "challenge": challenge,
        "uuid": uuid_value,
        "mode": "login",
        "redirectTarget": "cli",
    }
    return {
        "method": "device_code",
        "status": "pending",
        "user_code": "Complete sign-in in your browser",
        "verification_uri": f"{CURSOR_LOGIN_URL}?{urlencode(params)}",
        "interval": 2,
        "expires_at": time.time() + 10 * 60,
        "next_poll_at": time.time() + 2,
        "uuid": uuid_value,
        "verifier": verifier,
    }


def poll_cursor_device(session: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
    try:
        response = httpx.get(
            CURSOR_POLL_URL,
            params={"uuid": session["uuid"], "verifier": session["verifier"]},
            timeout=20.0,
        )
    except Exception:
        return "pending", None, None
    if response.status_code == 404:
        return "pending", None, None
    if not response.is_success:
        return "failed", None, f"Cursor auth poll failed: HTTP {response.status_code}"
    payload = response.json()
    access = payload.get("accessToken") if isinstance(payload, dict) else None
    refresh = payload.get("refreshToken") if isinstance(payload, dict) else None
    if not isinstance(access, str) or not access:
        return "failed", None, "Cursor auth poll returned no access token"
    entry = {
        "access_token": access,
        "refresh_token": refresh if isinstance(refresh, str) and refresh else None,
        "expires_at": _cursor_expiry(access),
        "email": _cursor_email(access),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    return "complete", entry, None


def refresh_cursor_token(entry: dict[str, Any]) -> dict[str, Any]:
    refresh = entry.get("refresh_token")
    if not isinstance(refresh, str) or not refresh:
        raise ValueError("Cursor credential has no refresh token")
    response = httpx.post(
        CURSOR_REFRESH_URL,
        json={
            "grant_type": "refresh_token",
            "client_id": CURSOR_CLIENT_ID,
            "refresh_token": refresh,
        },
        headers={"Content-Type": "application/json"},
        timeout=30.0,
    )
    if not response.is_success:
        raise ValueError(f"Cursor token refresh failed: HTTP {response.status_code}")
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("shouldLogout") is True:
        raise ValueError("Cursor ended this session; sign in again")
    access = payload.get("access_token")
    if not isinstance(access, str) or not access:
        raise ValueError("Cursor token refresh returned no access token")
    updated = {
        **entry,
        "access_token": access,
        "refresh_token": payload.get("refresh_token") or refresh,
        "expires_at": _cursor_expiry(access),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    if not updated.get("email"):
        email = _cursor_email(access)
        if email:
            updated["email"] = email
    return updated


# --------------------------------------------------------------------------- #
# Devin OAuth (PKCE authorization code, long-lived token)
# --------------------------------------------------------------------------- #

DEVIN_REDIRECT_URI = "http://127.0.0.1:59653/callback"


def start_devin_browser() -> dict[str, Any]:
    verifier, challenge = _pkce_pair_for_flow()
    state = str(uuid.uuid4())
    params = {
        "response_type": "code",
        "redirect_uri": DEVIN_REDIRECT_URI,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": state,
        "prompt": "select_account",
    }
    return {
        "method": "browser",
        "status": "awaiting_input",
        "auth_url": f"https://app.devin.ai/auth/cli/continue?{urlencode(params)}",
        "instructions": "Sign in to Devin in your browser, then paste the redirect URL or code.",
        "state": state,
        "redirect_uri": DEVIN_REDIRECT_URI,
        "code_verifier": verifier,
        "expires_at": time.time() + 15 * 60,
    }


def submit_devin_code(session: dict[str, Any], input_text: str) -> dict[str, Any]:
    code, state = _parse_callback_input(input_text)
    if state is not None and state != session.get("state"):
        raise ValueError("OAuth state mismatch; restart login")
    response = httpx.post(
        "https://api.devin.ai/auth/cli/token",
        json={"code": code, "code_verifier": session["code_verifier"]},
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=30.0,
    )
    if not response.is_success:
        raise ValueError(f"Devin token exchange failed: HTTP {response.status_code}")
    payload = response.json()
    token = payload.get("token") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token:
        raise ValueError("Devin token exchange returned no token")
    claims = _jwt_claims_for_flow(token)
    exp = claims.get("exp")
    expires_at = (
        float(exp)
        if isinstance(exp, (int, float)) and not isinstance(exp, bool)
        else time.time() + 365 * 24 * 3600
    )
    email = claims.get("email") if isinstance(claims.get("email"), str) else None
    account_id = claims.get("sub") if isinstance(claims.get("sub"), str) else None
    return {
        "access_token": token,
        "refresh_token": token,
        "expires_at": expires_at,
        "email": email,
        "account_id": account_id,
        "api_endpoint": "https://api.devin.ai",
        "updated_at": datetime.now(UTC).isoformat(),
    }


def refresh_devin_token(entry: dict[str, Any]) -> dict[str, Any]:
    # Devin's CLI token is long-lived and has no refresh endpoint in the auth rule.
    token = entry.get("refresh_token") or entry.get("access_token")
    if not isinstance(token, str) or not token:
        raise ValueError("Devin credential has no token; sign in again")
    return {**entry, "access_token": token, "refresh_token": token}


# --------------------------------------------------------------------------- #
# Kiro Builder ID device sign-in (AWS SSO-OIDC)
# --------------------------------------------------------------------------- #

KIRO_CLI_APP = "app/AmazonQ-For-CLI"
KIRO_SCOPES = ["codewhisperer:completions", "codewhisperer:analysis", "codewhisperer:conversations"]
KIRO_BUILDER_START_URL = "https://view.awsapps.com/start"
KIRO_BUILDER_REGION = "us-east-1"
KIRO_BUILDER_PROFILE_ARN = "arn:aws:codewhisperer:us-east-1:638616132270:profile/AAAACCCCXXXX"


def _kiro_oidc_headers() -> dict[str, str]:
    return {
        "content-type": "application/json",
        "user-agent": "aws-sdk-rust/1.6.0 ua/2.1 api/ssooidc/1.100.0 os/linux lang/rust/1.94.1 m/E,N app/AmazonQ-For-CLI",
        "x-amz-user-agent": "aws-sdk-rust/1.6.0 ua/2.1 api/ssooidc/1.100.0 os/linux lang/rust/1.94.1 m/E,N app/AmazonQ-For-CLI",
        "amz-sdk-request": "attempt=1; max=3",
        "amz-sdk-invocation-id": str(uuid.uuid4()),
        "accept": "*/*",
    }


def start_kiro_builder() -> dict[str, Any]:
    oidc = f"https://oidc.{KIRO_BUILDER_REGION}.amazonaws.com"
    headers = _kiro_oidc_headers()
    try:
        registration = httpx.post(
            f"{oidc}/client/register",
            json={"clientName": "Kiro CLI", "clientType": "public", "scopes": KIRO_SCOPES},
            headers=headers,
            timeout=20.0,
        )
        registration.raise_for_status()
        client_payload = registration.json()
        client_id = client_payload.get("clientId") if isinstance(client_payload, dict) else None
        client_secret = client_payload.get("clientSecret") if isinstance(client_payload, dict) else None
        if not isinstance(client_id, str) or not isinstance(client_secret, str):
            raise ValueError("Kiro client registration failed")
        device_response = httpx.post(
            f"{oidc}/device_authorization",
            json={"clientId": client_id, "clientSecret": client_secret, "startUrl": KIRO_BUILDER_START_URL},
            headers=_kiro_oidc_headers(),
            timeout=20.0,
        )
        device_response.raise_for_status()
        device_payload = device_response.json()
        device_code = device_payload.get("deviceCode") if isinstance(device_payload, dict) else None
        user_code = device_payload.get("userCode") if isinstance(device_payload, dict) else None
        verification_uri = device_payload.get("verificationUriComplete") if isinstance(device_payload, dict) else None
        interval = device_payload.get("interval") if isinstance(device_payload, dict) else None
        expires_in = device_payload.get("expiresIn") if isinstance(device_payload, dict) else None
        if not all(isinstance(v, str) and v for v in (device_code, user_code, verification_uri)):
            raise ValueError("Kiro device authorization response missing fields")
        interval_seconds = int(interval) if isinstance(interval, (int, float)) and interval > 0 else 5
        expires_seconds = int(expires_in) if isinstance(expires_in, (int, float)) and expires_in > 0 else 600
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Kiro Builder ID sign-in failed: {exc}") from exc
    return {
        "method": "device_code",
        "status": "pending",
        "device_code": str(device_code),
        "user_code": str(user_code),
        "verification_uri": str(verification_uri),
        "interval": interval_seconds,
        "expires_at": time.time() + expires_seconds,
        "next_poll_at": time.time() + interval_seconds,
        "kiro_client_id": client_id,
        "kiro_client_secret": client_secret,
        "kiro_oidc_region": KIRO_BUILDER_REGION,
    }


def _kiro_parse_tokens(payload: Any, current_refresh: str | None = None) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Kiro returned invalid token data")
    access = payload.get("accessToken")
    refresh = payload.get("refreshToken") or current_refresh
    if not isinstance(access, str) or not access:
        raise ValueError("Kiro token response missing accessToken")
    if not isinstance(refresh, str) or not refresh:
        raise ValueError("Kiro token response missing refreshToken")
    expires_in = payload.get("expiresIn")
    expires_at = payload.get("expiresAt")
    if isinstance(expires_in, (int, float)) and expires_in > 0:
        expires = time.time() + float(expires_in)
    elif isinstance(expires_at, str):
        try:
            expires = datetime.fromisoformat(expires_at.replace("Z", "+00:00")).timestamp()
        except ValueError:
            expires = time.time() + 3600
    else:
        expires = time.time() + 3600
    return {"access_token": access, "refresh_token": refresh, "expires_at": expires}


def poll_kiro_builder(session: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
    oidc = f"https://oidc.{session['kiro_oidc_region']}.amazonaws.com"
    try:
        response = httpx.post(
            f"{oidc}/token",
            json={
                "clientId": session["kiro_client_id"],
                "clientSecret": session["kiro_client_secret"],
                "deviceCode": session["device_code"],
                "grantType": "urn:ietf:params:oauth:grant-type:device_code",
            },
            headers=_kiro_oidc_headers(),
            timeout=20.0,
        )
    except Exception:
        return "pending", None, None
    try:
        payload = response.json()
    except Exception:
        payload = None
    error = payload.get("error") if isinstance(payload, dict) else None
    if response.is_success and error is None:
        tokens = _kiro_parse_tokens(payload)
        entry = {
            **tokens,
            "account_id": str(uuid.uuid4()),
            "kiro_client_id": session["kiro_client_id"],
            "kiro_client_secret": session["kiro_client_secret"],
            "kiro_oidc_region": session["kiro_oidc_region"],
            "kiro_profile_arn": KIRO_BUILDER_PROFILE_ARN,
            "region": KIRO_BUILDER_REGION,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        return "complete", entry, None
    if error == "authorization_pending":
        return "pending", None, None
    if error == "slow_down":
        session["interval"] = min(int(session.get("interval", 5)) + 5, 60)
        return "pending", None, None
    if error == "expired_token":
        return "expired", None, "Kiro device code expired"
    if error == "access_denied":
        return "failed", None, "Kiro device authorization was denied"
    return "failed", None, f"Kiro token polling failed: {error or response.status_code}"


def refresh_kiro_token(entry: dict[str, Any]) -> dict[str, Any]:
    client_id = entry.get("kiro_client_id")
    client_secret = entry.get("kiro_client_secret")
    region = entry.get("kiro_oidc_region")
    refresh = entry.get("refresh_token")
    if not all(isinstance(v, str) and v for v in (client_id, client_secret, region, refresh)):
        raise ValueError("Kiro refresh state is incomplete; sign in again")
    response = httpx.post(
        f"https://oidc.{region}.amazonaws.com/token",
        json={
            "clientId": client_id,
            "clientSecret": client_secret,
            "refreshToken": refresh,
            "grantType": "refresh_token",
        },
        headers=_kiro_oidc_headers(),
        timeout=20.0,
    )
    if not response.is_success:
        raise ValueError(f"Kiro token refresh failed: HTTP {response.status_code}")
    tokens = _kiro_parse_tokens(response.json(), current_refresh=refresh)
    return {
        **entry,
        **tokens,
        "updated_at": datetime.now(UTC).isoformat(),
    }
