# SPDX-License-Identifier: AGPL-3.0-or-later
"""Provider-specific OAuth flows adapted from Oh My Pi's latest auth rules.

Kept separate from passive credential inspection and the private store writer so
provider protocol details stay local to one module. No function here logs or
returns an authorization code, device code, verifier, refresh token or access
token in a status document.
"""

from __future__ import annotations

import base64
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
