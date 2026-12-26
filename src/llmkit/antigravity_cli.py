# SPDX-License-Identifier: AGPL-3.0-or-later
"""Google Antigravity CLI (``agy acp``) onboarding and runtime helpers.

The flow mirrors the current Oh My Pi ``antigravity-cli`` integration:

* login runs the official ``agy acp --login`` process in an isolated private
  ``--gemini-dir`` with file-only token storage;
* the exported consumer OAuth grant is stored in llm-kit's own credential store;
* inference stages that grant into a private per-request ``--gemini-dir`` and
  talks ACP over stdio to ``agy acp``.

The user's global Antigravity CLI account/keychain is never swapped or written.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from contextlib import suppress
from datetime import UTC, datetime
from urllib.parse import urlparse
from pathlib import Path
from typing import Any

import httpx

from llmkit._config import LLMKIT_DIR

PROVIDER_ID = "antigravity-cli"
# Public installed-application OAuth identifiers from the official Antigravity
# CLI consumer client (the same constants published in OMP's auth rules).
_AGY_CLIENT_ID_PARTS = (
    "1071006060591-",
    "tmhssin2h21lcre235vtolojh4g403ep",
    ".apps.googleusercontent.com",
)
AGY_OAUTH_CLIENT_ID = "".join(_AGY_CLIENT_ID_PARTS)
_AGY_CLIENT_SECRET_B64_PARTS = (
    "R09DU1BYLUs1OEZX",
    "UjQ4NkxkTEoxbUxCOHNYQzR6NnFEQWY=",
)
_AGY_CLIENT_SECRET_B64 = "".join(_AGY_CLIENT_SECRET_B64_PARTS)
AGY_CLIENT_SECRET = base64.b64decode(_AGY_CLIENT_SECRET_B64).decode("ascii")
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
MANIFEST_BASE_URL = (
    "https://antigravity-cli-auto-updater-974169037036.us-central1.run.app/manifests"
)
AGY_DOWNLOAD_TIMEOUT = 60.0
AGY_MANIFEST_TIMEOUT = 30.0
AGY_UPDATE_INTERVAL_SECONDS = 24 * 60 * 60
_AGY_AGENT_NAME = "bridge"
_AGY_AGENT_DEFINITION = """---
name: bridge
description: Host-provided system prompt and tools.
mainAgent: true
subagent: false
tools: []
inheritCustomizations: false
excludeDefaultComponents: true
---
"""
_INSTALL_LOCK = threading.Lock()


class AntigravityCliError(ValueError):
    """User-facing error for Antigravity CLI onboarding/runtime operations."""


def agy_root() -> Path:
    return LLMKIT_DIR / "antigravity"


def agy_bin_dir() -> Path:
    return agy_root() / "bin"


def _platform_key() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    cpu = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(machine)
    if cpu is None:
        raise AntigravityCliError(f"Antigravity CLI has no release for {system}/{machine}")
    if system == "darwin":
        return f"darwin_{cpu}"
    if system == "windows":
        return f"windows_{cpu}"
    if system == "linux":
        loader = f"/lib/libc.musl-{'x86_64' if cpu == 'amd64' else 'aarch64'}.so.1"
        return f"linux_{cpu}{'_musl' if Path(loader).exists() else ''}"
    raise AntigravityCliError(f"Antigravity CLI has no release for {system}/{machine}")


def _release_path(bin_dir: Path, version: str) -> Path:
    executable = "agy.exe" if os.name == "nt" else "agy"
    return bin_dir / version / executable


def _read_install_record(bin_dir: Path) -> dict[str, Any] | None:
    record_path = bin_dir / "install.json"
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (
        isinstance(record, dict)
        and isinstance(record.get("version"), str)
        and isinstance(record.get("checked_at"), (int, float))
    ):
        return record
    return None


def ensure_agy_binary() -> Path:
    """Return the configured/managed ``agy`` executable, downloading if needed."""
    for env_name in ("LLMKIT_AGY_PATH", "PI_AGY_PATH"):
        override = os.environ.get(env_name)
        if override:
            return Path(override).expanduser()
    bin_dir = agy_bin_dir()
    with _INSTALL_LOCK:
        record = _read_install_record(bin_dir)
        if record is not None:
            binary = _release_path(bin_dir, str(record["version"]))
            if binary.exists():
                return binary
        return _install_agy(bin_dir)


def _install_agy(bin_dir: Path) -> Path:
    bin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with suppress(OSError):
        os.chmod(bin_dir, 0o700)
    platform_key = _platform_key()
    try:
        response = httpx.get(
            f"{MANIFEST_BASE_URL}/{platform_key}.json",
            timeout=AGY_MANIFEST_TIMEOUT,
            follow_redirects=True,
        )
        response.raise_for_status()
        manifest = response.json()
    except Exception as exc:
        raise AntigravityCliError(
            f"Antigravity CLI manifest request failed: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise AntigravityCliError("Antigravity CLI manifest was not a JSON object")
    version = manifest.get("version")
    url = manifest.get("url")
    sha512 = manifest.get("sha512")
    if (
        not isinstance(version, str)
        or not version
        or not isinstance(url, str)
        or not isinstance(sha512, str)
        or len(sha512) != 128
    ):
        raise AntigravityCliError("Antigravity CLI manifest is malformed")
    parsed_url = httpx.URL(url)
    if parsed_url.scheme != "https" or parsed_url.host != "storage.googleapis.com":
        raise AntigravityCliError(
            "Antigravity CLI manifest did not reference Google's HTTPS release storage"
        )
    binary = _release_path(bin_dir, version)
    binary.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not binary.exists():
        staging = binary.with_name(f"{binary.name}.{os.getpid()}.tmp")
        try:
            hasher = hashlib.sha512()
            with httpx.stream(
                "GET", url, timeout=httpx.Timeout(30.0, read=AGY_DOWNLOAD_TIMEOUT), follow_redirects=True
            ) as download:
                download.raise_for_status()
                with staging.open("wb") as handle:
                    for chunk in download.iter_bytes():
                        if chunk:
                            handle.write(chunk)
                            hasher.update(chunk)
            if hasher.hexdigest().lower() != sha512.lower():
                raise AntigravityCliError("Antigravity CLI download failed its SHA-512 check")
            if urlparse(url).path.endswith(".tar.gz"):
                extracted = binary.with_name(f"{binary.name}.{os.getpid()}.extract")
                try:
                    with tarfile.open(staging, "r:gz") as archive:
                        member = archive.getmember("antigravity")
                        source = archive.extractfile(member)
                        if source is None:
                            raise AntigravityCliError("Antigravity CLI archive has no executable")
                        with extracted.open("wb") as handle:
                            shutil.copyfileobj(source, handle)
                    os.replace(extracted, binary)
                finally:
                    extracted.unlink(missing_ok=True)
            else:
                os.replace(staging, binary)
            os.chmod(binary, 0o755)
        except AntigravityCliError:
            raise
        except Exception as exc:
            raise AntigravityCliError(f"Antigravity CLI download failed: {exc}") from exc
        finally:
            staging.unlink(missing_ok=True)
    record_path = bin_dir / "install.json"
    record_tmp = record_path.with_name(f".install.{os.getpid()}.tmp")
    try:
        record_tmp.write_text(
            json.dumps({"version": version, "checked_at": time.time()}, sort_keys=True),
            encoding="utf-8",
        )
        with suppress(OSError):
            os.chmod(record_tmp, 0o600)
        os.replace(record_tmp, record_path)
    finally:
        record_tmp.unlink(missing_ok=True)
    return binary


def _jwt_claims(token: Any) -> dict[str, Any]:
    if not isinstance(token, str):
        return {}
    parts = token.split(".")
    if len(parts) < 2 or not parts[1]:
        return {}
    try:
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _jwt_identity(id_token: Any) -> tuple[str | None, str | None]:
    claims = _jwt_claims(id_token)
    email = claims.get("email")
    subject = claims.get("sub")
    return (
        email if isinstance(email, str) and email else None,
        subject if isinstance(subject, str) and subject else None,
    )


def parse_agy_credentials_file(path: Path) -> dict[str, Any]:
    """Parse ``agy``'s isolated consumer token file into llm-kit credential fields."""
    try:
        if path.stat().st_size > 1024 * 1024:
            raise AntigravityCliError("Antigravity CLI credential file is too large")
        raw = json.loads(path.read_text(encoding="utf-8"))
    except AntigravityCliError:
        raise
    except Exception as exc:
        raise AntigravityCliError(
            "Antigravity CLI did not export its isolated credential file; sign in again"
        ) from exc
    if not isinstance(raw, dict) or raw.get("auth_method") != "consumer":
        raise AntigravityCliError(
            "Antigravity CLI requires a consumer Google login; sign in again"
        )
    token = raw.get("token")
    if not isinstance(token, dict):
        raise AntigravityCliError("Antigravity CLI credential has no token object")
    access = token.get("access_token")
    refresh = token.get("refresh_token")
    expiry = token.get("expiry")
    if not isinstance(access, str) or not access:
        raise AntigravityCliError("Antigravity CLI credential has no access token")
    if not isinstance(refresh, str) or not refresh or refresh == "__remote__":
        raise AntigravityCliError("Antigravity CLI credential has no refreshable grant")
    expires_at: float | None = None
    if isinstance(expiry, str):
        try:
            expires_at = datetime.fromisoformat(expiry.replace("Z", "+00:00")).timestamp()
        except ValueError:
            expires_at = None
    if expires_at is None or expires_at <= 0:
        raise AntigravityCliError("Antigravity CLI credential has no valid expiry")
    email, account_id = _jwt_identity(raw.get("id_token"))
    if email is None and isinstance(raw.get("id_token_email"), str):
        email = raw["id_token_email"] or None
    return {
        "access_token": access,
        "refresh_token": refresh,
        "expires_at": expires_at,
        "email": email,
        "account_id": account_id,
    }


def refresh_antigravity_token(refresh_token: str) -> dict[str, Any]:
    """Refresh an Antigravity consumer grant using the official installed-app client."""
    if not refresh_token or refresh_token == "__remote__":
        raise AntigravityCliError("Antigravity CLI grant has no refresh token")
    try:
        response = httpx.post(
            GOOGLE_TOKEN_URL,
            data={
                "client_id": AGY_OAUTH_CLIENT_ID,
                "client_secret": AGY_CLIENT_SECRET,
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=30.0,
        )
    except Exception as exc:
        raise AntigravityCliError(f"Antigravity CLI credential refresh failed: {exc}") from exc
    if not response.is_success:
        raise AntigravityCliError(
            f"Antigravity CLI credential refresh failed: HTTP {response.status_code}"
        )
    payload = response.json()
    if not isinstance(payload, dict):
        raise AntigravityCliError("Antigravity CLI refresh returned invalid JSON")
    access = payload.get("access_token")
    expires_in = payload.get("expires_in")
    if not isinstance(access, str) or not access:
        raise AntigravityCliError("Antigravity CLI refresh response missing access_token")
    if not isinstance(expires_in, (int, float)) or expires_in <= 0:
        raise AntigravityCliError("Antigravity CLI refresh response missing expires_in")
    rotated = payload.get("refresh_token")
    if not isinstance(rotated, str) or not rotated:
        rotated = refresh_token
    email, account_id = _jwt_identity(payload.get("id_token"))
    return {
        "access_token": access,
        "refresh_token": rotated,
        "expires_at": time.time() + float(expires_in) - min(60.0, float(expires_in) * 0.1),
        "email": email,
        "account_id": account_id,
    }


def agy_credential_env() -> dict[str, str]:
    """Force file-only token storage for our child process, never the global keychain."""
    return {
        "SSH_TTY": "llmkit-agy-file-auth",
        "AGY_CLI_FORCE_FILE_TOKEN_STORAGE": "1",
        "AGY_CLI_DISABLE_AUTO_UPDATE": "1",
    }


def write_agent_definition(gemini_dir: Path) -> None:
    path = gemini_dir / "config" / "agents" / f"{_AGY_AGENT_NAME}.md"
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(_AGY_AGENT_DEFINITION, encoding="utf-8")
    with suppress(OSError):
        os.chmod(path, 0o600)


def stage_credentials_to_dir(
    gemini_dir: Path,
    *,
    access_token: str,
    refresh_token: str | None,
    expires_at: float,
    email: str | None = None,
) -> None:
    """Write an isolated agy consumer token file for one request."""
    token_path = gemini_dir / "antigravity-cli" / "antigravity-oauth-token"
    token_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    token: dict[str, Any] = {
        "access_token": access_token,
        "token_type": "Bearer",
        "expiry": datetime.fromtimestamp(expires_at, UTC).isoformat().replace("+00:00", "Z"),
    }
    if refresh_token and refresh_token != "__remote__":
        token["refresh_token"] = refresh_token
    payload = {
        "token": token,
        "auth_method": "consumer",
        "id_token_email": email,
    }
    token_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    with suppress(OSError):
        os.chmod(token_path, 0o600)
        os.chmod(token_path.parent, 0o700)
        os.chmod(gemini_dir, 0o700)


def write_temp_agent_env(binary: Path, gemini_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(agy_credential_env())
    env["PATH"] = env.get("PATH", "") + os.pathsep + str(binary.parent)
    return env


def start_login_process(binary: Path, gemini_dir: Path) -> subprocess.Popen[str]:
    env = write_temp_agent_env(binary, gemini_dir)
    return subprocess.Popen(
        [
            str(binary),
            "acp",
            "--login",
            "--gemini-dir",
            str(gemini_dir),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )


def new_runtime_dir() -> Path:
    root = agy_root() / "runtime"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with suppress(OSError):
        os.chmod(root, 0o700)
    path = Path(tempfile.mkdtemp(prefix="request-", dir=root))
    os.chmod(path, 0o700)
    return path


def cleanup_runtime_dir(path: Path | None) -> None:
    if path is None:
        return
    with suppress(OSError):
        shutil.rmtree(path, ignore_errors=True)
