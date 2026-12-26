# SPDX-License-Identifier: AGPL-3.0-or-later
"""SuperGrok OAuth credential loading for the xAI Responses transport."""

from __future__ import annotations

import fcntl
import json
import os
import pwd
import sqlite3
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

XAI_AUTH_SETTING_ID = "xai_oauth_access_token"
DEFAULT_XAI_AUTH_PATH = Path(pwd.getpwuid(os.geteuid()).pw_dir) / ".omp" / "agent" / "agent.db"
XAI_OAUTH_DISCOVERY_URL = "https://auth.x.ai/.well-known/openid-configuration"
XAI_OAUTH_CLIENT_ID = "b1a00492-073a-47ea-816f-4c329264a828"
_ACCESS_TOKEN_CLIENT_SKEW_MS = 5 * 60 * 1000
_REFRESH_LEASE_TTL_MS = 45_000
_REFRESH_LEASE_WAIT_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class XAIAuthStatus:
    token: str | None
    error: str | None
    path: Path
    expires_at: datetime | None = None


def load_xai_access_token(
    *,
    path: Path | None = None,
    now: datetime | None = None,
    refresh_expired: bool = True,
) -> XAIAuthStatus:
    """Load the enabled xAI OAuth credential, refreshing it when expired.

    The production path is Oh My Pi's SQLite credential store. LLM-kit uses the
    store's durable per-credential refresh lease and compare-and-swap update, so
    both processes coordinate refresh-token rotation against one real row.
    JSON remains supported for explicit standalone/test paths; those writes are
    guarded by an adjacent flock and atomic replacement.
    """
    auth_path = path or _default_xai_auth_path()
    if _is_sqlite_credential_store(auth_path):
        return _load_xai_access_token_sqlite(
            auth_path,
            now=now,
            refresh_expired=refresh_expired,
        )
    try:
        with _json_credential_lock(auth_path):
            rows = _read_json_credential_rows(auth_path)
            row = _select_oauth_row(rows)
            return _status_from_credential(
                auth_path,
                row,
                now=now,
                refresh_expired=refresh_expired,
                refresh=lambda refresh_token: _refresh_xai_tokens_json(
                    auth_path,
                    row,
                    refresh_token,
                ),
            )
    except Exception as exc:
        return XAIAuthStatus(None, str(exc), auth_path)


def inspect_xai_access_token(
    *,
    path: Path | None = None,
    now: datetime | None = None,
) -> XAIAuthStatus:
    """Inspect the xAI OAuth credential without refreshing, locking, or writing.

    Passive inspection is intentionally read-only: it opens an OAuth SQLite store
    with ``mode=ro`` and reads a standalone JSON file without creating a lock
    file. It never mutates Oh My Pi's or any other application's credential store.
    """
    auth_path = path or _default_xai_auth_path()
    try:
        if _is_sqlite_credential_store(auth_path):
            rows = _read_sqlite_credential_rows(auth_path, readonly=True)
        else:
            rows = _read_json_credential_rows(auth_path)
        row = _select_oauth_row(rows)
        credential = _parse_credential_data(row)
    except Exception as exc:
        return XAIAuthStatus(None, str(exc), auth_path)
    token = credential.get("access")
    if not isinstance(token, str) or not token:
        return XAIAuthStatus(
            None,
            f"xAI OAuth credential at {auth_path} has no access token.",
            auth_path,
        )
    expires_at = _milliseconds_datetime(credential.get("expires"))
    current = now or datetime.now(UTC)
    if expires_at is not None and current >= expires_at:
        return XAIAuthStatus(
            None,
            f"xAI OAuth access token in {auth_path} expired at {expires_at.isoformat()}.",
            auth_path,
            expires_at,
        )
    return XAIAuthStatus(token, None, auth_path, expires_at)


def xai_login_instruction(status: XAIAuthStatus | None = None) -> str:
    """Return a safe operator-facing remediation without credential values."""
    reason = (
        status.error if status is not None and status.error else "xAI OAuth token is unavailable."
    )
    return f"{reason} Refresh the xAI Grok OAuth credential at {_default_xai_auth_path()}."


def _default_xai_auth_path() -> Path:
    configured = os.environ.get("XAI_OAUTH_CREDENTIAL_PATH")
    return Path(configured).expanduser() if configured else DEFAULT_XAI_AUTH_PATH


def _is_sqlite_credential_store(path: Path) -> bool:
    if path.suffix in {".db", ".sqlite", ".sqlite3"}:
        return True
    try:
        with path.open("rb") as handle:
            return handle.read(16) == b"SQLite format 3\x00"
    except OSError:
        return False


def _load_xai_access_token_sqlite(
    path: Path,
    *,
    now: datetime | None,
    refresh_expired: bool,
) -> XAIAuthStatus:
    try:
        row = _select_oauth_row(_read_sqlite_credential_rows(path))
        credential = _parse_credential_data(row)
    except Exception as exc:
        return XAIAuthStatus(None, str(exc), path)

    token = credential.get("access")
    if not isinstance(token, str) or not token:
        return XAIAuthStatus(None, f"xAI OAuth credential at {path} has no access token.", path)
    expires_at = _milliseconds_datetime(credential.get("expires"))
    current = now or datetime.now(UTC)
    if expires_at is not None and current >= expires_at:
        refresh_token = credential.get("refresh")
        if refresh_expired and isinstance(refresh_token, str) and refresh_token:
            return _refresh_xai_tokens_sqlite(path, row)
        return XAIAuthStatus(
            None,
            f"xAI OAuth access token in {path} expired at {expires_at.isoformat()}.",
            path,
            expires_at,
        )
    return XAIAuthStatus(token, None, path, expires_at)


def _status_from_credential(
    path: Path,
    row: dict[str, Any],
    *,
    now: datetime | None,
    refresh_expired: bool,
    refresh: Any,
) -> XAIAuthStatus:
    credential = _parse_credential_data(row)
    token = credential.get("access")
    if not isinstance(token, str) or not token:
        return XAIAuthStatus(None, f"xAI OAuth credential at {path} has no access token.", path)
    expires_at = _milliseconds_datetime(credential.get("expires"))
    current = now or datetime.now(UTC)
    if expires_at is not None and current >= expires_at:
        refresh_token = credential.get("refresh")
        if refresh_expired and isinstance(refresh_token, str) and refresh_token:
            return refresh(refresh_token)
        return XAIAuthStatus(
            None,
            f"xAI OAuth access token in {path} expired at {expires_at.isoformat()}.",
            path,
            expires_at,
        )
    return XAIAuthStatus(token, None, path, expires_at)


def _read_sqlite_credential_rows(
    path: Path, *, readonly: bool = False
) -> list[dict[str, Any]]:
    if not path.exists():
        raise ValueError(f"xAI OAuth credential store is missing at {path}.")
    try:
        if readonly:
            connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
        else:
            connection = sqlite3.connect(path, timeout=5.0)
        with connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """SELECT id, provider, credential_type, data, disabled_cause,
                          created_at, updated_at
                   FROM auth_credentials
                   WHERE provider = 'xai-oauth'"""
            ).fetchall()
    except sqlite3.Error as exc:
        raise ValueError(f"xAI OAuth credential store at {path} could not be read: {exc}.") from exc
    return [dict(row) for row in rows]


def _read_json_credential_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise ValueError(f"xAI OAuth credential file is missing at {path}.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(
            f"xAI OAuth credential file at {path} could not be parsed: {exc}."
        ) from exc
    if not isinstance(payload, list):
        raise ValueError(f"xAI OAuth credential file at {path} must contain a JSON array.")
    return [dict(row) for row in payload if isinstance(row, dict)]


def _select_oauth_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    for row in rows:
        if (
            row.get("provider") == "xai-oauth"
            and row.get("credential_type") == "oauth"
            and row.get("disabled_cause") is None
        ):
            return row
    raise ValueError("No enabled xai-oauth OAuth credential was found.")


def _parse_credential_data(row: dict[str, Any]) -> dict[str, Any]:
    raw = row.get("data")
    if isinstance(raw, dict):
        return dict(raw)
    if not isinstance(raw, str):
        raise ValueError("The xAI OAuth credential data field is missing.")
    try:
        payload = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"The xAI OAuth credential data field is invalid JSON: {exc}.") from exc
    if not isinstance(payload, dict):
        raise ValueError("The xAI OAuth credential data field must contain a JSON object.")
    return dict(payload)


def _refresh_xai_tokens_sqlite(path: Path, selected_row: dict[str, Any]) -> XAIAuthStatus:
    credential_id = selected_row.get("id")
    if not isinstance(credential_id, int):
        return XAIAuthStatus(None, "xAI OAuth credential row has no integer id.", path)
    owner = f"llmkit:{os.getpid()}:{uuid.uuid4()}"
    try:
        _acquire_sqlite_refresh_lease(path, credential_id, owner)
        current_row = _select_oauth_row(_read_sqlite_credential_rows(path))
        current = _parse_credential_data(current_row)
        expires_at = _milliseconds_datetime(current.get("expires"))
        if expires_at is None or datetime.now(UTC) < expires_at:
            access = current.get("access")
            if isinstance(access, str) and access:
                return XAIAuthStatus(access, None, path, expires_at)
        refresh_token = current.get("refresh")
        if not isinstance(refresh_token, str) or not refresh_token:
            raise ValueError("current credential has no refresh token")
        access, rotated_refresh, expires_ms = _request_xai_token_refresh(refresh_token)
        refreshed = dict(current)
        refreshed.update({"access": access, "refresh": rotated_refresh, "expires": expires_ms})
        serialized_before = current_row.get("data")
        serialized_after = json.dumps(refreshed, separators=(",", ":"), ensure_ascii=False)
        with sqlite3.connect(path, timeout=5.0) as connection:
            result = connection.execute(
                """UPDATE auth_credentials
                   SET data = ?, updated_at = CAST(strftime('%s','now') AS INTEGER)
                   WHERE id = ? AND data = ? AND disabled_cause IS NULL
                     AND EXISTS (
                         SELECT 1 FROM auth_credential_refresh_leases
                         WHERE credential_id = ? AND owner = ? AND expires_at_ms > ?
                     )""",
                (
                    serialized_after,
                    credential_id,
                    serialized_before,
                    credential_id,
                    owner,
                    int(time.time() * 1000),
                ),
            )
            if result.rowcount != 1:
                raise ValueError(
                    "credential changed or refresh ownership was lost before persistence"
                )
        return XAIAuthStatus(access, None, path, _milliseconds_datetime(expires_ms))
    except Exception as exc:
        return XAIAuthStatus(None, f"xAI OAuth access token refresh failed: {exc}.", path)
    finally:
        _release_sqlite_refresh_lease(path, credential_id, owner)


def _acquire_sqlite_refresh_lease(path: Path, credential_id: int, owner: str) -> None:
    deadline = time.monotonic() + _REFRESH_LEASE_WAIT_SECONDS
    while True:
        now_ms = int(time.time() * 1000)
        with sqlite3.connect(path, timeout=5.0) as connection:
            result = connection.execute(
                """INSERT INTO auth_credential_refresh_leases
                       (credential_id, owner, expires_at_ms, updated_at)
                   VALUES (?, ?, ?, CAST(strftime('%s','now') AS INTEGER))
                   ON CONFLICT(credential_id) DO UPDATE SET
                       owner = excluded.owner,
                       expires_at_ms = excluded.expires_at_ms,
                       updated_at = excluded.updated_at
                   WHERE auth_credential_refresh_leases.expires_at_ms <= ?""",
                (credential_id, owner, now_ms + _REFRESH_LEASE_TTL_MS, now_ms),
            )
            if result.rowcount == 1:
                return
            row = connection.execute(
                "SELECT expires_at_ms FROM auth_credential_refresh_leases WHERE credential_id = ?",
                (credential_id,),
            ).fetchone()
        if time.monotonic() >= deadline:
            raise TimeoutError("timed out waiting for shared OAuth refresh ownership")
        lease_expires_ms = int(row[0]) if row and isinstance(row[0], int) else now_ms + 50
        time.sleep(min(max((lease_expires_ms - now_ms) / 1000, 0.05), 0.25))


def _release_sqlite_refresh_lease(path: Path, credential_id: int, owner: str) -> None:
    try:
        with sqlite3.connect(path, timeout=5.0) as connection:
            connection.execute(
                "DELETE FROM auth_credential_refresh_leases WHERE credential_id = ? AND owner = ?",
                (credential_id, owner),
            )
    except sqlite3.Error:
        pass


def _refresh_xai_tokens_json(
    path: Path,
    selected_row: dict[str, Any],
    refresh_token: str,
) -> XAIAuthStatus:
    try:
        access, rotated_refresh, expires_ms = _request_xai_token_refresh(refresh_token)
        _persist_refreshed_json_credential(
            path,
            selected_row,
            access=access,
            refresh=rotated_refresh,
            expires_ms=expires_ms,
        )
        return XAIAuthStatus(access, None, path, _milliseconds_datetime(expires_ms))
    except Exception as exc:
        return XAIAuthStatus(None, f"xAI OAuth access token refresh failed: {exc}.", path)


def _request_xai_token_refresh(refresh_token: str) -> tuple[str, str, int]:
    discovery_response = httpx.get(XAI_OAUTH_DISCOVERY_URL, timeout=15.0)
    discovery_response.raise_for_status()
    discovery = discovery_response.json()
    token_url = _validated_xai_url(discovery.get("token_endpoint"), "token_endpoint")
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
    rotated_refresh = payload.get("refresh_token") if isinstance(payload, dict) else None
    expires_in = payload.get("expires_in") if isinstance(payload, dict) else None
    if not isinstance(access, str) or not access:
        raise ValueError("refresh response did not include access_token")
    if not isinstance(expires_in, (int, float)):
        raise ValueError("refresh response did not include numeric expires_in")
    if not isinstance(rotated_refresh, str) or not rotated_refresh:
        rotated_refresh = refresh_token
    expires_ms = int(
        datetime.now(UTC).timestamp() * 1000
        + float(expires_in) * 1000
        - _ACCESS_TOKEN_CLIENT_SKEW_MS
    )
    return access, rotated_refresh, expires_ms


def _persist_refreshed_json_credential(
    path: Path,
    selected_row: dict[str, Any],
    *,
    access: str,
    refresh: str,
    expires_ms: int,
) -> None:
    rows = _read_json_credential_rows(path)
    selected_id = selected_row.get("id")
    target: dict[str, Any] | None = None
    for row in rows:
        if selected_id is not None and row.get("id") == selected_id:
            target = row
            break
    if target is None:
        target = _select_oauth_row(rows)
    data = _parse_credential_data(target)
    data.update({"access": access, "refresh": refresh, "expires": expires_ms})
    target["data"] = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    target["updated_at"] = int(datetime.now(UTC).timestamp() * 1000)
    _atomic_private_json_write(path, rows)


@contextmanager
def _json_credential_lock(path: Path) -> Iterator[None]:
    lock_path = path.with_name(f".{path.name}.lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _atomic_private_json_write(path: Path, payload: Any) -> None:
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


def _validated_xai_url(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"xAI OAuth discovery response has no {field}")
    parsed = urlparse(value)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (host == "x.ai" or host.endswith(".x.ai")):
        raise ValueError(f"xAI OAuth {field} must use HTTPS on x.ai")
    return value


def _milliseconds_datetime(value: Any) -> datetime | None:
    if not isinstance(value, (int, float)):
        return None
    return datetime.fromtimestamp(float(value) / 1000, UTC)
