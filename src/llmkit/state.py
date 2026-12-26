# SPDX-License-Identifier: AGPL-3.0-or-later
"""Persistent state for LLMKit health, budgets, and usage."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections import deque
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from llmkit.registry import get_endpoint
from llmkit.types import BudgetPolicy, HealthState, UsageRecord
from llmkit._config import LLMKIT_DIR

_LOG = logging.getLogger(__name__)

STATE_DIR = LLMKIT_DIR
USAGE_LOG_PATH = STATE_DIR / "usage.jsonl"
HEALTH_PATH = STATE_DIR / "health.json"
BUDGETS_PATH = STATE_DIR / "budgets.json"
# Optional per-endpoint / per-credential quota configuration (subscription
# anchors, display spans, plan limits, declared rate limits). Everything is
# optional: with no file the system behaves exactly as before (usage is still
# computed from the journal; only declared limits/display are absent).
QUOTAS_PATH = STATE_DIR / "quotas.json"
# Bounded rolling log of observed provider 429s (passively learned rate limits).
RATE_LIMITS_PATH = STATE_DIR / "rate_limits.jsonl"

# Quota window vocabulary. hour/5h/day are ROLLING windows measured back from
# now; week/month are calendar windows unless a subscription_start anchor is
# configured, in which case they anchor to that date.
QUOTA_ROLLING_SPANS: dict[str, int] = {
    "hour": 3600,
    "5h": 5 * 3600,
    "day": 24 * 3600,
}
QUOTA_ANCHORED_SPANS: tuple[str, ...] = ("week", "month")
#: Display/compute order for the five quota windows.
QUOTA_SPANS: tuple[str, ...] = ("hour", "5h", "day", "week", "month")

# A usage event or 429 observation with no resolved responding credential
# (legacy records, or endpoints with no keyed secret) attributes to this bucket.
DEFAULT_CREDENTIAL_ID = "unknown"

# In-memory retention for observed 429s: last N per (endpoint, credential).
RATE_LIMIT_MEM_CAP = 100
# The on-disk 429 log is compacted to its last N lines when it grows past 2x.
RATE_LIMIT_FILE_CAP = 2000

# Two-phase crash-safe usage journal phases. A record carrying neither phase is
# a legacy already-finalized usage record and is treated as spend as-is.
PHASE_PREFLIGHT = "preflight"
PHASE_FINALIZE = "finalize"

# Multi-client usage attribution. A record with no declared client (legacy
# records, or requests that carry no caller identity) attributes to this bucket.
DEFAULT_CLIENT_ID = "unknown"
_CLIENT_ID_RE = re.compile(r"[^a-z0-9_-]+")

# In-memory aggregate retention. Budget enforcement only reads the current
# day/month buckets, but the aggregate accreted one entry per historical
# day/month/(endpoint|client) forever — an unbounded leak over a long-lived
# process. On day rollover, day buckets older than this many days and month
# buckets older than two calendar months are evicted. The window stays well
# clear of the current-day and current-month reads, so eviction never affects an
# enforced budget.
AGGREGATE_DAY_RETENTION = 62


def normalize_client_id(value: object) -> str:
    """Normalize a declared client id to a safe ``[a-z0-9_-]{1,64}`` token.

    Returns an empty string when ``value`` yields no usable token so callers can
    distinguish "no client declared" (fall through / default) from a real id.
    """
    if not isinstance(value, str):
        return ""
    token = _CLIENT_ID_RE.sub("-", value.strip().lower()).strip("-_")
    return token[:64]


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _endpoint_env_prefix(endpoint_id: str) -> str:
    normalized = "".join(ch if ch.isalnum() else "_" for ch in endpoint_id).upper()
    return f"LLMKIT_ROUTE_{normalized}"


class StateStore:
    """Small file-backed state store for the LLMKit API."""

    def __init__(self, root: Path = STATE_DIR) -> None:
        self.root = root
        self.usage_log_path = root / USAGE_LOG_PATH.name
        self.health_path = root / HEALTH_PATH.name
        self.budgets_path = root / BUDGETS_PATH.name
        self.quotas_path = root / QUOTAS_PATH.name
        self.rate_limits_path = root / RATE_LIMITS_PATH.name
        self._health_lock = threading.Lock()
        self._usage_lock = threading.Lock()
        # Optional quota config, reloaded lazily when quotas.json's mtime changes.
        # ``_quota_config_mtime`` uses a sentinel so an absent file is a real
        # cached state (empty config) rather than "never loaded".
        self._quota_config_lock = threading.Lock()
        self._quota_config: dict[str, Any] | None = None
        self._quota_config_mtime: float | None = None
        # Observed-429 state: bounded per-(endpoint, credential) in-memory ring
        # plus a compacted append-only log; loaded lazily from disk on first use.
        self._rate_limit_lock = threading.Lock()
        self._rate_limit_obs: dict[tuple[str, str], deque[dict[str, Any]]] | None = None
        self._rate_limit_file_lines = 0
        # In-memory running aggregate of per-endpoint day/month cost totals,
        # lazily built from one full usage read on first access and kept in
        # sync by append_usage. Budget enforcement reads this instead of
        # re-parsing the append-only usage log on every completion.
        self._usage_aggregate: dict[str, float] | None = None
        # Two-phase journal bookkeeping: call_id -> the preflight estimate and
        # the day/month aggregate keys it was folded into. An orphaned preflight
        # (crash before finalize) keeps counting at its estimate; a matching
        # finalize subtracts the estimate and adds actuals. Built together with
        # the aggregate on the same lazy scan and guarded by the same lock.
        self._pending_estimates: dict[str, dict[str, Any]] | None = None
        # Newest ``YYYY-MM-DD`` folded into the aggregate. A write for a strictly
        # newer day triggers one eviction pass of stale day/month buckets so the
        # aggregate stays bounded for a long-lived process.
        self._aggregate_newest_day: str | None = None

    def ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def _atomic_write_text(self, path: Path, text: str) -> None:
        """Write ``text`` to ``path`` atomically via a same-dir temp + replace."""
        self.ensure_dirs()
        tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp_path.write_text(text)
        os.replace(tmp_path, path)

    def read_health(self) -> dict[str, HealthState]:
        self.ensure_dirs()
        if not self.health_path.exists():
            return {}
        try:
            raw = json.loads(self.health_path.read_text())
        except json.JSONDecodeError:
            return {}
        states: dict[str, HealthState] = {}
        if not isinstance(raw, dict):
            return states
        for endpoint_id, value in raw.items():
            if not isinstance(endpoint_id, str) or not isinstance(value, dict):
                continue
            status = value.get("status")
            message = value.get("message")
            if not isinstance(status, str) or not isinstance(message, str):
                continue
            checked_at = value.get("checked_at")
            latency_ms = value.get("latency_ms")
            details = value.get("details")
            states[endpoint_id] = HealthState(
                status=status,
                message=message,
                checked_at=checked_at if isinstance(checked_at, str) else None,
                latency_ms=latency_ms if isinstance(latency_ms, int) else None,
                details=details if isinstance(details, dict) else {},
            )
        return states

    def write_health(self, states: dict[str, HealthState]) -> None:
        payload = {endpoint_id: state.to_dict() for endpoint_id, state in states.items()}
        self._atomic_write_text(self.health_path, json.dumps(payload, indent=2, sort_keys=True))

    def set_health(self, endpoint_id: str, state: HealthState) -> None:
        # Guard the read-modify-write cycle so concurrent updates are not lost
        # and readers never observe a torn/partial health file (atomic replace).
        with self._health_lock:
            states = self.read_health()
            states[endpoint_id] = state
            self.write_health(states)

    def _read_usage_raw(self) -> list[dict[str, Any]]:
        """Return the raw journal records (including phase/call_id) in file order."""
        self.ensure_dirs()
        if not self.usage_log_path.exists():
            return []
        raw: list[dict[str, Any]] = []
        for line in self.usage_log_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                raw.append(payload)
        return raw

    @staticmethod
    def _parse_usage_record(payload: dict[str, Any]) -> UsageRecord | None:
        """Parse a finalize/legacy record into a UsageRecord, or None if malformed."""
        try:
            return UsageRecord(
                timestamp=str(payload["timestamp"]),
                endpoint_id=str(payload["endpoint_id"]),
                provider_id=str(payload["provider_id"]),
                model=str(payload["model"]),
                input_tokens=int(payload["input_tokens"]),
                output_tokens=int(payload["output_tokens"]),
                estimated_cost_usd=(
                    float(payload["estimated_cost_usd"])
                    if payload.get("estimated_cost_usd") is not None
                    else None
                ),
                finish_reason=str(payload.get("finish_reason", "stop")),
                prompt_preview=str(payload.get("prompt_preview", "")),
                request_id=(
                    str(payload["request_id"]) if payload.get("request_id") is not None else None
                ),
                client=normalize_client_id(payload.get("client")) or DEFAULT_CLIENT_ID,
                # Additive cache fields: legacy/pre-cache-fidelity records omit
                # them and read back as 0 / None.
                cached_input_tokens=int(payload.get("cached_input_tokens") or 0),
                cache_write_tokens=int(payload.get("cache_write_tokens") or 0),
                cache_savings_usd=_safe_float(payload.get("cache_savings_usd")),
            )
        except (KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def _orphan_preflight_record(payload: dict[str, Any]) -> UsageRecord | None:
        """Represent an orphaned preflight (no finalize) as visible estimated spend."""
        try:
            return UsageRecord(
                timestamp=str(payload["timestamp"]),
                endpoint_id=str(payload["endpoint_id"]),
                provider_id=str(payload.get("provider_id", "")),
                model=str(payload.get("model", "")),
                input_tokens=int(payload.get("estimated_input_tokens") or 0),
                output_tokens=0,
                estimated_cost_usd=(
                    float(payload["estimated_cost_usd"])
                    if payload.get("estimated_cost_usd") is not None
                    else None
                ),
                finish_reason="pending",
                prompt_preview=str(payload.get("prompt_preview", "")),
                request_id=(
                    str(payload["call_id"]) if payload.get("call_id") is not None else None
                ),
                client=normalize_client_id(payload.get("client")) or DEFAULT_CLIENT_ID,
            )
        except (KeyError, TypeError, ValueError):
            return None

    def read_usage(self, *, limit: int | None = None) -> list[UsageRecord]:
        raw = self._read_usage_raw()
        finalized_call_ids = {
            str(payload["call_id"])
            for payload in raw
            if payload.get("phase") == PHASE_FINALIZE and payload.get("call_id") is not None
        }
        records: list[UsageRecord] = []
        for payload in raw:
            phase = payload.get("phase")
            if phase == PHASE_PREFLIGHT:
                call_id = payload.get("call_id")
                # A preflight superseded by a finalize is represented by the
                # finalize record (actuals). Only surface orphaned preflights so
                # spend that crashed mid-flight stays visible at its estimate.
                if call_id is not None and str(call_id) in finalized_call_ids:
                    continue
                record = self._orphan_preflight_record(payload)
            else:
                # finalize records carry actuals; legacy (phase-less) records are
                # already-finalized spend. Both parse as ordinary usage records.
                record = self._parse_usage_record(payload)
            if record is not None:
                records.append(record)

        records.sort(key=lambda item: item.timestamp)
        if limit is not None and limit >= 0:
            return records[-limit:]
        return records

    def _write_journal_line(self, payload: dict[str, Any]) -> None:
        """Append one JSON record to the append-only usage journal."""
        with self.usage_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

    def append_usage(self, record: UsageRecord) -> None:
        self.ensure_dirs()
        with self._usage_lock:
            self._write_journal_line(record.to_dict())
            # Keep the running aggregate in sync when it has been initialized;
            # otherwise the next lazy build picks the record up from the log.
            if self._usage_aggregate is not None:
                self._apply_usage_to_aggregate(self._usage_aggregate, record)
                self._maybe_prune_on_advance(record.timestamp)

    def append_preflight(
        self,
        *,
        call_id: str,
        endpoint_id: str,
        provider_id: str,
        model: str,
        estimated_input_tokens: int,
        estimated_cost_usd: float | None,
        attempt: dict[str, Any] | None = None,
        client: str = DEFAULT_CLIENT_ID,
        timestamp: str | None = None,
    ) -> None:
        """Append a preflight journal record BEFORE dispatching a provider call.

        A crash between this record and its matching finalize leaves an orphaned
        preflight that keeps counting at its estimated cost until finalize lands.
        """
        ts = timestamp or utc_now_iso()
        record: dict[str, Any] = {
            "phase": PHASE_PREFLIGHT,
            "call_id": call_id,
            "timestamp": ts,
            "endpoint_id": endpoint_id,
            "provider_id": provider_id,
            "model": model,
            "estimated_input_tokens": estimated_input_tokens,
            "estimated_cost_usd": estimated_cost_usd,
            "client": normalize_client_id(client) or DEFAULT_CLIENT_ID,
        }
        if attempt is not None:
            record["attempt"] = attempt
        self.ensure_dirs()
        with self._usage_lock:
            self._write_journal_line(record)
            if self._usage_aggregate is not None:
                keys = self._apply_raw_cost(self._usage_aggregate, record)
                if (
                    keys is not None
                    and self._pending_estimates is not None
                    and call_id is not None
                ):
                    self._pending_estimates[str(call_id)] = {
                        "estimate": _safe_float(estimated_cost_usd) or 0.0,
                        "keys": keys,
                    }
                self._maybe_prune_on_advance(ts)

    def append_finalize(
        self,
        *,
        call_id: str | None,
        endpoint_id: str,
        provider_id: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        actual_cost_usd: float | None,
        result: str,
        finish_reason: str = "stop",
        prompt_preview: str = "",
        request_id: str | None = None,
        error_type: str | None = None,
        client: str = DEFAULT_CLIENT_ID,
        cached_input_tokens: int | None = None,
        cache_write_tokens: int | None = None,
        cache_savings_usd: float | None = None,
        auth_secret_id: str | None = None,
        billing: str | None = None,
        virtual_cost_usd: float | None = None,
        timestamp: str | None = None,
    ) -> None:
        """Append a finalize journal record AFTER a provider call resolves.

        The matching preflight estimate (if any) is superseded by these actuals;
        the preflight line itself is never rewritten (append-only).

        ``cached_input_tokens`` / ``cache_write_tokens`` / ``cache_savings_usd``
        are additive cache-accounting fields written only when the provider
        surfaced cache usage; they are omitted otherwise so records without cache
        activity (and every legacy record) stay byte-identical to before.

        ``auth_secret_id`` is the responding attempt's credential id, used by the
        quota engine for per-credential attribution; absent when unknown (legacy
        records aggregate under the "unknown" credential). ``billing`` marks a
        non-per-token accounting mode ("subscription"/"quota") and is written only
        for those endpoints, so per-token records stay byte-identical to before.
        ``virtual_cost_usd`` is the optional comparison-only reference cost, never
        real spend, written only when a virtual reference rate is declared.
        """
        ts = timestamp or utc_now_iso()
        record: dict[str, Any] = {
            "phase": PHASE_FINALIZE,
            "call_id": call_id,
            "timestamp": ts,
            "endpoint_id": endpoint_id,
            "provider_id": provider_id,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": actual_cost_usd,
            "finish_reason": finish_reason,
            "prompt_preview": prompt_preview,
            "request_id": request_id,
            "result": result,
            "client": normalize_client_id(client) or DEFAULT_CLIENT_ID,
        }
        if cached_input_tokens:
            record["cached_input_tokens"] = int(cached_input_tokens)
        if cache_write_tokens:
            record["cache_write_tokens"] = int(cache_write_tokens)
        if cache_savings_usd is not None:
            record["cache_savings_usd"] = cache_savings_usd
        if error_type is not None:
            record["error_type"] = error_type
        # Additive quota fields, each written only when meaningful so per-token
        # (and every legacy) record stays byte-identical to before.
        if auth_secret_id is not None:
            record["auth_secret_id"] = auth_secret_id
        if billing is not None:
            record["billing"] = billing
        if virtual_cost_usd is not None:
            record["virtual_cost_usd"] = virtual_cost_usd
        self.ensure_dirs()
        with self._usage_lock:
            self._write_journal_line(record)
            if self._usage_aggregate is not None:
                # Supersede the preflight estimate for this call_id, then fold in
                # actuals so the aggregate matches a fresh rebuild-from-disk. The
                # estimate is drained from every bucket it was folded into
                # (endpoint day/month AND client day/month).
                if self._pending_estimates is not None and call_id is not None:
                    entry = self._pending_estimates.pop(str(call_id), None)
                    if entry is not None and entry["estimate"]:
                        est = entry["estimate"]
                        for key in entry["keys"]:
                            self._usage_aggregate[key] = (
                                self._usage_aggregate.get(key, 0.0) - est
                            )
                self._apply_raw_cost(self._usage_aggregate, record)
                self._maybe_prune_on_advance(ts)

    @staticmethod
    def _apply_usage_to_aggregate(aggregate: dict[str, float], record: UsageRecord) -> None:
        """Fold one usage record into the day/month cost aggregate.

        Maintains both the global per-endpoint buckets (which budgets enforce)
        and the additive per-client buckets (reporting only). Kept as a
        record-taking helper so preflight/finalize records feed the same path.
        """
        if record.estimated_cost_usd is None:
            return
        client_id = normalize_client_id(record.client) or DEFAULT_CLIENT_ID
        keys = [
            *StateStore._cost_keys(record.endpoint_id, record.timestamp),
            *StateStore._client_cost_keys(client_id, record.timestamp),
        ]
        for key in keys:
            aggregate[key] = aggregate.get(key, 0.0) + record.estimated_cost_usd

    @staticmethod
    def _cost_keys(endpoint_id: str, timestamp: str) -> tuple[str, str]:
        return (
            f"{endpoint_id}|day|{timestamp[:10]}",
            f"{endpoint_id}|month|{timestamp[:7]}",
        )

    @staticmethod
    def _client_cost_keys(client_id: str, timestamp: str) -> tuple[str, str]:
        # A distinct ``client:`` namespace so per-client buckets never collide
        # with the per-endpoint (route-id keyed) buckets budgets read from.
        return (
            f"client:{client_id}|day|{timestamp[:10]}",
            f"client:{client_id}|month|{timestamp[:7]}",
        )

    def _apply_raw_cost(
        self,
        aggregate: dict[str, float],
        payload: dict[str, Any],
    ) -> list[str] | None:
        """Fold a raw journal record's ``estimated_cost_usd`` into the aggregate.

        Returns every key it targeted (endpoint day/month + client day/month) so
        a later finalize can subtract a superseded preflight estimate from the
        exact same buckets.
        """
        endpoint_id = payload.get("endpoint_id")
        if not isinstance(endpoint_id, str) or not endpoint_id:
            return None
        timestamp = str(payload.get("timestamp", ""))
        client_id = normalize_client_id(payload.get("client")) or DEFAULT_CLIENT_ID
        keys = [
            *self._cost_keys(endpoint_id, timestamp),
            *self._client_cost_keys(client_id, timestamp),
        ]
        cost = _safe_float(payload.get("estimated_cost_usd"))
        if cost is not None:
            for key in keys:
                aggregate[key] = aggregate.get(key, 0.0) + cost
        return keys

    def _scan_journal(
        self,
        raw: list[dict[str, Any]],
    ) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
        """Rebuild the day/month aggregate and pending-estimate map from disk.

        Pairs preflight/finalize records by call_id: an orphaned preflight (no
        finalize) counts at its estimate; a finalized call counts at actuals.
        Legacy phase-less records are already-finalized spend and fold in as-is.
        """
        finalized_call_ids = {
            str(payload["call_id"])
            for payload in raw
            if payload.get("phase") == PHASE_FINALIZE and payload.get("call_id") is not None
        }
        aggregate: dict[str, float] = {}
        pending: dict[str, dict[str, Any]] = {}
        for payload in raw:
            phase = payload.get("phase")
            if phase == PHASE_PREFLIGHT:
                call_id = payload.get("call_id")
                if call_id is not None and str(call_id) in finalized_call_ids:
                    continue  # superseded; the finalize record contributes actuals
                keys = self._apply_raw_cost(aggregate, payload)
                if keys is not None and call_id is not None:
                    pending[str(call_id)] = {
                        "estimate": _safe_float(payload.get("estimated_cost_usd")) or 0.0,
                        "keys": keys,
                    }
            else:
                self._apply_raw_cost(aggregate, payload)
        # One eviction pass after a full rebuild bounds an aggregate loaded from
        # a long historical journal; the incremental path keeps it bounded after.
        self._aggregate_newest_day = self._newest_day(aggregate)
        if self._aggregate_newest_day is not None:
            self._prune_stale_buckets(aggregate, self._aggregate_newest_day)
        return aggregate, pending

    @staticmethod
    def _newest_day(aggregate: dict[str, float]) -> str | None:
        """Return the latest ``YYYY-MM-DD`` present among the day buckets."""
        newest: str | None = None
        for key in aggregate:
            marker = key.rfind("|day|")
            if marker == -1:
                continue
            day = key[marker + len("|day|") :]
            if newest is None or day > newest:
                newest = day
        return newest

    @staticmethod
    def _prune_stale_buckets(aggregate: dict[str, float], newest_day: str) -> None:
        """Evict day buckets older than the retention window and stale months.

        Day cutoff is ``newest_day - AGGREGATE_DAY_RETENTION``; month cutoff keeps
        the newest month and the two preceding calendar months. Both windows sit
        far outside the current-day/current-month reads budgets enforce.
        """
        try:
            newest = datetime.strptime(newest_day, "%Y-%m-%d").replace(tzinfo=UTC)
        except ValueError:
            return
        day_cutoff = newest.date().toordinal() - AGGREGATE_DAY_RETENTION
        # Newest month index (year*12+month) minus two keeps a 3-month window.
        month_cutoff = (newest.year * 12 + newest.month) - 2
        stale: list[str] = []
        for key in aggregate:
            day_marker = key.rfind("|day|")
            if day_marker != -1:
                day = key[day_marker + len("|day|") :]
                try:
                    if datetime.strptime(day, "%Y-%m-%d").date().toordinal() < day_cutoff:
                        stale.append(key)
                except ValueError:
                    continue
                continue
            month_marker = key.rfind("|month|")
            if month_marker != -1:
                month = key[month_marker + len("|month|") :]
                try:
                    year_s, mon_s = month.split("-")
                    if (int(year_s) * 12 + int(mon_s)) < month_cutoff:
                        stale.append(key)
                except (ValueError, IndexError):
                    continue
        for key in stale:
            del aggregate[key]

    def _maybe_prune_on_advance(self, timestamp: str) -> None:
        """Prune stale buckets once when an append advances the newest day.

        Called from the append paths after folding, under ``_usage_lock``. No-op
        until the observed day strictly exceeds the tracked newest, so steady
        same-day traffic pays only a string compare.
        """
        if self._usage_aggregate is None:
            return
        day = timestamp[:10]
        if len(day) != 10:
            return
        if self._aggregate_newest_day is not None and day <= self._aggregate_newest_day:
            return
        self._aggregate_newest_day = day
        self._prune_stale_buckets(self._usage_aggregate, day)

    def usage_cost_window(self, endpoint_id: str) -> tuple[float, float]:
        """Return (day_cost, month_cost) for ``endpoint_id`` in the current window.

        Reads the in-memory aggregate (built lazily from one full usage read)
        rather than re-parsing the append-only usage log on every call.
        """
        now = datetime.now(UTC)
        day_prefix = now.date().isoformat()
        month_prefix = f"{now.year:04d}-{now.month:02d}"
        with self._usage_lock:
            if self._usage_aggregate is None:
                aggregate, pending = self._scan_journal(self._read_usage_raw())
                self._usage_aggregate = aggregate
                self._pending_estimates = pending
            day_cost = self._usage_aggregate.get(f"{endpoint_id}|day|{day_prefix}", 0.0)
            month_cost = self._usage_aggregate.get(f"{endpoint_id}|month|{month_prefix}", 0.0)
        return day_cost, month_cost

    def client_cost_window(self, client_id: str) -> tuple[float, float]:
        """Return (day_cost, month_cost) for a client in the current window.

        Reporting only — per-client buckets are additive and never gate budget
        enforcement (which stays global per endpoint). Mirrors
        ``usage_cost_window`` including the lazy build-from-disk.
        """
        client_id = normalize_client_id(client_id) or DEFAULT_CLIENT_ID
        now = datetime.now(UTC)
        day_prefix = now.date().isoformat()
        month_prefix = f"{now.year:04d}-{now.month:02d}"
        with self._usage_lock:
            if self._usage_aggregate is None:
                aggregate, pending = self._scan_journal(self._read_usage_raw())
                self._usage_aggregate = aggregate
                self._pending_estimates = pending
            day_cost = self._usage_aggregate.get(f"client:{client_id}|day|{day_prefix}", 0.0)
            month_cost = self._usage_aggregate.get(f"client:{client_id}|month|{month_prefix}", 0.0)
        return day_cost, month_cost

    # ------------------------------------------------------------------ #
    # Per-client controls (optional quotas.json "clients" section)        #
    # ------------------------------------------------------------------ #

    def client_config(self, client_id: str) -> dict[str, Any]:
        """Return the normalized per-client config entry, or ``{}`` if none.

        Reads the optional ``clients`` section of quotas.json (mtime-cached). An
        empty result is the byte-identical default: with no client config the
        budget/fairness layers are complete no-ops.
        """
        cid = normalize_client_id(client_id) or DEFAULT_CLIENT_ID
        clients = self.read_quota_config().get("clients", {})
        entry = clients.get(cid) if isinstance(clients, dict) else None
        return dict(entry) if isinstance(entry, dict) else {}

    def client_budget(self, client_id: str) -> BudgetPolicy | None:
        """Return the per-client cost budget, or ``None`` when none is configured.

        Only ``daily_cost_usd`` / ``monthly_cost_usd`` are meaningful per client
        (the per-request ceiling stays an endpoint concern). ``None`` means "no
        client budget" so the enforcement path can short-circuit entirely.
        """
        cfg = self.client_config(client_id)
        daily = _safe_float(cfg.get("daily_cost_usd"))
        monthly = _safe_float(cfg.get("monthly_cost_usd"))
        if daily is None and monthly is None:
            return None
        return BudgetPolicy(
            mode=str(cfg.get("mode", "warn")),
            max_estimated_cost_usd=None,
            daily_cost_usd=daily,
            monthly_cost_usd=monthly,
            notes=None,
        )

    def client_max_concurrent(self, client_id: str) -> int | None:
        """Return the configured per-client concurrency sub-limit, or ``None``."""
        value = self.client_config(client_id).get("max_concurrent")
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else None

    def read_budget_overrides(self) -> dict[str, BudgetPolicy]:
        self.ensure_dirs()
        if not self.budgets_path.exists():
            return {}
        try:
            raw = json.loads(self.budgets_path.read_text())
        except json.JSONDecodeError:
            return {}
        if not isinstance(raw, dict):
            return {}

        overrides: dict[str, BudgetPolicy] = {}
        for endpoint_id, value in raw.items():
            if not isinstance(endpoint_id, str) or not isinstance(value, dict):
                continue
            overrides[endpoint_id] = BudgetPolicy(
                mode=str(value.get("mode", "warn")),
                max_estimated_cost_usd=_safe_float(value.get("max_estimated_cost_usd")),
                daily_cost_usd=_safe_float(value.get("daily_cost_usd")),
                monthly_cost_usd=_safe_float(value.get("monthly_cost_usd")),
                notes=str(value["notes"]) if value.get("notes") is not None else None,
            )
        return overrides

    def budget_for_endpoint(
        self,
        endpoint_id: str,
        *,
        overrides: dict[str, BudgetPolicy] | None = None,
    ) -> BudgetPolicy:
        endpoint = get_endpoint(endpoint_id)
        budget = endpoint.default_budget_policy

        # Callers iterating every endpoint (endpoints()/budgets()) read the
        # override file once and pass the parsed map in, instead of re-reading
        # and re-parsing budgets.json once per endpoint.
        override_map = self.read_budget_overrides() if overrides is None else overrides
        file_override = override_map.get(endpoint_id)
        if file_override is not None:
            budget = file_override

        prefix = _endpoint_env_prefix(endpoint_id)
        mode = _env_value(f"{prefix}_BUDGET_MODE")
        max_cost = _env_float(f"{prefix}_MAX_COST_USD")
        daily_cost = _env_float(f"{prefix}_DAILY_COST_USD")
        monthly_cost = _env_float(f"{prefix}_MONTHLY_COST_USD")
        notes = _env_value(f"{prefix}_BUDGET_NOTES")

        if mode is not None:
            budget = replace(budget, mode=mode)
        if max_cost is not None:
            budget = replace(budget, max_estimated_cost_usd=max_cost)
        if daily_cost is not None:
            budget = replace(budget, daily_cost_usd=daily_cost)
        if monthly_cost is not None:
            budget = replace(budget, monthly_cost_usd=monthly_cost)
        if notes is not None:
            budget = replace(budget, notes=notes)

        global_mode = _env_value("LLMKIT_GATEWAY_BUDGET_MODE")
        global_max_cost = _env_float("LLMKIT_GATEWAY_MAX_COST_USD")
        global_daily_cost = _env_float("LLMKIT_GATEWAY_DAILY_COST_USD")
        global_monthly_cost = _env_float("LLMKIT_GATEWAY_MONTHLY_COST_USD")

        if global_mode is not None and budget.mode == endpoint.default_budget_policy.mode:
            budget = replace(budget, mode=global_mode)
        if global_max_cost is not None and budget.max_estimated_cost_usd is None:
            budget = replace(budget, max_estimated_cost_usd=global_max_cost)
        if global_daily_cost is not None and budget.daily_cost_usd is None:
            budget = replace(budget, daily_cost_usd=global_daily_cost)
        if global_monthly_cost is not None and budget.monthly_cost_usd is None:
            budget = replace(budget, monthly_cost_usd=global_monthly_cost)

        return budget

    def summarize_usage(self, *, client: str | None = None) -> dict[str, Any]:
        records = self.read_usage()
        # Optional per-client filtering. When a client is requested every field
        # (totals/current_window/by_endpoint/recent) reflects only that client's
        # records; the client filter is opt-in, so the default response is
        # unchanged. An unresolvable filter matches nothing.
        client_filter: str | None = None
        if client is not None:
            client_filter = normalize_client_id(client) or DEFAULT_CLIENT_ID
            records = [record for record in records if record.client == client_filter]
        now = datetime.now(UTC)
        today_prefix = now.date().isoformat()
        month_prefix = f"{now.year:04d}-{now.month:02d}"

        total_cost = 0.0
        total_requests = len(records)
        total_input = 0
        total_output = 0
        total_cached_input = 0
        total_cache_write = 0
        total_cache_savings = 0.0
        daily_cost = 0.0
        monthly_cost = 0.0
        by_endpoint: dict[str, dict[str, Any]] = {}
        by_client: dict[str, dict[str, Any]] = {}

        for record in records:
            total_input += record.input_tokens
            total_output += record.output_tokens
            total_cached_input += record.cached_input_tokens
            total_cache_write += record.cache_write_tokens
            total_cache_savings += record.cache_savings_usd or 0.0
            if record.estimated_cost_usd is not None:
                total_cost += record.estimated_cost_usd
                if record.timestamp.startswith(today_prefix):
                    daily_cost += record.estimated_cost_usd
                if record.timestamp.startswith(month_prefix):
                    monthly_cost += record.estimated_cost_usd

            endpoint_stats = by_endpoint.setdefault(
                record.endpoint_id,
                {
                    "endpoint_id": record.endpoint_id,
                    "provider_id": record.provider_id,
                    "requests": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cached_input_tokens": 0,
                    "cache_write_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "cache_savings_usd": 0.0,
                },
            )
            endpoint_stats["requests"] = int(endpoint_stats["requests"]) + 1
            endpoint_stats["input_tokens"] = int(endpoint_stats["input_tokens"]) + record.input_tokens
            endpoint_stats["output_tokens"] = int(endpoint_stats["output_tokens"]) + record.output_tokens
            endpoint_stats["cached_input_tokens"] = (
                int(endpoint_stats["cached_input_tokens"]) + record.cached_input_tokens
            )
            endpoint_stats["cache_write_tokens"] = (
                int(endpoint_stats["cache_write_tokens"]) + record.cache_write_tokens
            )
            endpoint_stats["estimated_cost_usd"] = float(endpoint_stats["estimated_cost_usd"]) + (
                record.estimated_cost_usd or 0.0
            )
            endpoint_stats["cache_savings_usd"] = float(endpoint_stats["cache_savings_usd"]) + (
                record.cache_savings_usd or 0.0
            )

            client_stats = by_client.setdefault(
                record.client,
                {
                    "client": record.client,
                    "requests": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cached_input_tokens": 0,
                    "cache_write_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "cache_savings_usd": 0.0,
                    "day_cost_usd": 0.0,
                    "month_cost_usd": 0.0,
                },
            )
            client_stats["requests"] = int(client_stats["requests"]) + 1
            client_stats["input_tokens"] = int(client_stats["input_tokens"]) + record.input_tokens
            client_stats["output_tokens"] = int(client_stats["output_tokens"]) + record.output_tokens
            client_stats["cached_input_tokens"] = (
                int(client_stats["cached_input_tokens"]) + record.cached_input_tokens
            )
            client_stats["cache_write_tokens"] = (
                int(client_stats["cache_write_tokens"]) + record.cache_write_tokens
            )
            record_cost = record.estimated_cost_usd or 0.0
            client_stats["estimated_cost_usd"] = float(client_stats["estimated_cost_usd"]) + record_cost
            client_stats["cache_savings_usd"] = float(client_stats["cache_savings_usd"]) + (
                record.cache_savings_usd or 0.0
            )
            if record.timestamp.startswith(today_prefix):
                client_stats["day_cost_usd"] = float(client_stats["day_cost_usd"]) + record_cost
            if record.timestamp.startswith(month_prefix):
                client_stats["month_cost_usd"] = float(client_stats["month_cost_usd"]) + record_cost

        endpoint_rows = sorted(
            by_endpoint.values(),
            key=lambda row: (str(row["provider_id"]), str(row["endpoint_id"])),
        )
        client_rows = sorted(by_client.values(), key=lambda row: str(row["client"]))

        summary: dict[str, Any] = {
            "generated_at": utc_now_iso(),
            "totals": {
                "requests": total_requests,
                "input_tokens": total_input,
                "output_tokens": total_output,
                "cached_input_tokens": total_cached_input,
                "cache_write_tokens": total_cache_write,
                "estimated_cost_usd": round(total_cost, 12),
                "cache_savings_usd": round(total_cache_savings, 12),
            },
            "current_window": {
                "day": today_prefix,
                "month": month_prefix,
                "day_cost_usd": round(daily_cost, 12),
                "month_cost_usd": round(monthly_cost, 12),
            },
            "by_endpoint": endpoint_rows,
            "by_client": client_rows,
            "recent": [record.to_dict() for record in records[-20:]],
        }
        if client_filter is not None:
            summary["client"] = client_filter
        return summary

    # ------------------------------------------------------------------ #
    # Quota configuration (optional quotas.json, lazy mtime reload)       #
    # ------------------------------------------------------------------ #

    def read_quota_config(self) -> dict[str, Any]:
        """Return the parsed quota config, reloading on mtime change.

        Shape (all keys optional)::

            {
              "endpoints": {
                "<endpoint_id>": {
                  "pricing_mode_display": <str>?,
                  "subscription_start": "<ISO date>"?,
                  "windows": [{"span": "5h"|"hour"|"day"|"week"|"month",
                               "limit_requests": <int>?, "limit_tokens": <int>?}],
                  "rate_limit": {"rpm": <int>?, "tpm": <int>?}?,
                  "per_credential": <bool>?
                }
              },
              "credentials": {"<auth_secret_id>": { ...same per-scope keys... }}
            }

        A missing file yields an empty config; a malformed file logs a warning and
        is ignored (never crashes). The parsed structure is normalized so callers
        never see raw/partial JSON.
        """
        with self._quota_config_lock:
            try:
                mtime: float | None = self.quotas_path.stat().st_mtime
            except OSError:
                mtime = None
            if self._quota_config is not None and mtime == self._quota_config_mtime:
                return self._quota_config
            self._quota_config_mtime = mtime
            if mtime is None:
                self._quota_config = {"endpoints": {}, "credentials": {}}
                return self._quota_config
            try:
                raw = json.loads(self.quotas_path.read_text())
            except (json.JSONDecodeError, OSError) as exc:
                _LOG.warning("ignoring malformed quotas.json: %s", exc)
                self._quota_config = {"endpoints": {}, "credentials": {}}
                return self._quota_config
            self._quota_config = _normalize_quota_config(raw)
            return self._quota_config

    def _quota_scope_config(
        self, config: dict[str, Any], scope: str, key: str
    ) -> dict[str, Any]:
        section = config.get(scope)
        if isinstance(section, dict):
            entry = section.get(key)
            if isinstance(entry, dict):
                return entry
        return {}

    # ------------------------------------------------------------------ #
    # Observed rate limits (passively learned from provider 429s)        #
    # ------------------------------------------------------------------ #

    def _ensure_rate_limits_loaded(self) -> None:
        """Lazily hydrate the in-memory 429 rings from the on-disk log."""
        if self._rate_limit_obs is not None:
            return
        obs: dict[tuple[str, str], deque[dict[str, Any]]] = {}
        lines = 0
        try:
            text = self.rate_limits_path.read_text()
        except OSError:
            text = ""
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            lines += 1
            endpoint_id = str(payload.get("endpoint_id", ""))
            cred = str(payload.get("auth_secret_id") or DEFAULT_CREDENTIAL_ID)
            ring = obs.setdefault((endpoint_id, cred), deque(maxlen=RATE_LIMIT_MEM_CAP))
            ring.append(payload)
        self._rate_limit_obs = obs
        self._rate_limit_file_lines = lines

    def record_rate_limit_observation(
        self,
        *,
        endpoint_id: str,
        auth_secret_id: str | None,
        retry_after: float | None,
        timestamp: str | None = None,
    ) -> None:
        """Record one observed provider 429 (dynamic, empirically learned).

        Kept bounded: an in-memory ring of the last ``RATE_LIMIT_MEM_CAP`` per
        (endpoint, credential) and an append-only log compacted to its last
        ``RATE_LIMIT_FILE_CAP`` lines. Never raises on I/O failure.
        """
        cred = auth_secret_id or DEFAULT_CREDENTIAL_ID
        record = {
            "ts": timestamp or utc_now_iso(),
            "endpoint_id": endpoint_id,
            "auth_secret_id": cred,
            "retry_after": _safe_float(retry_after),
        }
        with self._rate_limit_lock:
            self._ensure_rate_limits_loaded()
            assert self._rate_limit_obs is not None
            ring = self._rate_limit_obs.setdefault(
                (endpoint_id, cred), deque(maxlen=RATE_LIMIT_MEM_CAP)
            )
            ring.append(record)
            self._append_rate_limit_line(record)

    def _append_rate_limit_line(self, record: dict[str, Any]) -> None:
        try:
            self.ensure_dirs()
            with self.rate_limits_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            self._rate_limit_file_lines += 1
            if self._rate_limit_file_lines > RATE_LIMIT_FILE_CAP * 2:
                self._compact_rate_limit_log()
        except OSError:
            pass

    def _compact_rate_limit_log(self) -> None:
        """Rewrite the 429 log keeping only its last RATE_LIMIT_FILE_CAP lines."""
        try:
            lines = self.rate_limits_path.read_text().splitlines()
        except OSError:
            return
        kept = [line for line in lines if line.strip()][-RATE_LIMIT_FILE_CAP:]
        self._atomic_write_text(self.rate_limits_path, "\n".join(kept) + ("\n" if kept else ""))
        self._rate_limit_file_lines = len(kept)

    def rate_limit_observation_summary(
        self, endpoint_id: str, auth_secret_id: str | None = None, *, now: datetime | None = None
    ) -> dict[str, Any] | None:
        """Summarize observed 429s for an (endpoint[, credential]).

        Returns None when nothing has been observed. ``observed_429_rate`` is the
        count within the trailing hour (a coarse dynamic pressure signal).
        """
        now = now or datetime.now(UTC)
        with self._rate_limit_lock:
            self._ensure_rate_limits_loaded()
            assert self._rate_limit_obs is not None
            records: list[dict[str, Any]] = []
            for (ep_id, cred), ring in self._rate_limit_obs.items():
                if ep_id != endpoint_id:
                    continue
                if auth_secret_id is not None and cred != auth_secret_id:
                    continue
                records.extend(ring)
        if not records:
            return None
        records.sort(key=lambda item: str(item.get("ts", "")))
        last = records[-1]
        hour_ago = now - timedelta(hours=1)
        recent = 0
        for item in records:
            ts = _parse_iso_utc(str(item.get("ts", "")))
            if ts is not None and ts >= hour_ago:
                recent += 1
        return {
            "observed_429_count": len(records),
            "observed_429_rate_per_hour": recent,
            "last_429": last.get("ts"),
            "last_retry_after": _safe_float(last.get("retry_after")),
        }

    # ------------------------------------------------------------------ #
    # Quota usage windows (computed from the journal)                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _quota_usage_events(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Extract completed usage events (one per successful/legacy finalize).

        A quota event is a settled provider call that counts against the plan:
        a finalize with ``result == "success"`` or a legacy phase-less record
        (already-finalized spend). Abandoned/error finalizes and preflights are
        excluded. Records missing ``auth_secret_id`` attribute to "unknown".
        """
        events: list[dict[str, Any]] = []
        for payload in raw:
            phase = payload.get("phase")
            if phase == PHASE_PREFLIGHT:
                continue
            if phase == PHASE_FINALIZE and payload.get("result") != "success":
                continue
            endpoint_id = payload.get("endpoint_id")
            if not isinstance(endpoint_id, str) or not endpoint_id:
                continue
            ts = _parse_iso_utc(str(payload.get("timestamp", "")))
            if ts is None:
                continue
            events.append(
                {
                    "ts": ts,
                    "endpoint_id": endpoint_id,
                    "auth_secret_id": str(payload.get("auth_secret_id") or DEFAULT_CREDENTIAL_ID),
                    "input_tokens": _int_or_zero(payload.get("input_tokens")),
                    "output_tokens": _int_or_zero(payload.get("output_tokens")),
                    "virtual_cost_usd": _safe_float(payload.get("virtual_cost_usd")),
                }
            )
        return events

    def quota_report(self, *, now: datetime | None = None) -> dict[str, Any]:
        """Build the full /api/quota payload (per endpoint, per credential).

        Computed from the journal (like ``summarize_usage``) plus the optional
        config and observed 429s. Includes every endpoint that is subscription/
        quota-mode, appears in the config, has journal usage, or has observed a
        429 -- so per-token endpoints with no activity are not dumped.
        """
        now = now or datetime.now(UTC)
        config = self.read_quota_config()
        events = self._quota_usage_events(self._read_usage_raw())

        events_by_endpoint: dict[str, list[dict[str, Any]]] = {}
        for event in events:
            events_by_endpoint.setdefault(event["endpoint_id"], []).append(event)

        endpoint_ids: set[str] = set(events_by_endpoint)
        endpoint_ids.update(k for k in config.get("endpoints", {}))
        with self._rate_limit_lock:
            self._ensure_rate_limits_loaded()
            assert self._rate_limit_obs is not None
            endpoint_ids.update(ep for (ep, _cred) in self._rate_limit_obs)
        for endpoint in _all_registry_endpoints():
            if endpoint.pricing_mode != "per_token":
                endpoint_ids.add(endpoint.id)

        rows = [
            self._quota_endpoint_row(
                endpoint_id,
                events_by_endpoint.get(endpoint_id, []),
                config,
                now,
            )
            for endpoint_id in sorted(endpoint_ids)
        ]
        return {"generated_at": utc_now_iso(), "endpoints": rows}

    def _quota_endpoint_row(
        self,
        endpoint_id: str,
        events: list[dict[str, Any]],
        config: dict[str, Any],
        now: datetime,
    ) -> dict[str, Any]:
        pricing_mode = "per_token"
        provider_id = ""
        declared_creds: list[str] = []
        multi_key = False
        try:
            endpoint = get_endpoint(endpoint_id)
        except KeyError:
            endpoint = None
        if endpoint is not None:
            pricing_mode = endpoint.pricing_mode
            provider_id = endpoint.provider_id
            refs = tuple(getattr(endpoint, "auth_secret_refs", ()) or ())
            declared_creds = [ref.id for ref in refs]
            if endpoint.auth_secret_id and endpoint.auth_secret_id not in declared_creds:
                declared_creds.append(endpoint.auth_secret_id)
            multi_key = len(refs) > 1

        endpoint_cfg = self._quota_scope_config(config, "endpoints", endpoint_id)
        subscription_start = endpoint_cfg.get("subscription_start")
        anchor = _parse_iso_date(subscription_start)
        per_credential = bool(endpoint_cfg.get("per_credential", multi_key))

        endpoint_windows = _compute_quota_windows(
            events, now, anchor, endpoint_cfg.get("windows", {})
        )

        # Per-credential breakdown: union of observed, declared, and configured.
        cred_ids: set[str] = {event["auth_secret_id"] for event in events}
        cred_ids.update(declared_creds)
        with self._rate_limit_lock:
            self._ensure_rate_limits_loaded()
            assert self._rate_limit_obs is not None
            cred_ids.update(cred for (ep, cred) in self._rate_limit_obs if ep == endpoint_id)
        credentials = []
        for cred in sorted(cred_ids):
            cred_events = [e for e in events if e["auth_secret_id"] == cred]
            cred_cfg = self._quota_scope_config(config, "credentials", cred)
            cred_anchor = _parse_iso_date(cred_cfg.get("subscription_start")) or anchor
            credentials.append(
                {
                    "auth_secret_id": cred,
                    "windows": _compute_quota_windows(
                        cred_events,
                        now,
                        cred_anchor,
                        cred_cfg.get("windows", endpoint_cfg.get("windows", {})),
                    ),
                    "rate_limit": {
                        "configured": cred_cfg.get("rate_limit"),
                        "observed": self.rate_limit_observation_summary(endpoint_id, cred, now=now),
                    },
                    "virtual_cost_usd": _sum_virtual(cred_events),
                }
            )

        return {
            "endpoint_id": endpoint_id,
            "provider_id": provider_id,
            "pricing_mode": pricing_mode,
            "pricing_mode_display": endpoint_cfg.get("pricing_mode_display") or pricing_mode,
            "subscription_start": subscription_start,
            "per_credential": per_credential,
            "windows": endpoint_windows,
            "credentials": credentials,
            "rate_limit": {
                "configured": endpoint_cfg.get("rate_limit"),
                "observed": self.rate_limit_observation_summary(endpoint_id, now=now),
            },
            "virtual_cost_usd": _sum_virtual(events),
        }

    def credential_last_429(
        self,
        endpoint_id: str,
        credential_ids: list[str] | None = None,
        *,
        now: datetime | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Return the most-recent observed 429 per credential for one endpoint.

        Maps ``auth_secret_id -> {"last_429": <aware UTC datetime>, "retry_after":
        <float|None>}`` for every credential (optionally restricted to
        ``credential_ids``) that has at least one observed 429. Reuses the
        in-memory observation ring the quota engine already maintains; used by the
        rotation seam to compute per-credential cooldown windows. Credentials with
        no observations are simply absent from the result.
        """
        del now  # signature parity with the other observation helpers
        wanted = set(credential_ids) if credential_ids is not None else None
        result: dict[str, dict[str, Any]] = {}
        with self._rate_limit_lock:
            self._ensure_rate_limits_loaded()
            assert self._rate_limit_obs is not None
            for (ep_id, cred), ring in self._rate_limit_obs.items():
                if ep_id != endpoint_id or not ring:
                    continue
                if wanted is not None and cred not in wanted:
                    continue
                last = max(ring, key=lambda item: str(item.get("ts", "")))
                ts = _parse_iso_utc(str(last.get("ts", "")))
                if ts is None:
                    continue
                result[cred] = {
                    "last_429": ts,
                    "retry_after": _safe_float(last.get("retry_after")),
                }
        return result

    def credential_quota_fractions(
        self,
        endpoint_id: str,
        credential_ids: list[str],
        *,
        now: datetime | None = None,
    ) -> dict[str, float]:
        """Return each credential's remaining-quota fraction for one endpoint.

        The fraction is the minimum across that credential's CONFIGURED windows of
        ``(limit - usage) / limit`` (requests and tokens both considered — the
        smaller wins); a credential with no configured limits gets ``1.0``. Reuses
        the quota-engine window math (``_compute_quota_windows``) and the same
        per-credential config resolution as ``quota_report`` (credential scope
        falling back to endpoint scope), so the rotation ordering agrees with what
        /api/quota reports. A fraction of ``0.0`` marks a hard-exhausted window.
        """
        now = now or datetime.now(UTC)
        config = self.read_quota_config()
        endpoint_cfg = self._quota_scope_config(config, "endpoints", endpoint_id)
        anchor = _parse_iso_date(endpoint_cfg.get("subscription_start"))
        events = [
            event
            for event in self._quota_usage_events(self._read_usage_raw())
            if event["endpoint_id"] == endpoint_id
        ]
        fractions: dict[str, float] = {}
        for cred in credential_ids:
            cred_cfg = self._quota_scope_config(config, "credentials", cred)
            cred_anchor = _parse_iso_date(cred_cfg.get("subscription_start")) or anchor
            limits = cred_cfg.get("windows") or endpoint_cfg.get("windows", {})
            cred_events = [event for event in events if event["auth_secret_id"] == cred]
            windows = _compute_quota_windows(cred_events, now, cred_anchor, limits)
            fractions[cred] = _remaining_quota_fraction(windows)
        return fractions

    def quota_summary(self, *, now: datetime | None = None) -> dict[str, Any]:
        """A compact quota digest folded into /api/usage (endpoint aggregates)."""
        report = self.quota_report(now=now)
        endpoints = [
            {
                "endpoint_id": row["endpoint_id"],
                "pricing_mode": row["pricing_mode"],
                "subscription_start": row["subscription_start"],
                "virtual_cost_usd": row["virtual_cost_usd"],
                "windows": [
                    {
                        key: window[key]
                        for key in (
                            "span",
                            "requests",
                            "input_tokens",
                            "output_tokens",
                            "limit_requests",
                            "limit_tokens",
                            "remaining_requests",
                            "remaining_tokens",
                        )
                    }
                    for window in row["windows"]
                ],
            }
            for row in report["endpoints"]
        ]
        return {"generated_at": report["generated_at"], "endpoints": endpoints}


def _safe_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _env_value(name: str) -> str | None:
    import os

    value = os.environ.get(name)
    return value if value not in ("", None) else None


def _env_float(name: str) -> float | None:
    return _safe_float(_env_value(name))


def _int_or_zero(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def _sum_virtual(events: list[dict[str, Any]]) -> float | None:
    total = 0.0
    seen = False
    for event in events:
        value = event.get("virtual_cost_usd")
        if value is not None:
            total += value
            seen = True
    return round(total, 12) if seen else None


def _parse_iso_utc(value: str) -> datetime | None:
    """Parse an ISO-8601 timestamp to an aware UTC datetime, or None."""
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _parse_iso_date(value: object) -> datetime | None:
    """Parse an ISO date/datetime anchor to a UTC midnight datetime, or None."""
    if not isinstance(value, str) or not value.strip():
        return None
    parsed = _parse_iso_utc(value.strip())
    if parsed is None:
        # Bare ``YYYY-MM-DD`` is handled by fromisoformat, but guard anyway.
        try:
            parsed = datetime.strptime(value.strip()[:10], "%Y-%m-%d").replace(tzinfo=UTC)
        except ValueError:
            return None
    return parsed.replace(hour=0, minute=0, second=0, microsecond=0)


def _all_registry_endpoints() -> tuple[Any, ...]:
    from llmkit.registry import get_endpoints

    return get_endpoints()


def _shift_ym(year: int, month: int, delta: int) -> tuple[int, int]:
    index = (year * 12 + (month - 1)) + delta
    return index // 12, index % 12 + 1


def _days_in_month(year: int, month: int) -> int:
    next_year, next_month = _shift_ym(year, month, 1)
    first = datetime(year, month, 1, tzinfo=UTC)
    nxt = datetime(next_year, next_month, 1, tzinfo=UTC)
    return (nxt - first).days


def _week_window(now: datetime, anchor: datetime | None) -> tuple[datetime, datetime]:
    """Current weekly window: anchored 7-day period, else calendar (Mon 00:00)."""
    if anchor is not None:
        span = timedelta(days=7)
        periods = (now - anchor) // span
        if periods < 0:
            periods = 0
        start = anchor + span * periods
        return start, start + span
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    start = midnight - timedelta(days=now.weekday())
    return start, start + timedelta(days=7)


def _month_window(now: datetime, anchor: datetime | None) -> tuple[datetime, datetime]:
    """Current monthly window: anchored to the start day-of-month, else calendar."""
    if anchor is not None:
        day = anchor.day
        total = (now.year - anchor.year) * 12 + (now.month - anchor.month)

        def start_for(k: int) -> datetime:
            y, m = _shift_ym(anchor.year, anchor.month, k)
            return datetime(y, m, min(day, _days_in_month(y, m)), tzinfo=UTC)

        start = start_for(total)
        if start > now:
            total -= 1
            start = start_for(total)
        return start, start_for(total + 1)
    start = datetime(now.year, now.month, 1, tzinfo=UTC)
    ny, nm = _shift_ym(now.year, now.month, 1)
    return start, datetime(ny, nm, 1, tzinfo=UTC)


def _quota_window_bounds(
    span: str, now: datetime, anchor: datetime | None
) -> tuple[datetime, datetime, bool]:
    """Return (start, end, is_rolling) for a window span."""
    if span in QUOTA_ROLLING_SPANS:
        return now - timedelta(seconds=QUOTA_ROLLING_SPANS[span]), now, True
    if span == "week":
        start, end = _week_window(now, anchor)
        return start, end, False
    start, end = _month_window(now, anchor)
    return start, end, False


def _compute_quota_windows(
    events: list[dict[str, Any]],
    now: datetime,
    anchor: datetime | None,
    limits: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate usage into each quota window with configured limits + remaining.

    ``limits`` maps span -> {"limit_requests"?, "limit_tokens"?}. Rolling windows
    (hour/5h/day) count events in the trailing span; week/month use anchored or
    calendar bounds. ``reset_at`` for a rolling window is when its oldest in-window
    event ages out; for an anchored window it is the window end.
    """
    windows: list[dict[str, Any]] = []
    for span in QUOTA_SPANS:
        start, end, is_rolling = _quota_window_bounds(span, now, anchor)
        in_window = [e for e in events if start <= e["ts"] <= end]
        requests = len(in_window)
        input_tokens = sum(e["input_tokens"] for e in in_window)
        output_tokens = sum(e["output_tokens"] for e in in_window)
        span_limits = limits.get(span, {})
        limit_requests = span_limits.get("limit_requests")
        limit_tokens = span_limits.get("limit_tokens")
        total_tokens = input_tokens + output_tokens
        if is_rolling:
            oldest = min((e["ts"] for e in in_window), default=None)
            reset_at = (
                (oldest + timedelta(seconds=QUOTA_ROLLING_SPANS[span])).isoformat()
                if oldest is not None
                else None
            )
        else:
            reset_at = end.isoformat()
        windows.append(
            {
                "span": span,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "rolling": is_rolling,
                "requests": requests,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "limit_requests": limit_requests,
                "limit_tokens": limit_tokens,
                "remaining_requests": (
                    max(0, limit_requests - requests) if limit_requests is not None else None
                ),
                "remaining_tokens": (
                    max(0, limit_tokens - total_tokens) if limit_tokens is not None else None
                ),
                "reset_at": reset_at,
            }
        )
    return windows


def _remaining_quota_fraction(windows: list[dict[str, Any]]) -> float:
    """Minimum remaining fraction across configured windows (requests + tokens).

    For each window with a configured ``limit_requests`` / ``limit_tokens`` the
    fraction is ``remaining / limit`` (``remaining`` is already floored at 0, so
    the value is in ``[0, 1]``); a limit of 0 is treated as fully exhausted. The
    result is the min across every configured window/metric. With no configured
    limits anywhere the credential is unconstrained and gets ``1.0``.
    """
    fraction = 1.0
    saw_limit = False
    for window in windows:
        for limit_key, remaining_key in (
            ("limit_requests", "remaining_requests"),
            ("limit_tokens", "remaining_tokens"),
        ):
            limit = window.get(limit_key)
            if limit is None:
                continue
            saw_limit = True
            if limit <= 0:
                fraction = 0.0
                continue
            remaining = window.get(remaining_key)
            if remaining is None:
                continue
            fraction = min(fraction, remaining / limit)
    return fraction if saw_limit else 1.0


def _normalize_quota_config(raw: Any) -> dict[str, Any]:
    """Normalize raw quotas.json into a safe structure; drop malformed pieces."""
    if not isinstance(raw, dict):
        _LOG.warning("ignoring quotas.json: top level is not an object")
        return {"endpoints": {}, "credentials": {}}
    config: dict[str, Any] = {
        "endpoints": _normalize_quota_scope(raw.get("endpoints")),
        "credentials": _normalize_quota_scope(raw.get("credentials")),
        # Optional multi-client controls (phase 2): per-client cost budgets and a
        # per-client concurrency sub-limit. Absent/empty by default, so a config
        # without a "clients" section behaves exactly as before.
        "clients": _normalize_client_configs(raw.get("clients")),
    }
    # Opt-in quota-maximizing rotation. Preserved only for the recognized value so
    # a config without it stays byte-identical to before (default rotation).
    if raw.get("rotation_policy") == "maximize":
        config["rotation_policy"] = "maximize"
    return config


def _normalize_client_configs(section: Any) -> dict[str, dict[str, Any]]:
    """Normalize the optional ``clients`` section of quotas.json.

    Shape (all keys optional)::

        "clients": {
          "<client_id>": {
            "daily_cost_usd": <float>?,
            "monthly_cost_usd": <float>?,
            "mode": "warn" | "enforce",        # default "warn"
            "max_concurrent": <int>?           # per-client fairness sub-limit
          }
        }

    Client keys are normalized with :func:`normalize_client_id` so they match the
    ids resolved from requests (``"unknown"`` is a valid key that caps
    unattributed traffic). Malformed entries are dropped rather than raising.
    """
    if not isinstance(section, dict):
        return {}
    normalized: dict[str, dict[str, Any]] = {}
    for key, value in section.items():
        if not isinstance(key, str) or not isinstance(value, dict):
            continue
        client_id = normalize_client_id(key)
        if not client_id:
            continue
        entry: dict[str, Any] = {
            "mode": value["mode"] if value.get("mode") in ("warn", "enforce") else "warn",
        }
        for field_name in ("daily_cost_usd", "monthly_cost_usd"):
            cost = _safe_float(value.get(field_name))
            if cost is not None:
                entry[field_name] = cost
        max_concurrent = value.get("max_concurrent")
        if (
            isinstance(max_concurrent, int)
            and not isinstance(max_concurrent, bool)
            and max_concurrent > 0
        ):
            entry["max_concurrent"] = max_concurrent
        normalized[client_id] = entry
    return normalized


def _normalize_quota_scope(section: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(section, dict):
        return {}
    normalized: dict[str, dict[str, Any]] = {}
    for key, value in section.items():
        if not isinstance(key, str) or not isinstance(value, dict):
            continue
        entry: dict[str, Any] = {}
        if isinstance(value.get("pricing_mode_display"), str):
            entry["pricing_mode_display"] = value["pricing_mode_display"]
        if isinstance(value.get("subscription_start"), str):
            entry["subscription_start"] = value["subscription_start"]
        if "per_credential" in value:
            entry["per_credential"] = bool(value.get("per_credential"))
        # Per-scope opt-in quota-maximizing rotation (endpoint scope only is read
        # by the rotation seam; kept here so it survives normalization).
        if value.get("rotation_policy") == "maximize":
            entry["rotation_policy"] = "maximize"
        entry["windows"] = _normalize_quota_windows(value.get("windows"))
        rate_limit = _normalize_rate_limit(value.get("rate_limit"))
        if rate_limit is not None:
            entry["rate_limit"] = rate_limit
        normalized[key] = entry
    return normalized


def _normalize_quota_windows(windows: Any) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if not isinstance(windows, list):
        return result
    for item in windows:
        if not isinstance(item, dict):
            continue
        span = item.get("span")
        if span not in QUOTA_SPANS:
            continue
        entry: dict[str, Any] = {}
        for field_name in ("limit_requests", "limit_tokens"):
            value = item.get(field_name)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                entry[field_name] = value
        result[str(span)] = entry
    return result


def _normalize_rate_limit(rate_limit: Any) -> dict[str, int] | None:
    if not isinstance(rate_limit, dict):
        return None
    entry: dict[str, int] = {}
    for field_name in ("rpm", "tpm"):
        value = rate_limit.get(field_name)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            entry[field_name] = value
    return entry or None
