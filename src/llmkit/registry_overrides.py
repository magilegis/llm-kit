# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional external overrides for the llm-kit endpoint catalog.

llm-kit ships a built-in endpoint roster (``registry.ENDPOINTS``). Operators
can override or extend it **without editing source** by supplying a JSON
document. The document is discovered, at import time, from:

* the path in ``$LLMKIT_REGISTRY_FILE`` when that variable is set (the file must
  then exist and parse, or startup fails loudly); otherwise
* ``$LLMKIT_DIR/registry.json`` (i.e. ``~/.llmkit/registry.json``)
  when that file happens to exist.

When neither is present the built-in roster is used verbatim -- the override is
purely additive and the default behavior is unchanged.

Document shape (every key optional)::

    {
      "disable":   ["endpoint-id-to-drop", ...],
      "endpoints": [ { <ProviderEndpoint dict> }, ... ]
    }

Merge semantics, applied to the built-in roster in order:

1. every id listed in ``disable`` is removed from the built-ins;
2. each entry in ``endpoints`` is deserialized to a :class:`ProviderEndpoint`
   and merged **by id** -- an id matching a surviving built-in *replaces* it in
   place; a new id is *appended* after the built-ins.

Each endpoint entry uses the same field names that
:meth:`ProviderEndpoint.to_dict` emits, so a built-in row can be dumped, edited,
and fed back. Unknown keys are ignored; missing optional keys fall back to the
dataclass defaults.
"""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any, TypeVar

from llmkit._config import LLMKIT_DIR
from llmkit.types import (
    AuthSecretRef,
    BudgetPolicy,
    EndpointModel,
    PricingMetadata,
    ProviderEndpoint,
)

__all__ = [
    "RegistryOverrideError",
    "apply_registry_overrides",
    "endpoint_from_dict",
    "merge_overrides",
    "resolve_override_path",
    "upsert_endpoint_override",
    "write_target_path",
]

REGISTRY_FILE_ENV = "LLMKIT_REGISTRY_FILE"
DEFAULT_REGISTRY_FILENAME = "registry.json"

_T = TypeVar("_T")


class RegistryOverrideError(Exception):
    """Raised when a registry override document is present but unusable."""


def resolve_override_path() -> Path | None:
    """Resolve the override document path, or ``None`` when there is none.

    An explicit ``$LLMKIT_REGISTRY_FILE`` is always honored (and its absence is
    an error, surfaced later by the loader). The default location is only used
    when the file actually exists.
    """
    explicit = os.environ.get(REGISTRY_FILE_ENV)
    if explicit:
        return Path(explicit).expanduser()
    default = LLMKIT_DIR / DEFAULT_REGISTRY_FILENAME
    return default if default.exists() else None


def _only_known(cls: type[_T], data: dict[str, Any]) -> dict[str, Any]:
    """Keep only keys that name a field of dataclass ``cls``."""
    valid = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    return {k: v for k, v in data.items() if k in valid}


def _pricing_from_dict(data: Any) -> PricingMetadata:
    if data is None:
        return PricingMetadata()
    if not isinstance(data, dict):
        raise RegistryOverrideError("'pricing' must be an object")
    return PricingMetadata(**_only_known(PricingMetadata, data))


def _budget_from_dict(data: Any) -> BudgetPolicy:
    if data is None:
        return BudgetPolicy()
    if not isinstance(data, dict):
        raise RegistryOverrideError("'default_budget_policy' must be an object")
    return BudgetPolicy(**_only_known(BudgetPolicy, data))


def _auth_ref_from_dict(data: Any) -> AuthSecretRef:
    if not isinstance(data, dict):
        raise RegistryOverrideError("each 'auth_secret_refs' entry must be an object")
    return AuthSecretRef(**_only_known(AuthSecretRef, data))


def _model_from_dict(data: Any) -> EndpointModel:
    if not isinstance(data, dict):
        raise RegistryOverrideError("each 'models' entry must be an object")
    kwargs = _only_known(EndpointModel, data)
    if "id" not in kwargs or "display_name" not in kwargs:
        raise RegistryOverrideError("model entries require 'id' and 'display_name'")
    if "capabilities" in kwargs:
        kwargs["capabilities"] = tuple(kwargs["capabilities"])
    kwargs["pricing"] = _pricing_from_dict(data.get("pricing"))
    if data.get("virtual_pricing") is not None:
        kwargs["virtual_pricing"] = _pricing_from_dict(data["virtual_pricing"])
    else:
        kwargs.pop("virtual_pricing", None)
    return EndpointModel(**kwargs)


_REQUIRED_ENDPOINT_KEYS = (
    "id",
    "provider_id",
    "display_name",
    "protocol",
    "region",
    "base_url",
    "default_model",
)
# ProviderEndpoint tuple-typed fields that arrive as JSON arrays.
_ENDPOINT_TUPLE_FIELDS = ("capabilities", "source_urls", "auth_error_statuses")


def endpoint_from_dict(data: dict[str, Any]) -> ProviderEndpoint:
    """Build a :class:`ProviderEndpoint` from its ``to_dict`` JSON shape."""
    if not isinstance(data, dict):
        raise RegistryOverrideError("each 'endpoints' entry must be an object")
    missing = [k for k in _REQUIRED_ENDPOINT_KEYS if k not in data]
    if missing:
        raise RegistryOverrideError(
            f"endpoint entry missing required keys: {', '.join(missing)}"
        )
    if "auth_secret_id" not in data:
        # Required positional on the dataclass but nullable; default to None so a
        # trimmed override document need not spell out a null.
        data = {**data, "auth_secret_id": None}

    kwargs = _only_known(ProviderEndpoint, data)
    for name in _ENDPOINT_TUPLE_FIELDS:
        if name in kwargs and kwargs[name] is not None:
            kwargs[name] = tuple(kwargs[name])

    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise RegistryOverrideError(f"endpoint '{data['id']}' must declare a non-empty 'models' list")
    kwargs["models"] = tuple(_model_from_dict(m) for m in models)

    refs = data.get("auth_secret_refs")
    if refs is not None:
        kwargs["auth_secret_refs"] = tuple(_auth_ref_from_dict(r) for r in refs)
    if data.get("default_budget_policy") is not None:
        kwargs["default_budget_policy"] = _budget_from_dict(data["default_budget_policy"])

    try:
        return ProviderEndpoint(**kwargs)
    except (TypeError, ValueError) as exc:
        raise RegistryOverrideError(f"invalid endpoint '{data.get('id')}': {exc}") from exc


def merge_overrides(
    base: tuple[ProviderEndpoint, ...],
    *,
    disable: list[str] | None = None,
    endpoints: list[dict[str, Any]] | None = None,
) -> tuple[ProviderEndpoint, ...]:
    """Merge override endpoints onto ``base`` by id (see module docstring)."""
    disabled = set(disable or ())
    merged: list[ProviderEndpoint] = [ep for ep in base if ep.id not in disabled]

    for raw in endpoints or ():
        endpoint = endpoint_from_dict(raw)
        for index, existing in enumerate(merged):
            if existing.id == endpoint.id:
                merged[index] = endpoint  # replace in place
                break
        else:
            merged.append(endpoint)  # new id -> append
    return tuple(merged)


def load_override_document(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Read and validate the override document, returning (disable, endpoints)."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RegistryOverrideError(f"registry override file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise RegistryOverrideError(f"registry override file is not valid JSON: {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise RegistryOverrideError(f"registry override document must be a JSON object: {path}")

    disable = raw.get("disable", [])
    endpoints = raw.get("endpoints", [])
    if not isinstance(disable, list) or not all(isinstance(x, str) for x in disable):
        raise RegistryOverrideError("'disable' must be a list of endpoint-id strings")
    if not isinstance(endpoints, list):
        raise RegistryOverrideError("'endpoints' must be a list of endpoint objects")
    return disable, endpoints


def apply_registry_overrides(base: tuple[ProviderEndpoint, ...]) -> tuple[ProviderEndpoint, ...]:
    """Return ``base`` with any discovered override document applied.

    Returns ``base`` unchanged when no override file is configured or present.
    """
    path = resolve_override_path()
    if path is None:
        return base
    disable, endpoints = load_override_document(path)
    return merge_overrides(base, disable=disable, endpoints=endpoints)


def write_target_path() -> Path:
    """Path where runtime endpoint configuration should be written."""
    explicit = os.environ.get(REGISTRY_FILE_ENV)
    if explicit:
        return Path(explicit).expanduser()
    return LLMKIT_DIR / DEFAULT_REGISTRY_FILENAME


def upsert_endpoint_override(endpoint: dict[str, Any], *, path: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Add or replace one endpoint in the registry override document.

    Existing ``disable`` entries and unrelated endpoint overrides are preserved.
    The document is validated as an endpoint before writing. Writes are atomic
    and private (0600) because custom endpoints may name private local services.
    """
    # Validate before touching disk so an invalid configure call cannot corrupt
    # the registry override document.
    endpoint_from_dict(endpoint)
    target = path or write_target_path()
    document: dict[str, Any] = {"disable": [], "endpoints": []}
    if target.exists():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RegistryOverrideError(f"registry override file could not be read: {target}: {exc}") from exc
        if not isinstance(raw, dict):
            raise RegistryOverrideError("registry override document must be a JSON object")
        document = raw
    disable = document.get("disable", [])
    endpoints = document.get("endpoints", [])
    if not isinstance(disable, list) or not all(isinstance(x, str) for x in disable):
        raise RegistryOverrideError("'disable' must be a list of endpoint-id strings")
    if not isinstance(endpoints, list):
        raise RegistryOverrideError("'endpoints' must be a list of endpoint objects")
    endpoint_id = endpoint["id"]
    updated: list[Any] = []
    replaced = False
    for entry in endpoints:
        if isinstance(entry, dict) and entry.get("id") == endpoint_id:
            if not replaced:
                updated.append(endpoint)
                replaced = True
            continue
        updated.append(entry)
    if not replaced:
        updated.append(endpoint)
    document = {**document, "disable": disable, "endpoints": updated}
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with suppress(OSError):
        os.chmod(target.parent, 0o700)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        os.chmod(target, 0o600)
    except Exception:
        with suppress(OSError):
            os.close(fd)
        temporary.unlink(missing_ok=True)
        raise
    return target, document
