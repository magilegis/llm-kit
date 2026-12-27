# SPDX-License-Identifier: AGPL-3.0-or-later
"""Connect-time VERSION HANDSHAKE for the unified-deployment surface.

The Magic fork charter wants ONE canonical llm-kit core reachable three ways
with an IDENTICAL wire contract — embedded (the :class:`~llmkit.embed.LLMKit`
facade), a local Unix-domain-socket sidecar (``llmkitd`` for MagicELISP), and a
remote authenticated HTTP server. So that Magic bindings can discover which
operations/features a given llmkit build supports (and fail unsupported ops at
*discovery* time rather than mid-execution), every surface exposes the same
handshake document.

CAPABILITY-PARITY LAW
---------------------
The handshake is the SOLE capability source. There is deliberately no second
translation layer that silently drops supported fields. Two consequences are baked in here:

* :data:`FEATURES` / :data:`OPERATIONS` / :data:`PROTOCOL_VERSIONS` are the single
  source of truth. Every surface — HTTP ``GET /api/handshake``, the embedded
  ``LLMKit.handshake()``, and the UDS sidecar — returns
  :func:`handshake_document`, so they can never drift.
* Per-endpoint capability flags are NOT recomputed here. The handshake points a
  client at ``/api/endpoints`` (``service.endpoints()``), whose per-endpoint
  ``capabilities`` block is the authoritative, already-derived source. Recomputing
  those flags in a divergent way is exactly the drift this law forbids.

Feature flags are TRUTHFUL — each is derived from what the code actually ships:

* ``candidate_resolution`` — ``execute()`` + ``POST /api/execute`` exist (ranked
  candidate chain resolution + receipt), so this is ``True``.
* ``output_contract`` — the ``output_contract`` request field is reserved but NOT
  enforced by the dispatch core yet, so this is ``False`` (advertising it True
  would let a client rely on enforcement that does not happen).
* ``artifact_refs`` — no artifact-reference return path is implemented, ``False``.
* ``image_output`` — the additive image-output capability shipped
  (``capabilities.direct.image_output``), so ``True`` (it reads False for every
  currently-registered *model*, but the surface exists and must be advertised).
* ``client_attribution`` — ``X-LLMKIT-Client`` / ``caller.client_id`` attribution
  into the usage journal and per-client controls, ``True``.
* ``quota_reporting`` — ``/api/quota`` + ``/api/usage`` report quota windows, ``True``.
* ``streaming`` — SSE streaming completions ship, ``True``.
* ``bearer_auth`` — optional static bearer-token auth is available (off unless
  configured), ``True`` as a surface.
"""

from __future__ import annotations

from typing import Any

try:  # package version is the canonical llmkit_version
    from llmkit import __version__ as LLMKIT_VERSION
except Exception:  # pragma: no cover - defensive: never fail discovery on version
    LLMKIT_VERSION = "0.0.0"

# Wire protocol revisions this build speaks. A client negotiates against this
# list; today only v1 exists. Kept as a tuple constant so every surface reports
# the identical set.
PROTOCOL_VERSIONS: tuple[int, ...] = (1,)

# Operations reachable with an identical wire contract across all three surfaces.
# Derived from what the service actually exposes: ``complete()`` (POST
# /api/complete) and ``execute()`` (POST /api/execute).
OPERATIONS: tuple[str, ...] = (
    "complete",
    "execute",
    "providers",
    "auth/status",
    "auth/accounts",
    "auth/login/start",
    "auth/login/poll",
    "auth/login/submit",
    "auth/login/cancel",
    "auth/logout",
    "endpoint/configure",
    "usage",
    "quota",
    "models",
    "endpoints",
    "catalog",
    "dispatch",
    "capacity",
    "tokenize",
)

# SINGLE SOURCE OF TRUTH for feature discovery. Other code imports this rather
# than re-deriving flags. Each value is truthful per the module docstring.
FEATURES: dict[str, bool] = {
    "candidate_resolution": True,
    "output_contract": False,
    "artifact_refs": False,
    "image_output": True,
    "client_attribution": True,
    "quota_reporting": True,
    "streaming": True,
    "bearer_auth": True,
    "provider_onboarding": True,
    "passive_auth_status": True,
    "provider_exchange_retention_opt_in": True,
}

# The authoritative per-endpoint capability source. The handshake references this
# route rather than recomputing per-endpoint flags (capability-parity law).
CAPABILITIES_ENDPOINT = "/api/endpoints"


def handshake_document(service_or_api: Any | None = None) -> dict[str, Any]:
    """Return the connect-time handshake document.

    Shape::

        {
          "llmkit_version": "0.3.3.1",
          "protocol_versions": [1],
          "operations": ["complete", "execute"],
          "features": { "candidate_resolution": true, "output_contract": false, ... },
          "capabilities_source": "handshake",
          "endpoints": {
            "route": "/api/endpoints",
            "authoritative": true,
            "note": "...discover per-endpoint capability flags there..."
          }
        }

    ``service_or_api`` is accepted for forward compatibility and a uniform
    signature across surfaces; it is intentionally UNUSED so the call stays
    O(1)/cheap (the HTTP ``/api/handshake`` route must not trigger endpoint
    overlay/health work). Per-endpoint capability flags are discovered lazily by
    the client via ``/api/endpoints`` — the handshake only *points* at that
    authoritative source, it never recomputes those flags.
    """
    del service_or_api  # see docstring: kept O(1); capabilities live at /api/endpoints
    return {
        "llmkit_version": LLMKIT_VERSION,
        "protocol_versions": list(PROTOCOL_VERSIONS),
        "operations": list(OPERATIONS),
        "features": dict(FEATURES),
        "magic": {
            "dispatch_schema": "magic.dispatch/1",
            "dispatch_route": "/dispatch",
            "semantic_failures_are_http_200": True,
        },
        "capabilities_source": "handshake",
        "endpoints": {
            "route": CAPABILITIES_ENDPOINT,
            "authoritative": True,
            "note": (
                "Per-endpoint capability flags are derived once by "
                "service.endpoints(); discover them at this route rather than "
                "recomputing them (capability-parity law)."
            ),
        },
    }
