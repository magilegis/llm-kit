# SPDX-License-Identifier: AGPL-3.0-or-later
"""Candidate resolver for the Magic-ready ``execute()`` core.

The resolver turns an *authored* semantic request plus a *ranked candidate chain*
into a decision: the first candidate that can honor the request WITHOUT weakening
it is ``selected``; earlier candidates are ``skipped`` with a structured
``capability_conflict`` reason; if none is compatible the chain is ``exhausted``.

Two hard laws shape the checks here:

* **Non-weakening.** An authored generation option is never deleted, negated, or
  silently replaced. A route that would have to drop an authored value (e.g. Codex
  rejecting an explicit ``max_tokens``) is a *conflict*, not a place to quietly
  omit the value — that omission was the original bug.
* **Prove-don't-assume.** A capability tuple advertises ``reasoning`` and
  ``tool_use`` independently; that does not prove the *combination* works. Where a
  route declares a combination unsupported (the DeepSeek thinking + required-tool
  incident, encoded as ``reasoning_with_forced_tool_choice_supported=False``) the
  resolver skips rather than dispatching into a provider 400.

The resolver only performs STATIC (capability/registry-fact) evaluation. Dispatch
-time provider skips (quota exhaustion, cooldown) are layered on by ``execute()``
which owns the credential engine; they are representable in the same ledger.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llmkit.capabilities import direct_capabilities
from llmkit.registry import get_endpoint
from llmkit.types import EndpointModel, ProviderEndpoint

# Requirement tokens derived from an authored request.
REQ_TOOL_USE = "tool_use"
REQ_REASONING = "reasoning"
REQ_FORCED_TOOL_CHOICE = "forced_tool_choice"
REQ_IMAGE_INPUT = "image_input"
REQ_STREAMING = "streaming_client_visible"
REQ_STRUCTURED_OUTPUT = "structured_output"

# Forced/required tool-choice string forms.
_FORCED_TOOL_CHOICE_STRINGS = {"required", "any"}


@dataclass(frozen=True)
class MagicRequest:
    """Normalized view of the authored Magic request the resolver reasons over.

    A thin, transport-neutral projection: ``execute()`` parses the wire envelope
    into this and hands it to the resolver. ``generation`` is the authored
    generation block verbatim (authored options are read from it, never mutated).
    """

    messages: tuple[dict[str, Any], ...] = ()
    tools: tuple[dict[str, Any], ...] = ()
    generation: dict[str, Any] = field(default_factory=dict)
    output_contract: dict[str, Any] | None = None

    # --- authored-option accessors (read-only) ---------------------------
    @property
    def thinking_enabled(self) -> bool:
        gen = self.generation
        for key in ("thinking_enabled", "thinking_mode", "thinking"):
            value = gen.get(key)
            if isinstance(value, bool):
                if value:
                    return True
                continue
            if isinstance(value, str) and value.lower() in {
                "enabled",
                "thinking",
                "on",
                "true",
            }:
                return True
            if isinstance(value, dict) and str(value.get("type", "")).lower() == "enabled":
                return True
        if gen.get("reasoning_effort"):
            return True
        return False

    @property
    def tool_choice(self) -> Any:
        return self.generation.get("tool_choice")

    @property
    def forced_tool_choice(self) -> bool:
        choice = self.tool_choice
        if isinstance(choice, str):
            return choice.lower() in _FORCED_TOOL_CHOICE_STRINGS
        # A dict tool_choice names a specific tool/function -> a forced call.
        return isinstance(choice, dict) and bool(choice)

    @property
    def json_mode(self) -> bool:
        gen = self.generation
        if bool(gen.get("json_mode")):
            return True
        response_format = gen.get("response_format")
        if isinstance(response_format, dict):
            return str(response_format.get("type", "")).lower() in {
                "json_object",
                "json_schema",
            }
        return response_format == "json"

    @property
    def explicit_max_tokens(self) -> int | None:
        gen = self.generation
        value = gen.get("max_tokens", gen.get("max_output_tokens"))
        return value if isinstance(value, int) else None

    @property
    def explicit_temperature(self) -> float | None:
        value = self.generation.get("temperature")
        return float(value) if isinstance(value, (int, float)) else None

    @property
    def stream(self) -> bool:
        return bool(self.generation.get("stream"))

    @property
    def has_image_input(self) -> bool:
        for message in self.messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, dict) and "image" in str(part.get("type", "")).lower():
                    return True
        return False


def as_magic_request(payload: dict[str, Any]) -> MagicRequest:
    """Project a parsed Magic request/envelope dict into a :class:`MagicRequest`."""
    messages = payload.get("messages") or ()
    tools = payload.get("tools") or ()
    generation = payload.get("generation") or {}
    output_contract = payload.get("output_contract")
    return MagicRequest(
        messages=tuple(m for m in messages if isinstance(m, dict)),
        tools=tuple(t for t in tools if isinstance(t, dict)),
        generation=dict(generation) if isinstance(generation, dict) else {},
        output_contract=output_contract if isinstance(output_contract, dict) else None,
    )


@dataclass(frozen=True)
class CandidateRef:
    """A ranked candidate: a concrete ``(endpoint_id, model_id)`` binding."""

    endpoint_id: str
    model_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"endpoint_id": self.endpoint_id, "model_id": self.model_id}


@dataclass(frozen=True)
class CapabilityConflict:
    """A structured reason a candidate cannot honor the request without weakening."""

    conflicts: tuple[str, ...]
    missing_capabilities: tuple[str, ...] = ()
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "capability_conflict",
            "conflicts": list(self.conflicts),
        }
        if self.missing_capabilities:
            payload["missing_capabilities"] = list(self.missing_capabilities)
        if self.detail:
            payload["detail"] = self.detail
        return payload


@dataclass(frozen=True)
class CandidateVerdict:
    """Outcome of evaluating one candidate against the authored request."""

    ref: CandidateRef
    compatible: bool
    conflict: CapabilityConflict | None = None
    # Set when the candidate binding does not resolve to a real endpoint/model.
    unresolved: bool = False


def derive_requirements(request: MagicRequest) -> set[str]:
    """Compute the set of required capabilities from an authored request.

    * non-empty ``tools`` -> ``tool_use``
    * truthy ``generation.thinking_enabled`` (or reasoning_effort) -> ``reasoning``
    * forced/required ``generation.tool_choice`` -> ``forced_tool_choice``
    * any image content part -> ``image_input``
    * truthy ``generation.stream`` -> ``streaming_client_visible``
    * ``output_contract`` present -> ``structured_output`` (RESERVED; minimal here)
    """
    requirements: set[str] = set()
    if request.tools:
        requirements.add(REQ_TOOL_USE)
    if request.thinking_enabled:
        requirements.add(REQ_REASONING)
    if request.forced_tool_choice:
        requirements.add(REQ_FORCED_TOOL_CHOICE)
        # A forced tool choice implies tools are in play.
        requirements.add(REQ_TOOL_USE)
    if request.has_image_input:
        requirements.add(REQ_IMAGE_INPUT)
    if request.stream:
        requirements.add(REQ_STREAMING)
    if request.output_contract:
        requirements.add(REQ_STRUCTURED_OUTPUT)
    return requirements


def _thinking_ignored_options(model: EndpointModel | None) -> set[str]:
    """Authored options a thinking route provably IGNORES when thinking is on."""
    if model is None:
        return set()
    thinking = model.metadata.get("thinking")
    if not isinstance(thinking, dict):
        return set()
    ignored = thinking.get("ignored_when_enabled")
    if isinstance(ignored, (list, tuple)):
        return {str(item) for item in ignored}
    return set()


def _json_mode_incompatible_with(model: EndpointModel | None) -> set[str]:
    """Fields a route declares json_mode incompatible with (e.g. ``tools``)."""
    if model is None:
        return set()
    json_mode = model.metadata.get("json_mode")
    if not isinstance(json_mode, dict):
        return set()
    incompatible = json_mode.get("incompatible_with")
    if isinstance(incompatible, (list, tuple)):
        return {str(item) for item in incompatible}
    return set()


def evaluate_candidate(
    endpoint: ProviderEndpoint,
    model: EndpointModel | None,
    request: MagicRequest,
    requirements: set[str],
) -> CandidateVerdict:
    """Return a compatible verdict or a structured ``capability_conflict``.

    Grounded strictly in the endpoint/model capability oracle
    (:func:`direct_capabilities`) plus declared registry facts. Never invents a
    conflict that isn't declared.
    """
    ref = CandidateRef(endpoint.id, model.id if model is not None else endpoint.default_model)
    direct = direct_capabilities(endpoint, model)
    caps = set(model.capabilities if model is not None else ()) | set(endpoint.capabilities)

    conflicts: list[str] = []
    missing: list[str] = []

    # --- required-capability presence -----------------------------------
    if REQ_TOOL_USE in requirements and not direct["tool_use"]:
        conflicts.append("tools")
        missing.append("tool_use")
    if REQ_IMAGE_INPUT in requirements and not direct["image_input"]:
        conflicts.append("messages[].content[].image")
        missing.append("image_input")
    if REQ_REASONING in requirements and "reasoning" not in caps:
        conflicts.append("generation.thinking_enabled")
        missing.append("reasoning")
    if REQ_STREAMING in requirements and not direct["streaming"]:
        conflicts.append("generation.stream")
        missing.append("streaming")

    # --- cross-field constraints from declared registry facts -----------
    # json_mode requested WITH tools on a route that declares them incompatible.
    if request.json_mode and request.tools:
        if "tools" in _json_mode_incompatible_with(model):
            conflicts.extend(["generation.response_format", "tools"])

    # thinking + forced tool choice on a route that can't prove the combination.
    if REQ_REASONING in requirements and REQ_FORCED_TOOL_CHOICE in requirements:
        if not endpoint.reasoning_with_forced_tool_choice_supported:
            conflicts.extend(["generation.thinking_enabled", "generation.tool_choice"])

    # NON-WEAKENING law: an authored explicit max_tokens on a route that rejects it
    # is a conflict (the old bug omitted it silently).
    if request.explicit_max_tokens is not None and endpoint.rejects_explicit_max_tokens:
        conflicts.append("generation.max_tokens")

    # An authored option the route provably IGNORES cannot be honored -> conflict.
    if request.explicit_temperature is not None and request.thinking_enabled:
        if "temperature" in _thinking_ignored_options(model):
            conflicts.append("generation.temperature")

    if conflicts:
        # De-duplicate while preserving order.
        seen: set[str] = set()
        ordered = [c for c in conflicts if not (c in seen or seen.add(c))]
        return CandidateVerdict(
            ref=ref,
            compatible=False,
            conflict=CapabilityConflict(
                conflicts=tuple(ordered),
                missing_capabilities=tuple(dict.fromkeys(missing)),
                detail=_conflict_detail(ordered),
            ),
        )
    return CandidateVerdict(ref=ref, compatible=True)


def _conflict_detail(conflicts: list[str]) -> str:
    return "Candidate cannot honor authored request fields: " + ", ".join(conflicts)


@dataclass
class ResolveResult:
    """Result of a static resolve over a ranked candidate chain."""

    requirements: set[str]
    verdicts: list[CandidateVerdict]
    selected_index: int | None
    selected_endpoint: ProviderEndpoint | None
    selected_model: EndpointModel | None

    @property
    def selected(self) -> CandidateVerdict | None:
        if self.selected_index is None:
            return None
        return self.verdicts[self.selected_index]

    @property
    def exhausted(self) -> bool:
        return self.selected_index is None


def _lookup(ref: CandidateRef) -> tuple[ProviderEndpoint | None, EndpointModel | None]:
    try:
        endpoint = get_endpoint(ref.endpoint_id)
    except KeyError:
        return None, None
    model = endpoint.model_by_id(ref.model_id)
    return endpoint, model


def resolve(request: MagicRequest, candidates: list[CandidateRef]) -> ResolveResult:
    """Iterate candidates in order; the first STATICALLY compatible one is selected.

    Earlier candidates become skips carrying their ``capability_conflict``. If no
    candidate is compatible the chain is exhausted (``selected_index is None``).
    An unresolvable binding (unknown endpoint/model) is a skip, not a crash.
    """
    requirements = derive_requirements(request)
    verdicts: list[CandidateVerdict] = []
    selected_index: int | None = None
    selected_endpoint: ProviderEndpoint | None = None
    selected_model: EndpointModel | None = None

    for index, ref in enumerate(candidates):
        endpoint, model = _lookup(ref)
        if endpoint is None:
            verdicts.append(
                CandidateVerdict(
                    ref=ref,
                    compatible=False,
                    unresolved=True,
                    conflict=CapabilityConflict(
                        conflicts=("endpoint.endpoint_id",),
                        detail=f"No configured endpoint '{ref.endpoint_id}'.",
                    ),
                )
            )
            continue
        if model is None and not endpoint.allow_custom_model:
            verdicts.append(
                CandidateVerdict(
                    ref=ref,
                    compatible=False,
                    unresolved=True,
                    conflict=CapabilityConflict(
                        conflicts=("endpoint.model_id",),
                        detail=f"No configured model '{ref.model_id}' on '{ref.endpoint_id}'.",
                    ),
                )
            )
            continue
        verdict = evaluate_candidate(endpoint, model, request, requirements)
        verdicts.append(verdict)
        if verdict.compatible:
            selected_index = index
            selected_endpoint = endpoint
            selected_model = model
            break

    return ResolveResult(
        requirements=requirements,
        verdicts=verdicts,
        selected_index=selected_index,
        selected_endpoint=selected_endpoint,
        selected_model=selected_model,
    )


# --- NON-WEAKENING enforcement + provider-default application --------------


class NonWeakeningViolation(RuntimeError):
    """Raised when an outbound payload would drop/replace an authored value."""


def apply_provider_defaults(
    endpoint: ProviderEndpoint,
    model: EndpointModel | None,
    authored_generation: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return ``(outbound_generation, applied_defaults)`` for a selected candidate.

    Provider-REQUIRED defaults are ADDED only for fields the caller left ABSENT and
    each addition is recorded ``{field, value, reason}``. Authored values are never
    deleted, negated, or replaced. The resulting outbound generation is then
    checked by :func:`enforce_non_weakening`.
    """
    outbound = dict(authored_generation)
    applied: list[dict[str, Any]] = []

    # Keep absence authored. The transport resolves native limits from the
    # complete request and records them; a catalog default is not user policy.

    enforce_non_weakening(authored_generation, outbound, applied)
    return outbound, applied


def enforce_non_weakening(
    authored: dict[str, Any],
    outbound: dict[str, Any],
    applied_defaults: list[dict[str, Any]],
) -> None:
    """Assert every authored generation option is preserved verbatim in ``outbound``.

    Additions are permitted only for fields the caller left ABSENT and only when
    recorded in ``applied_defaults``. Any deletion/negation/replacement of an
    authored value raises :class:`NonWeakeningViolation`.
    """
    for key, value in authored.items():
        if key not in outbound:
            raise NonWeakeningViolation(
                f"authored generation option '{key}' was dropped from the outbound request"
            )
        if outbound[key] != value:
            raise NonWeakeningViolation(
                f"authored generation option '{key}' was replaced "
                f"({value!r} -> {outbound[key]!r})"
            )
    recorded = {entry["field"].split(".", 1)[-1] for entry in applied_defaults}
    for key in outbound:
        if key not in authored and key not in recorded:
            raise NonWeakeningViolation(
                f"outbound option '{key}' was added without being recorded as a provider default"
            )
