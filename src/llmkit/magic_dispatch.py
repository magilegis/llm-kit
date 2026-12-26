# SPDX-License-Identifier: AGPL-3.0-or-later
"""MagicELISP ``magic.dispatch/1`` execution over the shared llm-kit core.

Magic supplies rendered components, optional arm-filtered variants, and a
user-authored ranked tier mapping.  Selection is rank-first-feasible with
candidate-dependent materialization: binding facts choose the variant and
system placement before the November provider engine executes the candidate.
No tier, model, or candidate is synthesized implicitly.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from llmkit._tokens import count_tokens
from llmkit.capabilities import direct_capabilities
from llmkit.receipt import build_execute_receipt
from llmkit.registry import get_endpoint, get_endpoints
from llmkit.resolver import (
    CandidateRef,
    apply_provider_defaults,
    as_magic_request,
    derive_requirements,
    evaluate_candidate,
)

MAGIC_DISPATCH_SCHEMA = "magic.dispatch/1"
CAPACITY_SCHEMA = "llmkit.magic-capacity/1"
TOKENIZE_SCHEMA = "llmkit.tokenize/1"


class MagicDispatchError(ValueError):
    """A typed Magic refusal with a terminal receipt."""

    def __init__(self, kind: str, detail: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail
        self.details = dict(details or {})


def dispatch_magic(service: Any, request: dict[str, Any], *, record_usage: bool = True) -> dict[str, Any]:
    """Execute one ``magic.dispatch/1`` request through ``service``."""
    call_id = request.get("call_id") if isinstance(request, dict) else None
    try:
        plan = _plan(request, service)
    except MagicDispatchError as exc:
        return _failure(call_id, request, exc)

    ledger: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    applied: list[dict[str, Any]] = []
    for ref in plan["candidates"]:
        endpoint = _safe_endpoint(ref.endpoint_id)
        model = endpoint.model_by_id(ref.model_id) if endpoint is not None else None
        if endpoint is None or (model is None and not endpoint.allow_custom_model):
            ledger.append(_unresolved(ref, endpoint))
            continue

        facts = _binding_facts(endpoint, model)
        variant = _select_variant(plan["variants"], plan["arm"], facts)
        materialized, placement_error = _materialize(
            plan["components"], variant, facts, plan["on_unsupported"]
        )
        if placement_error is not None:
            ledger.append(_skip(ref, {"type": "system_channel_required", "detail": placement_error}))
            continue

        overflow = _context_overflow(model, materialized["messages"], plan["generation"])
        if overflow is not None:
            ledger.append(_skip(ref, overflow))
            continue

        magic_request = as_magic_request(
            {
                "messages": materialized["messages"],
                "tools": plan["tools"],
                "generation": plan["generation"],
                "output_contract": plan["output_contract"],
            }
        )
        requirements = derive_requirements(magic_request)
        verdict = evaluate_candidate(endpoint, model, magic_request, requirements)
        if not verdict.compatible:
            ledger.append(_skip(ref, verdict.conflict.to_dict() if verdict.conflict else {"type": "capability_conflict"}))
            continue

        outbound_generation, applied_defaults = apply_provider_defaults(
            endpoint, model, plan["generation"]
        )
        payload = {
            "schema_version": 1,
            "endpoint": {"endpoint_id": ref.endpoint_id, "model_id": ref.model_id},
            "messages": [dict(m) for m in materialized["messages"]],
            "tools": [dict(t) for t in plan["tools"]],
            "generation": dict(outbound_generation),
            "metadata": {**plan["metadata"], "application": "magic"},
            **plan["identity"],
            "caller_request_id": plan["call_id"],
        }
        if plan["caller"]:
            payload["caller"] = dict(plan["caller"])
        if plan["correlation"].get("caller_trace_id"):
            payload["trace_id"] = plan["correlation"]["caller_trace_id"]
        envelope = service.complete(payload, record_usage=record_usage)

        if envelope.get("ok"):
            ledger.append(_selected(ref, variant, materialized["placement"]))
            receipt = build_execute_receipt(
                ok=True,
                request_id=plan["call_id"],
                selected_binding=service._selected_binding(ref, envelope),
                candidates_ledger=ledger,
                completion_envelope=envelope,
                applied_provider_defaults=applied_defaults,
                correlation=plan["correlation"],
                config_overlay=service._execute_config_overlay(),
            )
            return _project(plan, receipt, variant, materialized["placement"], ledger)

        reason = _fallback_reason(envelope)
        if reason is not None:
            ledger.append(_skip(ref, reason, variant, materialized["placement"]))
            failures.append(envelope)
            applied = applied_defaults
            continue

        ledger.append(_selected(ref, variant, materialized["placement"]))
        receipt = build_execute_receipt(
            ok=False,
            request_id=plan["call_id"],
            selected_binding=service._selected_binding(ref, envelope),
            candidates_ledger=ledger,
            completion_envelope=envelope,
            applied_provider_defaults=applied_defaults,
            correlation=plan["correlation"],
            config_overlay=service._execute_config_overlay(),
            error=envelope.get("error"),
        )
        return _project(plan, receipt, variant, materialized["placement"], ledger)

    if failures:
        terminal = failures[-1]
        receipt = build_execute_receipt(
            ok=False,
            request_id=plan["call_id"],
            selected_binding=None,
            candidates_ledger=ledger,
            completion_envelope=terminal,
            applied_provider_defaults=applied,
            correlation=plan["correlation"],
            config_overlay=service._execute_config_overlay(),
            error=terminal.get("error"),
        )
        return _project(plan, receipt, None, None, ledger)
    receipt = build_execute_receipt(
        ok=False,
        request_id=plan["call_id"],
        selected_binding=None,
        candidates_ledger=ledger,
        completion_envelope=None,
        applied_provider_defaults=[],
        correlation=plan["correlation"],
        config_overlay=service._execute_config_overlay(),
        error={
            "type": "candidate_exhausted",
            "source": "llmkit",
            "retryability": "not_retryable",
            "safe_message": "No configured candidate can honor the request.",
        },
    )
    return _project(plan, receipt, None, None, ledger)


def capacity_magic(service: Any, tier: str, *, tiers: Any = None, environment: Any = None) -> dict[str, Any]:
    _text(tier, "tier")
    request = {}
    if isinstance(tiers, dict):
        request["tiers"] = tiers
    if isinstance(environment, dict):
        request["environment"] = environment
    config = _layered_tiers(service, request)
    candidates, walk, resolved_sources = _resolve_tier(config, tier, config["tier_fallthrough"])
    rows: list[dict[str, Any]] = []
    from llmkit.onboarding import _endpoint_availability, _model_availability_context

    availability_contexts = _model_availability_context(service)
    for rank, ref in enumerate(candidates):
        endpoint = _safe_endpoint(ref.endpoint_id)
        model = endpoint.model_by_id(ref.model_id) if endpoint is not None else None
        if endpoint is None or (model is None and not endpoint.allow_custom_model):
            rows.append({"rank": rank, "endpoint_id": ref.endpoint_id, "model_id": ref.model_id,
                         "binding": f"{ref.model_id}:{ref.endpoint_id}", "outcome": "unresolved"})
            continue
        facts = _binding_facts(endpoint, model)
        limits = model_context(model)
        availability = _endpoint_availability(endpoint, availability_contexts, model=model)
        rows.append({
            "rank": rank,
            "endpoint_id": ref.endpoint_id,
            "model_id": ref.model_id,
            "model_endpoint_id": f"{ref.model_id}:{ref.endpoint_id}",
            "binding": f"{ref.endpoint_id}:{ref.model_id}",
            "outcome": "available",
            "context_window_tokens": limits["context_window_tokens"],
            "max_output_tokens": limits["max_output_tokens"],
            "capabilities": direct_capabilities(endpoint, model),
            "selector_facts": facts,
            **availability,
        })
    return {"schema": CAPACITY_SCHEMA, "tier": tier, "tier_walk": walk,
            "tier_sources": config["sources"], "candidates": rows}


def tokenize_magic(text: str, *, tier: str | None = None, binding: str | None = None,
                   environment: Any = None) -> dict[str, Any]:
    if not isinstance(text, str):
        raise MagicDispatchError("invalid_request", "text must be a string.")
    try:
        from llmkit._tokens import get_encoder
        get_encoder()
        status = "exact"
    except Exception:
        status = "estimate"
    return {"schema": TOKENIZE_SCHEMA, "text_tokens": count_tokens(text), "status": status,
            "tier": tier, "binding": binding}


def _plan(request: Any, service: Any) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise MagicDispatchError("invalid_request", "dispatch body must be an object")
    if request.get("schema") != MAGIC_DISPATCH_SCHEMA:
        raise MagicDispatchError("unsupported_schema", "dispatch schema must be magic.dispatch/1")
    call_id = _text(request.get("call_id"), "call_id")
    atom = _text(request.get("atom"), "atom")
    tier = _text(request.get("tier"), "tier")
    arm = request.get("arm")
    if arm is not None and not isinstance(arm, str):
        raise MagicDispatchError("invalid_request", "arm must be a string or null")
    on_unsupported = request.get("on_unsupported", "fold")
    if on_unsupported not in {"fold", "reject"}:
        raise MagicDispatchError("invalid_request", "on_unsupported must be fold or reject")

    components_raw = request.get("components")
    if not isinstance(components_raw, list) or not components_raw:
        raise MagicDispatchError("invalid_request", "components must be a non-empty array")
    components: list[dict[str, Any]] = []
    for index, item in enumerate(components_raw):
        if not isinstance(item, dict) or item.get("role") not in {"system", "user"} or not isinstance(item.get("text"), str):
            raise MagicDispatchError("invalid_request", f"components[{index}] must be a system/user text component")
        component = {"role": item["role"], "text": item["text"]}
        for key in ("template_digest", "stable_prefix_chars"):
            if key in item:
                component[key] = deepcopy(item[key])
        components.append(component)

    variants: list[dict[str, Any]] = []
    raw_variants = request.get("variants", [])
    if raw_variants is None:
        raw_variants = []
    if not isinstance(raw_variants, list):
        raise MagicDispatchError("invalid_request", "variants must be an array")
    for index, item in enumerate(raw_variants):
        if not isinstance(item, dict):
            raise MagicDispatchError("invalid_request", f"variants[{index}] must be an object")
        name = _text(item.get("name"), f"variants[{index}].name")
        if name == "default":
            raise MagicDispatchError("invalid_request", f"variants[{index}].name cannot be default")
        variant_arm = item.get("arm")
        if variant_arm is not None and (not isinstance(variant_arm, str) or not variant_arm):
            raise MagicDispatchError("invalid_request", f"variants[{index}].arm must be text or null")
        selector = item.get("for")
        if selector is not None and not isinstance(selector, dict):
            raise MagicDispatchError("invalid_request", f"variants[{index}].for must be an object or null")
        if not isinstance(item.get("text"), str):
            raise MagicDispatchError("invalid_request", f"variants[{index}].text must be string")
        variants.append({"name": name, "arm": variant_arm, "for": selector or {}, "text": item["text"]})

    config = _layered_tiers(service, request)
    if not config["tiers"] and not config["disabled"]:
        raise MagicDispatchError("unknown_tier", f"no candidate mapping was supplied for tier '{tier}'")
    candidates, chapter, walk_sources = _resolve_tier(config, tier, config["tier_fallthrough"])

    generation = request.get("generation")
    if not isinstance(generation, dict):
        generation = {}
    tools = request.get("tools")
    if not isinstance(tools, list):
        tools = []
    metadata = request.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    caller = request.get("caller")
    if not isinstance(caller, dict):
        caller = {}
    correlation_in = request.get("correlation")
    if not isinstance(correlation_in, dict):
        correlation_in = {}
    correlation = {
        "caller_trace_id": correlation_in.get("caller_trace_id") or request.get("caller_trace_id") or request.get("trace_id"),
        "magic_event_id": correlation_in.get("magic_event_id") or request.get("magic_event_id") or call_id,
    }
    identity = {k: request[k] for k in ("_llmkit_auth_client", "_llmkit_client_header") if k in request}
    return {
        "call_id": call_id, "atom": atom, "tier": tier, "arm": arm,
        "on_unsupported": on_unsupported, "components": components,
        "variants": variants, "candidates": candidates, "tier_walk": chapter,
        "tier_sources": config["sources"], "resolved_tier_sources": walk_sources,
        "generation": dict(generation), "tools": [dict(t) for t in tools if isinstance(t, dict)],
        "output_contract": dict(request.get("output_contract")) if isinstance(request.get("output_contract"), dict) else None,
        "metadata": dict(metadata), "caller": dict(caller), "correlation": correlation,
        "identity": identity, "tiers_config": config,
    }


def _layered_tiers(service: Any, request: dict[str, Any]) -> dict[str, Any]:
    base_env = getattr(service, "magic_environment", None)
    base_tiers = base_env.get("tiers") if isinstance(base_env, dict) and isinstance(base_env.get("tiers"), dict) else {}
    base_fallthrough = base_env.get("tier_fallthrough") if isinstance(base_env, dict) and isinstance(base_env.get("tier_fallthrough"), dict) else {}
    env = request.get("environment")
    env_tiers = env.get("tiers") if isinstance(env, dict) and isinstance(env.get("tiers"), dict) else {}
    env_fallthrough = env.get("tier_fallthrough") if isinstance(env, dict) and isinstance(env.get("tier_fallthrough"), dict) else {}
    req_tiers = request.get("tiers") if isinstance(request.get("tiers"), dict) else {}
    req_fallthrough = request.get("tier_fallthrough") if isinstance(request.get("tier_fallthrough"), dict) else {}
    tiers: dict[str, Any] = {}
    disabled: set[str] = set()
    sources: dict[str, str] = {}
    for source, mapping in (("environment", base_tiers), ("request_environment", env_tiers), ("request", req_tiers)):
        if not isinstance(mapping, dict):
            continue
        for name, value in mapping.items():
            if not isinstance(name, str) or not name:
                raise MagicDispatchError("invalid_environment", "tier names must be non-empty strings")
            if value is None or (isinstance(value, dict) and value.get("disabled") is True):
                tiers.pop(name, None)
                disabled.add(name)
                sources[name] = source
                continue
            if isinstance(value, dict) and value.get("inherit") is True:
                continue
            tiers[name] = deepcopy(value)
            disabled.discard(name)
            sources[name] = source
    fallthrough = {}
    for layer in (base_fallthrough, env_fallthrough, req_fallthrough):
        if isinstance(layer, dict):
            for key, value in layer.items():
                if isinstance(key, str) and isinstance(value, str):
                    fallthrough[key] = value
    return {"tiers": tiers, "disabled": disabled, "sources": sources, "tier_fallthrough": fallthrough}


def _entry_for_tier(config: dict[str, Any], name: str) -> tuple[dict[str, Any], str | None]:
    seen: set[str] = set()
    current = name
    alias_target: str | None = None
    while True:
        if current in seen:
            raise MagicDispatchError("tier_cycle", f"tier alias/fall-through contains a cycle at '{current}'")
        seen.add(current)
        if current in config["disabled"]:
            raise MagicDispatchError("tier_disabled", f"Tier '{current}' is disabled by the environment.")
        entry = config["tiers"].get(current)
        if entry is None:
            raise MagicDispatchError("unknown_tier", f"No llm-kit Magic tier named '{current}' is configured.")
        target = entry if isinstance(entry, str) else (entry.get("alias") if isinstance(entry, dict) and isinstance(entry.get("alias"), str) else None)
        if target is not None:
            alias_target = target
            current = target
            continue
        if isinstance(entry, dict):
            raw = entry.get("candidates", entry.get("bindings"))
            fallthrough = entry.get("fallthrough")
        else:
            raw = entry
            fallthrough = None
        if not isinstance(raw, list):
            raise MagicDispatchError("invalid_environment", f"tiers.{current} candidates must be an array")
        if fallthrough is not None and not isinstance(fallthrough, str):
            raise MagicDispatchError("invalid_environment", f"tier fall-through for '{current}' must be a string")
        return {"candidates": raw, "fallthrough": fallthrough}, alias_target


def _resolve_tier(config: dict[str, Any], tier: str, fallthrough: dict[str, Any]) -> tuple[list[CandidateRef], list[dict[str, Any]], dict[str, str]]:
    current: str | None = tier
    seen: set[str] = set()
    out: list[CandidateRef] = []
    observed: set[tuple[str, str]] = set()
    walk: list[dict[str, Any]] = []
    resolved_sources: dict[str, str] = {}
    while current:
        if current in seen:
            raise MagicDispatchError("tier_cycle", f"tier fall-through contains a cycle at '{current}'")
        seen.add(current)
        entry, alias = _entry_for_tier(config, current)
        source_name = config["sources"].get(current, "unknown")
        resolved_sources[current] = source_name
        raw = entry["candidates"]
        added = 0
        for index, item in enumerate(raw):
            ref = _candidate_from_entry(item, f"tiers.{current}[{index}]")
            key = (ref.endpoint_id, ref.model_id)
            if key in observed:
                continue
            observed.add(key)
            out.append(ref)
            added += 1
        next_tier = entry.get("fallthrough", fallthrough.get(current))
        if next_tier is not None and not isinstance(next_tier, str):
            raise MagicDispatchError("invalid_environment", f"tier fall-through for '{current}' must be a string")
        row = {"tier": current, "candidate_count": added, "next_tier": next_tier, "source": source_name}
        if alias:
            row["alias"] = alias
        walk.append(row)
        current = next_tier
    return out, walk, resolved_sources


def _candidate_from_entry(entry: Any, where: str) -> CandidateRef:
    endpoint_id = model_id = None
    if isinstance(entry, dict):
        endpoint_id = entry.get("endpoint_id", entry.get("endpoint"))
        model_id = entry.get("model_id", entry.get("model"))
        binding = entry.get("binding", entry.get("binding_id"))
        if binding is not None and (endpoint_id is None or model_id is None):
            entry = binding
        elif isinstance(endpoint_id, str) and isinstance(model_id, str) and endpoint_id and model_id:
            return CandidateRef(endpoint_id, model_id)
    if isinstance(entry, str) and ":" in entry:
        return _candidate_from_binding_text(entry, where)
    raise MagicDispatchError(
        "invalid_environment",
        f"{where} must use structured endpoint_id/model_id or model:endpoint text",
    )


def _candidate_from_binding_text(entry: str, where: str) -> CandidateRef:
    """Resolve ``model:endpoint`` without treating colons inside model ids as separators.

    Registered endpoint ids provide the unambiguous boundary. This preserves
    user-facing ``model:endpoint`` text while supporting local model ids such as
    ``qwen:32b:local`` when endpoint ``local`` exists. Structured bindings remain
    the preferred internal representation.
    """
    value = entry.strip()
    if ":" not in value:
        raise MagicDispatchError(
            "invalid_environment",
            f"{where} must name endpoint_id/model_id explicitly or model_id:endpoint_id",
        )
    endpoint_ids = sorted((endpoint.id for endpoint in get_endpoints()), key=len, reverse=True)
    for endpoint_id in endpoint_ids:
        suffix = f":{endpoint_id}"
        if value.endswith(suffix) and len(value) > len(suffix):
            return CandidateRef(endpoint_id, value[: -len(suffix)])
    for endpoint_id in endpoint_ids:
        prefix = f"{endpoint_id}:"
        if value.startswith(prefix) and len(value) > len(prefix):
            return CandidateRef(endpoint_id, value[len(prefix) :])
    left, right = value.split(":", 1)
    if not left or not right:
        raise MagicDispatchError(
            "invalid_environment", f"{where} must contain two non-empty identifiers"
        )
    try:
        get_endpoint(left)
        return CandidateRef(left, right)
    except KeyError:
        pass
    try:
        get_endpoint(right)
        return CandidateRef(right, left)
    except KeyError:
        # Keep the legacy endpoint:model interpretation for unresolvable text;
        # it will be reported as an unresolved candidate with its original form.
        return CandidateRef(left, right)


def _binding_facts(endpoint: Any, model: Any) -> dict[str, Any]:
    caps = direct_capabilities(endpoint, model)
    metadata = {}
    if model is not None:
        metadata.update(getattr(model, "metadata", {}) or {})
    metadata.update(getattr(endpoint, "metadata", {}) or {})
    system_channel = metadata.get("system_channel", True)
    family = (getattr(model, "metadata", {}) or {}).get("family") if model is not None else None
    family = family or metadata.get("family") or endpoint.provider_id
    model_caps = set(getattr(model, "capabilities", ()) or ())
    endpoint_caps = set(getattr(endpoint, "capabilities", ()) or ())
    thinking = bool(metadata.get("thinking")) or "reasoning" in model_caps or "reasoning" in endpoint_caps
    dialect = getattr(endpoint, "chat_dialect", None)
    return {
        "endpoint": endpoint.id, "endpoint_id": endpoint.id,
        "provider": endpoint.provider_id, "provider_id": endpoint.provider_id,
        "model": model.id if model is not None else None,
        "model_id": model.id if model is not None else None,
        "family": family,
        "system_channel": bool(system_channel),
        "thinking": thinking,
        "tools": bool(caps.get("tool_use")),
        "streaming": bool(caps.get("streaming")) or bool(getattr(endpoint, "requires_streaming", False)),
        "wire_format": endpoint.protocol,
        "dialect": dialect,
    }


def _select_variant(variants: list[dict[str, Any]], arm: str | None, facts: dict[str, Any]) -> dict[str, Any] | None:
    for variant in variants:
        if variant["arm"] != arm:
            continue
        selector = variant.get("for") or {}
        if all(key in facts and facts[key] == value for key, value in selector.items()):
            return variant
    return None


def _materialize(components: list[dict[str, Any]], variant: dict[str, Any] | None,
                 facts: dict[str, Any], on_unsupported: str) -> tuple[dict[str, Any], str | None]:
    copied = [dict(c) for c in components]
    if variant is not None:
        user_index = next((i for i in range(len(copied) - 1, -1, -1) if copied[i]["role"] == "user"), None)
        if user_index is None:
            copied.append({"role": "user", "text": variant["text"]})
        else:
            copied[user_index]["text"] = variant["text"]
    systems = [c for c in copied if c["role"] == "system"]
    users = [c for c in copied if c["role"] == "user"]
    if systems and not facts.get("system_channel", True):
        if on_unsupported == "reject":
            return {}, "binding has no native system channel and on_unsupported is reject"
        prefix = "\n\n".join(c["text"] for c in systems)
        user_text = "\n\n".join(c["text"] for c in users)
        messages = [{"role": "user", "content": prefix + ("\n\n" + user_text if user_text else "")}]
        placement = "folded_to_user_prefix"
    else:
        messages = [{"role": c["role"], "content": c["text"]} for c in copied]
        placement = "native_system" if systems else "user_only"
    return {"messages": messages, "placement": placement}, None


def _context_overflow(model: Any, messages: list[dict[str, Any]], generation: dict[str, Any]) -> dict[str, Any] | None:
    if model is None or getattr(model, "context_window_tokens", None) is None:
        return None
    tokens = sum(count_tokens(str(m.get("content", ""))) for m in messages)
    reserve = generation.get("max_tokens", generation.get("max_output_tokens", 0))
    if not isinstance(reserve, int) or isinstance(reserve, bool) or reserve < 0:
        reserve = 0
    limit = int(model.context_window_tokens)
    if tokens + reserve > limit:
        return {"type": "context_overflow", "measured": tokens, "reserve": reserve, "limit": limit,
                "detail": f"estimated prompt tokens ({tokens}) plus reserve ({reserve}) exceed limit ({limit})"}
    return None


def _safe_endpoint(endpoint_id: str) -> Any | None:
    try:
        return get_endpoint(endpoint_id)
    except KeyError:
        return None


def _unresolved(ref: CandidateRef, endpoint: Any | None) -> dict[str, Any]:
    field = "endpoint.endpoint_id" if endpoint is None else "endpoint.model_id"
    return _skip(ref, {"type": "capability_conflict", "conflicts": [field],
                       "detail": f"Unresolved binding {ref.endpoint_id}:{ref.model_id}"})


def _skip(ref: CandidateRef, reason: dict[str, Any], variant: dict[str, Any] | None = None,
          placement: str | None = None) -> dict[str, Any]:
    row = {"endpoint_id": ref.endpoint_id, "model_id": ref.model_id,
           "outcome": "skipped", "reason": deepcopy(reason)}
    if variant is not None:
        row["variant"] = variant["name"]
    if placement:
        row["placement"] = placement
    return row


def _selected(ref: CandidateRef, variant: dict[str, Any] | None, placement: str) -> dict[str, Any]:
    row = {"endpoint_id": ref.endpoint_id, "model_id": ref.model_id, "outcome": "selected", "placement": placement}
    if variant is not None:
        row["variant"] = variant["name"]
    return row


def _fallback_reason(envelope: dict[str, Any]) -> dict[str, Any] | None:
    error = envelope.get("error") if isinstance(envelope, dict) else None
    if not isinstance(error, dict):
        return None
    error_type = error.get("type")
    source = error.get("source")
    attempts = envelope.get("attempts") if isinstance(envelope.get("attempts"), list) else []
    if error_type == "rate_limit":
        return {"type": "cooldown" if any(isinstance(a, dict) and a.get("rotation_reason") == "cooldown" for a in attempts)
                else "quota_exhausted", "details": {"error_type": error_type}, "provider_error": deepcopy(error)}
    if source == "llmkit" and error_type in {"unknown", "budget_exceeded_service", "auth_failure", "model_not_found"}:
        return {"type": "pre_provider", "details": {"error_type": error_type, "reason": error.get("safe_message")}}
    return None


def _project(plan: dict[str, Any], execute_receipt: dict[str, Any], variant: dict[str, Any] | None,
             placement: str | None, ledger: list[dict[str, Any]]) -> dict[str, Any]:
    receipt = deepcopy(execute_receipt)
    original_request_id = receipt.get("request_id")
    if original_request_id is not None and original_request_id != plan["call_id"]:
        receipt["ok"] = False
        receipt["error"] = {"type": "correlation_mismatch", "source": "llmkit",
                            "safe_message": "Execution receipt request_id does not match the Magic call_id.",
                            "expected": plan["call_id"], "actual": original_request_id}
        return {"ok": False, "call_id": plan["call_id"], "error": "correlation_mismatch", "receipt": receipt}
    receipt["request_id"] = plan["call_id"]
    ledger_rows = deepcopy(receipt.get("candidates") if isinstance(receipt.get("candidates"), list) else ledger)
    receipt["pair_ledger"] = ledger_rows
    receipt["provider_identity"] = {"binding": receipt.get("selected_binding"),
                                    "registry_revision": receipt.get("registry_revision")}
    receipt["usage"] = _usage(receipt.get("usage"))
    receipt["magic"] = {"schema": MAGIC_DISPATCH_SCHEMA, "atom": plan["atom"], "tier": plan["tier"],
                        "arm": plan["arm"], "variant": variant["name"] if variant else None,
                        "placement": placement, "tier_walk": deepcopy(plan["tier_walk"]),
                        "tier_sources": deepcopy(plan.get("resolved_tier_sources", {}))}
    if receipt.get("ok") is True:
        response = receipt.get("response") if isinstance(receipt.get("response"), dict) else {}
        text = response.get("content")
        if not isinstance(text, str) or not text:
            receipt["provider_ok"] = True
            receipt["ok"] = False
            receipt["error"] = {"type": "empty_fulfillment", "source": "llmkit",
                                "safe_message": "Selected provider returned no usable text.",
                                "retryability": "not_retryable"}
            return {"ok": False, "call_id": plan["call_id"], "error": "empty_fulfillment", "receipt": receipt}
        return {"ok": True, "call_id": plan["call_id"], "text": text, "receipt": receipt}
    error = receipt.get("error") if isinstance(receipt.get("error"), dict) else {}
    kind = error.get("type") if isinstance(error.get("type"), str) else "dispatch_failed"
    return {"ok": False, "call_id": plan["call_id"], "error": kind, "receipt": receipt}


def _usage(raw: Any) -> dict[str, Any]:
    usage = deepcopy(raw) if isinstance(raw, dict) else {}
    if "input_tokens" not in usage and "output_tokens" not in usage:
        exact = False
    else:
        exact = all(type(usage.get(k)) is int and usage.get(k) >= 0 for k in ("input_tokens", "output_tokens"))
    usage["status"] = "exact" if exact else "unknown"
    return usage


def _failure(call_id: Any, request: Any, error: MagicDispatchError) -> dict[str, Any]:
    request_id = call_id if isinstance(call_id, str) and call_id else "magic_invalid_request"
    atom = request.get("atom") if isinstance(request, dict) else None
    tier = request.get("tier") if isinstance(request, dict) else None
    receipt = {
        "ok": False, "schema_version": 1, "request_id": request_id,
        "selected_binding": None, "candidates": [],
        "pair_ledger": [{"outcome": "rejected", "reason": {"type": error.kind, "detail": error.detail}}],
        "provider_attempts": [], "provider_identity": {"status": "not_selected"},
        "usage": {"status": "unknown"},
        "magic": {"schema": MAGIC_DISPATCH_SCHEMA, "atom": atom, "tier": tier},
        "error": {"type": error.kind, "source": "llmkit", "retryability": "not_retryable",
                  "safe_message": error.detail, "details": error.details},
    }
    return {"ok": False, "call_id": request_id, "error": error.kind, "receipt": receipt}


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise MagicDispatchError("invalid_request", f"{field} must be non-empty text")
    return value


def model_context(model: Any) -> dict[str, Any]:
    return {
        "context_window_tokens": getattr(model, "context_window_tokens", None),
        "max_output_tokens": getattr(model, "max_output_tokens", None),
    }
