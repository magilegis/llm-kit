# SPDX-License-Identifier: AGPL-3.0-or-later
"""Canonical, provider-neutral tool intermediate representation (IR).

Magic callers describe tools once, in a single provider-neutral shape, and the
llm-kit normalizes every accepted dialect to that shape at the request-parse
boundary. Downstream, ``CompletionRequest.tools`` is *always* canonical, so each
transport maps FROM canonical TO its native wire dialect and no caller ever has
to know provider-specific tool encodings.

Canonical tool descriptor::

    {
        "name": str,                 # required, non-empty
        "description": str,          # normalized to "" when unspecified
        "input_schema": {...},       # JSON Schema object; defaulted when absent
        "strict": bool,              # OPTIONAL, additive; carried through if present
    }

This is the Anthropic-ish ``input_schema`` form. The provider-specific
wire representation is checked against the normalized schema at dispatch.

Accepted INPUT dialects (all normalized to the canonical shape):

* Canonical / Anthropic-ish ``{"name", "description"?, "input_schema"}``
  -> validated passthrough.
* OpenAI function-wrapped ``{"type": "function", "function": {"name",
  "description"?, "parameters"?}}`` -> extracted.
* Bare ``{"name", "parameters"?}`` -> ``parameters`` promoted to ``input_schema``.

Anything from which a tool name cannot be recovered raises ``ValueError`` so the
request fails at the parse boundary rather than mid-provider (this is where the
"``input_schema`` reached an OpenAI route" class of incident dies).

Tool CHOICE stays provider-neutral too: the trivial neutral forms
("auto"/"required"/"none"/{name: ...}) are passed through unchanged because each
transport already maps them cleanly to its native config
(``_anthropic_tool_choice``, ``_gemini_tool_config``, codex/openai passthrough).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "to_canonical_tool",
    "to_canonical_tools",
    "canonical_tool_choice",
    "default_input_schema",
]


def default_input_schema() -> dict[str, Any]:
    """Sensible default JSON Schema for a tool that declares no parameters.

    Matches the empty-object schema the transports synthesize for parameterless
    tools (e.g. codex ``{"type": "object", "properties": {}}``).
    """

    return {"type": "object", "properties": {}}


def _clean_description(value: Any) -> str:
    """Normalize a tool description to a string (empty when unspecified).

    Every transport formatter coerces descriptions with ``str(x or "")``; doing
    it once here keeps the canonical descriptor consistent and guarantees the
    downstream wire output is unchanged.
    """

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


_UNSET = object()

def _clean_input_schema(value: Any) -> dict[str, Any]:
    """Only an omitted parameter schema can default to an empty object."""

    if isinstance(value, dict):
        return value
    if value is not _UNSET:
        raise ValueError("tool schema must be a JSON object")
    return default_input_schema()


def _carry_strict(target: dict[str, Any], *sources: dict[str, Any]) -> None:
    """Carry an optional additive ``strict`` flag from the first source that sets it."""

    for source in sources:
        if isinstance(source, dict) and source.get("strict") is not None:
            if type(source["strict"]) is not bool:
                raise ValueError("tool strictness must be boolean")
            target["strict"] = source["strict"]
            return


def to_canonical_tool(raw: Any) -> dict[str, Any]:
    """Normalize a single tool descriptor (any accepted dialect) to canonical form.

    Raises ``ValueError`` for anything from which a tool name cannot be
    recovered, so invalid descriptors fail at the parse boundary.
    """

    if not isinstance(raw, dict):
        raise ValueError(
            f"invalid tool descriptor: expected an object, got {type(raw).__name__}"
        )

    # OpenAI function-wrapped form: {"type": "function", "function": {...}}.
    # Recognized whenever a "function" object is present and the descriptor is
    # not itself already canonical (no top-level input_schema).
    function = raw.get("function")
    if isinstance(function, dict) and "input_schema" not in raw:
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(
                "invalid tool descriptor: function.name must be a non-empty string"
            )
        canonical = {
            "name": name,
            "description": _clean_description(function.get("description")),
            "input_schema": _clean_input_schema(function.get("parameters", _UNSET)),
        }
        _carry_strict(canonical, function, raw)
        return canonical

    # Canonical / Anthropic-ish form, or bare {"name", "parameters"}.
    name = raw.get("name")
    if isinstance(name, str) and name:
        schema = raw.get("input_schema", _UNSET)
        if schema is _UNSET:
            # Bare form promotes "parameters" to the canonical "input_schema".
            schema = raw.get("parameters", _UNSET)
        canonical = {
            "name": name,
            "description": _clean_description(raw.get("description")),
            "input_schema": _clean_input_schema(schema),
        }
        _carry_strict(canonical, raw)
        return canonical

    raise ValueError(
        "invalid tool descriptor: could not resolve a tool name from "
        f"keys {sorted(raw.keys())!r}"
    )


def to_canonical_tools(tools: Any) -> tuple[dict[str, Any], ...]:
    """Normalize a sequence of tool descriptors, order-preserving.

    Callers pass an empty sequence or None for no tools. Each element
    is normalized via :func:`to_canonical_tool`; invalid
    descriptors propagate their ``ValueError``.
    """

    if tools is None:
        return ()
    if not isinstance(tools, (list, tuple)):
        raise ValueError("tools must be a sequence")
    return tuple(to_canonical_tool(tool) for tool in tools)


def canonical_tool_choice(choice: Any) -> str | dict[str, Any] | None:
    """Pass through the provider-neutral tool_choice forms unchanged.

    The neutral vocabulary is the trivial one every transport already maps:
    the strings ``"auto"``/``"required"``/``"none"`` (and provider synonyms
    like ``"any"``), a bare tool-name string, or an object selecting a tool.
    Mapping to native config is owned by each transport
    (``_anthropic_tool_choice``, ``_gemini_tool_config``, codex/openai
    passthrough), so this is deliberately a light neutral validator rather than
    a translator.
    """

    if choice is None:
        return None
    if isinstance(choice, (str, dict)):
        return choice
    raise ValueError(
        "invalid tool_choice: expected a string or object, got "
        f"{type(choice).__name__}"
    )
