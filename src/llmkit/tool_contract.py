# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dispatch bindings and independent verification of final function declarations."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .errors import PreDispatchValidationError
from .tools_ir import to_canonical_tools


@dataclass(frozen=True)
class TransportBinding:
    attribute: str
    wire: str


# Used by both dispatch and wire conformance. DeepSeek is an OpenAI chat
# dialect with an additional endpoint-wide strict_tools switch.
TRANSPORTS = {
    "openai-chat": TransportBinding("openai_transport", "chat"),
    "anthropic-messages": TransportBinding("anthropic_transport", "messages"),
    "gemini-decisions": TransportBinding("gemini_transport", "decisions"),
    "gemini-direct-rest": TransportBinding("gemini_transport", "gemini"),
    "codex-responses": TransportBinding("codex_transport", "responses"),
    "xai-responses": TransportBinding("xai_transport", "responses"),
    "antigravity-acp": TransportBinding("antigravity_transport", "antigravity"),
    "google-interactions": TransportBinding("google_interactions_transport", "google_interactions"),
}


def _reject(reason: str) -> None:
    # Do not log schemas, credentials, argument values or user text.
    raise PreDispatchValidationError("Tool contract mismatch: " + reason)


def _same(left: Any, right: Any) -> bool:
    # Compare JSON types too (in Python True == 1).
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def _choice(wire: str, choice: Any) -> Any:
    if choice is None:
        return None
    if isinstance(choice, dict):
        if wire == "gemini":
            for key in ("functionCallingConfig", "function_calling_config"):
                if key in choice:
                    return {"functionCallingConfig": choice[key]}
        if choice.get("type") == "function" and isinstance(choice.get("function"), dict):
            choice = choice["function"].get("name")
        else:
            return choice
    if not isinstance(choice, str) or not choice:
        _reject("invalid tool choice")
    if choice == "any":
        choice = "required"
    named = choice not in ("auto", "required", "none")
    if wire == "gemini":
        if named:
            config = {"mode": "ANY", "allowedFunctionNames": [choice]}
        else:
            config = {"mode": "ANY" if choice == "required" else choice.upper()}
        return {"functionCallingConfig": config}
    if wire == "messages":
        if named:
            return {"type": "tool", "name": choice}
        return {"type": "any" if choice == "required" else choice}
    if named and wire == "responses":
        return {"type": "function", "name": choice}
    if named and wire == "chat":
        return {"type": "function", "function": {"name": choice}}
    return choice


def verify_wire_tools(endpoint: Any, request: Any, body: dict[str, Any]) -> None:
    """Check the final body after passthrough options and provider adjustments."""
    if not request.tools:
        return
    binding = TRANSPORTS.get(endpoint.protocol)
    if not binding or binding.wire not in {"chat", "messages", "responses", "gemini"}:
        _reject("no tool contract for protocol")
    wire = binding.wire
    for tool in request.tools:
        if not isinstance(tool, dict):
            _reject("invalid descriptor")
        # A canonical descriptor cannot fall back to a newly invented schema.
        # Direct users of formatters may still provide OpenAI-shaped definitions.
        if not isinstance(tool.get("input_schema"), dict):
            fn = tool.get("function", tool)
            if not isinstance(fn, dict) or not isinstance(fn.get("parameters"), dict):
                _reject("missing canonical input_schema")
    expected = to_canonical_tools(request.tools)
    actual = body.get("tools")
    if not isinstance(actual, list):
        _reject("missing declarations")
    if wire == "gemini":
        if len(actual) != 1 or not isinstance(actual[0], dict):
            _reject("Gemini declaration envelope")
        actual = actual[0].get("function_declarations", actual[0].get("functionDeclarations"))
    if not isinstance(actual, list) or len(actual) != len(expected):
        _reject("declaration count")
    strict_all = wire == "chat" and endpoint.chat_dialect == "deepseek" and bool(
        request.extra_body.get("strict_tools")
    )
    for n, (source, item) in enumerate(zip(expected, actual)):
        if not isinstance(item, dict):
            _reject(f"declaration {n} is not an object")
        if wire in ("chat", "responses") and item.get("type") != "function":
            _reject(f"declaration {n} is not a function")
        if wire == "chat":
            item = item.get("function")
        if not isinstance(item, dict) or item.get("name") != source["name"]:
            _reject(f"identity or order at position {n}")
        if item.get("description", "") != source["description"]:
            _reject(f"description at position {n}")
        schema = item.get("input_schema" if wire == "messages" else "parameters")
        if not _same(schema, source["input_schema"]):
            _reject(f"input schema at position {n}")
        if "strict" in source and item.get("strict") is not source["strict"]:
            _reject(f"explicit strictness not represented at position {n}")
        if "strict" not in source and item.get("strict") is not (True if strict_all else None):
            _reject(f"unexpected strictness at position {n}")
    choice = _choice(wire, request.tool_choice)
    received = body.get("toolConfig" if wire == "gemini" else "tool_choice")
    if choice is None and wire in ("responses", "chat") and received == "auto":
        return
    if not _same(received, choice):
        _reject("tool choice")
