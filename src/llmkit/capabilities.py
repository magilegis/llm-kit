# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model-endpoint capability records with evidence."""

from __future__ import annotations

import os
from typing import Any

from llmkit.types import EndpointModel, ProviderEndpoint

REGISTRY_SOURCE_REF = "src/llmkit/gateway/registry.py"
# Evidence-reference string embedded in capability records. Neutral default for
# public release; deployments can point this at their own attachment-sprint
# report via LLMKIT_ATTACHMENT_SOURCE_REF.
ATTACHMENT_SOURCE_REF = os.environ.get(
    "LLMKIT_ATTACHMENT_SOURCE_REF",
    "docs/llmkit-attachment-sprint-report.md",
)


def capability_record(endpoint: ProviderEndpoint, model_id: str) -> dict[str, Any]:
    """Build a v2 capability record for one configured model endpoint."""
    model = endpoint.model_by_id(model_id)
    direct = direct_capabilities(endpoint, model)
    evidence = capability_evidence(endpoint, model_id, model, direct)
    return {
        "schema_version": 1,
        "endpoint_id": endpoint.id,
        "provider_id": endpoint.provider_id,
        "model_id": model_id,
        "model_endpoint_id": f"{endpoint.id}:{model_id}",
        "direct": direct,
        "evidence": evidence,
    }


def completion_capabilities(endpoint: ProviderEndpoint, model_id: str) -> dict[str, Any]:
    """Build the compact capability block embedded in completion responses."""
    record = capability_record(endpoint, model_id)
    return {
        "direct": record["direct"],
        "evidence": {
            key: value
            for key, value in record["evidence"].items()
            if key
            in {
                "source",
                "confidence",
                "capability_scope",
                "direct_image_input",
                "direct_image_output",
            }
        },
    }


def direct_capabilities(endpoint: ProviderEndpoint, model: EndpointModel | None) -> dict[str, bool]:
    model_caps = set(model.capabilities if model is not None else ())
    endpoint_caps = set(endpoint.capabilities)

    # Capabilities are endpoint-level. Unknown custom models are deliberately
    # conservative even when a provider-wide endpoint advertises broad support.
    if model is None:
        model_caps = set()

    image_input = "vision" in model_caps
    if endpoint.provider_id == "minimax" and (model is None or model.id != "MiniMax-M3"):
        # MiniMax Anthropic docs expose image input for M3 only among configured
        # MiniMax models; video remains deferred because v2 has no video_input flag.
        image_input = False

    json_mode = "json" in model_caps
    if endpoint.provider_id == "minimax" and "json" in endpoint_caps:
        json_mode = True

    return {
        "text_input": "text_input" in model_caps or "chat" in model_caps or "chat" in endpoint_caps,
        "image_input": image_input,
        "image_output": _image_output(endpoint, model),
        "tool_use": "tool_use" in model_caps or "tool_use" in endpoint_caps,
        "streaming": "streaming" in model_caps or "streaming" in endpoint_caps,
        "json_mode": json_mode,
    }


def _image_output(endpoint: ProviderEndpoint, model: EndpointModel | None) -> bool:
    """Whether this model-endpoint can emit generated image content.

    Additive Phase-A flag (see docs/reviews/2026-07-21-capability-evolution.md
    §1.2 / §2). Derived exactly like the existing direct capabilities, from the
    registry's declared ``output_modalities`` set — an image-generation model is
    one whose ``output_modalities`` lists ``image``. No currently-registered
    model declares that (every configured model is text-output), so this reads
    ``False`` everywhere until an image-generation row is added to the registry.
    A dedicated images endpoint may also advertise it at the endpoint level.
    """
    model_modalities = (
        model.metadata.get("output_modalities", ()) if model is not None else ()
    )
    endpoint_modalities = endpoint.metadata.get("output_modalities", ())
    if isinstance(model_modalities, (list, tuple)) and "image" in model_modalities:
        return True
    if isinstance(endpoint_modalities, (list, tuple)) and "image" in endpoint_modalities:
        return True
    return False


def capability_evidence(
    endpoint: ProviderEndpoint,
    model_id: str,
    model: EndpointModel | None,
    direct: dict[str, bool],
) -> dict[str, Any]:
    source_refs = [REGISTRY_SOURCE_REF]
    if endpoint.provider_id in {"dashscope", "moonshot", "minimax"}:
        source_refs.insert(0, ATTACHMENT_SOURCE_REF)

    confidence = "configured_verified" if model is not None else "unknown"
    source = "llmkit_registry"
    evidence: dict[str, Any] = {
        "source": source,
        "confidence": confidence,
        "capability_scope": "configured_model_endpoint",
        "direct_image_input": direct["image_input"],
        "direct_image_output": direct["image_output"],
        "source_refs": source_refs,
    }

    if endpoint.provider_id == "minimax" and model_id.startswith("MiniMax-M2"):
        evidence["source"] = "llmkit_registry_and_attachment_sprint"
        evidence["negative_evidence"] = [
            (
                "MiniMax M2.x text/chat APIs do not accept image/document input "
                "in the configured endpoints."
            )
        ]

    if model is None:
        evidence["negative_evidence"] = [
            (
                "No configured model-endpoint record exists for this custom model; "
                "llmkit does not infer direct capabilities from provider-wide marketing."
            )
        ]

    return evidence
