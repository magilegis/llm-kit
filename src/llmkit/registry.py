# SPDX-License-Identifier: AGPL-3.0-or-later
"""Static provider and endpoint registry for llmkit's LLMKit surface.

Declare-once model layer
========================

A model's identity, capabilities, pricing and behavior flags are declared
**once per provider** in :data:`PROVIDER_MODELS`. Endpoint rows then *reference*
that declaration through :func:`_models`, overriding only the fields that
genuinely differ on that endpoint (a smaller context window on a coding plan, a
CN-currency price, a trimmed capability list, ...). Everything a reference does
not override is inherited from the single declaration -- crucially the pricing,
so a model priced once is priced on every twin endpoint automatically.

How to add a model
------------------

1. Add (or reuse) a declaration under ``PROVIDER_MODELS[provider_id]``::

       "glm-6": ModelDecl(
           display_name="GLM-6",
           context=200_000,
           max_output=131_072,
           default_output=8_192,
           capabilities=("chat", "reasoning", "tool_use", "json"),
           pricing=_pricing(input=1.4, output=4.4, cached_input=0.26,
                            source_url=GLM_52_PRICING_URL),
       )

2. Reference it from each endpoint that exposes it. A bare name inherits the
   declaration verbatim; ``_ref(name, **overrides)`` overrides just what differs::

       models=_models("glm", "glm-6", _ref("glm-6", context=128_000)),

3. ``default_model`` stays a per-endpoint field on the ``ProviderEndpoint`` --
   it is a routing choice, not a model property, so it is never inherited.

Worked counter-example (GLM-5.2)
--------------------------------

Before this layer, shipping GLM-5.2 meant hand-writing **6 near-identical
``_model(...)`` rows** (one per regional x wire-format twin endpoint) plus 4
``default_model`` flips -- and three of those six rows were silently left
*unpriced*, which the consistency lint flagged as pricing drift. With the
declare-once layer it is **1 ``ModelDecl`` declaration + 6 one-token references**
(``"glm-5.2"`` inside each endpoint's ``_models(...)`` call); pricing is
inherited by construction, so the three formerly-unpriced twins are priced
automatically and the drift is impossible to reintroduce by omission.

Intentional price divergence
----------------------------

When a twin genuinely bills differently (e.g. a CN endpoint quoting CNY where the
global endpoint quotes USD), override ``pricing`` explicitly on that reference AND
record the pair in :data:`INTENTIONAL_PRICE_OVERRIDES` so the consistency lint
treats it as an operator-signed-off override (INFO) rather than accidental drift
(ERROR).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

from llmkit.codex_auth import CODEX_ACCOUNT_SETTING_ID, CODEX_AUTH_SETTING_ID
from llmkit.registry_overrides import apply_registry_overrides
from llmkit.worker_health import gate_worker
from llmkit.types import (
    AuthSecretRef,
    BudgetPolicy,
    EndpointModel,
    PricingMetadata,
    ProviderEndpoint,
)
from llmkit.xai_auth import XAI_AUTH_SETTING_ID

LAST_VERIFIED_ON = "2026-04-22"
DEEPSEEK_V4_VERIFIED_ON = "2026-05-02"
GEMINI_DIRECT_REST_VERIFIED_ON = "2026-05-06"
OPENAI_CODEX_VERIFIED_ON = "2026-05-13"
XAI_OAUTH_VERIFIED_ON = "2026-07-30"
CURRENT_INVENTORY_VERIFIED_ON = "2026-08-28"
GLM_52_DOC_URL = "https://docs.z.ai/guides/llm/glm-5.2"
GLM_52_PRICING_URL = "https://docs.z.ai/guides/overview/pricing"
GLM_52_CAPABILITIES = ("chat", "json", "reasoning", "streaming", "tool_use")

# Frequently-reused pricing source URLs.
_DEEPSEEK_PRICING_URL = "https://api-docs.deepseek.com/quick_start/pricing/"
_MOONSHOT_PRICING_URL = "https://platform.moonshot.ai/"
_MINIMAX_PRICING_URL = (
    "https://platform.minimax.io/docs/api-reference/anthropic-api-compatible-cache"
)
_GROQ_PRICING_URL = "https://console.groq.com/docs/models"
_CEREBRAS_PRICING_URL = "https://inference-docs.cerebras.ai/support/pricing"
_GLM_CN_AIR_PRICING_URL = "https://docs.bigmodel.cn/cn/guide/models/text/glm-4.5"
_CODEX_MODEL_METADATA = {"source": "~/.codex/models_cache.json"}

DEEPSEEK_V4_CAPABILITIES = {
    "thinking": {
        "supported": True,
        "default": "enabled",
        "modes": ["enabled", "disabled"],
        "reasoning_effort": ["high", "max"],
        "effort_mapping": {"low": "high", "medium": "high", "xhigh": "max"},
        "ignored_when_enabled": [
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
        ],
        "incompatible_when_enabled": ["logprobs", "top_logprobs", "fim"],
    },
    "cache": {
        "type": "automatic_prefix",
        "granularity_tokens": 64,
        "usage_fields": ["prompt_cache_hit_tokens", "prompt_cache_miss_tokens"],
    },
    "beta": {
        "fim": {"supported": True, "max_output_tokens": 4096, "thinking": "disabled_only"},
        "prefix_completion": {"supported": True, "requires_last_assistant_prefix": True},
        "strict_tools": {"supported": True, "max_tools": 128},
    },
    "limits": {"max_tools": 128, "max_stop_sequences": 16},
    "json_mode": {"supported": True, "incompatible_with": ["tools"]},
}


def _deepseek_v4_metadata(*, default: str = "enabled", **extra: object) -> dict[str, object]:
    metadata = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in DEEPSEEK_V4_CAPABILITIES.items()
    }
    metadata["thinking"] = {**metadata["thinking"], "default": default}  # type: ignore[index]
    metadata.update(extra)
    return metadata


_DEFAULT_BUDGET = BudgetPolicy(
    mode="warn",
    notes=(
        "No hard budget is enforced until a endpoint-level override is configured via "
        "environment variables or ~/.llmkit/budgets.json."
    ),
)

_SETTING_ENV_CANDIDATES: dict[str, tuple[str, ...]] = {
    "deepseek_api_key": ("DEEPSEEK_API_KEY",),
    "moonshot_api_key_intl": ("MOONSHOT_API_KEY", "MOONSHOT_API_KEY_INTL"),
    "moonshot_api_key_cn": ("MOONSHOT_API_KEY_CN",),
    "dashscope_api_key_cn": (
        "DASHSCOPE_API_KEY_CN",
        "BAILIAN_API_KEY_CN",
        "DASHSCOPE_API_KEY",
        "ALIBABACLOUDKEY",
    ),
    "dashscope_api_key_intl": (
        "DASHSCOPE_API_KEY_INTL",
        "BAILIAN_API_KEY_INTL",
        "ALIBABACLOUDSIGNAPORE",
        "ALIBABACLOUDKEY",
    ),
    "dashscope_api_key_us": ("DASHSCOPE_API_KEY_US", "BAILIAN_API_KEY_US"),
    "openrouter_api_key": ("OPENROUTER_API_KEY",),
    "openrouter_http_referer": ("OPENROUTER_HTTP_REFERER", "HTTP_REFERER"),
    "openrouter_title": ("OPENROUTER_TITLE", "X_OPENROUTER_TITLE", "LLMKIT_GATEWAY_TITLE"),
    "zai_api_key": ("ZAI_API_KEY",),
    "zai_coding_api_key": ("ZAI_CODING_API_KEY", "ZAI_API_KEY"),
    "glm_api_key_cn": ("GLM_API_KEY", "BIGMODEL_API_KEY", "ZAI_API_KEY"),
    "glm_coding_api_key_cn": ("GLM_CODING_API_KEY", "GLM_API_KEY", "BIGMODEL_API_KEY"),
    "minimax_api_key_global": ("MINIMAX_API_KEY", "MINIMAX_API_KEY_GLOBAL"),
    "minimax_api_key_cn": ("MINIMAX_API_KEY_CN",),
    "groq_api_key": ("GROQ_API_KEY",),
    "huihui_hyperai_api_key": ("HUIHUI_HYPERAI_API_KEY",),
    "orca_local_api_key": ("ORCA_LOCAL_API_KEY",),
    "cerebras_api_key": ("CEREBRAS_API_KEY",),
    "gemini_api_key": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "gemini_api_key_free_1": ("GEMINI_API_KEY_FREE_1", "GOOGLE_API_KEY_FREE_1"),
    "gemini_api_key_free_2": ("GEMINI_API_KEY_FREE_2", "GOOGLE_API_KEY_FREE_2"),
    "gemini_api_key_paid": ("GEMINI_API_KEY_PAID", "GOOGLE_API_KEY_PAID"),
    CODEX_AUTH_SETTING_ID: (),
    CODEX_ACCOUNT_SETTING_ID: (),
    XAI_AUTH_SETTING_ID: (),
    "antigravity_cli_oauth_access_token": (),
    "anthropic_oauth_access_token": ("ANTHROPIC_API_KEY",),
    "google_ai_ultra_oauth_access_token": (),
    "github_copilot_oauth_access_token": ("COPILOT_GITHUB_TOKEN",),
    "cursor_oauth_access_token": ("CURSOR_ACCESS_TOKEN",),
    "devin_oauth_access_token": ("DEVIN_API_KEY",),
    "kiro_oauth_access_token": ("KIRO_API_KEY",),
    "zai_coding_oauth_access_token": (),
    "kimi_code_global_oauth_access_token": ("KIMI_CODE_GLOBAL_API_KEY",),
    "kimi_code_oauth_access_token": ("KIMI_API_KEY", "KIMI_CODE_API_KEY"),
    "alibaba_coding_plan_api_key": ("ALIBABA_CODING_PLAN_API_KEY",),
    "alibaba_coding_plan_cn_api_key": ("ALIBABA_CODING_PLAN_CN_API_KEY",),
    "alibaba_token_plan_api_key": ("ALIBABA_TOKEN_PLAN_API_KEY", "BAILIAN_TOKEN_PLAN_API_KEY"),
    "alibaba_token_plan_cn_api_key": ("ALIBABA_TOKEN_PLAN_CN_API_KEY", "BAILIAN_TOKEN_PLAN_CN_API_KEY"),
    "qwen_portal_api_key": ("QWEN_OAUTH_TOKEN", "QWEN_PORTAL_API_KEY"),
    "qianfan_api_key": ("QIANFAN_API_KEY",),
    "siliconflow_api_key": ("SILICONFLOW_API_KEY",),
    "siliconflow_cn_api_key": ("SILICONFLOW_CN_API_KEY",),
    "stepfun_api_key": ("STEPFUN_API_KEY",),
    "xiaomi_api_key": ("XIAOMI_API_KEY",),
    "xiaomi_token_plan_sgp_api_key": ("XIAOMI_TOKEN_PLAN_SGP_API_KEY",),
    "xiaomi_token_plan_ams_api_key": ("XIAOMI_TOKEN_PLAN_AMS_API_KEY",),
    "xiaomi_token_plan_cn_api_key": ("XIAOMI_TOKEN_PLAN_CN_API_KEY",),
    "minimax_code_api_key": ("MINIMAX_CODE_API_KEY",),
    "minimax_code_cn_api_key": ("MINIMAX_CODE_CN_API_KEY",),
    "hunyuan_api_key": ("HUNYUAN_API_KEY", "TENCENT_HUNYUAN_API_KEY"),
    "ark_api_key": ("ARK_API_KEY", "VOLCENGINE_API_KEY", "DOUBAO_API_KEY", "BYTEDANCE_ARK_API_KEY"),
    "zenmux_api_key": ("ZENMUX_API_KEY",),
}


def list_setting_env_candidates(setting_id: str) -> tuple[str, ...]:
    """Return environment-variable candidates for a runtime setting."""
    return _SETTING_ENV_CANDIDATES.get(setting_id, ())


def _pricing(
    *,
    currency: str = "USD",
    input: float | None = None,
    output: float | None = None,
    cached_input: float | None = None,
    cache_write: float | None = None,
    request: float | None = None,
    image: float | None = None,
    notes: str | None = None,
    source_url: str | None = None,
) -> PricingMetadata:
    return PricingMetadata(
        currency=currency,
        input=input,
        output=output,
        cached_input=cached_input,
        cache_write=cache_write,
        request=request,
        image=image,
        notes=notes,
        source_url=source_url,
    )


def _model(
    model_id: str,
    display_name: str,
    *,
    context: int | None = None,
    max_output: int | None = None,
    default_output: int | None = None,
    capabilities: Iterable[str] = (),
    pricing: PricingMetadata | None = None,
    virtual_pricing: PricingMetadata | None = None,
    notes: str | None = None,
    metadata: dict[str, object] | None = None,
    thinking_dialect: str | None = None,
    thinking_token_floor: int | None = None,
) -> EndpointModel:
    return EndpointModel(
        id=model_id,
        display_name=display_name,
        context_window_tokens=context,
        max_output_tokens=max_output,
        default_output_tokens=default_output,
        capabilities=tuple(capabilities),
        pricing=pricing or PricingMetadata(),
        virtual_pricing=virtual_pricing,
        notes=notes,
        metadata=dict(metadata or {}),
        thinking_dialect=thinking_dialect,
        thinking_token_floor=thinking_token_floor,
    )


# Historical Moonshot recommendation, retained for registry compatibility only.
# It is not applied as a generation default or an enforced output floor.
_MOONSHOT_KIMI_THINKING_FLOOR = 16_000


# --------------------------------------------------------------------------- #
# Declare-once model layer                                                     #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ModelDecl:
    """A model's single per-provider declaration.

    Endpoint rows reference this via :func:`_models`; fields not overridden on a
    reference are inherited verbatim. The field names mirror :func:`_model`'s
    keyword parameters so overrides are passed straight through.
    """

    display_name: str
    context: int | None = None
    max_output: int | None = None
    default_output: int | None = None
    capabilities: tuple[str, ...] = ()
    pricing: PricingMetadata | None = None
    # Optional VIRTUAL reference rate (see EndpointModel.virtual_pricing). Left
    # None everywhere by design -- DO NOT invent rates. The intended target when
    # an operator opts in is the openai-codex ``gpt-5.x`` subscription rows, where
    # a virtual_pricing of the equivalent public API list price yields a
    # comparison-only ``virtual_cost_usd``. Only valid on subscription/quota
    # endpoints; the consistency lint errors if set on a per_token endpoint.
    virtual_pricing: PricingMetadata | None = None
    notes: str | None = None
    metadata: dict[str, object] | None = None
    thinking_dialect: str | None = None
    thinking_token_floor: int | None = None

    #: The overridable fields, in :func:`_model` keyword order.
    _FIELDS = (
        "display_name",
        "context",
        "max_output",
        "default_output",
        "capabilities",
        "pricing",
        "virtual_pricing",
        "notes",
        "metadata",
        "thinking_dialect",
        "thinking_token_floor",
    )

    def build(self, model_id: str, **overrides: object) -> EndpointModel:
        """Resolve this declaration (plus per-endpoint overrides) to a row."""
        unknown = set(overrides) - set(self._FIELDS)
        if unknown:
            raise KeyError(
                f"unknown override(s) {sorted(unknown)} for model {model_id!r}; "
                f"valid fields are {list(self._FIELDS)}"
            )
        resolved = {name: overrides.get(name, getattr(self, name)) for name in self._FIELDS}
        display_name = resolved.pop("display_name")
        return _model(model_id, display_name, **resolved)  # type: ignore[arg-type]


def _ref(name: str, **overrides: object) -> tuple[str, dict[str, object]]:
    """Reference a declared model, overriding only the fields that differ here."""
    return (name, overrides)


def _models(provider: str, *refs: str | tuple[str, dict[str, object]]) -> tuple[EndpointModel, ...]:
    """Expand model references for ``provider`` into resolved endpoint rows.

    Each reference is either a bare model name (inherit the declaration verbatim)
    or an ``_ref(name, **overrides)`` pair. The resolved tuple is byte-identical
    to hand-written ``_model(...)`` rows -- the declaration layer is purely an
    authoring convenience over the same ``EndpointModel`` output.
    """
    declarations = PROVIDER_MODELS[provider]
    resolved: list[EndpointModel] = []
    for ref in refs:
        name, overrides = (ref, {}) if isinstance(ref, str) else ref
        declaration = declarations[name]
        resolved.append(declaration.build(name, **overrides))
    return tuple(resolved)


#: (endpoint_id, model_id) pairs whose pricing deliberately diverges from the
#: model's single declaration -- an operator-signed-off override, not accidental
#: drift. The consistency lint reports these as INFO instead of ERROR.
INTENTIONAL_PRICE_OVERRIDES: dict[tuple[str, str], str] = {
    ("glm-cn-openai", "glm-4.5-air"): (
        "GLM-4.5-Air on the BigModel China endpoint is billed in CNY (0.8/2.0) per the "
        "GLM-4.5 China model page, deliberately diverging from the global Z.AI USD "
        "declaration (0.2/1.1/0.03). Operator-signed-off price divergence, not drift."
    ),
}


# December 2026 first-party inventory. Membership is opt-in per endpoint below.
# Native maxima are not requested defaults. Do not copy regional billing terms.
_AGENT = ("chat", "streaming", "tool_use")
_REASONING = (*_AGENT, "reasoning", "vision")
_STRUCTURED = (*_REASONING, "json")
_CODEX_6 = {
    slug: ModelDecl(
        display_name=label,
        context=context,
        capabilities=_STRUCTURED,
        metadata={"reviewed_options": True,
            **_CODEX_MODEL_METADATA,
            "quota_identity": slug,
            "max_context_window": 872_000,
            "effective_context_percent": 95,
            "reasoning_efforts": ["low", "medium", "high", "xhigh", "max"]
            + ([] if slug == "gpt-6-luna" else ["ultra"]),
            "supported_input_modalities": ["text", "image"],
        },
    )
    for slug, label, context in (
        ("gpt-6.3-astra", "GPT-6.3-Astra", 272_000),
        ("gpt-6.2-sol", "GPT-6.2-Sol", 500_000),
        ("gpt-6.2-astra", "GPT-6.2-Astra", 272_000),
        ("gpt-6.1-terra", "GPT-6.1 Terra", 500_000),
        ("gpt-6.1-sol", "GPT-6.1-Sol", 500_000),
        ("gpt-6-astra", "GPT-6-Astra", 272_000),
        ("gpt-6-sol", "GPT-6-Sol", 272_000),
        ("gpt-6-luna", "GPT-6-Luna", 272_000),
    )
}


# Local selections share the provider route and quota with their base model.
# Only reviewed IDs can opt in. Never infer upstream slugs by stripping suffixes.
_CODEX_EXTENDED = {
    f"{slug}-872k": replace(
        base,
        display_name=f"{base.display_name} · 872K",
        context=872_000,
        metadata={**(base.metadata or {}), "upstream_model": slug,
                  "configuration": "extended-context", "selection_id": f"{slug}-872k"},
    )
    for slug, base in _CODEX_6.items()
}


_GEMINI_NEW = {
    slug: ModelDecl(
        display_name=label,
        context=1_048_576,
        max_output=limit,
        capabilities=_STRUCTURED,
        pricing=_pricing(
            input=prompt, output=output, cached_input=cached,
            source_url="https://ai.google.dev/gemini-api/docs/pricing",
            notes=("Paid standard rate through 2026-12-31." if slug == "gemini-3.8-flash"
                   else "Paid standard rate. Implicit caching only."),
        ),
        metadata={"reviewed_options": True,
            "supported_input_modalities": ["text", "image", "audio", "video", "pdf"],
            "output_modalities": ["text"],
            "context_accounting": accounting,
            "stream_max_output_tokens": 65_536,
            "reasoning_efforts": efforts.split(),
            **({"lifecycle": "deprecated", "redirect_on": "2026-12-15",
                "redirect_target": "gemini-4-carbon"} if slug == "gemini-4-argon" else {}),
        },
    )
    for slug, label, limit, accounting, efforts, prompt, output, cached in (
        # Direct GenerateContent uses one response. Longer decodes require continuation tokens.
        ("gemini-helium", "Gemini Helium", 65_536, "combined", "minimal low medium high xhigh", 1.5, 7.5, 0.075),
        ("gemini-4-hydrogen", "Gemini 4 Hydrogen", 65_536, "combined", "low medium high xhigh", 1.5, 7.5, 0.075),
        ("gemini-4-neon", "Gemini 4 Neon", 65_536, "combined", "low medium high xhigh", 3.0, 15.0, 0.15),
        ("gemini-4-carbon", "Gemini 4 Carbon", 32_768, "combined", "low medium high", 4.0, 20.0, 0.2),
        ("gemini-4-argon", "Gemini 4 Argon", 32_768, "combined", "low medium high", 4.0, 20.0, 0.2),
        ("gemini-3.8-flash", "Gemini 3.8 Flash", 65_536, "input", "low medium high", 0.75, 3.75, 0.075),
    )
}
_GEMMA_4 = {
    slug: ModelDecl(
        display_name=label, context=262_144, max_output=32_768, capabilities=_AGENT,
        metadata={"reviewed_options": True, "supported_input_modalities": ["text"], "output_modalities": ["text"],
                  "reasoning_efforts": [], "verified_features": ["streamed_tool_call"]},
        pricing=_pricing(input=0, output=0, notes="Google free tier only.",
                         source_url="https://ai.google.dev/gemini-api/docs/pricing"),
    )
    for slug, label in (
        ("gemma-4-31b-it", "Gemma 4 31B IT"),
        ("gemma-4-26b-a4b-it", "Gemma 4 26B A4B IT"),
    )
}
_KIMI_31 = {
    slug: ModelDecl(
        display_name=label, context=1_048_576, capabilities=_REASONING,
        pricing=_pricing(input=prompt, output=output, cached_input=0.2,
                         cache_write=prompt, source_url="https://platform.kimi.ai/"),
        metadata={"reviewed_options": True, "supported_input_modalities": ["text", "image", "video"],
                  "reasoning_efforts": ["low", "high", "max"], "thinking_required": True},
    )
    for slug, label, prompt, output in (
        ("kimi-k3.1-pro", "Kimi K3.1 Pro", 2.0, 10.0),
        ("kimi-k3.1-pro-highspeed", "Kimi K3.1 Pro Highspeed", 4.0, 20.0),
    )
}
_QWEN_4 = {
    slug: ModelDecl(
        display_name=label, context=1_000_000, max_output=131_072, capabilities=_STRUCTURED,
        pricing=_pricing(input=prompt, output=output,
                         notes="International rate before cache discounts.",
                         source_url="https://www.alibabacloud.com/help/en/model-studio/model-pricing"),
        metadata={"reviewed_options": True, "supported_input_modalities": ["text", "image", "video"],
                  "max_input_tokens": 991_808, "thinking_max_input_tokens": 983_616,
                  "native_thinking_output_tokens": 262_144},
    )
    for slug, label, prompt, output in (
        ("qwen4-max", "Qwen4 Max", 1.5, 4.5),
        ("qwen4-35b-a3b", "Qwen4 35B A3B", 0.06, 0.36),
    )
}
_GLM_NEW = {
    slug: ModelDecl(
        display_name=label, context=1_000_000, max_output=131_072, capabilities=_STRUCTURED,
        pricing=_pricing(input=prompt, output=output, cached_input=cached,
                         source_url=GLM_52_PRICING_URL),
        metadata={"reviewed_options": True, "supported_input_modalities": ["text", "image", "video", "file"],
                  "reasoning_efforts": ["low", "high", "max"], "thinking_required": True},
    )
    for slug, label, prompt, output, cached in (
        ("glm-5.4", "GLM-5.4", 1.4, 4.4, 0.26),
        ("glm-5.3-flashx", "GLM-5.3-FlashX", 0.37, 1.25, 0.075),
        ("glm-5.3-flashx-legal", "GLM-5.3-FlashX-Legal", 0.37, 1.25, 0.075),
    )
}
_GLM_CN_NEW = tuple(
    _ref(slug, pricing=_pricing(
        currency="CNY", input=prompt, output=output, cached_input=cached,
        source_url="https://docs.bigmodel.cn/cn/guide/start/pricing",
    ))
    for slug, prompt, output, cached in (
        ("glm-5.4", 8.0, 28.0, 2.0),
        ("glm-5.3-flashx", 2.0, 7.0, 0.57),
        ("glm-5.3-flashx-legal", 2.0, 7.0, 0.57),
    )
)
INTENTIONAL_PRICE_OVERRIDES.update({
    (endpoint, slug): "BigModel domestic CNY rate. See the China rate card on the model."
    for endpoint in ("glm-cn-openai", "glm-cn-anthropic", "glm-cn-coding-openai")
    for slug in _GLM_NEW
})
_MINIMAX_NEW = {
    slug: ModelDecl(
        display_name=label, context=1_000_000, max_output=limit, capabilities=_REASONING,
        pricing=_pricing(input=prompt, output=output, cached_input=cached,
                         source_url="https://platform.minimax.io/docs/pricing/overview"),
        metadata={"reviewed_options": True, "supported_input_modalities": ["text", "image", "video"],
                  "reasoning_efforts": ["low", "medium", "high", "xhigh", "max"],
                  "thinking_required": True, "recommended_output_tokens": 131_072},
    )
    for slug, label, limit, prompt, output, cached in (
        ("MiniMax-M4", "MiniMax M4", 262_144, 0.8, 3.1, 0.05),
        ("MiniMax-M3.1-Flash", "MiniMax M3.1 Flash", 524_288, 0.15, 0.6, 0.015),
    )
}


PROVIDER_MODELS: dict[str, dict[str, ModelDecl]] = {
    "openai-codex": {
        **_CODEX_6,
        **_CODEX_EXTENDED,
        "gpt-5.6-sol": ModelDecl(
            display_name="GPT-5.6-Sol",
            context=272_000,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Visible, API-supported Codex cache entry at the current credential path.",
            metadata=_CODEX_MODEL_METADATA,
        ),
        "gpt-5.6-terra": ModelDecl(
            display_name="GPT-5.6-Terra",
            context=272_000,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Visible, API-supported Codex cache entry at the current credential path.",
            metadata=_CODEX_MODEL_METADATA,
        ),
        "gpt-5.6-luna": ModelDecl(
            display_name="GPT-5.6-Luna",
            context=272_000,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Visible, API-supported Codex cache entry at the current credential path.",
            metadata=_CODEX_MODEL_METADATA,
        ),
        "gpt-5.5": ModelDecl(
            display_name="GPT-5.5",
            context=272_000,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            metadata=_CODEX_MODEL_METADATA,
        ),
        "gpt-5.4": ModelDecl(
            display_name="gpt-5.4",
            context=272_000,
            max_output=128_000,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            metadata=_CODEX_MODEL_METADATA,
        ),
        "gpt-5.4-mini": ModelDecl(
            display_name="GPT-5.4-Mini",
            context=272_000,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            metadata=_CODEX_MODEL_METADATA,
        ),
        "gpt-5.3-codex": ModelDecl(
            display_name="gpt-5.3-codex",
            context=272_000,
            max_output=128_000,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            metadata=_CODEX_MODEL_METADATA,
        ),
        "gpt-5.3-codex-spark": ModelDecl(
            display_name="GPT-5.3-Codex-Spark",
            context=128_000,
            max_output=128_000,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            notes=(
                "Research-preview ChatGPT Pro model with a separate usage limit; "
                "retained as text-only because vision is not proven on this route."
            ),
            metadata={
                **_CODEX_MODEL_METADATA,
                "lifecycle": "research_preview",
                "quota_identity": "gpt-5.3-codex-spark",
                "supported_input_modalities": ["text"],
                "structured_output": True,
            },
        ),
        "gpt-5.2": ModelDecl(
            display_name="gpt-5.2",
            context=272_000,
            max_output=64_000,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            metadata=_CODEX_MODEL_METADATA,
        ),
    },
    "gemini": {
        **_GEMINI_NEW,
        **{
            f"gemini-decision-{version}": ModelDecl(
                display_name=f"Gemini Decision {version}",
                context=262_144, max_output=1, default_output=1,
                capabilities=("text_input", "vision", "audio", "video", "pdf", "decisions", "streaming"),
                pricing=_pricing(input=0.10, output=0.0,
                                 source_url="https://aistudio.google.com/docs/pricing#gemini-decision-2"),
            )
            for version in (1, 2)
        },
        **_GEMMA_4,
        "gemini-flash-latest": ModelDecl(
            display_name="Gemini Flash Latest",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes=(
                "Provider-maintained Flash alias. Use refresh=1 to replace static "
                "fallback entries with the live Gemini model catalog for the key."
            ),
            metadata={
                "source": "live_catalog_verified_static_fallback",
                "live_verified_on": GEMINI_DIRECT_REST_VERIFIED_ON,
            },
        ),
        "gemini-pro-latest": ModelDecl(
            display_name="Gemini Pro Latest",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes=(
                "Provider-maintained Pro alias. Use refresh=1 to replace static "
                "fallback entries with the live Gemini model catalog for the key."
            ),
            metadata={
                "source": "live_catalog_verified_static_fallback",
                "live_verified_on": GEMINI_DIRECT_REST_VERIFIED_ON,
            },
        ),
        "gemini-flash-lite-latest": ModelDecl(
            display_name="Gemini Flash-Lite Latest",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Provider-maintained Flash-Lite alias observed in the configured-key catalog.",
            metadata={
                "source": "configured_key_catalog",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "audio", "video", "pdf"],
                "output_modalities": ["text"],
            },
        ),
        "gemini-3.7-flash": ModelDecl(
            display_name="Gemini 3.7 Flash",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Compatibility identifier routed by Google to Gemini 3.8 Flash.",
            metadata={
                "lifecycle": "redirected", "redirect_target": "gemini-3.8-flash",
                "source": "configured_key_catalog_and_official_models_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "audio", "video", "pdf"],
                "output_modalities": ["text"],
            },
        ),
        "gemini-3.6-flash": ModelDecl(
            display_name="Gemini 3.6 Flash",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Current stable Gemini Flash model observed in the configured-key catalog.",
            metadata={
                "source": "configured_key_catalog_and_official_models_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "audio", "video", "pdf"],
                "output_modalities": ["text"],
            },
        ),
        "gemini-3.5-flash": ModelDecl(
            display_name="Gemini 3.5 Flash",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Current stable Gemini Flash model observed in the configured-key catalog.",
            metadata={
                "lifecycle": "redirected", "redirect_target": "gemini-3.6-flash",
                "source": "configured_key_catalog_and_official_models_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "audio", "video", "pdf"],
                "output_modalities": ["text"],
            },
        ),
        "gemini-3.5-flash-lite": ModelDecl(
            display_name="Gemini 3.5 Flash-Lite",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Current stable Gemini Flash-Lite model observed in the configured-key catalog.",
            metadata={
                "source": "configured_key_catalog_and_official_models_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "audio", "video", "pdf"],
                "output_modalities": ["text"],
            },
        ),
        "gemini-3.1-flash-lite": ModelDecl(
            display_name="Gemini 3.1 Flash-Lite",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Current stable Gemini Flash-Lite model observed in the configured-key catalog.",
            metadata={
                "source": "configured_key_catalog_and_official_models_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "audio", "video", "pdf"],
                "output_modalities": ["text"],
            },
        ),
        "gemini-3.1-pro-preview": ModelDecl(
            display_name="Gemini 3.1 Pro Preview",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Live Gemini catalog entry observed for the configured key.",
            metadata={
                "source": "live_catalog_verified_static_fallback",
                "live_verified_on": GEMINI_DIRECT_REST_VERIFIED_ON,
            },
        ),
        "gemini-3-flash-preview": ModelDecl(
            display_name="Gemini 3 Flash Preview",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Live Gemini catalog entry observed for the configured key.",
            metadata={
                "source": "live_catalog_verified_static_fallback",
                "live_verified_on": GEMINI_DIRECT_REST_VERIFIED_ON,
            },
        ),
        "gemini-2.5-pro": ModelDecl(
            display_name="Gemini 2.5 Pro",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Direct REST model entry for text output with multimodal inputs.",
            metadata={
                "supported_input_modalities": ["text", "image", "audio", "video", "pdf"],
                "output_modalities": ["text"],
                "thinking": {"supported": True},
                "function_calling": {"supported": True},
            },
        ),
        "gemini-2.5-flash": ModelDecl(
            display_name="Gemini 2.5 Flash",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Direct REST model entry for text output with multimodal inputs.",
            metadata={
                "lifecycle": "redirected", "redirect_target": "gemini-3.5-flash-lite",
                "supported_input_modalities": ["text", "image", "audio", "video"],
                "output_modalities": ["text"],
                "thinking": {"supported": True},
                "function_calling": {"supported": True},
            },
        ),
        "gemini-2.5-flash-lite": ModelDecl(
            display_name="Gemini 2.5 Flash-Lite",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Current stable Gemini 2.5 Flash-Lite model for multimodal text output.",
            metadata={
                "source": "configured_key_catalog_and_official_models_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "audio", "video", "pdf"],
                "output_modalities": ["text"],
            },
        ),
        "gemini-3.1-pro-preview-customtools": ModelDecl(
            display_name="Gemini 3.1 Pro Preview Custom Tools",
            context=1_048_576,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Gemini 3.1 Pro Preview variant optimized for custom tools and bash workflows.",
            metadata={
                "source": "configured_key_catalog_and_official_model_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "audio", "video", "pdf"],
                "output_modalities": ["text"],
                "custom_tools_optimized": True,
            },
        ),
    },
    "deepseek": {
        "deepseek-v4-flash": ModelDecl(
            display_name="DeepSeek V4 Flash",
            context=1_000_000,
            max_output=384_000,
            default_output=8_192,
            capabilities=("chat", "reasoning", "json", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.14,
                output=0.28,
                cached_input=0.0028,
                notes=(
                    "DeepSeek V4 Flash pricing: $0.0028/M cache-hit input, "
                    "$0.14/M cache-miss input, $0.28/M output."
                ),
                source_url=_DEEPSEEK_PRICING_URL,
            ),
            metadata=_deepseek_v4_metadata(),
        ),
        "deepseek-v4-pro": ModelDecl(
            display_name="DeepSeek V4 Pro",
            context=1_000_000,
            max_output=384_000,
            default_output=8_192,
            capabilities=("chat", "reasoning", "json", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.435,
                output=0.87,
                cached_input=0.003625,
                notes=(
                    "DeepSeek V4 Pro promotional pricing through 2026-05-31: "
                    "$0.003625/M cache-hit input, $0.435/M cache-miss input, "
                    "$0.87/M output."
                ),
                source_url=_DEEPSEEK_PRICING_URL,
            ),
            metadata=_deepseek_v4_metadata(),
        ),
        "deepseek-v4-flash-vision-exp": ModelDecl(
            display_name="DeepSeek V4 Flash Vision Experimental",
            context=1_000_000,
            max_output=384_000,
            default_output=8_192,
            capabilities=("chat", "reasoning", "json", "streaming", "tool_use", "vision"),
            pricing=_pricing(
                input=0.14,
                output=0.28,
                cached_input=0.0028,
                notes="Experimental vision variant using DeepSeek V4 Flash token pricing.",
                source_url=_DEEPSEEK_PRICING_URL,
            ),
            notes="Experimental DeepSeek V4 Flash route with image input and text output.",
            metadata={
                **_deepseek_v4_metadata(),
                "source": "official_deepseek_vision_and_pricing_docs",
                "supported_input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "lifecycle": "experimental",
            },
        ),
        "deepseek-chat": ModelDecl(
            display_name="DeepSeek Chat",
            context=128_000,
            max_output=8_192,
            default_output=8_192,
            capabilities=("chat", "json", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.14,
                output=0.28,
                cached_input=0.0028,
                notes=(
                    "Compatibility alias for deepseek-v4-flash with thinking disabled; "
                    "legacy name scheduled for DeepSeek deprecation on 2026-07-24."
                ),
                source_url=_DEEPSEEK_PRICING_URL,
            ),
            metadata=_deepseek_v4_metadata(
                default="disabled",
                alias_for="deepseek-v4-flash",
                thinking_default="disabled",
            ),
        ),
        "deepseek-reasoner": ModelDecl(
            display_name="DeepSeek Reasoner",
            context=128_000,
            max_output=64_000,
            default_output=32_000,
            capabilities=("chat", "reasoning", "json", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.14,
                output=0.28,
                cached_input=0.0028,
                notes=(
                    "Compatibility alias for deepseek-v4-flash with thinking enabled; "
                    "legacy name scheduled for DeepSeek deprecation on 2026-07-24."
                ),
                source_url=_DEEPSEEK_PRICING_URL,
            ),
            metadata=_deepseek_v4_metadata(
                default="enabled",
                alias_for="deepseek-v4-flash",
                thinking_default="enabled",
            ),
        ),
    },
    "moonshot": {
        **_KIMI_31,
        "kimi-k3": ModelDecl(
            display_name="Kimi K3",
            context=1_048_576,
            max_output=1_048_576,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use", "vision"),
            notes="Current configured-account model with dynamic tool use and multimodal input.",
            metadata={
                "source": "configured_account_models_endpoint",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "video"],
                "output_modalities": ["text"],
                "reasoning_efforts": ["low", "high", "max"],
            },
        ),
        "kimi-k2.7-code": ModelDecl(
            display_name="Kimi K2.7 Code",
            context=262_144,
            max_output=16_384,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use", "vision"),
            notes="Current configured-account coding model with multimodal input.",
            metadata={
                "source": "configured_account_models_endpoint",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "video"],
                "output_modalities": ["text"],
            },
        ),
        "kimi-k2.7-code-highspeed": ModelDecl(
            display_name="Kimi K2.7 Code Highspeed",
            context=262_144,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use", "vision"),
            notes="High-speed transport identity for Kimi K2.7 Code.",
            metadata={
                "source": "configured_account_models_endpoint",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "video"],
                "output_modalities": ["text"],
            },
        ),
        "kimi-k2.6": ModelDecl(
            display_name="Kimi K2.6",
            context=256_000,
            max_output=256_000,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use", "vision"),
            pricing=_pricing(
                input=0.95, output=4.00, cached_input=0.16, source_url=_MOONSHOT_PRICING_URL
            ),
            thinking_dialect="moonshot_kimi",
            thinking_token_floor=_MOONSHOT_KIMI_THINKING_FLOOR,
        ),
        "kimi-k2.5": ModelDecl(
            display_name="Kimi K2.5",
            context=256_000,
            max_output=256_000,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            pricing=_pricing(
                input=0.60, output=3.00, cached_input=0.10, source_url=_MOONSHOT_PRICING_URL
            ),
            thinking_dialect="moonshot_kimi",
            thinking_token_floor=_MOONSHOT_KIMI_THINKING_FLOOR,
        ),
        "kimi-k2": ModelDecl(
            display_name="Kimi K2",
            context=256_000,
            max_output=256_000,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.60, output=2.50, cached_input=0.15, source_url=_MOONSHOT_PRICING_URL
            ),
        ),
    },
    "dashscope": {
        **_QWEN_4,
        "qwen3.8-max": ModelDecl(
            display_name="Qwen3.8 Max",
            context=991_808,
            max_output=131_072,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Current recommended DashScope flagship model.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_recommended_models",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "video"],
                "output_modalities": ["text"],
            },
        ),
        "qwen3.8-flash": ModelDecl(
            display_name="Qwen3.8 Flash",
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            notes="Current recommended DashScope low-latency model.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_recommended_models",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text"],
                "output_modalities": ["text"],
            },
        ),
        "qwen3.8-27b": ModelDecl(
            display_name="Qwen3.8 27B",
            context=1_000_000,
            max_output=131_072,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Current international Qwen3.8 dense multimodal model.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_release_log",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image"],
                "output_modalities": ["text"],
            },
        ),
        "qwen3.7-plus": ModelDecl(
            display_name="Qwen3.7 Plus",
            context=1_000_000,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Current recommended multimodal Qwen Plus identity.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_vision_matrix",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "video"],
                "output_modalities": ["text"],
            },
        ),
        "kimi-k3": ModelDecl(
            display_name="Kimi K3 via DashScope",
            context=1_000_000,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="DashScope transport identity; distinct from the direct Moonshot route.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_release_log",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "transport_duplicate_of": "moonshot-intl-openai:kimi-k3",
                "supported_input_modalities": ["text", "image"],
                "output_modalities": ["text"],
            },
        ),
        "kimi-k2.7-code": ModelDecl(
            display_name="Kimi K2.7 Code via DashScope",
            context=262_144,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use", "vision"),
            notes="DashScope transport identity; distinct from the direct Moonshot route.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_recommended_models",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "transport_duplicate_of": "moonshot-intl-openai:kimi-k2.7-code",
                "supported_input_modalities": ["text", "image", "video"],
                "output_modalities": ["text"],
            },
        ),
        "deepseek-v4-pro": ModelDecl(
            display_name="DeepSeek V4 Pro via DashScope",
            context=1_000_000,
            max_output=384_000,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            notes="DashScope transport identity; distinct from the direct DeepSeek route.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_recommended_models",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "transport_duplicate_of": "deepseek-intl-openai:deepseek-v4-pro",
            },
        ),
        "deepseek-v4-flash": ModelDecl(
            display_name="DeepSeek V4 Flash via DashScope",
            context=1_000_000,
            max_output=384_000,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            notes="DashScope transport identity; distinct from the direct DeepSeek route.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_recommended_models",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "transport_duplicate_of": "deepseek-intl-openai:deepseek-v4-flash",
            },
        ),
        "ZHIPU/GLM-5.3": ModelDecl(
            display_name="GLM-5.3 via DashScope",
            context=1_000_000,
            max_output=131_072,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            notes="Case-sensitive DashScope transport identity for GLM-5.3.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_recommended_models",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "transport_duplicate_of": "zai-global-openai:glm-5.3",
            },
        ),
        "glm-5.2": ModelDecl(
            display_name="GLM-5.2 via DashScope",
            context=1_000_000,
            max_output=131_072,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            notes="DashScope transport identity; distinct from the direct Z.AI route.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_recommended_models",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "transport_duplicate_of": "zai-global-openai:glm-5.2",
            },
        ),
        "qwen-plus": ModelDecl(
            display_name="Qwen Plus",
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
        ),
        "qwen-max": ModelDecl(
            display_name="Qwen Max",
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
        ),
        "qwen-flash": ModelDecl(
            display_name="Qwen Flash",
            default_output=8_192,
            capabilities=("chat", "json", "streaming", "tool_use"),
        ),
        "qwen3-vl-plus": ModelDecl(
            display_name="Qwen3 VL Plus",
            default_output=8_192,
            capabilities=("chat", "json", "streaming", "tool_use", "vision"),
            notes=(
                "Qwen visual model. Supports image_url blocks through the "
                "OpenAI chat-completions API surface."
            ),
        ),
        "qwen3-coder-plus": ModelDecl(
            display_name="Qwen3 Coder Plus",
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
        ),
        "qwen3-coder-flash": ModelDecl(
            display_name="Qwen3 Coder Flash",
            default_output=8_192,
            capabilities=("chat", "json", "streaming", "tool_use"),
        ),
        "qwen-vl-max": ModelDecl(
            display_name="Qwen VL Max",
            default_output=8_192,
            capabilities=("chat", "streaming", "vision"),
            notes=(
                "Preserved Qwen visual identity. Supports image_url blocks through "
                "the OpenAI chat-completions API surface."
            ),
        ),
        "qwen3.8-2.4t-a95b": ModelDecl(
            display_name="Qwen3.8 2.4T A95B",
            context=991_808,
            max_output=131_072,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            notes="Current text-only DashScope Qwen3.8 mixture-of-experts model.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_model_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text"],
                "output_modalities": ["text"],
                "prompt_caching": True,
            },
        ),
        "qwen3.7-max": ModelDecl(
            display_name="Qwen3.7 Max",
            context=991_808,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            notes="Current text-only DashScope Qwen3.7 flagship model.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_model_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text"],
                "output_modalities": ["text"],
            },
        ),
        "qwen3.7-flash": ModelDecl(
            display_name="Qwen3.7 Flash",
            context=991_808,
            max_output=131_072,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Current low-latency multimodal DashScope Qwen3.7 model.",
            metadata={
                "source": "configured_account_models_endpoint_and_official_model_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "video"],
                "output_modalities": ["text"],
            },
        ),
        "qwen-plus-us": ModelDecl(
            display_name="Qwen Plus US",
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
        ),
        "qwen-max-us": ModelDecl(
            display_name="Qwen Max US",
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
        ),
        "qwen-flash-us": ModelDecl(
            display_name="Qwen Flash US",
            default_output=8_192,
            capabilities=("chat", "json", "streaming", "tool_use"),
        ),
    },
    "openrouter": {
        "openai/gpt-4o": ModelDecl(
            display_name="GPT-4o via OpenRouter",
            capabilities=("chat", "json", "streaming", "tool_use", "vision"),
            notes="Fallback static catalog entry. Use GET /api/models?refresh=1 for live OpenRouter pricing.",
        ),
        "anthropic/claude-sonnet-4.5": ModelDecl(
            display_name="Claude Sonnet via OpenRouter",
            capabilities=("chat", "json", "streaming", "tool_use", "vision"),
            notes="Fallback static catalog entry. Use GET /api/models?refresh=1 for live OpenRouter pricing.",
        ),
        "deepseek/deepseek-chat": ModelDecl(
            display_name="DeepSeek Chat via OpenRouter",
            capabilities=("chat", "reasoning", "streaming", "tool_use"),
            notes="Fallback static catalog entry. Use GET /api/models?refresh=1 for live OpenRouter pricing.",
        ),
    },
    "glm": {
        **_GLM_NEW,
        "glm-5.3": ModelDecl(
            display_name="GLM-5.3",
            context=1_000_000,
            max_output=131_072,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=1.4, output=4.4, cached_input=0.26, source_url=GLM_52_PRICING_URL
            ),
            notes="Reasoning-only current flagship with low/high/max effort levels.",
            metadata={
                "source": "configured_credential_models_endpoint_and_official_model_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text"],
                "output_modalities": ["text"],
                "thinking": {
                    "supported": True,
                    "default": "enabled",
                    "modes": ["enabled"],
                    "reasoning_effort": ["low", "high", "max"],
                },
            },
        ),
        "glm-5.3-flash": ModelDecl(
            display_name="GLM-5.3-Flash",
            context=1_000_000,
            max_output=131_072,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            pricing=_pricing(
                input=0.075,
                output=0.25,
                cached_input=0.015,
                notes="50% promotional rate through 2026-09-09 24:00 UTC+8.",
                source_url=GLM_52_PRICING_URL,
            ),
            notes="Current native multimodal GLM-5 model with text output.",
            metadata={
                "source": "configured_credential_models_endpoint_and_official_model_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image", "video", "file"],
                "output_modalities": ["text"],
                "thinking": {
                    "supported": True,
                    "default": "enabled",
                    "modes": ["enabled"],
                    "reasoning_effort": ["low", "high", "max"],
                },
            },
        ),
        "glm-5.2": ModelDecl(
            display_name="GLM-5.2",
            context=1_000_000,
            max_output=131_072,
            default_output=8_192,
            capabilities=GLM_52_CAPABILITIES,
            pricing=_pricing(
                input=1.4, output=4.4, cached_input=0.26, source_url=GLM_52_PRICING_URL
            ),
        ),
        "glm-5.1": ModelDecl(
            display_name="GLM-5.1",
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=1.4, output=4.4, cached_input=0.26, source_url=GLM_52_PRICING_URL
            ),
        ),
        "glm-5": ModelDecl(
            display_name="GLM-5",
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=1.0, output=3.2, cached_input=0.2, source_url=GLM_52_PRICING_URL
            ),
        ),
        "glm-5-turbo": ModelDecl(
            display_name="GLM-5-Turbo",
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=1.2, output=4.0, cached_input=0.24, source_url=GLM_52_PRICING_URL
            ),
        ),
        "glm-4.7": ModelDecl(
            display_name="GLM-4.7",
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.6, output=2.2, cached_input=0.11, source_url=GLM_52_PRICING_URL
            ),
        ),
        "glm-4.6": ModelDecl(
            display_name="GLM-4.6",
            context=200_000,
            max_output=131_072,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.6, output=2.2, cached_input=0.11, source_url=GLM_52_PRICING_URL
            ),
        ),
        "glm-4.5": ModelDecl(
            display_name="GLM-4.5",
            context=128_000,
            max_output=98_304,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.6, output=2.2, cached_input=0.11, source_url=GLM_52_PRICING_URL
            ),
        ),
        "glm-4.5-air": ModelDecl(
            display_name="GLM-4.5-Air",
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.2, output=1.1, cached_input=0.03, source_url=GLM_52_PRICING_URL
            ),
        ),
        "glm-5v-turbo": ModelDecl(
            display_name="GLM-5V-Turbo",
            context=128_000,
            max_output=131_072,
            default_output=8_192,
            capabilities=("chat", "json", "vision"),
            pricing=_pricing(
                input=1.2, output=4.0, cached_input=0.24, source_url=GLM_52_PRICING_URL
            ),
        ),
        "glm-4.6v": ModelDecl(
            display_name="GLM-4.6V",
            default_output=8_192,
            capabilities=("chat", "json", "vision"),
            pricing=_pricing(
                input=0.3, output=0.9, cached_input=0.05, source_url=GLM_52_PRICING_URL
            ),
        ),
        "glm-4.5-flash": ModelDecl(
            display_name="GLM-4.5-Flash",
            capabilities=("chat", "json"),
            pricing=_pricing(
                input=0.0,
                output=0.0,
                cached_input=0.0,
                notes="Currently listed as free on the Z.AI pricing page.",
                source_url=GLM_52_PRICING_URL,
            ),
        ),
        "glm-4.7-flash": ModelDecl(
            display_name="GLM-4.7-Flash",
            capabilities=("chat", "json"),
            pricing=_pricing(
                input=0.0,
                output=0.0,
                cached_input=0.0,
                notes="Currently listed as free on the Z.AI pricing page.",
                source_url=GLM_52_PRICING_URL,
            ),
        ),
    },
    "minimax": {
        **_MINIMAX_NEW,
        "MiniMax-M2.7": ModelDecl(
            display_name="MiniMax M2.7",
            context=204_800,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.3,
                output=1.2,
                cached_input=0.06,
                cache_write=0.375,
                source_url=_MINIMAX_PRICING_URL,
            ),
        ),
        "MiniMax-M2.7-highspeed": ModelDecl(
            display_name="MiniMax M2.7 Highspeed",
            context=204_800,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.3,
                output=2.4,
                cached_input=0.06,
                cache_write=0.375,
                source_url=_MINIMAX_PRICING_URL,
            ),
        ),
        "MiniMax-M2.5": ModelDecl(
            display_name="MiniMax M2.5",
            context=204_800,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.3,
                output=1.2,
                cached_input=0.03,
                cache_write=0.375,
                source_url=_MINIMAX_PRICING_URL,
            ),
        ),
        "MiniMax-M2.5-highspeed": ModelDecl(
            display_name="MiniMax M2.5 Highspeed",
            context=204_800,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.3,
                output=2.4,
                cached_input=0.03,
                cache_write=0.375,
                source_url=_MINIMAX_PRICING_URL,
            ),
        ),
        "MiniMax-M2.1": ModelDecl(
            display_name="MiniMax M2.1",
            context=204_800,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.3,
                output=1.2,
                cached_input=0.03,
                cache_write=0.375,
                source_url=_MINIMAX_PRICING_URL,
            ),
        ),
        "MiniMax-M2.1-highspeed": ModelDecl(
            display_name="MiniMax M2.1 Highspeed",
            context=204_800,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.3,
                output=2.4,
                cached_input=0.03,
                cache_write=0.375,
                source_url=_MINIMAX_PRICING_URL,
            ),
            notes="Provider-listed high-speed transport identity for MiniMax M2.1.",
        ),
        "MiniMax-M2": ModelDecl(
            display_name="MiniMax M2",
            context=204_800,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.3,
                output=1.2,
                cached_input=0.03,
                cache_write=0.375,
                source_url=_MINIMAX_PRICING_URL,
            ),
        ),
        # MiniMax M3's provider top_p default is 0.95; llmkit leaves top_p
        # caller-supplied via generation.extra_body.
        "MiniMax-M3": ModelDecl(
            display_name="MiniMax M3",
            context=1_000_000,
            max_output=524_288,
            default_output=131_072,
            capabilities=("chat", "reasoning", "streaming", "tool_use", "vision"),
        ),
    },
    "groq": {
        "qwen/qwen3.8-27b": ModelDecl(
            display_name="Qwen3.8 27B",
            context=131_042,
            max_output=16_384,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            pricing=_pricing(
                input=0.80,
                output=4.00,
                cached_input=0.40,
                source_url="https://console.groq.com/docs/model/qwen/qwen3.8-27b",
            ),
            metadata={
                "source": "configured_credential_models_endpoint_and_official_model_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "reasoning_effort": ["none", "default", "low", "medium", "high"],
            },
        ),
        "qwen/qwen3.6-27b": ModelDecl(
            display_name="Qwen3.6 27B",
            context=131_072,
            max_output=16_384,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            pricing=_pricing(
                input=0.60, output=3.00, cached_input=0.30, source_url=_GROQ_PRICING_URL
            ),
            metadata={
                "source": "configured_credential_models_endpoint_and_official_vision_page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
                "supported_input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "reasoning_effort": ["none", "default"],
            },
        ),
        "openai/gpt-oss-20b": ModelDecl(
            display_name="OpenAI GPT-OSS 20B",
            context=131_072,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "streaming", "tool_use"),
            pricing=_pricing(input=0.075, output=0.30, source_url=_GROQ_PRICING_URL),
        ),
        "openai/gpt-oss-120b": ModelDecl(
            display_name="OpenAI GPT-OSS 120B",
            context=131_072,
            max_output=65_536,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(input=0.15, output=0.60, source_url=_GROQ_PRICING_URL),
        ),
    },
    "xai-oauth": {
        "grok-4.20-0309-non-reasoning": ModelDecl(
            display_name="Grok 4.20 Non-Reasoning",
            context=2_000_000,
            max_output=64_000,
            default_output=8_192,
            capabilities=("chat", "json", "streaming", "tool_use", "vision"),
            metadata={
                "supported_input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "reasoning": {"supported": False},
                "source": "xAI OAuth /v1/models plus local Oh My Pi curation",
            },
        ),
        "grok-4.20-0309-reasoning": ModelDecl(
            display_name="Grok 4.20 Reasoning",
            context=2_000_000,
            max_output=64_000,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use", "vision"),
            metadata={
                "supported_input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "reasoning": {"supported": True, "effort_parameter": False},
                "source": "xAI OAuth /v1/models plus local Oh My Pi curation",
            },
        ),
        "grok-4.20-multi-agent-0309": ModelDecl(
            display_name="Grok 4.20 Multi-Agent",
            context=2_000_000,
            max_output=64_000,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use"),
            metadata={
                "supported_input_modalities": ["text"],
                "output_modalities": ["text"],
                "reasoning": {"supported": True, "effort_parameter": True},
                "source": "xAI OAuth /v1/models plus local Oh My Pi curation",
            },
        ),
        "grok-4.3": ModelDecl(
            display_name="Grok 4.3",
            context=1_000_000,
            max_output=64_000,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use", "vision"),
            metadata={
                "supported_input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "reasoning": {"supported": True, "effort_parameter": True},
                "source": "xAI OAuth /v1/models plus local Oh My Pi curation",
            },
        ),
        "grok-4.5": ModelDecl(
            display_name="Grok 4.5",
            context=500_000,
            max_output=64_000,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use", "vision"),
            metadata={
                "supported_input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "reasoning": {
                    "supported": True,
                    "effort_parameter": True,
                    "summary_parameter": False,
                },
                "source": "xAI OAuth /v1/models plus local Oh My Pi curation",
            },
        ),
        "grok-4.7": ModelDecl(
            display_name="Grok 4.7", context=500_000, capabilities=_STRUCTURED,
            metadata={"reviewed_options": True, "supported_input_modalities": ["text", "image"],
                      "reasoning_efforts": ["low", "medium", "high", "xhigh"]},
        ),
        "grok-4.6": ModelDecl(
            display_name="Grok 4.6",
            context=500_000,
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            notes="Current provider-listed xAI Responses model; official docs declare no text output limit.",
            metadata={
                "supported_input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "reasoning": {
                    "supported": True,
                    "effort_parameter": True,
                    "efforts": ["low", "medium", "high", "xhigh"],
                },
                "source": "xAI OAuth /v1/models and official Grok 4.6 model page",
                "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
            },
        ),
        "grok-build-0.1": ModelDecl(
            display_name="Grok Build 0.1",
            context=256_000,
            max_output=64_000,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use", "vision"),
            metadata={
                "supported_input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "reasoning": {"supported": True, "effort_parameter": False},
                "source": "xAI OAuth /v1/models plus local Oh My Pi curation",
            },
        ),
        "grok-build": ModelDecl(
            display_name="Grok Build",
            context=512_000,
            max_output=64_000,
            default_output=8_192,
            capabilities=("chat", "reasoning", "streaming", "tool_use", "vision"),
            notes="Preserved xAI Responses transport identity from the recent catalog.",
            metadata={
                "supported_input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "reasoning": {"supported": True, "effort_parameter": False},
                "source": "xAI OAuth /v1/models plus local Oh My Pi curation",
            },
        ),
        "grok-composer-2.5-fast": ModelDecl(
            display_name="Grok Composer 2.5 Fast",
            context=200_000,
            max_output=64_000,
            default_output=8_192,
            capabilities=("chat", "streaming", "tool_use"),
            notes="Preserved text-only xAI Responses transport identity from the recent catalog.",
            metadata={
                "supported_input_modalities": ["text"],
                "output_modalities": ["text"],
                "reasoning": {"supported": False},
                "source": "xAI OAuth /v1/models plus local Oh My Pi curation",
            },
        ),
    },
    "cerebras": {
        "gpt-oss-120b": ModelDecl(
            display_name="OpenAI GPT-OSS 120B",
            context=131_072,
            max_output=32_768,
            default_output=8_192,
            capabilities=(
                "chat",
                "json",
                "predicted_outputs",
                "reasoning",
                "streaming",
                "tool_use",
            ),
            notes="Cerebras lists the model as supported, but the public pricing table does not expose a separate GPT-OSS line.",
        ),
        "qwen-3-235b-a22b-instruct-2507": ModelDecl(
            display_name="Qwen3 235B A22B Instruct 2507",
            default_output=8_192,
            capabilities=("chat", "json", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.4,
                output=0.8,
                source_url="https://inference-docs.cerebras.ai/support/pricing",
            ),
            notes="Preserved Cerebras Qwen preview identity from the recent catalog.",
        ),
        "zai-glm-4.7": ModelDecl(
            display_name="Z.AI GLM-4.7",
            default_output=8_192,
            capabilities=("chat", "predicted_outputs", "reasoning", "streaming", "tool_use"),
            pricing=_pricing(
                input=0.6,
                output=2.2,
                source_url="https://inference-docs.cerebras.ai/support/pricing",
            ),
            notes="Preserved Cerebras GLM-4.7 preview identity with enterprise pricing.",
        ),
    },
}


# First-party September 10 inventory. Keep legacy request IDs resolvable, but
# never imply their retired weights are still served. Third-party declarations
# above are deliberately independent and unchanged.
_FLASH41 = ModelDecl(
    display_name="DeepSeek V4.1 Flash",
    context=1_000_000, max_output=384_000, default_output=None,
    capabilities=("chat", "reasoning", "json", "streaming", "tool_use", "vision"),
    pricing=_pricing(input=0.3, output=1.2, cached_input=0.006,
        notes="Peak USD/M rates; off-peak rates are half. Peak Mon–Fri 01–04 and 06–10 UTC. Estimate is conservative, not an exact time-of-day bill.",
        source_url=_DEEPSEEK_PRICING_URL),
    metadata=_deepseek_v4_metadata(model_version="DeepSeek-V4.1-Flash-1017", verified_on="2026-12-13", supported_input_modalities=["text", "image"], output_modalities=["text"]),
)
PROVIDER_MODELS["deepseek"]["deepseek-flash"] = _FLASH41
for _legacy_flash in ("deepseek-v4-flash", "deepseek-v4-flash-vision-exp"):
    PROVIDER_MODELS["deepseek"][_legacy_flash] = replace(_FLASH41,
        notes="Retained API alias; first-party requests now run V4.1 Flash.",
        metadata={**_FLASH41.metadata, "alias_for": "deepseek-flash", "picker_alias_of": "deepseek-flash"})
PROVIDER_MODELS["deepseek"]["deepseek-v4-pro"] = replace(PROVIDER_MODELS["deepseek"]["deepseek-v4-pro"],
    notes="Distinct first-party V4 Pro checkpoint.",
    metadata=_deepseek_v4_metadata(model_version="DeepSeek-V4-Pro-0813", verified_on="2026-12-13"),
    pricing=_pricing(input=1.32, output=3.96, cached_input=0.044,
        notes="Peak USD/M rates. Off-peak rates are half.", source_url=_DEEPSEEK_PRICING_URL))


_GEMINI_CREDENTIALS = (
    AuthSecretRef(
        "gemini_api_key_free_1",
        tier="free",
        priority=10,
        quota_scope="google_ai_free_tier",
        notes="Preferred free-tier Gemini key when configured.",
    ),
    AuthSecretRef(
        "gemini_api_key_free_2",
        tier="free",
        priority=20,
        quota_scope="google_ai_free_tier",
        notes="Secondary free-tier Gemini key when configured.",
    ),
    AuthSecretRef(
        "gemini_api_key",
        tier="default",
        priority=50,
        quota_scope="google_ai_default",
        notes="Backward-compatible Gemini key setting.",
    ),
    AuthSecretRef(
        "gemini_api_key_paid",
        tier="paid",
        priority=100,
        quota_scope="google_ai_paid_tier",
        notes="Paid Gemini key fallback for quota/rate-limit exhaustion.",
    ),
)

_BUILTIN_ENDPOINTS: tuple[ProviderEndpoint, ...] = (
    ProviderEndpoint(
        id="openai-codex",
        provider_id="openai-codex",
        auth_error_statuses=(401, 403),
        # Promoted transport-divergence facts (see transports/codex.py): the Codex
        # ChatGPT Responses backend only serves a streamed transport and rejects an
        # explicit output-token cap. Surfaced to the resolver; the transport keeps
        # enforcing both as the backstop.
        requires_streaming=True,
        rejects_explicit_max_tokens=True,
        # ChatGPT-plan OAuth: intentionally flat-rate. Per-token pricing is Not
        # Applicable; usage is tracked against subscription quota windows instead.
        pricing_mode="subscription",
        display_name="OpenAI via Codex OAuth",
        protocol="codex-responses",
        region="global",
        base_url="https://chatgpt.com/backend-api/codex",
        auth_secret_id=CODEX_AUTH_SETTING_ID,
        runtime_header_ids={"ChatGPT-Account-Id": CODEX_ACCOUNT_SETTING_ID},
        default_model="gpt-5.6-sol",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=(
            "Uses the Codex CLI ChatGPT OAuth access token from ~/.codex/auth.json "
            "against the ChatGPT-backed Codex Responses endpoint."
        ),
        source_urls=(
            "https://developers.openai.com/codex",
            "https://platform.openai.com/docs/api-reference/responses",
        ),
        supports_model_listing=True,
        metadata={
            "auth_source": "~/.codex/auth.json",
            "auth_mode": "codex_cli_chatgpt_oauth",
            "model_listing_source": "~/.codex/models_cache.json",
            "provider_endpoint": "/backend-api/codex/responses",
            "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
            "model_listing_policy": "metadata_overlay_with_verified_dynamic_additions",
            "live_model_probe": {
                "platform_models_endpoint_status": 403,
                "platform_models_endpoint_error": "ChatGPT OAuth token lacks api.model.read scope",
                "codex_backend_text_status": 200,
                "codex_backend_tool_status": 200,
                "codex_models": [
                    "gpt-5.6-sol",
                    "gpt-5.6-terra",
                    "gpt-5.6-luna",
                    "gpt-5.5",
                    "gpt-5.4",
                    "gpt-5.4-mini",
                ],
                "excluded_cache_models": {
                    "gpt-reserve": "visibility=hide",
                    "codex-auto-review": "visibility=hide",
                },
                "preserved_recent_models": [
                    "gpt-5.3-codex",
                    "gpt-5.3-codex-spark",
                    "gpt-5.2",
                ],
            },
            "streaming_required": True,
            "explicit_output_token_caps": "unsupported_by_backend",
        },
        allow_custom_model=False,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "openai-codex",
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-5.6-luna",
            "gpt-5.5",
            "gpt-5.4",
            "gpt-5.4-mini",
            "gpt-5.3-codex",
            "gpt-5.3-codex-spark",
            "gpt-5.2",
            *_CODEX_6,
            *_CODEX_EXTENDED,
        ),
    ),
    ProviderEndpoint(
        id="gemini-direct-rest",
        provider_id="gemini",
        auth_error_statuses=(401, 403),
        auth_error_on_api_key_400=True,
        display_name="Google Gemini Direct REST",
        protocol="gemini-direct-rest",
        region="global",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        auth_secret_id="gemini_api_key",
        auth_secret_refs=_GEMINI_CREDENTIALS,
        default_model="gemini-flash-latest",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=(
            f"Verified against the Google Gemini direct Generative Language REST API "
            f"docs on {GEMINI_DIRECT_REST_VERIFIED_ON}."
        ),
        source_urls=(
            "https://ai.google.dev/api",
            "https://ai.google.dev/api/generate-content",
            "https://ai.google.dev/gemini-api/docs/models",
            "https://ai.google.dev/gemini-api/docs/thought-signatures",
        ),
        supports_model_listing=True,
        metadata={
            "api_surface": "generative_language_v1beta",
            "standard_method": "models.generateContent",
            "streaming_method": "models.streamGenerateContent",
            "auth_header": "x-goog-api-key",
            "response_usage_fields": [
                "promptTokenCount",
                "candidatesTokenCount",
                "cachedContentTokenCount",
                "thoughtsTokenCount",
                "totalTokenCount",
            ],
            "model_listing_policy": "validated_static_compatibility_overlay",
        },
        allow_custom_model=False,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "gemini",
            "gemini-flash-latest",
            "gemini-pro-latest",
            "gemini-flash-lite-latest",
            "gemini-3.7-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.1-pro-preview",
            "gemini-3-flash-preview",
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-3.1-pro-preview-customtools",
            *_GEMINI_NEW, *_GEMMA_4,
        ),
    ),
    ProviderEndpoint(
        id="gemini-decisions",
        provider_id="gemini",
        display_name="Google Gemini Decisions",
        protocol="gemini-decisions",
        region="global",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        auth_secret_id="gemini_api_key",
        auth_secret_refs=_GEMINI_CREDENTIALS,
        auth_error_statuses=(401, 403),
        auth_error_on_api_key_400=True,
        default_model="gemini-decision-2",
        capabilities=("text_input", "vision", "audio", "video", "pdf", "decisions", "streaming"),
        source_urls=("https://aistudio.google.com/docs/decisions-api",),
        supports_model_listing=True,
        allow_custom_model=False,
        metadata={"api_surface": "generative_language_v1beta", "standard_method": "createDecision",
                  "streaming_mode": "simulated", "auth_header": "x-goog-api-key"},
        models=_models("gemini", "gemini-decision-1", "gemini-decision-2"),
    ),
    ProviderEndpoint(
        id="deepseek-intl-openai",
        provider_id="deepseek",
        chat_dialect="deepseek",
        # DeepSeek accepts reasoning and tool_use independently but 400s on
        # thinking + a forced/required tool choice (the DeepSeek incident). The
        # capability tuple cannot express the incompatible combination, so record
        # it as a typed fact the resolver reads to SKIP rather than dispatch.
        reasoning_with_forced_tool_choice_supported=False,
        display_name="DeepSeek International",
        protocol="openai-chat",
        region="global",
        base_url="https://api.deepseek.com",
        auth_secret_id="deepseek_api_key",
        default_model="deepseek-flash",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=(
            f"Verified against DeepSeek V4 API docs on {DEEPSEEK_V4_VERIFIED_ON}. "
            "deepseek-chat and deepseek-reasoner are preserved compatibility aliases."
        ),
        source_urls=(
            "https://api-docs.deepseek.com/",
            "https://api-docs.deepseek.com/quick_start/pricing/",
            "https://api-docs.deepseek.com/guides/anthropic_api",
        ),
        allow_custom_model=False,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "deepseek",
            "deepseek-flash",
            "deepseek-v4-flash",
            "deepseek-v4-pro",
            "deepseek-chat",
            "deepseek-reasoner",
            "deepseek-v4-flash-vision-exp",
        ),
    ),
    ProviderEndpoint(
        id="deepseek-intl-anthropic",
        provider_id="deepseek",
        reasoning_with_forced_tool_choice_supported=False,
        display_name="DeepSeek International Anthropic-Compatible",
        protocol="anthropic-messages",
        region="global",
        base_url="https://api.deepseek.com/anthropic",
        auth_secret_id="deepseek_api_key",
        default_model="deepseek-flash",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=f"Verified against DeepSeek Anthropic-compatible API docs on {DEEPSEEK_V4_VERIFIED_ON}.",
        source_urls=(
            "https://api-docs.deepseek.com/",
            "https://api-docs.deepseek.com/guides/anthropic_api",
            "https://api-docs.deepseek.com/quick_start/pricing/",
        ),
        allow_custom_model=False,
        default_budget_policy=_DEFAULT_BUDGET,
        # First-party formats share the same current model and pricing truth.
        models=_models(
            "deepseek",
            "deepseek-flash",
            "deepseek-v4-flash",
            "deepseek-v4-pro",
            "deepseek-v4-flash-vision-exp",
        ),
    ),
    ProviderEndpoint(
        id="deepseek-cn-openai",
        provider_id="deepseek",
        chat_dialect="deepseek",
        reasoning_with_forced_tool_choice_supported=False,
        display_name="DeepSeek China Endpoint",
        protocol="openai-chat",
        region="china",
        base_url="https://api.deepseek.com",
        auth_secret_id="deepseek_api_key",
        default_model="deepseek-v4-flash",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=(
            f"As of {LAST_VERIFIED_ON}, DeepSeek documents a single public API host at "
            "https://api.deepseek.com and does not publish a separate Mainland China endpoint."
        ),
        source_urls=(
            "https://api-docs.deepseek.com/",
            "https://api-docs.deepseek.com/zh-cn/",
        ),
        available=False,
        allow_custom_model=False,
        default_budget_policy=_DEFAULT_BUDGET,
        # This unavailable regional placeholder mirrors current V4 identities
        # without claiming that a distinct Mainland host exists.
        models=_models(
            "deepseek",
            _ref("deepseek-v4-flash", context=None, capabilities=(), metadata={}),
            _ref("deepseek-v4-pro", context=None, capabilities=(), metadata={}),
            _ref("deepseek-chat", context=None, capabilities=(), metadata={}),
            _ref("deepseek-reasoner", context=None, capabilities=(), metadata={}),
        ),
    ),
    ProviderEndpoint(
        id="moonshot-intl-openai",
        provider_id="moonshot",
        display_name="Moonshot / Kimi International OpenAI-Compatible",
        protocol="openai-chat",
        region="global",
        base_url="https://api.moonshot.ai/v1",
        auth_secret_id="moonshot_api_key_intl",
        default_model="kimi-k3",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=f"Verified against Moonshot international docs on {LAST_VERIFIED_ON}.",
        source_urls=(
            "https://platform.moonshot.ai/docs/guide/kimi-k2-5-quickstart",
            "https://platform.moonshot.ai/docs/pricing/chat",
            "https://platform.moonshot.ai/docs/guide/use-kimi-k2-thinking-model.en-US",
        ),
        metadata={
            "temperature_constraints": {
                "kimi-k2.5": {"thinking_enabled": 1.0, "thinking_disabled": 0.6},
                "kimi-k2.6": {"thinking_enabled": 1.0, "thinking_disabled": 0.6},
            },
            "default_thinking": {
                **dict.fromkeys(_KIMI_31, "provider_required_enabled"),
                "kimi-k3": "provider_required_enabled",
                "kimi-k2.5": "provider_default_enabled",
                "kimi-k2.6": "provider_default_enabled",
            },
            "thinking_min_output_budget_tokens": 16_000,
            "reasoning_budget_strategy": "thinking_enabled_min_tokens_floor",
        },
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "moonshot",
            "kimi-k3",
            "kimi-k2.7-code",
            "kimi-k2.7-code-highspeed",
            "kimi-k2.6",
            "kimi-k2.5",
            "kimi-k2",
            *_KIMI_31,
        ),
    ),
    ProviderEndpoint(
        id="moonshot-cn-openai",
        provider_id="moonshot",
        display_name="Moonshot / Kimi China OpenAI-Compatible",
        protocol="openai-chat",
        region="china",
        base_url="https://api.moonshot.cn/v1",
        auth_secret_id="moonshot_api_key_cn",
        default_model="kimi-k2.5",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=(
            f"Verified from Moonshot China-hosted examples and integration docs on {LAST_VERIFIED_ON}."
        ),
        source_urls=(
            "https://platform.moonshot.ai/docs/guide/use-kimi-vision-model",
            "https://platform.moonshot.ai/blog/posts/kimi-api-quick-start-guide",
        ),
        allow_custom_model=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "moonshot",
            _ref(
                "kimi-k2.5",
                capabilities=("chat", "json", "reasoning", "streaming", "tool_use", "vision"),
            ),
            _ref("kimi-k2", capabilities=()),
        ),
    ),
    ProviderEndpoint(
        id="moonshot-intl-anthropic",
        provider_id="moonshot",
        display_name="Moonshot / Kimi Anthropic-Compatible",
        protocol="anthropic-messages",
        region="global",
        base_url="https://api.moonshot.ai/anthropic",
        auth_secret_id="moonshot_api_key_intl",
        default_model="kimi-k2.5",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=f"Verified from Moonshot Claude Code / Anthropic-compatible docs on {LAST_VERIFIED_ON}.",
        source_urls=("https://platform.moonshot.ai/docs/guide/agent-support.en-US",),
        allow_custom_model=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "moonshot",
            _ref("kimi-k2.5", capabilities=("chat", "reasoning", "streaming", "tool_use")),
        ),
    ),
    ProviderEndpoint(
        id="dashscope-intl-openai",
        provider_id="dashscope",
        display_name="DashScope International (Singapore)",
        protocol="openai-chat",
        region="singapore",
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        auth_secret_id="dashscope_api_key_intl",
        default_model="qwen3.8-max",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=(
            f"Verified from Alibaba Cloud regional endpoint docs on {LAST_VERIFIED_ON}. "
            "Pricing is region- and model-specific, and several models use tiered billing."
        ),
        source_urls=(
            "https://www.alibabacloud.com/help/en/model-studio/models",
            "https://www.alibabacloud.com/help/en/model-studio/newly-released-models",
            "https://help.aliyun.com/zh/model-studio/regions/",
            "https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope",
            "https://help.aliyun.com/zh/model-studio/billing-for-text-rerank",
        ),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "dashscope",
            "qwen3.8-max",
            "qwen3.8-flash",
            "qwen3.8-27b",
            "qwen3.7-plus",
            "kimi-k3",
            "kimi-k2.7-code",
            "deepseek-v4-pro",
            "deepseek-v4-flash",
            "ZHIPU/GLM-5.3",
            "glm-5.2",
            _ref("qwen-plus", context=129_024, max_output=16_384),
            _ref("qwen-max", context=30_720, max_output=8_192),
            _ref("qwen-flash", context=997_952, max_output=32_768),
            _ref("qwen3-vl-plus", context=260_096, max_output=32_768),
            _ref("qwen3-coder-plus", context=997_952, max_output=65_536),
            _ref("qwen3-coder-flash", context=997_952, max_output=65_536),
            "qwen-vl-max",
            "qwen3.8-2.4t-a95b",
            "qwen3.7-max",
            "qwen3.7-flash",
            *_QWEN_4,
        ),
    ),
    ProviderEndpoint(
        id="dashscope-cn-beijing-openai",
        provider_id="dashscope",
        display_name="DashScope China Beijing",
        protocol="openai-chat",
        region="beijing",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        auth_secret_id="dashscope_api_key_cn",
        default_model="qwen-plus",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=(
            f"Verified from Alibaba Cloud regional endpoint docs on {LAST_VERIFIED_ON}. "
            "Pricing is region- and model-specific, and several models use tiered billing."
        ),
        source_urls=(
            "https://help.aliyun.com/zh/model-studio/regions/",
            "https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope",
            "https://help.aliyun.com/zh/model-studio/developer-reference/sensevoice-billing",
        ),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "dashscope",
            "qwen-plus",
            "qwen-max",
            "qwen-flash",
            "qwen3-coder-plus",
            "qwen3-coder-flash",
        ),
    ),
    ProviderEndpoint(
        id="dashscope-cn-hongkong-openai",
        provider_id="dashscope",
        display_name="DashScope China Hong Kong",
        protocol="openai-chat",
        region="hong-kong",
        base_url="https://{workspace_id}.cn-hongkong.maas.aliyuncs.com",
        auth_secret_id="dashscope_api_key_cn",
        default_model="qwen-plus",
        capabilities=("chat",),
        notes=(
            f"As of {LAST_VERIFIED_ON}, Alibaba's generic OpenAI-compatible docs list Beijing, Singapore, "
            "and Virginia endpoints. Hong Kong appears only via workspace-specific MAAS domains, so this "
            "endpoint is exposed as unavailable until an account-specific host is confirmed."
        ),
        source_urls=("https://help.aliyun.com/zh/model-studio/regions/",),
        available=False,
        allow_custom_model=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "dashscope",
            _ref("qwen-plus", default_output=None, capabilities=()),
        ),
    ),
    ProviderEndpoint(
        id="dashscope-us-openai",
        provider_id="dashscope",
        display_name="DashScope US Virginia",
        protocol="openai-chat",
        region="us-virginia",
        base_url="https://dashscope-us.aliyuncs.com/compatible-mode/v1",
        auth_secret_id="dashscope_api_key_us",
        default_model="qwen-plus-us",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=(
            f"Verified from Alibaba Cloud regional endpoint docs on {LAST_VERIFIED_ON}. "
            "US-only models typically use a -us suffix."
        ),
        source_urls=(
            "https://help.aliyun.com/zh/model-studio/regions/",
            "https://help.aliyun.com/zh/model-studio/qwen-mt-api",
        ),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "dashscope",
            "qwen-plus-us",
            "qwen-max-us",
            "qwen-flash-us",
        ),
    ),
    ProviderEndpoint(
        id="openrouter-global-openai",
        provider_id="openrouter",
        display_name="OpenRouter Global",
        protocol="openai-chat",
        region="global",
        base_url="https://openrouter.ai/api/v1",
        auth_secret_id="openrouter_api_key",
        default_model="openai/gpt-4o",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision", "selection"),
        notes=(
            f"Verified from OpenRouter API docs on {LAST_VERIFIED_ON}. "
            "The endpoint injects HTTP-Referer and X-OpenRouter-Title when configured."
        ),
        source_urls=(
            "https://openrouter.ai/docs/api-reference/overview/",
            "https://openrouter.ai/docs/app-attribution",
            "https://openrouter.ai/docs/api-reference/list-available-models",
        ),
        allow_custom_model=True,
        supports_model_listing=True,
        runtime_header_ids={
            "HTTP-Referer": "openrouter_http_referer",
            "X-OpenRouter-Title": "openrouter_title",
        },
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "openrouter",
            "openai/gpt-4o",
            "anthropic/claude-sonnet-4.5",
            "deepseek/deepseek-chat",
        ),
    ),
    ProviderEndpoint(
        id="zai-global-openai",
        provider_id="glm",
        display_name="Z.AI Global OpenAI-Compatible",
        protocol="openai-chat",
        region="global",
        base_url="https://api.z.ai/api/paas/v4",
        auth_secret_id="zai_api_key",
        default_model="glm-5.3",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision", "cache"),
        notes=f"Verified from Z.AI global docs on {LAST_VERIFIED_ON}.",
        source_urls=(
            "https://docs.z.ai/guides/llm/glm-5.3",
            "https://docs.z.ai/guides/vlm/glm-5.3-flash",
            GLM_52_DOC_URL,
            "https://docs.z.ai/guides/develop/openai/python",
            GLM_52_PRICING_URL,
        ),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "glm",
            "glm-5.3",
            "glm-5.3-flash",
            "glm-5.2",
            _ref("glm-5.1", context=200_000, max_output=131_072),
            _ref("glm-5", context=128_000, max_output=131_072),
            _ref("glm-5-turbo", context=128_000, max_output=131_072),
            _ref("glm-4.7", context=128_000, max_output=131_072),
            "glm-4.6",
            "glm-4.5",
            _ref("glm-4.5-air", context=96_000, max_output=98_304),
            "glm-5v-turbo",
            _ref("glm-4.6v", context=32_768, max_output=32_768),
            "glm-4.7-flash",
            "glm-4.5-flash",
            *_GLM_NEW,
        ),
    ),
    ProviderEndpoint(
        id="zai-coding-openai",
        provider_id="glm",
        # Coding-plan (quota) endpoint keyed by the separate zai_coding_api_key
        # coding secret; per-token pricing is N/A, usage is tracked against quota.
        pricing_mode="quota",
        display_name="Z.AI Coding OpenAI-Compatible",
        protocol="openai-chat",
        region="global",
        base_url="https://api.z.ai/api/coding/paas/v4",
        auth_secret_id="zai_coding_api_key",
        default_model="glm-5.3",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "predicted_outputs"),
        notes=f"Verified from Z.AI coding-plan docs on {LAST_VERIFIED_ON}.",
        source_urls=(
            GLM_52_DOC_URL,
            "https://docs.z.ai/devpack/latest-model",
            "https://docs.z.ai/devpack/tool/cline",
            "https://docs.z.ai/devpack/using5.1",
            GLM_52_PRICING_URL,
        ),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "glm",
            "glm-5.3",
            "glm-5.3-flash",
            "glm-5.2",
            _ref("glm-5.1", context=200_000, max_output=131_072),
            "glm-5",
            "glm-5-turbo",
            "glm-4.7",
            "glm-4.6",
            "glm-4.5",
            "glm-4.5-air",
            *_GLM_NEW,
        ),
    ),
    ProviderEndpoint(
        id="zai-coding-anthropic",
        provider_id="glm",
        # Coding-plan (quota) endpoint keyed by the separate zai_coding_api_key
        # coding secret; per-token pricing is N/A, usage is tracked against quota.
        pricing_mode="quota",
        display_name="Z.AI Coding Anthropic-Compatible",
        protocol="anthropic-messages",
        region="global",
        base_url="https://api.z.ai/api/anthropic",
        auth_secret_id="zai_coding_api_key",
        default_model="glm-5.3",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=f"Verified from Z.AI Claude Code docs on {LAST_VERIFIED_ON}.",
        source_urls=(
            GLM_52_DOC_URL,
            "https://docs.z.ai/devpack/latest-model",
            "https://docs.z.ai/devpack/tool/claude",
            GLM_52_PRICING_URL,
        ),
        allow_custom_model=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "glm",
            "glm-5.3",
            "glm-5.3-flash",
            "glm-5.2",
            _ref("glm-5.1", context=200_000, max_output=131_072, default_output=None),
            "glm-5",
            "glm-5-turbo",
            "glm-4.7",
            "glm-4.6",
            "glm-4.5",
            "glm-4.5-air",
            *_GLM_NEW,
        ),
    ),
    ProviderEndpoint(
        id="glm-cn-openai",
        provider_id="glm",
        display_name="GLM China OpenAI-Compatible",
        protocol="openai-chat",
        region="china",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        auth_secret_id="glm_api_key_cn",
        default_model="glm-5.3",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=(
            f"Verified from BigModel China OpenAI-compatible docs on {LAST_VERIFIED_ON}. "
            "Exact pricing in CNY varies by model family and promo state."
        ),
        source_urls=(
            GLM_52_DOC_URL,
            "https://docs.bigmodel.cn/api-reference",
            "https://docs.bigmodel.cn/cn/guide/develop/http/introduction",
            "https://docs.bigmodel.cn/cn/guide/models/text/glm-4.5",
        ),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "glm",
            "glm-5.3",
            "glm-5.3-flash",
            "glm-5.2",
            "glm-5.1",
            "glm-5",
            "glm-5-turbo",
            "glm-4.7",
            "glm-4.6",
            "glm-4.5",
            # Intentional CN-currency divergence from the global USD declaration
            # (recorded in INTENTIONAL_PRICE_OVERRIDES so the lint treats it as an
            # operator-signed-off override, not accidental drift).
            _ref(
                "glm-4.5-air",
                default_output=None,
                pricing=_pricing(
                    currency="CNY",
                    input=0.8,
                    output=2.0,
                    notes="Per-million-token pricing referenced from the GLM-4.5 China model page.",
                    source_url=_GLM_CN_AIR_PRICING_URL,
                ),
            ),
            "glm-4.6v",
            *_GLM_CN_NEW,
        ),
    ),
    ProviderEndpoint(
        id="glm-cn-coding-openai",
        provider_id="glm",
        # Coding-plan (quota) endpoint keyed by the separate glm_coding_api_key_cn
        # coding secret; per-token pricing is N/A, usage is tracked against quota.
        pricing_mode="quota",
        display_name="GLM China Coding OpenAI-Compatible",
        protocol="openai-chat",
        region="china",
        base_url="https://open.bigmodel.cn/api/coding/paas/v4",
        auth_secret_id="glm_coding_api_key_cn",
        default_model="glm-5.3",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=f"Verified from BigModel coding-plan / OpenClaw docs on {LAST_VERIFIED_ON}.",
        source_urls=(
            GLM_52_DOC_URL,
            "https://docs.z.ai/devpack/latest-model",
            "https://docs.bigmodel.cn/cn/coding-plan/benefits/autoglm-openclaw",
        ),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "glm",
            "glm-5.3",
            "glm-5.3-flash",
            "glm-5.2",
            "glm-5.1",
            "glm-5",
            "glm-5-turbo",
            "glm-4.7",
            "glm-4.6",
            "glm-4.5",
            "glm-4.5-air",
            *_GLM_CN_NEW,
        ),
    ),
    ProviderEndpoint(
        id="glm-cn-anthropic",
        provider_id="glm",
        display_name="GLM China Anthropic-Compatible",
        protocol="anthropic-messages",
        region="china",
        base_url="https://open.bigmodel.cn/api/anthropic",
        auth_secret_id="glm_api_key_cn",
        default_model="glm-5.3",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=f"Verified from BigModel Anthropic-compatible docs on {LAST_VERIFIED_ON}.",
        source_urls=(
            GLM_52_DOC_URL,
            "https://docs.z.ai/devpack/latest-model",
            "https://docs.bigmodel.cn/cn/guide/develop/claude/introduction",
        ),
        allow_custom_model=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "glm",
            "glm-5.3",
            "glm-5.3-flash",
            "glm-5.2",
            "glm-5.1",
            "glm-5",
            "glm-5-turbo",
            "glm-4.7",
            "glm-4.6",
            "glm-4.5",
            "glm-4.5-air",
            *_GLM_CN_NEW,
        ),
    ),
    ProviderEndpoint(
        id="minimax-global-openai",
        provider_id="minimax",
        display_name="MiniMax Global OpenAI-Compatible",
        protocol="openai-chat",
        region="global",
        base_url="https://api.minimax.io/v1",
        auth_secret_id="minimax_api_key_global",
        default_model="MiniMax-M3",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=f"Verified from MiniMax docs on {LAST_VERIFIED_ON}.",
        source_urls=(
            "https://platform.minimax.io/docs/guides/models-intro",
            "https://platform.minimaxi.com/docs/guides/text-m2-function-call",
            "https://platform.minimaxi.com/docs/api-reference/text-anthropic-api",
        ),
        metadata={
            "reasoning_format": "openai_reasoning_details_or_inline_think_tags",
            "requires_assistant_history_preservation": True,
            "unknown_model_behavior": "may_accept_without_provider_error",
        },
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "minimax",
            "MiniMax-M3",
            "MiniMax-M2.7",
            "MiniMax-M2.7-highspeed",
            _ref("MiniMax-M2.5", max_output=8_192),
            "MiniMax-M2.5-highspeed",
            _ref("MiniMax-M2.1", max_output=8_192),
            "MiniMax-M2.1-highspeed",
            _ref("MiniMax-M2", max_output=8_192),
            *(_ref(slug, metadata={**(decl.metadata or {}), "tool_choice_modes": ["auto", "required", "named"]})
              for slug, decl in _MINIMAX_NEW.items()),
        ),
    ),
    ProviderEndpoint(
        id="minimax-cn-openai",
        provider_id="minimax",
        display_name="MiniMax China OpenAI-Compatible",
        protocol="openai-chat",
        region="china",
        base_url="https://api.minimaxi.com/v1",
        auth_secret_id="minimax_api_key_cn",
        default_model="MiniMax-M2.7",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=f"Verified from MiniMax coding-tool docs on {LAST_VERIFIED_ON}.",
        source_urls=("https://platform.minimax.io/docs/guides/text-ai-coding-tools",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "minimax",
            _ref("MiniMax-M2.7", context=None),
            _ref("MiniMax-M2.5", context=None),
            _ref("MiniMax-M2.1", context=None),
        ),
    ),
    ProviderEndpoint(
        id="minimax-global-anthropic",
        provider_id="minimax",
        display_name="MiniMax Global Anthropic-Compatible",
        protocol="anthropic-messages",
        region="global",
        base_url="https://api.minimax.io/anthropic",
        auth_secret_id="minimax_api_key_global",
        default_model="MiniMax-M3",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "cache"),
        notes=f"Verified from MiniMax Anthropic-compatible docs on {LAST_VERIFIED_ON}.",
        source_urls=(
            "https://platform.minimaxi.com/docs/api-reference/text-anthropic-api",
            "https://platform.minimaxi.com/docs/guides/text-m2-function-call",
        ),
        metadata={
            "reasoning_format": "anthropic_thinking_blocks",
            "requires_assistant_history_preservation": True,
            "unknown_model_behavior": "may_accept_without_provider_error",
        },
        allow_custom_model=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "minimax",
            "MiniMax-M3",
            "MiniMax-M2.7",
            "MiniMax-M2.7-highspeed",
            _ref("MiniMax-M2.5", max_output=8_192),
            "MiniMax-M2.5-highspeed",
            _ref("MiniMax-M2.1", max_output=8_192),
            "MiniMax-M2.1-highspeed",
            _ref("MiniMax-M2", max_output=8_192),
            *(_ref(slug, metadata={**(decl.metadata or {}), "tool_choice_modes": ["auto"]})
              for slug, decl in _MINIMAX_NEW.items()),
        ),
    ),
    ProviderEndpoint(
        id="minimax-cn-anthropic",
        provider_id="minimax",
        display_name="MiniMax China Anthropic-Compatible",
        protocol="anthropic-messages",
        region="china",
        base_url="https://api.minimaxi.com/anthropic",
        auth_secret_id="minimax_api_key_cn",
        default_model="MiniMax-M3",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=f"Verified from MiniMax coding-tool docs on {LAST_VERIFIED_ON}.",
        source_urls=(
            "https://platform.minimax.io/docs/guides/text-ai-coding-tools",
            "https://platform.minimax.io/docs/coding-plan/claude-code",
        ),
        allow_custom_model=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "minimax",
            "MiniMax-M3",
            _ref("MiniMax-M2.7", context=None),
            _ref("MiniMax-M2.5", context=None),
        ),
    ),
    ProviderEndpoint(
        id="groq-global-openai",
        provider_id="groq",
        strips_reasoning_content_in_history=True,
        display_name="Groq Global",
        protocol="openai-chat",
        region="global",
        base_url="https://api.groq.com/openai/v1",
        auth_secret_id="groq_api_key",
        default_model="openai/gpt-oss-120b",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=f"Verified from Groq API docs on {LAST_VERIFIED_ON}.",
        source_urls=(
            "https://console.groq.com/docs/api-reference",
            "https://console.groq.com/docs/models",
        ),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "groq",
            "qwen/qwen3.8-27b",
            "qwen/qwen3.6-27b",
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
        ),
    ),
    ProviderEndpoint(
        id="xai-oauth-responses",
        provider_id="xai-oauth",
        display_name="xAI Grok OAuth (SuperGrok)",
        protocol="xai-responses",
        # Promoted transport-divergence fact (see transports/xai.py): the xAI
        # SuperGrok Responses backend only serves a streamed transport. It clamps
        # (does not reject) an explicit max_tokens, so rejects_explicit_max_tokens
        # stays False here.
        requires_streaming=True,
        region="global",
        base_url="https://api.x.ai/v1",
        auth_secret_id=XAI_AUTH_SETTING_ID,
        pricing_mode="subscription",
        default_model="grok-4.6",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes="Uses the configured SuperGrok OAuth credential.",
        source_urls=(
            "https://api.x.ai/docs",
            "https://api.x.ai/v1/models",
        ),
        allow_custom_model=False,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={
            "auth_source": "configured OAuth credential",
            "auth_mode": "supergrok_oauth",
            "provider_endpoint": "/v1/responses",
            "live_verified_on": CURRENT_INVENTORY_VERIFIED_ON,
            "streaming_required": True,
            "model_listing_policy": "validated_static_compatibility_overlay",
        },
        models=_models(
            "xai-oauth",
            "grok-4.20-0309-non-reasoning",
            "grok-4.20-0309-reasoning",
            "grok-4.20-multi-agent-0309",
            "grok-4.3",
            "grok-4.5",
            "grok-4.6",
            "grok-build-0.1",
            "grok-build",
            "grok-composer-2.5-fast",
            "grok-4.7",
        ),
    ),
    ProviderEndpoint(
        id="cerebras-global-openai",
        provider_id="cerebras",
        display_name="Cerebras Global",
        protocol="openai-chat",
        region="global",
        base_url="https://api.cerebras.ai/v1",
        auth_secret_id="cerebras_api_key",
        default_model="gpt-oss-120b",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "predicted_outputs"),
        notes=f"Verified from Cerebras docs on {LAST_VERIFIED_ON}.",
        source_urls=(
            "https://inference-docs.cerebras.ai/",
            "https://inference-docs.cerebras.ai/resources/openai",
            "https://inference-docs.cerebras.ai/models/overview",
            "https://inference-docs.cerebras.ai/support/pricing",
        ),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        models=_models(
            "cerebras",
            "gpt-oss-120b",
            "qwen-3-235b-a22b-instruct-2507",
            "zai-glm-4.7",
        ),
    ),
)



def _seed_models(
    model_ids: Iterable[str],
    *,
    capabilities: Iterable[str] = ("chat", "streaming", "json"),
    metadata: dict[str, object] | None = None,
) -> tuple[EndpointModel, ...]:
    """Build simple catalogue seed rows for onboarding-added providers."""
    return tuple(
        _model(model_id, model_id, capabilities=capabilities, metadata=metadata)
        for model_id in model_ids
    )


_EXTRA_ENDPOINTS: tuple[ProviderEndpoint, ...] = (
    ProviderEndpoint(
        id="antigravity-cli",
        provider_id="antigravity-cli",
        display_name="Google Antigravity CLI",
        protocol="antigravity-acp",
        region="global",
        base_url="https://antigravity.google",
        auth_secret_id="antigravity_cli_oauth_access_token",
        default_model="gemini-4-carbon",
        pricing_mode="subscription",
        capabilities=("chat", "streaming", "json", "reasoning", "vision"),
        notes=(
            "Uses the official Google Antigravity CLI (`agy acp`) consumer sign-in "
            "in an isolated --gemini-dir. Mirrors the latest Oh My Pi "
            "antigravity-cli flow; the user's global agy/keychain account is not swapped."
        ),
        source_urls=("https://antigravity.google/",),
        allow_custom_model=True,
        supports_model_listing=False,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={
            "auth_mode": "antigravity_cli_oauth",
            "provider_endpoint": "agy acp",
            "onboarding": {"kind": "oauth", "flow": "antigravity-cli"},
            "upstream_source": "oh-my-pi antigravity-cli 19.8.14",
        },
        models=(
            _model("gemini-4-carbon", "Gemini 4 Carbon", context=1_048_576, max_output=262_144,
                   capabilities=("chat", "streaming", "json", "reasoning", "vision")),
            _model("gemini-4-argon", "Gemini 4 Argon", context=1_048_576, max_output=65_536,
                   capabilities=("chat", "streaming", "json", "reasoning", "vision")),
            _model("gemini-4-hydrogen", "Gemini 4 Hydrogen", context=1_048_576, max_output=262_144,
                   capabilities=("chat", "streaming", "json", "reasoning", "vision")),
            _model("gemini-4-neon", "Gemini 4 Neon", context=1_048_576, max_output=262_144,
                   capabilities=("chat", "streaming", "json", "reasoning", "vision")),
            _model("gemini-helium", "Gemini Helium", context=1_048_576, max_output=262_144,
                   capabilities=("chat", "streaming", "json", "reasoning", "vision")),
            _model("gemini-3.8-flash", "Gemini 3.8 Flash", context=1_048_576, max_output=65_536,
                   capabilities=("chat", "streaming", "json", "reasoning", "vision")),
            _model("claude-opus-5-5", "Claude Opus 5.5", context=1_000_000, max_output=128_000,
                   capabilities=("chat", "streaming", "json", "reasoning", "vision")),
            _model("claude-sonnet-5-5", "Claude Sonnet 5.5", context=1_000_000, max_output=128_000,
                   capabilities=("chat", "streaming", "json", "reasoning", "vision")),
            _model("gpt-oss-120b-medium", "GPT-OSS 120B (Medium)", context=131_072, max_output=32_768,
                   capabilities=("chat", "streaming", "json", "reasoning")),
        ),
    ),
    ProviderEndpoint(
        id="zai-coding-oauth-anthropic",
        provider_id="zai-coding-plan",
        display_name="Z.ai GLM Coding Plan (OAuth sign-in)",
        protocol="anthropic-messages",
        region="global",
        base_url="https://api.z.ai/api/anthropic",
        auth_secret_id="zai_coding_oauth_access_token",
        default_model="glm-5.3",
        pricing_mode="quota",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=(
            "GLM Coding Plan OAuth sign-in mirrors Oh My Pi: OAuth token exchange, "
            "business login, then a project access token provisioned under llm-kit's key."
        ),
        source_urls=("https://chat.z.ai/", "https://docs.z.ai/"),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={
            "auth_mode": "zai_coding_plan_oauth",
            "onboarding": {"kind": "oauth", "flow": "zai-coding-plan"},
            "upstream_source": "oh-my-pi zai-coding-plan 19.8.14",
        },
        models=_seed_models(
            ("glm-5.3", "glm-5.3-flash", "glm-5.2", "glm-5.1", "glm-5",
             "glm-5-turbo", "glm-4.7", "glm-4.6", "glm-5v-turbo", "glm-4.6v"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        ),
    ),
    ProviderEndpoint(
        id="kimi-code-global",
        provider_id="kimi-code-global",
        display_name="Kimi Code Global (kimi.ai)",
        protocol="openai-chat",
        region="global",
        base_url="https://api.kimi.ai/coding/v1",
        auth_secret_id="kimi_code_global_oauth_access_token",
        default_model="kimi-for-coding",
        pricing_mode="quota",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=(
            "Kimi Code global deployment (kimi.ai) with device-code OAuth or "
            "KIMI_CODE_GLOBAL_API_KEY; uses Kimi CLI fingerprint headers."
        ),
        source_urls=("https://platform.kimi.ai/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={
            "auth_mode": "kimi_code_oauth",
            "onboarding": {"kind": "oauth", "flow": "kimi-code-global"},
            "upstream_source": "oh-my-pi kimi-code-global 19.8.14",
            "requires_kimi_headers": True,
        },
        models=_seed_models(
            ("kimi-for-coding", "kimi-for-coding-highspeed", "k3", "k3-256k",
             "k3.1-pro", "k3.1-pro-highspeed", "k3.2-flash", "kimi-k2.5",
             "kimi-k2.7-code", "kimi-k2.7-code-highspeed"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        ),
    ),
    ProviderEndpoint(
        id="kimi-code",
        provider_id="kimi-code",
        display_name="Kimi Code China (kimi.com)",
        protocol="openai-chat",
        region="china",
        base_url="https://api.kimi.com/coding/v1",
        auth_secret_id="kimi_code_oauth_access_token",
        default_model="kimi-for-coding",
        pricing_mode="quota",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=(
            "Kimi Code mainland-China deployment (kimi.com); accounts/tokens are "
            "separate from the global deployment. Device-code OAuth or KIMI_API_KEY."
        ),
        source_urls=("https://platform.kimi.com/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={
            "auth_mode": "kimi_code_oauth",
            "onboarding": {"kind": "oauth", "flow": "kimi-code"},
            "upstream_source": "oh-my-pi kimi-code 19.8.14",
            "requires_kimi_headers": True,
        },
        models=_seed_models(
            ("kimi-for-coding", "kimi-for-coding-highspeed", "k3", "k3-256k",
             "k3.1-pro", "k3.1-pro-highspeed", "k3.2-flash", "kimi-k2.5",
             "kimi-k2.7-code", "kimi-k2.7-code-highspeed"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        ),
    ),
    ProviderEndpoint(
        id="alibaba-coding-plan-intl",
        provider_id="alibaba-coding-plan",
        display_name="Alibaba Coding Plan International",
        protocol="openai-chat",
        region="global",
        base_url="https://coding-intl.dashscope.aliyuncs.com/v1",
        auth_secret_id="alibaba_coding_plan_api_key",
        default_model="qwen3.7-plus",
        pricing_mode="quota",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes="Alibaba Model Studio Coding Plan international endpoint.",
        source_urls=("https://modelstudio.console.alibabacloud.com/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "alibaba-coding-plan"},
                  "upstream_source": "oh-my-pi alibaba-coding-plan 19.8.14"},
        models=_seed_models(
            ("qwen3.8-max-preview", "qwen3.8-max", "qwen3.8-flash", "qwen3.7-max",
             "qwen3.7-plus", "qwen3.6-flash", "glm-5.2", "deepseek-v4-pro"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        ),
    ),
    ProviderEndpoint(
        id="alibaba-coding-plan-cn",
        provider_id="alibaba-coding-plan",
        display_name="Alibaba Coding Plan China",
        protocol="openai-chat",
        region="china",
        base_url="https://coding.dashscope.aliyuncs.com/v1",
        auth_secret_id="alibaba_coding_plan_cn_api_key",
        default_model="qwen3.7-plus",
        pricing_mode="quota",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes="Alibaba Bailian Coding Plan mainland-China endpoint.",
        source_urls=("https://bailian.console.aliyun.com/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "alibaba-coding-plan"},
                  "upstream_source": "oh-my-pi alibaba-coding-plan 19.8.14"},
        models=_seed_models(
            ("qwen3.8-max-preview", "qwen3.8-max", "qwen3.8-flash", "qwen3.7-max",
             "qwen3.7-plus", "qwen3.6-flash", "glm-5.2", "deepseek-v4-pro"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        ),
    ),
    ProviderEndpoint(
        id="alibaba-token-plan-intl",
        provider_id="alibaba-token-plan",
        display_name="QwenCloud Token Plan International",
        protocol="openai-chat",
        region="global",
        base_url="https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
        auth_secret_id="alibaba_token_plan_api_key",
        default_model="qwen3.7-plus",
        pricing_mode="quota",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes="QwenCloud Token Plan International (Singapore) endpoint.",
        source_urls=("https://home.qwencloud.com/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "alibaba-token-plan"},
                  "upstream_source": "oh-my-pi alibaba-token-plan 19.8.14"},
        models=_seed_models(
            ("qwen3.8-max-preview", "qwen3.8-max", "qwen3.8-flash", "qwen3.7-max",
             "qwen3.7-plus", "qwen3.6-flash", "qwen4-max", "glm-5.2", "deepseek-v4-pro"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        ),
    ),
    ProviderEndpoint(
        id="alibaba-token-plan-cn",
        provider_id="alibaba-token-plan",
        display_name="QwenCloud Token Plan China",
        protocol="openai-chat",
        region="china",
        base_url="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
        auth_secret_id="alibaba_token_plan_cn_api_key",
        default_model="qwen3.7-plus",
        pricing_mode="quota",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes="QwenCloud Token Plan China (Beijing) endpoint.",
        source_urls=("https://www.aliyun.com/benefit/scene/tokenplan",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "alibaba-token-plan"},
                  "upstream_source": "oh-my-pi alibaba-token-plan 19.8.14"},
        models=_seed_models(
            ("qwen3.8-max-preview", "qwen3.8-max", "qwen3.8-flash", "qwen3.7-max",
             "qwen3.7-plus", "qwen3.6-flash", "qwen4-max", "glm-5.2", "deepseek-v4-pro"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        ),
    ),
    ProviderEndpoint(
        id="qwen-portal-openai",
        provider_id="qwen-portal",
        display_name="Qwen Portal",
        protocol="openai-chat",
        region="global",
        base_url="https://portal.qwen.ai/v1",
        auth_secret_id="qwen_portal_api_key",
        default_model="coder-model",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes="Qwen Portal OpenAI-compatible endpoint (Qwen OAuth token or API key).",
        source_urls=("https://chat.qwen.ai/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "qwen-portal"},
                  "upstream_source": "oh-my-pi qwen-portal 19.8.14"},
        models=_seed_models(
            ("coder-model", "qwen3-coder-plus", "qwen3-coder-flash", "qwen3.7-plus",
             "qwen3.8-max"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        ),
    ),
    ProviderEndpoint(
        id="qianfan-openai",
        provider_id="qianfan",
        display_name="Baidu Qianfan",
        protocol="openai-chat",
        region="china",
        base_url="https://qianfan.baidubce.com/v2",
        auth_secret_id="qianfan_api_key",
        default_model="deepseek-v3.2",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes="Baidu Qianfan OpenAI-compatible v2 endpoint.",
        source_urls=("https://console.bce.baidu.com/qianfan/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "qianfan"},
                  "upstream_source": "oh-my-pi qianfan 19.8.14"},
        models=_seed_models(
            ("deepseek-v3.2", "ernie-5.0-thinking-preview", "ernie-5.1",
             "ernie-5.5-flash-preview", "ernie-x1.1-preview"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        ),
    ),
    ProviderEndpoint(
        id="siliconflow-global",
        provider_id="siliconflow",
        display_name="SiliconFlow Global",
        protocol="openai-chat",
        region="global",
        base_url="https://api.siliconflow.com/v1",
        auth_secret_id="siliconflow_api_key",
        default_model="zai-org/GLM-5.1",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes="SiliconFlow global OpenAI-compatible endpoint with live model discovery.",
        source_urls=("https://cloud.siliconflow.com/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "siliconflow"},
                  "upstream_source": "oh-my-pi siliconflow 19.8.14"},
        models=_seed_models(
            ("zai-org/GLM-5.1", "zai-org/GLM-5.3", "deepseek-ai/DeepSeek-V4-Pro",
             "deepseek-ai/DeepSeek-V4.1-Flash", "Qwen/Qwen3.8-27B",
             "moonshotai/Kimi-K3", "minimaxai/Minimax-M3"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        ),
    ),
    ProviderEndpoint(
        id="siliconflow-cn",
        provider_id="siliconflow-cn",
        display_name="SiliconFlow China",
        protocol="openai-chat",
        region="china",
        base_url="https://api.siliconflow.cn/v1",
        auth_secret_id="siliconflow_cn_api_key",
        default_model="deepseek-ai/DeepSeek-V4-Pro",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes="SiliconFlow China OpenAI-compatible endpoint with live model discovery.",
        source_urls=("https://cloud.siliconflow.cn/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "siliconflow-cn"},
                  "upstream_source": "oh-my-pi siliconflow-cn 19.8.14"},
        models=_seed_models(
            ("deepseek-ai/DeepSeek-V4-Pro", "deepseek-ai/DeepSeek-V4.1-Flash",
             "zai-org/GLM-5.1", "zai-org/GLM-5.3", "Qwen/Qwen3.8-27B",
             "moonshotai/Kimi-K3", "minimaxai/Minimax-M3"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        ),
    ),
    ProviderEndpoint(
        id="stepfun-openai",
        provider_id="stepfun",
        display_name="StepFun",
        protocol="openai-chat",
        region="global",
        base_url="https://api.stepfun.ai/v1",
        auth_secret_id="stepfun_api_key",
        default_model="step-5-preview",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes="StepFun Open Platform OpenAI-compatible endpoint.",
        source_urls=("https://platform.stepfun.ai/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "stepfun"},
                  "upstream_source": "oh-my-pi stepfun 19.8.14"},
        models=_seed_models(
            ("step-5-preview", "step-3.7-flash", "step-3.5-flash", "step-3.5-flash-2603"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        ),
    ),
    ProviderEndpoint(
        id="xiaomi-standard",
        provider_id="xiaomi",
        display_name="Xiaomi MiMo",
        protocol="openai-chat",
        region="global",
        base_url="https://api.xiaomimimo.com/v1",
        auth_secret_id="xiaomi_api_key",
        default_model="mimo-v2.6-flash",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes="Xiaomi MiMo standard OpenAI-compatible endpoint.",
        source_urls=("https://platform.xiaomimimo.com/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "xiaomi"},
                  "upstream_source": "oh-my-pi xiaomi 19.8.14"},
        models=_seed_models(
            ("mimo-v2.6-flash", "mimo-v2.6-pro", "mimo-v2.6-pro-ultraspeed",
             "mimo-v2-pro", "mimo-v2-flash", "mimo-v2-omni"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        ),
    ),
    ProviderEndpoint(
        id="xiaomi-token-plan-sgp",
        provider_id="xiaomi-token-plan-sgp",
        display_name="Xiaomi Token Plan (Singapore)",
        protocol="openai-chat",
        region="global",
        base_url="https://token-plan-sgp.xiaomimimo.com/v1",
        auth_secret_id="xiaomi_token_plan_sgp_api_key",
        default_model="mimo-v2.6-flash",
        pricing_mode="quota",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes="Xiaomi MiMo Token Plan Singapore endpoint.",
        source_urls=("https://platform.xiaomimimo.com/console/plan-manage",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "xiaomi-token-plan"},
                  "upstream_source": "oh-my-pi xiaomi-token-plan-sgp 19.8.14"},
        models=_seed_models(
            ("mimo-v2.6-flash", "mimo-v2.6-pro", "mimo-v2.6-pro-ultraspeed",
             "mimo-v2-pro", "mimo-v2-omni"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        ),
    ),
    ProviderEndpoint(
        id="xiaomi-token-plan-ams",
        provider_id="xiaomi-token-plan-ams",
        display_name="Xiaomi Token Plan (Europe)",
        protocol="openai-chat",
        region="europe",
        base_url="https://token-plan-ams.xiaomimimo.com/v1",
        auth_secret_id="xiaomi_token_plan_ams_api_key",
        default_model="mimo-v2.6-flash",
        pricing_mode="quota",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes="Xiaomi MiMo Token Plan Europe endpoint.",
        source_urls=("https://platform.xiaomimimo.com/console/plan-manage",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "xiaomi-token-plan"},
                  "upstream_source": "oh-my-pi xiaomi-token-plan-ams 19.8.14"},
        models=_seed_models(
            ("mimo-v2.6-flash", "mimo-v2.6-pro", "mimo-v2.6-pro-ultraspeed",
             "mimo-v2-pro", "mimo-v2-omni"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        ),
    ),
    ProviderEndpoint(
        id="xiaomi-token-plan-cn",
        provider_id="xiaomi-token-plan-cn",
        display_name="Xiaomi Token Plan (China)",
        protocol="openai-chat",
        region="china",
        base_url="https://token-plan-cn.xiaomimimo.com/v1",
        auth_secret_id="xiaomi_token_plan_cn_api_key",
        default_model="mimo-v2.6-flash",
        pricing_mode="quota",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes="Xiaomi MiMo Token Plan China endpoint.",
        source_urls=("https://platform.xiaomimimo.com/console/plan-manage",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "xiaomi-token-plan"},
                  "upstream_source": "oh-my-pi xiaomi-token-plan-cn 19.8.14"},
        models=_seed_models(
            ("mimo-v2.6-flash", "mimo-v2.6-pro", "mimo-v2.6-pro-ultraspeed",
             "mimo-v2-pro", "mimo-v2-omni"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        ),
    ),
    ProviderEndpoint(
        id="minimax-code-global-anthropic",
        provider_id="minimax-code",
        display_name="MiniMax Token Plan International",
        protocol="anthropic-messages",
        region="global",
        base_url="https://api.minimax.io/anthropic",
        auth_secret_id="minimax_code_api_key",
        default_model="MiniMax-M4",
        pricing_mode="quota",
        capabilities=("chat", "streaming", "tool_use", "reasoning", "vision"),
        notes="MiniMax Token Plan international Anthropic-compatible endpoint.",
        source_urls=("https://platform.minimax.io/subscribe/token-plan",),
        allow_custom_model=True,
        supports_model_listing=False,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "minimax-token-plan"},
                  "upstream_source": "oh-my-pi minimax-code 19.8.14"},
        models=_seed_models(
            ("MiniMax-M4", "MiniMax-M3.1-Flash", "MiniMax-M3", "MiniMax-M2.7",
             "MiniMax-M2.7-highspeed"),
            capabilities=("chat", "streaming", "tool_use", "reasoning", "vision"),
        ),
    ),
    ProviderEndpoint(
        id="minimax-code-cn-anthropic",
        provider_id="minimax-code-cn",
        display_name="MiniMax Token Plan China",
        protocol="anthropic-messages",
        region="china",
        base_url="https://api.minimaxi.com/anthropic",
        auth_secret_id="minimax_code_cn_api_key",
        default_model="MiniMax-M4",
        pricing_mode="quota",
        capabilities=("chat", "streaming", "tool_use", "reasoning", "vision"),
        notes="MiniMax Token Plan China Anthropic-compatible endpoint.",
        source_urls=("https://platform.minimaxi.com/subscribe/token-plan",),
        allow_custom_model=True,
        supports_model_listing=False,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "minimax-token-plan"},
                  "upstream_source": "oh-my-pi minimax-code-cn 19.8.14"},
        models=_seed_models(
            ("MiniMax-M4", "MiniMax-M3.1-Flash", "MiniMax-M3", "MiniMax-M2.7",
             "MiniMax-M2.7-highspeed"),
            capabilities=("chat", "streaming", "tool_use", "reasoning", "vision"),
        ),
    ),
    ProviderEndpoint(
        id="tencent-hunyuan-openai",
        provider_id="tencent-hunyuan",
        display_name="Tencent Hunyuan",
        protocol="openai-chat",
        region="china",
        base_url="https://api.hunyuan.cloud.tencent.com/v1",
        auth_secret_id="hunyuan_api_key",
        default_model="hunyuan-turbos-latest",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        notes=(
            "Direct Tencent Cloud Hunyuan OpenAI-compatible endpoint. Oh My Pi's "
            "latest catalogue exposes Tencent Hunyuan models through aggregators "
            "(ZenMux and others); direct credentials use Tencent's own API key."
        ),
        source_urls=("https://cloud.tencent.com/product/hunyuan",),
        allow_custom_model=True,
        supports_model_listing=False,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "tencent-hunyuan"},
                  "upstream_source": "Tencent Cloud Hunyuan OpenAI-compatible API"},
        models=_seed_models(
            ("hunyuan-turbos-latest", "hunyuan-t1-latest", "hunyuan-a13b",
             "hunyuan-large", "hunyuan-turbos"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning"),
        ),
    ),
    ProviderEndpoint(
        id="volcengine-ark-openai",
        provider_id="volcengine-ark",
        display_name="ByteDance Volcengine Ark (Doubao)",
        protocol="openai-chat",
        region="china",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        auth_secret_id="ark_api_key",
        default_model="doubao-seed-2.0-pro",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=(
            "Direct ByteDance Volcengine Ark OpenAI-compatible endpoint for Doubao "
            "models. Oh My Pi's latest catalogue exposes Doubao models through "
            "aggregators (ZenMux and others); direct credentials use an Ark API key "
            "and may require a deployment/endpoint id as the model id."
        ),
        source_urls=("https://www.volcengine.com/product/doubao",),
        allow_custom_model=True,
        supports_model_listing=False,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "volcengine-ark"},
                  "upstream_source": "Volcengine Ark OpenAI-compatible API"},
        models=_seed_models(
            ("doubao-seed-2.0-pro", "doubao-seed-2.0-code", "doubao-seed-2.0-lite",
             "doubao-seed-2.0-mini", "doubao-seed-2.1-pro", "doubao-seed-2.1-turbo",
             "doubao-seed-2.2-turbo", "doubao-seed-code"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        ),
    ),
    ProviderEndpoint(
        id="zenmux-openai",
        provider_id="zenmux",
        display_name="ZenMux",
        protocol="openai-chat",
        region="global",
        base_url="https://zenmux.ai/api/v1",
        auth_secret_id="zenmux_api_key",
        default_model="tencent/hy4",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=(
            "OpenAI-compatible aggregator used by Oh My Pi; includes Tencent, "
            "ByteDance Doubao, DeepSeek, GLM, Kimi, Qwen, MiniMax, StepFun and "
            "Xiaomi models. Use refresh=1 for live model discovery."
        ),
        source_urls=("https://zenmux.ai/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={"onboarding": {"kind": "api_key", "flow": "zenmux"},
                  "upstream_source": "oh-my-pi zenmux 19.8.14"},
        models=_seed_models(
            ("tencent/hy4", "tencent/hy4-flash", "tencent/hy4-preview",
             "tencent/hunyuan-2.0-thinking", "bytedance/doubao-seed-2.0-pro",
             "bytedance/doubao-seed-2.1-pro", "bytedance/doubao-seed-code",
             "deepseek/deepseek-v4.1-flash", "z-ai/glm-5.3",
             "moonshotai/kimi-k3", "qwen/qwen3.8-max", "minimax/minimax-m3",
             "stepfun/step-5", "xiaomi/mimo-v2.6-pro"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        ),
    ),
)


_OAUTH_SEVEN_ENDPOINTS: tuple[ProviderEndpoint, ...] = (
    ProviderEndpoint(
        id="anthropic-direct",
        provider_id="anthropic",
        display_name="Anthropic Claude (Messages API)",
        protocol="anthropic-messages",
        region="global",
        base_url="https://api.anthropic.com",
        auth_secret_id="anthropic_oauth_access_token",
        default_model="claude-opus-5-6",
        pricing_mode="subscription",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=(
            "First-party Anthropic Messages endpoint. Supports Claude Pro/Max OAuth "
            "sign-in (PKCE) or ANTHROPIC_API_KEY via the same credential setting."
        ),
        source_urls=("https://docs.anthropic.com/",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={
            "auth_mode": "anthropic_oauth_or_api_key",
            "onboarding": {"kind": "oauth", "flow": "anthropic"},
            "upstream_source": "oh-my-pi anthropic 19.8.14",
        },
        models=tuple(
            _model(model_id, display, context=1_000_000, max_output=128_000,
                   capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"))
            for model_id, display in (
                ("claude-opus-5-6", "Claude Opus 5.6"),
                ("claude-sonnet-5-6", "Claude Sonnet 5.6"),
                ("claude-sonnet-5", "Claude Sonnet 5"),
                ("claude-sonnet-5-5", "Claude Sonnet 5.5"),
                ("claude-haiku-5-5", "Claude Haiku 5.5"),
                ("claude-fable-5", "Claude Fable 5"),
                ("claude-mythos-5", "Claude Mythos 5"),
                ("claude-fable-5-1", "Claude Fable 5.1"),
                ("claude-mythos-5-1", "Claude Mythos 5.1"),
                ("claude-fable-5-2", "Claude Fable 5.2"),
                ("claude-mythos-5-2", "Claude Mythos 5.2"),
            )
        ),
    ),
    ProviderEndpoint(
        id="google-ai-ultra",
        provider_id="google-ai-ultra",
        display_name="Google AI Ultra (Gemini Interactions)",
        protocol="google-interactions",
        region="global",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        auth_secret_id="google_ai_ultra_oauth_access_token",
        default_model="gemini-helium",
        pricing_mode="subscription",
        capabilities=("chat", "streaming", "json", "reasoning", "vision"),
        notes=(
            "Google AI Ultra plan via the Gemini Interactions API per-user-quota method. "
            "Uses a DPoP-bound OAuth grant; the plan's monthly allowance applies."
        ),
        source_urls=("https://ai.google.dev/",),
        allow_custom_model=False,
        supports_model_listing=False,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={
            "auth_mode": "google_ai_ultra_dpop",
            "provider_endpoint": "/interactions:createPerUserQuota",
            "onboarding": {"kind": "oauth", "flow": "google-ai-ultra"},
            "upstream_source": "oh-my-pi google-ai-ultra 19.8.14",
        },
        models=tuple(
            _model(model_id, display, context=1_048_576, max_output=65_536,
                   capabilities=("chat", "streaming", "json", "reasoning", "vision"))
            for model_id, display in (
                ("gemini-helium", "Gemini Helium"),
                ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
                ("gemini-4-neon", "Gemini 4 Neon"),
                ("gemini-4-carbon", "Gemini 4 Carbon"),
                ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
            )
        ),
    ),
    ProviderEndpoint(
        id="github-copilot-openai",
        provider_id="github-copilot",
        display_name="GitHub Copilot",
        protocol="openai-chat",
        region="global",
        base_url="https://api.githubcopilot.com",
        auth_secret_id="github_copilot_oauth_access_token",
        default_model="gpt-6.1-sol",
        pricing_mode="subscription",
        capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        notes=(
            "GitHub Copilot OpenAI-compatible endpoint. Sign in with GitHub device flow "
            "or set COPILOT_GITHUB_TOKEN; runtime sends Copilot CLI/chat identity headers."
        ),
        source_urls=("https://docs.github.com/en/copilot",),
        allow_custom_model=True,
        supports_model_listing=True,
        default_budget_policy=_DEFAULT_BUDGET,
        metadata={
            "auth_mode": "github_copilot_oauth",
            "requires_copilot_headers": True,
            "onboarding": {"kind": "oauth", "flow": "github-copilot"},
            "upstream_source": "oh-my-pi github-copilot 19.8.14",
        },
        models=_seed_models(
            ("gpt-6.1-sol", "gpt-6.1-terra", "gpt-6.1-sol-1m", "gpt-6.1-terra-1m",
             "gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "gpt-5.6-sol",
             "gpt-5.6-luna", "claude-sonnet-5-5", "claude-opus-5-5",
             "claude-haiku-5.5-1m", "grok-4.6", "grok-4.7"),
            capabilities=("chat", "streaming", "json", "tool_use", "reasoning", "vision"),
        ),
    ),
)

_EXTRA_ENDPOINTS = _EXTRA_ENDPOINTS + _OAUTH_SEVEN_ENDPOINTS

_BUILTIN_ENDPOINTS = _BUILTIN_ENDPOINTS + _EXTRA_ENDPOINTS

# The shipped roster above is a DEFAULT catalog. An operator may override or
# extend it at load time via an external JSON document (see
# ``registry_overrides``); with no document configured this is the built-in
# roster verbatim, so default behavior is unchanged.
ENDPOINTS: tuple[ProviderEndpoint, ...] = apply_registry_overrides(_BUILTIN_ENDPOINTS)


def get_endpoints() -> tuple[ProviderEndpoint, ...]:
    """Return the stable endpoint registry."""
    return tuple(gate_worker(endpoint) for endpoint in ENDPOINTS)


# ``ENDPOINTS`` is a module-level immutable tuple, so a one-time id index is
# safe to precompute. get_endpoint is on the per-request hot path (budget
# lookup, pricing estimate, model resolution) — an O(1) dict beats the prior
# O(n) linear scan over every endpoint on each call.
_ENDPOINT_BY_ID: dict[str, ProviderEndpoint] = {endpoint.id: endpoint for endpoint in ENDPOINTS}


def reload_registry() -> tuple[ProviderEndpoint, ...]:
    """Rebuild the in-process registry from built-ins plus the override file.

    Used after guided endpoint configuration writes a new override document so
    embedded and stdio callers can use the endpoint without restarting.
    """
    global ENDPOINTS, _ENDPOINT_BY_ID
    ENDPOINTS = apply_registry_overrides(_BUILTIN_ENDPOINTS)
    _ENDPOINT_BY_ID = {endpoint.id: endpoint for endpoint in ENDPOINTS}
    return ENDPOINTS


def get_endpoint(endpoint_id: str) -> ProviderEndpoint:
    """Look up a endpoint by its stable ID."""
    try:
        return gate_worker(_ENDPOINT_BY_ID[endpoint_id])
    except KeyError:
        raise KeyError(endpoint_id) from None


def list_providers() -> list[dict[str, object]]:
    """Build provider summaries from the endpoint registry."""
    providers: dict[str, dict[str, object]] = {}
    for endpoint in ENDPOINTS:
        provider = providers.setdefault(
            endpoint.provider_id,
            {
                "id": endpoint.provider_id,
                "display_name": endpoint.provider_id.upper(),
                "endpoints": [],
            },
        )
        endpoint_ids = provider["endpoints"]
        assert isinstance(endpoint_ids, list)
        endpoint_ids.append(endpoint.id)
    return sorted(providers.values(), key=lambda item: str(item["id"]))
