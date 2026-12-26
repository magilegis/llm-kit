# SPDX-License-Identifier: AGPL-3.0-or-later
"""HTTP transports for the LLMKit-facing provider endpoints.

This package is the mechanical split of the former single-file
``transports.py`` into provider-family modules with ZERO behaviour change.
Every public name the old module exposed is re-exported here, so
``from llmkit.transports import X`` and monkeypatching
``llmkit.transports.<name>`` continue to work unchanged.

Family modules that call the test-patched shared entry points
(``_request_json``, ``_log_provider_request``, ``_iter_sse_json``,
``_stream_codex_responses``) reference them late through this package object
(``_rt.<name>``) so that ``monkeypatch.setattr("...transports._request_json", ...)``
still intercepts the call. ``httpx`` is imported here as well so patches to
``llmkit.transports.httpx.Client`` reach the (shared) httpx module.

Runtime provider-quirk handlers, by provider_id -> module:
  "deepseek"     -> openai_compat.py dispatch + deepseek.py helpers
  "groq"         -> openai_compat.py (_format_messages)
  "moonshot"     -> openai_compat.py (_moonshot_* helpers)
  "gemini"       -> gemini.py
  "openai-codex" -> codex.py
  "xai-oauth"    -> xai.py
  "openrouter"   -> openai_compat.py (fetch_public_openrouter_models)
These quoted provider ids also preserve the transports-source reference set
consumed by tests/gateway_contract/test_registry_conformance.py.
"""

from __future__ import annotations

import httpx  # noqa: F401  (re-exported for monkeypatch of transports.httpx.Client)

from llmkit.transports import anthropic as anthropic
from llmkit.transports import antigravity as antigravity
from llmkit.transports import codex as codex
from llmkit.transports import deepseek as deepseek
from llmkit.transports import gemini as gemini
from llmkit.transports import google_interactions as google_interactions
from llmkit.transports import openai_compat as openai_compat
from llmkit.transports import shared as shared
from llmkit.transports import xai as xai
from llmkit.transports.anthropic import *  # noqa: F401,F403
from llmkit.transports.antigravity import AntigravityAcpTransport  # noqa: F401
from llmkit.transports.google_interactions import GoogleInteractionsTransport  # noqa: F401
from llmkit.transports.codex import *  # noqa: F401,F403
from llmkit.transports.deepseek import *  # noqa: F401,F403
from llmkit.transports.gemini import *  # noqa: F401,F403
from llmkit.transports.openai_compat import *  # noqa: F401,F403
from llmkit.transports.shared import *  # noqa: F401,F403
from llmkit.transports.xai import *  # noqa: F401,F403
