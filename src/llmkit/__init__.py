# SPDX-License-Identifier: AGPL-3.0-or-later
"""llm-kit: embeddable LLM execution core for Magic and Python applications.

The package is usable as an in-process library, a managed local sidecar, and
an optional HTTP service. One execution core serves all three surfaces.
"""

__version__ = "0.3.3.1"

from llmkit.embed import LLMKit
from llmkit.http import API, serve
from llmkit.service import Service

__all__ = ["LLMKit", "API", "Service", "serve", "__version__"]
