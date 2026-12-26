# SPDX-License-Identifier: AGPL-3.0-or-later
"""LLMKit-local configuration constants.

Vendored from ``llmkit.utils.config`` so that the llm-kit package has no
runtime dependency on the rest of ``llmkit``. Only the paths llm-kit
actually uses are defined here; the value MUST stay identical to the shared
definition (``Path.home() / ".llmkit"``).
"""

from __future__ import annotations

from pathlib import Path


LLMKIT_DIR = Path.home() / ".llmkit"
