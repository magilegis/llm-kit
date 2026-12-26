# SPDX-License-Identifier: AGPL-3.0-or-later
"""LLMKit-local token counting.

Vendored from ``llmkit.utils.tokens`` so the llm-kit package has no runtime
dependency on the rest of ``llmkit``. The ``tiktoken`` import is lazy: if it is
absent llm-kit still imports and falls back to a coarse ``len(text) / 4``
heuristic (the token budget estimate is already approximate). The fallback is
logged exactly once.
"""

from __future__ import annotations

import logging
from typing import Any


logger = logging.getLogger(__name__)

_encoder: Any | None = None
_tiktoken_unavailable = False
_fallback_warned = False


def get_encoder() -> Any:
    """Get or create the tiktoken encoder (cl100k_base).

    Raises ``ImportError`` if tiktoken is not installed; callers should use
    ``count_tokens`` which degrades gracefully instead.
    """
    global _encoder
    if _encoder is None:
        import tiktoken  # lazy: llm-kit must import with tiktoken absent

        _encoder = tiktoken.get_encoding("cl100k_base")
    return _encoder


def count_tokens(text: str) -> int:
    """Count tokens in text using cl100k_base encoding.

    Falls back to a ``len(text) / 4`` character heuristic (rounded up) when
    tiktoken is unavailable, logging the degradation once.
    """
    global _tiktoken_unavailable, _fallback_warned
    if not _tiktoken_unavailable:
        try:
            enc = get_encoder()
            # A document may quote tokenizer control strings as ordinary data.
            # Never interpret them as control tokens or reject the document.
            return len(enc.encode(text, disallowed_special=()))
        except ImportError:
            _tiktoken_unavailable = True

    if not _fallback_warned:
        logger.warning(
            "tiktoken is not installed; falling back to a char/4 heuristic for "
            "token counting. Budget estimates will be approximate."
        )
        _fallback_warned = True
    return -(-len(text) // 4)
