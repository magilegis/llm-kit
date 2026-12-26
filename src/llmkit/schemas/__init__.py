# SPDX-License-Identifier: AGPL-3.0-or-later
"""Packaged v2 contract JSON schemas.

llm-kit ships these schema files as package data so a standalone install
carries the v2 contract definitions. Validation is currently test-only, but the
files travel with the wheel regardless.

Use :data:`SCHEMA_DIR` (a filesystem ``Path``) or :func:`load_schema` to read a
schema by its ``*.v2.schema.json`` filename.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SCHEMA_DIR = Path(__file__).parent


def schema_path(name: str) -> Path:
    """Return the filesystem path to a packaged schema by filename."""
    return SCHEMA_DIR / name


def load_schema(name: str) -> dict[str, Any]:
    """Load and return a packaged schema by filename."""
    with schema_path(name).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    assert isinstance(payload, dict)
    return payload
