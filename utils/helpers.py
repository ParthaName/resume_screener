"""
Text cleanup and defensive JSON parsing for LLM outputs.
"""

from __future__ import annotations

import json
import re
from typing import Any


def clean_text(text: str) -> str:
    """Collapse repeated newlines and strip outer whitespace."""
    return re.sub(r"\n+", "\n", text).strip()


def parse_json_safely(text: str) -> dict[str, Any]:
    """
    Parse JSON from LLM output; strip markdown fences and try a loose object extract.
    """
    if not text or not str(text).strip():
        return {}
    cleaned = re.sub(r"```(?:json)?\s*", "", str(text), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return {}
