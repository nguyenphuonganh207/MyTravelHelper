"""Pure-Python text helpers (no model needed)."""
import re

_SPLIT = re.compile(
    r"(?<=[.!?])\s+|\n+|\s*;\s*|,?\s+\b(?:but|however|although|though|whereas)\b,?\s*",
    re.IGNORECASE,
)


def split_clauses(text: str) -> list:
    """Split a review into sentences and contrasting clauses."""
    parts = (p.strip(" ,.") for p in _SPLIT.split(text or ""))
    return [p for p in parts if p]


def find_keywords(clause: str, keywords: list) -> list:
    """Return the keywords that appear in the clause as whole words."""
    low = clause.lower()
    return [k for k in keywords if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", low)]


def first_result(output):
    """Pipelines may return a dict or a (nested) list; return the first dict."""
    while isinstance(output, list):
        output = output[0]
    return output
