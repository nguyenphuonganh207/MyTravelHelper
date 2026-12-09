"""Pure-Python text helpers (no model needed)."""
import re

_SPLIT = re.compile(
    r"(?<=[.!?])\s+|\n+|\s*;\s*|,?\s+\b(?:but|however|although|though|whereas)\b,?\s*",
    re.IGNORECASE,
)


# Vietnamese contrast words (the equivalents of: but, however, although, while).
_SPLIT_VI = re.compile(
    r"(?<=[.!?])\s+|\n+|\s*;\s*|,?\s+\b(?:nhưng|tuy nhiên|tuy vậy|mặc dù|trong khi|tuy|dù)\b,?\s*",
    re.IGNORECASE,
)


def split_clauses(text: str, lang: str = "en") -> list:
    """Split a review into sentences and contrasting clauses ('en' or 'vi' rules)."""
    pattern = _SPLIT_VI if lang == "vi" else _SPLIT
    parts = (p.strip(" ,.") for p in pattern.split(text or ""))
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
