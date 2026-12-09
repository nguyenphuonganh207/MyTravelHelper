"""Intent classification (zero-shot) and entity extraction (NER + rules)."""
import re

from .config import INTENT_LABELS, INTENT_THRESHOLD

_MONTH = (r"(?:January|February|March|April|May|June|July|August|September|October|"
          r"November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)")
_DAY = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
_NUM = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
_AMOUNT = r"\d+(?:[.,]\d+)*"

RULES = {
    "DATE": [
        r"\b\d{4}-\d{2}-\d{2}\b",
        r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b",
        rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}\b(?:,?\s+\d{{4}})?",
        # "May" followed by a number is a date; the bare verb "may" is not matched.
        rf"\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}})?",
        rf"\b(?:today|tonight|tomorrow|(?:next|this)\s+(?:week(?:end)?|month|year|{_DAY}))\b",
        rf"\b{_DAY}\b",
    ],
    "DURATION": [rf"\b{_NUM}[\s-](?:night|day|week|month)s?\b"],
    "PEOPLE": [
        rf"\b{_NUM}\s+(?:people|persons?|adults?|children|child|kids?|guests?|travell?ers?|passengers?)\b",
        rf"\bfamily\s+of\s+{_NUM}\b",
    ],
    "BUDGET": [
        rf"[$€£]\s?{_AMOUNT}",
        rf"\b{_AMOUNT}\s?(?:million\s+)?(?:USD|EUR|GBP|VND|dollars?|euros?|dong)\b",
    ],
}


# ---- Vietnamese rules (run on the ORIGINAL Vietnamese text, not on the translation) ----
_VI_NUM = r"(?:\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)"
_VI_DAY = r"(?:thứ\s+(?:hai|ba|tư|năm|sáu|bảy)|chủ\s+nhật)"

RULES_VI = {
    "DATE": [
        r"\b\d{4}-\d{2}-\d{2}\b",
        r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b",
        r"\b(?:ngày\s+)?\d{1,2}\s+tháng\s+\d{1,2}\b(?:\s+năm\s+\d{4})?",
        r"(?<!\d\s)\bngày\s+\d{1,2}\b",   # not the day word inside a duration such as '5 days 4 nights'
        r"\b(?:hôm nay|tối nay|sáng nay|chiều nay|ngày mai|ngày kia|"
        r"(?:tuần|tháng|năm)\s+(?:sau|tới|này)|cuối tuần(?:\s+này|\s+sau)?)\b",
        rf"\b{_VI_DAY}\b",
    ],
    "DURATION": [rf"\b{_VI_NUM}\s+(?:đêm|ngày|tuần|tháng(?!\s+\d))\b"],
    "PEOPLE": [
        rf"\bgia đình\s+(?:có\s+)?{_VI_NUM}\s+người\b",
        rf"\b{_VI_NUM}\s+(?:người\s+lớn|trẻ\s+em|em\s+bé|khách|hành\s+khách)\b",
        rf"\b{_VI_NUM}\s+người\b",
    ],
    "BUDGET": [
        rf"[$€£]\s?{_AMOUNT}",
        rf"\b{_AMOUNT}\s?(?:triệu|tr|nghìn|ngàn|tỷ|tỉ|k)(?:\s?(?:đồng|vnđ|vnd|đ))?(?!\w)",
        rf"\b{_AMOUNT}\s?(?:đồng|vnđ|vnd|usd|đô\s+la|đô|euro|eur)(?!\w)",
    ],
}


def classify_intent(text: str, zeroshot_pipe, threshold: float = INTENT_THRESHOLD) -> dict:
    res = zeroshot_pipe(
        text,
        candidate_labels=list(INTENT_LABELS),
        hypothesis_template="The user is {}.",
        multi_label=False,
    )
    ranking = [(INTENT_LABELS[l], round(float(s), 3))
               for l, s in zip(res["labels"], res["scores"])]
    intent, score = ranking[0]
    return {"intent": intent if score >= threshold else "unclear",
            "score": score, "ranking": ranking}


def rule_entities(text: str, lang: str = "en") -> list:
    """Dates, duration, party size and budget, which the NER model does not label.
    lang='vi' uses the Vietnamese patterns."""
    found, taken = [], []  # `taken` holds every span already claimed, across all labels
    for label, patterns in (RULES_VI if lang == "vi" else RULES).items():
        spans = []
        for pattern in patterns:  # earlier (more specific) patterns win
            for m in re.finditer(pattern, text, re.IGNORECASE):
                if all(m.end() <= s or m.start() >= e for s, e in taken + spans):
                    spans.append((m.start(), m.end()))
        taken += spans
        found += [{"type": label, "text": text[s:e], "start": s, "end": e,
                   "source": "rule"} for s, e in spans]
    return found


def _location_role(text: str, start: int) -> str:
    before = text[:start].lower()
    if re.search(r"\bfrom\s+$", before):
        return "origin"
    if re.search(r"\b(?:to|in|at|visit|visiting|near|around)\s+$", before):
        return "destination"
    return ""


def extract_entities(text: str, ner_pipe) -> list:
    entities = []
    for ent in ner_pipe(text):
        start, end = int(ent["start"]), int(ent["end"])
        item = {"type": ent["entity_group"], "text": text[start:end], "start": start,
                "end": end, "source": "model", "score": round(float(ent["score"]), 3)}
        if item["type"] == "LOC":
            item["role"] = _location_role(text, start)
        entities.append(item)
    return sorted(entities + rule_entities(text), key=lambda e: e["start"])
