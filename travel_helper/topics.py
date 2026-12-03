"""Multi-label topic detection with zero-shot classification."""
from .config import TOPIC_LABELS, TOPIC_THRESHOLD

FALLBACK_TOP_N = 3


def detect_topics(text: str, zeroshot_pipe, threshold: float = TOPIC_THRESHOLD) -> list:
    """Each topic is scored independently, so a review can have several topics.

    Topics scoring at least `threshold` have above_threshold=True. If none does,
    the FALLBACK_TOP_N best topics are returned with above_threshold=False, so the
    user always sees the ranking and can judge how weak the evidence is.
    """
    res = zeroshot_pipe(
        text,
        candidate_labels=list(TOPIC_LABELS),
        hypothesis_template="The topic is {}.",
        multi_label=True,
    )
    ranked = sorted(zip(res["labels"], res["scores"]), key=lambda x: -x[1])
    rows = [
        {"topic": TOPIC_LABELS[label], "score": round(float(score), 3),
         "above_threshold": bool(score >= threshold)}
        for label, score in ranked
    ]
    confident = [r for r in rows if r["above_threshold"]]
    return confident or rows[:FALLBACK_TOP_N]