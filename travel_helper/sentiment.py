"""Overall and aspect-based sentiment analysis of travel reviews."""
from .config import ASPECT_KEYWORDS
from .text_utils import find_keywords, first_result, split_clauses


def stars_to_sentiment(stars: int) -> str:
    if stars <= 2:
        return "Negative"
    return "Neutral" if stars == 3 else "Positive"


def overall_sentiment(text: str, sentiment_pipe) -> dict:
    """nlptown labels look like '1 star' ... '5 stars'."""
    res = first_result(sentiment_pipe(text, truncation=True))
    stars = int(res["label"].split()[0])
    return {"stars": stars, "sentiment": stars_to_sentiment(stars), "score": float(res["score"])}


def aspect_sentiment(text: str, sentiment_pipe, absa_pipe=None) -> list:
    """One row per (aspect, clause) pair.

    With absa_pipe the DeBERTa ABSA model scores the pair (clause, keyword).
    Without it (lite mode) the star model scores the clause alone.
    """
    rows = []
    for clause in split_clauses(text):
        for aspect, keywords in ASPECT_KEYWORDS.items():
            hits = find_keywords(clause, keywords)
            if not hits:
                continue
            if absa_pipe is not None:
                res = first_result(
                    absa_pipe({"text": clause, "text_pair": hits[0]}, truncation=True)
                )
                label, score = res["label"].capitalize(), float(res["score"])
            else:
                res = overall_sentiment(clause, sentiment_pipe)
                label, score = res["sentiment"], res["score"]
            rows.append({"aspect": aspect, "sentiment": label,
                         "confidence": round(score, 3), "evidence": clause})
    return rows
