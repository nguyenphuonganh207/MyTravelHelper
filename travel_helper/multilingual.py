"""Vietnamese (and other non-English) input for the English-only models.

Strategy: detect the language -> translate to English with `translation.translate_text`
-> run the existing English analysis (results are shown in English).
Nothing here talks to the translation service directly, only through `translation.py`.
"""
from .config import TOPIC_THRESHOLD
from .intent import classify_intent, extract_entities, rule_entities
from .sentiment import aspect_sentiment, overall_sentiment
from .text_utils import split_clauses
from .topics import detect_topics
from .translation import Prepared, to_english, translate_many


# ------------------------------------------------------------------ reviews (FR1-FR3)
def aspects_multilingual(prep: Prepared, star_pipe, absa_pipe=None) -> list:
    """Aspect sentiment for a prepared text.

    English: unchanged. Other languages: the ORIGINAL text is split into clauses (with
    language-specific contrast words), all clauses are translated in one request, each
    English clause is analysed, and the row keeps the original clause as evidence.
    """
    if not prep.translated:
        return aspect_sentiment(prep.english, star_pipe, absa_pipe)
    clauses = split_clauses(prep.original, prep.lang)
    english = translate_many(clauses, prep.lang, "en")
    rows = []
    for original, en in zip(clauses, english):
        for row in aspect_sentiment(en, star_pipe, absa_pipe):
            row["evidence_en"] = row["evidence"]
            row["evidence"] = original
            rows.append(row)
    return rows


def analyze_review(text: str, star_pipe, zeroshot_pipe, absa_pipe=None,
                   threshold: float = TOPIC_THRESHOLD, lang: str = "auto") -> dict:
    prep = to_english(text, lang)
    return {
        "prepared": prep,
        "overall": overall_sentiment(prep.english, star_pipe),
        "aspects": aspects_multilingual(prep, star_pipe, absa_pipe),
        "topics": detect_topics(prep.english, zeroshot_pipe, threshold),
    }


# ------------------------------------------------------------------ requests (FR4-FR5)
def entities_multilingual(prep: Prepared, ner_pipe) -> list:
    """Entities of a prepared request.

    Vietnamese: the NER model reads the English translation (places, organisations,
    people); dates, durations, party size and budget come from Vietnamese regex rules
    applied to the ORIGINAL text, so Vietnamese date and money expressions are not lost in translation.
    """
    if not prep.translated:
        return extract_entities(prep.english, ner_pipe)
    model = [e for e in extract_entities(prep.english, ner_pipe) if e["source"] == "model"]
    for e in model:
        e["source"] = "model (translated)"
    # Vietnamese rules for Vietnamese; for other languages the English rules run on the translation.
    rules = (rule_entities(prep.original, "vi") if prep.lang == "vi"
             else [e for e in rule_entities(prep.english)])
    return model + rules


def analyze_request(text: str, zeroshot_pipe, ner_pipe, lang: str = "auto") -> dict:
    prep = to_english(text, lang)
    return {
        "prepared": prep,
        "intent": classify_intent(prep.english, zeroshot_pipe),
        "entities": entities_multilingual(prep, ner_pipe),
    }
