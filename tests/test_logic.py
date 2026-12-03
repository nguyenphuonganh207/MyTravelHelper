"""Tests of the application logic with fake pipelines (no model download).
Run: python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from travel_helper.config import INTENT_LABELS, TOPIC_LABELS
from travel_helper.intent import classify_intent, extract_entities, rule_entities
from travel_helper.sentiment import aspect_sentiment, overall_sentiment
from travel_helper.text_utils import split_clauses
from travel_helper.topics import detect_topics


def fake_star(text, **_):
    return [{"label": "1 star" if "rude" in text else "5 stars", "score": 0.9}]


def fake_absa(inputs, **_):
    return {"label": "Negative" if "rude" in inputs["text"] else "Positive", "score": 0.8}


def fake_zeroshot(scores):
    def pipe(text, candidate_labels, **_):
        values = scores + [0.01] * (len(candidate_labels) - len(scores))
        return {"labels": list(candidate_labels), "scores": values}
    return pipe


class LogicTests(unittest.TestCase):
    def test_split_on_contrast(self):
        self.assertEqual(split_clauses("Nice room, but rude staff. Good food!"),
                         ["Nice room", "rude staff", "Good food!"])

    def test_overall(self):
        self.assertEqual(overall_sentiment("great", fake_star)["sentiment"], "Positive")
        self.assertEqual(overall_sentiment("rude", fake_star)["stars"], 1)

    def test_aspects_with_and_without_absa(self):
        text = "The room was nice but the staff were rude."
        for absa in (fake_absa, None):
            got = {r["aspect"]: r["sentiment"] for r in aspect_sentiment(text, fake_star, absa)}
            self.assertEqual(got, {"rooms": "Positive", "service": "Negative"})

    def test_keywords_are_whole_words(self):
        self.assertEqual(aspect_sentiment("A mushroom grew there", fake_star), [])

    def test_topics_threshold(self):
        got = detect_topics("x", fake_zeroshot([0.95, 0.75, 0.2]), threshold=0.70)
        self.assertEqual([t["topic"] for t in got], list(TOPIC_LABELS.values())[:2])

    def test_topics_fallback_when_nothing_passes(self):
        got = detect_topics("x", fake_zeroshot([0.3, 0.2, 0.1, 0.05]))
        self.assertEqual(len(got), 3)
        self.assertFalse(any(t["above_threshold"] for t in got))

    def test_intent_and_unclear(self):
        self.assertEqual(classify_intent("x", fake_zeroshot([0.8]))["intent"],
                         list(INTENT_LABELS.values())[0])
        self.assertEqual(classify_intent("x", fake_zeroshot([0.1]))["intent"], "unclear")

    def test_rule_entities(self):
        text = "3 nights from 15 January for 2 adults, budget $800. I may go."
        got = {(e["type"], e["text"]) for e in rule_entities(text)}
        self.assertEqual(got, {("DURATION", "3 nights"), ("DATE", "15 January"),
                               ("PEOPLE", "2 adults"), ("BUDGET", "$800")})

    def test_location_roles(self):
        text = "Fly from Hanoi to Tokyo"

        def fake_ner(t):
            return [{"entity_group": "LOC", "start": t.index(c), "end": t.index(c) + len(c),
                     "score": 0.99} for c in ("Hanoi", "Tokyo")]

        self.assertEqual([(e["text"], e["role"]) for e in extract_entities(text, fake_ner)],
                         [("Hanoi", "origin"), ("Tokyo", "destination")])


if __name__ == "__main__":
    unittest.main()