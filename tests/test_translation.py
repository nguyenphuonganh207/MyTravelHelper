"""Week 9 tests: translation module and Vietnamese support. Offline (fake backend).
Run: python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fakes import FakeBackend, fake_absa, fake_ner, fake_star, fake_zeroshot
from travel_helper import translation as tr
from travel_helper.intent import rule_entities
from travel_helper.multilingual import analyze_request, analyze_review
from travel_helper.text_utils import split_clauses

VI_REVIEW = ("Phòng rộng rãi và sạch sẽ, nhưng nhân viên rất thô lỗ. Bữa sáng rất ngon. "
             "Giá quá đắt so với chất lượng.")
VI_REQUEST = "Tôi muốn đặt vé máy bay từ Hà Nội đến Tokyo ngày 15 tháng 1 cho 2 người lớn, ngân sách 800 đô."


class TranslationTests(unittest.TestCase):
    def setUp(self):
        self.backend = tr.set_backend(FakeBackend())

    def test_translate_text_vi_to_en(self):
        self.assertEqual(tr.translate_text("Xin chào, bạn khỏe không?", "vi", "en"),
                         "Hello, how are you?")

    def test_same_language_and_blank_do_not_call_service(self):
        self.assertEqual(tr.translate_text("hello", "en", "en"), "hello")
        self.assertEqual(tr.translate_text("   ", "vi", "en"), "   ")
        self.assertEqual(self.backend.calls, [])

    def test_cache_avoids_second_call(self):
        tr.translate_text("Xin chào, bạn khỏe không?", "vi", "en")
        tr.translate_text("Xin chào, bạn khỏe không?", "vi", "en")
        self.assertEqual(len(self.backend.calls), 1)

    def test_translate_many_is_one_request_and_keeps_order(self):
        out = tr.translate_many(["Bữa sáng rất ngon", "nhân viên rất thô lỗ"], "vi", "en")
        self.assertEqual(out, ["Breakfast was delicious", "the staff were rude"])
        self.assertEqual(len(self.backend.calls), 1)

    def test_long_text_is_chunked(self):
        text = " ".join(["Hello world."] * 1000)            # 12,000 characters
        chunks = tr.split_for_translation(text)
        self.assertTrue(all(len(c) <= tr.MAX_CHARS for c in chunks))
        self.assertEqual(" ".join(chunks).split(), text.split())
        self.assertGreater(len(chunks), 1)

    def test_heuristic_detection(self):
        self.assertEqual(tr.heuristic_language("Tôi muốn đặt phòng")[0], "vi")
        self.assertEqual(tr.heuristic_language("I want a room")[0], "en")
        self.assertEqual(tr.heuristic_language("12345")[0], "und")

    def test_verify_translation(self):
        ok = tr.verify_translation("Xin chào", "Hello", "en")
        self.assertTrue(ok["ok"])
        untranslated = tr.verify_translation("Xin chào", "Xin chào", "en")
        self.assertFalse(untranslated["ok"])

    def test_detection_falls_back_when_service_fails(self):
        class Broken(FakeBackend):
            def detect(self, text):
                raise OSError("no network")

        tr.RETRIES, old = 1, tr.RETRIES
        tr.time.sleep, old_sleep = (lambda s: None), tr.time.sleep
        try:
            tr.set_backend(Broken())
            self.assertEqual(tr.detect_language("Tôi muốn đi Đà Nẵng")["method"], "heuristic")
            with self.assertRaises(tr.TranslationError):
                class BrokenTr(Broken):
                    def translate(self, *a):
                        raise OSError("no network")
                tr.set_backend(BrokenTr())
                tr.translate_text("xin chào", "vi", "en")
        finally:
            tr.RETRIES, tr.time.sleep = old, old_sleep

    def test_backend_is_replaceable(self):
        class Upper(FakeBackend):
            name = "upper"

            def translate(self, texts, src, dest):
                return [t.upper() for t in texts]

        tr.set_backend(Upper())
        self.assertEqual(tr.translate_text("abc", "en", "vi"), "ABC")
        with self.assertRaises(ValueError):
            tr.set_backend("does-not-exist")

    def test_to_english(self):
        prep = tr.to_english("Xin chào, bạn khỏe không?")
        self.assertEqual((prep.lang, prep.translated, prep.english),
                         ("vi", True, "Hello, how are you?"))
        en = tr.to_english("I want a room")
        self.assertFalse(en.translated)
        self.assertEqual(self.backend.calls[-1][2], "en")      # only the vi text was translated


class VietnameseLogicTests(unittest.TestCase):
    def setUp(self):
        self.backend = tr.set_backend(FakeBackend())

    def test_vietnamese_clause_split(self):
        self.assertEqual(split_clauses(VI_REVIEW, "vi"),
                         ["Phòng rộng rãi và sạch sẽ", "nhân viên rất thô lỗ",
                          "Bữa sáng rất ngon", "Giá quá đắt so với chất lượng"])

    def test_vietnamese_rules(self):
        got = {(e["type"], e["text"]) for e in rule_entities(VI_REQUEST, "vi")}
        self.assertEqual(got, {("DATE", "ngày 15 tháng 1"), ("PEOPLE", "2 người lớn"),
                               ("BUDGET", "800 đô")})
        got = {(e["type"], e["text"]) for e in rule_entities(
            "đi 5 ngày 4 đêm, gia đình 4 người, dưới 2 triệu đồng, tuần sau", "vi")}
        self.assertEqual(got, {("DURATION", "5 ngày"), ("DURATION", "4 đêm"),
                               ("PEOPLE", "gia đình 4 người"), ("BUDGET", "2 triệu đồng"),
                               ("DATE", "tuần sau")})

    def test_review_in_vietnamese(self):
        res = analyze_review(VI_REVIEW, fake_star, fake_zeroshot(3), fake_absa)
        self.assertTrue(res["prepared"].translated)
        got = {r["aspect"]: r["sentiment"] for r in res["aspects"]}
        self.assertEqual(got, {"rooms": "Positive", "cleanliness": "Positive",
                               "service": "Negative", "food": "Positive", "price": "Negative"})
        # evidence keeps the original Vietnamese clause
        self.assertTrue(any(r["evidence"] == "nhân viên rất thô lỗ" for r in res["aspects"]))
        self.assertEqual(res["topics"][0]["topic"], "Price & value")

    def test_request_in_vietnamese(self):
        res = analyze_request(VI_REQUEST, fake_zeroshot(1), fake_ner)
        self.assertEqual(res["intent"]["intent"], "book_flight")
        ents = {(e["type"], e["text"], e.get("role")) for e in res["entities"]}
        self.assertIn(("LOC", "Hanoi", "origin"), ents)
        self.assertIn(("LOC", "Tokyo", "destination"), ents)
        self.assertIn(("DATE", "ngày 15 tháng 1", None), ents)
        self.assertIn(("BUDGET", "800 đô", None), ents)

    def test_english_input_is_not_translated(self):
        res = analyze_review("The room was nice but the staff were rude.",
                             fake_star, fake_zeroshot(), fake_absa)
        self.assertFalse(res["prepared"].translated)
        self.assertEqual(self.backend.calls, [])


if __name__ == "__main__":
    unittest.main()
