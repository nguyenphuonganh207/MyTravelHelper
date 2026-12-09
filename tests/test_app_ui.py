"""UI test with Streamlit AppTest, fake pipelines and fake translation (offline).
Run: python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # pragma: no cover
    AppTest = None

from fakes import FakeBackend, fake_absa, fake_ner, fake_star, fake_zeroshot
from travel_helper import models
from travel_helper import translation as tr


def fake_load_pipeline(key):
    return {"sentiment": fake_star, "absa": fake_absa, "zeroshot": fake_zeroshot(1),
            "ner": fake_ner}[key]


@unittest.skipIf(AppTest is None, "streamlit not installed")
class AppUITests(unittest.TestCase):
    def setUp(self):
        tr.set_backend(FakeBackend())
        self._orig = models.load_pipeline
        models.load_pipeline = fake_load_pipeline

    def tearDown(self):
        models.load_pipeline = self._orig

    def run_app(self):
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()

    def test_vietnamese_review(self):
        at = self.run_app()
        at.button(key="sample_review_vi").click().run()
        at.button(key="btn_review").click().run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        self.assertFalse(at.error, [e.value for e in at.error])
        self.assertTrue(any("Translated to English" in i.value for i in at.info))
        self.assertTrue(any("Negative" in str(f.value.values) for f in at.dataframe))

    def test_vietnamese_request(self):
        at = self.run_app()
        at.button(key="sample_request_vi").click().run()
        at.button(key="btn_request").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error, [e.value for e in at.error])
        self.assertEqual(at.metric[0].label, "book_flight")

    def test_translator_swap(self):
        at = self.run_app()
        at.text_area(key="tr_input").input("Xin chào, bạn khỏe không?")
        at.button(key="btn_swap").click().run()          # now Vietnamese -> English
        self.assertEqual(at.session_state["direction"], "vi-en")
        at.button(key="btn_translate").click().run()
        self.assertFalse(at.error, [e.value for e in at.error])
        self.assertEqual(at.session_state["tr_last"], "Hello, how are you?")
        at.button(key="btn_swap").click().run()          # back; output becomes the input
        self.assertEqual(at.session_state["direction"], "en-vi")
        self.assertEqual(at.session_state["tr_input"], "Hello, how are you?")

    def test_empty_inputs_warn(self):
        at = self.run_app()
        at.text_area(key="review").input("   ")
        at.button(key="btn_review").click().run()
        self.assertEqual([w.value for w in at.warning], ["Please enter a review."])


if __name__ == "__main__":
    unittest.main()
