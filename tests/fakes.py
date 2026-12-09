"""Fake translation backend and fake pipelines shared by the tests (no network, no models)."""
from travel_helper.translation import Backend, heuristic_language

VI_EN = {
    "Phòng rộng rãi và sạch sẽ": "The room was spacious and clean",
    "nhân viên rất thô lỗ": "the staff were rude",
    "Bữa sáng rất ngon": "Breakfast was delicious",
    "Giá quá đắt so với chất lượng": "The price is too expensive for the quality",
    "Phòng rộng rãi và sạch sẽ, nhưng nhân viên rất thô lỗ. Bữa sáng rất ngon. "
    "Giá quá đắt so với chất lượng.":
        "The room was spacious and clean, but the staff were rude. Breakfast was delicious. "
        "The price is too expensive for the quality.",
    "Tôi muốn đặt vé máy bay từ Hà Nội đến Tokyo ngày 15 tháng 1 cho 2 người lớn, ngân sách 800 đô.":
        "I want to book a flight from Hanoi to Tokyo on January 15 for 2 adults, budget $800.",
    "Xin chào, bạn khỏe không?": "Hello, how are you?",
}
EN_VI = {v: k for k, v in VI_EN.items()}


class FakeBackend(Backend):
    """Dictionary translator; counts calls so tests can check caching/batching."""

    name = "fake"

    def __init__(self):
        self.calls = []

    def translate(self, texts, src, dest):
        self.calls.append((list(texts), src, dest))
        table = VI_EN if dest == "en" else EN_VI
        return [table.get(t, f"[{dest}] {t}") for t in texts]

    def detect(self, text):
        return heuristic_language(text)


def fake_star(text, **_):
    low = text.lower()
    stars = 1 if "rude" in low or "expensive" in low else 5
    return [{"label": f"{stars} star" + ("s" if stars > 1 else ""), "score": 0.9}]


def fake_absa(inputs, **_):
    bad = "rude" in inputs["text"] or "expensive" in inputs["text"]
    return {"label": "Negative" if bad else "Positive", "score": 0.8}


def fake_zeroshot(top_label_index=0):
    def pipe(text, candidate_labels, **_):
        labels = list(candidate_labels)
        scores = [0.01] * len(labels)
        scores[top_label_index] = 0.9
        order = sorted(range(len(labels)), key=lambda i: -scores[i])
        return {"labels": [labels[i] for i in order], "scores": [scores[i] for i in order]}
    return pipe


def fake_ner(text):
    out = []
    for name in ("Hanoi", "Tokyo"):
        if name in text:
            i = text.index(name)
            out.append({"entity_group": "LOC", "start": i, "end": i + len(name), "score": 0.99})
    return out
