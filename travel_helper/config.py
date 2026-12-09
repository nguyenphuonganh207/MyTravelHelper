"""Model registry, labels and thresholds. Change models here only."""
import os

# size_mb = size of the PyTorch weight file listed on the model's Hub page (Dec 2026).
MODELS = {
    "sentiment": {
        "id": "nlptown/bert-base-multilingual-uncased-sentiment",
        "task": "text-classification",
        "languages": "English, Dutch, German, French, Spanish, Italian",
        "size_mb": 669,
        "license": "MIT",
        "reason": "Trained on product reviews; 1-5 stars map naturally to travel reviews.",
    },
    "absa": {
        "id": "yangheng/deberta-v3-base-absa-v1.1",
        "task": "text-classification",
        "languages": "Model card lists 8 (incl. English, Chinese, French, Spanish); this app uses English",
        "size_mb": 738,
        "license": "MIT",
        "reason": "Takes (sentence, aspect) pairs, so each aspect gets its own sentiment.",
    },
    "zeroshot": {
        "id": "typeform/distilbert-base-uncased-mnli",
        "task": "zero-shot-classification",
        "languages": "English",
        "size_mb": 268,
        "license": "Not stated on the model card",
        "reason": "Small and CPU friendly; custom intent/topic labels without training.",
    },
    "ner": {
        "id": "dslim/distilbert-NER",
        "task": "token-classification",
        "languages": "English",
        "size_mb": 261,
        "license": "Apache-2.0",
        "reason": "Small NER model (LOC, ORG, PER, MISC); reported F1 0.9217 on CoNLL-2003.",
    },
}

# Files needed to run a model with PyTorch (skips TF/Flax/ONNX duplicates).
ALLOW_PATTERNS = ["*.json", "*.txt", "*.model", "model.safetensors"]


def lite_mode() -> bool:
    """LITE_MODE=1 skips the ABSA model to save memory (useful on free hosting)."""
    return os.getenv("LITE_MODE", "0").strip().lower() in {"1", "true", "yes"}


def active_model_keys() -> list:
    return [k for k in MODELS if not (k == "absa" and lite_mode())]


# Aspect -> keywords. An aspect is analysed only when one of its keywords appears.
ASPECT_KEYWORDS = {
    "price": ["price", "prices", "priced", "cost", "costs", "expensive", "cheap",
              "value", "money", "affordable", "overpriced", "fee", "fees", "rate", "rates"],
    "service": ["service", "staff", "reception", "receptionist", "waiter", "waiters",
                "waitress", "host", "check-in", "checkout", "check-out", "concierge"],
    "rooms": ["room", "rooms", "bed", "beds", "bathroom", "shower", "suite",
              "pillow", "pillows", "balcony"],
    "food": ["food", "breakfast", "lunch", "dinner", "meal", "meals", "restaurant",
             "buffet", "dish", "dishes", "coffee", "drinks"],
    "location": ["location", "located", "distance", "neighborhood", "neighbourhood",
                 "area", "view", "views"],
    "cleanliness": ["clean", "cleanliness", "dirty", "spotless", "smell", "smelly",
                    "stain", "stains", "hygiene"],
}

# Zero-shot: natural-language description -> short display name.
INTENT_LABELS = {
    "booking a hotel or accommodation": "book_hotel",
    "booking a flight ticket": "book_flight",
    "finding a place to eat": "find_restaurant",
    "finding tourist attractions or things to do": "find_attraction",
    "asking about transportation or directions": "ask_transport",
    "asking about the weather": "ask_weather",
    "cancelling or changing a reservation": "change_booking",
    "planning a trip itinerary": "plan_trip",
}
INTENT_THRESHOLD = 0.25  # below this the intent is reported as "unclear"

TOPIC_LABELS = {
    "hotel rooms and accommodation": "Accommodation",
    "food and dining": "Food & dining",
    "staff and customer service": "Service",
    "price and value for money": "Price & value",
    "location": "Location",
    "transportation": "Transportation",
    "cleanliness and hygiene": "Cleanliness",
    "sightseeing and activities": "Sightseeing & activities",
    "nature and scenery": "Nature & scenery",
    "safety": "Safety",
}
TOPIC_THRESHOLD = 0.80  # chosen from the template comparison in the notebook

# ---------------------------------------------------------------- week 9: multilingual
# Languages the interface offers. Models stay English-only: other text is translated first.
INPUT_LANGUAGES = {"auto": "Auto-detect", "en": "English", "vi": "Vietnamese"}
