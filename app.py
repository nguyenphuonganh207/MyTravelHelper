"""Streamlit interface of MyTravelHelper (week 9: Vietnamese input + translator).
Run: streamlit run app.py
"""
import pandas as pd
import streamlit as st

from travel_helper.config import INPUT_LANGUAGES, MODELS, TOPIC_THRESHOLD, active_model_keys, lite_mode
from travel_helper.models import load_pipeline
from travel_helper.multilingual import analyze_request, analyze_review
from travel_helper.translation import (LANG_NAMES, TranslationError, detect_language,
                                       get_backend, translate_text)

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")

SAMPLE_REVIEW_VI = ("Phòng rộng rãi và sạch sẽ, nhưng nhân viên rất thô lỗ. "
                    "Bữa sáng rất ngon. Giá quá đắt so với chất lượng.")
SAMPLE_REQUEST_VI = ("Tôi muốn đặt vé máy bay từ Hà Nội đến Tokyo ngày 15 tháng 1 "
                     "cho 2 người lớn, ngân sách 800 đô.")


@st.cache_resource(show_spinner="Loading model (the first run downloads it)...")
def get_pipe(key: str):
    return load_pipeline(key)


def table(rows: list):
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def show_translation_note(prep):
    """Tell the user what language was detected and what the models actually read."""
    if prep.translated:
        st.info(f"Detected **{LANG_NAMES.get(prep.lang, prep.lang)}** "
                f"({prep.detection}). Translated to English for the models:")
        st.code(prep.english, language=None, wrap_lines=True)


def set_text(key: str, value: str):
    st.session_state[key] = value


# ------------------------------------------------------------------ sidebar
st.title("🧳 MyTravelHelper")
st.caption("Travel text analysis with free Hugging Face models running locally. "
           "English and Vietnamese input (Vietnamese is translated with Google Translate).")

with st.sidebar:
    st.header("Language")
    in_choice = st.selectbox("Input language", list(INPUT_LANGUAGES.values()), key="in_lang")
    in_lang = next(k for k, v in INPUT_LANGUAGES.items() if v == in_choice)
    st.caption(f"Translation service: `{get_backend().name}`")
    st.header("Models")
    for k in active_model_keys():
        st.markdown(f"- `{MODELS[k]['id']}`")
    if lite_mode():
        st.info("Lite mode: aspect sentiment uses the star-rating model on each clause.")

tab_review, tab_request, tab_translate = st.tabs(
    ["📝 Review analysis", "💬 Travel request", "🌐 Translator"])

# ------------------------------------------------------------------ tab 1: review
with tab_review:
    st.session_state.setdefault(
        "review",
        "The room was spacious and clean, but the staff were rude. "
        "Breakfast was delicious. It is too expensive for what you get.")
    review = st.text_area("Travel review (English or Vietnamese)", key="review",
                          height=140, max_chars=3000)
    st.button("Load Vietnamese sample", key="sample_review_vi", on_click=set_text,
              args=("review", SAMPLE_REVIEW_VI))
    threshold = st.slider("Topic threshold", 0.30, 0.95, TOPIC_THRESHOLD, 0.05, key="threshold")
    if st.button("Analyze review", type="primary", key="btn_review"):
        if not review.strip():
            st.warning("Please enter a review.")
        else:
            try:
                with st.spinner("Analyzing..."):
                    star_pipe = get_pipe("sentiment")
                    absa_pipe = None if lite_mode() else get_pipe("absa")
                    res = analyze_review(review, star_pipe, get_pipe("zeroshot"), absa_pipe,
                                         threshold, in_lang)
                prep = res["prepared"]
                show_translation_note(prep)
                overall = res["overall"]
                st.subheader("Overall sentiment")
                c1, c2, c3 = st.columns(3)
                c1.metric("Sentiment", overall["sentiment"])
                c2.metric("Rating", "⭐" * overall["stars"])
                c3.metric("Confidence", f"{overall['score']:.0%}")
                st.subheader("Aspect-based sentiment")
                if res["aspects"]:
                    table(res["aspects"])
                else:
                    st.info("No known aspect (price, service, rooms, food, location, cleanliness) found.")
                st.subheader("Topics")
                if res["topics"]:
                    topics = res["topics"]
                    table(topics)
                    st.bar_chart(pd.DataFrame(topics).set_index("topic")["score"])
                else:
                    st.info("No topic is above the threshold.")
            except TranslationError as exc:
                st.error(f"Translation failed: {exc}")
            except Exception as exc:  # show download/memory errors in the UI
                st.error(f"Analysis failed: {exc}")

# ------------------------------------------------------------------ tab 2: request
with tab_request:
    st.session_state.setdefault(
        "request",
        "I want to book a flight from Hanoi to Tokyo on 15 January for 2 adults, budget $800.")
    request = st.text_area("What do you need? (English or Vietnamese)", key="request",
                           height=100, max_chars=500)
    st.button("Load Vietnamese sample", key="sample_request_vi", on_click=set_text,
              args=("request", SAMPLE_REQUEST_VI))
    if st.button("Analyze request", type="primary", key="btn_request"):
        if not request.strip():
            st.warning("Please enter a request.")
        else:
            try:
                with st.spinner("Analyzing..."):
                    res = analyze_request(request, get_pipe("zeroshot"), get_pipe("ner"), in_lang)
                prep = res["prepared"]
                show_translation_note(prep)
                intent = res["intent"]
                st.subheader("Intent")
                st.metric(intent["intent"], f"{intent['score']:.0%}")
                with st.expander("All intent scores"):
                    table([{"intent": i, "score": s}
                           for i, s in intent["ranking"]])
                st.subheader("Entities")
                if res["entities"]:
                    table([{k: e.get(k) for k in ("type", "text", "role", "source", "score")}
                           for e in res["entities"]])
                else:
                    st.info("No entities found.")
            except TranslationError as exc:
                st.error(f"Translation failed: {exc}")
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")

# ------------------------------------------------------------------ tab 3: translator
DIRECTIONS = {"en-vi": ("en", "vi"), "vi-en": ("vi", "en")}


def swap_direction():
    """Swap the direction; the last translation becomes the new input."""
    st.session_state.direction = "vi-en" if st.session_state.direction == "en-vi" else "en-vi"
    last = st.session_state.get("tr_last", "")
    if last:
        st.session_state.tr_input = last
    st.session_state.tr_last = ""


with tab_translate:
    st.session_state.setdefault("direction", "en-vi")
    st.session_state.setdefault("tr_input", "")
    st.session_state.setdefault("tr_last", "")
    src, dest = DIRECTIONS[st.session_state.direction]

    left, mid, right = st.columns([5, 2, 5])
    left.markdown(f"**From:** {LANG_NAMES[src]}")
    mid.button("⇄ Swap direction", key="btn_swap", on_click=swap_direction)
    right.markdown(f"**To:** {LANG_NAMES[dest]}")

    text = st.text_area(f"Text in {LANG_NAMES[src]}", key="tr_input", height=160, max_chars=5000)
    if st.button("Translate", type="primary", key="btn_translate"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            try:
                with st.spinner("Translating..."):
                    out = translate_text(text, src=src, dest=dest)
                    seen = detect_language(text)
                st.session_state.tr_last = out
                if seen["lang"] in LANG_NAMES and seen["lang"] != src:
                    st.warning(f"The text looks like {LANG_NAMES[seen['lang']]}, but the direction is "
                               f"{LANG_NAMES[src]} → {LANG_NAMES[dest]}. Use “Swap direction”.")
            except TranslationError as exc:
                st.error(f"Translation failed: {exc}")
    if st.session_state.tr_last:
        st.text_area(f"Translation ({LANG_NAMES[dest]})", value=st.session_state.tr_last,
                     height=160, disabled=True)
        st.caption("Tip: “Swap direction” moves this translation into the input box.")
