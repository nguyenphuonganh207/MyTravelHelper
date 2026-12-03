"""Streamlit interface of MyTravelHelper. Run: streamlit run app.py"""
import pandas as pd
import streamlit as st

from travel_helper.config import MODELS, TOPIC_THRESHOLD, active_model_keys, lite_mode
from travel_helper.intent import classify_intent, extract_entities
from travel_helper.models import load_pipeline
from travel_helper.sentiment import aspect_sentiment, overall_sentiment
from travel_helper.topics import detect_topics

st.set_page_config(page_title="MyTravelHelper", page_icon="🧳", layout="wide")


@st.cache_resource(show_spinner="Loading model (the first run downloads it)...")
def get_pipe(key: str):
    return load_pipeline(key)


def table(rows: list):
    st.dataframe(pd.DataFrame(rows), hide_index=True)


st.title("🧳 MyTravelHelper")
st.caption("Travel text analysis with free Hugging Face models running locally. English input.")

with st.sidebar:
    st.header("Models")
    for k in active_model_keys():
        st.markdown(f"- `{MODELS[k]['id']}`")
    if lite_mode():
        st.info("Lite mode: aspect sentiment uses the star-rating model on each clause.")

tab_review, tab_request = st.tabs(["📝 Review analysis", "💬 Travel request"])

with tab_review:
    review = st.text_area(
        "Travel review", key="review", height=140, max_chars=3000,
        value="The room was spacious and clean, but the staff were rude. "
              "Breakfast was delicious. It is too expensive for what you get.",
    )
    threshold = st.slider("Topic threshold", 0.30, 0.95, TOPIC_THRESHOLD, 0.05, key="threshold")
    if st.button("Analyze review", type="primary", key="btn_review"):
        if not review.strip():
            st.warning("Please enter a review.")
        else:
            try:
                with st.spinner("Analyzing..."):
                    star_pipe = get_pipe("sentiment")
                    overall = overall_sentiment(review, star_pipe)
                    absa_pipe = None if lite_mode() else get_pipe("absa")
                    aspects = aspect_sentiment(review, star_pipe, absa_pipe)
                    topics = detect_topics(review, get_pipe("zeroshot"), threshold)
                st.subheader("Overall sentiment")
                c1, c2, c3 = st.columns(3)
                c1.metric("Sentiment", overall["sentiment"])
                c2.metric("Rating", "⭐" * overall["stars"])
                c3.metric("Confidence", f"{overall['score']:.0%}")
                st.subheader("Aspect-based sentiment")
                if aspects:
                    table(aspects)
                else:
                    st.info("No known aspect (price, service, rooms, food, location, cleanliness) found.")
                st.subheader("Topics")
                if topics:
                    table(topics)
                    st.bar_chart(pd.DataFrame(topics).set_index("topic"))
                else:
                    st.info("No topic is above the threshold.")
            except Exception as exc:  # show download/memory errors in the UI
                st.error(f"Analysis failed: {exc}")

with tab_request:
    request = st.text_area(
        "What do you need?", key="request", height=100, max_chars=500,
        value="I want to book a flight from Hanoi to Tokyo on 15 January for 2 adults, "
              "budget $800.",
    )
    if st.button("Analyze request", type="primary", key="btn_request"):
        if not request.strip():
            st.warning("Please enter a request.")
        else:
            try:
                with st.spinner("Analyzing..."):
                    intent = classify_intent(request, get_pipe("zeroshot"))
                    entities = extract_entities(request, get_pipe("ner"))
                st.subheader("Intent")
                st.metric(intent["intent"], f"{intent['score']:.0%}")
                with st.expander("All intent scores"):
                    table([{"intent": i, "score": s} for i, s in intent["ranking"]])
                st.subheader("Entities")
                if entities:
                    table([{k: e.get(k) for k in ("type", "text", "role", "source", "score")}
                           for e in entities])
                else:
                    st.info("No entities found.")
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
