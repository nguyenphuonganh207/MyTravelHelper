# MyTravelHelper (week 9: Vietnamese support)

A travel text analysis app that uses free Hugging Face models running locally, with a Streamlit interface.
Week 9 adds **Vietnamese input** through Google's free machine translation (`googletrans` 4.x) and a
**Translator** tab (English <-> Vietnamese with a swap button).

## Run the app (Python 3.10-3.12)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python download_models.py          # downloads about 1.9 GB on the first run
streamlit run app.py               # opens http://localhost:8501
```

An internet connection is needed for the model download and for Google Translate.

- Run the notebook: `pip install -r requirements-dev.txt`, then `jupyter notebook MyTravelHelper.ipynb` and *Run All*.
- Run the tests (no internet, no models needed): `python -m unittest discover -s tests -v`
- Lite mode (less memory): set the environment variable `LITE_MODE=1`.
- Optional Cloud Translation API: copy `.env.example` to `.env`, set `TRANSLATION_BACKEND=cloud` and `GOOGLE_APPLICATION_CREDENTIALS`. Never submit `.env` or the key file.

## Using the app
- **Review analysis / Travel request tabs:** type English or Vietnamese (or click *Load Vietnamese sample*). Sidebar: *Input language* (auto-detect by default).
- **Translator tab:** choose text, click *Translate*; *Swap direction* reverses English->Vietnamese / Vietnamese->English and moves the translation into the input box.

## Project structure

```
MyTravelHelper.ipynb         project notebook (week 9)
app.py                       Streamlit interface (3 tabs)
download_models.py           model download script
travel_helper/
  translation.py             NEW: translate_text(text, src, dest), detect_language, backends (googletrans / cloud)
  multilingual.py            NEW: Vietnamese -> English -> analysis
  config.py models.py sentiment.py topics.py intent.py text_utils.py   (week 8, extended for Vietnamese)
tests/                       offline tests (fake translation backend + fake pipelines)
docs/pipeline.mmd / .png     pipeline diagram
requirements.txt             libraries (googletrans==4.0.2 included)
.env.example                 names of optional environment variables (no secrets)
```
