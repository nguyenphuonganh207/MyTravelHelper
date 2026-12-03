# MyTravelHelper

A travel text analysis app (English input) that uses free Hugging Face models running locally, with a Streamlit interface.

## Run the app (Python 3.10-3.12)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python download_models.py          # downloads about 1.9 GB on the first run
streamlit run app.py
```

- Run the notebook: `pip install -r requirements-dev.txt`, then `jupyter notebook MyTravelHelper.ipynb`.
- Run the logic tests (no models needed): `python -m unittest discover -s tests -v`
- Lite mode (uses less memory): set the environment variable `LITE_MODE=1`.

## Before submitting

1. Fill in your name and student ID at the top of the notebook.
2. Choose *Run All*, compare the results with the "Expected" notes, and save the notebook with its outputs.
3. Fill in section 5.5 (observations) and the table in section 6.2, and add screenshots of both app tabs.
4. Deploy by following section 8, paste the link into section 8 and at the top of the notebook, then save.
5. Do not submit `.venv`, the model cache, `streamlit.log` or `__pycache__`.

## Project structure

```
MyTravelHelper.ipynb    project notebook
app.py                  Streamlit interface
download_models.py      model download script
travel_helper/          config, models, sentiment, topics, intent, text_utils
tests/test_logic.py     logic tests with fake pipelines
docs/                   pipeline diagram
requirements.txt        libraries for the app and cloud deployment
requirements-dev.txt    extra libraries for running the notebook
.streamlit/config.toml  Streamlit configuration
```
