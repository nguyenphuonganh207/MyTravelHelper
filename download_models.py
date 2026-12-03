"""Download every model used by the app into the local Hugging Face cache."""
from travel_helper.config import MODELS
from travel_helper.models import download_all

if __name__ == "__main__":
    for key, path in download_all().items():
        print(f"{MODELS[key]['id']} -> {path}")
