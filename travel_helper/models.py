"""Download and load the Hugging Face models (CPU only)."""
from .config import ALLOW_PATTERNS, MODELS, active_model_keys


def download_model(key: str) -> str:
    """Download one model into the local Hugging Face cache; return its folder."""
    from huggingface_hub import snapshot_download

    return snapshot_download(MODELS[key]["id"], allow_patterns=ALLOW_PATTERNS)


def download_all() -> dict:
    return {key: download_model(key) for key in active_model_keys()}


def load_pipeline(key: str):
    """Create a transformers pipeline for one entry of the registry."""
    from transformers import pipeline

    spec = MODELS[key]
    kwargs = {"device": -1}  # -1 = CPU
    if key == "ner":
        # "first" merges word pieces, so a word is never split between two labels.
        kwargs["aggregation_strategy"] = "first"
    return pipeline(spec["task"], model=download_model(key), **kwargs)
