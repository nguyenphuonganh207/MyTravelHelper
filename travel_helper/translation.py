"""Translation service layer (week 9).

The rest of the application imports only the functions at the bottom of this file
(`translate_text`, `translate_many`, `detect_language`, `verify_translation`).
The service that really translates is a *backend*; to change the service (for example
from googletrans to the Cloud Translation API) set `TRANSLATION_BACKEND` or call
`set_backend(...)`. No other file has to change.

Backends
    googletrans  free, no key, googletrans 4.x (default)
    cloud        Google Cloud Translation API (optional, credentials come from the
                 environment / .env file, never from the source code)
"""
from __future__ import annotations

import asyncio
import os
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

try:  # optional: read TRANSLATION_BACKEND / Google credentials from a .env file
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

MAX_CHARS = 4500          # googletrans refuses requests above about 5000 characters
RETRIES = 3
LANG_NAMES = {"en": "English", "vi": "Vietnamese"}


class TranslationError(RuntimeError):
    """Raised when the translation service cannot be reached or returns nothing."""


# --------------------------------------------------------------------------- helpers
def _norm(lang: str) -> str:
    """'zh-CN' -> 'zh-cn', 'EN' -> 'en'; googletrans returns codes like 'vi' or 'zh-CN'."""
    return (lang or "").strip().lower()


def _run_async(make_coro):
    """Run a coroutine from sync code.

    Works in a plain script, in Streamlit and inside Jupyter (where an event loop is
    already running: the coroutine then runs in a helper thread with its own loop).
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(make_coro())
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(make_coro())).result()


def split_for_translation(text: str, limit: int = MAX_CHARS) -> list:
    """Cut a long passage into chunks below `limit`, at sentence ends when possible."""
    if len(text) <= limit:
        return [text]
    chunks, current = [], ""
    for piece in re.split(r"(?<=[.!?。])\s+|\n", text):
        while len(piece) > limit:                      # one huge "sentence": hard cut
            if current:
                chunks.append(current)
                current = ""
            chunks.append(piece[:limit])
            piece = piece[limit:]
        if current and len(current) + len(piece) + 1 > limit:
            chunks.append(current)
            current = piece
        else:
            current = f"{current} {piece}".strip() if current else piece
    if current:
        chunks.append(current)
    return chunks


# --------------------------------------------------------------------------- backends
class Backend:
    """Interface every translation service must implement."""

    name = "base"

    def translate(self, texts: list, src: str, dest: str) -> list:  # pragma: no cover
        raise NotImplementedError

    def detect(self, text: str) -> tuple:  # pragma: no cover
        """Return (language_code, confidence)."""
        raise NotImplementedError


class GoogletransBackend(Backend):
    """Free Google Translate web endpoint through the `googletrans` 4.x library.

    googletrans 4.x is asynchronous; `_run_async` hides that from the callers.
    """

    name = "googletrans"

    def translate(self, texts, src, dest):
        from googletrans import Translator  # imported lazily: tests need no network

        async def job():
            async with Translator() as translator:
                results = await translator.translate(list(texts), dest=dest, src=src)
                return [r.text for r in results]

        return _run_async(job)

    def detect(self, text):
        from googletrans import Translator

        async def job():
            async with Translator() as translator:
                found = await translator.detect(text)
                return found.lang, float(found.confidence or 0.0)

        return _run_async(job)


class CloudBackend(Backend):
    """Google Cloud Translation API (basic, v2). Optional.

    Needs `pip install google-cloud-translate` and the environment variable
    GOOGLE_APPLICATION_CREDENTIALS pointing to a service-account JSON file kept
    OUTSIDE the project (or listed in .env, which is never submitted).
    """

    name = "cloud"

    def __init__(self):
        self._client = None

    def _get(self):
        if self._client is None:
            if not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
                raise TranslationError(
                    "GOOGLE_APPLICATION_CREDENTIALS is not set (see .env.example).")
            from google.cloud import translate_v2 as translate

            self._client = translate.Client()
        return self._client

    def translate(self, texts, src, dest):
        kwargs = {"target_language": dest, "format_": "text"}
        if src != "auto":
            kwargs["source_language"] = src
        return [r["translatedText"] for r in self._get().translate(list(texts), **kwargs)]

    def detect(self, text):
        found = self._get().detect_language(text)
        return found["language"], float(found.get("confidence", 0.0))


BACKENDS = {"googletrans": GoogletransBackend, "cloud": CloudBackend}
_backend: Backend | None = None
_cache: dict = {}
_cache_lock = threading.Lock()
CACHE_SIZE = 512


def set_backend(backend) -> Backend:
    """Select the service by name ('googletrans', 'cloud') or pass a Backend object."""
    global _backend
    if isinstance(backend, str):
        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}; choose from {list(BACKENDS)}")
        backend = BACKENDS[backend]()
    _backend = backend
    with _cache_lock:
        _cache.clear()
    return _backend


def get_backend() -> Backend:
    if _backend is None:
        set_backend(os.getenv("TRANSLATION_BACKEND", "googletrans").strip().lower())
    return _backend


def _with_retries(call):
    last = None
    for attempt in range(RETRIES):
        try:
            return call()
        except TranslationError:
            raise
        except Exception as exc:  # network errors, rate limits, parsing errors
            last = exc
            time.sleep(0.6 * (attempt + 1))
    raise TranslationError(
        f"Translation service unavailable ({type(last).__name__}: {last}). "
        "Check the internet connection and try again."
    ) from last


# --------------------------------------------------------------------------- language detection
# Letters that exist in Vietnamese but not in English (base letters + tone-marked vowels).
_VI_BASE = set("ăâđêôơư")
_VI_MARKS = {"̀", "́", "̃", "̉", "̣"}  # grave, acute, tilde, hook above, dot below


def heuristic_language(text: str) -> tuple:
    """Offline guess: 'vi' if Vietnamese letters are present, 'en' if the text is plain
    ASCII letters, else 'und' (undetermined). Used when the service is unreachable."""
    letters = [c for c in unicodedata.normalize("NFC", text.lower()) if c.isalpha()]
    if not letters:
        return "und", 0.0
    decomposed = unicodedata.normalize("NFD", text.lower())
    vi_hits = sum(c in _VI_BASE for c in unicodedata.normalize("NFC", text.lower()))
    vi_hits += sum(c in _VI_MARKS for c in decomposed)
    if vi_hits / len(letters) >= 0.04:
        return "vi", min(0.99, 0.6 + vi_hits / len(letters))
    if all(c.isascii() for c in letters):
        return "en", 0.5
    return "und", 0.0


def detect_language(text: str) -> dict:
    """Detect the language of `text` with the translation service.

    Returns {"lang", "confidence", "method"}; method is 'service' or 'heuristic'
    (offline fallback when the service fails).
    """
    text = (text or "").strip()
    if not text:
        return {"lang": "und", "confidence": 0.0, "method": "empty"}
    backend = get_backend()
    try:
        lang, conf = _with_retries(lambda: backend.detect(text[:MAX_CHARS]))
        return {"lang": _norm(lang), "confidence": round(conf, 3), "method": "service"}
    except TranslationError:
        lang, conf = heuristic_language(text)
        return {"lang": lang, "confidence": round(conf, 3), "method": "heuristic"}


# --------------------------------------------------------------------------- translation
def translate_many(texts: list, src: str = "auto", dest: str = "en") -> list:
    """Translate a list of short texts in one request (order is preserved)."""
    src, dest = _norm(src) or "auto", _norm(dest)
    backend = get_backend()
    out = [None] * len(texts)
    todo = []                                     # (index, text) not yet cached
    for i, t in enumerate(texts):
        if not t or not t.strip() or src == dest:
            out[i] = t
        elif (backend.name, src, dest, t) in _cache:
            out[i] = _cache[(backend.name, src, dest, t)]
        else:
            todo.append((i, t))
    if todo:
        translated = _with_retries(lambda: backend.translate([t for _, t in todo], src, dest))
        if len(translated) != len(todo):
            raise TranslationError("The service returned a different number of texts.")
        with _cache_lock:
            if len(_cache) > CACHE_SIZE:
                _cache.clear()
            for (i, t), r in zip(todo, translated):
                out[i] = r
                _cache[(backend.name, src, dest, t)] = r
    return out


def translate_text(text: str, src: str = "auto", dest: str = "en") -> str:
    """Translate `text` from `src` to `dest` (language codes such as 'vi', 'en';
    src='auto' lets the service detect the language). Long passages are split into
    chunks below the service limit and joined again."""
    if not text or not text.strip():
        return text
    chunks = split_for_translation(text)
    return " ".join(translate_many(chunks, src, dest)) if len(chunks) > 1 \
        else translate_many(chunks, src, dest)[0]


def verify_translation(source: str, result: str, dest: str) -> dict:
    """Check that `result` really is a translation: not empty, different from the
    source, and detected as the destination language."""
    detected = detect_language(result)
    changed = bool(result and result.strip()) and result.strip().casefold() != source.strip().casefold()
    in_dest = detected["lang"] == _norm(dest)
    return {"changed": changed, "detected": detected["lang"], "in_dest_language": in_dest,
            "ok": changed and in_dest}


@dataclass
class Prepared:
    """A user text prepared for the English-only models."""

    original: str
    lang: str            # language of the original ('en', 'vi', ...)
    english: str         # text the models read
    translated: bool     # True when `english` differs because a translation happened
    detection: str       # 'given', 'service', 'heuristic' or 'empty'


def to_english(text: str, lang: str = "auto") -> Prepared:
    """Detect the language (unless `lang` is given) and translate to English if needed."""
    lang = _norm(lang) or "auto"
    method = "given"
    if lang == "auto":
        det = detect_language(text)
        lang, method = det["lang"], det["method"]
    if lang in ("en", "und") or not text.strip():
        return Prepared(text, "en" if lang == "und" else lang, text, False, method)
    return Prepared(text, lang, translate_text(text, src=lang, dest="en"), True, method)
