"""Logika inferensi: muat model .joblib dan prediksi teks mentah.

Sengaja dipisah dari FastAPI supaya bisa dipakai/diuji tanpa web server.
"""
import hashlib
import os
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "sentiment_pipeline.joblib"

MODEL_NAME = "sentiment-tfidf-logreg"
THRESHOLD = 0.5  # P(positif) >= threshold -> "positive"


def build_text(title: str | None, text: str) -> str:
    """Format input sama persis seperti saat pelatihan: 'judul. teks'."""
    title = (title or "").strip()
    text = text.strip()
    return f"{title}. {text}".strip(". ").strip() if title else text


def file_version(path: Path) -> str:
    """Versi model = 12 karakter pertama SHA-256 dari file .joblib."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


class SentimentModel:
    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path or os.getenv("MODEL_PATH") or DEFAULT_MODEL_PATH)
        if not self.path.exists():
            raise FileNotFoundError(f"File model tidak ditemukan: {self.path}")
        self.pipeline = joblib.load(self.path)
        self.version = file_version(self.path)
        self.name = MODEL_NAME

    def predict(self, text: str, title: str | None = None) -> dict:
        s = build_text(title, text)
        p_pos = float(self.pipeline.predict_proba([s])[0, 1])
        return {
            "model_name": self.name,
            "model_version": self.version,
            "label": "positive" if p_pos >= THRESHOLD else "negative",
            "score": round(p_pos, 4),  # probabilitas ulasan positif (0-1)
            "threshold": THRESHOLD,
            "status": "ok",
        }
