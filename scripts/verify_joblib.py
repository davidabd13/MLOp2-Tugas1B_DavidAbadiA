"""Tugas 1a: verifikasi inferensi dari file .joblib (tanpa web server).

Jalankan dari root repo:  python scripts/verify_joblib.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.inference import SentimentModel  # noqa: E402

m = SentimentModel()
print(f"Model  : {m.name}  (versi {m.version})")
print(f"File   : {m.path}\n")

contoh = [
    ("Refund please", "Crashes every ten minutes on PC and the controls are broken. Complete waste of money.", "negative"),
    ("Loved it", "Great story and smooth combat. Best game I have played this year.", "positive"),
    ("Disappointed", "Boring missions, constant bugs, and the servers are dead. Do not buy.", "negative"),
    (None, "Fantastic game, totally worth the price.", "positive"),  # tanpa judul
]
salah = 0
for title, text, harapan in contoh:
    r = m.predict(text=text, title=title)
    ok = r["label"] == harapan
    salah += not ok
    print(f"[{'OK' if ok else 'SALAH'}] {r['label']:8s} score={r['score']:<7} | {title or '-'}: {text[:55]}")

sys.exit(1 if salah else 0)
