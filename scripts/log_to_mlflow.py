"""Catat model yang SUDAH dilatih ke MLflow (tanpa training ulang, tanpa dataset).

Jalankan dari root repo, saat server MLflow hidup:
    python scripts/log_to_mlflow.py

Setiap kali dijalankan, terbentuk satu run dan satu versi model baru.
Alamat server bisa diganti lewat environment variable MLFLOW_TRACKING_URI.
"""
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.inference import MODEL_NAME, THRESHOLD, SentimentModel  # noqa: E402

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT = "amazon-videogames-sentiment"
ALIAS = "champion"

METRIC_KEYS = ["macro_f1_val", "f1_negatif_val", "f1_positif_val", "macro_f1_selalu_positif"]
PARAM_KEYS = [
    "tfidf__ngram_range", "tfidf__min_df", "tfidf__max_features", "tfidf__sublinear_tf",
    "clf__C", "clf__class_weight", "clf__solver", "clf__max_iter",
]


def main():
    model = SentimentModel()
    hasil = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))
    semua_param = model.pipeline.get_params()

    params = {k: semua_param[k] for k in PARAM_KEYS}
    params |= {"n_train": hasil["n_train_dipakai"], "n_val": hasil["n_val"], "threshold": THRESHOLD}

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name="tfidf-logreg") as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: hasil[k] for k in METRIC_KEYS})
        mlflow.set_tags({
            "joblib_sha256_12": model.version,  # sama dengan model_version di API
            "catatan": "Dicatat dari model jadi, bukan saat training",
        })
        mlflow.log_artifact(str(ROOT / "models" / "metrics.json"))
        info = mlflow.sklearn.log_model(
            model.pipeline,
            name="model",
            registered_model_name=MODEL_NAME,
            # default MLflow 3.18 (skops) bisa menolak tipe numpy di dalam pipeline
            serialization_format="cloudpickle",
            pip_requirements=[
                f"{p}=={version(p)}" for p in ("scikit-learn", "numpy", "cloudpickle")
            ],
        )

    versi = info.registered_model_version
    MlflowClient().set_registered_model_alias(MODEL_NAME, ALIAS, versi)

    # muat ulang dari registry untuk memastikan model tersimpan dengan benar
    ulang = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
    contoh = ["Crashes every 10 minutes. Complete waste of money."]
    if (ulang.predict(contoh) != model.pipeline.predict(contoh)).any():
        sys.exit("GAGAL: hasil model dari MLflow berbeda dengan file .joblib")

    print(f"\nBERHASIL  run={run.info.run_id}  model={MODEL_NAME}  versi={versi}  alias={ALIAS}")


if __name__ == "__main__":
    main()
