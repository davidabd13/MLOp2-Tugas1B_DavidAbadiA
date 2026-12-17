"""Tracing MLflow untuk setiap request API (opsional).

Aktif hanya jika environment variable MLFLOW_TRACKING_URI diset dan paket
`mlflow-tracing` terpasang. Kalau server MLflow mati atau belum siap, API tetap
melayani request seperti biasa (hanya trace-nya yang tidak tercatat), lalu
mencoba menyambung lagi paling cepat setiap RETRY_DETIK.
"""
import logging
import os
import threading
import time
from contextlib import contextmanager

log = logging.getLogger("uvicorn.error")

EXPERIMENT_DEFAULT = "amazon-videogames-sentiment"
RETRY_DETIK = 60

_siap = False
_coba_terakhir = float("-inf")
_kunci = threading.Lock()


def _sambung() -> bool:
    """Hubungkan ke server MLflow. Mengembalikan True jika tracing siap dipakai."""
    global _siap, _coba_terakhir
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if _siap or not uri:
        return _siap
    with _kunci:
        if _siap or time.monotonic() - _coba_terakhir < RETRY_DETIK:
            return _siap
        _coba_terakhir = time.monotonic()
        experiment = os.getenv("MLFLOW_EXPERIMENT_NAME", EXPERIMENT_DEFAULT)
        try:
            import mlflow

            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)
        except Exception as e:  # paket belum terpasang / server mati / belum siap
            log.warning("Tracing MLflow belum aktif (dicoba lagi nanti): %s", e)
            return False
        _siap = True
        log.info("Tracing MLflow aktif: %s, experiment '%s'", uri, experiment)
        return True


def setup() -> None:
    """Dipanggil sekali saat API start."""
    if not os.getenv("MLFLOW_TRACKING_URI"):
        log.info("Tracing MLflow nonaktif: MLFLOW_TRACKING_URI belum diset.")
        return
    _sambung()


def flush() -> None:
    """Kirim trace yang masih antre sebelum API berhenti."""
    if _siap:
        try:
            import mlflow

            mlflow.flush_trace_async_logging()
        except Exception as e:
            log.warning("Gagal mengirim sisa trace MLflow: %s", e)


@contextmanager
def span(name: str, inputs: dict | None = None, span_type: str = "UNKNOWN",
         tags: dict[str, str] | None = None):
    """Buat span MLflow. Jika tracing tidak aktif, menghasilkan None."""
    if not _sambung():
        yield None
        return
    import mlflow

    with mlflow.start_span(name=name, span_type=span_type) as s:
        if inputs is not None:
            s.set_inputs(inputs)
        if tags:
            mlflow.update_current_trace(tags=tags)
        yield s
