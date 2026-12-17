# Dokumentasi API

Base URL lokal: `http://localhost:8000` · Swagger interaktif: `/docs`

## Menjalankan

```bash
pip install -r requirements.txt
export API_KEY="kunci-rahasia-kamu"          # Windows PowerShell: $env:API_KEY="..."
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Server menolak start jika `API_KEY` belum diset.

## `POST /predict`

Header: `x-api-key: <API_KEY>`, `Content-Type: application/json`

| Field | Tipe | Wajib | Keterangan |
|---|---|---|---|
| `text` | string | **Ya** | Isi ulasan (tidak boleh kosong, maks 10.000 karakter) |
| `title` | string | Tidak | Judul ulasan (maks 500 karakter). Digabung `"judul. teks"` seperti saat pelatihan |

Contoh:

```bash
curl -X POST http://localhost:8000/predict \
  -H "x-api-key: kunci-rahasia-kamu" -H "Content-Type: application/json" \
  -d '{"title":"Refund please","text":"Crashes every ten minutes. Complete waste of money."}'
```

Response `200`:

```json
{
  "model_name": "sentiment-tfidf-logreg",
  "model_version": "b21080e54118",
  "label": "negative",
  "score": 0.0001,
  "threshold": 0.5,
  "status": "ok"
}
```

- `score` = probabilitas ulasan **positif** (0-1); `label` = `positive` bila `score >= threshold`.
- `model_version` = 12 karakter pertama SHA-256 file `.joblib`.

| Kode | Penyebab |
|---|---|
| 200 | Berhasil |
| 401 | `x-api-key` tidak ada / salah |
| 422 | Body tidak valid (mis. `text` kosong atau tidak dikirim) |

## `GET /health`
Tanpa API key. Mengembalikan `{"status":"ok","model_version":"..."}`.

## Postman
Import `docs/postman_collection.json`, lalu ubah variable `api_key` dan `base_url`.

## Tracing MLflow (opsional)
Setiap request ke `/health` dan `/predict` dicatat sebagai *trace* di MLflow jika environment variable `MLFLOW_TRACKING_URI` diset dan paket `mlflow-tracing` terpasang (`pip install -r requirements-api.txt`).

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_EXPERIMENT_NAME=amazon-videogames-sentiment   # opsional, ini nilai bawaannya
```

Trace `/predict` berisi dua span:

| Span | Isi |
|---|---|
| `POST /predict` | Input `text` dan `title`, output lengkap, tag `model_version` |
| `model.predict` | Teks gabungan yang dibaca model, `label`, dan `score` |

Lihat di MLflow UI: experiment `amazon-videogames-sentiment`, tab **Traces**.

- Request yang ditolak sebelum masuk endpoint (401 karena API key, 422 karena body tidak valid) tidak menghasilkan trace.
- Jika server MLflow mati atau belum siap, API tetap berjalan normal tanpa trace dan mencoba menyambung lagi paling cepat setiap 60 detik.
- Isi ulasan ikut tersimpan di trace.
