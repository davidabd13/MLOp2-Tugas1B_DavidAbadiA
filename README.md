# Kasus B: Sentimen Ulasan Produk Video Games

Klasifikasi otomatis ulasan **negatif (rating 1-2)** vs **positif (rating 4-5)** pada Amazon Reviews 2023, kategori Video_Games, ulasan sampai 31 Des 2019 (rating 3 dibuang). Input: judul + teks ulasan. Metrik utama: **macro-F1**.

## Metode

**TF-IDF (unigram + bigram, 300 ribu fitur) + Logistic Regression dengan `class_weight="balanced"`**, dibungkus satu `sklearn Pipeline` sehingga model tersimpan (`models/sentiment_pipeline.joblib`) langsung menerima teks mentah.

**Alasan memilih:**

- Ulasan positif jauh lebih banyak daripada negatif. Bobot kelas membuat kesalahan di kelas negatif dihukum lebih berat, sesuai tujuan macro-F1 (kedua kelas sama penting).
- Bigram menangkap frasa penentu sentimen ("waste of money", "not worth").
- Ringan: dilatih di CPU dalam beberapa menit, file model kecil, mudah dimuat ulang, dan bobot kata bisa dibaca untuk menjelaskan keputusan model ke tim produk.
- Data dibaca per baris dan ditulis ke CSV, jadi file mentah (beberapa GB) tidak pernah dimuat utuh ke RAM. Untuk pelatihan dipakai sampel acak maksimal 500 ribu ulasan agar muat di RAM 16 GB.

## Pembagian data

**Berdasarkan waktu:** latih = ulasan sampai 31 Des 2018, validasi = seluruh ulasan 2019.

**Alasan:** model dipakai untuk ulasan _baru_, jadi validasi harus meniru kondisi itu (melatih dari masa lalu, menguji di masa depan). Split acak membuat ulasan dari periode yang sama (game, patch, atau tren yang sama) muncul di kedua sisi sehingga skor terlihat lebih bagus dari kenyataannya. Distribusi kelas pada validasi dibiarkan alami (tidak di-resampling) agar skor mencerminkan kondisi nyata.

## Skor di data validasi (2019)

|                                        | Nilai                                    |
| -------------------------------------- | ---------------------------------------- |
| **Macro-F1**                           | **0,9297**                               |
| F1 negatif                             | 0,8860 (precision 0,8255, recall 0,9561) |
| F1 positif                             | 0,9734 (precision 0,9903, recall 0,9570) |
| Pembanding "selalu positif" (macro-F1) | 0,4519                                   |

Data latih dipakai: 500.000 ulasan (sampel acak dari 2.391.998 ulasan <= 2018); validasi: 421.793 ulasan 2019 (17,5% negatif). Pelatihan memakan sekitar 4 menit di CPU; ukuran model 6,1 MB.

## Cara menjalankan

```bash
pip install -r requirements.txt
jupyter lab notebooks/sentiment_analysis.ipynb   # Run All; data diunduh otomatis dari Hugging Face
```

```python
import joblib
model = joblib.load("models/sentiment_pipeline.joblib")
model.predict(["Crashes every 10 minutes. Complete waste of money."])  # 0 = negatif, 1 = positif
```

## Keterbatasan

Hanya bahasa Inggris dan hanya kategori Video Games; ulasan sarkastik atau campuran (puji + keluhan) masih sering salah. Bobot kelas membuat model cenderung ekstra waspada pada kelas negatif (recall 0,96 tetapi precision 0,83): sekitar 15 ribu ulasan positif ditandai negatif. Sebagian ulasan menyebut ratingnya sendiri ("five stars"), yang ikut jadi fitur kuat. Peningkatan berikutnya: fine-tune transformer kecil (mis. DistilBERT) pada subsampel.

## API (backend service)

Model juga tersedia sebagai REST API (FastAPI) dengan endpoint `POST /predict` yang dilindungi header `x-api-key`.

```bash
python scripts/verify_joblib.py                 # verifikasi inferensi dari .joblib
export API_KEY="kunci-rahasia-kamu"
uvicorn app.main:app --host 0.0.0.0 --port 8000  # Swagger di http://localhost:8000/docs
```

Detail parameter, response, dan koleksi Postman: lihat [`docs/API.md`](docs/API.md).

Setiap request ke API juga bisa dicatat sebagai trace di MLflow; lihat bagian *Tracing MLflow* di [`docs/API.md`](docs/API.md).
