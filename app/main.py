"""Backend service: endpoint POST /predict (dilindungi header x-api-key)."""
import os
import secrets
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from app import tracing
from app.inference import SentimentModel, build_text


@asynccontextmanager
async def lifespan(app: FastAPI):
    # fail-fast: server tidak mau jalan tanpa API key
    if not os.getenv("API_KEY"):
        raise RuntimeError("Environment variable API_KEY belum diset.")
    app.state.model = SentimentModel()  # model dimuat sekali saat start
    tracing.setup()  # opsional: kirim trace ke MLflow jika MLFLOW_TRACKING_URI diset
    yield
    tracing.flush()


app = FastAPI(
    title="Sentiment API - Amazon Video Games Reviews",
    description="Klasifikasi ulasan produk: positive (rating 4-5) vs negative (rating 1-2).",
    version="1.0.0",
    lifespan=lifespan,
)


def verify_api_key(x_api_key: str | None = Header(default=None, alias="x-api-key")):
    expected = os.getenv("API_KEY", "")
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="API key salah atau tidak ada.")


class PredictRequest(BaseModel):
    text: str = Field(..., max_length=10_000, description="Isi ulasan (WAJIB).")
    title: str | None = Field(None, max_length=500, description="Judul ulasan (opsional).")

    @field_validator("text")
    @classmethod
    def text_tidak_kosong(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text tidak boleh kosong")
        return v


class PredictResponse(BaseModel):
    model_name: str
    model_version: str
    label: str
    score: float
    threshold: float
    status: str


@app.get("/health", tags=["util"])
def health():
    """Cek server hidup (tanpa API key)."""
    with tracing.span("GET /health", tags={"endpoint": "/health"}) as s:
        hasil = {"status": "ok", "model_version": app.state.model.version}
        if s:
            s.set_outputs(hasil)
    return hasil


@app.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["predict"],
)
def predict(req: PredictRequest):
    model = app.state.model
    tags = {"endpoint": "/predict", "model_version": model.version}
    with tracing.span("POST /predict", req.model_dump(), "CHAIN", tags) as s:
        # span anak: teks gabungan yang benar-benar dibaca model dan hasilnya
        with tracing.span("model.predict", {"teks_model": build_text(req.title, req.text)},
                          "TASK") as m:
            hasil = model.predict(text=req.text, title=req.title)
            if m:
                m.set_outputs({"label": hasil["label"], "score": hasil["score"]})
        if s:
            s.set_outputs(hasil)
    return hasil
