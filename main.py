from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import os, json

BASE = Path(__file__).resolve().parent
MODEL = None
SCALER = None
CLASSES = []
CUSTOM_MODEL = None
CUSTOM_CLASSES = []
DATA_DIR = BASE / "data"
DATA_DIR.mkdir(exist_ok=True)
MODEL_STATUS = {"ready": False, "message": "Model has not loaded yet."}

class PredictionInput(BaseModel):
    features: list[float] = Field(min_length=126, max_length=126)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL, SCALER, CLASSES, MODEL_STATUS, CUSTOM_MODEL, CUSTOM_CLASSES
    try:
        from huggingface_hub import hf_hub_download
        import joblib
        path = hf_hub_download(
            repo_id="YojitArora/VSRS-V1-Models",
            filename="mlp/model.joblib",
            cache_dir=str(BASE / ".model_cache")
        )
        artifact = joblib.load(path)
        MODEL = artifact["model"]
        SCALER = artifact.get("scaler")
        CLASSES = [str(x) for x in artifact["classes"]]
        MODEL_STATUS = {"ready": True, "message": f"Pretrained ISL model loaded ({len(CLASSES)} classes).", "classes": CLASSES}
    except Exception as exc:
        MODEL_STATUS = {"ready": False, "message": f"Could not load pretrained model: {exc}. Check internet access and restart the server."}
    try:
        import joblib
        custom_path = BASE / "custom_model.joblib"
        if custom_path.exists():
            custom = joblib.load(custom_path)
            CUSTOM_MODEL = custom["model"]
            CUSTOM_CLASSES = [str(x) for x in custom["classes"]]
    except Exception as exc:
        MODEL_STATUS["custom_error"] = str(exc)
    yield

app = FastAPI(title="MudraSet ISL", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

@app.get("/", response_class=HTMLResponse)
def home():
    return (BASE / "templates" / "index.html").read_text(encoding="utf-8")

@app.get("/api/status")
def status():
    return MODEL_STATUS

@app.post("/api/predict")
def predict(payload: PredictionInput):
    import numpy as np
    x = np.asarray(payload.features, dtype=np.float32).reshape(1, -1)
    if CUSTOM_MODEL is not None:
        probs = CUSTOM_MODEL.predict_proba(x)[0]
        idx = int(np.argmax(probs))
        if float(probs[idx]) >= 0.55:
            return {"ready": True, "label": CUSTOM_CLASSES[idx], "confidence": float(probs[idx]),
                    "scores": [{"label": CUSTOM_CLASSES[i], "confidence": float(probs[i])} for i in np.argsort(probs)[::-1][:3]], "source": "your trained vocabulary"}
    if MODEL is None:
        return {"ready": False, "message": MODEL_STATUS["message"]}
    if SCALER is not None:
        x = SCALER.transform(x)
    probabilities = MODEL.predict_proba(x)[0]
    idx = int(np.argmax(probabilities))
    return {"ready": True, "label": CLASSES[idx], "confidence": float(probabilities[idx]),
            "scores": [{"label": CLASSES[i], "confidence": float(probabilities[i])} for i in np.argsort(probabilities)[::-1][:3]], "source": "base pretrained model"}

class SampleInput(BaseModel):
    label: str = Field(min_length=2, max_length=48)
    features: list[float] = Field(min_length=126, max_length=126)

@app.post("/api/collect")
def collect(payload: SampleInput):
    label = " ".join(payload.label.strip().lower().split())
    if not label.replace(" ", "").isalnum():
        return {"ok": False, "message": "Use letters and spaces only for the label."}
    path = DATA_DIR / "custom_samples.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "features": payload.features}) + "\n")
    count = sum(1 for line in path.open(encoding="utf-8") if json.loads(line)["label"] == label)
    return {"ok": True, "label": label, "count": count, "message": f"Saved sample {count} for '{label}'."}

@app.get("/api/custom-status")
def custom_status():
    path = DATA_DIR / "custom_samples.jsonl"
    counts = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            item = json.loads(line)
            counts[item["label"]] = counts.get(item["label"], 0) + 1
    return {"samples": sum(counts.values()), "labels": counts, "trained_labels": CUSTOM_CLASSES}
