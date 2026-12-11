import json
from pathlib import Path
import joblib
from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

BASE = Path(__file__).parent / "bundle"
META = json.loads((BASE / "metadata.json").read_text(encoding="utf-8"))

MODEL = joblib.load(BASE / "model.joblib")
VECTORIZER = joblib.load(BASE / "vectorizer.joblib")
CLASSES = META["classes"]

app = FastAPI(title="Классификация новостей")

@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")

@app.post("/predict")
def predict(text: str = Form(...)):
    if not text.strip():
        raise HTTPException(status_code=400, detail="Текст не может быть пустым")
    
    vec = VECTORIZER.transform([text])
    pred_idx = MODEL.predict(vec)[0]
    
    return JSONResponse({"label": pred_idx})