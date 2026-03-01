# ============================================================
# app.py  —  FastAPI Backend Server
# Run with:  uvicorn app:app --reload
# Then open: http://localhost:8000
# ============================================================

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from typing import Optional
import joblib, json, os
import numpy as np
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(title="MediScan AI", version="1.0.0")

from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ─────────────────────────────────────────
# Load all models at startup
# ─────────────────────────────────────────
MODELS = {}
EXPLAINERS = {}
FEATURES = {}

DISEASE_NAMES = ["diabetes", "heart_disease", "liver_disease", "kidney_disease"]

for name in DISEASE_NAMES:
    model_path = f"models/{name}_model.pkl"
    explainer_path = f"models/{name}_explainer.pkl"
    features_path = f"models/{name}_features.json"

    if os.path.exists(model_path):
        MODELS[name] = joblib.load(model_path)
        EXPLAINERS[name] = joblib.load(explainer_path)
        with open(features_path) as f:
            FEATURES[name] = json.load(f)
        print(f"✅ Loaded model: {name}")
    else:
        print(f"⚠️  Model not found: {name}  (run train_models.py first)")


# ─────────────────────────────────────────
# Input schema — what the frontend sends
# ─────────────────────────────────────────
class PatientInput(BaseModel):
    # Personal
    age: float = 40
    sex: int = 1            # 1=male, 0=female
    pregnancies: int = 0

    # Vitals
    glucose: float = 110
    blood_pressure: float = 80
    bmi: float = 26.0
    skin_thickness: float = 20
    insulin: float = 80
    diabetes_pedigree: float = 0.5

    # Heart-specific
    chest_pain_type: int = 0       # cp: 0-3
    cholesterol: float = 200
    fasting_blood_sugar: int = 0   # fbs: 1 if >120mg/dL
    rest_ecg: int = 0
    max_heart_rate: float = 150
    exercise_angina: int = 0
    oldpeak: float = 0.0
    slope: int = 1
    ca: int = 0
    thal: int = 2

    # Liver-specific
    total_bilirubin: float = 0.7
    direct_bilirubin: float = 0.2
    alkaline_phosphotase: float = 200
    alamine_aminotransferase: float = 25
    aspartate_aminotransferase: float = 25
    total_proteins: float = 6.8
    albumin: float = 3.5
    albumin_globulin_ratio: float = 1.0

    # Kidney-specific
    blood_urea: float = 30
    serum_creatinine: float = 1.0
    sodium: float = 135
    potassium: float = 4.5
    hemoglobin: float = 13.5
    packed_cell_volume: float = 40
    white_blood_cells: float = 8000
    red_blood_cells: float = 4.5


# ─────────────────────────────────────────
# Build feature vector for each disease
# ─────────────────────────────────────────
def build_features(data: PatientInput, disease: str) -> np.ndarray:
    feature_map = {
        # Diabetes features (must match training order)
        "diabetes": [
            data.pregnancies, data.glucose, data.blood_pressure,
            data.skin_thickness, data.insulin, data.bmi,
            data.diabetes_pedigree, data.age
        ],
        # Heart disease features
        "heart_disease": [
            data.age, data.sex, data.chest_pain_type, data.blood_pressure,
            data.cholesterol, data.fasting_blood_sugar, data.rest_ecg,
            data.max_heart_rate, data.exercise_angina, data.oldpeak,
            data.slope, data.ca, data.thal
        ],
        # Liver disease features
        "liver_disease": [
            data.age, data.sex, data.total_bilirubin, data.direct_bilirubin,
            data.alkaline_phosphotase, data.alamine_aminotransferase,
            data.aspartate_aminotransferase, data.total_proteins,
            data.albumin, data.albumin_globulin_ratio
        ],
        # Kidney disease features
        "kidney_disease": [
            data.age, data.blood_pressure, data.glucose,
            data.blood_urea, data.serum_creatinine, data.sodium,
            data.potassium, data.hemoglobin, data.packed_cell_volume,
            data.white_blood_cells, data.red_blood_cells
        ]
    }
    return np.array(feature_map[disease]).reshape(1, -1)


# ─────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────

@app.get("/")
def read_root():
    return FileResponse("static/index.html")


@app.post("/predict")
def predict(data: PatientInput):
    """
    Main prediction endpoint.
    Returns risk scores + SHAP values for all 4 diseases.
    """
    results = {}

    for disease in DISEASE_NAMES:
        if disease not in MODELS:
            results[disease] = {"error": "Model not loaded. Run train_models.py first."}
            continue

        model = MODELS[disease]
        explainer = EXPLAINERS[disease]
        feature_names = FEATURES[disease]

        # Build feature vector for this specific disease
        X = build_features(data, disease)

        # Trim to the number of features the model actually has
        n_features = len(feature_names)
        X = X[:, :n_features]

        # Predict probability
        risk_score = float(model.predict_proba(X)[0][1])

        # SHAP values
        X_scaled = model['scaler'].transform(X)
        shap_vals = explainer.shap_values(X_scaled)[0]  # shape: (n_features,)

        # Build SHAP dict: { feature_name: shap_value }
        shap_dict = {
            feature_names[i]: round(float(shap_vals[i]), 4)
            for i in range(len(feature_names))
        }

        # Risk level
        if risk_score < 0.35:
            level = "Low"
        elif risk_score < 0.65:
            level = "Medium"
        else:
            level = "High"

        results[disease] = {
            "risk_score": round(risk_score, 4),
            "risk_percent": round(risk_score * 100, 1),
            "level": level,
            "shap_values": shap_dict
        }

    return {"status": "ok", "predictions": results}


@app.get("/health")
def health_check():
    loaded = [name for name in DISEASE_NAMES if name in MODELS]
    return {
        "status": "running",
        "models_loaded": loaded,
        "total": len(loaded)
    }


# ─────────────────────────────────────────
# Serve the frontend HTML file
# ─────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")
