# ============================================================
# train_models.py
# Run this ONCE to train all 4 disease models and save them.
# Usage: python train_models.py
# ============================================================

import pandas as pd
import numpy as np
import os, joblib, json, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, classification_report
from xgboost import XGBClassifier
import shap

os.makedirs("models", exist_ok=True)

# ─────────────────────────────────────────
# HELPER: train one model and save it
# ─────────────────────────────────────────
def train_and_save(name, X, y, feature_names):
    print(f"\n{'='*50}")
    print(f"  Training: {name}")
    print(f"  Samples: {len(X)}  |  Features: {len(feature_names)}")
    print(f"{'='*50}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42
        ))
    ])

    pipe.fit(X_train, y_train)

    # Evaluate
    y_prob = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    print(f"  AUC Score: {auc:.3f}")
    print(classification_report(y_test, pipe.predict(X_test)))

    # SHAP explainer (works on the raw XGB model, after scaling)
    X_train_scaled = pipe['scaler'].transform(X_train)
    explainer = shap.TreeExplainer(pipe['clf'])

    # Save everything
    safe_name = name.lower().replace(" ", "_")
    joblib.dump(pipe, f"models/{safe_name}_model.pkl")
    joblib.dump(explainer, f"models/{safe_name}_explainer.pkl")

    # Save feature names so the API knows column order
    with open(f"models/{safe_name}_features.json", "w") as f:
        json.dump(feature_names, f)

    print(f"  ✅ Saved: models/{safe_name}_model.pkl")
    return auc


# ─────────────────────────────────────────
# 1. DIABETES  (diabetes.csv)
#    Pima Indians Diabetes Dataset
#    Columns: Pregnancies, Glucose, BloodPressure, SkinThickness,
#             Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome
# ─────────────────────────────────────────
print("\n📂 Loading diabetes.csv ...")
df = pd.read_csv("data/diabetes.csv")
print(df.head(2))

# Replace zero values that can't be zero with NaN, then fill with median
for col in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']:
    df[col] = df[col].replace(0, np.nan)
    df[col].fillna(df[col].median(), inplace=True)

features = ['Pregnancies','Glucose','BloodPressure','SkinThickness',
            'Insulin','BMI','DiabetesPedigreeFunction','Age']
X = df[features].values
y = df['Outcome'].values
train_and_save("Diabetes", X, y, features)


# ─────────────────────────────────────────
# 2. HEART DISEASE  (heart.csv)
#    Cleveland Heart Disease Dataset
#    Columns: age, sex, cp, trestbps, chol, fbs, restecg,
#             thalach, exang, oldpeak, slope, ca, thal, target
# ─────────────────────────────────────────
print("\n📂 Loading heart.csv ...")
df = pd.read_csv("data/heart.csv")
print(df.head(2))
df.dropna(inplace=True)

features = ['age','sex','cp','trestbps','chol','fbs','restecg',
            'thalach','exang','oldpeak','slope','ca','thal']
X = df[features].values
y = df['target'].values
train_and_save("Heart Disease", X, y, features)


# ─────────────────────────────────────────
# 3. LIVER DISEASE  (liver.csv)
#    Indian Liver Patient Dataset (ILPD)
#    Columns: Age, Gender, Total_Bilirubin, Direct_Bilirubin,
#             Alkaline_Phosphotase, Alamine_Aminotransferase,
#             Aspartate_Aminotransferase, Total_Protiens, Albumin,
#             Albumin_and_Globulin_Ratio, Dataset
# ─────────────────────────────────────────
print("\n📂 Loading liver.csv ...")
df = pd.read_csv("data/liver.csv")
print(df.head(2))

# Encode Gender
df['Gender'] = (df['Gender'] == 'Male').astype(int)
df.fillna(df.median(numeric_only=True), inplace=True)
# Target: 1=liver patient, 2=no disease → convert to 0/1
df['target'] = (df['Dataset'] == 1).astype(int)

features = ['Age','Gender','Total_Bilirubin','Direct_Bilirubin',
            'Alkaline_Phosphotase','Alamine_Aminotransferase',
            'Aspartate_Aminotransferase','Total_Protiens','Albumin',
            'Albumin_and_Globulin_Ratio']
X = df[features].values
y = df['target'].values
train_and_save("Liver Disease", X, y, features)


# ─────────────────────────────────────────
# 4. KIDNEY DISEASE  (kidney.csv)
#    Chronic Kidney Disease Dataset
#    Many columns — we use the most common numeric ones
# ─────────────────────────────────────────
print("\n📂 Loading kidney.csv ...")
df = pd.read_csv("data/kidney.csv")
print(df.head(2))
print("Columns:", df.columns.tolist())

# Rename columns if needed (UCI CKD has abbreviated names)
col_map = {
    'age':'age','bp':'bp','sg':'sg','al':'al','su':'su',
    'bgr':'bgr','bu':'bu','sc':'sc','sod':'sod','pot':'pot',
    'hemo':'hemo','pcv':'pcv','wc':'wc','rc':'rc','classification':'classification'
}
# Try to map
df.columns = [c.strip() for c in df.columns]

# Convert target
if 'classification' in df.columns:
    df['target'] = df['classification'].apply(lambda x: 1 if str(x).strip() in ['ckd','1'] else 0)
elif 'class' in df.columns:
    df['target'] = df['class'].apply(lambda x: 1 if str(x).strip() in ['ckd','1'] else 0)

# Use only numeric columns that exist
numeric_features = ['age','bp','bgr','bu','sc','sod','pot','hemo','pcv','wc','rc']
available = [f for f in numeric_features if f in df.columns]
print(f"  Using features: {available}")

for col in available:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df.fillna(df.median(numeric_only=True), inplace=True)

X = df[available].values
y = df['target'].values
train_and_save("Kidney Disease", X, y, available)


print("\n" + "="*50)
print("✅ ALL 4 MODELS TRAINED SUCCESSFULLY!")
print("   Files saved in: ./models/")
print("="*50)
