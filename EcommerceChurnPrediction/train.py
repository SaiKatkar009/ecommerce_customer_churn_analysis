# train_models_final_fixed.py
# Final training script (RF + ANN ensemble) with stable SHAP explainability.
# Produces: models/preprocessor.joblib, models/rf_model.joblib,
#           models/rf_shap_model.joblib, models/ann_model.h5,
#           models/model_metadata.json, models/shap_summary.png

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import shap
import tensorflow as tf
from tensorflow import keras

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

from imblearn.over_sampling import SMOTE, ADASYN

# -------------------------
# Config
# -------------------------
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

DATA_PATH = Path("ecommerce.csv")
OUT_DIR = Path("models")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------
# Load data
# -------------------------
df = pd.read_csv(DATA_PATH)

if "CustomerID" in df.columns:
    df = df.drop(columns=["CustomerID"])

# Normalize target
df["Churn"] = df["Churn"].astype(str).str.lower().str.strip().map(
    lambda x: 1 if x in ("yes", "y", "true", "1") else 0
)

print("Target counts:\n", df["Churn"].value_counts())

# -------------------------
# Feature engineering (match app.py)
# -------------------------
# Avoid divide-by-zero by +1 where appropriate
df["InactivityScore"] = df["DaySinceLastOrder"] / (df["Tenure"] + 1)
df["LoyaltyScore"] = df["OrderCount"] / (df["Tenure"] + 1)
df["DiscountDependence"] = df["CouponUsed"] / (df["OrderCount"] + 1)
df["Engagement"] = df["HourSpendOnApp"] * df["NumberOfDeviceRegistered"]

# Split target/features
y = df["Churn"]
X = df.drop(columns=["Churn"])

# Which columns are numeric/categorical
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

print("Numeric cols:", numeric_cols)
print("Categorical cols:", categorical_cols)
print("Total features:", len(numeric_cols) + len(categorical_cols))

# -------------------------
# Preprocessor
# -------------------------
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# OneHotEncoder compatibility across sklearn versions
try:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", ohe)
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, numeric_cols),
    ("cat", cat_pipe, categorical_cols)
])

# -------------------------
# Train/test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

# Fit and transform
X_train_prep = preprocessor.fit_transform(X_train)
X_test_prep = preprocessor.transform(X_test)

# Convert to float32 for TF
X_train_prep = X_train_prep.astype("float32")
X_test_prep = X_test_prep.astype("float32")

print("Preprocessed shapes:", X_train_prep.shape, X_test_prep.shape)

# -------------------------
# Oversampling (SMOTE -> ADASYN)
# -------------------------
print("\nApplying SMOTE + ADASYN...")
sm = SMOTE(random_state=RANDOM_STATE, sampling_strategy=0.6)
X_sm, y_sm = sm.fit_resample(X_train_prep, y_train)

ada = ADASYN(random_state=RANDOM_STATE, sampling_strategy=0.9)
X_bal, y_bal = ada.fit_resample(X_sm, y_sm)

X_bal = X_bal.astype("float32")
y_bal = np.array(y_bal, dtype=int)

print("Balanced counts:", np.bincount(y_bal))

# -------------------------
# Train RandomForest on balanced (production RF)
# -------------------------
print("\nTraining RandomForest (production)...")
rf = RandomForestClassifier(
    n_estimators=700,
    max_depth=28,
    min_samples_leaf=1,
    class_weight={0: 1, 1: 10},
    n_jobs=-1,
    random_state=RANDOM_STATE
)
rf.fit(X_bal, y_bal)
rf_probs_test = rf.predict_proba(X_test_prep)[:, 1]
rf_auc = roc_auc_score(y_test, rf_probs_test)
print("RF ROC-AUC:", rf_auc)

# -------------------------
# Train a CLEAN RF for SHAP (no oversampling) — fixes SHAP issues
# -------------------------
print("\nTraining clean RandomForest for SHAP (no oversampling)...")
rf_shap = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    random_state=RANDOM_STATE,
    n_jobs=-1
)
rf_shap.fit(X_train_prep, y_train)  # trained on original preprocessed samples

# -------------------------
# Train ANN on balanced data
# -------------------------
print("\nTraining ANN...")
input_dim = X_bal.shape[1]

def build_ann(input_dim):
    model = keras.Sequential([
        keras.layers.InputLayer(input_shape=(input_dim,)),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")]
    )
    return model

ann = build_ann(input_dim)
class_weight = {0: 1.0, 1: 10.0}

es = keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=8, restore_best_weights=True)

ann.fit(
    X_bal, y_bal,
    validation_split=0.15,
    epochs=200,
    batch_size=256,
    class_weight=class_weight,
    callbacks=[es],
    verbose=2
)

ann_probs_test = ann.predict(X_test_prep).flatten()
ann_auc = roc_auc_score(y_test, ann_probs_test)
print("ANN ROC-AUC:", ann_auc)

# -------------------------
# Ensemble evaluation (avg of RF and ANN)
# -------------------------
ensemble_probs = (rf_probs_test + ann_probs_test) / 2.0
ensemble_auc = roc_auc_score(y_test, ensemble_probs)
print("\nEnsemble ROC-AUC:", ensemble_auc)
print("\nClassification report (ensemble, 0.5 cutoff):")
print(classification_report(y_test, (ensemble_probs >= 0.5).astype(int)))
print("Confusion matrix:")
print(confusion_matrix(y_test, (ensemble_probs >= 0.5).astype(int)))

# -------------------------
# Save models & preprocessor
# -------------------------
print("\nSaving models and metadata...")
joblib.dump(preprocessor, OUT_DIR / "preprocessor.joblib")
joblib.dump(rf, OUT_DIR / "rf_model.joblib")            # production RF
joblib.dump(rf_shap, OUT_DIR / "rf_shap_model.joblib")  # clean RF for SHAP
ann.save(OUT_DIR / "ann_model.h5")

meta = {
    "model_type": "RF + ANN Ensemble",
    "notes": "Production RF trained on oversampled data; rf_shap trained on original data for SHAP explainability.",
    "roc_auc": float(ensemble_auc),
    "numeric_features": numeric_cols,
    "categorical_features": categorical_cols
}
with open(OUT_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("Saved files in:", OUT_DIR.resolve())

## ================================================================
# SHAP EXPLAINABILITY — Bulletproof version using Pipeline RF
# ================================================================
from sklearn.pipeline import Pipeline

print("\nTraining SHAP-compatible RF pipeline...")

rf_shap_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("rf", RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

rf_shap_pipeline.fit(X_train, y_train)
joblib.dump(rf_shap_pipeline, OUT_DIR / "rf_shap_pipeline.joblib")

print("Generating SHAP summary...")

try:
    sample_df = X_train.sample(n=min(200, len(X_train)), random_state=RANDOM_STATE)

    # SHAP directly on pipeline
    explainer = shap.TreeExplainer(rf_shap_pipeline.named_steps["rf"])
    
    # Preprocessed data inside pipeline:
    sample_preprocessed = rf_shap_pipeline.named_steps["preprocessor"].transform(sample_df)

    shap_values = explainer.shap_values(sample_preprocessed)

    if isinstance(shap_values, list):
        shap_data = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        shap_data = shap_values

    plt.figure()
    shap.summary_plot(shap_data, sample_preprocessed, feature_names=rf_shap_pipeline.named_steps["preprocessor"].get_feature_names_out(), show=False)
    plt.savefig(OUT_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("SHAP summary saved!")

except Exception as e:
    print("SHAP failed:", e)
