# app.py — Streamlit front-end (loads models created by train_models_final_fixed.py)

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os

# Try to use keras load without extra warnings
try:
    from tensorflow.keras.models import load_model
except Exception:
    from keras.models import load_model

# -----------------------
# Paths (project root = parent of app/)
# -----------------------
BASE = Path(__file__).resolve().parents[1]  # project root
MODEL_DIR = BASE / "models"

# -----------------------
# Check model files
# -----------------------
PREPROCESSOR_FILE = MODEL_DIR / "preprocessor.joblib"
RF_FILE = MODEL_DIR / "rf_model.joblib"
RF_SHAP_FILE = MODEL_DIR / "rf_shap_model.joblib"
ANN_FILE = MODEL_DIR / "ann_model.h5"
META_FILE = MODEL_DIR / "model_metadata.json"
SHAP_PNG = MODEL_DIR / "shap_summary.png"

if not MODEL_DIR.exists():
    st.error(f"Models folder not found at: {MODEL_DIR}")
    st.stop()

# -----------------------
# Load resources
# -----------------------
try:
    preprocessor = joblib.load(PREPROCESSOR_FILE)
except Exception as e:
    st.error(f"Failed to load preprocessor: {e}")
    st.stop()

rf_model = None
try:
    rf_model = joblib.load(RF_FILE)
except Exception as e:
    st.warning(f"Could not load rf_model: {e}")

rf_shap_model = None
try:
    rf_shap_model = joblib.load(RF_SHAP_FILE)
except Exception as e:
    st.warning(f"Could not load rf_shap_model (for SHAP): {e}")

ann_model = None
try:
    ann_model = load_model(str(ANN_FILE))
except Exception as e:
    st.warning(f"Could not load ann_model: {e}")

meta = {}
if META_FILE.exists():
    try:
        with open(META_FILE, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except:
        meta = {}

# -----------------------
# Page config
# -----------------------
st.set_page_config(page_title="E-commerce Churn Prediction", layout="wide", page_icon="🛍️")
st.title("🛍️ E-commerce Customer Churn Prediction")
st.caption("RF + ANN ensemble • Explainable AI")

# Sidebar controls
st.sidebar.title("Controls")
tab = st.sidebar.radio("Navigate", ["Predict", "Insights"])
threshold = st.sidebar.slider("Churn sensitivity threshold", 0.05, 0.9, 0.30, 0.05)
st.sidebar.caption("Lower threshold = more customers flagged as at-risk")

use_rule_override = st.sidebar.checkbox("Enable rule-based override", True)
rule_mode = st.sidebar.selectbox("Override mode", ["soft_boost", "hard_set"])
rule_min_hits = st.sidebar.slider("Min risk signals to trigger override", 1, 6, 3)
rule_force_value = st.sidebar.slider("Hard override minimum churn probability (%)", 50, 99, 80)

# Helper: engineered features (must match training)
def add_engineered(df):
    df = df.copy()
    df["InactivityScore"] = df["DaySinceLastOrder"] / (df["Tenure"] + 1)
    df["LoyaltyScore"] = df["OrderCount"] / (df["Tenure"] + 1)
    df["DiscountDependence"] = df["CouponUsed"] / (df["OrderCount"] + 1)
    df["Engagement"] = df["HourSpendOnApp"] * df["NumberOfDeviceRegistered"]
    return df

# Predict tab
if tab == "Predict":
    st.header("Enter customer details")

    c1, c2, c3 = st.columns(3)
    with c1:
        Tenure = st.number_input("Tenure (months)", 0, 360, 12)
        CityTier = st.selectbox("City Tier", [1, 2, 3])
        WarehouseToHome = st.number_input("Warehouse to Home (km)", 0.0, 500.0, 10.0, format="%.2f")
        HourSpendOnApp = st.slider("Hours Spent on App", 0.0, 168.0, 3.0, step=0.1)
        NumberOfDeviceRegistered = st.number_input("Devices Registered", 1, 10, 2)
    with c2:
        SatisfactionScore = st.slider("Satisfaction Score (1-5)", 1, 5, 3)
        OrderAmountHikeFromlastYear = st.number_input("Order Amount Hike (%)", 0.0, 1000.0, 10.0, format="%.2f")
        CouponUsed = st.number_input("Coupons Used", 0, 500, 1)
        OrderCount = st.number_input("Orders per Year", 0, 1000, 5)
        DaySinceLastOrder = st.number_input("Days Since Last Order", 0, 3650, 10)
    with c3:
        CashbackAmount = st.number_input("Cashback Amount", 0.0, 100000.0, 150.0, format="%.2f")
        PreferredLoginDevice = st.selectbox("Preferred Login Device", ["Mobile Phone", "Phone", "Computer"])
        PreferredPaymentMode = st.selectbox("Preferred Payment Mode", ["Debit Card", "Credit Card", "UPI", "CC"])
        Gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        PreferedOrderCat = st.selectbox("Preferred Order Category", ["Mobile", "Laptop & Accessory", "Fashion", "Grocery", "Other"])
        MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Other"])
        Complain = st.selectbox("Any Complaints? (0=no,1=yes)", [0, 1])
        NumberOfAddress = st.number_input("Number of Addresses", 1, 20, 3)

    input_dict = {
        "Tenure": Tenure,
        "CityTier": CityTier,
        "WarehouseToHome": WarehouseToHome,
        "HourSpendOnApp": HourSpendOnApp,
        "NumberOfDeviceRegistered": NumberOfDeviceRegistered,
        "SatisfactionScore": SatisfactionScore,
        "OrderAmountHikeFromlastYear": OrderAmountHikeFromlastYear,
        "CouponUsed": CouponUsed,
        "OrderCount": OrderCount,
        "DaySinceLastOrder": DaySinceLastOrder,
        "CashbackAmount": CashbackAmount,
        "PreferredLoginDevice": PreferredLoginDevice,
        "PreferredPaymentMode": PreferredPaymentMode,
        "Gender": Gender,
        "PreferedOrderCat": PreferedOrderCat,
        "MaritalStatus": MaritalStatus,
        "Complain": Complain,
        "NumberOfAddress": NumberOfAddress
    }
    X_input = pd.DataFrame([input_dict])
    X_input = add_engineered(X_input)

    if st.button("Predict Churn"):
        # Transform input
        try:
            X_proc = preprocessor.transform(X_input)
        except Exception as e:
            st.error(f"Preprocessor transform failed (input vs training features mismatch): {e}")
            st.stop()

        # RF prob
        rf_prob = 0.0
        ann_prob = 0.0
        if rf_model is not None:
            try:
                rf_prob = float(rf_model.predict_proba(X_proc)[0][1])
            except Exception as e:
                st.warning(f"rf predict_proba failed: {e}")
                rf_prob = 0.0

        if ann_model is not None:
            try:
                ann_prob = float(ann_model.predict(X_proc, verbose=0)[0][0])
            except Exception as e:
                st.warning(f"ann predict failed: {e}")
                ann_prob = 0.0

        # ensemble average
        ensemble_prob = float(np.mean([rf_prob, ann_prob]))

        # rule-based override
        if use_rule_override:
            signals = [
                X_input.loc[0, "Tenure"] <= 3,
                X_input.loc[0, "SatisfactionScore"] <= 2,
                int(X_input.loc[0, "Complain"]) == 1,
                X_input.loc[0, "DaySinceLastOrder"] > 30,
                X_input.loc[0, "CashbackAmount"] < 100,
                X_input.loc[0, "OrderCount"] <= 2
            ]
            hits = sum(signals)
            if hits >= rule_min_hits:
                if rule_mode == "hard_set":
                    forced = rule_force_value / 100.0
                    ensemble_prob = max(ensemble_prob, forced)
                    st.warning(f"HARD override applied ({hits} signals) → probability forced ≥ {rule_force_value}%")
                else:
                    boost = 0.40 * (hits / len(signals))
                    ensemble_prob = min(0.999, ensemble_prob + boost)
                    st.warning(f"SOFT override applied ({hits} signals) → probability boosted")

        ensemble_prob = float(max(0.0, min(0.999, ensemble_prob)))
        label = "❌ Likely to Churn" if ensemble_prob >= threshold else "✅ Likely to Stay"

        st.markdown("### Prediction")
        st.markdown(f"**{label}**")
        st.write(f"RF: {rf_prob*100:.2f}%  •  ANN: {ann_prob*100:.2f}%  •  Ensemble: {ensemble_prob*100:.2f}%")
        st.progress(ensemble_prob)

        # pie
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie([1 - ensemble_prob, ensemble_prob], labels=["Stay", "Churn"], autopct="%1.1f%%",
               colors=["#4CAF50", "#FF6F61"])
        ax.axis("equal")
        st.pyplot(fig)

    # SHAP explanation button
    if st.button("Explain Why (SHAP - clean RF)"):
        if rf_shap_model is None:
            st.error("rf_shap_model not available for SHAP explanation.")
        else:
            try:
                explainer = shap.TreeExplainer(rf_shap_model)
                # use preprocessed input (same transform used for model)
                X_proc = preprocessor.transform(X_input).astype("float32")
                shap_values = explainer.shap_values(X_proc)

                # normalize shap_values
                if isinstance(shap_values, list):
                    impacts = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
                else:
                    arr = np.array(shap_values)
                    if arr.ndim == 3:
                        impacts = arr[1, 0, :] if arr.shape[0] > 1 else arr[0, 0, :]
                    elif arr.ndim == 2:
                        impacts = arr[0]
                    else:
                        impacts = arr.flatten()

                # feature names
                try:
                    feat_names = list(preprocessor.get_feature_names_out())
                except Exception:
                    nf = meta.get("numeric_features", [])
                    cf = meta.get("categorical_features", [])
                    feat_names = nf + cf

                min_len = min(len(feat_names), len(impacts))
                feat_names = feat_names[:min_len]
                impacts = impacts[:min_len]

                shap_df = pd.DataFrame({"Feature": feat_names, "Impact": impacts})
                shap_df = shap_df.reindex(shap_df.Impact.abs().sort_values(ascending=False).index).head(8)

                st.subheader("Top features influencing this prediction")
                st.table(shap_df)

                fig2, ax2 = plt.subplots(figsize=(7, 3))
                sns.barplot(x="Impact", y="Feature", data=shap_df, palette="vlag", ax=ax2)
                ax2.set_title("SHAP impacts")
                st.pyplot(fig2)

            except Exception as e:
                st.error(f"SHAP error: {e}")

# Insights tab
elif tab == "Insights":
    st.header("Model metadata & artifacts")
    st.json(meta)
    st.write("Files in models folder:")
    try:
        st.write(sorted([p.name for p in MODEL_DIR.iterdir()]))
    except Exception:
        pass

    if SHAP_PNG.exists():
        st.image(str(SHAP_PNG), caption="Global SHAP summary")
    else:
        st.warning("Global SHAP image not found. Run training script to generate it.")
        st.subheader("🧭 Suggested Retention Actions")

tips = []

if X_input["SatisfactionScore"].iloc[0] <= 2:
    tips.append("Improve customer satisfaction — offer loyalty points, faster delivery or support.")

if X_input["Complain"].iloc[0] == 1:
    tips.append("Customer has lodged a complaint — follow up immediately and resolve issue.")

if X_input["DaySinceLastOrder"].iloc[0] > 30:
    tips.append("Customer inactive — send re-engagement offers or reminder emails.")

if X_input["Tenure"].iloc[0] < 6:
    tips.append("New customer — increase onboarding guidance and personalize recommendations.")

if X_input["CashbackAmount"].iloc[0] < 100:
    tips.append("Increase cashback or rewards to improve retention.")

if X_input["OrderCount"].iloc[0] <= 2:
    tips.append("Low purchase activity — offer coupons or bundle discounts.")

# If no signals → user is stable
if len(tips) == 0:
    st.success("Customer appears stable — maintain regular engagement and offers.")
else:
    for t in tips:
        st.warning(f"• {t}")


st.markdown("---")
st.caption("E-commerce Churn Project — RF + ANN ensemble with explainability")
