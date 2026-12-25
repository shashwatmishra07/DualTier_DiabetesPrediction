from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# 1. PAGE CONFIG & PATHS
st.set_page_config(
    page_title="GlucoGuard AI | Dual-Tier Diabetes Risk Screening",
    page_icon="🩺",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
TIER1_GENERAL_PATH = BASE_DIR / "improved_tier1_model.joblib"
TIER1_UNDX_PATH = BASE_DIR / "improved_tier1_undx_model.joblib"
TIER2_LAB_PATH = BASE_DIR / "improved_tier2_model.joblib"


@st.cache_resource
def load_models():
    models = {}
    if TIER1_GENERAL_PATH.exists():
        models["tier1_general"] = joblib.load(TIER1_GENERAL_PATH)
    if TIER1_UNDX_PATH.exists():
        models["tier1_undx"] = joblib.load(TIER1_UNDX_PATH)
    if TIER2_LAB_PATH.exists():
        models["tier2_lab"] = joblib.load(TIER2_LAB_PATH)
    return models


models = load_models()

# 2. HEADER & SIDEBAR MODE SELECTOR
st.title("🩺 Dual-Tier Diabetes Risk Prediction System")
st.markdown(
    "A clinical machine learning screening tool powered by **NHANES** survey data and "
    "**Gradient Boosted Decision Trees** with engineered metabolic ratios."
)

st.sidebar.header("⚙️ Screening Mode")
mode = st.sidebar.radio(
    "Select Available Patient Data:",
    [
        "Tier 1: Non-Invasive Screening (No Blood Test)",
        "Tier 2: Lab-Assisted Checkup (With Lipid Panel)",
    ],
)

screening_goal = st.sidebar.selectbox(
    "Risk Calibration Mode:",
    [
        "General High-Sensitivity Screening (93% Recall)",
        "Undiagnosed Diabetes Probability (Calibrated %)",
    ],
    disabled=("Tier 2" in mode),
    help="Calibrated mode estimates true probability of silent/undiagnosed diabetes.",
)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Model Benchmarks")
if "Tier 1" in mode:
    st.sidebar.metric("OOF ROC-AUC", "0.9263")
    st.sidebar.metric("Holdout PR-AUC", "0.8650")
    st.sidebar.caption("Uses non-invasive anthropometric, vital & lifestyle features (thresh 0.43).")
else:
    st.sidebar.metric("OOF ROC-AUC", "0.9348")
    st.sidebar.metric("Holdout PR-AUC", "0.8764")
    st.sidebar.caption("Combines non-invasive vitals with lipid panel & missingness flags (thresh 0.42).")

# 3. PATIENT INPUT FORM
with st.form("patient_form"):
    st.subheader("1️⃣ Demographics & Family History")
    c1, c2, c3, c4 = st.columns(4)
    age = c1.number_input("Age (years)", min_value=20, max_value=90, value=45)
    gender = c2.selectbox("Biological Sex", ["Male", "Female"])
    ethnicity = c3.selectbox(
        "Ethnicity / Ancestry Group",
        [
            "Non-Hispanic Asian / South Asian",
            "Non-Hispanic White",
            "Non-Hispanic Black",
            "Mexican American",
            "Other Hispanic",
            "Other / Multi-Racial",
        ],
    )
    family_history = c4.selectbox("Close Relative with Diabetes?", ["No", "Yes"])

    st.subheader("2️⃣ Body Measurements & Blood Pressure")
    b1, b2, b3, b4, b5 = st.columns(5)
    height_cm = b1.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=170.0, step=0.5)
    weight_kg = b2.number_input("Weight (kg)", min_value=35.0, max_value=200.0, value=76.0, step=0.5)
    waist_cm = b3.number_input("Waist Circumference (cm)", min_value=50.0, max_value=170.0, value=94.0, step=0.5)
    sys_bp = b4.number_input("Systolic BP (mmHg)", min_value=80, max_value=230, value=126)
    dia_bp = b5.number_input("Diastolic BP (mmHg)", min_value=40, max_value=140, value=82)

    st.subheader("3️⃣ Lifestyle & Medical History")
    l1, l2, l3, l4, l5 = st.columns(5)
    hypertension = l1.selectbox("History of High BP?", ["No", "Yes"])
    smoking = l2.selectbox("Smoked 100+ Cigarettes?", ["No", "Yes"])
    vig_work = l3.selectbox("Vigorous Work Activity?", ["No", "Yes"])
    vig_rec = l4.selectbox("Vigorous Exercise / Sports?", ["No", "Yes"])
    alcohol = l5.number_input("Avg Alcoholic Drinks / Day", min_value=0.0, max_value=15.0, value=0.0, step=0.5)

    # Optional Tier 2 Blood Panel
    triglycerides = np.nan
    hdl = np.nan
    if "Tier 2" in mode:
        st.subheader("4️⃣ Routine Blood Lipid Panel (Tier 2)")
        lab1, lab2 = st.columns(2)
        triglycerides = lab1.number_input(
            "Triglycerides (mg/dL)", min_value=30.0, max_value=1000.0, value=145.0, step=1.0
        )
        hdl = lab2.number_input(
            "HDL Cholesterol (mg/dL)", min_value=15.0, max_value=130.0, value=48.0, step=1.0
        )

    submitted = st.form_submit_button("🔍 Analyze Diabetes Risk", use_container_width=True)

# 4. COMPUTE ENGINEERED FEATURES & RUN INFERENCE
if submitted:
    # Auto-calculate BMI & Clinical Ratios
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)
    whtr = waist_cm / height_cm
    pulse_pressure = sys_bp - dia_bp
    map_val = dia_bp + (pulse_pressure / 3.0)
    age_bmi = age * bmi
    tg_hdl = (triglycerides / hdl) if (not np.isnan(triglycerides) and not np.isnan(hdl) and hdl > 0) else np.nan

    eth_map = {
        "Mexican American": 1,
        "Other Hispanic": 2,
        "Non-Hispanic White": 3,
        "Non-Hispanic Black": 4,
        "Non-Hispanic Asian / South Asian": 6,
        "Other / Multi-Racial": 7,
    }

    has_tg = 0 if np.isnan(triglycerides) else 1
    has_hdl = 0 if np.isnan(hdl) else 1

    row = {
        "RIDAGEYR": age,
        "BMXBMI": bmi,
        "BMXWAIST": waist_cm,
        "BMXHT": height_cm,
        "WHtR": whtr,
        "BPXSY1": sys_bp,
        "BPXDI1": dia_bp,
        "pulse_pressure": pulse_pressure,
        "mean_arterial_pressure": map_val,
        "age_bmi_interaction": age_bmi,
        "ALQ130": np.nan if alcohol == 0 else alcohol,
        "RIAGENDR": 1 if gender == "Male" else 2,
        "RIDRETH3": eth_map[ethnicity],
        "MCQ300C": 1 if family_history == "Yes" else 2,
        "SMQ020": 1 if smoking == "Yes" else 2,
        "BPQ020": 1 if hypertension == "Yes" else 2,
        "PAQ605": 1 if vig_work == "Yes" else 2,
        "PAQ650": 1 if vig_rec == "Yes" else 2,
        "SLD012": np.nan,
        "LBXTR": triglycerides,
        "LBDHDD": hdl,
        "tg_hdl_ratio": tg_hdl,
        "has_tg": has_tg,
        "has_hdl": has_hdl,
    }

    input_df = pd.DataFrame([row])

    # Select active model
    if "Tier 2" in mode:
        active_model = models.get("tier2_lab")
        threshold = 0.42
        model_label = "Tier 2 Lab-Assisted Model"
    elif "Undiagnosed" in screening_goal:
        active_model = models.get("tier1_undx")
        threshold = 0.15
        model_label = "Tier 1B Undiagnosed Calibrated Model"
    else:
        active_model = models.get("tier1_general")
        threshold = 0.43
        model_label = "Tier 1A Non-Invasive Screening Model"

    if active_model is None:
        st.error("Model file not found! Make sure your .joblib models are in the DiabetesPrediction folder.")
    else:
        # Align columns to exact features expected by the selected pipeline
        expected_cols = list(getattr(active_model, "feature_names_in_", input_df.columns))
        aligned_df = input_df.reindex(columns=expected_cols)
        prob = float(active_model.predict_proba(aligned_df)[0, 1])

        st.markdown("---")
        st.subheader(f"📋 Assessment Result ({model_label})")

        r1, r2, r3 = st.columns([1.2, 1, 1.5])

        # Risk Tier Logic
        if "Undiagnosed" in screening_goal and "Tier 1" in mode:
            if prob < 0.08:
                tier, color = "LOW RISK", "green"
            elif prob < 0.20:
                tier, color = "MODERATE RISK", "orange"
            else:
                tier, color = "HIGH RISK", "red"
        else:
            if prob < 0.30:
                tier, color = "LOW RISK", "green"
            elif prob < 0.55:
                tier, color = "MODERATE RISK", "orange"
            else:
                tier, color = "HIGH RISK", "red"

        with r1:
            st.metric("Predicted Risk Score", f"{prob:.1%}")
            st.markdown(f"**Risk Category:** :{color}[**{tier}**]")
            st.progress(min(max(prob, 0.0), 1.0))

        with r2:
            st.metric("Calculated BMI", f"{bmi:.1f} kg/m²")
            st.metric(
                "Waist-to-Height Ratio",
                f"{whtr:.2f}",
                delta="Elevated (>0.50)" if whtr >= 0.50 else "Normal (<0.50)",
                delta_color="inverse",
            )
            if "Tier 2" in mode and not np.isnan(tg_hdl):
                st.metric(
                    "TG / HDL Ratio",
                    f"{tg_hdl:.2f}",
                    delta="High (>3.0)" if tg_hdl > 3.0 else "Optimal",
                    delta_color="inverse",
                )

        with r3:
            st.markdown("**Key Clinical Risk Drivers Identified:**")
            drivers = []
            if family_history == "Yes":
                drivers.append("• **Family History:** Positive first-degree diabetes history.")
            if whtr >= 0.50:
                drivers.append(f"• **Central Adiposity:** Waist-to-Height Ratio ({whtr:.2f}) exceeds 0.50.")
            if age >= 45:
                drivers.append(f"• **Age Factor:** Age {age} places patient in higher metabolic risk bracket.")
            if sys_bp >= 130 or dia_bp >= 85 or hypertension == "Yes":
                drivers.append(f"• **Blood Pressure:** Elevated reading ({sys_bp}/{dia_bp} mmHg) or hypertension history.")
            if ethnicity == "Non-Hispanic Asian / South Asian" and (bmi >= 23.0 or whtr >= 0.50):
                drivers.append("• **South Asian Phenotype Alert:** Elevated metabolic risk starts at BMI ≥ 23.0.")
            if "Tier 2" in mode and not np.isnan(tg_hdl) and tg_hdl > 3.0:
                drivers.append(f"• **Insulin Resistance Marker:** Elevated TG/HDL ratio ({tg_hdl:.2f}).")

            if drivers:
                for d in drivers:
                    st.markdown(d)
            else:
                st.markdown("• No major clinical red flags detected across entered metrics.")

            st.info(
                "**Clinical Next Step:** "
                + (
                    "Recommend confirmatory **HbA1c** or **Fasting Plasma Glucose** lab test with a physician."
                    if prob >= threshold
                    else "Maintain regular physical activity, balanced nutrition, and routine annual checkups."
                )
            )
        st.caption(
            "Disclaimer: This tool is an academic ML screening prototype trained on NHANES data and is not a medical diagnosis."
        )
