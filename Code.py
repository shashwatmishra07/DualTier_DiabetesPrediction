from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. CONFIGURE PATHS
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "nhanesdataset"
MERGED_CSV_PATH = BASE_DIR / "merged_nhanes.csv"
GENERAL_MODEL_PATH = BASE_DIR / "diabetes_model.joblib"
UNDX_MODEL_PATH = BASE_DIR / "undiagnosed_calibrated_model.joblib"

# 2. LOAD MERGED CSV (OR BUILD IT IF NOT SAVED YET)
if MERGED_CSV_PATH.exists():
    print(f"Loading cached merged dataset from {MERGED_CSV_PATH}...")
    df = pd.read_csv(MERGED_CSV_PATH, encoding="latin-1", low_memory=False)
else:
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")
    dfs = [pd.read_csv(f, encoding="latin-1", low_memory=False) for f in csv_files]
    df = dfs[0]
    for next_df in dfs[1:]:
        overlap = [c for c in next_df.columns if c in df.columns and c != "SEQN"]
        df = df.merge(next_df.drop(columns=overlap), on="SEQN", how="outer")
    df.to_csv(MERGED_CSV_PATH, index=False)
    print(f"Merged {len(csv_files)} files and saved to {MERGED_CSV_PATH}")

# Filter to adults (20+ years old)
df = df[df["RIDAGEYR"] >= 20].copy()

# 3. CLEAN NHANES SPECIAL MISSING CODES (7/9, 77/99, 777/999)
for col in ["DIQ010", "MCQ300C", "SMQ020", "BPQ020", "PAQ605", "PAQ650"]:
    if col in df.columns:
        df[col] = df[col].replace({7: np.nan, 9: np.nan})

if "ALQ130" in df.columns:
    df["ALQ130"] = df["ALQ130"].replace({777: np.nan, 999: np.nan})

# 4. FEATURE ENGINEERING: CLINICAL RATIOS
def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    # Waist-to-Height Ratio (strong visceral fat indicator across all ethnicities)
    if "BMXWAIST" in data.columns and "BMXHT" in data.columns:
        data["WHtR"] = data["BMXWAIST"] / data["BMXHT"].replace(0, np.nan)

    # Pulse Pressure & Mean Arterial Pressure (vascular stiffness markers)
    if "BPXSY1" in data.columns and "BPXDI1" in data.columns:
        data["pulse_pressure"] = data["BPXSY1"] - data["BPXDI1"]
        data["mean_arterial_pressure"] = data["BPXDI1"] + (data["pulse_pressure"] / 3.0)

    # Age x BMI interaction
    if "RIDAGEYR" in data.columns and "BMXBMI" in data.columns:
        data["age_bmi_interaction"] = data["RIDAGEYR"] * data["BMXBMI"]

    # Optional blood lipid insulin-resistance ratio (only if lab columns exist)
    if "LBXTR" in data.columns and "LBDHDD" in data.columns:
        data["tg_hdl_ratio"] = data["LBXTR"] / data["LBDHDD"].replace(0, np.nan)

    return data

df = add_engineered_features(df)

# 5. DEFINE TARGET VARIABLES
has_diag = df["DIQ010"] == 1 if "DIQ010" in df.columns else pd.Series(False, index=df.index)
high_a1c = df["LBXGH"] >= 6.5 if "LBXGH" in df.columns else pd.Series(False, index=df.index)
high_glu = df["LBXGLU"] >= 126 if "LBXGLU" in df.columns else pd.Series(False, index=df.index)

known_mask = pd.Series(False, index=df.index)
if "DIQ010" in df.columns:
    known_mask |= df["DIQ010"].isin([1, 2, 3])
if "LBXGH" in df.columns:
    known_mask |= df["LBXGH"].notna()
if "LBXGLU" in df.columns:
    known_mask |= df["LBXGLU"].notna()

df = df[known_mask].copy()
df["target_all"] = (has_diag.loc[df.index] | high_a1c.loc[df.index] | high_glu.loc[df.index]).astype(int)

# 6. SELECT LEAK-FREE FEATURES (Original + Engineered + Extra Lifestyle/Lab Columns)
candidate_numeric = [
    "RIDAGEYR",              # Age in years
    "BMXBMI",                # BMI (kg/m^2)
    "BMXWAIST",              # Waist Circumference (cm)
    "BMXHT",                 # Height (cm)
    "WHtR",                  # Engineered: Waist-to-Height Ratio
    "BPXSY1",                # Systolic Blood Pressure
    "BPXDI1",                # Diastolic Blood Pressure
    "pulse_pressure",        # Engineered: Systolic - Diastolic
    "mean_arterial_pressure",# Engineered: MAP
    "age_bmi_interaction",   # Engineered: Age * BMI
    "SLD012",                # Sleep hours (if present)
    "ALQ130",                # Avg alcoholic drinks/day (if present)
    "LBXTR",                 # Triglycerides (if lab file merged)
    "LBDHDD",                # HDL Cholesterol (if lab file merged)
    "tg_hdl_ratio",          # Engineered: TG / HDL ratio
]

candidate_categorical = [
    "RIAGENDR",  # Gender
    "RIDRETH3",  # Race/Hispanic origin
    "MCQ300C",   # Close relative had diabetes?
    "SMQ020",    # Smoked at least 100 cigarettes?
    "BPQ020",    # Ever told you had high blood pressure?
    "PAQ605",    # Vigorous work activity?
    "PAQ650",    # Vigorous recreational activity?
]

numeric_features = [c for c in candidate_numeric if c in df.columns]
categorical_features = [c for c in candidate_categorical if c in df.columns]
all_features = numeric_features + categorical_features

print(f"\nActive Numeric Features ({len(numeric_features)}): {numeric_features}")
print(f"Active Categorical Features ({len(categorical_features)}): {categorical_features}\n")

def build_preprocessor(num_cols, cat_cols):
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ]
    )

# ==============================================================================
# TRACK A: ALL-ADULT SCREENING MODEL (5-Fold CV + Test Split)
# ==============================================================================
X = df[all_features]
y = df["target_all"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

gb_pipeline = Pipeline(
    steps=[
        ("prep", build_preprocessor(numeric_features, categorical_features)),
        (
            "clf",
            HistGradientBoostingClassifier(
                max_iter=250,
                max_depth=4,
                learning_rate=0.05,
                l2_regularization=1.0,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ]
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_auc = cross_val_score(gb_pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

gb_pipeline.fit(X_train, y_train)
gb_probs = gb_pipeline.predict_proba(X_test)[:, 1]

print("=== TRACK A: All-Adult Screening Model (HistGradientBoosting) ===")
print(f"5-Fold CV ROC-AUC: {cv_auc.mean():.4f} (+/- {cv_auc.std():.4f})")
print(f"Holdout ROC-AUC:   {roc_auc_score(y_test, gb_probs):.4f}")
print(f"Holdout PR-AUC:    {average_precision_score(y_test, gb_probs):.4f}")
print(classification_report(y_test, (gb_probs >= 0.40).astype(int)))

# Permutation Feature Importance (Top 10 predictors)
perm = permutation_importance(
    gb_pipeline, X_test, y_test, n_repeats=10, random_state=42, scoring="roc_auc", n_jobs=-1
)
imp_df = pd.DataFrame({
    "Feature": all_features,
    "AUC_Drop": perm.importances_mean,
}).sort_values("AUC_Drop", ascending=False)

print("=== Top 10 Most Important Features ===")
print(imp_df.head(10).to_string(index=False))
print()

joblib.dump(gb_pipeline, GENERAL_MODEL_PATH)

# ==============================================================================
# TRACK B: UNDIAGNOSED-ONLY + PROBABILITY CALIBRATION (True Clinical Risk %)
# ==============================================================================
if "DIQ010" in df.columns and ("LBXGH" in df.columns or "LBXGLU" in df.columns):
    # Exclude people who already reported a doctor diagnosis (DIQ010 == 1)
    undx_df = df[df["DIQ010"] != 1].copy()

    has_lab = pd.Series(False, index=undx_df.index)
    high_a1c_u = pd.Series(False, index=undx_df.index)
    high_glu_u = pd.Series(False, index=undx_df.index)

    if "LBXGH" in undx_df.columns:
        has_lab |= undx_df["LBXGH"].notna()
        high_a1c_u = undx_df["LBXGH"] >= 6.5
    if "LBXGLU" in undx_df.columns:
        has_lab |= undx_df["LBXGLU"].notna()
        high_glu_u = undx_df["LBXGLU"] >= 126

    undx_df = undx_df[has_lab].copy()
    undx_df["target_undx"] = (high_a1c_u.loc[undx_df.index] | high_glu_u.loc[undx_df.index]).astype(int)

    X_u = undx_df[all_features]
    y_u = undx_df["target_undx"]

    Xu_train, Xu_test, yu_train, yu_test = train_test_split(
        X_u, y_u, test_size=0.20, random_state=42, stratify=y_u
    )

    base_gb = Pipeline(
        steps=[
            ("prep", build_preprocessor(numeric_features, categorical_features)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    max_depth=4,
                    learning_rate=0.05,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]
    )

    # Calibrate so predicted probabilities match real-world incidence rates
    calibrated_model = CalibratedClassifierCV(estimator=base_gb, method="isotonic", cv=5)
    calibrated_model.fit(Xu_train, yu_train)
    cal_probs = calibrated_model.predict_proba(Xu_test)[:, 1]

    print("=== TRACK B: Undiagnosed-Only Calibrated Model ===")
    print(f"Undiagnosed cohort size: {len(undx_df)} (Positive rate: {y_u.mean():.2%})")
