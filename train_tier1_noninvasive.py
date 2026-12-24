from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. PATHS (Leaves existing Code.py and existing .joblib models untouched)
BASE_DIR = Path(__file__).resolve().parent
MERGED_CSV_PATH = BASE_DIR / "merged_nhanes.csv"

TIER1_GENERAL_MODEL_PATH = BASE_DIR / "tier1_noninvasive_general.joblib"
TIER1_UNDX_MODEL_PATH = BASE_DIR / "tier1_noninvasive_undiagnosed.joblib"

# 2. LOAD CACHED MERGED DATA
if not MERGED_CSV_PATH.exists():
    raise FileNotFoundError(f"Could not find {MERGED_CSV_PATH}. Run Code.py first.")

df = pd.read_csv(MERGED_CSV_PATH, encoding="latin-1", low_memory=False)
df = df[df["RIDAGEYR"] >= 20].copy()

# 3. CLEAN NHANES SPECIAL MISSING CODES
for col in ["DIQ010", "MCQ300C", "SMQ020", "BPQ020", "PAQ605", "PAQ650"]:
    if col in df.columns:
        df[col] = df[col].replace({7: np.nan, 9: np.nan})

if "ALQ130" in df.columns:
    df["ALQ130"] = df["ALQ130"].replace({777: np.nan, 999: np.nan})

# 4. NON-INVASIVE FEATURE ENGINEERING (No blood/lab columns!)
def add_noninvasive_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    if "BMXWAIST" in data.columns and "BMXHT" in data.columns:
        data["WHtR"] = data["BMXWAIST"] / data["BMXHT"].replace(0, np.nan)

    if "BPXSY1" in data.columns and "BPXDI1" in data.columns:
        data["pulse_pressure"] = data["BPXSY1"] - data["BPXDI1"]
        data["mean_arterial_pressure"] = data["BPXDI1"] + (data["pulse_pressure"] / 3.0)

    if "RIDAGEYR" in data.columns and "BMXBMI" in data.columns:
        data["age_bmi_interaction"] = data["RIDAGEYR"] * data["BMXBMI"]

    return data

df = add_noninvasive_features(df)

# 5. DEFINE TARGETS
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

# 6. STRICTLY NON-INVASIVE FEATURES (Zero lab tests)
noninvasive_numeric = [
    "RIDAGEYR",              # Age (years)
    "BMXBMI",                # BMI (kg/m^2)
    "BMXWAIST",              # Waist Circumference (cm)
    "BMXHT",                 # Height (cm)
    "WHtR",                  # Waist-to-Height Ratio
    "BPXSY1",                # Systolic BP (mmHg)
    "BPXDI1",                # Diastolic BP (mmHg)
    "pulse_pressure",        # Pulse Pressure
    "mean_arterial_pressure",# Mean Arterial Pressure
    "age_bmi_interaction",   # Age x BMI
    "ALQ130",                # Avg alcoholic drinks/day
]

noninvasive_categorical = [
    "RIAGENDR",  # Gender
    "RIDRETH3",  # Race/Ethnicity
    "MCQ300C",   # Family history of diabetes
    "SMQ020",    # Smoking history
    "BPQ020",    # History of hypertension
    "PAQ605",    # Vigorous work activity
    "PAQ650",    # Vigorous recreational activity
]

numeric_features = [c for c in noninvasive_numeric if c in df.columns]
categorical_features = [c for c in noninvasive_categorical if c in df.columns]
all_features = numeric_features + categorical_features

print(f"=== TIER 1 NON-INVASIVE PIPELINE ===")
print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
print(f"Categorical features ({len(categorical_features)}): {categorical_features}\n")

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
# MODEL 1A: TIER 1 GENERAL SCREENING (All Adults, Non-Invasive)
# ==============================================================================
X = df[all_features]
y = df["target_all"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

tier1_general = Pipeline(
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
cv_auc = cross_val_score(tier1_general, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

tier1_general.fit(X_train, y_train)
probs_general = tier1_general.predict_proba(X_test)[:, 1]

print("--- Tier 1A: Non-Invasive All-Adult Screening ---")
print(f"5-Fold CV ROC-AUC: {cv_auc.mean():.4f} (+/- {cv_auc.std():.4f})")
print(f"Holdout ROC-AUC:   {roc_auc_score(y_test, probs_general):.4f}")
print(f"Holdout PR-AUC:    {average_precision_score(y_test, probs_general):.4f}")
print(classification_report(y_test, (probs_general >= 0.40).astype(int)))

perm = permutation_importance(
    tier1_general, X_test, y_test, n_repeats=10, random_state=42, scoring="roc_auc", n_jobs=-1
)
imp_df = pd.DataFrame({
    "Feature": all_features,
    "AUC_Drop": perm.importances_mean,
}).sort_values("AUC_Drop", ascending=False)
print("Top Non-Invasive Predictors:")
print(imp_df.head(8).to_string(index=False))
print()

joblib.dump(tier1_general, TIER1_GENERAL_MODEL_PATH)
print(f"Saved Tier 1A model -> {TIER1_GENERAL_MODEL_PATH}\n")

# ==============================================================================
# MODEL 1B: TIER 1 UNDIAGNOSED-ONLY CALIBRATED (Non-Invasive)
# ==============================================================================
if "DIQ010" in df.columns and ("LBXGH" in df.columns or "LBXGLU" in df.columns):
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

    base_undx = Pipeline(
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

    tier1_undx = CalibratedClassifierCV(estimator=base_undx, method="isotonic", cv=5)
    tier1_undx.fit(Xu_train, yu_train)
    cal_probs = tier1_undx.predict_proba(Xu_test)[:, 1]

    print("--- Tier 1B: Non-Invasive Undiagnosed-Only Calibrated ---")
    print(f"Cohort size:     {len(undx_df)} (Undiagnosed rate: {y_u.mean():.2%})")
    print(f"Holdout ROC-AUC: {roc_auc_score(yu_test, cal_probs):.4f}")
    print(f"Holdout PR-AUC:  {average_precision_score(yu_test, cal_probs):.4f}\n")

    joblib.dump(tier1_undx, TIER1_UNDX_MODEL_PATH)
    print(f"Saved Tier 1B model -> {TIER1_UNDX_MODEL_PATH}")
