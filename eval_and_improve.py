import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("merged_nhanes.csv", encoding="latin-1", low_memory=False)
df = df[df["RIDAGEYR"] >= 20].copy()

for col in ["DIQ010", "MCQ300C", "SMQ020", "BPQ020", "PAQ605", "PAQ650"]:
    if col in df.columns:
        df[col] = df[col].replace({7: np.nan, 9: np.nan})
if "ALQ130" in df.columns:
    df["ALQ130"] = df["ALQ130"].replace({777: np.nan, 999: np.nan})

if {"BMXWAIST", "BMXHT"}.issubset(df.columns):
    df["WHtR"] = df["BMXWAIST"] / df["BMXHT"].replace(0, np.nan)
if {"BPXSY1", "BPXDI1"}.issubset(df.columns):
    df["pulse_pressure"] = df["BPXSY1"] - df["BPXDI1"]
    df["mean_arterial_pressure"] = df["BPXDI1"] + df["pulse_pressure"] / 3.0
if {"RIDAGEYR", "BMXBMI"}.issubset(df.columns):
    df["age_bmi_interaction"] = df["RIDAGEYR"] * df["BMXBMI"]
if {"LBXTR", "LBDHDD"}.issubset(df.columns):
    df["tg_hdl_ratio"] = df["LBXTR"] / df["LBDHDD"].replace(0, np.nan)

has_diag = df["DIQ010"] == 1 if "DIQ010" in df.columns else pd.Series(False, index=df.index)
high_a1c = df["LBXGH"] >= 6.5 if "LBXGH" in df.columns else pd.Series(False, index=df.index)
known_mask = (df["DIQ010"].isin([1, 2, 3]) if "DIQ010" in df.columns else False) | (
    df["LBXGH"].notna() if "LBXGH" in df.columns else False
)
df_all = df[known_mask].copy()
df_all["target_all"] = (has_diag.loc[df_all.index] | high_a1c.loc[df_all.index]).astype(int)

t1_num = [c for c in [
    "RIDAGEYR", "BMXBMI", "BMXWAIST", "BMXHT", "WHtR",
    "BPXSY1", "BPXDI1", "pulse_pressure", "mean_arterial_pressure",
    "age_bmi_interaction", "ALQ130",
] if c in df_all.columns]
t1_cat = [c for c in [
    "RIAGENDR", "RIDRETH3", "MCQ300C", "SMQ020", "BPQ020", "PAQ605", "PAQ650",
] if c in df_all.columns]
t2_num = [c for c in t1_num + ["SLD012", "LBXTR", "LBDHDD", "tg_hdl_ratio"] if c in df_all.columns]

def make_prep(num_cols, cat_cols):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ])

y = df_all["target_all"]
X1_tr, X1_te, y_tr, y_te = train_test_split(df_all[t1_num + t1_cat], y, test_size=0.20, random_state=42, stratify=y)
X2_tr, X2_te, _, _ = train_test_split(df_all[t2_num + t1_cat], y, test_size=0.20, random_state=42, stratify=y)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

candidates = {
    "T1_Base_HGB": (
        Pipeline([("prep", make_prep(t1_num, t1_cat)), ("clf", HistGradientBoostingClassifier(max_iter=250, max_depth=4, learning_rate=0.05, l2_regularization=1.0, class_weight="balanced", random_state=42))]),
        X1_tr, X1_te,
    ),
    "T1_Imp_HGB_LR_Blend": (
        VotingClassifier([
            ("hgb", Pipeline([("prep", make_prep(t1_num, t1_cat)), ("clf", HistGradientBoostingClassifier(max_iter=350, max_depth=5, learning_rate=0.03, min_samples_leaf=30, l2_regularization=3.0, class_weight="balanced", random_state=42))])),
            ("lr", Pipeline([("prep", make_prep(t1_num, t1_cat)), ("clf", LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced"))])),
        ], voting="soft", weights=[0.8, 0.2]),
        X1_tr, X1_te,
    ),
    "T2_Base_HGB": (
        Pipeline([("prep", make_prep(t2_num, t1_cat)), ("clf", HistGradientBoostingClassifier(max_iter=250, max_depth=4, learning_rate=0.05, l2_regularization=1.0, class_weight="balanced", random_state=42))]),
        X2_tr, X2_te,
    ),
    "T2_Imp_Calibrated_HGB": (
        CalibratedClassifierCV(
            estimator=Pipeline([("prep", make_prep(t2_num, t1_cat)), ("clf", HistGradientBoostingClassifier(max_iter=350, max_depth=5, learning_rate=0.03, min_samples_leaf=30, l2_regularization=3.0, class_weight="balanced", random_state=42))]),
            method="sigmoid", cv=3,
        ),
        X2_tr, X2_te,
    ),
}

rows = []
for name, (pipe, X_tr, X_te) in candidates.items():
    cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
    pipe.fit(X_tr, y_tr)
    probs = pipe.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.40).astype(int)
    grid = np.linspace(0.20, 0.70, 51)
    best_t = float(grid[int(np.argmax([f1_score(y_te, (probs >= t).astype(int)) for t in grid]))])
    tn, fp, fn, tp = confusion_matrix(y_te, preds).ravel()
    rows.append({
        "model": name,
        "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
        "cv_roc_auc_std": round(float(cv_auc.std()), 4),
        "holdout_roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
        "holdout_pr_auc": round(float(average_precision_score(y_te, probs)), 4),
        "brier": round(float(brier_score_loss(y_te, probs)), 4),
        "recall_040": round(float(recall_score(y_te, preds)), 4),
        "precision_040": round(float(precision_score(y_te, preds)), 4),
        "f1_040": round(float(f1_score(y_te, preds)), 4),
        "best_thresh": round(best_t, 2),
        "best_f1": round(float(f1_score(y_te, (probs >= best_t).astype(int))), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    })

out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv("eval_summary_stats.csv", index=False)
