import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "merged_nhanes.csv", encoding="latin-1", low_memory=False)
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
    df["has_tg"] = df["LBXTR"].notna().astype(int)
    df["has_hdl"] = df["LBDHDD"].notna().astype(int)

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
t2_num = [c for c in t1_num + ["SLD012", "LBXTR", "LBDHDD", "tg_hdl_ratio", "has_tg", "has_hdl"] if c in df_all.columns]

def make_prep(num_cols, cat_cols):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
    ])

def build_ensemble(num_cols, cat_cols):
    hgb = Pipeline([
        ("prep", make_prep(num_cols, cat_cols)),
        ("clf", HistGradientBoostingClassifier(
            max_iter=350, max_depth=5, learning_rate=0.03,
            min_samples_leaf=30, l2_regularization=3.0, random_state=42
        )),
    ])
    rf = Pipeline([
        ("prep", make_prep(num_cols, cat_cols)),
        ("clf", RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=10,
            random_state=42, n_jobs=1
        )),
    ])
    lr = Pipeline([
        ("prep", make_prep(num_cols, cat_cols)),
        ("clf", LogisticRegression(max_iter=1000, C=0.5)),
    ])
    blend = VotingClassifier([("hgb", hgb), ("rf", rf), ("lr", lr)], voting="soft", weights=[0.6, 0.25, 0.15])
    return CalibratedClassifierCV(estimator=blend, method="sigmoid", cv=3)

y = df_all["target_all"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []

for label, cols, num_cols, save_name in [
    ("Tier1_Improved_CalBlend", t1_num + t1_cat, t1_num, "improved_tier1_model.joblib"),
    ("Tier2_Improved_CalBlend", t2_num + t1_cat, t2_num, "improved_tier2_model.joblib"),
]:
    X_tr, X_te, y_tr, y_te = train_test_split(df_all[cols], y, test_size=0.20, random_state=42, stratify=y)
    model = build_ensemble(num_cols, t1_cat)

    oof_probs = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    grid = np.linspace(0.25, 0.70, 46)
    best_t = float(grid[int(np.argmax([f1_score(y_tr, (oof_probs >= t).astype(int)) for t in grid]))])

    model.fit(X_tr, y_tr)
    te_probs = model.predict_proba(X_te)[:, 1]
    te_pred = (te_probs >= best_t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, te_pred).ravel()

    joblib.dump(model, BASE_DIR / save_name)
    rows.append({
        "model": label,
        "oof_roc_auc": round(float(roc_auc_score(y_tr, oof_probs)), 4),
        "holdout_roc_auc": round(float(roc_auc_score(y_te, te_probs)), 4),
        "holdout_pr_auc": round(float(average_precision_score(y_te, te_probs)), 4),
        "brier": round(float(brier_score_loss(y_te, te_probs)), 4),
        "oof_best_thresh": round(best_t, 2),
        "holdout_acc": round(float(accuracy_score(y_te, te_pred)), 4),
        "holdout_f1": round(float(f1_score(y_te, te_pred)), 4),
        "holdout_recall": round(float(recall_score(y_te, te_pred)), 4),
        "holdout_precision": round(float(precision_score(y_te, te_pred)), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    })

out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(BASE_DIR / "improved_eval_stats.csv", index=False)
