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

undx = df[(df["DIQ010"] != 1) & (df["LBXGH"].notna())].copy()
undx["target_undx"] = (undx["LBXGH"] >= 6.5).astype(int)

t1_num = [c for c in [
    "RIDAGEYR", "BMXBMI", "BMXWAIST", "BMXHT", "WHtR",
    "BPXSY1", "BPXDI1", "pulse_pressure", "mean_arterial_pressure",
    "age_bmi_interaction", "ALQ130",
] if c in undx.columns]
t1_cat = [c for c in [
    "RIAGENDR", "RIDRETH3", "MCQ300C", "SMQ020", "BPQ020", "PAQ605", "PAQ650",
] if c in undx.columns]
cols = t1_num + t1_cat

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), t1_num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), t1_cat),
])

blend = VotingClassifier([
    ("hgb", Pipeline([("prep", prep), ("clf", HistGradientBoostingClassifier(max_iter=300, max_depth=4, learning_rate=0.03, min_samples_leaf=30, l2_regularization=3.0, random_state=42))])),
    ("rf", Pipeline([("prep", prep), ("clf", RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=10, random_state=42, n_jobs=1))])),
    ("lr", Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, C=0.5))])),
], voting="soft", weights=[0.6, 0.25, 0.15])

model = CalibratedClassifierCV(estimator=blend, method="sigmoid", cv=3)

X_tr, X_te, y_tr, y_te = train_test_split(
    undx[cols], undx["target_undx"], test_size=0.20, random_state=42, stratify=undx["target_undx"]
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_p = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]

grid = np.linspace(0.05, 0.50, 46)
best_t = float(grid[int(np.argmax([f1_score(y_tr, (oof_p >= t).astype(int)) for t in grid]))])

model.fit(X_tr, y_tr)
p = model.predict_proba(X_te)[:, 1]
pred = (p >= best_t).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()

out = pd.DataFrame([{
    "model": "Tier1_Undx_Improved_CalBlend",
    "n_test": len(y_te),
    "pos_rate": round(float(y_te.mean()), 4),
    "oof_roc_auc": round(float(roc_auc_score(y_tr, oof_p)), 4),
    "holdout_roc_auc": round(float(roc_auc_score(y_te, p)), 4),
    "holdout_pr_auc": round(float(average_precision_score(y_te, p)), 4),
    "brier": round(float(brier_score_loss(y_te, p)), 4),
    "best_thresh": round(best_t, 2),
    "holdout_acc": round(float(accuracy_score(y_te, pred)), 4),
    "holdout_f1": round(float(f1_score(y_te, pred)), 4),
    "holdout_recall": round(float(recall_score(y_te, pred)), 4),
    "holdout_precision": round(float(precision_score(y_te, pred)), 4),
    "recall_at_015": round(float(recall_score(y_te, (p >= 0.15).astype(int))), 4),
    "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
}])

print(out.to_string(index=False))
out.to_csv(BASE_DIR / "improved_undx_stats.csv", index=False)
joblib.dump(model, BASE_DIR / "improved_tier1_undx_model.joblib")
