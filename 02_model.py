"""Steps 4-9: feature prep, split, model comparison, evaluation, threshold tuning, risk report.

Run:  python 02_model.py
Outputs: models/churn_model.joblib, outputs/model/*, outputs/customer_risk_report.csv
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             fbeta_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from churn_utils import ID_COL, RAW_FEATURES, TARGET, build_preprocessor, risk_band

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
RS = 42
ROOT = Path(__file__).parent
OUT = ROOT / "outputs/model"
OUT.mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)

# ---------------------------------------------------------------- data
# Raw file is used on purpose: cleaning/imputation/capping live INSIDE the pipeline and are
# fitted on training data only (no leakage), and the same pipeline is reused by the Streamlit app.
df = pd.read_csv(ROOT / "data/raw/fintech_savings_dormancy.csv")
X, y = df[RAW_FEATURES], df[TARGET]
print(f"Class balance: {y.mean():.2%} churn  (imbalance ~1:{(1 - y.mean()) / y.mean():.0f}) -> using class weights + PR-AUC")

# 80:20 stratified split; a further stratified slice of the TRAIN part is held out as validation
# for threshold selection, so the test set is only touched once for the final evaluation.
X_tr_full, X_te, y_tr_full, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RS)
X_tr, X_val, y_tr, y_val = train_test_split(X_tr_full, y_tr_full, test_size=0.25, stratify=y_tr_full, random_state=RS)
print(f"train {len(X_tr):,} | validation {len(X_val):,} | test {len(X_te):,}  (churn rate: "
      f"{y_tr.mean():.3%} / {y_val.mean():.3%} / {y_te.mean():.3%})")

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=40,
                                            class_weight="balanced_subsample", n_jobs=-1, random_state=RS),
    "Extra Trees": ExtraTreesClassifier(n_estimators=300, max_depth=12, min_samples_leaf=40,
                                        class_weight="balanced_subsample", n_jobs=-1, random_state=RS),
}


def metrics_at(y_true, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, pred), "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred), "F1": f1_score(y_true, pred),
        "ROC-AUC": roc_auc_score(y_true, p), "PR-AUC": average_precision_score(y_true, p),
    }


# ------------------------------------------------------ fit & compare
fitted, rows = {}, []
for name, clf in models.items():
    pipe = Pipeline([("pre", build_preprocessor()), ("clf", clf)]).fit(X_tr, y_tr)
    fitted[name] = pipe
    pv = pipe.predict_proba(X_val)[:, 1]
    pt = pipe.predict_proba(X_te)[:, 1]
    m_val, m_te = metrics_at(y_val, pv), metrics_at(y_te, pt)
    rows.append({"Model": name, "Split": "validation", **m_val})
    rows.append({"Model": name, "Split": "test (thr=0.50)", **m_te})
    print(f"{name:20s} val ROC {m_val['ROC-AUC']:.4f} PR {m_val['PR-AUC']:.4f} | test ROC {m_te['ROC-AUC']:.4f} PR {m_te['PR-AUC']:.4f}")
comp = pd.DataFrame(rows).round(4)
comp.to_csv(OUT / "model_comparison.csv", index=False)

# best model chosen on VALIDATION PR-AUC (minority-class metric), never on test
val_tbl = comp[comp.Split == "validation"].set_index("Model")
best_name = val_tbl["PR-AUC"].idxmax()
best = fitted[best_name]
print(f"\nBest model (validation PR-AUC): {best_name}")

# ----------------------------------------------- threshold optimisation
pv = best.predict_proba(X_val)[:, 1]
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
trows = []
for t in grid:
    pred = (pv >= t).astype(int)
    trows.append({
        "threshold": t, "precision": precision_score(y_val, pred, zero_division=0),
        "recall": recall_score(y_val, pred), "f1": f1_score(y_val, pred),
        "f2": fbeta_score(y_val, pred, beta=2, zero_division=0),
        "flagged_pct": pred.mean() * 100,
    })
thr_df = pd.DataFrame(trows)

# Business rule: missing a churner is costlier than a wasted offer -> maximise F2 (recall weighted 2x)
# among thresholds that still keep precision >= 2x the base churn rate (so campaigns aren't wasteful).
base = y_val.mean()
ok = thr_df[thr_df.precision >= 2 * base]
pick = ok if len(ok) else thr_df
HIGH_THR = float(pick.loc[pick.f2.idxmax(), "threshold"])
# Tiers: High = at/above the tuned threshold; Medium = between the validation median score and the
# threshold (roughly the next ~30% of customers); Low = the bottom half of scores.
MED_THR = min(round(float(np.quantile(pv, 0.5)), 2), round(HIGH_THR - 0.05, 2))
print(f"Chosen threshold (validation): {HIGH_THR:.2f}  | medium-risk cut-off: {MED_THR:.2f}")
thr_df.round(4).to_csv(OUT / "threshold_analysis.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 5))
for c in ["precision", "recall", "f1", "f2"]:
    ax.plot(thr_df.threshold, thr_df[c], label=c)
ax.axvline(HIGH_THR, color="k", ls="--", label=f"chosen = {HIGH_THR:.2f}")
ax.set_xlabel("classification threshold"); ax.set_title(f"Threshold optimisation ({best_name}, validation set)")
ax.legend(); plt.tight_layout(); plt.savefig(OUT / "threshold_curve.png", dpi=130); plt.close()

# ------------------------------------------------- final test evaluation
pt = best.predict_proba(X_te)[:, 1]
final = metrics_at(y_te, pt, HIGH_THR)
cm = confusion_matrix(y_te, (pt >= HIGH_THR).astype(int))
tn, fp, fn, tp = cm.ravel()
final.update({"threshold": HIGH_THR, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
              "flagged_pct": float((pt >= HIGH_THR).mean() * 100),
              "lift_top_flagged": float((tp / max(tp + fp, 1)) / y_te.mean())})
print("\nFINAL TEST METRICS:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in final.items()}, indent=1))

# all-model test metrics at their own tuned threshold, for the comparison table in the report
alt = []
for name, pipe in fitted.items():
    pvv = pipe.predict_proba(X_val)[:, 1]
    best_t = max(grid, key=lambda t: fbeta_score(y_val, (pvv >= t).astype(int), beta=2, zero_division=0)
                 if precision_score(y_val, (pvv >= t).astype(int), zero_division=0) >= 2 * base else -1)
    alt.append({"Model": name, "tuned_threshold": best_t, **{k: round(v, 4) for k, v in metrics_at(y_te, pipe.predict_proba(X_te)[:, 1], best_t).items()}})
pd.DataFrame(alt).to_csv(OUT / "model_comparison_tuned_threshold.csv", index=False)
print(pd.DataFrame(alt).to_string(index=False))

# plots: confusion matrix, ROC, PR, model comparison
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", ax=ax[0], xticklabels=["No churn", "Churn"], yticklabels=["No churn", "Churn"])
ax[0].set_title(f"Confusion matrix ({best_name}, thr={HIGH_THR:.2f})"); ax[0].set_xlabel("predicted"); ax[0].set_ylabel("actual")
for name, pipe in fitted.items():
    p = pipe.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, p); ax[1].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_te, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_te, p); ax[2].plot(rc, pr, label=f"{name} ({average_precision_score(y_te, p):.3f})")
ax[1].plot([0, 1], [0, 1], "k:"); ax[1].set_title("ROC curves (test)"); ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR"); ax[1].legend()
ax[2].axhline(y_te.mean(), color="k", ls=":"); ax[2].set_title("Precision-Recall curves (test)"); ax[2].set_xlabel("recall"); ax[2].set_ylabel("precision"); ax[2].legend()
plt.tight_layout(); plt.savefig(OUT / "evaluation_plots.png", dpi=130); plt.close()

# ----------------------------------------------- feature importance
samp = X_te.sample(min(20000, len(X_te)), random_state=RS)
perm = permutation_importance(best, samp, y_te.loc[samp.index], scoring="average_precision",
                              n_repeats=5, random_state=RS, n_jobs=-1)
imp = pd.DataFrame({"feature": RAW_FEATURES, "importance": perm.importances_mean, "std": perm.importances_std}) \
    .sort_values("importance", ascending=False)
imp.to_csv(OUT / "feature_importance.csv", index=False)
plt.figure(figsize=(8, 5))
sns.barplot(data=imp, y="feature", x="importance", color="#4C78A8")
plt.title("Permutation importance (drop in PR-AUC when shuffled)"); plt.tight_layout()
plt.savefig(OUT / "feature_importance.png", dpi=130); plt.close()
print("\nTop drivers:\n", imp.head(6).round(4).to_string(index=False))

# --------------------------------------------- save model + risk report
joblib.dump({"pipeline": best, "model_name": best_name, "high_threshold": HIGH_THR, "medium_threshold": MED_THR,
             "test_metrics": final, "features": RAW_FEATURES}, ROOT / "models/churn_model.joblib")

split = pd.Series("train", index=df.index)
split.loc[X_val.index] = "validation"
split.loc[X_te.index] = "test"
proba = best.predict_proba(X)[:, 1]
risk = pd.DataFrame({
    ID_COL: df[ID_COL], "churn_probability": proba.round(4),
    "risk_category": risk_band(proba, HIGH_THR, MED_THR),
    "predicted_churn": (proba >= HIGH_THR).astype(int), "actual_churn_90d": y,
    "data_split": split,
})
risk = risk.join(df[["region", "employment_type", "app_plan", "risk_segment", "account_tenure_months",
                     "days_since_last_login", "failed_payments_6m", "support_tickets_6m",
                     "auto_save_enabled", "has_savings_goal"]])
risk = risk.sort_values("churn_probability", ascending=False)
risk.to_csv(ROOT / "outputs/customer_risk_report.csv", index=False)

tier = risk[risk.data_split == "test"].groupby("risk_category").agg(
    customers=(ID_COL, "count"), actual_churn_rate=("actual_churn_90d", "mean"),
    churners_caught=("actual_churn_90d", "sum")).reindex(["High", "Medium", "Low"])
tier["share_of_all_churners_%"] = (tier.churners_caught / tier.churners_caught.sum() * 100).round(1)
tier["actual_churn_rate"] = (tier.actual_churn_rate * 100).round(2)
tier.to_csv(OUT / "risk_tier_summary_test.csv")
print("\nRisk tiers on held-out test set:\n", tier.to_string())

with open(OUT / "final_metrics.json", "w") as f:
    json.dump({"best_model": best_name, "high_threshold": HIGH_THR, "medium_threshold": MED_THR, **final}, f, indent=2)
print("\nSaved model + risk report.")
