"""Step 1 & 2: Data cleaning/preprocessing + Exploratory Data Analysis.

Run:  python 01_clean_eda.py
Outputs: data/processed/cleaned_customers.csv, outputs/eda/*.png, outputs/data_quality_report.txt
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from churn_utils import BASE_NUM_COLS, BIN_COLS, CAT_COLS, TARGET, clean_invalid

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")

ROOT = Path(__file__).parent
RAW = ROOT / "data/raw/fintech_savings_dormancy.csv"
OUT_CSV = ROOT / "data/processed/cleaned_customers.csv"
EDA = ROOT / "outputs/eda"
EDA.mkdir(parents=True, exist_ok=True)
report = []


def log(msg=""):
    print(msg)
    report.append(str(msg))


# ------------------------------------------------------------------ load
df = pd.read_csv(RAW)
log(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
log("\n--- Missing values (before) ---")
miss = df.isna().sum()
log(miss[miss > 0].to_string())
log(f"\nDuplicate rows: {df.duplicated().sum()}  |  duplicate customer_id: {df.customer_id.duplicated().sum()}")
df = df.drop_duplicates().drop_duplicates(subset="customer_id")

# ------------------------------------------------ invalid / inconsistent
log("\n--- Invalid values found ---")
log(f"age < 18 or > 90        : {((df.age < 18) | (df.age > 90)).sum()}  (values like 0, 110, 125)")
log(f"days_since_last_login>365: {(df.days_since_last_login > 365).sum()}  (999 sentinel etc.)")
log(f"monthly_transactions == 0: {(df.monthly_transactions == 0).sum()}  (kept: valid, inactive customers)")
for c in CAT_COLS:
    log(f"{c}: {sorted(df[c].dropna().unique())}")
df = clean_invalid(df)  # impossible values -> NaN, categorical NaN -> 'Unknown'

# ------------------------------------------------------- missing values
log("\n--- Imputation ---")
for c in BASE_NUM_COLS:
    n = df[c].isna().sum()
    if n:
        med = df[c].median()
        df[c] = df[c].fillna(med)
        log(f"{c}: filled {n} NaN with median = {med:.2f}")

# ------------------------------------------------------ outliers (IQR)
log("\n--- Outliers (IQR rule, 1.5 x IQR) ---")
skewed = ["annual_income_inr", "monthly_spend_inr", "average_balance_inr", "monthly_transactions",
          "days_since_last_login"]  # small-integer counts (failed payments, tickets) are NOT capped: the tail is the signal
before = df[["annual_income_inr", "monthly_spend_inr", "average_balance_inr"]].copy()
rows = []
for c in BASE_NUM_COLS:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
    rows.append((c, n_out, round(100 * n_out / len(df), 2), round(lo, 1), round(hi, 1)))
    if c in skewed:  # winsorise (cap) rather than drop: outliers are real customers
        df[c] = df[c].clip(lo, hi)
log(pd.DataFrame(rows, columns=["column", "n_outliers", "pct", "lower", "upper"]).to_string(index=False))
log("Skewed money/activity columns were CAPPED at the IQR fences (no rows dropped). "
    "Age, tenure and the failed-payment / support-ticket counts were not capped "
    "(rare high counts are genuine churn signal).")

df[BIN_COLS + [TARGET]] = df[BIN_COLS + [TARGET]].astype(int)
df.to_csv(OUT_CSV, index=False)
log(f"\nCleaned dataset saved -> {OUT_CSV.relative_to(ROOT)}  shape={df.shape}")
log(f"Remaining NaN: {int(df.isna().sum().sum())}")

# ---------------------------------------------------------------- EDA
churn_rate = df[TARGET].mean()
log(f"\n=== EDA ===\nOverall churn rate: {churn_rate:.2%}  (imbalance ratio ~ 1 : {(1 - churn_rate) / churn_rate:.0f})")

# 1 churn distribution
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
counts = df[TARGET].value_counts().sort_index()
ax[0].bar(["No churn", "Churn"], counts.values, color=["#4C78A8", "#E45756"])
for i, v in enumerate(counts.values):
    ax[0].text(i, v, f"{v:,}", ha="center", va="bottom")
ax[0].set_title("Churn class counts")
ax[1].pie(counts.values, labels=["No churn", "Churn"], autopct="%1.1f%%", colors=["#4C78A8", "#E45756"])
ax[1].set_title("Class balance")
plt.tight_layout(); plt.savefig(EDA / "01_churn_distribution.png", dpi=130); plt.close()

# 2 churn rate by categorical / binary
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, c in zip(axes.ravel(), CAT_COLS + BIN_COLS):
    g = df.groupby(c)[TARGET].mean().mul(100).sort_values(ascending=False)
    sns.barplot(x=g.index.astype(str), y=g.values, ax=ax, color="#4C78A8")
    ax.axhline(churn_rate * 100, color="red", ls="--", lw=1, label="overall")
    ax.set_title(f"Churn % by {c}"); ax.set_ylabel("churn %"); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.1f}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=8)
axes[0, 0].legend()
plt.tight_layout(); plt.savefig(EDA / "02_churn_by_categories.png", dpi=130); plt.close()

# 3 numeric distributions: churned vs not
fig, axes = plt.subplots(3, 3, figsize=(15, 11))
for ax, c in zip(axes.ravel(), BASE_NUM_COLS):
    sns.boxplot(data=df, x=TARGET, y=c, ax=ax, palette=["#4C78A8", "#E45756"], showfliers=False)
    ax.set_title(c); ax.set_xlabel("churn_90d")
plt.tight_layout(); plt.savefig(EDA / "03_numeric_by_churn.png", dpi=130); plt.close()

# 4 churn rate by binned numeric drivers
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
bins = {
    "days_since_last_login": [-1, 3, 7, 14, 21, 30, 400],
    "failed_payments_6m": [-1, 0, 1, 2, 10],
    "support_tickets_6m": [-1, 0, 1, 2, 10],
    "monthly_transactions": [-1, 2, 4, 6, 8, 10, 40],
    "account_tenure_months": [0, 6, 12, 24, 36, 48, 72],
    "age": [17, 25, 30, 35, 45, 55, 91],
}
for ax, (c, b) in zip(axes.ravel(), bins.items()):
    g = df.groupby(pd.cut(df[c], b), observed=True)[TARGET].agg(["mean", "size"])
    ax.bar(g.index.astype(str), g["mean"] * 100, color="#F58518")
    ax.axhline(churn_rate * 100, color="red", ls="--", lw=1)
    ax.set_title(f"Churn % by {c}"); ax.tick_params(axis="x", rotation=30); ax.set_ylabel("churn %")
plt.tight_layout(); plt.savefig(EDA / "04_churn_by_numeric_bins.png", dpi=130); plt.close()

# 5 correlation heatmap
corr = df[BASE_NUM_COLS + BIN_COLS + [TARGET]].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.4, annot_kws={"size": 7})
plt.title("Correlation matrix"); plt.tight_layout(); plt.savefig(EDA / "05_correlation_heatmap.png", dpi=130); plt.close()
log("\nCorrelation with churn_90d:")
log(corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).round(3).to_string())

# 6 outlier handling before vs after (income, spend, balance)
raw = pd.read_csv(RAW)
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for j, c in enumerate(["annual_income_inr", "monthly_spend_inr", "average_balance_inr"]):
    sns.boxplot(x=raw[c].dropna(), ax=axes[0, j], color="#E45756"); axes[0, j].set_title(f"{c} (raw)")
    sns.boxplot(x=df[c], ax=axes[1, j], color="#54A24B"); axes[1, j].set_title(f"{c} (after IQR cap)")
plt.tight_layout(); plt.savefig(EDA / "06_outlier_before_after.png", dpi=130); plt.close()

# 7 segment heat map: login recency x failed payments
tmp = df.assign(login_bin=pd.cut(df.days_since_last_login, [-1, 7, 14, 30, 400], labels=["0-7", "8-14", "15-30", "30+"]),
                fail_bin=pd.cut(df.failed_payments_6m, [-1, 0, 1, 10], labels=["0", "1", "2+"]))
pv = tmp.pivot_table(index="login_bin", columns="fail_bin", values=TARGET, aggfunc="mean", observed=True) * 100
plt.figure(figsize=(6, 4)); sns.heatmap(pv, annot=True, fmt=".1f", cmap="Reds")
plt.title("Churn % : days since login x failed payments"); plt.tight_layout()
plt.savefig(EDA / "07_segment_heatmap.png", dpi=130); plt.close()

# churn vs non-churn summary table
summary = df.groupby(TARGET)[BASE_NUM_COLS + BIN_COLS].mean().T.round(3)
summary["diff_%"] = ((summary[1] - summary[0]) / summary[0].replace(0, np.nan) * 100).round(1)
log("\nMean of each feature, churned (1) vs not (0):")
log(summary.to_string())
summary.to_csv(ROOT / "outputs/churn_vs_nonchurn_summary.csv")

(ROOT / "outputs/data_quality_report.txt").write_text("\n".join(report), encoding="utf-8")
log("\nEDA charts saved to outputs/eda/")
