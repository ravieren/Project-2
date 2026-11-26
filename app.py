"""Streamlit app: FinTech savings-account churn prediction.

Run:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from churn_utils import CATEGORY_VALUES, RAW_FEATURES, risk_band  # noqa: F401  (needed to unpickle the pipeline)

ROOT = Path(__file__).parent
st.set_page_config(page_title="Savings Churn Predictor", page_icon="🏦", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models/churn_model.joblib")


@st.cache_data
def load_report():
    return pd.read_csv(ROOT / "outputs/customer_risk_report.csv")


@st.cache_data
def load_csv(rel):
    return pd.read_csv(ROOT / rel)


bundle = load_model()
pipe, HIGH, MED = bundle["pipeline"], bundle["high_threshold"], bundle["medium_threshold"]
COLORS = {"High": "#E45756", "Medium": "#F58518", "Low": "#54A24B"}

ACTIONS = {
    "High": "Immediate outreach: personal call / in-app nudge, a retention offer (e.g. bonus interest or "
            "cashback on the next deposit), and a proactive fix for any failed payments or open support issues.",
    "Medium": "Targeted engagement: push notification + email nudging them to set a savings goal and enable auto-save; "
              "feature-education campaign; monitor weekly.",
    "Low": "Business as usual: standard lifecycle communication, loyalty rewards, and cross-sell of the Plus / Premium plan.",
}


def reasons(r):
    out = []
    if r["failed_payments_6m"] >= 2: out.append(f"{int(r['failed_payments_6m'])} failed payments in 6 months (strongest churn signal)")
    elif r["failed_payments_6m"] == 1: out.append("1 failed payment in 6 months")
    if r["support_tickets_6m"] >= 2: out.append(f"{int(r['support_tickets_6m'])} support tickets in 6 months")
    if r["account_tenure_months"] < 12: out.append("new customer (tenure under 12 months)")
    if r["days_since_last_login"] > 21: out.append(f"no login for {int(r['days_since_last_login'])} days")
    if r["auto_save_enabled"] == 0: out.append("auto-save is not enabled")
    if r["has_savings_goal"] == 0: out.append("no savings goal set")
    if r["monthly_transactions"] <= 3: out.append("very low monthly transactions")
    return out or ["no strong individual risk flags"]


def score(df):
    p = pipe.predict_proba(df[RAW_FEATURES])[:, 1]
    out = df.copy()
    out["churn_probability"] = p.round(4)
    out["risk_category"] = risk_band(p, HIGH, MED)
    return out


st.title("🏦 Savings Account Churn Predictor")
st.caption(f"Model: **{bundle['model_name']}** · High-risk threshold {HIGH:.2f} · Medium-risk threshold {MED:.2f}")
tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict a customer", "📂 Batch scoring", "📊 Insights dashboard", "🧪 Model performance"])

# ------------------------------------------------------------------ single prediction
with tab1:
    st.subheader("Enter customer details")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", 18, 90, 35)
        region = st.selectbox("Region", CATEGORY_VALUES["region"])
        employment = st.selectbox("Employment type", [v for v in CATEGORY_VALUES["employment_type"] if v != "Unknown"])
        income = st.number_input("Annual income (₹)", 12000, 2_500_000, 52000, step=1000)
        tenure = st.number_input("Account tenure (months)", 1, 72, 24)
    with c2:
        plan = st.selectbox("App plan", [v for v in CATEGORY_VALUES["app_plan"] if v != "Unknown"])
        seg = st.selectbox("Risk segment", CATEGORY_VALUES["risk_segment"])
        txns = st.number_input("Monthly transactions", 0, 40, 7)
        spend = st.number_input("Monthly spend (₹)", 0.0, 50000.0, 700.0, step=50.0)
        balance = st.number_input("Average balance (₹)", 0.0, 800000.0, 7400.0, step=500.0)
    with c3:
        failed = st.number_input("Failed payments (last 6 months)", 0, 10, 0)
        tickets = st.number_input("Support tickets (last 6 months)", 0, 10, 0)
        login = st.number_input("Days since last login", 0, 365, 9)
        goal = st.checkbox("Has savings goal", value=False)
        auto = st.checkbox("Auto-save enabled", value=False)

    if st.button("Predict churn risk", type="primary"):
        row = pd.DataFrame([{
            "age": age, "region": region, "employment_type": employment, "annual_income_inr": income,
            "account_tenure_months": tenure, "app_plan": plan, "risk_segment": seg,
            "monthly_transactions": txns, "monthly_spend_inr": spend, "average_balance_inr": balance,
            "failed_payments_6m": failed, "support_tickets_6m": tickets, "days_since_last_login": login,
            "has_savings_goal": int(goal), "auto_save_enabled": int(auto)}])
        res = score(row).iloc[0]
        band, p = res["risk_category"], res["churn_probability"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Churn score", f"{p:.1%}")
        m2.metric("Risk category", band)
        m3.metric("Flagged for retention?", "Yes" if p >= HIGH else "No")
        st.progress(min(float(p), 1.0))
        st.markdown(f"<div style='padding:12px;border-radius:8px;background:{COLORS[band]}22;border-left:6px solid {COLORS[band]}'>"
                    f"<b>{band} risk</b> — {ACTIONS[band]}</div>", unsafe_allow_html=True)
        st.markdown("**Risk flags for this customer**")
        for r in reasons(row.iloc[0]): st.write(f"• {r}")
        st.caption("Note: the score is a ranking score from a class-weighted model, not a literal probability; "
                   "the observed churn rate in the data is 5%.")

# ------------------------------------------------------------------ batch scoring
with tab2:
    st.subheader("Score a CSV of customers")
    st.write("Upload a CSV with the original dataset columns (churn_90d is optional).")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        raw = pd.read_csv(up)
        missing = [c for c in RAW_FEATURES if c not in raw.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            res = score(raw)
            keep = (["customer_id"] if "customer_id" in res else []) + ["churn_probability", "risk_category"] + RAW_FEATURES
            res = res[keep].sort_values("churn_probability", ascending=False)
            counts = res.risk_category.value_counts().reindex(["High", "Medium", "Low"]).fillna(0).astype(int)
            a, b, c = st.columns(3)
            a.metric("High risk", f"{counts['High']:,}"); b.metric("Medium risk", f"{counts['Medium']:,}"); c.metric("Low risk", f"{counts['Low']:,}")
            st.dataframe(res.head(500), width="stretch")
            st.download_button("Download scored customers (CSV)", res.to_csv(index=False).encode(), "scored_customers.csv", "text/csv")

# ------------------------------------------------------------------ dashboard
with tab3:
    rep = load_report()
    st.subheader("Portfolio overview")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers", f"{len(rep):,}")
    k2.metric("Overall churn rate", f"{rep.actual_churn_90d.mean():.2%}")
    k3.metric("High-risk customers", f"{(rep.risk_category == 'High').sum():,}")
    k4.metric("Avg. days since login", f"{rep.days_since_last_login.mean():.1f}")

    held = rep[rep.data_split == "test"]
    st.markdown("**Risk tiers on the held-out test set (customers the model never saw)**")
    tier = held.groupby("risk_category").agg(customers=("customer_id", "count"),
                                              actual_churn_rate=("actual_churn_90d", "mean")).reindex(["High", "Medium", "Low"])
    tier["actual_churn_rate"] = (tier.actual_churn_rate * 100).round(2)
    l, r = st.columns(2)
    l.bar_chart(tier["customers"]); r.bar_chart(tier["actual_churn_rate"])
    l.caption("Customers per tier"); r.caption("Actual churn % per tier")

    st.markdown("**Churn rate by segment**")
    dim = st.selectbox("Group by", ["region", "employment_type", "app_plan", "risk_segment",
                                    "failed_payments_6m", "support_tickets_6m", "auto_save_enabled", "has_savings_goal"])
    seg_df = rep.groupby(dim).agg(customers=("customer_id", "count"), churn_pct=("actual_churn_90d", lambda s: round(s.mean() * 100, 2)),
                                  avg_model_score=("churn_probability", "mean")).round(3)
    st.bar_chart(seg_df["churn_pct"]); st.dataframe(seg_df, width="stretch")

    st.markdown("**Top 25 highest-risk customers (test set)**")
    st.dataframe(held.head(25)[["customer_id", "churn_probability", "risk_category", "failed_payments_6m",
                                "support_tickets_6m", "account_tenure_months", "days_since_last_login"]], width="stretch")
    with st.expander("EDA charts"):
        for f in sorted((ROOT / "outputs/eda").glob("*.png")):
            st.image(str(f), caption=f.stem.replace("_", " "))

# ------------------------------------------------------------------ model performance
with tab4:
    m = json.loads((ROOT / "outputs/model/final_metrics.json").read_text())
    st.subheader(f"Final test-set results — {m['best_model']} (threshold {m['high_threshold']:.2f})")
    cols = st.columns(6)
    for col, k in zip(cols, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]):
        col.metric(k, f"{m[k]:.3f}")
    st.write(f"Flags **{m['flagged_pct']:.1f}%** of customers and catches **{m['Recall']:.0%}** of churners "
             f"({m['lift_top_flagged']:.1f}× better than random targeting).")
    st.markdown("**All models (test set, default 0.5 threshold and validation-tuned threshold)**")
    st.dataframe(load_csv("outputs/model/model_comparison.csv"), width="stretch")
    st.dataframe(load_csv("outputs/model/model_comparison_tuned_threshold.csv"), width="stretch")
    st.image(str(ROOT / "outputs/model/evaluation_plots.png"))
    a, b = st.columns(2)
    a.image(str(ROOT / "outputs/model/threshold_curve.png")); b.image(str(ROOT / "outputs/model/feature_importance.png"))
