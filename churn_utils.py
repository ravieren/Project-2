"""Shared preprocessing / feature-engineering code.

Used by the training script AND the Streamlit app so that exactly the same
transformations are applied at training time and at prediction time.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "churn_90d"
ID_COL = "customer_id"

CAT_COLS = ["region", "employment_type", "app_plan", "risk_segment"]
BIN_COLS = ["has_savings_goal", "auto_save_enabled"]
BASE_NUM_COLS = [
    "age", "annual_income_inr", "account_tenure_months", "monthly_transactions",
    "monthly_spend_inr", "average_balance_inr", "failed_payments_6m",
    "support_tickets_6m", "days_since_last_login",
]
ENG_NUM_COLS = [
    "spend_to_income", "balance_to_income", "balance_to_spend_months",
    "problem_events_6m", "tenure_years", "engagement_flags",
]
NUM_COLS = BASE_NUM_COLS + ENG_NUM_COLS
RAW_FEATURES = BASE_NUM_COLS + BIN_COLS + CAT_COLS

CATEGORY_VALUES = {
    "region": ["Metro", "Tier 1", "Tier 2", "Rural"],
    "employment_type": ["Salaried", "Self-employed", "Gig/Contract", "Unemployed", "Student", "Unknown"],
    "app_plan": ["Basic", "Plus", "Premium", "Unknown"],
    "risk_segment": ["Low", "Medium", "High"],
}

# ---------------------------------------------------------------- cleaning
AGE_MIN, AGE_MAX = 18, 90          # outside this range = invalid
LOGIN_MAX = 365                     # 999 (and anything > 1 year) = sentinel / invalid


def clean_invalid(df: pd.DataFrame) -> pd.DataFrame:
    """Turn impossible values into NaN (imputation happens later) and tidy categoricals."""
    df = df.copy()
    df.loc[(df["age"] < AGE_MIN) | (df["age"] > AGE_MAX), "age"] = np.nan
    df.loc[df["days_since_last_login"] > LOGIN_MAX, "days_since_last_login"] = np.nan
    for c in ["annual_income_inr", "monthly_spend_inr", "average_balance_inr"]:
        df.loc[df[c] <= 0, c] = np.nan
    for c in ["failed_payments_6m", "support_tickets_6m", "monthly_transactions", "account_tenure_months"]:
        df.loc[df[c] < 0, c] = np.nan
    for c in ["employment_type", "app_plan"]:
        df[c] = df[c].fillna("Unknown")
    return df


# ------------------------------------------------------ feature engineering
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    inc = df["annual_income_inr"].replace(0, np.nan)
    spend = df["monthly_spend_inr"].replace(0, np.nan)
    df["spend_to_income"] = (df["monthly_spend_inr"] * 12) / inc
    df["balance_to_income"] = df["average_balance_inr"] / inc
    df["balance_to_spend_months"] = df["average_balance_inr"] / spend
    df["problem_events_6m"] = df["failed_payments_6m"] + df["support_tickets_6m"]
    df["tenure_years"] = df["account_tenure_months"] / 12.0
    df["engagement_flags"] = df["has_savings_goal"] + df["auto_save_enabled"]
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Raw customer rows -> cleaned + engineered feature frame (NaNs kept for the imputer)."""
    df = clean_invalid(df)
    df = engineer_features(df)
    return df[NUM_COLS + BIN_COLS + CAT_COLS]


class IQRWinsorizer(BaseEstimator, TransformerMixin):
    """Cap values at Q1 - k*IQR and Q3 + k*IQR (bounds learned on training data only)."""

    def __init__(self, k: float = 1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.k * iqr
        self.upper_ = q3 + self.k * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


CAP_COLS = ["annual_income_inr", "monthly_spend_inr", "average_balance_inr", "monthly_transactions",
            "days_since_last_login", "spend_to_income", "balance_to_income", "balance_to_spend_months"]
KEEP_COLS = [c for c in NUM_COLS if c not in CAP_COLS]  # age, tenure, count features: not capped


def build_preprocessor() -> Pipeline:
    ct = ColumnTransformer(
        [
            ("num_cap", Pipeline([("iqr_cap", IQRWinsorizer(1.5)),
                                  ("impute", SimpleImputer(strategy="median")),
                                  ("scale", StandardScaler())]), CAP_COLS),
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), KEEP_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("bin", "passthrough", BIN_COLS),
        ]
    )
    return Pipeline([("prepare", FunctionTransformer(prepare, validate=False)), ("columns", ct)])


def risk_band(p, high_thr, med_thr):
    p = np.asarray(p)
    return np.where(p >= high_thr, "High", np.where(p >= med_thr, "Medium", "Low"))
