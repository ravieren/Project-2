# FinTech Savings Account Dormancy & Churn Prediction

Predicts which savings-account customers are likely to churn within 90 days, explains why, and exposes the model through a Streamlit app.

## Project structure
| File | Purpose |
|---|---|
| `churn_utils.py` | Shared cleaning, feature engineering, IQR capping and preprocessing pipeline (used in training **and** the app) |
| `01_clean_eda.py` | Data cleaning + EDA -> `data/processed/cleaned_customers.csv`, `outputs/eda/*.png`, `outputs/data_quality_report.txt` |
| `02_model.py` | Split, 3 models, evaluation, threshold tuning, risk report -> `models/churn_model.joblib`, `outputs/model/*`, `outputs/customer_risk_report.csv` |
| `app.py` | Streamlit app (single prediction, batch scoring, dashboard, model performance) |

## How to run (Windows)
```
pip install -r requirements.txt
python 01_clean_eda.py
python 02_model.py
streamlit run app.py
```
Put `fintech_savings_dormancy.csv` in `data/raw/` first. Everything is seeded (`random_state=42`).

## 1. Data cleaning (what was found and done)
* 100,000 rows, no duplicate rows or customer_ids.
* **Missing values**: employment_type 2,540; annual_income 4,555; app_plan 1,209; monthly_spend 3,503; average_balance 4,045; failed_payments 2,063; days_since_last_login 2,386. Numeric -> median, categorical -> `Unknown`.
* **Invalid values**: 150 ages outside 18-90 (0, 110, 125) and 9 `days_since_last_login` > 365 (999 sentinel) -> set to missing, then imputed. 91 customers with 0 transactions were kept (valid inactive customers).
* **Outliers (IQR, 1.5x)**: income 4.65%, balance 6.29%, spend 2.92%, login days 2.92% etc. Skewed money/activity columns were **capped** (not dropped); failed-payment and ticket counts were deliberately not capped because the rare high counts are the churn signal.
* In the modeling pipeline all of this is fitted on training data only (no leakage).

## 2. Key EDA findings
* Churn rate is **5.0%** (1 : 19 imbalance) -> class weights and PR-AUC are used alongside accuracy.
* Churned customers vs. non-churned: failed payments **0.87 vs 0.35**, support tickets **0.88 vs 0.53**, tenure **27 vs 37 months**, auto-save enabled **27% vs 36%**, days since login **12.4 vs 10.7**.
* Age, income and balance are almost unrelated to churn; behaviour and service-friction signals matter far more than demographics.

## 3. Modeling
Pipeline: clean -> engineered features (spend/income, balance/income, balance/spend months, failed+tickets, tenure years, engagement flags) -> IQR cap -> median impute -> StandardScaler / One-Hot -> model.
Split: 80:20 stratified; 25% of the training part is held out as **validation** (model + threshold selection), the test set is used once.

| Model | Test ROC-AUC | Test PR-AUC |
|---|---|---|
| **Logistic Regression** | **0.739** | **0.191** |
| Random Forest | 0.732 | 0.183 |
| Extra Trees | 0.729 | 0.182 |

The best model is chosen on **validation** PR-AUC -> Logistic Regression (simple, fast, interpretable, and the tree models gave no gain).

## 4. Threshold optimisation & final test performance
Threshold chosen on the validation set: maximise **F2** (recall weighted 2x, because a missed churner costs more than a wasted offer) subject to precision >= 2x the base rate -> **0.56**.

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| 0.783 | 0.124 | 0.554 | 0.203 | 0.739 | 0.191 |

Confusion matrix (test, 20,000 customers): TN 15,096 · FP 3,904 · FN 446 · TP 554. The model flags 22% of customers and catches 55% of churners (2.5x better than random targeting).

**Risk tiers on the held-out test set**

| Tier | Customers | Actual churn rate | Share of all churners |
|---|---|---|---|
| High (score >= 0.56) | 4,458 | 12.4% | 55.4% |
| Medium (0.40-0.56) | 5,414 | 4.5% | 24.3% |
| Low (< 0.40) | 10,128 | 2.0% | 20.3% |

## 5. Churn drivers (permutation importance)
1. failed_payments_6m, 2. account_tenure_months, 3. support_tickets_6m, 4. days_since_last_login, 5. auto_save_enabled, 6. risk_segment.

## 6. Business recommendations
* **High risk**: immediate outreach (call / in-app nudge) with a retention offer; resolve failed payments and open tickets first.
* **Failed payments**: add automatic payment retry, clearer failure messages and a "fix your payment" prompt. This is the strongest driver.
* **New customers (< 12 months)**: onboarding journey in the first 90 days (set a goal, enable auto-save, first deposit bonus).
* **Support friction**: escalate customers with 2+ tickets in 6 months to a priority queue.
* **Medium risk**: nudge to set a savings goal and turn on auto-save (both associated with lower churn); re-engage anyone with 3+ weeks since last login.
* **Low risk**: standard lifecycle messaging; cross-sell Plus / Premium.

## 7. Honest limitations
* Signal in this dataset is moderate (ROC-AUC ~0.74): precision at the chosen threshold is ~12%, so the model is a prioritisation tool, not a certain predictor. Recall can be traded against campaign cost with `outputs/model/threshold_analysis.csv`.
* Scores come from a class-weighted model, so they rank customers well but are not literal probabilities (the true base rate is 5%).
* The "customer_risk_report.csv" contains a `data_split` column; only `test` rows are unbiased predictions.
