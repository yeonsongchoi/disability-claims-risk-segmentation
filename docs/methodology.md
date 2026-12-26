# Methodology, Analytical QA & Modeling Roadmap

## 1. Analytical Scope & Problem Formulation

This analysis evaluates **5,370 disability insurance claims** across **4,760 unique contracts** (1984–2017) in a Belgian disability insurance portfolio to answer two core business questions:
1. **Risk Concentration:** Which demographic cohorts, districts, distribution channels, and brokers drive long-duration disability claims (`Duration >= 10` years)?
2. **Customer Segmentation:** How can policyholders be grouped into operationally actionable risk profiles for case management, broker oversight, and reserve planning?

---

## 2. Data Preparation & Feature Engineering

All transformations are implemented in [`src/data_prep.py`](../src/data_prep.py):
- **Demographic & Timing Features:** `Age_at_claim = Claim_year - Birth_year`, grouped into standard actuarial brackets (`Under 30`, `30-39`, `40-49`, `50-59`, `60+`).
- **Annual Disability Severity:** Columns `Pct_dis1`–`Pct_dis21` capture annual disability percentages over up to 21 years (matching `Duration` in years). We compute:
  - `Cumulative_Disability = sum(Pct_dis1 .. Pct_dis21)` (disability-equivalent years)
  - `Avg_Disability_Intensity = Cumulative_Disability / Duration` (average annual severity independent of length)
- **Financial Exposure Proxy:** `Estimated_Total_Payout = Annuity × Cumulative_Disability` (€) translates claim length and severity into approximate cumulative liability.
- **Channel Preservation:** The 432 claims (8.0%) without a broker ID are retained explicitly as `Direct / Unassigned` rather than silently dropped. Notably, these claims have a much lower long-claim rate (**4.2%** vs. **27.8%** for brokered claims) and substantially higher average annual annuities (**€14,177** vs. **€3,982**).
- **Contract-Level Aggregation & SQL Feature Mart:** Claims are aggregated by `Contract_number` (`4,760` unique customers) using mean/sum aggregations for numeric metrics and modal values for categorical attributes (`District`, `Broker_ID`, `Channel`). The full KPI layer, age-adjusted broker/district risk benchmarking, and customer feature mart are also implemented as standalone SQL scripts in [`sql/`](../sql/) and verified with 100% numeric parity via [`src/sql_pipeline.py`](../src/sql_pipeline.py) (SQLite).

---

## 3. Unsupervised Customer Segmentation

Implemented in [`src/clustering.py`](../src/clustering.py) with a fixed random seed (`random_state=42`):

### Preprocessing
- **Clustering Features (5):** `Claims_Count`, `Avg_Duration`, `Avg_Annuity`, `Total_Annuity`, and `Avg_Cumulative_Disability`.
- **Skewness & Scaling:** `Avg_Annuity` and `Total_Annuity` are right-skewed positive monetary values; both receive a `log1p` transformation prior to z-score standardization (`StandardScaler`) across all five features.

### Model Selection & Validation (`k = 4`)
We evaluate `k = 1..8` using standard total within-cluster sum of squares (WCSS Inertia), **Silhouette Score** (higher is better), and **Davies-Bouldin Index** (lower is better):

| `k` | Total WCSS (Inertia) | Silhouette Score | Davies-Bouldin Index |
|---:|---:|---:|---:|
| 1 | 23,800.0 | — | — |
| 2 | 15,089.8 | 0.372 | 1.045 |
| 3 | 10,091.1 | 0.404 | 0.941 |
| **4** | **7,146.2** | **0.442 (Best)** | **0.808 (Best)** |
| 5 | 6,060.8 | 0.439 | 0.861 |
| 6 | 5,169.6 | 0.423 | 0.831 |
| 7 | 4,400.5 | 0.440 | 0.860 |
| 8 | 3,756.4 | 0.419 | 0.824 |

`k = 4` achieves the **highest Silhouette Score (0.442)** and **lowest Davies-Bouldin Index (0.808)** while aligning cleanly with the Elbow bend.

### Method Cross-Check: K-Means vs. Ward Hierarchical Clustering
Both K-Means (`n_init=20`) and agglomerative Ward hierarchical clustering produce the same four interpretable business segments with **87.7% exact customer-level agreement** (`4,173 / 4,760` contracts):
- **Primary difference:** `485` borderline medium-to-long duration customers are grouped into *Long-Term Claimants* by K-Means (making that segment 99.9% long-claim with `1.2%` long claims in *Short-Term Low-Cost*), whereas Ward absorbs them into *Short-Term Low-Cost* (raising its long-claim share to `21.6%`). Because K-Means produces cleaner operational separation for long-term case management, **K-Means (`k = 4`)** is recommended as the primary segmentation model.

---

## 4. Analytical QA, Pitfalls & Limitations

1. **Right-Censoring Bias (`Claim_year` ends in 2017):**
   - Claims filed after **2007** have fewer than 10 years of observation window before 2017 and are right-censored for the `Duration >= 10` definition.
   - Across the mature cohort (`1984–2007`, `n = 3,177`), the long-claim rate is **42.7%**, compared to **1.7%** for post-2007 claims (`n = 2,193`, where only 2008 claims with duration 10 qualify) and **25.9%** overall.
   - **Mitigation:** The Streamlit dashboard includes a **Mature Cohort (`<= 2007`)** filter so stakeholders can verify that age, sex, and broker risk hierarchies hold on uncensored cohorts.
2. **Feature Collinearity:**
   - `Avg_Duration` and `Avg_Cumulative_Disability` have a Pearson correlation of `r = 0.992` because annual disability rates are typically near 100% during active claim years and 0 thereafter.
   - This effectively double-weights claim longevity in Euclidean distance, which is desirable for separating long-duration risk, and is complemented in profiling by `Avg_Disability_Intensity` (`Cumulative_Disability / Duration`).
3. **Observational Data (Correlation vs. Causation):**
   - High broker long-claim rates even within identical age groups point to differences in client mix, occupation profile, or underwriting screening, not necessarily broker misconduct. Missing occupation, medical diagnosis, and socioeconomic variables should be incorporated before taking commercial action.

---

## 5. Predictive Modeling Roadmap (Next Steps)

To move from descriptive risk segmentation to proactive underwriting and claims triage:
1. **Long-Claim Early Warning Classifier (Random Forest / Gradient Boosting):** Predict `P(Duration >= 10)` at claim intake using age, sex, district, broker, annuity, and Year-1 disability severity (`Pct_dis1`) to trigger early return-to-work (RTW) case management.
2. **Survival Analysis (Cox Proportional Hazards / Random Survival Forest):** Model time-to-recovery directly while handling post-2007 right-censored claims without discarding recent cohorts.
3. **Expected Payout Modeling (Gamma / Tweedie GLM or Gradient Boosted Regression):** Forecast `Estimated_Total_Payout` to refine actuarial reserves and risk-adjusted pricing across customer segments and broker tiers.
