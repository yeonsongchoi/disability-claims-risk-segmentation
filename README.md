# Belgian Disability Insurance Portfolio — Claims Risk & Customer Segmentation

Long-duration disability claims (10+ years) create disproportionate multi-year liability for insurers, while high-annuity and repeat claimants require distinct reserving and case management strategies. This project analyzes **5,370 disability insurance claims** across **4,760 unique contracts** (1984–2017, **€92.2M** in estimated cumulative payouts) to uncover demographic, regional, and broker-level risk patterns and segment policyholders into four actionable risk profiles.

---

## Interactive Dashboard & Visual Preview

- **Live Dashboard:** [Launch Interactive Streamlit Dashboard](https://disability-claims-risk-segmentation.streamlit.app/) *(also runnable locally via `streamlit run app/dashboard.py`)*

| Portfolio Risk Drivers | Customer Segmentation & Financial Exposure |
| :---: | :---: |
| ![Duration Distribution](assets/01_duration_distribution.png) | ![Customer Segments Overview](assets/06_customer_segments_overview.png) |
| ![Age and Sex Risk](assets/02_long_claims_by_age_sex.png) | ![Broker and District Risk](assets/03_long_claims_by_district_and_broker.png) |

<details>
<summary>View Age-Adjusted Risk Heatmaps & Cluster Validation Diagnostics</summary>

![Age-Adjusted Heatmaps](assets/04_age_adjusted_risk_heatmaps.png)

![Cluster Validation and Dendrogram](assets/05_cluster_validation_and_dendrogram.png)

</details>

---

## Key Business Insights & Recommendations

1. **Two Segments Drive 76.3% of Total Financial Exposure:**
   - **High-Annuity Short-Term** (**25.0%** of customers, avg annuity **€12,702/yr**, avg duration **3.0 yrs**) accounts for **41.4% (€38.1M)** of estimated total payouts.
   - **Long-Term Claimants** (**26.0%** of customers, **99.9%** long-claim rate, avg duration **15.8 yrs**, **97%** average disability intensity) accounts for **35.0% (€32.2M)** of estimated payouts.
   - By contrast, **Short-Term Low-Cost** is the largest group by headcount (**38.9%** of customers) but represents only **7.0% (€6.5M)** of total payout exposure.
   - **Recommendation:** Concentrate early return-to-work (RTW) case management on the *Long-Term* risk profile within the first 12 months, and maintain dedicated near-term liquidity/reserve monitoring for *High-Annuity* contracts.

2. **Broker Risk Varies 5× — Even After Controlling for Age:**
   - Among the top 15 brokers by volume, long-claim rates range from **8.8%** (`Broker 5614684`) to **47.7%** (`Broker 70075182`), with five brokers exceeding **35%**.
   - Even within identical age brackets (e.g., ages 40–49), broker long-claim rates span roughly **5% to 67%**, indicating meaningful differences in client screening or occupation mix.
   - **Recommendation:** Audit underwriting and screening practices at elevated-risk brokers (`70075182`, `147279`, `97336389`) and benchmark against low-risk partners (`5614684`).

3. **Age and Sex Are the Strongest Demographic Drivers:**
   - Long-claim rates peak among younger claimants (**48.2%** for men and **31.2%** for women under 30) and drop sharply after age 50 (approaching **0%** at 60+ due to contractual retirement caps). Men exhibit higher long-claim rates than women across every age group.
   - **Recommendation:** Incorporate age-and-sex risk tiers into intake triage so younger male claimants receive proactive medical and vocational rehabilitation early.

4. **Repeat Claimants Require Separate Triage (10.1% of Customers, 16.7% of Payouts):**
   - **483 contracts** average **2.24 claims per customer** with mid-range annuities (**€6,114/yr**) and short durations (**2.9 yrs**).
   - **Recommendation:** Establish a dedicated claims-history review workflow to distinguish chronic recurring medical conditions from potential policy misuse.

5. **Direct / Unassigned Channel Exhibits Distinctly Lower Duration Risk:**
   - Explicitly retaining the **432 claims** without a recorded broker reveals a **4.2%** long-claim rate (avg **2.5 yrs**) vs. **27.8%** for brokered claims, paired with higher average annuities (**€14,177** vs. **€3,982**).

---

## Methodology & Evaluation

- **SQL Analytics & Feature Mart (`sql/`, `src/sql_pipeline.py`):** Built three standalone, dialect-portable SQL scripts (CTEs, `CASE WHEN`, `HAVING`, and window functions `RANK()` / `ROW_NUMBER()`) covering executive KPIs, right-censoring cohort checks, age-adjusted broker/district benchmarking, and the 4,760-row contract-level customer feature mart—validated with 100% numeric parity against Python via SQLite.
- **Data Preparation (`src/data_prep.py`):** Cleaned 5,370 claim records, engineered age-at-claim, annual disability intensity (`Cumulative_Disability / Duration`), estimated total payout (`Annuity × Cumulative_Disability`), explicit channel labels, and a **Mature Cohort flag (`Claim_year <= 2007`)** to account for right-censoring in the 1984–2017 observation window (42.7% mature long-claim rate vs. 25.9% overall).
- **Customer Segmentation (`src/clustering.py`):** Aggregated to 4,760 unique contracts, applied `log1p` to skewed annuity features, standardized with `StandardScaler`, and compared **K-Means** vs. **Ward Hierarchical Clustering** (`random_state=42`).
- **Validation:** `k = 4` achieved the optimal **Silhouette Score (0.442)** and lowest **Davies-Bouldin Index (0.808)** across `k = 2..8`, with **87.7% exact agreement** between K-Means and Ward Hierarchical assignments.

### K-Means (`k = 4`) Segment Summary

| Segment | Customers | Customer % | Est. Payout % | Avg Claims | Avg Duration | Avg Annuity | Long-Claim % | Top Broker |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Long-Term Claimants** | 1,236 | 26.0% | 35.0% | 1.00 | 15.78 yrs | €1,597 | 99.9% | `70075182` |
| **High-Annuity Short-Term** | 1,190 | 25.0% | 41.4% | 1.00 | 3.04 yrs | €12,702 | 6.1% | `5614684` |
| **Repeat Claimants** | 483 | 10.1% | 16.7% | 2.24 | 2.90 yrs | €6,114 | 5.6% | `61603288` |
| **Short-Term Low-Cost** | 1,851 | 38.9% | 7.0% | 1.00 | 3.74 yrs | €1,020 | 1.2% | `32704839` |

See [`docs/methodology.md`](docs/methodology.md) for right-censoring sensitivity details, feature correlation diagnostics, and the predictive modeling roadmap, and [`docs/data_dictionary.md`](docs/data_dictionary.md) for full schema documentation.

---

## Tech Stack & Project Structure

- **SQL (Standard SQL / SQLite):** CTEs, window functions (`RANK()`, `ROW_NUMBER()`), `CASE WHEN`, `GROUP BY` / `HAVING`, and feature-mart aggregation
- **Python 3.12:** `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `plotly`, `streamlit`

```text
.
├── README.md
├── requirements.txt
├── app/
│   └── dashboard.py                           # Interactive Streamlit + Plotly dashboard
├── assets/                                    # High-resolution static charts for reporting
├── data/
│   ├── README.md
│   └── processed/
│       ├── claims_clean.csv                   # 5,370 cleaned claim records
│       └── customers_segmented.csv            # 4,760 segmented customer records
├── docs/
│   ├── data_dictionary.md                     # Schema & engineered feature definitions
│   └── methodology.md                         # Clustering validation, QA notes & ML roadmap
├── notebooks/
│   └── 01_claims_analysis_and_segmentation.ipynb
├── sql/
│   ├── 01_portfolio_kpis_and_cohorts.sql      # Portfolio KPIs, mature cohort & channel SQL
│   ├── 02_broker_and_district_risk.sql        # Window-function broker & district risk ranking
│   └── 03_customer_feature_mart.sql           # Contract-level feature mart (4,760 contracts)
└── src/
    ├── __init__.py
    ├── data_prep.py                           # Cleaning, feature engineering & aggregation
    ├── sql_pipeline.py                        # Runs SQL scripts on SQLite & checks parity
    ├── clustering.py                          # K-Means, Ward hierarchical & profiling
    └── visualizations.py                      # Reproducible static chart generator
```

---

## How to Run Locally

```bash
# 1. Clone the repository and create a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Verify SQL analytics pipeline, re-run clustering, and regenerate charts
python -m src.sql_pipeline
python -m src.clustering
python -m src.visualizations

# 4. Launch the interactive Streamlit dashboard
streamlit run app/dashboard.py
```
