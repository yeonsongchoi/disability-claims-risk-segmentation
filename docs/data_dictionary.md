# Data Dictionary

This document describes the schemas of the two processed datasets in [`data/processed/`](../data/processed/):
1. `claims_clean.csv` — Claim-level disability records (**5,370 rows**, 1984–2017).
2. `customers_segmented.csv` — Contract/customer-level aggregated records (**4,760 rows**) with K-Means and Ward Hierarchical segment labels.

---

## 1. Claim-Level Dataset (`claims_clean.csv`)

### Source Columns

| Column | Type | Unit / Values | Description |
|---|---|---|---|
| `Contract_number` | Integer | ID | Anonymized insurance contract identifier (one customer may have multiple claims over time). |
| `Sex` | Integer | `1` = Male, `2` = Female | Policyholder sex code. |
| `Birth_year` | Integer | Year (1937–1994) | Policyholder birth year. |
| `Birth_month` | Integer | Month (`1`–`12`) | Policyholder birth month. |
| `End_age` | Integer | Years (50–70) | Contractual policy maturity / retirement age at which disability coverage terminates. |
| `Claim_year` | Integer | Year (1984–2017) | Calendar year in which the disability claim started. |
| `Claim_month` | Integer | Month (`1`–`12`) | Calendar month in which the disability claim started. |
| `Pct_dis1` – `Pct_dis21` | Float | `0.0` to `1.0` | Annual disability severity percentage in Years 1 through 21 of the claim (`1.0` = 100% disabled; `0.0` = recovered or inactive). |
| `Duration` | Integer | Years (`1`–`21`) | Total observed duration of the disability claim in years. |
| `Postalcode` | String | 4-digit code | Belgian postal code of the policyholder. |
| `District` | String | 10 Belgian provinces/regions | Geographic district (e.g., Antwerpen, Brussels, Hainaut, Liege, Limburg, Luxembourg, Namur, Oost-Vlaanderen, Vlaams Brabant, West-Vlaanderen). |
| `Broker` | Float (nullable) | ID or `NaN` | Raw anonymized broker identifier (`432` claims have no broker recorded). |
| `Annuity` | Float | EUR (€ / year) | Annualized disability annuity benefit amount for the contract. |

### Engineered Columns

| Column | Type | Definition / Formula | Analytical Purpose |
|---|---|---|---|
| `Age_at_claim` | Integer | `Claim_year - Birth_year` | Policyholder age when disability began. |
| `Age_group` | Category | `Under 30`, `30-39`, `40-49`, `50-59`, `60+` | Standardized age brackets for demographic and age-adjusted risk comparisons. |
| `Sex_label` | String | `Male` / `Female` | Human-readable sex label for charts and tables. |
| `Years_to_end_age` | Integer | `max(0, End_age - Age_at_claim)` | Maximum remaining contractual years until policy maturity. |
| `Long_claim` | Boolean | `Duration >= 10` | Primary binary risk indicator for extended disability claims. |
| `Cumulative_Disability` | Float | `sum(Pct_dis1 .. Pct_dis21)` | Total disability-equivalent years accrued across the claim lifecycle. |
| `Avg_Disability_Intensity` | Float | `Cumulative_Disability / Duration` | Average annual disability severity independent of claim length (`0.0`–`1.0`). |
| `Estimated_Total_Payout` | Float | `Annuity × Cumulative_Disability` | Proxy for total cumulative financial payout exposure (€) over the claim's observed life. |
| `Channel` | String | `Broker` vs. `Direct / Unassigned` | Explicitly distinguishes broker-intermediated claims from missing-broker records. |
| `Broker_ID` | String | Integer string ID or `Direct / Unassigned` | Clean categorical broker identifier without float `.0` suffixes or dropped nulls. |
| `Is_Mature_Cohort` | Boolean | `Claim_year <= 2007` | Flags claims with at least 10 years of observation window before 2017 (used for right-censoring sensitivity checks). |

---

## 2. Customer-Level Dataset (`customers_segmented.csv`)

Aggregated by `Contract_number` (`4,760` unique contracts).

| Column | Type | Definition |
|---|---|---|
| `Contract_number` | Integer | Unique anonymized contract identifier. |
| `Claims_Count` | Integer | Total number of disability claims filed under the contract. |
| `Avg_Duration` | Float | Mean claim duration (years) across the contract's claims. |
| `Max_Duration` | Integer | Longest single claim duration (years) for the contract. |
| `Avg_Annuity` | Float | Mean annual annuity (€) across the contract's claims. |
| `Total_Annuity` | Float | Sum of annual annuities (€) across the contract's claims. |
| `Avg_Cumulative_Disability` | Float | Mean cumulative disability-equivalent years per claim. |
| `Avg_Disability_Intensity` | Float | Mean annual disability severity (`0.0`–`1.0`). |
| `Total_Estimated_Payout` | Float | Sum of `Estimated_Total_Payout` (€) across all claims for the contract. |
| `Long_Claim_Share` | Float | Proportion of the contract's claims lasting ≥ 10 years (`0.0`–`1.0`). |
| `Any_Long_Claim` | Boolean | Whether the contract experienced at least one long-duration claim. |
| `Avg_Age_At_Claim` | Float | Mean policyholder age at claim onset. |
| `First_Claim_Year` | Integer | Earliest `Claim_year` observed for the contract. |
| `Sex`, `Sex_label` | Int / String | Policyholder sex. |
| `District` | String | Most frequent (modal) district for the contract. |
| `Broker_ID`, `Channel` | String | Most frequent (modal) broker ID and channel for the contract. |
| `KMeans_Cluster_ID`, `KMeans_Segment` | Int / String | Cluster ID (`1`–`4`) and business label from K-Means (`k=4`, `random_state=42`). |
| `Hierarchical_Cluster_ID`, `Hierarchical_Segment` | Int / String | Cluster ID (`1`–`4`) and business label from Ward Hierarchical Clustering (`k=4`). |
