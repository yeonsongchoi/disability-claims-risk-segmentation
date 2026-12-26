-- =============================================================================
-- 01_portfolio_kpis_and_cohorts.sql
-- Executive Portfolio KPIs, Right-Censoring Cohort Check, and Channel Breakdown
-- Dialect: Standard SQL / SQLite
-- Source Table: claims_clean (5,370 Belgian disability insurance claims)
-- =============================================================================

-- 1. Executive Portfolio KPI Summary
SELECT
    COUNT(*)                                                        AS total_claims,
    COUNT(DISTINCT Contract_number)                                 AS unique_contracts,
    ROUND(AVG(CASE WHEN Duration >= 10 THEN 100.0 ELSE 0.0 END), 2) AS long_claim_rate_pct,
    ROUND(AVG(Duration), 2)                                         AS avg_duration_years,
    ROUND(AVG(Annuity), 2)                                          AS avg_annual_annuity_eur,
    ROUND(SUM(Estimated_Total_Payout) / 1000000.0, 2)               AS total_est_payout_eur_m
FROM claims_clean;

-- 2. Right-Censoring Sensitivity Check (Observation window ends in 2017)
-- Claims initiated after 2007 have < 10 years of observation window.
SELECT
    CASE
        WHEN Claim_year <= 2007 THEN '1984-2007 (Mature Cohort)'
        ELSE '2008-2017 (Right-Censored)'
    END                                                             AS cohort_window,
    COUNT(*)                                                        AS claim_count,
    MAX(Duration)                                                   AS max_observed_duration,
    ROUND(AVG(Duration), 2)                                         AS avg_duration_years,
    ROUND(AVG(CASE WHEN Duration >= 10 THEN 100.0 ELSE 0.0 END), 2) AS long_claim_rate_pct
FROM claims_clean
GROUP BY cohort_window
ORDER BY cohort_window;

-- 3. Distribution Channel Comparison (Broker vs. Direct / Unassigned)
SELECT
    Channel,
    COUNT(*)                                                        AS claim_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 1)              AS share_of_claims_pct,
    ROUND(AVG(CASE WHEN Duration >= 10 THEN 100.0 ELSE 0.0 END), 2) AS long_claim_rate_pct,
    ROUND(AVG(Duration), 2)                                         AS avg_duration_years,
    ROUND(AVG(Annuity), 2)                                          AS avg_annual_annuity_eur
FROM claims_clean
GROUP BY Channel
ORDER BY claim_count DESC;
