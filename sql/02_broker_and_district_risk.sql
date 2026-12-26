-- =============================================================================
-- 02_broker_and_district_risk.sql
-- Top-15 Broker Risk Ranking & Age-Adjusted Broker/District Risk Benchmarking
-- Dialect: Standard SQL / SQLite
-- =============================================================================

-- 1. Top 15 Brokers by Volume Ranked by Long-Claim Risk vs. Portfolio Benchmark
WITH portfolio_benchmark AS (
    SELECT AVG(CASE WHEN Duration >= 10 THEN 100.0 ELSE 0.0 END) AS portfolio_long_pct
    FROM claims_clean
),
top_15_brokers AS (
    SELECT
        Broker_ID,
        COUNT(*)                                                        AS total_claims,
        ROUND(AVG(CASE WHEN Duration >= 10 THEN 100.0 ELSE 0.0 END), 1) AS long_claim_pct,
        ROUND(AVG(Duration), 2)                                         AS avg_duration_years,
        ROUND(SUM(Estimated_Total_Payout) / 1000000.0, 2)               AS est_payout_eur_m
    FROM claims_clean
    WHERE Broker_ID <> 'Direct / Unassigned'
    GROUP BY Broker_ID
    ORDER BY total_claims DESC
    LIMIT 15
)
SELECT
    RANK() OVER (ORDER BY b.long_claim_pct DESC)                        AS risk_rank,
    b.Broker_ID,
    b.total_claims,
    b.long_claim_pct,
    ROUND(b.long_claim_pct - p.portfolio_long_pct, 1)                   AS diff_vs_portfolio_pp,
    b.avg_duration_years,
    b.est_payout_eur_m
FROM top_15_brokers AS b
CROSS JOIN portfolio_benchmark AS p
ORDER BY risk_rank;

-- 2. Age-Adjusted Broker Risk (Top 15 Brokers x Age Group, cells with >= 10 claims)
WITH top_15_ids AS (
    SELECT Broker_ID
    FROM claims_clean
    WHERE Broker_ID <> 'Direct / Unassigned'
    GROUP BY Broker_ID
    ORDER BY COUNT(*) DESC
    LIMIT 15
)
SELECT
    c.Broker_ID,
    c.Age_group,
    COUNT(*)                                                            AS claim_count,
    ROUND(AVG(CASE WHEN c.Duration >= 10 THEN 100.0 ELSE 0.0 END), 1)   AS long_claim_pct
FROM claims_clean AS c
INNER JOIN top_15_ids AS t
    ON c.Broker_ID = t.Broker_ID
GROUP BY c.Broker_ID, c.Age_group
HAVING COUNT(*) >= 10
ORDER BY c.Age_group, long_claim_pct DESC;

-- 3. District Risk Summary Ranked by Long-Claim Rate
SELECT
    RANK() OVER (ORDER BY AVG(CASE WHEN Duration >= 10 THEN 1.0 ELSE 0.0 END) DESC) AS risk_rank,
    District,
    COUNT(*)                                                                        AS total_claims,
    ROUND(AVG(CASE WHEN Duration >= 10 THEN 100.0 ELSE 0.0 END), 1)                 AS long_claim_pct,
    ROUND(AVG(Duration), 2)                                                         AS avg_duration_years,
    ROUND(SUM(Estimated_Total_Payout) / 1000000.0, 2)                               AS est_payout_eur_m
FROM claims_clean
GROUP BY District
ORDER BY risk_rank;
