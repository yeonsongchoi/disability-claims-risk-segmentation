-- =============================================================================
-- 03_customer_feature_mart.sql
-- Build Contract-Level Customer Feature Mart (4,760 Unique Contracts)
-- Feeds directly into Python K-Means & Ward Hierarchical Segmentation
-- Dialect: Standard SQL / SQLite
-- =============================================================================

WITH contract_metrics AS (
    SELECT
        Contract_number,
        COUNT(*)                                                    AS Claims_Count,
        AVG(Duration)                                               AS Avg_Duration,
        MAX(Duration)                                               AS Max_Duration,
        AVG(Annuity)                                                AS Avg_Annuity,
        SUM(Annuity)                                                AS Total_Annuity,
        AVG(Cumulative_Disability)                                  AS Avg_Cumulative_Disability,
        AVG(Cumulative_Disability / NULLIF(Duration, 0))            AS Avg_Disability_Intensity,
        SUM(Estimated_Total_Payout)                                 AS Total_Estimated_Payout,
        AVG(CASE WHEN Duration >= 10 THEN 1.0 ELSE 0.0 END)         AS Long_Claim_Share,
        MAX(CASE WHEN Duration >= 10 THEN 1 ELSE 0 END)             AS Any_Long_Claim,
        AVG(Age_at_claim)                                           AS Avg_Age_At_Claim,
        MIN(Claim_year)                                             AS First_Claim_Year,
        MIN(Sex)                                                    AS Sex
    FROM claims_clean
    GROUP BY Contract_number
),
-- Resolve modal (most frequent) District per contract using ROW_NUMBER()
modal_district AS (
    SELECT
        Contract_number,
        District,
        ROW_NUMBER() OVER (
            PARTITION BY Contract_number
            ORDER BY COUNT(*) DESC, District ASC
        ) AS rn
    FROM claims_clean
    GROUP BY Contract_number, District
),
-- Resolve modal (most frequent) Broker_ID and Channel per contract
modal_broker AS (
    SELECT
        Contract_number,
        Broker_ID,
        Channel,
        ROW_NUMBER() OVER (
            PARTITION BY Contract_number
            ORDER BY COUNT(*) DESC, Broker_ID ASC
        ) AS rn
    FROM claims_clean
    GROUP BY Contract_number, Broker_ID, Channel
)
SELECT
    m.Contract_number,
    m.Claims_Count,
    ROUND(m.Avg_Duration, 4)                                        AS Avg_Duration,
    m.Max_Duration,
    ROUND(m.Avg_Annuity, 4)                                         AS Avg_Annuity,
    ROUND(m.Total_Annuity, 4)                                       AS Total_Annuity,
    ROUND(m.Avg_Cumulative_Disability, 4)                           AS Avg_Cumulative_Disability,
    ROUND(m.Avg_Disability_Intensity, 4)                            AS Avg_Disability_Intensity,
    ROUND(m.Total_Estimated_Payout, 4)                              AS Total_Estimated_Payout,
    ROUND(m.Long_Claim_Share, 4)                                    AS Long_Claim_Share,
    m.Any_Long_Claim,
    ROUND(m.Avg_Age_At_Claim, 4)                                    AS Avg_Age_At_Claim,
    m.First_Claim_Year,
    m.Sex,
    CASE WHEN m.Sex = 1 THEN 'Male' ELSE 'Female' END               AS Sex_label,
    d.District,
    b.Broker_ID,
    b.Channel
FROM contract_metrics AS m
LEFT JOIN modal_district AS d
    ON m.Contract_number = d.Contract_number AND d.rn = 1
LEFT JOIN modal_broker AS b
    ON m.Contract_number = b.Contract_number AND b.rn = 1
ORDER BY m.Contract_number;
