-- Channel-level risk summary.
-- Useful for monitoring whether acquisition channels have meaningfully
-- different suspicious-account rates over time.
-- Note: channel is a weak signal in isolation -- suspicious accounts appear
-- across all channels. Use this for budget monitoring, not case-level decisions.

WITH account_base AS (
    SELECT
        a.account_id,
        a.acquisition_channel,
        a.country
    FROM accounts AS a
),
challenge_base AS (
    SELECT
        account_id,
        COUNT(*)                                        AS challenge_count,
        SUM(CASE WHEN status = 'funded' THEN 1 ELSE 0 END) AS funded_count
    FROM challenges
    GROUP BY 1
),
payout_base AS (
    SELECT
        account_id,
        SUM(payout_amount_usd) AS total_payout_usd,
        COUNT(*)               AS payout_count
    FROM payouts
    GROUP BY 1
),
violation_base AS (
    SELECT
        account_id,
        COUNT(*) AS violation_count
    FROM violations
    GROUP BY 1
)
SELECT
    ab.acquisition_channel,
    COUNT(ab.account_id)                                        AS total_accounts,
    SUM(COALESCE(cb.challenge_count, 0))                        AS total_challenges,
    SUM(COALESCE(cb.funded_count, 0))                           AS funded_accounts,
    ROUND(SUM(COALESCE(cb.funded_count, 0)) * 1.0
          / NULLIF(COUNT(ab.account_id), 0), 4)                 AS funded_rate,
    SUM(COALESCE(pb.payout_count, 0))                           AS total_payouts,
    ROUND(SUM(COALESCE(pb.total_payout_usd, 0)), 2)             AS total_payout_exposure_usd,
    SUM(CASE WHEN vb.violation_count > 0 THEN 1 ELSE 0 END)     AS accounts_with_violations,
    ROUND(SUM(CASE WHEN vb.violation_count > 0 THEN 1 ELSE 0 END) * 1.0
          / NULLIF(COUNT(ab.account_id), 0), 4)                 AS violation_rate
FROM account_base AS ab
LEFT JOIN challenge_base  AS cb ON ab.account_id = cb.account_id
LEFT JOIN payout_base     AS pb ON ab.account_id = pb.account_id
LEFT JOIN violation_base  AS vb ON ab.account_id = vb.account_id
GROUP BY 1
ORDER BY violation_rate DESC;
