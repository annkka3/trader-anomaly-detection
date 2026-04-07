WITH funded_accounts AS (
    SELECT
        c.account_id,
        MIN(c.funded_at) AS first_funded_at,
        COUNT(*) AS funded_challenge_count,
        MAX(c.account_size) AS largest_account_size
    FROM challenges AS c
    WHERE c.funded_at IS NOT NULL
    GROUP BY 1
),
payout_rollup AS (
    SELECT
        p.account_id,
        COUNT(*) AS payout_requests,
        SUM(CASE WHEN p.payout_status = 'approved' THEN p.payout_amount_usd ELSE 0 END) AS approved_payout_usd,
        SUM(CASE WHEN p.payout_status IN ('approved', 'under_review') THEN p.payout_amount_usd ELSE 0 END) AS payout_exposure_usd,
        MIN(DATE_DIFF('day', f.first_funded_at, p.payout_requested_at)) AS days_to_first_payout,
        MAX(CASE WHEN p.payout_status = 'under_review' THEN 1 ELSE 0 END) AS under_review_flag
    FROM payouts AS p
    INNER JOIN funded_accounts AS f
        ON p.account_id = f.account_id
    GROUP BY 1
),
joined AS (
    SELECT
        a.account_id,
        a.country,
        a.acquisition_channel,
        f.funded_challenge_count,
        f.largest_account_size,
        pr.payout_requests,
        pr.approved_payout_usd,
        pr.payout_exposure_usd,
        pr.days_to_first_payout,
        pr.under_review_flag,
        CASE
            WHEN pr.days_to_first_payout <= 7 THEN 1
            ELSE 0
        END AS fast_payout_flag
    FROM payout_rollup AS pr
    INNER JOIN funded_accounts AS f
        ON pr.account_id = f.account_id
    INNER JOIN accounts AS a
        ON pr.account_id = a.account_id
)
SELECT
    *,
    ROUND(payout_exposure_usd / NULLIF(largest_account_size, 0), 4) AS payout_exposure_to_size_ratio
FROM joined
ORDER BY fast_payout_flag DESC, payout_exposure_usd DESC, days_to_first_payout ASC;

