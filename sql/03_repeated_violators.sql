WITH violation_rollup AS (
    SELECT
        account_id,
        COUNT(*) AS violation_count,
        COUNT(DISTINCT violation_type) AS distinct_violation_types,
        MIN(violation_time) AS first_violation_time,
        MAX(violation_time) AS last_violation_time
    FROM violations
    GROUP BY 1
),
challenge_rollup AS (
    SELECT
        account_id,
        COUNT(*) AS challenge_count,
        COUNT(CASE WHEN status IN ('failed_phase_1', 'failed_phase_2', 'funded_breached') THEN 1 END) AS failed_or_breached_challenges,
        MIN(purchase_date) AS first_purchase_date,
        MAX(purchase_date) AS last_purchase_date
    FROM challenges
    GROUP BY 1
),
post_violation_purchases AS (
    SELECT
        v.account_id,
        COUNT(c.challenge_id) AS purchases_after_first_violation
    FROM violation_rollup AS v
    INNER JOIN challenges AS c
        ON v.account_id = c.account_id
        AND c.purchase_date > v.first_violation_time
    GROUP BY 1
)
SELECT
    a.account_id,
    a.country,
    a.acquisition_channel,
    vr.violation_count,
    vr.distinct_violation_types,
    cr.challenge_count,
    cr.failed_or_breached_challenges,
    COALESCE(pvp.purchases_after_first_violation, 0) AS purchases_after_first_violation,
    vr.first_violation_time,
    vr.last_violation_time
FROM violation_rollup AS vr
INNER JOIN challenge_rollup AS cr
    ON vr.account_id = cr.account_id
INNER JOIN accounts AS a
    ON vr.account_id = a.account_id
LEFT JOIN post_violation_purchases AS pvp
    ON vr.account_id = pvp.account_id
WHERE vr.violation_count >= 2
ORDER BY purchases_after_first_violation DESC, violation_count DESC, failed_or_breached_challenges DESC;

