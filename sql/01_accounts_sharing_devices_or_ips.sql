WITH account_artifacts AS (
    SELECT account_id, country, ip_hash, device_hash, 'registration' AS artifact_source
    FROM accounts

    UNION ALL

    SELECT account_id, country, ip_hash, device_hash, 'login' AS artifact_source
    FROM login_activity
),
device_pairs AS (
    SELECT
        a.account_id AS account_id_a,
        b.account_id AS account_id_b,
        a.device_hash AS shared_device_hash,
        COUNT(*) AS shared_device_observations
    FROM account_artifacts AS a
    INNER JOIN account_artifacts AS b
        ON a.device_hash = b.device_hash
        AND a.account_id < b.account_id
        AND a.device_hash IS NOT NULL
    GROUP BY 1, 2, 3
),
ip_pairs AS (
    SELECT
        a.account_id AS account_id_a,
        b.account_id AS account_id_b,
        a.ip_hash AS shared_ip_hash,
        COUNT(*) AS shared_ip_observations
    FROM account_artifacts AS a
    INNER JOIN account_artifacts AS b
        ON a.ip_hash = b.ip_hash
        AND a.account_id < b.account_id
        AND a.ip_hash IS NOT NULL
    GROUP BY 1, 2, 3
),
combined_pairs AS (
    SELECT
        COALESCE(d.account_id_a, i.account_id_a) AS account_id_a,
        COALESCE(d.account_id_b, i.account_id_b) AS account_id_b,
        d.shared_device_hash,
        i.shared_ip_hash,
        COALESCE(d.shared_device_observations, 0) AS shared_device_observations,
        COALESCE(i.shared_ip_observations, 0) AS shared_ip_observations
    FROM device_pairs AS d
    FULL OUTER JOIN ip_pairs AS i
        ON d.account_id_a = i.account_id_a
        AND d.account_id_b = i.account_id_b
),
annotated AS (
    SELECT
        cp.*,
        a.country AS country_a,
        b.country AS country_b,
        a.acquisition_channel AS acquisition_channel_a,
        b.acquisition_channel AS acquisition_channel_b,
        CASE WHEN a.country <> b.country THEN 1 ELSE 0 END AS cross_country_flag
    FROM combined_pairs AS cp
    INNER JOIN accounts AS a
        ON cp.account_id_a = a.account_id
    INNER JOIN accounts AS b
        ON cp.account_id_b = b.account_id
)
SELECT *
FROM annotated
WHERE shared_device_hash IS NOT NULL
   OR shared_ip_hash IS NOT NULL
ORDER BY shared_device_observations DESC, shared_ip_observations DESC, cross_country_flag DESC;

