WITH artifact_usage AS (
    SELECT account_id, country, timezone, ip_hash, device_hash
    FROM accounts

    UNION ALL

    SELECT account_id, country, NULL AS timezone, ip_hash, device_hash
    FROM login_activity
),
device_groups AS (
    SELECT
        'device' AS artifact_type,
        device_hash AS artifact_key,
        COUNT(DISTINCT account_id) AS accounts_in_group,
        COUNT(DISTINCT country) AS countries_in_group,
        STRING_AGG(DISTINCT account_id, ', ' ORDER BY account_id) AS member_accounts
    FROM artifact_usage
    WHERE device_hash IS NOT NULL
    GROUP BY 1, 2
    HAVING COUNT(DISTINCT account_id) >= 2
),
ip_groups AS (
    SELECT
        'ip' AS artifact_type,
        ip_hash AS artifact_key,
        COUNT(DISTINCT account_id) AS accounts_in_group,
        COUNT(DISTINCT country) AS countries_in_group,
        STRING_AGG(DISTINCT account_id, ', ' ORDER BY account_id) AS member_accounts
    FROM artifact_usage
    WHERE ip_hash IS NOT NULL
    GROUP BY 1, 2
    HAVING COUNT(DISTINCT account_id) >= 3
),
combined AS (
    SELECT * FROM device_groups
    UNION ALL
    SELECT * FROM ip_groups
)
SELECT
    artifact_type,
    artifact_key,
    accounts_in_group,
    countries_in_group,
    member_accounts,
    CASE
        WHEN artifact_type = 'device' AND countries_in_group > 1 THEN 'cross_country_device_cluster'
        WHEN artifact_type = 'ip' AND accounts_in_group >= 5 THEN 'large_shared_ip_cluster'
        ELSE 'shared_artifact_cluster'
    END AS candidate_group_reason
FROM combined
ORDER BY accounts_in_group DESC, countries_in_group DESC, artifact_type;
