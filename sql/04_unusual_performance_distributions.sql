WITH trade_base AS (
    SELECT
        t.account_id,
        DATE_TRUNC('day', t.trade_open_time) AS trade_day,
        DATE_DIFF('minute', t.trade_open_time, t.trade_close_time) AS trade_duration_minutes,
        t.pnl_usd,
        t.pnl_r,
        CASE WHEN t.pnl_usd > 0 THEN 1 ELSE 0 END AS win_flag
    FROM trades AS t
),
daily_rollup AS (
    SELECT
        account_id,
        trade_day,
        SUM(pnl_usd) AS daily_pnl_usd
    FROM trade_base
    GROUP BY 1, 2
),
account_rollup AS (
    SELECT
        tb.account_id,
        COUNT(*) AS trade_count,
        AVG(tb.win_flag) AS win_rate,
        AVG(tb.pnl_r) AS avg_pnl_r,
        STDDEV_SAMP(tb.pnl_r) AS pnl_r_stddev,
        AVG(tb.trade_duration_minutes) AS avg_trade_duration_minutes,
        AVG(ABS(tb.pnl_r)) AS avg_abs_pnl_r
    FROM trade_base AS tb
    GROUP BY 1
),
daily_stats AS (
    SELECT
        account_id,
        AVG(daily_pnl_usd) AS avg_daily_pnl_usd,
        STDDEV_SAMP(daily_pnl_usd) AS daily_pnl_stddev,
        SUM(CASE WHEN daily_pnl_usd > 0 THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS positive_day_share
    FROM daily_rollup
    GROUP BY 1
),
joined AS (
    SELECT
        ar.account_id,
        a.country,
        a.acquisition_channel,
        ar.trade_count,
        ar.win_rate,
        ar.avg_pnl_r,
        ar.pnl_r_stddev,
        ar.avg_trade_duration_minutes,
        ar.avg_abs_pnl_r,
        ds.avg_daily_pnl_usd,
        ds.daily_pnl_stddev,
        ds.positive_day_share,
        NTILE(20) OVER (ORDER BY ar.win_rate DESC) AS win_rate_percentile_bucket,
        NTILE(20) OVER (ORDER BY ds.daily_pnl_stddev ASC) AS pnl_stability_percentile_bucket
    FROM account_rollup AS ar
    INNER JOIN daily_stats AS ds
        ON ar.account_id = ds.account_id
    INNER JOIN accounts AS a
        ON ar.account_id = a.account_id
    WHERE ar.trade_count >= 20
)
SELECT *
FROM joined
ORDER BY win_rate DESC, daily_pnl_stddev ASC, trade_count DESC;

