# Executive Summary

- This project frames anomaly detection as **decision support for risk and compliance**, not as a perfect fraud classifier.
- The framework scores **9,200 accounts** and assigns **119 high-priority** and **367 medium-priority** manual-review cases.
- **76** of the high-priority accounts sit inside linked-account groups rather than isolated single-account anomalies.
- The top flagged account is **ACC003164** with a suspicious score of **100.0**, driven by: shared_device_cluster, shared_ip_cluster, fast_payout, extreme_win_rate, stable_returns, behavior_similarity.
- Fast payout behavior appears in **32 accounts**, while **39 accounts** trip the repeated-violation rule.
- Shared metadata evidence is broad enough to create false-positive risk: **252 accounts** trip a shared-device or shared-IP rule, which is why the framework layers behavioral similarity and payout patterns on top.
- Total payout exposure in the dataset is **$2,258,186**; high-priority accounts account for **$170,587** of that exposure.
- The most suspicious linked-account group is **GRP028** with **2 accounts**, **0.69** average pair similarity, and review reason(s): shared_device, shared_ip, daily_pnl_correlation, cross_country_pattern.
- The strongest pairwise linkage is **ACC000193 / ACC004748** with **0.82** composite similarity.
- The fastest payout case reaches a payout request in **2 days** after funding for account **ACC001807**.

## Manual Review Guidance

- Treat shared IP or device data as **lead evidence**, not final proof. Benign household, prop-desk, or coworking patterns can look similar in metadata alone.
- Escalate first when linkage evidence and behavioral evidence point in the same direction: shared infrastructure plus synchronized trades, high PnL correlation, or abnormal payout speed.
- Use the suspicious score to sequence investigation queues, but keep analyst notes and case outcomes separate so the framework can be tuned over time.