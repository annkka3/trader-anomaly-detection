# trader-anomaly-detection

→ [Русская версия / Russian version](README_RU.md)

Explainable anomaly detection case study for a challenge-based prop trading platform. Generates a realistic synthetic dataset, runs SQL risk screens plus Python feature engineering, and produces a ranked manual-review queue for suspicious trader accounts.

## Business Context

Challenge-based prop trading firms earn revenue from evaluation fees and retain a share of trader profits, but the model is exposed to abuse from multi-accounting, copy-trading rings, payout gaming, and repeated rule circumvention. A risk team cannot investigate every odd-looking account, so the practical problem is not "build a perfect fraud model." The practical problem is to build a review framework that:

- surfaces the highest-risk cases early,
- explains why an account was flagged,
- avoids overreacting to benign shared-IP or shared-device patterns,
- balances fraud prevention against legitimate trader experience.

This repository positions anomaly detection as a decision-support system for risk, compliance, and operations teams.

## Problem Statement

Build an explainable framework to identify suspicious accounts such as:

- potential linked or multi-account traders,
- accounts with unusually synchronized behavior,
- accounts showing abnormal payout timing or exposure,
- high-risk repeat violators who continue buying challenges,
- accounts that should be prioritized for manual review first.

The framework should combine rule-based flags, interpretable statistical checks, and pairwise similarity rather than relying on a black-box classifier.

## Dataset

The project uses a fixed synthetic seed and generates internally consistent CSV tables in `data/`.

| Table | Rows | Description |
| --- | ---: | --- |
| `accounts.csv` | 9,200 | Account-level registration, geography, device/IP hash, KYC, and acquisition metadata |
| `challenges.csv` | 7,494 | Challenge purchases, challenge type, account size, funding outcomes |
| `trades.csv` | 256,576 | Trade-level execution records with timing, symbol, size, and PnL |
| `payouts.csv` | 2,152 | Payout requests, amounts, and statuses |
| `login_activity.csv` | 84,000 | Login timestamps with device/IP evidence and city/country |
| `violations.csv` | 1,579 | Rule breaches and compliance alerts |

### Public Schema

- `accounts.csv`
  - `account_id`, `user_id`, `registration_date`, `country`, `ip_hash`, `device_hash`, `timezone`, `acquisition_channel`, `kyc_status`
- `challenges.csv`
  - `challenge_id`, `account_id`, `challenge_type`, `purchase_date`, `account_size`, `status`, `funded_at`
- `trades.csv`
  - `trade_id`, `account_id`, `trade_open_time`, `trade_close_time`, `symbol`, `direction`, `position_size`, `stop_loss_distance`, `take_profit_distance`, `pnl_usd`, `pnl_r`
- `payouts.csv`
  - `payout_id`, `account_id`, `payout_requested_at`, `payout_amount_usd`, `payout_status`
- `login_activity.csv`
  - `account_id`, `login_time`, `ip_hash`, `device_hash`, `city`, `country`
- `violations.csv`
  - `account_id`, `violation_type`, `violation_time`

### Synthetic Design Assumptions

- Most accounts are normal.
- A minority of accounts have injected suspicious structure such as linked-device/IP rings, synchronized trade timing, correlated daily PnL, fast post-funding payouts, and repeated violation behavior.
- Some shared-device or shared-IP patterns are intentionally benign to create false-positive pressure.
- Suspicious behavior is noisy rather than perfectly separable. Strong trading outcomes alone do not imply abuse.
- Hidden generator labels are used only to shape the synthetic world. They are not exposed in the public analysis tables.

## Detection Logic

The anomaly framework has four layers.

### 1. Rule-Based Risk Flags

Clear business rules create transparent lead signals:

- shared device cluster,
- shared IP cluster,
- fast payout after first funding,
- extreme win rate,
- unusually low return volatility,
- excessive violations,
- repeat challenge purchases after bad outcomes,
- excessive per-trade risk,
- high pairwise behavior similarity.

### 2. Statistical Anomaly Features

At the account level the pipeline engineers:

- trade count, win rate, average `pnl_r`, return volatility,
- average trade duration and position size,
- symbol concentration,
- positive-day share and daily PnL standard deviation,
- payout exposure and payout-exposure-to-size ratio,
- days from first funding to first payout request,
- purchases after failure or after violation,
- login-country, city, device, and IP diversity.

### 3. Pairwise Similarity Analysis

Candidate account pairs are formed using shared device or IP evidence and then scored on:

- trade timing similarity,
- symbol overlap concentration,
- position-size pattern similarity,
- daily PnL correlation,
- cross-country shared-device evidence.

These pair scores are then rolled up into linked-account groups using connected components.

### 4. Final Suspicious Score

Each account receives component scores for:

- metadata linkage,
- behavioral similarity,
- payout anomaly,
- performance anomaly,
- behavior/rule risk.

The weighted result is scaled to a 0-100 suspicious score and mapped to review priority:

- `high`: score >= 75
- `medium`: score >= 60 and < 75
- `low`: score < 60

The final output is intentionally a review queue, not an auto-ban decision.

## SQL Layer

SQL screens in `sql/` support the workflow:

- `01_accounts_sharing_devices_or_ips.sql`
- `02_suspicious_payout_patterns.sql`
- `03_repeated_violators.sql`
- `04_unusual_performance_distributions.sql`
- `05_candidate_linked_account_groups.sql`
- `06_channel_risk_breakdown.sql`

Queries are written with clean CTEs and window function rollups, usable independently of the Python pipeline.

## Key Findings

The seeded run of the project produces the following headline results:

- 9,200 accounts were scored.
- 119 accounts were classified as `high` priority and 367 as `medium`, so only 5.3% of accounts enter the manual-review queue.
- 76 of the 119 high-priority accounts sit inside linked-account groups rather than isolated single-account anomalies.
- 33 linked-account groups were detected, including 13 groups with at least 3 accounts.
- Total modeled payout exposure is $2.26M, with $170.6k tied to high-priority accounts and $378.2k tied to medium-priority accounts.
- 32 accounts show fast-payout behavior, with the fastest case requesting payout 2 days after first funding.
- 39 accounts trigger the repeated-violation rule, and several continue purchasing up to 4 additional challenges after the first violation.

### Business Interpretation

1. Shared infrastructure alone is too noisy.
   252 accounts trip a shared-device or shared-IP rule, but only a subset escalate once behavior similarity, payout timing, and performance stability are layered in. This is the core false-positive control in the framework.

2. The highest-risk pattern is not simply "good trading."
   The strongest cases combine shared infrastructure with synchronized behavior, high daily PnL correlation, fast payouts, and unusually stable returns. Strong results become suspicious when they are too coordinated.

3. Linked-account risk matters more than isolated outliers.
   The top suspicious groups show 0.69 to 0.78 average pair similarity with high cross-country shared-device patterns. This is operationally more actionable than ranking single accounts on win rate alone.

4. Payout speed is a strong escalation signal.
   Fast payout behavior is rare, which makes it useful. The most suspicious payout cases cluster around short funding-to-payout delays and outsized payout-exposure-to-size ratios.

5. Acquisition channel is a weak primary decision rule.
   Affiliates and influencers have the highest high-priority rate at **1.6%**, but the range across all channels is narrow (1.1%–1.6%). Suspicious accounts appear in every acquisition source. Channel is useful for monitoring budget allocation, not for case-level decisions.

6. Score components reveal two distinct risk profiles.
   High-priority accounts score 85 on metadata linkage and 83 on behavioral similarity — both elevated together. Medium-priority accounts score 68 on payout anomaly while metadata and similarity scores are lower. This split reflects two different risk patterns: coordinated linked accounts (high) versus individual payout-timing anomalies (medium).

## Visual Outputs

The pipeline saves charts to `outputs/`:

- `suspicious_score_distribution.png`
- `shared_device_ip_pattern_chart.png`
- `payout_anomaly_chart.png`
- `correlation_similarity_view.png`
- `rule_trigger_frequency_chart.png`
- `component_score_breakdown.png`

Example views:

![Suspicious score distribution](outputs/suspicious_score_distribution.png)

![Shared device and IP pattern chart](outputs/shared_device_ip_pattern_chart.png)

![Payout anomaly chart](outputs/payout_anomaly_chart.png)

## False Positives vs False Negatives

This project is deliberately framed around trade-offs.

### False-Positive Risk

- legitimate household or office usage can create shared-IP patterns,
- strong disciplined traders can look statistically unusual without being fraudulent,
- prop communities or signal rooms can create partial behavioral overlap without direct rule abuse.

### False-Negative Risk

- sophisticated bad actors may spread activity across more infrastructure,
- low-frequency abuse may avoid extreme thresholds,
- single-account payout gaming can look clean on linkage evidence alone.

Because of these trade-offs, the suspicious score should guide analyst sequencing, not automated enforcement.

## Recommendations

### Risk Operations

- Investigate linked-account groups before isolated single accounts when both share similar scores.
- Escalate fast-payout accounts more aggressively when they also show shared infrastructure or high trade-pattern similarity.
- Track post-violation repurchase behavior as a distinct risk queue rather than burying it inside general abuse monitoring.

### Product And Compliance

- Add step-up review or temporary payout hold logic for accounts requesting very early payouts after funding.
- Create case notes for benign shared-infrastructure outcomes so future models can reduce repeat false positives.
- Use violation history to tighten challenge repurchase controls for accounts with repeated breaches.

### Analytics

- Calibrate thresholds on real case outcomes once analyst labels exist.
- Monitor priority-rate drift over time by acquisition channel, geography, and challenge type.
- Separate "trading skill" signals from "coordination" signals in dashboards to avoid penalizing legitimate high performers.

## Limitations

- The data is synthetic even though it is designed to behave realistically.
- No supervised ground-truth fraud label is exposed in the public dataset.
- The suspicious score is threshold-based and interpretable by design; it is not optimized for maximum predictive power.
- Real production systems would also use payment data, support interactions, VPN intelligence, sanctions checks, and analyst feedback loops.

## How To Run

Use Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline
```

This command will:

- generate the synthetic CSV dataset in `data/`,
- load the data into DuckDB,
- run the SQL screening queries,
- engineer anomaly features and suspicious scores,
- export review tables and charts into `outputs/`.

To inspect the walkthrough notebook:

```bash
jupyter notebook notebooks/trader_anomaly_detection_walkthrough.ipynb
```

## Repository Structure

```text
trader-anomaly-detection/
├── README.md
├── README_RU.md
├── requirements.txt
├── .gitignore
├── data/
├── notebooks/
├── outputs/
├── sql/
└── src/
    ├── config.py
    ├── data_generation.py
    ├── sql_runner.py
    ├── anomaly_detection.py
    ├── reporting.py
    └── pipeline.py
```

## Main Deliverables

- `outputs/top_suspicious_accounts.csv`
- `outputs/top_suspicious_linked_account_groups.csv`
- `outputs/summary.md`
- `notebooks/trader_anomaly_detection_walkthrough.ipynb`
