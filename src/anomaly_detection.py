from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_DIR, OUTPUT_DIR


def load_raw_data() -> dict[str, pd.DataFrame]:
    return {
        "accounts": pd.read_csv(DATA_DIR / "accounts.csv", parse_dates=["registration_date"]),
        "challenges": pd.read_csv(DATA_DIR / "challenges.csv", parse_dates=["purchase_date", "funded_at"]),
        "trades": pd.read_csv(DATA_DIR / "trades.csv", parse_dates=["trade_open_time", "trade_close_time"]),
        "payouts": pd.read_csv(DATA_DIR / "payouts.csv", parse_dates=["payout_requested_at"]),
        "login_activity": pd.read_csv(DATA_DIR / "login_activity.csv", parse_dates=["login_time"]),
        "violations": pd.read_csv(DATA_DIR / "violations.csv", parse_dates=["violation_time"]),
    }


def rank_score(series: pd.Series, higher_is_more_suspicious: bool = True) -> pd.Series:
    cleaned = series.replace([np.inf, -np.inf], np.nan)
    result = pd.Series(0.0, index=series.index)
    valid = cleaned.dropna()
    if valid.empty:
        return result
    ranks = valid.rank(pct=True, method="average")
    if not higher_is_more_suspicious:
        ranks = 1.0 - ranks + 1.0 / len(valid)
    result.loc[valid.index] = ranks.clip(0.0, 1.0)
    return result


def normalize_histogram(values: pd.Series) -> dict[str, float]:
    if values.empty:
        return {}
    counts = values.value_counts(normalize=True)
    return {str(index): float(value) for index, value in counts.items()}


def weighted_overlap(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    keys = set(left) | set(right)
    return float(sum(min(left.get(key, 0.0), right.get(key, 0.0)) for key in keys))


def build_candidate_pairs(accounts: pd.DataFrame, login_activity: pd.DataFrame) -> pd.DataFrame:
    artifact_records = pd.concat(
        [
            accounts.loc[:, ["account_id", "country", "ip_hash", "device_hash"]],
            login_activity.loc[:, ["account_id", "country", "ip_hash", "device_hash"]],
        ],
        ignore_index=True,
    )

    pair_map: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "shared_device_hash_count": 0,
            "shared_ip_hash_count": 0,
        }
    )

    for hash_column, counter_field, minimum_group_size in [
        ("device_hash", "shared_device_hash_count", 2),
        ("ip_hash", "shared_ip_hash_count", 2),
    ]:
        grouped = artifact_records.groupby(hash_column)["account_id"].unique()
        for artifact_key, account_ids in grouped.items():
            if pd.isna(artifact_key):
                continue
            members = sorted(set(account_ids))
            if len(members) < minimum_group_size:
                continue
            for account_id_a, account_id_b in combinations(members, 2):
                pair_map[(account_id_a, account_id_b)][counter_field] += 1

    if not pair_map:
        return pd.DataFrame(
            columns=[
                "account_id_a",
                "account_id_b",
                "shared_device_hash_count",
                "shared_ip_hash_count",
                "cross_country_flag",
            ]
        )

    pair_rows = []
    country_lookup = accounts.set_index("account_id")["country"].to_dict()
    for (account_id_a, account_id_b), values in pair_map.items():
        pair_rows.append(
            {
                "account_id_a": account_id_a,
                "account_id_b": account_id_b,
                **values,
                "cross_country_flag": int(country_lookup.get(account_id_a) != country_lookup.get(account_id_b)),
            }
        )
    return pd.DataFrame(pair_rows)


def build_trade_maps(trades: pd.DataFrame) -> dict[str, dict[str, Any]]:
    trade_maps: dict[str, dict[str, Any]] = {}
    trade_frame = trades.copy()
    trade_frame["trade_bucket"] = trade_frame["trade_open_time"].dt.floor("5min")
    trade_frame["trade_key"] = (
        trade_frame["trade_bucket"].astype(str)
        + "|"
        + trade_frame["symbol"].astype(str)
        + "|"
        + trade_frame["direction"].astype(str)
    )
    trade_frame["size_bucket"] = (trade_frame["position_size"] / 0.25).round().astype(int).astype(str)
    trade_frame["trade_day"] = trade_frame["trade_open_time"].dt.floor("D")

    for account_id, frame in trade_frame.groupby("account_id"):
        symbol_hist = normalize_histogram(frame["symbol"])
        size_hist = normalize_histogram(frame["size_bucket"])
        daily_pnl = frame.groupby("trade_day")["pnl_usd"].sum().sort_index()
        trade_maps[str(account_id)] = {
            "trade_keys": set(frame["trade_key"]),
            "symbol_hist": symbol_hist,
            "size_hist": size_hist,
            "median_position_size": float(frame["position_size"].median()),
            "daily_pnl": daily_pnl,
        }
    return trade_maps


def daily_pnl_correlation(left: pd.Series, right: pd.Series) -> float:
    if left.empty or right.empty:
        return 0.0
    joined = pd.concat([left.rename("left"), right.rename("right")], axis=1, join="inner").dropna()
    if len(joined) < 8:
        return 0.0
    if joined["left"].std(ddof=0) == 0 or joined["right"].std(ddof=0) == 0:
        return 0.0
    return float(np.clip(joined["left"].corr(joined["right"]), -1.0, 1.0))


def build_pair_similarity(candidate_pairs: pd.DataFrame, trade_maps: dict[str, dict[str, Any]]) -> pd.DataFrame:
    if candidate_pairs.empty:
        return candidate_pairs.assign(
            trade_timing_similarity=0.0,
            symbol_overlap_score=0.0,
            position_size_similarity=0.0,
            daily_pnl_corr=0.0,
            pair_similarity_score=0.0,
        )

    rows: list[dict[str, Any]] = []
    for pair in candidate_pairs.to_dict("records"):
        left_map = trade_maps.get(pair["account_id_a"], {})
        right_map = trade_maps.get(pair["account_id_b"], {})

        left_trade_keys = left_map.get("trade_keys", set())
        right_trade_keys = right_map.get("trade_keys", set())
        if left_trade_keys and right_trade_keys:
            overlap_count = len(left_trade_keys & right_trade_keys)
            trade_timing_similarity = overlap_count / max(1, min(len(left_trade_keys), len(right_trade_keys)))
        else:
            trade_timing_similarity = 0.0

        symbol_overlap_score = weighted_overlap(left_map.get("symbol_hist", {}), right_map.get("symbol_hist", {}))
        position_size_similarity = weighted_overlap(left_map.get("size_hist", {}), right_map.get("size_hist", {}))
        daily_corr = max(daily_pnl_correlation(left_map.get("daily_pnl", pd.Series(dtype=float)), right_map.get("daily_pnl", pd.Series(dtype=float))), 0.0)

        pair_similarity_score = (
            0.22 * min(pair["shared_device_hash_count"], 2) / 2
            + 0.15 * min(pair["shared_ip_hash_count"], 3) / 3
            + 0.23 * float(np.clip(trade_timing_similarity, 0.0, 1.0))
            + 0.14 * float(np.clip(symbol_overlap_score, 0.0, 1.0))
            + 0.11 * float(np.clip(position_size_similarity, 0.0, 1.0))
            + 0.15 * float(np.clip(daily_corr, 0.0, 1.0))
        )

        rows.append(
            {
                **pair,
                "trade_timing_similarity": round(float(trade_timing_similarity), 4),
                "symbol_overlap_score": round(float(symbol_overlap_score), 4),
                "position_size_similarity": round(float(position_size_similarity), 4),
                "daily_pnl_corr": round(float(daily_corr), 4),
                "pair_similarity_score": round(float(pair_similarity_score), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("pair_similarity_score", ascending=False).reset_index(drop=True)


def build_account_features(data_frames: dict[str, pd.DataFrame], pair_similarity: pd.DataFrame) -> pd.DataFrame:
    accounts = data_frames["accounts"].copy()
    challenges = data_frames["challenges"].copy()
    trades = data_frames["trades"].copy()
    payouts = data_frames["payouts"].copy()
    login_activity = data_frames["login_activity"].copy()
    violations = data_frames["violations"].copy()

    base = accounts.set_index("account_id").copy()

    if challenges.empty:
        challenge_features = pd.DataFrame(index=base.index)
    else:
        challenges = challenges.sort_values(["account_id", "purchase_date", "challenge_id"]).copy()
        challenges["failed_or_breached_flag"] = challenges["status"].isin(["failed_phase_1", "failed_phase_2", "funded_breached"]).astype(int)
        challenges["purchase_after_bad_outcome"] = (
            challenges.groupby("account_id")["failed_or_breached_flag"].shift(fill_value=0)
        )
        challenge_features = challenges.groupby("account_id").agg(
            challenge_count=("challenge_id", "count"),
            funded_challenge_count=("funded_at", lambda values: int(values.notna().sum())),
            largest_account_size=("account_size", "max"),
            failed_or_breached_count=("failed_or_breached_flag", "sum"),
            purchases_after_failure=("purchase_after_bad_outcome", "sum"),
            latest_challenge_status=("status", "last"),
        )
        challenge_features["latest_challenge_status"] = challenge_features["latest_challenge_status"].fillna("none")
        challenge_features["funded_rate"] = (
            challenge_features["funded_challenge_count"] / challenge_features["challenge_count"].replace(0, np.nan)
        ).fillna(0.0)
        funded_min = challenges.loc[challenges["funded_at"].notna()].groupby("account_id")["funded_at"].min()
        challenge_features = challenge_features.join(funded_min.rename("first_funded_at"))

    if payouts.empty:
        payout_features = pd.DataFrame(index=base.index)
    else:
        funded_lookup = challenge_features["first_funded_at"] if "first_funded_at" in challenge_features else pd.Series(dtype="datetime64[ns]")
        payout_rollup = payouts.groupby("account_id").agg(
            payout_request_count=("payout_id", "count"),
            approved_payout_count=("payout_status", lambda values: int((values == "approved").sum())),
            payout_exposure_usd=("payout_amount_usd", lambda values: float(values.sum())),
            approved_payout_usd=("payout_amount_usd", lambda values: float(values.sum())),
            first_payout_requested_at=("payout_requested_at", "min"),
        )
        payout_rollup["approved_payout_usd"] = payouts.loc[payouts["payout_status"] == "approved"].groupby("account_id")["payout_amount_usd"].sum()
        payout_rollup["approved_payout_usd"] = payout_rollup["approved_payout_usd"].fillna(0.0)
        payout_rollup = payout_rollup.join(funded_lookup)
        payout_rollup["min_days_to_first_payout"] = (
            (payout_rollup["first_payout_requested_at"] - payout_rollup["first_funded_at"]).dt.days
        )
        payout_features = payout_rollup.drop(columns=["first_payout_requested_at", "first_funded_at"], errors="ignore")

    if trades.empty:
        trade_features = pd.DataFrame(index=base.index)
    else:
        trade_frame = trades.copy()
        trade_frame["trade_duration_minutes"] = (
            (trade_frame["trade_close_time"] - trade_frame["trade_open_time"]).dt.total_seconds() / 60
        )
        trade_frame["trade_day"] = trade_frame["trade_open_time"].dt.floor("D")
        trade_frame["win_flag"] = (trade_frame["pnl_usd"] > 0).astype(int)
        trade_frame["size_bucket"] = (trade_frame["position_size"] / 0.25).round().astype(int).astype(str)

        trade_features = trade_frame.groupby("account_id").agg(
            trade_count=("trade_id", "count"),
            win_rate=("win_flag", "mean"),
            avg_pnl_r=("pnl_r", "mean"),
            pnl_r_std=("pnl_r", "std"),
            avg_trade_duration_minutes=("trade_duration_minutes", "mean"),
            avg_position_size=("position_size", "mean"),
            unique_symbols=("symbol", "nunique"),
        )

        top_symbol_share = (
            trade_frame.groupby(["account_id", "symbol"]).size().rename("symbol_trades").reset_index()
            .merge(trade_frame.groupby("account_id").size().rename("total_trades"), on="account_id", how="left")
        )
        top_symbol_share["symbol_share"] = top_symbol_share["symbol_trades"] / top_symbol_share["total_trades"]
        top_symbol_rollup = top_symbol_share.groupby("account_id")["symbol_share"].max().rename("top_symbol_share")
        trade_features = trade_features.join(top_symbol_rollup)

        daily_pnl = trade_frame.groupby(["account_id", "trade_day"])["pnl_usd"].sum().reset_index()
        daily_rollup = daily_pnl.groupby("account_id").agg(
            avg_daily_pnl_usd=("pnl_usd", "mean"),
            daily_pnl_std=("pnl_usd", "std"),
            positive_day_share=("pnl_usd", lambda values: float((values > 0).mean())),
        )
        trade_features = trade_features.join(daily_rollup)

        trade_frame["estimated_risk_amount"] = np.where(
            trade_frame["pnl_r"].abs() > 0.05,
            trade_frame["pnl_usd"].abs() / trade_frame["pnl_r"].abs(),
            np.nan,
        )
        risk_rollup = trade_frame.groupby("account_id")["estimated_risk_amount"].median().rename("estimated_risk_amount")
        trade_features = trade_features.join(risk_rollup)
    if login_activity.empty:
        login_features = pd.DataFrame(index=base.index)
    else:
        login_features = login_activity.groupby("account_id").agg(
            login_count=("login_time", "count"),
            login_country_count=("country", "nunique"),
            login_city_count=("city", "nunique"),
            distinct_login_ip_count=("ip_hash", "nunique"),
            distinct_login_device_count=("device_hash", "nunique"),
        )

    if violations.empty:
        violation_features = pd.DataFrame(index=base.index)
    else:
        violation_features = violations.groupby("account_id").agg(
            violation_count=("violation_type", "count"),
            distinct_violation_types=("violation_type", "nunique"),
            first_violation_time=("violation_time", "min"),
        )
        if not challenges.empty:
            post_violation = challenges.merge(
                violation_features["first_violation_time"],
                left_on="account_id",
                right_index=True,
                how="inner",
            )
            post_violation = post_violation.loc[post_violation["purchase_date"] > post_violation["first_violation_time"]]
            post_violation_counts = post_violation.groupby("account_id")["challenge_id"].count().rename("purchases_after_violation")
            violation_features = violation_features.join(post_violation_counts)
        violation_features["purchases_after_violation"] = violation_features["purchases_after_violation"].fillna(0)

    metadata_peer_features = pd.DataFrame(index=base.index)
    if not pair_similarity.empty:
        device_a = pair_similarity.loc[pair_similarity["shared_device_hash_count"] > 0].groupby("account_id_a")["account_id_b"].nunique()
        device_b = pair_similarity.loc[pair_similarity["shared_device_hash_count"] > 0].groupby("account_id_b")["account_id_a"].nunique()
        ip_a = pair_similarity.loc[pair_similarity["shared_ip_hash_count"] > 0].groupby("account_id_a")["account_id_b"].nunique()
        ip_b = pair_similarity.loc[pair_similarity["shared_ip_hash_count"] > 0].groupby("account_id_b")["account_id_a"].nunique()
        metadata_peer_features["device_peer_accounts"] = device_a.add(device_b, fill_value=0)
        metadata_peer_features["ip_peer_accounts"] = ip_a.add(ip_b, fill_value=0)

        cross_country_a = pair_similarity.loc[
            (pair_similarity["shared_device_hash_count"] > 0) & (pair_similarity["cross_country_flag"] == 1)
        ].groupby("account_id_a")["account_id_b"].nunique()
        cross_country_b = pair_similarity.loc[
            (pair_similarity["shared_device_hash_count"] > 0) & (pair_similarity["cross_country_flag"] == 1)
        ].groupby("account_id_b")["account_id_a"].nunique()
        metadata_peer_features["cross_country_device_peers"] = cross_country_a.add(cross_country_b, fill_value=0)

        pair_account_frame = pd.concat(
            [
                pair_similarity.loc[
                    :,
                    [
                        "account_id_a",
                        "pair_similarity_score",
                        "daily_pnl_corr",
                        "trade_timing_similarity",
                    ],
                ].rename(columns={"account_id_a": "account_id"}),
                pair_similarity.loc[
                    :,
                    [
                        "account_id_b",
                        "pair_similarity_score",
                        "daily_pnl_corr",
                        "trade_timing_similarity",
                    ],
                ].rename(columns={"account_id_b": "account_id"}),
            ],
            ignore_index=True,
        )
        pair_account_features = pair_account_frame.groupby("account_id").agg(
            candidate_pair_count=("pair_similarity_score", "count"),
            max_pair_similarity=("pair_similarity_score", "max"),
            mean_pair_similarity=("pair_similarity_score", "mean"),
            max_daily_pnl_corr=("daily_pnl_corr", "max"),
            max_trade_timing_similarity=("trade_timing_similarity", "max"),
        )
        metadata_peer_features = metadata_peer_features.join(pair_account_features, how="outer")

    features = base.join(challenge_features, how="left")
    features = features.join(payout_features, how="left")
    features = features.join(trade_features, how="left")
    features = features.join(login_features, how="left")
    features = features.join(violation_features, how="left")
    features = features.join(metadata_peer_features, how="left")

    numeric_defaults = {
        "challenge_count": 0,
        "funded_challenge_count": 0,
        "largest_account_size": 0,
        "failed_or_breached_count": 0,
        "purchases_after_failure": 0,
        "funded_rate": 0.0,
        "payout_request_count": 0,
        "approved_payout_count": 0,
        "payout_exposure_usd": 0.0,
        "approved_payout_usd": 0.0,
        "trade_count": 0,
        "win_rate": 0.0,
        "avg_pnl_r": 0.0,
        "pnl_r_std": 0.0,
        "avg_trade_duration_minutes": 0.0,
        "avg_position_size": 0.0,
        "unique_symbols": 0,
        "top_symbol_share": 0.0,
        "avg_daily_pnl_usd": 0.0,
        "daily_pnl_std": 0.0,
        "positive_day_share": 0.0,
        "estimated_risk_amount": 0.0,
        "login_count": 0,
        "login_country_count": 0,
        "login_city_count": 0,
        "distinct_login_ip_count": 0,
        "distinct_login_device_count": 0,
        "violation_count": 0,
        "distinct_violation_types": 0,
        "purchases_after_violation": 0,
        "device_peer_accounts": 0,
        "ip_peer_accounts": 0,
        "cross_country_device_peers": 0,
        "candidate_pair_count": 0,
        "max_pair_similarity": 0.0,
        "mean_pair_similarity": 0.0,
        "max_daily_pnl_corr": 0.0,
        "max_trade_timing_similarity": 0.0,
    }
    for column, default_value in numeric_defaults.items():
        if column not in features.columns:
            features[column] = default_value
        features[column] = features[column].fillna(default_value)

    features["estimated_risk_pct"] = np.where(
        features["largest_account_size"] > 0,
        features["estimated_risk_amount"] / features["largest_account_size"] * 100,
        0.0,
    )
    features["min_days_to_first_payout"] = features["min_days_to_first_payout"].fillna(np.nan)
    features["payout_exposure_to_size_ratio"] = np.where(
        features["largest_account_size"] > 0,
        features["payout_exposure_usd"] / features["largest_account_size"],
        0.0,
    )

    return features.reset_index()


def apply_rule_flags(features: pd.DataFrame) -> pd.DataFrame:
    flagged = features.copy()
    low_vol_threshold = float(flagged.loc[flagged["trade_count"] >= 20, "daily_pnl_std"].quantile(0.10)) if (flagged["trade_count"] >= 20).any() else 0.0
    high_win_threshold = float(flagged.loc[flagged["trade_count"] >= 20, "win_rate"].quantile(0.95)) if (flagged["trade_count"] >= 20).any() else 0.72

    flagged["rule_shared_device"] = ((flagged["device_peer_accounts"] >= 2) | (flagged["cross_country_device_peers"] >= 1)).astype(int)
    flagged["rule_shared_ip"] = (flagged["ip_peer_accounts"] >= 3).astype(int)
    flagged["rule_fast_payout"] = (
        (flagged["min_days_to_first_payout"].fillna(999) <= 7) & (flagged["payout_exposure_usd"] >= 1_000)
    ).astype(int)
    flagged["rule_extreme_win_rate"] = ((flagged["trade_count"] >= 30) & (flagged["win_rate"] >= max(high_win_threshold, 0.74))).astype(int)
    flagged["rule_low_return_volatility"] = (
        (flagged["trade_count"] >= 30)
        & (flagged["daily_pnl_std"] <= max(low_vol_threshold, 150.0))
        & (flagged["positive_day_share"] >= 0.68)
    ).astype(int)
    flagged["rule_excessive_violations"] = (flagged["violation_count"] >= 3).astype(int)
    flagged["rule_repeat_after_failure"] = (
        (flagged["purchases_after_failure"] >= 2) | (flagged["purchases_after_violation"] >= 2)
    ).astype(int)
    flagged["rule_high_similarity"] = (
        (flagged["max_pair_similarity"] >= 0.65)
        | (flagged["max_daily_pnl_corr"] >= 0.88)
        | (flagged["max_trade_timing_similarity"] >= 0.50)
    ).astype(int)
    flagged["rule_excessive_risk"] = (flagged["estimated_risk_pct"] >= 1.10).astype(int)
    return flagged


def build_reason_strings(flagged: pd.DataFrame) -> pd.Series:
    reason_map = {
        "rule_shared_device": "shared_device_cluster",
        "rule_shared_ip": "shared_ip_cluster",
        "rule_fast_payout": "fast_payout",
        "rule_extreme_win_rate": "extreme_win_rate",
        "rule_low_return_volatility": "stable_returns",
        "rule_excessive_violations": "repeat_violations",
        "rule_repeat_after_failure": "repeat_after_failure",
        "rule_high_similarity": "behavior_similarity",
        "rule_excessive_risk": "excessive_risk",
    }

    reasons = []
    for row in flagged.to_dict("records"):
        row_reasons = [label for column, label in reason_map.items() if int(row[column]) == 1]
        reasons.append(", ".join(row_reasons[:6]))
    return pd.Series(reasons, index=flagged.index)


def score_accounts(flagged: pd.DataFrame) -> pd.DataFrame:
    scored = flagged.copy()

    metadata_linkage = (
        0.32 * rank_score(scored["device_peer_accounts"])
        + 0.28 * rank_score(scored["ip_peer_accounts"])
        + 0.16 * rank_score(scored["cross_country_device_peers"])
        + 0.24 * rank_score(scored["candidate_pair_count"])
    )
    similarity = (
        0.45 * rank_score(scored["max_pair_similarity"])
        + 0.30 * rank_score(scored["max_daily_pnl_corr"])
        + 0.25 * rank_score(scored["max_trade_timing_similarity"])
    )
    payout = (
        0.40 * rank_score(scored["min_days_to_first_payout"], higher_is_more_suspicious=False)
        + 0.35 * rank_score(scored["payout_exposure_usd"])
        + 0.25 * rank_score(scored["payout_request_count"])
    )
    performance = (
        0.35 * rank_score(scored["win_rate"])
        + 0.35 * rank_score(scored["daily_pnl_std"], higher_is_more_suspicious=False)
        + 0.15 * rank_score(scored["positive_day_share"])
        + 0.15 * rank_score(scored["top_symbol_share"])
    )
    behavior = (
        0.40 * rank_score(scored["violation_count"])
        + 0.25 * rank_score(scored["purchases_after_violation"])
        + 0.20 * rank_score(scored["purchases_after_failure"])
        + 0.15 * rank_score(scored["estimated_risk_pct"])
    )

    rule_flag_total = scored[
        [
            "rule_shared_device",
            "rule_shared_ip",
            "rule_fast_payout",
            "rule_extreme_win_rate",
            "rule_low_return_volatility",
            "rule_excessive_violations",
            "rule_repeat_after_failure",
            "rule_high_similarity",
            "rule_excessive_risk",
        ]
    ].sum(axis=1)

    scored["metadata_linkage_score"] = metadata_linkage * 100
    scored["similarity_score"] = similarity * 100
    scored["payout_anomaly_score"] = payout * 100
    scored["performance_anomaly_score"] = performance * 100
    scored["behavior_risk_score"] = behavior * 100
    scored["rule_flag_count"] = rule_flag_total
    scored["suspicious_score"] = (
        0.26 * scored["metadata_linkage_score"]
        + 0.24 * scored["similarity_score"]
        + 0.20 * scored["payout_anomaly_score"]
        + 0.15 * scored["performance_anomaly_score"]
        + 0.15 * scored["behavior_risk_score"]
        + np.clip(rule_flag_total - 2, 0, 5) * 3.0
    ).clip(0, 100)

    scored["manual_review_priority"] = np.select(
        [
            (scored["suspicious_score"] >= 75)
            | ((scored["rule_high_similarity"] == 1) & (scored["rule_fast_payout"] == 1))
            | ((scored["rule_excessive_violations"] == 1) & (scored["rule_repeat_after_failure"] == 1)),
            scored["suspicious_score"] >= 60,
        ],
        ["high", "medium"],
        default="low",
    )
    scored["flag_reasons"] = build_reason_strings(scored)
    return scored.sort_values("suspicious_score", ascending=False).reset_index(drop=True)


def build_linked_groups(pair_similarity: pd.DataFrame, scored_accounts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if pair_similarity.empty:
        scored_accounts["linked_group_id"] = pd.NA
        scored_accounts["linked_group_size"] = 1
        empty_groups = pd.DataFrame(
            columns=[
                "linked_group_id",
                "group_size",
                "member_accounts",
                "avg_suspicious_score",
                "max_suspicious_score",
                "avg_pair_similarity",
                "max_pair_similarity",
                "avg_daily_pnl_corr",
                "shared_device_edges",
                "shared_ip_edges",
                "cross_country_pair_share",
                "group_review_reason",
            ]
        )
        return scored_accounts, empty_groups

    edges = pair_similarity.loc[
        (pair_similarity["pair_similarity_score"] >= 0.58)
        | ((pair_similarity["shared_device_hash_count"] > 0) & (pair_similarity["daily_pnl_corr"] >= 0.85))
        | (pair_similarity["trade_timing_similarity"] >= 0.55)
    ].copy()

    adjacency: dict[str, set[str]] = defaultdict(set)
    for row in edges.to_dict("records"):
        adjacency[row["account_id_a"]].add(row["account_id_b"])
        adjacency[row["account_id_b"]].add(row["account_id_a"])

    visited: set[str] = set()
    groups: list[list[str]] = []
    for account_id in adjacency:
        if account_id in visited:
            continue
        stack = [account_id]
        component: list[str] = []
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            component.append(current)
            stack.extend(adjacency[current] - visited)
        if len(component) >= 2:
            groups.append(sorted(component))

    group_assignments = {}
    group_rows: list[dict[str, Any]] = []
    score_lookup = scored_accounts.set_index("account_id")

    for group_number, members in enumerate(sorted(groups, key=len, reverse=True), start=1):
        group_id = f"GRP{group_number:03d}"
        member_set = set(members)
        member_edges = edges.loc[
            edges["account_id_a"].isin(member_set) & edges["account_id_b"].isin(member_set)
        ].copy()
        member_scores = score_lookup.loc[members, "suspicious_score"]
        avg_pair_similarity = float(member_edges["pair_similarity_score"].mean()) if not member_edges.empty else 0.0
        max_pair_similarity = float(member_edges["pair_similarity_score"].max()) if not member_edges.empty else 0.0
        avg_daily_corr = float(member_edges["daily_pnl_corr"].mean()) if not member_edges.empty else 0.0
        shared_device_edges = int((member_edges["shared_device_hash_count"] > 0).sum())
        shared_ip_edges = int((member_edges["shared_ip_hash_count"] > 0).sum())
        cross_country_share = float(member_edges["cross_country_flag"].mean()) if not member_edges.empty else 0.0

        reasons = []
        if shared_device_edges > 0:
            reasons.append("shared_device")
        if shared_ip_edges > 0:
            reasons.append("shared_ip")
        if avg_pair_similarity >= 0.70:
            reasons.append("high_similarity")
        if avg_daily_corr >= 0.80:
            reasons.append("daily_pnl_correlation")
        if cross_country_share >= 0.25:
            reasons.append("cross_country_pattern")

        for member in members:
            group_assignments[member] = {"linked_group_id": group_id, "linked_group_size": len(members)}

        group_rows.append(
            {
                "linked_group_id": group_id,
                "group_size": len(members),
                "member_accounts": " | ".join(members),
                "avg_suspicious_score": round(float(member_scores.mean()), 2),
                "max_suspicious_score": round(float(member_scores.max()), 2),
                "avg_pair_similarity": round(avg_pair_similarity, 4),
                "max_pair_similarity": round(max_pair_similarity, 4),
                "avg_daily_pnl_corr": round(avg_daily_corr, 4),
                "shared_device_edges": shared_device_edges,
                "shared_ip_edges": shared_ip_edges,
                "cross_country_pair_share": round(cross_country_share, 4),
                "group_review_reason": ", ".join(reasons[:5]),
            }
        )

    scored_accounts = scored_accounts.copy()
    scored_accounts["linked_group_id"] = scored_accounts["account_id"].map(lambda value: group_assignments.get(value, {}).get("linked_group_id"))
    scored_accounts["linked_group_size"] = scored_accounts["account_id"].map(lambda value: group_assignments.get(value, {}).get("linked_group_size", 1))
    group_frame = pd.DataFrame(group_rows).sort_values(
        ["avg_suspicious_score", "max_pair_similarity", "group_size"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    return scored_accounts, group_frame


def create_review_tables(scored_accounts: pd.DataFrame, pair_similarity: pd.DataFrame, linked_groups: pd.DataFrame) -> dict[str, pd.DataFrame]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    top_accounts = scored_accounts.loc[
        :,
        [
            "account_id",
            "country",
            "acquisition_channel",
            "kyc_status",
            "challenge_count",
            "funded_challenge_count",
            "payout_request_count",
            "approved_payout_count",
            "payout_exposure_usd",
            "min_days_to_first_payout",
            "violation_count",
            "purchases_after_failure",
            "purchases_after_violation",
            "device_peer_accounts",
            "ip_peer_accounts",
            "max_pair_similarity",
            "max_daily_pnl_corr",
            "win_rate",
            "daily_pnl_std",
            "estimated_risk_pct",
            "linked_group_id",
            "linked_group_size",
            "rule_flag_count",
            "manual_review_priority",
            "suspicious_score",
            "flag_reasons",
        ],
    ].sort_values(["suspicious_score", "rule_flag_count"], ascending=[False, False]).head(150)
    top_accounts.to_csv(OUTPUT_DIR / "top_suspicious_accounts.csv", index=False)

    linked_groups.head(50).to_csv(OUTPUT_DIR / "top_suspicious_linked_account_groups.csv", index=False)

    pair_similarity.head(300).to_csv(OUTPUT_DIR / "account_pair_similarity.csv", index=False)
    scored_accounts.to_csv(OUTPUT_DIR / "account_anomaly_features.csv", index=False)

    return {
        "top_suspicious_accounts": top_accounts,
        "top_suspicious_linked_account_groups": linked_groups.head(50),
        "account_pair_similarity": pair_similarity.head(300),
        "account_anomaly_features": scored_accounts,
    }


def run_anomaly_detection() -> dict[str, pd.DataFrame]:
    raw_data = load_raw_data()
    candidate_pairs = build_candidate_pairs(raw_data["accounts"], raw_data["login_activity"])
    trade_maps = build_trade_maps(raw_data["trades"])
    pair_similarity = build_pair_similarity(candidate_pairs, trade_maps)
    features = build_account_features(raw_data, pair_similarity)
    flagged = apply_rule_flags(features)
    scored = score_accounts(flagged)
    scored, linked_groups = build_linked_groups(pair_similarity, scored)
    outputs = create_review_tables(scored, pair_similarity, linked_groups)
    return outputs


def main() -> None:
    run_anomaly_detection()


if __name__ == "__main__":
    main()
