from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ACCOUNT_COUNT,
    CHANNEL_WEIGHTS,
    CHALLENGE_PRODUCTS,
    CHALLENGE_TYPE_WEIGHTS,
    COUNTRY_CONFIG,
    DATA_DIR,
    KYC_WEIGHTS,
    RANDOM_SEED,
    REGISTRATION_END,
    REGISTRATION_START,
    SYMBOL_UNIVERSE,
    VIOLATION_TYPES,
)


CHANNEL_DISCIPLINE = {
    "organic": 0.04,
    "paid_social": -0.07,
    "affiliates": -0.02,
    "influencers": -0.10,
    "direct": 0.11,
    "community": 0.09,
}

CHANNEL_SKILL = {
    "organic": 0.06,
    "paid_social": -0.04,
    "affiliates": 0.00,
    "influencers": -0.06,
    "direct": 0.12,
    "community": 0.09,
}

CHANNEL_RISK = {
    "organic": 0.00,
    "paid_social": 0.10,
    "affiliates": 0.08,
    "influencers": 0.14,
    "direct": -0.02,
    "community": -0.03,
}

CHALLENGE_DIFFICULTY = {
    "standard": 0.02,
    "aggressive": -0.18,
    "swing": 0.08,
    "evaluation_trial": -0.10,
}

CHALLENGE_STATUS_ORDER = [
    "failed_phase_1",
    "failed_phase_2",
    "funded_breached",
    "funded_active",
    "payout_complete",
]


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + np.exp(-value))


def normalize_weights(weights: dict[Any, float]) -> dict[Any, float]:
    cleaned = {key: max(float(value), 0.001) for key, value in weights.items()}
    total = sum(cleaned.values())
    return {key: value / total for key, value in cleaned.items()}


def choose_weighted(rng: np.random.Generator, weights: dict[Any, float]) -> Any:
    normalized = normalize_weights(weights)
    keys = list(normalized.keys())
    return keys[int(rng.choice(len(keys), p=list(normalized.values())))]


def random_hash(prefix: str, rng: np.random.Generator) -> str:
    value = "".join(rng.choice(list("abcdef0123456789"), size=12))
    return f"{prefix}_{value}"


def sample_registration_dates(rng: np.random.Generator, n_accounts: int) -> pd.Series:
    calendar = pd.date_range(REGISTRATION_START, REGISTRATION_END, freq="D")
    month_weights = {
        1: 1.10,
        2: 0.92,
        3: 0.98,
        4: 1.01,
        5: 1.04,
        6: 0.94,
        7: 0.88,
        8: 0.87,
        9: 1.06,
        10: 1.09,
        11: 1.16,
        12: 0.75,
    }
    weights = np.array([month_weights[date.month] for date in calendar], dtype=float)
    weights /= weights.sum()
    sampled = rng.choice(calendar, size=n_accounts, replace=True, p=weights)
    return pd.Series(pd.to_datetime(sampled)).sort_values(ignore_index=True)


def weighted_country_choice(rng: np.random.Generator, size: int) -> np.ndarray:
    countries = list(COUNTRY_CONFIG.keys())
    weights = np.array([COUNTRY_CONFIG[country]["weight"] for country in countries], dtype=float)
    weights /= weights.sum()
    return rng.choice(countries, size=size, p=weights)


def build_accounts(rng: np.random.Generator) -> pd.DataFrame:
    account_ids = [f"ACC{idx:06d}" for idx in range(1, ACCOUNT_COUNT + 1)]
    user_ids = [f"USR{idx:06d}" for idx in range(1, ACCOUNT_COUNT + 1)]
    registration_dates = sample_registration_dates(rng, ACCOUNT_COUNT)
    countries = weighted_country_choice(rng, ACCOUNT_COUNT)
    acquisition_channels = rng.choice(list(CHANNEL_WEIGHTS.keys()), size=ACCOUNT_COUNT, p=list(CHANNEL_WEIGHTS.values()))

    records: list[dict[str, Any]] = []
    for account_id, user_id, registration_date, country, channel in zip(
        account_ids,
        user_ids,
        registration_dates,
        countries,
        acquisition_channels,
    ):
        timezone = COUNTRY_CONFIG[str(country)]["timezone"]
        kyc_status = str(rng.choice(list(KYC_WEIGHTS.keys()), p=list(KYC_WEIGHTS.values())))
        skill_score = CHANNEL_SKILL[str(channel)] + rng.normal(0.0, 0.35)
        discipline_score = CHANNEL_DISCIPLINE[str(channel)] + rng.normal(0.0, 0.33)
        risk_score = CHANNEL_RISK[str(channel)] + rng.normal(0.0, 0.36)
        purchase_score = 0.18 + skill_score * 0.55 + discipline_score * 0.40 - risk_score * 0.10 + rng.normal(0.0, 0.25)
        records.append(
            {
                "account_id": account_id,
                "user_id": user_id,
                "registration_date": registration_date,
                "country": str(country),
                "ip_hash": random_hash("ip", rng),
                "device_hash": random_hash("dev", rng),
                "timezone": timezone,
                "acquisition_channel": str(channel),
                "kyc_status": kyc_status,
                "_skill_score": skill_score,
                "_discipline_score": discipline_score,
                "_risk_score": risk_score,
                "_purchase_score": purchase_score,
                "_profile_tag": "normal",
                "_group_id": None,
            }
        )
    return pd.DataFrame(records)


def choose_accounts_same_country(
    accounts: pd.DataFrame,
    available_indices: list[int],
    size: int,
    rng: np.random.Generator,
) -> list[int]:
    available = accounts.loc[available_indices]
    eligible_countries = available["country"].value_counts()
    eligible_countries = eligible_countries.loc[eligible_countries >= size]
    if eligible_countries.empty:
        return list(rng.choice(available_indices, size=size, replace=False))
    country = str(rng.choice(eligible_countries.index.to_list()))
    country_indices = available.loc[available["country"] == country].index.to_list()
    return list(rng.choice(country_indices, size=size, replace=False))


def assign_clusters(accounts: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    accounts = accounts.copy()
    group_configs: dict[str, dict[str, Any]] = {}

    verified_indices = accounts.index[accounts["kyc_status"] == "verified"].to_list()
    available_indices = verified_indices.copy()

    def reserve(indices: list[int]) -> None:
        for idx in indices:
            if idx in available_indices:
                available_indices.remove(idx)

    def create_group(
        group_prefix: str,
        group_number: int,
        indices: list[int],
        suspicious: bool,
        shared_mode: str,
    ) -> str:
        group_id = f"{group_prefix}_{group_number:03d}"
        base_purchase_date = pd.Timestamp("2025-02-01") + pd.Timedelta(days=int(rng.integers(0, 280)))
        shared_device = random_hash("dev", rng)
        shared_ips = [random_hash("ip", rng) for _ in range(2 if suspicious else 1)]
        symbol_pool = list(rng.choice(SYMBOL_UNIVERSE, size=int(rng.integers(2, 5)), replace=False))
        group_configs[group_id] = {
            "group_id": group_id,
            "suspicious": suspicious,
            "shared_mode": shared_mode,
            "base_purchase_date": base_purchase_date,
            "shared_device": shared_device,
            "shared_ips": shared_ips,
            "symbol_pool": symbol_pool,
        }
        return group_id

    suspicious_specs = [
        ("linked_ring", 24, [3, 3, 4]),
        ("sync_ring", 16, [3, 4, 4]),
        ("payout_ring", 10, [2, 2, 3]),
    ]

    group_number = 1
    for group_type, group_count, sizes in suspicious_specs:
        for _ in range(group_count):
            size = int(rng.choice(sizes))
            indices = list(rng.choice(available_indices, size=size, replace=False))
            reserve(indices)
            group_id = create_group(
                group_prefix=group_type.upper(),
                group_number=group_number,
                indices=indices,
                suspicious=True,
                shared_mode="both",
            )
            group_number += 1
            accounts.loc[indices, "_profile_tag"] = group_type
            accounts.loc[indices, "_group_id"] = group_id
            accounts.loc[indices, "device_hash"] = group_configs[group_id]["shared_device"]
            accounts.loc[indices, "ip_hash"] = group_configs[group_id]["shared_ips"][0]
            accounts.loc[indices, "_purchase_score"] = accounts.loc[indices, "_purchase_score"] + 0.32
            accounts.loc[indices, "_skill_score"] = accounts.loc[indices, "_skill_score"] + 0.18
            accounts.loc[indices, "_discipline_score"] = accounts.loc[indices, "_discipline_score"] - 0.02

    for benign_group_number in range(1, 56):
        size = int(rng.choice([2, 2, 3]))
        indices = choose_accounts_same_country(accounts, available_indices, size, rng)
        reserve(indices)
        shared_mode = str(rng.choice(["ip_only", "device_only"], p=[0.65, 0.35]))
        group_id = create_group(
            group_prefix="BENIGN",
            group_number=benign_group_number,
            indices=indices,
            suspicious=False,
            shared_mode=shared_mode,
        )
        accounts.loc[indices, "_profile_tag"] = "benign_shared"
        accounts.loc[indices, "_group_id"] = group_id
        if shared_mode == "ip_only":
            accounts.loc[indices, "ip_hash"] = group_configs[group_id]["shared_ips"][0]
        else:
            accounts.loc[indices, "device_hash"] = group_configs[group_id]["shared_device"]

    repeat_indices = list(rng.choice(available_indices, size=65, replace=False))
    reserve(repeat_indices)
    accounts.loc[repeat_indices, "_profile_tag"] = "repeat_violator"
    accounts.loc[repeat_indices, "_purchase_score"] = accounts.loc[repeat_indices, "_purchase_score"] + 0.18
    accounts.loc[repeat_indices, "_discipline_score"] = accounts.loc[repeat_indices, "_discipline_score"] - 0.25
    accounts.loc[repeat_indices, "_risk_score"] = accounts.loc[repeat_indices, "_risk_score"] + 0.30

    elite_indices = list(rng.choice(available_indices, size=80, replace=False))
    reserve(elite_indices)
    accounts.loc[elite_indices, "_profile_tag"] = "elite_legit"
    accounts.loc[elite_indices, "_skill_score"] = accounts.loc[elite_indices, "_skill_score"] + 0.38
    accounts.loc[elite_indices, "_discipline_score"] = accounts.loc[elite_indices, "_discipline_score"] + 0.26
    accounts.loc[elite_indices, "_risk_score"] = accounts.loc[elite_indices, "_risk_score"] - 0.12
    accounts.loc[elite_indices, "_purchase_score"] = accounts.loc[elite_indices, "_purchase_score"] + 0.24

    return accounts, group_configs


def challenge_type_weights(profile_tag: str) -> dict[str, float]:
    weights = CHALLENGE_TYPE_WEIGHTS.copy()
    if profile_tag in {"linked_ring", "sync_ring"}:
        weights["aggressive"] += 0.10
        weights["standard"] += 0.08
    if profile_tag == "payout_ring":
        weights["swing"] += 0.12
        weights["standard"] += 0.06
    if profile_tag == "repeat_violator":
        weights["aggressive"] += 0.09
        weights["evaluation_trial"] += 0.05
    if profile_tag == "elite_legit":
        weights["swing"] += 0.07
        weights["evaluation_trial"] -= 0.06
    return weights


def challenge_count_for_account(account: dict[str, Any], rng: np.random.Generator) -> int:
    if account["kyc_status"] != "verified":
        return 0

    base_prob = float(np.clip(sigmoid(account["_purchase_score"]), 0.18, 0.88))
    if rng.random() > base_prob:
        return 0

    profile = account["_profile_tag"]
    if profile == "repeat_violator":
        return int(rng.integers(3, 6))
    if profile in {"linked_ring", "sync_ring"}:
        return int(rng.integers(1, 3))
    if profile == "payout_ring":
        return int(rng.integers(1, 3))
    if profile == "elite_legit":
        return int(rng.choice([1, 2, 2, 3]))
    if profile == "benign_shared":
        return int(rng.choice([1, 1, 2, 2, 3]))
    return int(rng.choice([1, 1, 1, 2, 2, 3]))


def challenge_status_weights(account: dict[str, Any], challenge_type: str, attempt_number: int) -> dict[str, float]:
    skill = float(account["_skill_score"])
    discipline = float(account["_discipline_score"])
    risk = float(account["_risk_score"])
    profile = str(account["_profile_tag"])

    funded_score = (
        -0.65
        + skill * 1.00
        + discipline * 0.70
        - risk * 0.35
        + CHALLENGE_DIFFICULTY[challenge_type]
        + (0.08 if attempt_number > 1 else 0.0)
    )
    funded_prob = float(np.clip(sigmoid(funded_score), 0.03, 0.82))
    payout_prob = float(np.clip(sigmoid(-0.95 + skill * 0.65 + discipline * 0.22 + risk * 0.10), 0.04, 0.74))

    weights = {
        "failed_phase_1": 0.45 - funded_prob * 0.22,
        "failed_phase_2": 0.25 - funded_prob * 0.08,
        "funded_breached": funded_prob * (0.28 + max(risk, 0) * 0.08),
        "funded_active": funded_prob * (0.45 - payout_prob * 0.10),
        "payout_complete": funded_prob * payout_prob,
    }

    if profile in {"linked_ring", "sync_ring"}:
        weights["payout_complete"] += 0.18
        weights["funded_active"] += 0.08
        weights["failed_phase_1"] -= 0.10
    elif profile == "payout_ring":
        weights["payout_complete"] += 0.24
        weights["funded_active"] += 0.06
        weights["failed_phase_1"] -= 0.08
    elif profile == "repeat_violator":
        weights["failed_phase_1"] += 0.22
        weights["failed_phase_2"] += 0.12
        weights["funded_breached"] += 0.06
        weights["payout_complete"] -= 0.10
    elif profile == "elite_legit":
        weights["payout_complete"] += 0.12
        weights["funded_active"] += 0.10
        weights["failed_phase_1"] -= 0.08

    return weights


def trade_profile_parameters(account: dict[str, Any], challenge_type: str, account_size: int, status: str) -> dict[str, float]:
    skill = float(account["_skill_score"])
    discipline = float(account["_discipline_score"])
    risk = float(account["_risk_score"])
    profile = str(account["_profile_tag"])

    trade_count = 18 + account_size / 10_000 * 2.6 + max(skill, -0.2) * 9 + max(discipline, -0.3) * 4
    risk_pct = 0.55 + risk * 0.28 - discipline * 0.10
    rr = 1.05 + skill * 0.18 + discipline * 0.08
    win_rate = 0.46 + skill * 0.06 + discipline * 0.03 - risk * 0.01
    stability = 0.34 + discipline * 0.08 - risk * 0.04

    if challenge_type == "aggressive":
        risk_pct += 0.18
        stability -= 0.04
    elif challenge_type == "swing":
        rr += 0.12
        trade_count -= 4
        stability += 0.04
    elif challenge_type == "evaluation_trial":
        risk_pct += 0.10
        rr -= 0.06

    if status == "failed_phase_1":
        win_rate -= 0.08
        rr -= 0.08
        risk_pct += 0.12
        stability -= 0.08
    elif status == "failed_phase_2":
        win_rate -= 0.04
        risk_pct += 0.05
        stability -= 0.03
    elif status == "funded_breached":
        risk_pct += 0.14
        stability -= 0.04
    elif status == "payout_complete":
        win_rate += 0.03
        rr += 0.06
        stability += 0.03

    if profile in {"linked_ring", "sync_ring"}:
        win_rate = 0.63 + max(skill, 0) * 0.03
        rr = 1.18 + max(skill, 0) * 0.08
        risk_pct = 0.62 + max(risk, 0) * 0.08
        stability = 0.74
    elif profile == "payout_ring":
        win_rate = 0.67 + max(skill, 0) * 0.03
        rr = 1.24 + max(skill, 0) * 0.08
        risk_pct = 0.56
        stability = 0.82
    elif profile == "repeat_violator":
        win_rate = 0.41 + skill * 0.02
        rr = 0.96 + skill * 0.05
        risk_pct = 1.10 + max(risk, 0) * 0.25
        stability = 0.20
    elif profile == "elite_legit":
        win_rate = 0.65 + max(skill, 0) * 0.04
        rr = 1.28 + max(skill, 0) * 0.06
        risk_pct = 0.48
        stability = 0.76

    return {
        "trade_count_target": int(np.clip(round(trade_count), 8, 85)),
        "risk_pct": float(np.clip(risk_pct, 0.20, 1.80)),
        "rr": float(np.clip(rr, 0.65, 2.30)),
        "win_rate": float(np.clip(win_rate, 0.30, 0.84)),
        "stability": float(np.clip(stability, 0.12, 0.90)),
    }


def build_challenges(
    accounts: pd.DataFrame,
    group_configs: dict[str, dict[str, Any]],
    rng: np.random.Generator,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    challenge_sequence = 1

    for account in accounts.to_dict("records"):
        challenge_count = challenge_count_for_account(account, rng)
        if challenge_count == 0:
            continue

        profile = str(account["_profile_tag"])
        previous_end_date = pd.Timestamp(account["registration_date"]) + pd.Timedelta(days=int(rng.integers(2, 28)))
        if account["_group_id"] in group_configs:
            previous_end_date = group_configs[account["_group_id"]]["base_purchase_date"] + pd.Timedelta(days=int(rng.integers(0, 4)))

        for attempt_number in range(1, challenge_count + 1):
            challenge_type = str(choose_weighted(rng, challenge_type_weights(profile)))
            account_size = int(rng.choice(CHALLENGE_PRODUCTS[challenge_type]))
            purchase_date = previous_end_date if attempt_number == 1 else previous_end_date + pd.Timedelta(days=int(rng.integers(3, 18)))
            purchase_date = pd.Timestamp(purchase_date)

            status = str(choose_weighted(rng, challenge_status_weights(account, challenge_type, attempt_number)))
            if status == "failed_phase_1":
                funded_at = pd.NaT
                end_date = purchase_date + pd.Timedelta(days=int(rng.integers(6, 17)))
            elif status == "failed_phase_2":
                funded_at = pd.NaT
                end_date = purchase_date + pd.Timedelta(days=int(rng.integers(18, 34)))
            else:
                funded_at = purchase_date + pd.Timedelta(days=int(rng.integers(16, 35)))
                if profile == "payout_ring":
                    funded_at = purchase_date + pd.Timedelta(days=int(rng.integers(12, 23)))
                end_date = funded_at + pd.Timedelta(days=int(rng.integers(12, 55)))
                if status == "payout_complete" and profile in {"linked_ring", "sync_ring", "payout_ring"}:
                    end_date = funded_at + pd.Timedelta(days=int(rng.integers(5, 18)))

            params = trade_profile_parameters(account, challenge_type, account_size, status)
            records.append(
                {
                    "challenge_id": f"CH{challenge_sequence:06d}",
                    "account_id": account["account_id"],
                    "challenge_type": challenge_type,
                    "purchase_date": purchase_date,
                    "account_size": account_size,
                    "status": status,
                    "funded_at": funded_at,
                    "_end_date": end_date,
                    "_challenge_index": attempt_number,
                    "_group_id": account["_group_id"],
                    "_profile_tag": profile,
                    "_trade_count_target": params["trade_count_target"],
                    "_risk_pct": params["risk_pct"],
                    "_rr": params["rr"],
                    "_win_rate": params["win_rate"],
                    "_stability": params["stability"],
                }
            )
            challenge_sequence += 1
            previous_end_date = end_date

    return pd.DataFrame(records).sort_values(["purchase_date", "challenge_id"]).reset_index(drop=True)


def build_trade_templates(challenges: pd.DataFrame, group_configs: dict[str, dict[str, Any]], rng: np.random.Generator) -> dict[tuple[str, int], list[dict[str, Any]]]:
    templates: dict[tuple[str, int], list[dict[str, Any]]] = {}
    suspicious_rows = challenges.loc[challenges["_profile_tag"].isin(["linked_ring", "sync_ring", "payout_ring"])].copy()
    if suspicious_rows.empty:
        return templates

    grouped = suspicious_rows.groupby(["_group_id", "_challenge_index"], dropna=True)
    for (group_id, challenge_index), frame in grouped:
        if group_id not in group_configs:
            continue
        representative = frame.iloc[0]
        start = pd.Timestamp(representative["purchase_date"]) + pd.Timedelta(hours=8)
        end = pd.Timestamp(representative["_end_date"]) - pd.Timedelta(hours=5)
        if end <= start:
            end = start + pd.Timedelta(days=5)
        days = pd.date_range(start.normalize(), end.normalize(), freq="B")
        trade_count = int(np.clip(representative["_trade_count_target"], 20, 55))
        symbol_pool = group_configs[group_id]["symbol_pool"]
        templates[(str(group_id), int(challenge_index))] = []

        for _ in range(trade_count):
            trade_day = pd.Timestamp(rng.choice(days))
            open_time = trade_day + pd.Timedelta(hours=int(rng.integers(9, 18))) + pd.Timedelta(minutes=int(rng.integers(0, 59)))
            hold_minutes = int(np.clip(rng.normal(60 if representative["challenge_type"] == "swing" else 28, 11), 7, 220))
            templates[(str(group_id), int(challenge_index))].append(
                {
                    "trade_open_time": open_time,
                    "trade_close_time": open_time + pd.Timedelta(minutes=hold_minutes),
                    "symbol": str(rng.choice(symbol_pool)),
                    "direction": str(rng.choice(["buy", "sell"])),
                    "size_multiplier": float(np.clip(rng.normal(1.0, 0.05), 0.82, 1.18)),
                    "sl_multiplier": float(np.clip(rng.normal(1.0, 0.08), 0.75, 1.30)),
                    "tp_multiplier": float(np.clip(rng.normal(1.0, 0.08), 0.75, 1.30)),
                    "pnl_r": float(np.clip(rng.normal(0.26, 0.42 if representative["_profile_tag"] == "linked_ring" else 0.32), -0.55, 1.45)),
                }
            )
    return templates


def generate_normal_trades_for_challenge(challenge: dict[str, Any], rng: np.random.Generator) -> list[dict[str, Any]]:
    start = pd.Timestamp(challenge["purchase_date"]) + pd.Timedelta(hours=8)
    end = pd.Timestamp(challenge["_end_date"]) - pd.Timedelta(hours=4)
    if end <= start:
        end = start + pd.Timedelta(days=5)
    business_days = pd.date_range(start.normalize(), end.normalize(), freq="B")
    trade_count = int(challenge["_trade_count_target"])
    trades: list[dict[str, Any]] = []
    symbol_preferences = list(rng.choice(SYMBOL_UNIVERSE, size=int(rng.integers(3, 6)), replace=False))

    for _ in range(trade_count):
        trade_day = pd.Timestamp(rng.choice(business_days))
        open_time = trade_day + pd.Timedelta(hours=int(rng.integers(9, 19))) + pd.Timedelta(minutes=int(rng.integers(0, 59)))
        hold_mean = 70 if challenge["challenge_type"] == "swing" else 24
        hold_minutes = int(np.clip(rng.normal(hold_mean, hold_mean * 0.35), 5, 260))
        symbol = str(rng.choice(symbol_preferences))
        direction = str(rng.choice(["buy", "sell"]))
        stop_loss = float(np.clip(rng.normal(22 if "USD" in symbol else 46, 9), 6, 110))
        take_profit = float(np.clip(stop_loss * challenge["_rr"] * rng.normal(1.0, 0.12), stop_loss * 0.6, stop_loss * 3.5))
        risk_amount = challenge["account_size"] * challenge["_risk_pct"] / 100
        position_size = float(np.clip(risk_amount / max(stop_loss * 10, 1) * rng.normal(1.0, 0.18), 0.05, 18.0))

        win = rng.random() < challenge["_win_rate"]
        pnl_r = float(np.clip(rng.normal(challenge["_rr"] * 0.55 if win else -0.82, 0.95 - challenge["_stability"] * 0.45), -2.3, 3.2))
        pnl_r = abs(pnl_r) if win else -abs(pnl_r)
        pnl_usd = float(round(risk_amount * pnl_r, 2))
        trades.append(
            {
                "trade_open_time": open_time,
                "trade_close_time": open_time + pd.Timedelta(minutes=hold_minutes),
                "symbol": symbol,
                "direction": direction,
                "position_size": round(position_size, 2),
                "stop_loss_distance": round(stop_loss, 2),
                "take_profit_distance": round(take_profit, 2),
                "pnl_usd": pnl_usd,
                "pnl_r": round(pnl_r, 3),
            }
        )
    return trades


def generate_suspicious_trades_for_challenge(
    challenge: dict[str, Any],
    templates: list[dict[str, Any]],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    risk_amount = challenge["account_size"] * challenge["_risk_pct"] / 100
    trades: list[dict[str, Any]] = []
    for template in templates:
        stop_loss = float(np.clip(24 * template["sl_multiplier"] * rng.normal(1.0, 0.03), 8, 90))
        take_profit = float(np.clip(stop_loss * challenge["_rr"] * template["tp_multiplier"], stop_loss * 0.8, stop_loss * 2.8))
        position_size = float(np.clip(risk_amount / max(stop_loss * 10, 1) * template["size_multiplier"] * rng.normal(1.0, 0.025), 0.06, 16.0))
        pnl_r = float(np.clip(template["pnl_r"] + rng.normal(0.0, 0.05 if challenge["_profile_tag"] == "payout_ring" else 0.08), -1.0, 1.8))
        pnl_usd = float(round(risk_amount * pnl_r, 2))
        jitter_seconds = int(rng.integers(-50, 51))
        open_time = pd.Timestamp(template["trade_open_time"]) + pd.Timedelta(seconds=jitter_seconds)
        close_time = pd.Timestamp(template["trade_close_time"]) + pd.Timedelta(seconds=jitter_seconds)
        trades.append(
            {
                "trade_open_time": open_time,
                "trade_close_time": close_time,
                "symbol": template["symbol"],
                "direction": template["direction"],
                "position_size": round(position_size, 2),
                "stop_loss_distance": round(stop_loss, 2),
                "take_profit_distance": round(take_profit, 2),
                "pnl_usd": pnl_usd,
                "pnl_r": round(pnl_r, 3),
            }
        )
    return trades


def build_trades(
    challenges: pd.DataFrame,
    group_configs: dict[str, dict[str, Any]],
    rng: np.random.Generator,
) -> pd.DataFrame:
    templates = build_trade_templates(challenges, group_configs, rng)
    trade_records: list[dict[str, Any]] = []
    trade_sequence = 1

    for challenge in challenges.to_dict("records"):
        if challenge["_profile_tag"] in {"linked_ring", "sync_ring", "payout_ring"} and challenge["_group_id"] is not None:
            template_key = (str(challenge["_group_id"]), int(challenge["_challenge_index"]))
            if template_key in templates:
                trades = generate_suspicious_trades_for_challenge(challenge, templates[template_key], rng)
            else:
                trades = generate_normal_trades_for_challenge(challenge, rng)
        else:
            trades = generate_normal_trades_for_challenge(challenge, rng)

        for trade in trades:
            trade_records.append(
                {
                    "trade_id": f"TR{trade_sequence:07d}",
                    "account_id": challenge["account_id"],
                    **trade,
                }
            )
            trade_sequence += 1

    return pd.DataFrame(trade_records).sort_values(["trade_open_time", "trade_id"]).reset_index(drop=True)


def build_payouts(challenges: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    payout_records: list[dict[str, Any]] = []
    payout_sequence = 1

    for challenge in challenges.to_dict("records"):
        funded_at = challenge["funded_at"]
        if pd.isna(funded_at):
            continue

        profile = challenge["_profile_tag"]
        funded_at = pd.Timestamp(funded_at)
        payout_count = 0
        if challenge["status"] == "payout_complete":
            payout_count = int(rng.choice([1, 1, 2, 2, 3] if profile in {"linked_ring", "sync_ring", "payout_ring"} else [1, 1, 2]))
        elif challenge["status"] == "funded_active":
            payout_count = int(rng.choice([0, 0, 1, 1]))
        elif challenge["status"] == "funded_breached":
            payout_count = int(rng.choice([0, 0, 1]))

        if payout_count == 0:
            continue

        for payout_number in range(1, payout_count + 1):
            if profile in {"linked_ring", "sync_ring", "payout_ring"}:
                days_after_funding = int(rng.integers(2, 10)) + (payout_number - 1) * int(rng.integers(5, 11))
                status = str(choose_weighted(rng, {"approved": 0.68, "under_review": 0.25, "rejected": 0.07}))
                amount_pct = float(np.clip(rng.normal(0.028, 0.008), 0.010, 0.055))
            elif profile == "elite_legit":
                days_after_funding = int(rng.integers(10, 22)) + (payout_number - 1) * int(rng.integers(18, 30))
                status = str(choose_weighted(rng, {"approved": 0.82, "under_review": 0.11, "rejected": 0.07}))
                amount_pct = float(np.clip(rng.normal(0.020, 0.006), 0.009, 0.040))
            else:
                days_after_funding = int(rng.integers(14, 42)) + (payout_number - 1) * int(rng.integers(21, 35))
                status = str(choose_weighted(rng, {"approved": 0.73, "under_review": 0.14, "rejected": 0.13}))
                amount_pct = float(np.clip(rng.normal(0.017, 0.006), 0.006, 0.038))

            payout_records.append(
                {
                    "payout_id": f"PO{payout_sequence:06d}",
                    "account_id": challenge["account_id"],
                    "payout_requested_at": funded_at + pd.Timedelta(days=days_after_funding),
                    "payout_amount_usd": round(challenge["account_size"] * amount_pct, 2),
                    "payout_status": status,
                }
            )
            payout_sequence += 1

    return pd.DataFrame(payout_records).sort_values(["payout_requested_at", "payout_id"]).reset_index(drop=True)


def build_login_activity(
    accounts: pd.DataFrame,
    challenges: pd.DataFrame,
    group_configs: dict[str, dict[str, Any]],
    rng: np.random.Generator,
) -> pd.DataFrame:
    last_activity = (
        challenges.groupby("account_id")["_end_date"].max().rename("last_activity_at")
        if not challenges.empty
        else pd.Series(dtype="datetime64[ns]")
    )
    login_records: list[dict[str, Any]] = []

    for account in accounts.to_dict("records"):
        registration_date = pd.Timestamp(account["registration_date"])
        end_time = pd.Timestamp(last_activity.get(account["account_id"], registration_date + pd.Timedelta(days=40)))
        login_count = int(rng.integers(4, 15))
        if account["_profile_tag"] in {"linked_ring", "sync_ring", "payout_ring"}:
            login_count = int(rng.integers(10, 24))
        elif account["_profile_tag"] == "repeat_violator":
            login_count = int(rng.integers(8, 18))

        group_config = group_configs.get(account["_group_id"]) if account["_group_id"] in group_configs else None
        country_cities = COUNTRY_CONFIG[account["country"]]["cities"]

        for _ in range(login_count):
            login_time = registration_date + pd.Timedelta(days=int(rng.integers(0, max((end_time - registration_date).days, 2)))) + pd.Timedelta(hours=int(rng.integers(5, 23)))
            login_country = account["country"]
            login_city = str(rng.choice(country_cities))
            ip_hash = account["ip_hash"]
            device_hash = account["device_hash"]

            if group_config and account["_profile_tag"] in {"linked_ring", "sync_ring", "payout_ring"}:
                ip_hash = str(rng.choice(group_config["shared_ips"]))
                device_hash = group_config["shared_device"]
                if rng.random() < 0.28:
                    linked_countries = accounts.loc[accounts["_group_id"] == account["_group_id"], "country"].drop_duplicates().tolist()
                    login_country = str(rng.choice(linked_countries))
                    login_city = str(rng.choice(COUNTRY_CONFIG[login_country]["cities"]))
            elif group_config and account["_profile_tag"] == "benign_shared":
                if group_config["shared_mode"] == "ip_only":
                    ip_hash = group_config["shared_ips"][0]
                else:
                    device_hash = group_config["shared_device"]
            else:
                if rng.random() < 0.08:
                    ip_hash = random_hash("ip", rng)
                if rng.random() < 0.06:
                    device_hash = random_hash("dev", rng)

            login_records.append(
                {
                    "account_id": account["account_id"],
                    "login_time": login_time,
                    "ip_hash": ip_hash,
                    "device_hash": device_hash,
                    "city": login_city,
                    "country": login_country,
                }
            )

    return pd.DataFrame(login_records).sort_values(["login_time", "account_id"]).reset_index(drop=True)


def build_violations(challenges: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    violation_records: list[dict[str, Any]] = []

    for challenge in challenges.to_dict("records"):
        profile = challenge["_profile_tag"]
        status = challenge["status"]
        purchase_date = pd.Timestamp(challenge["purchase_date"])
        end_date = pd.Timestamp(challenge["_end_date"])
        max_violations = 0

        if profile == "repeat_violator":
            max_violations = int(rng.integers(2, 5))
        elif profile in {"linked_ring", "sync_ring"} and rng.random() < 0.38:
            max_violations = int(rng.integers(1, 3))
        elif profile == "payout_ring" and rng.random() < 0.25:
            max_violations = 1
        elif profile == "benign_shared" and rng.random() < 0.10:
            max_violations = 1
        elif status in {"failed_phase_1", "failed_phase_2", "funded_breached"} and rng.random() < 0.22:
            max_violations = 1

        for _ in range(max_violations):
            violation_type_weights = {
                "daily_loss_breach": 0.30,
                "max_drawdown_breach": 0.22,
                "weekend_holding": 0.16,
                "consistency_breach": 0.18,
                "copy_trading_alert": 0.08,
                "vpn_usage_alert": 0.06,
            }
            if profile in {"linked_ring", "sync_ring"}:
                violation_type_weights["copy_trading_alert"] += 0.18
                violation_type_weights["vpn_usage_alert"] += 0.08
            if profile == "payout_ring":
                violation_type_weights["vpn_usage_alert"] += 0.12
                violation_type_weights["copy_trading_alert"] += 0.05
            if profile == "benign_shared":
                violation_type_weights["vpn_usage_alert"] += 0.08
            violation_type = str(choose_weighted(rng, violation_type_weights))
            violation_time = purchase_date + pd.Timedelta(days=int(rng.integers(1, max((end_date - purchase_date).days, 3))))
            violation_records.append(
                {
                    "account_id": challenge["account_id"],
                    "violation_type": violation_type,
                    "violation_time": violation_time,
                }
            )

    return pd.DataFrame(violation_records).sort_values(["violation_time", "account_id"]).reset_index(drop=True)


def validate_data(
    accounts: pd.DataFrame,
    challenges: pd.DataFrame,
    trades: pd.DataFrame,
    payouts: pd.DataFrame,
    login_activity: pd.DataFrame,
    violations: pd.DataFrame,
) -> None:
    assert accounts["account_id"].is_unique, "Accounts must be unique."
    assert challenges["challenge_id"].is_unique, "Challenges must be unique."
    assert trades["trade_id"].is_unique, "Trades must be unique."
    assert payouts["payout_id"].is_unique if not payouts.empty else True, "Payout ids must be unique."
    assert set(challenges["account_id"]).issubset(set(accounts["account_id"])), "Challenges must map to accounts."
    assert set(trades["account_id"]).issubset(set(accounts["account_id"])), "Trades must map to accounts."
    assert set(payouts["account_id"]).issubset(set(accounts["account_id"])) if not payouts.empty else True, "Payouts must map to accounts."
    assert set(login_activity["account_id"]).issubset(set(accounts["account_id"])), "Login activity must map to accounts."
    assert set(violations["account_id"]).issubset(set(accounts["account_id"])) if not violations.empty else True, "Violations must map to accounts."


def generate_case_data(seed: int = RANDOM_SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    accounts_internal = build_accounts(rng)
    accounts_internal, group_configs = assign_clusters(accounts_internal, rng)
    challenges_internal = build_challenges(accounts_internal, group_configs, rng)
    trades = build_trades(challenges_internal, group_configs, rng)
    payouts = build_payouts(challenges_internal, rng)
    login_activity = build_login_activity(accounts_internal, challenges_internal, group_configs, rng)
    violations = build_violations(challenges_internal, rng)

    accounts_public = accounts_internal.drop(columns=[column for column in accounts_internal.columns if column.startswith("_")]).copy()
    challenges_public = challenges_internal[
        ["challenge_id", "account_id", "challenge_type", "purchase_date", "account_size", "status", "funded_at"]
    ].copy()

    validate_data(accounts_public, challenges_public, trades, payouts, login_activity, violations)

    return {
        "accounts": accounts_public,
        "challenges": challenges_public,
        "trades": trades,
        "payouts": payouts,
        "login_activity": login_activity,
        "violations": violations,
    }


def save_case_data(data_frames: dict[str, pd.DataFrame]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in data_frames.items():
        frame.to_csv(DATA_DIR / f"{name}.csv", index=False)


def main() -> None:
    data_frames = generate_case_data()
    save_case_data(data_frames)


if __name__ == "__main__":
    main()
