from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from src.config import OUTPUT_DIR


def load_outputs() -> dict[str, pd.DataFrame]:
    return {
        "accounts": pd.read_csv(OUTPUT_DIR / "account_anomaly_features.csv", low_memory=False),
        "top_accounts": pd.read_csv(OUTPUT_DIR / "top_suspicious_accounts.csv", low_memory=False),
        "top_groups": pd.read_csv(OUTPUT_DIR / "top_suspicious_linked_account_groups.csv", low_memory=False),
        "pair_similarity": pd.read_csv(OUTPUT_DIR / "account_pair_similarity.csv", low_memory=False),
        "shared_artifacts": pd.read_csv(OUTPUT_DIR / "accounts_sharing_devices_or_ips.csv", low_memory=False),
        "suspicious_payouts": pd.read_csv(OUTPUT_DIR / "suspicious_payout_patterns.csv", low_memory=False),
    }


def configure_plot_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.figsize": (12, 7),
            "axes.titlesize": 16,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.facecolor": "#FCFBF8",
            "figure.facecolor": "#FCFBF8",
            "axes.edgecolor": "#D9D5CE",
            "grid.color": "#E8E2D8",
        }
    )


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D9D5CE")
    ax.spines["bottom"].set_color("#D9D5CE")
    ax.grid(axis="y", linestyle="-", alpha=0.7)
    ax.grid(axis="x", visible=False)


def format_currency(value: float) -> str:
    rounded = int(round(value))
    return f"-${abs(rounded):,}" if rounded < 0 else f"${rounded:,}"


def currency_formatter(value: float, _: float) -> str:
    if abs(value) >= 1000:
        return f"${value / 1000:.0f}k"
    return f"${value:.0f}"


def create_score_distribution_chart(accounts: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.hist(accounts["suspicious_score"], bins=32, color="#4C78A8", alpha=0.90, edgecolor="white")
    ax.axvline(60, color="#F4A261", linestyle="--", linewidth=2.0, label="Medium review threshold")
    ax.axvline(75, color="#E45756", linestyle="--", linewidth=2.0, label="High review threshold")
    ax.set_title("Suspicious Score Distribution")
    ax.set_xlabel("Suspicious score")
    ax.set_ylabel("Account count")
    style_axes(ax)
    ax.legend(frameon=True)
    ax.text(
        0.02,
        0.93,
        "Scores are intended for prioritization, not as a stand-alone fraud verdict.",
        transform=ax.transAxes,
        fontsize=9,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FCFBF8", "edgecolor": "#D9D5CE", "alpha": 0.96},
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "suspicious_score_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def create_shared_pattern_chart(accounts: pd.DataFrame) -> None:
    chart = accounts.loc[(accounts["device_peer_accounts"] > 0) | (accounts["ip_peer_accounts"] > 0)].copy()
    chart["bubble_size"] = np.clip(chart["linked_group_size"] * 26, 40, 220)

    fig, ax = plt.subplots(figsize=(12, 7))
    scatter = ax.scatter(
        chart["device_peer_accounts"],
        chart["ip_peer_accounts"],
        c=chart["suspicious_score"],
        s=chart["bubble_size"],
        cmap="YlOrRd",
        alpha=0.76,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_title("Shared Device / IP Patterns vs Suspicious Score")
    ax.set_xlabel("Other accounts sharing device evidence")
    ax.set_ylabel("Other accounts sharing IP evidence")
    style_axes(ax)
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Suspicious score")

    top_labels = chart.sort_values(
        ["suspicious_score", "device_peer_accounts", "ip_peer_accounts"],
        ascending=[False, False, False],
    ).drop_duplicates(["device_peer_accounts", "ip_peer_accounts"]).head(6)
    label_offsets = [(8, 6), (8, -11), (10, 10), (10, -14), (12, 4), (12, -10)]
    for offset, (_, row) in zip(label_offsets, top_labels.iterrows()):
        ax.annotate(
            row["account_id"],
            (row["device_peer_accounts"], row["ip_peer_accounts"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "#FCFBF8", "edgecolor": "none", "alpha": 0.88},
        )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "shared_device_ip_pattern_chart.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def create_payout_anomaly_chart(accounts: pd.DataFrame) -> None:
    chart = accounts.loc[accounts["payout_request_count"] > 0].copy()
    chart["bubble_size"] = np.clip(chart["approved_payout_count"].fillna(0) * 35 + 40, 40, 260)

    fig, ax = plt.subplots(figsize=(12, 7))
    scatter = ax.scatter(
        chart["min_days_to_first_payout"].fillna(999),
        chart["payout_exposure_usd"],
        c=chart["suspicious_score"],
        s=chart["bubble_size"],
        cmap="viridis",
        alpha=0.80,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_title("Payout Anomaly View: Speed to Payout vs Exposure")
    ax.set_xlabel("Days from first funding to first payout request")
    ax.set_ylabel("Payout exposure (USD)")
    ax.yaxis.set_major_formatter(FuncFormatter(currency_formatter))
    style_axes(ax)
    ax.axvline(7, color="#E45756", linewidth=1.8, linestyle="--", alpha=0.9)
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Suspicious score")

    label_offsets = [(6, 6), (6, -12), (8, 10), (8, -14), (10, 4), (10, -10)]
    for offset, (_, row) in zip(label_offsets, chart.sort_values("suspicious_score", ascending=False).head(6).iterrows()):
        ax.annotate(
            row["account_id"],
            (row["min_days_to_first_payout"], row["payout_exposure_usd"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "#FCFBF8", "edgecolor": "none", "alpha": 0.88},
        )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "payout_anomaly_chart.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def create_similarity_heatmap(pair_similarity: pd.DataFrame, top_accounts: pd.DataFrame) -> None:
    top_members = top_accounts["account_id"].head(12).tolist()
    if not top_members:
        return

    matrix = pd.DataFrame(0.0, index=top_members, columns=top_members)
    np.fill_diagonal(matrix.values, 1.0)

    for row in pair_similarity.to_dict("records"):
        account_a = row["account_id_a"]
        account_b = row["account_id_b"]
        if account_a in matrix.index and account_b in matrix.columns:
            matrix.loc[account_a, account_b] = row["pair_similarity_score"]
            matrix.loc[account_b, account_a] = row["pair_similarity_score"]

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(matrix.values, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax.set_title("Pairwise Similarity View for Highest-Risk Accounts")
    ax.set_xticks(np.arange(len(top_members)))
    ax.set_xticklabels(top_members, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(top_members)))
    ax.set_yticklabels(top_members)

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(column, row, f"{matrix.values[row, column]:.2f}", ha="center", va="center", fontsize=7, color="#4A1C11")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D9D5CE")
    ax.spines["bottom"].set_color("#D9D5CE")
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("Pair similarity score")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlation_similarity_view.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def create_component_score_chart(accounts: pd.DataFrame) -> None:
    score_columns = [
        "metadata_linkage_score",
        "similarity_score",
        "payout_anomaly_score",
        "performance_anomaly_score",
        "behavior_risk_score",
    ]
    labels = [
        "Metadata\nlinkage",
        "Behavioral\nsimilarity",
        "Payout\nanomaly",
        "Performance\nanomaly",
        "Behavior\nrisk",
    ]
    priority_order = ["high", "medium", "low"]
    colors = {"high": "#E45756", "medium": "#F4A261", "low": "#4C78A8"}

    component_means = (
        accounts.groupby("manual_review_priority")[score_columns]
        .mean()
        .reindex(priority_order)
    )

    x = np.arange(len(score_columns))
    width = 0.26
    offsets = [-width, 0.0, width]

    fig, ax = plt.subplots(figsize=(13, 7))
    for priority, offset in zip(priority_order, offsets):
        if priority not in component_means.index:
            continue
        values = component_means.loc[priority].values
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            label=priority.capitalize(),
            color=colors[priority],
            alpha=0.88,
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.8,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#333333",
            )

    ax.set_title("Average Component Scores by Review Priority")
    ax.set_ylabel("Average score (0–100)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.legend(title="Priority", frameon=True)
    style_axes(ax)
    ax.text(
        0.02,
        0.96,
        "High-priority accounts score high on both metadata linkage and behavioral similarity.\n"
        "Medium-priority accounts often flag on payout anomaly alone — a distinct risk profile.",
        transform=ax.transAxes,
        fontsize=8.5,
        va="top",
        color="#333333",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FCFBF8", "edgecolor": "#D9D5CE", "alpha": 0.95},
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "component_score_breakdown.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def create_rule_frequency_chart(accounts: pd.DataFrame) -> None:
    rule_columns = [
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
    rule_labels = {
        "rule_shared_device": "Shared device cluster",
        "rule_shared_ip": "Shared IP cluster",
        "rule_fast_payout": "Fast payout",
        "rule_extreme_win_rate": "Extreme win rate",
        "rule_low_return_volatility": "Stable returns",
        "rule_excessive_violations": "Repeat violations",
        "rule_repeat_after_failure": "Repeat after failures",
        "rule_high_similarity": "High behavior similarity",
        "rule_excessive_risk": "Excessive risk",
    }
    trigger_counts = accounts[rule_columns].sum().sort_values()

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh([rule_labels[column] for column in trigger_counts.index], trigger_counts.values, color="#6D597A", alpha=0.92)
    ax.set_title("Rule Trigger Frequency Across Accounts")
    ax.set_xlabel("Triggered account count")
    ax.set_ylabel("")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "rule_trigger_frequency_chart.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_summary(outputs: dict[str, pd.DataFrame]) -> None:
    accounts = outputs["accounts"]
    top_accounts = outputs["top_accounts"]
    top_groups = outputs["top_groups"]
    pair_similarity = outputs["pair_similarity"]
    suspicious_payouts = outputs["suspicious_payouts"]

    high_priority = int((accounts["manual_review_priority"] == "high").sum())
    medium_priority = int((accounts["manual_review_priority"] == "medium").sum())
    linked_high_priority = int(
        accounts.loc[accounts["manual_review_priority"] == "high", "linked_group_size"].gt(1).sum()
    )
    top_account = top_accounts.iloc[0]
    top_group = top_groups.iloc[0] if not top_groups.empty else None
    strongest_pair = pair_similarity.iloc[0] if not pair_similarity.empty else None
    fast_payout_count = int(accounts["rule_fast_payout"].sum())
    repeat_violator_count = int(accounts["rule_excessive_violations"].sum())
    shared_artifact_count = int(accounts["rule_shared_device"].sum() + accounts["rule_shared_ip"].sum())
    total_payout_exposure = float(accounts["payout_exposure_usd"].sum())
    suspicious_payout_exposure = float(accounts.loc[accounts["manual_review_priority"] == "high", "payout_exposure_usd"].sum())

    summary_lines = [
        "# Executive Summary",
        "",
        "- This project frames anomaly detection as **decision support for risk and compliance**, not as a perfect fraud classifier.",
        f"- The framework scores **{len(accounts):,} accounts** and assigns **{high_priority:,} high-priority** and **{medium_priority:,} medium-priority** manual-review cases.",
        f"- **{linked_high_priority:,}** of the high-priority accounts sit inside linked-account groups rather than isolated single-account anomalies.",
        f"- The top flagged account is **{top_account['account_id']}** with a suspicious score of **{top_account['suspicious_score']:.1f}**, driven by: {top_account['flag_reasons']}.",
        f"- Fast payout behavior appears in **{fast_payout_count:,} accounts**, while **{repeat_violator_count:,} accounts** trip the repeated-violation rule.",
        f"- Shared metadata evidence is broad enough to create false-positive risk: **{shared_artifact_count:,} accounts** trip a shared-device or shared-IP rule, which is why the framework layers behavioral similarity and payout patterns on top.",
        f"- Total payout exposure in the dataset is **{format_currency(total_payout_exposure)}**; high-priority accounts account for **{format_currency(suspicious_payout_exposure)}** of that exposure.",
    ]

    if top_group is not None:
        summary_lines.append(
            f"- The most suspicious linked-account group is **{top_group['linked_group_id']}** with **{int(top_group['group_size'])} accounts**, **{top_group['avg_pair_similarity']:.2f}** average pair similarity, and review reason(s): {top_group['group_review_reason']}."
        )
    if strongest_pair is not None:
        summary_lines.append(
            f"- The strongest pairwise linkage is **{strongest_pair['account_id_a']} / {strongest_pair['account_id_b']}** with **{strongest_pair['pair_similarity_score']:.2f}** composite similarity."
        )
    if not suspicious_payouts.empty:
        fastest_payout = suspicious_payouts.sort_values(["days_to_first_payout", "payout_exposure_usd"]).iloc[0]
        summary_lines.append(
            f"- The fastest payout case reaches a payout request in **{int(fastest_payout['days_to_first_payout'])} days** after funding for account **{fastest_payout['account_id']}**."
        )

    summary_lines.extend(
        [
            "",
            "## Manual Review Guidance",
            "",
            "- Treat shared IP or device data as **lead evidence**, not final proof. Benign household, prop-desk, or coworking patterns can look similar in metadata alone.",
            "- Escalate first when linkage evidence and behavioral evidence point in the same direction: shared infrastructure plus synchronized trades, high PnL correlation, or abnormal payout speed.",
            "- Use the suspicious score to sequence investigation queues, but keep analyst notes and case outcomes separate so the framework can be tuned over time.",
        ]
    )

    (OUTPUT_DIR / "summary.md").write_text("\n".join(summary_lines))


def create_reporting_outputs() -> None:
    configure_plot_style()
    outputs = load_outputs()
    create_score_distribution_chart(outputs["accounts"])
    create_shared_pattern_chart(outputs["accounts"])
    create_payout_anomaly_chart(outputs["accounts"])
    create_similarity_heatmap(outputs["pair_similarity"], outputs["top_accounts"])
    create_rule_frequency_chart(outputs["accounts"])
    create_component_score_chart(outputs["accounts"])
    write_summary(outputs)


def main() -> None:
    create_reporting_outputs()


if __name__ == "__main__":
    main()
