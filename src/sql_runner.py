from __future__ import annotations

import duckdb
import pandas as pd

from src.config import DATA_DIR, DB_PATH, OUTPUT_DIR, SQL_DIR


TABLE_FILES = {
    "accounts": DATA_DIR / "accounts.csv",
    "challenges": DATA_DIR / "challenges.csv",
    "trades": DATA_DIR / "trades.csv",
    "payouts": DATA_DIR / "payouts.csv",
    "login_activity": DATA_DIR / "login_activity.csv",
    "violations": DATA_DIR / "violations.csv",
}

QUERY_OUTPUTS = {
    "01_accounts_sharing_devices_or_ips.sql": "accounts_sharing_devices_or_ips.csv",
    "02_suspicious_payout_patterns.sql": "suspicious_payout_patterns.csv",
    "03_repeated_violators.sql": "repeated_violators.csv",
    "04_unusual_performance_distributions.sql": "unusual_performance_distributions.csv",
    "05_candidate_linked_account_groups.sql": "candidate_linked_account_groups.csv",
    "06_channel_risk_breakdown.sql": "channel_risk_breakdown.csv",
}


def build_warehouse() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(DB_PATH.as_posix())
    try:
        for table_name, file_path in TABLE_FILES.items():
            connection.execute(
                f"""
                CREATE OR REPLACE TABLE {table_name} AS
                SELECT *
                FROM read_csv_auto('{file_path.as_posix()}', HEADER = TRUE);
                """
            )
    finally:
        connection.close()


def run_sql_queries() -> dict[str, pd.DataFrame]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, pd.DataFrame] = {}
    connection = duckdb.connect(DB_PATH.as_posix(), read_only=False)
    try:
        for sql_file, output_name in QUERY_OUTPUTS.items():
            query = (SQL_DIR / sql_file).read_text()
            frame = connection.execute(query).df()
            frame.to_csv(OUTPUT_DIR / output_name, index=False)
            results[output_name] = frame
    finally:
        connection.close()
    return results


def main() -> None:
    build_warehouse()
    run_sql_queries()


if __name__ == "__main__":
    main()
