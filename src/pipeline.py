from __future__ import annotations

from src.anomaly_detection import run_anomaly_detection
from src.config import DATA_DIR, DB_PATH, OUTPUT_DIR
from src.data_generation import generate_case_data, save_case_data
from src.reporting import create_reporting_outputs
from src.sql_runner import build_warehouse, run_sql_queries


def run_pipeline() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data_frames = generate_case_data()
    save_case_data(data_frames)

    if DB_PATH.exists():
        DB_PATH.unlink()

    build_warehouse()
    run_sql_queries()
    run_anomaly_detection()
    create_reporting_outputs()


def main() -> None:
    run_pipeline()


if __name__ == "__main__":
    main()
