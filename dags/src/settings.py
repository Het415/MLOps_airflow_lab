import os
from pathlib import Path

from airflow.sdk import Asset

DAGS_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = DAGS_DIR / "data" / "online_shoppers_intention.csv"
WORK_DIR = Path(os.environ.get("LAB_WORK_DIR", DAGS_DIR.parent / "working_data"))
RESULTS_DIR = Path(os.environ.get("LAB_RESULTS_DIR", DAGS_DIR.parent / "results"))

# Updated by shopper_segmentation, consumed by segment_report
SEGMENTS = Asset("shopper_segments")
