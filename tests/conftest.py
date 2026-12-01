import sys
from pathlib import Path

import pandas as pd
import pytest

DAGS_DIR = Path(__file__).resolve().parents[1] / "dags"
sys.path.insert(0, str(DAGS_DIR))

DATA_PATH = DAGS_DIR / "data" / "online_shoppers_intention.csv"


@pytest.fixture
def small_sessions(tmp_path):
    """1,500 real sessions with both history and November/December rows, to keep tests fast."""
    df = pd.read_csv(DATA_PATH)
    sample = pd.concat([df[~df["Month"].isin(["Nov", "Dec"])].sample(1000, random_state=0), df[df["Month"].isin(["Nov", "Dec"])].sample(500, random_state=0)])
    path = tmp_path / "small.csv"
    sample.to_csv(path, index=False)
    return path
