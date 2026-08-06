import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def train_medium_df() -> pd.DataFrame:
    return pd.read_csv(FIXTURES / "train_medium.csv")


@pytest.fixture(scope="session")
def train_medium_result(train_medium_df):
    from src.modeling.train import run_training
    return run_training(train_medium_df.copy())
