from pathlib import Path

import pandas as pd


def test_demo_dataset_has_binary_target_and_features():
    path = Path(__file__).resolve().parents[1] / "heart.csv"
    data = pd.read_csv(path)
    assert "disease" in data.columns
    assert len(data) >= 4
    assert data["disease"].nunique() == 2
    assert len([column for column in data.columns if column != "disease"]) > 0
