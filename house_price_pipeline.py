"""HomeWorth Price Estimator: a leakage-safe house price pipeline."""

import json

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_config(path="config.json"):
    """Read every setting from config.json."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed):
    """Fix NumPy's random generator so every run gives the same numbers."""
    np.random.seed(seed)


def load_data():
    housing = fetch_california_housing(as_frame=True)
    return housing.frame


def main():
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    config = load_config()
    set_seed(config["seed"])
    print("Config:", config)
    df = load_data()
    print("Shape:", df.shape)
    print(df.head())
    print(df.describe().round(2))

    target_max = df["MedHouseVal"].max()
    n_at_max = (df["MedHouseVal"] == target_max).sum()
    print("Max MedHouseVal:", target_max)
    print("Rows at the max:", n_at_max)


if __name__ == "__main__":
    main()
