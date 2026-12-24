"""HomeWorth Price Estimator: a leakage-safe house price pipeline."""

import json

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

AGE_BINS = [-np.inf, 15, 35, np.inf]
AGE_LABELS = ["new", "mid", "old"]
LAT_BINS = [-np.inf, 34.5, 37.5, np.inf]
LAT_LABELS = ["south", "central", "north"]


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


def add_rule_columns(df):
    """Return a copy of df with two rule-based columns."""
    df = df.copy()
    df["house_age_group"] = pd.cut(df["HouseAge"], bins=AGE_BINS, labels=AGE_LABELS, right=True)
    df["lat_zone"] = pd.cut(df["Latitude"], bins=LAT_BINS, labels=LAT_LABELS, right=False)
    return df


def check_rule_boundaries():
    """Print the groups of values exactly on and next to each boundary."""
    edges = pd.DataFrame({
        "HouseAge": [15, 16, 35, 36],
        "Latitude": [34.49, 34.5, 37.49, 37.5],
    })
    print(add_rule_columns(edges))


def add_simulated_gaps(df, seed, fraction=0.03):
    # SIMULATED gaps for practice only: the original data has no missing values.
    df = df.copy()
    rng = np.random.default_rng(seed)
    n_missing = round(fraction * len(df))
    bedrm_rows = df.index[rng.choice(len(df), size=n_missing, replace=False)]
    df.loc[bedrm_rows, "AveBedrms"] = np.nan
    zone_rows = df.index[rng.choice(len(df), size=n_missing, replace=False)]
    df["lat_zone"] = df["lat_zone"].astype(object)
    df.loc[zone_rows, "lat_zone"] = np.nan
    return df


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

    df = add_rule_columns(df)
    check_rule_boundaries()

    near = df["Latitude"].between(34.48, 34.52) | df["Latitude"].between(37.48, 37.52)
    print("Rows near the boundaries:")
    print(df.loc[near, ["Latitude", "lat_zone"]].drop_duplicates().sort_values("Latitude"))
    print(df["house_age_group"].value_counts(sort=False))
    print(df["lat_zone"].value_counts(sort=False))

    df = add_simulated_gaps(df, seed=config["seed"])
    missing = df[["AveBedrms", "lat_zone"]].isna().sum()
    print("Missing values:")
    print(missing)
    print("Missing %:")
    print((missing / len(df) * 100).round(2))


if __name__ == "__main__":
    main()
