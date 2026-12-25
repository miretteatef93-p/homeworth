"""Reload the saved HomeWorth model and prove its predictions are identical."""

import json
from pathlib import Path

import joblib
import numpy as np
import sklearn

from house_price_pipeline import (
    add_rule_columns,
    add_simulated_gaps,
    build_pipeline,
    load_config,
    load_data,
    set_seed,
    split_data,
    split_features_target,
)


def main():
    config = load_config()
    run_dir = Path("runs") / config["run_name"]
    with open(run_dir / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    saved_model = joblib.load(run_dir / "model.joblib")

    print("Saved scikit-learn version:", metrics["sklearn_version"])
    print("Current scikit-learn version:", sklearn.__version__)
    print("Saved best params:", metrics["best_params"])

    seed = metrics["seed"]
    set_seed(seed)
    df = load_data()
    df = add_rule_columns(df)
    df = add_simulated_gaps(df, seed)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y, metrics["config"])

    fresh_model = build_pipeline(seed)
    fresh_model.set_params(**metrics["best_params"])
    fresh_model.fit(X_train, y_train)

    sample = X_train.head(20)
    saved_pred = saved_model.predict(sample)
    fresh_pred = fresh_model.predict(sample)
    identical = np.array_equal(saved_pred, fresh_pred)
    print("Identical predictions:", identical)


if __name__ == "__main__":
    main()
