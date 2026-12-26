"""HomeWorth Price Estimator: a leakage-safe house price pipeline."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import sklearn
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    StandardScaler,
)
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.model_selection import train_test_split

TARGET = "MedHouseVal"
NUMERIC_COLS = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                "Population", "AveOccup", "Latitude", "Longitude"]
CATEGORICAL_COLS = ["house_age_group", "lat_zone"]
GEO_COLS = ["lat_zone"]
AGE_COLS = ["house_age_group"]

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


def ai_review(config):
    """Test one AI suggestion against the current pipeline on the same folds."""
    seed = config["seed"]
    set_seed(seed)
    df = load_data()
    df = add_rule_columns(df)
    df = add_simulated_gaps(df, seed)
    X, y = split_features_target(df)
    X_train, _, y_train, _ = split_data(X, y, config)
    cv = KFold(n_splits=config["n_splits"], shuffle=True, random_state=seed)  # shared folds
    current = build_pipeline(seed, alpha=10)  # best alpha from the tuning
    suggested = clone(current).set_params(model__alpha=1000.0)
    current_rmse = -cross_val_score(
        current, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
    ) * 100_000
    suggested_rmse = -cross_val_score(
        suggested, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
    ) * 100_000
    # Decide with the numbers: the gain must beat the fold-to-fold spread.
    gain = current_rmse.mean() - suggested_rmse.mean()
    spread = current_rmse.std()
    decision = "ACCEPT for the next version" if gain > spread else "REJECT"
    print()
    print("| Pipeline | model__alpha | CV RMSE mean | CV RMSE std |")
    print("|---|---|---|---|")
    print(f"| Current | 10 | ${current_rmse.mean():,.0f} | ${current_rmse.std():,.0f} |")
    print(f"| AI suggestion | 1000 | ${suggested_rmse.mean():,.0f} | ${suggested_rmse.std():,.0f} |")
    print()
    print(f"Decision: {decision} (gain ${gain:,.0f}, spread ${spread:,.0f})")


def predict_price(model, row):
    """Predict one district's median house value in dollars."""
    # Caution: no error does not mean a reliable prediction.
    # With missing or unseen values, the model is only guessing.
    X_new = pd.DataFrame([row])
    raw = model.predict(X_new)[0]
    # The target is in units of $100,000, so convert to dollars
    return raw * 100_000


def demo_incomplete_row():
    """Predict a district with a missing value and an unseen zone."""
    config = load_config()
    model_path = Path("runs") / config["run_name"] / "model.joblib"
    model = joblib.load(model_path)
    row = {
        "MedInc": 4.5,
        "HouseAge": 30.0,
        "AveRooms": 5.5,
        "AveBedrms": np.nan,  # unknown value
        "Population": 1200.0,
        "AveOccup": 2.8,
        "Latitude": 38.6,
        "Longitude": -121.5,
    }
    # Same fixed thresholds as in training
    row = add_rule_columns(pd.DataFrame([row])).iloc[0].to_dict()
    row["lat_zone"] = "far_north"  # never seen in training
    price = predict_price(model, row)
    print(f"Predicted value: ${price:,.0f}")


def plain_number(value):
    """Turn a NumPy number into a plain Python int or float."""
    if isinstance(value, (int, np.integer)):
        return int(value)
    return float(value)


def build_metrics(config, search, test_metrics):
    """Collect the settings, results and versions of one run."""
    best = search.best_index_
    folds = [f"split{i}_test_score" for i in range(config["n_splits"])]
    return {
        "run_name": config["run_name"],
        "seed": config["seed"],
        "config": config,
        "best_params": {k: plain_number(v) for k, v in search.best_params_.items()},
        "cv_metrics": {
            "rmse_dollars": float(-search.cv_results_["mean_test_score"][best] * 100_000),
            "rmse_std_dollars": float(search.cv_results_["std_test_score"][best] * 100_000),
        },
        "cv_fold_rmse_dollars": [
            float(-search.cv_results_[c][best] * 100_000) for c in folds
        ],
        "test_metrics": {k: plain_number(v) for k, v in test_metrics.items()},
        "sklearn_version": sklearn.__version__,
    }


def save_run(pipeline, metrics, config):
    """Save the fitted pipeline and its metrics in the run folder."""
    run_dir = Path("runs") / config["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, run_dir / "model.joblib")
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return run_dir


# RULE: X_test and y_test are used once, here, after every decision is made.
def final_test(best_model, X_train, y_train, test_set):
    """Score the baseline and the final model on the test set, once."""
    X_test, y_test = test_set
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)

    results = {}
    for name, model in [("baseline", baseline), ("final model", best_model)]:
        pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        mae = mean_absolute_error(y_test, pred)
        r2 = r2_score(y_test, pred)

        residuals = y_test - pred
        rmse_np = np.sqrt(np.mean(residuals ** 2))
        mae_np = np.mean(np.abs(residuals))
        assert np.isclose(rmse, rmse_np) and np.isclose(mae, mae_np), "Metric check failed"
        results[name] = {"rmse": rmse, "mae": mae, "r2": r2, "rmse_np": rmse_np, "mae_np": mae_np}

    dollars = 100_000
    print()
    print("Final test (one time):")
    print(f"{'model':<12}{'RMSE ($)':>12}{'MAE ($)':>12}{'R2':>8}{'RMSE np ($)':>14}{'MAE np ($)':>13}")
    for name, m in results.items():
        print(f"{name:<12}{m['rmse'] * dollars:>12,.0f}{m['mae'] * dollars:>12,.0f}{m['r2']:>8.3f}"
              f"{m['rmse_np'] * dollars:>14,.0f}{m['mae_np'] * dollars:>13,.0f}")

    base_rmse = results["baseline"]["rmse"]
    model_rmse = results["final model"]["rmse"]
    improvement = (base_rmse - model_rmse) / base_rmse * 100
    threshold = 20  # from the acceptance checklist in README.md
    verdict = "PASS" if improvement >= threshold else "FAIL"
    print(f"Improvement over baseline: {improvement:.1f}% (threshold {threshold}%) -> {verdict}")
    return results["final model"]


def segment_table(analysis, column, min_n=100):
    """n, MAE and bias (mean residual) per segment, in dollars."""
    groups = analysis.groupby(column, observed=True)
    table = pd.DataFrame({
        "n": groups.size(),
        "MAE_usd": groups["abs_error"].mean() * 100_000,
        "bias_usd": groups["residual"].mean() * 100_000,
    })
    table["trust"] = np.where(table["n"] >= min_n, "ok", "small n")
    return table.round(0).sort_values("MAE_usd", ascending=False)


def analyse_segments(X_train, y_train, oof_pred, min_n=100):
    """Segment error tables from out-of-fold residuals, training rows only."""
    analysis = X_train.copy()  # analysis only: X_train itself never changes
    analysis["actual"] = y_train
    analysis["predicted"] = oof_pred
    analysis["lat_zone"] = analysis["lat_zone"].astype("object").fillna("missing")
    analysis["residual"] = analysis["actual"] - analysis["predicted"]
    analysis["abs_error"] = analysis["residual"].abs()

    zone_table = segment_table(analysis, "lat_zone", min_n)
    print()
    print("Errors by lat_zone (out-of-fold, training rows, USD):")
    print(zone_table)
    print("Rows in table:", zone_table["n"].sum(), "| training rows:", len(analysis))
    assert zone_table["n"].sum() == len(analysis), "Segment counts do not add up"

    # Analysis only: built from the actual target, so it is NEVER a model feature.
    band_edges = [0, 1, 2, 3, 4, 5.1]
    band_names = ["under_100k", "100k_200k", "200k_300k", "300k_400k", "400k_plus"]
    analysis["price_band"] = pd.cut(analysis["actual"], bins=band_edges, labels=band_names)
    print()
    print("Errors by price band (analysis only, USD):")
    print(segment_table(analysis, "price_band", min_n))
    assert "price_band" not in X_train.columns, "price_band must never be a feature"

    cap = analysis["actual"].max()
    at_cap = analysis["actual"] == cap
    cap_bias = analysis.loc[at_cap, "residual"].mean() * 100_000
    print()
    print(f"Rows at the cap ({cap}): {at_cap.sum()} of {len(analysis)}")
    print(f"Mean residual at the cap: ${cap_bias:,.0f}")
    print("Capped rows per lat_zone:")
    print(analysis.loc[at_cap, "lat_zone"].value_counts())

    cross = segment_table(analysis, ["lat_zone", "price_band"], min_n)
    print()
    print("Smallest lat_zone x price_band cells:")
    print(cross.sort_values("n").head(5))

    weakest = zone_table.index[0]
    row = zone_table.loc[weakest]
    direction = "under-predicts" if row["bias_usd"] > 0 else "over-predicts"
    trusted = "large enough to trust" if row["n"] >= min_n else "too small to trust"
    print()
    print(f"Finding: the weakest lat_zone is '{weakest}', with an MAE of ${row['MAE_usd']:,.0f}.")
    print(f"On average the model {direction} this segment by ${abs(row['bias_usd']):,.0f}.")
    print(f"It has n = {row['n']:,.0f} training rows, which is {trusted}.")
    return zone_table


def analyse_errors(model, X_train, y_train, cv):
    """Compute out-of-fold residuals on the training set and verify RMSE."""
    oof_pred = cross_val_predict(clone(model), X_train, y_train, cv=cv)
    errors = pd.DataFrame(
        {
            "actual": y_train,
            "predicted": oof_pred,
            # Sign convention: residual = actual - predicted (positive = under-predicted)
            "residual": y_train - oof_pred,
        },
        index=y_train.index,
    )
    print(errors.head())
    rmse_numpy = np.sqrt(np.mean(errors["residual"] ** 2))
    rmse_sklearn = root_mean_squared_error(y_train, oof_pred)
    print(f"Out-of-fold RMSE (NumPy):        {rmse_numpy:.6f}")
    print(f"Out-of-fold RMSE (scikit-learn): {rmse_sklearn:.6f}")
    print(f"Out-of-fold RMSE in dollars:     ${rmse_numpy * 100_000:,.0f}")
    return errors


def plot_residuals(errors, path="residuals_vs_predicted.png"):
    """Save a residuals-versus-predicted scatter plot."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(errors["predicted"], errors["residual"], s=5, alpha=0.3)
    ax.axhline(0, color="red", linewidth=1)
    ax.set_title("Out-of-fold residuals vs predicted value (training set)")
    ax.set_xlabel("Predicted median house value ($100,000)")
    ax.set_ylabel("Residual = actual - predicted ($100,000)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def count_fits(param_grid, n_splits):
    """Combinations in the grid times the number of folds."""
    combinations = 1
    for values in param_grid.values():
        combinations *= len(values)
    return combinations * n_splits


def check_edges(param_grid, best_params):
    """Say if a best value is the first or last value of its range."""
    for name, values in param_grid.items():
        best = best_params[name]
        if len(values) < 3:
            print(f"NOTE: {name}={best}, only {len(values)} values: edge check has no meaning")
        elif best in (values[0], values[-1]):
            print(f"EDGE: {name}={best} is at the edge of {values}: widen the range")
        else:
            print(f"OK: {name}={best} is inside {values}")


def tune_model(pipeline, X_train, y_train, cv, config):
    """Search the whole Pipeline on the training set only."""
    param_grid = config["param_grid"]
    print("Tunable names:", sorted(
        n for n in pipeline.get_params().keys() if n.endswith(("alpha", "degree"))))
    n_fits = count_fits(param_grid, config["n_splits"])
    print("Fits to run:", n_fits)
    print(f"Tuning on {len(X_train)} training rows only")
    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_rmse = -1 * search.best_score_ * 100_000
    print("Best params:", search.best_params_)
    print(f"Best CV RMSE: ${best_rmse:,.0f}")
    check_edges(param_grid, search.best_params_)
    return search


def leakage_demo(config):
    """DELIBERATE MISTAKE FOR TEACHING ONLY.

    Fits the imputer and the scaler on ALL rows before cross-validation,
    then compares the score with the same steps inside a Pipeline.
    It prints the numbers only and returns
    nothing, so no object from here can reach the final model."""
    data = fetch_california_housing(as_frame=True)
    X = data.data
    y = data.target
    # Same idea as the project: about 3% missing values, seeded
    rng = np.random.default_rng(config["seed"])
    X = X.mask(rng.random(X.shape) < 0.03)
    numeric_cols = list(X.columns)

    # Split first
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=config["test_size"], random_state=config["seed"])

    # One shared cv and one Ridge setting for BOTH versions
    cv = KFold(n_splits=config["n_splits"], shuffle=True, random_state=config["seed"])
    alpha = 1.0

    # LEAKY (teaching only): imputer and scaler fitted on ALL rows
    leaky_cols = numeric_cols
    X_all = pd.concat([X_train, X_test])
    imputer = SimpleImputer(strategy="median").fit(X_all[leaky_cols])
    scaler = StandardScaler().fit(imputer.transform(X_all[leaky_cols]))
    X_train_leaky = scaler.transform(imputer.transform(X_train[leaky_cols]))
    leaky_scores = cross_val_score(Ridge(alpha=alpha), X_train_leaky, y_train, cv=cv,
                                   scoring="neg_root_mean_squared_error")
    leaky_rmse = -leaky_scores.mean()

    # SAFE: same columns, same Ridge, same folds, fitted inside a Pipeline
    safe_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=alpha)),
    ])
    safe_scores = cross_val_score(safe_pipe, X_train[numeric_cols], y_train, cv=cv,
                                  scoring="neg_root_mean_squared_error")
    safe_rmse = -safe_scores.mean()

    gap = safe_rmse - leaky_rmse
    print(f"Leakage demo (teaching only): numeric columns, Ridge alpha={alpha}")
    print(f"Leaky CV RMSE: {leaky_rmse:.4f} (about ${leaky_rmse * 100_000:,.0f})")
    print(f"Safe CV RMSE:  {safe_rmse:.4f} (about ${safe_rmse * 100_000:,.0f})")
    print(f"Gap (safe - leaky): {gap:.4f} (about ${gap * 100_000:,.0f})")


def build_pipeline(seed, degree=1, alpha=1.0):
    """Chain the preprocessor and Ridge so every fitted step stays inside one Pipeline."""
    return Pipeline([
        ("prep", build_preprocessor(degree)),
        ("model", Ridge(alpha=alpha, random_state=seed)),
    ])


def compare_models(X_train, y_train, cv, seed):
    """Score every candidate on the same folds."""
    candidates = {
        "Baseline (mean)": DummyRegressor(strategy="mean"),
        "Ridge (degree 1)": build_pipeline(seed, degree=1),
        "Ridge + poly (degree 2)": build_pipeline(seed, degree=2),
    }
    rows = []
    for name, model in candidates.items():
        mean_rmse, std_rmse = cv_rmse(model, X_train, y_train, cv)
        rows.append({"model": name, "mean_rmse": mean_rmse, "std_rmse": std_rmse})
    table = pd.DataFrame(rows).set_index("model")
    table["mean_rmse_usd"] = (table["mean_rmse"] * 100_000).round().astype(int)
    table["std_rmse_usd"] = (table["std_rmse"] * 100_000).round().astype(int)
    return table


def check_scaler_mean(pipe, numeric_cols, X_train, X_all):
    """Compare the MedInc mean stored in the scaler with the training mean."""
    num_branch = pipe.named_steps["prep"].named_transformers_["num"]
    scaler = num_branch.named_steps["scale"]
    idx = numeric_cols.index("MedInc")
    print("Missing MedInc in X_train:", X_train["MedInc"].isna().sum())
    print(f"Scaler mean_ [MedInc]: {scaler.mean_[idx]:.6f}")
    print(f"X_train mean [MedInc]: {X_train['MedInc'].mean():.6f}")
    print(f"All rows mean [MedInc]: {X_all['MedInc'].mean():.6f}")


def check_columns_covered(X):
    """Stop if a column of X is in none of the three lists."""
    covered = set(NUMERIC_COLS + GEO_COLS + AGE_COLS)
    missing = [col for col in X.columns if col not in covered]
    print("Columns not in any list:", missing)
    assert not missing, f"Add these columns to a list: {missing}"


def build_preprocessor(degree=1):
    """One branch per column group: num, geo and age."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                        ("scale", StandardScaler())])
    geo = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    age = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("ordinal", OrdinalEncoder(categories=[["new", "mid", "old"]]))])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_COLS),
        ("geo", geo, GEO_COLS),
        ("age", age, AGE_COLS),
    ], remainder="drop")


def make_cv(config):
    """Return one shared, seeded KFold."""
    n_splits = config["n_splits"]
    seed = config["seed"]
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def cv_rmse(model, X, y, cv):
    """Return the mean and std of the cross-validated RMSE."""
    scores = cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    rmse = -scores
    return rmse.mean(), rmse.std()


def split_features_target(df):
    """Separate y from X."""
    y = df[TARGET]
    X = df.drop(columns=[TARGET])
    assert list(X.columns) == NUMERIC_COLS + CATEGORICAL_COLS, "Unexpected feature columns"
    return X, y


def split_data(X, y, config):
    """Return X_train, X_test, y_train, y_test."""
    return train_test_split(
        X, y, test_size=config["test_size"], random_state=config["seed"]
    )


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
    start = time.perf_counter()
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    config = load_config()
    set_seed(config["seed"])
    print("Run name:", config["run_name"])
    leakage_demo(config)  # teaching demo: prints numbers only
    cv = make_cv(config)
    results = []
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

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y, config)

    # ----- SPLIT LINE -----
    # Nothing below this line may be fitted on X_test.
    # The test set is opened once, in the final test.
    print("X_train:", X_train.shape, "X_test:", X_test.shape)
    print("y_train:", y_train.shape, "y_test:", y_test.shape)
    print("First test rows:", X_test.index[:3].tolist())

    baseline = DummyRegressor(strategy="mean")
    mean_rmse, std_rmse = cv_rmse(baseline, X_train, y_train, cv)
    print(f"Baseline (mean) CV RMSE: {mean_rmse:.3f} +/- {std_rmse:.3f} (x $100,000)")
    print(f"  = about ${mean_rmse * 100_000:,.0f} +/- ${std_rmse * 100_000:,.0f}")
    # Every model reuses the same cv object: same folds, same seed.
    results.append({
        "model": "Baseline (mean)",
        "cv_rmse": mean_rmse,
        "cv_std": std_rmse,
    })

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    Xt_train = preprocessor.transform(X_train)
    print("Transformed train shape:", Xt_train.shape)
    print("Feature names:", list(preprocessor.get_feature_names_out()))
    check_columns_covered(X_train)
    age_order = preprocessor.named_transformers_["age"].named_steps["ordinal"].categories_
    print("Age order:", age_order)
    print("Missing after transform:", np.isnan(Xt_train).sum())

    ridge_pipe = build_pipeline(config["seed"])
    ridge_pipe.fit(X_train, y_train)
    print(ridge_pipe)

    ridge_rmse, ridge_std = cv_rmse(ridge_pipe, X_train, y_train, cv)
    print(f"Ridge pipeline CV RMSE: {ridge_rmse:.4f} (about ${ridge_rmse * 100_000:,.0f})")
    results.append({"model": "Ridge pipeline", "cv_rmse": ridge_rmse, "cv_std": ridge_std})
    check_scaler_mean(ridge_pipe, NUMERIC_COLS, X_train, X)

    table = compare_models(X_train, y_train, cv, config["seed"])
    print(table.round(3).to_string())

    base = table.loc["Baseline (mean)", "mean_rmse"]
    ridge = table.loc["Ridge (degree 1)"]
    poly = table.loc["Ridge + poly (degree 2)"]
    improvement = (base - ridge["mean_rmse"]) / base * 100
    gap = ridge["mean_rmse"] - poly["mean_rmse"]
    spread = max(ridge["std_rmse"], poly["std_rmse"])
    chosen = "Ridge + poly (degree 2)" if gap > spread else "Ridge (degree 1)"
    print(f"Ridge improvement over baseline: {improvement:.1f}%")
    print(f"Gap: {gap:.3f}  Spread: {spread:.3f}  Candidate to tune: {chosen}")

    search = tune_model(ridge_pipe, X_train, y_train, cv, config)
    print(f"Tuned CV RMSE (mean of {config['n_splits']} folds): {-search.best_score_:.4f}")
    errors = analyse_errors(search.best_estimator_, X_train, y_train, cv)
    plot_residuals(errors)
    zone_table = analyse_segments(X_train, y_train, errors["predicted"])

    test_set = (X_test, y_test)
    test_metrics = final_test(search.best_estimator_, X_train, y_train, test_set)

    metrics = build_metrics(config, search, test_metrics)
    run_dir = save_run(search.best_estimator_, metrics, config)
    print("Saved run to:", run_dir)
    for name, value in metrics["cv_metrics"].items():
        print(f"CV {name}: {value:.4f}")
    for name, value in metrics["test_metrics"].items():
        print(f"Test {name}: {value:.4f}")
    print(f"Run time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
    ai_review(load_config())
