# HomeWorth Price Estimator

A leakage-safe scikit-learn pipeline that estimates the median house value of a California district and proves it beats a simple baseline.

It estimates 1990 district medians: a practice model, not a pricing tool.

## 1. Problem framing

| Question | Answer |
|---|---|
| Target | The median house value of a district (MedHouseVal) |
| Unit of analysis | One district (one census block group), not one house |
| Features | MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude, house_age_group, lat_zone |
| Success metric | RMSE in dollars (value x 100,000), lower is better. Supporting: MAE and R-squared |
| Target unit | Units of $100,000, so 2.5 = $250,000 |
| Baseline | Mean of the training target (DummyRegressor) |

> Note: any price band is built from the target for error analysis only. It is never a feature.

## 2. Acceptance checklist

- [x] Test RMSE at least 20% lower than the baseline on the same test set. Evidence: final_test prints $114,486 -> $73,449 (35.8% lower), saved in metrics.json
- [x] Test set used exactly once, at the end. Evidence: only final_test receives X_test
- [x] Every fitted step inside one Pipeline. Evidence: leakage audit, section 12
- [x] Two runs print identical metrics. Evidence: fresh clone + fresh venv = same numbers as this README
- [x] Reloaded model gives identical predictions. Evidence: check_model.py prints True

## 3. Project structure

```text
homeworth/
  house_price_pipeline.py   # the whole experiment
  config.json               # every setting: seed, split, grid
  check_model.py            # reloads the model, checks predictions
  requirements.txt          # pinned packages
  README.md                 # this file
  residuals_vs_predicted.png  # residual plot (section 11)
  runs/<run_name>/          # one folder per run
    model.joblib            # the fitted Pipeline
    metrics.json            # config, CV and test metrics
```

## 4. Build order

1. load_data
2. add_rule_columns
3. add_simulated_gaps
4. split_data
5. baseline
6. build_pipeline
7. compare_models
8. tune_model
9. analyse_errors
10. final_test
11. save_run

## 5. Main decisions

- RMSE is in the target's units: x 100,000 gives dollars.
- Split first: the test set is set aside before anything learns from data.
- Every learning step lives inside one Pipeline, so cross-validation fits it on training folds only.
- All models are compared on the same KFold folds.
- house_age_group and lat_zone use fixed thresholds we chose, so they are safe before the split.
- The ~3% gaps in AveBedrms and lat_zone are simulated for practice, in random rows; real gaps usually have a cause.

## 6. Setup

```bash
# Windows (PowerShell)
py -m venv .venv
.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# All systems, with (.venv) active
pip install -r requirements.txt
```

Run every script from inside `homeworth/`.

### Run and reproduce

```bash
# Windows, macOS and Linux: the same commands once (.venv) is active
python house_price_pipeline.py   # prints every number in sections 7 to 9
python house_price_pipeline.py   # run it again: the numbers must be identical
python check_model.py            # reloads the saved model, checks predictions
```

### Predict a new district

Run the demo after `python house_price_pipeline.py` has saved the model:

```bash
python -c "from house_price_pipeline import demo_incomplete_row; demo_incomplete_row()"
```

The row must follow these rules:

- Every feature column is there, with the same name.
- An unknown value is `np.nan`. Never drop the column.
- An unseen category becomes all zeros.

These predictions need a human review before any decision.

Every number below was copied from a fresh run of `house_price_pipeline.py`.

## 7. Results (5-fold CV on the training set)

All models are scored on the same 5 KFold folds (shuffle=True, random_state = seed from config.json).
RMSE is in dollars: the target x 100,000.
Spread = standard deviation of the RMSE across the 5 folds.

| Model | Mean CV RMSE | Spread (std) |
|---|---|---|
| Baseline: DummyRegressor (mean) | $115,617 | $1,216 |
| Ridge | $72,345 | $2,386 |
| Ridge + PolynomialFeatures (degree 2) | $124,411 | $104,986 |

## 8. Tuning (GridSearchCV over the whole Pipeline)

- Grid: model__alpha in [0.01, 0.1, 1, 10, 100, 1000], prep__num__poly__degree in [1, 2], on the same 5 folds
- best_params_: {'model__alpha': 10, 'prep__num__poly__degree': 1}
- Best CV RMSE: $72,345
- Edge check: alpha 10 is inside the grid, not at either edge, so the range was wide enough.

## 9. Final test (test set used once)

| Model | Test RMSE |
|---|---|
| Baseline: DummyRegressor (mean) | $114,486 |
| Tuned Ridge (alpha 10, degree 1) | $73,449 |

Improvement: (114,486 - 73,449) / 114,486 = 35.8% (target: at least 20%).
RMSE was recomputed by hand with NumPy and matches the script.

## 10. Leakage demonstration

`leakage_demo()` in `house_price_pipeline.py` fits the imputer and the scaler on all rows, then compares the CV RMSE with the same steps inside a Pipeline.
Columns, Ridge alpha and folds are the same in both versions. Only where the imputer and the scaler are fitted changes.

| Version | CV RMSE (x $100,000) | Dollars |
|---|---|---|
| Leaky (fitted on all rows) | 0.7651 | $76,515 |
| Safe (fitted inside the Pipeline) | 0.7650 | $76,500 |
| Gap (safe - leaky) | -0.0001 | $-15 |

The gap is small ($15) because the imputer and the scaler learn only a median, a mean and a standard deviation per column, and these barely change when more rows are added. The leaky number is still not honest: validation and test rows helped fit them. Steps that learn more from the data can open a much larger gap. Only the safe number is reported.

## 11. Error analysis

Computed from out-of-fold predictions on the 16,512 training rows only. The test set is not used here.

Residual = actual - predicted, in dollars. A positive bias means the model under-predicts.

![Residuals versus predicted](residuals_vs_predicted.png)

### Errors by lat_zone

```text
             n  MAE_usd  bias_usd trust
lat_zone                               
missing    484  62576.0  -25762.0    ok
south     8459  54987.0    1500.0    ok
north     4800  51740.0      76.0    ok
central   2769  45869.0     -62.0    ok
```

### Finding

Exploratory, from training out-of-fold errors only:
- The weakest lat_zone is 'missing', with an MAE of $62,576 (n = 484): the model over-predicts it by $25,762 on average.
- The largest errors are districts at the target cap of $500,001 (786 training rows): the model under-predicts them by $110,238 on average.
- To validate next: compare errors by price_band with and without the capped rows.

price_band is built from the target for this analysis only. It is never a model feature.

## 12. Leakage audit

| Learning step | Where it is fitted | Evidence |
|---|---|---|
| SimpleImputer | Inside the Pipeline | The printed Pipeline shows it in the prep step; cross_val_score and GridSearchCV receive the whole Pipeline |
| StandardScaler | Inside the Pipeline | Scaler mean_ [MedInc] 3.880754 = X_train mean, not the all-rows mean (3.870671) |
| OneHotEncoder | Inside the Pipeline (prep step) | Categories are learned in fit; handle_unknown='ignore' lets the incomplete-row helper predict an unseen category |
| OrdinalEncoder | Inside the Pipeline (prep step) | Fixed order new, mid, old in the printed Pipeline |
| PolynomialFeatures | Inside the Pipeline (prep step) | Step name poly in the printed Pipeline |
| Ridge | Last Pipeline step (model) | Fitted only through Pipeline.fit |
| GridSearchCV | Training set only, same 5 folds | Grid names use step__parameter (model__alpha), so the whole Pipeline is refitted in every fold |
| Test set | Used once, in section 9 | main() gives X_test only to final_test, after tuning |

## 13. Limitations

- Data from the 1990 US census: the model estimates 1990 district medians, not today's prices.
- One row is a district (census block group), not an individual house.
- The target is capped at $500,001, so the model cannot learn values above it.
- The missing values (about 3%) are simulated with a seeded generator, not real gaps.
- One simple model family: Ridge regression (tuning chose degree 1, so no polynomial features).
- No deployment, monitoring or retraining: a practice model run from scripts.

## 14. AI review log

- Suggestion: set model__alpha to 1000, because some features are strongly correlated.
- Assistant: ChatGPT, given this project's code only (no data, no private files)
- Question: the six-question leakage checklist, then "suggest one change that could lower the CV RMSE"
- Checklist answers: every quoted line was checked; the "no" to 1 and 2 points at the leakage demo and a shape check, not the final model (section 12)
- ChatGPT suggested a Random Forest: testable, but not tested yet. Tested here: a larger alpha, a common suggestion
- Test: current pipeline vs model__alpha=1000, same 5 KFold folds (shuffle, seed from config.json), training set only, RMSE in dollars
- Rule, written before the run: accept only if the mean CV RMSE drops by more than the current fold-to-fold standard deviation
- Any suggestion that touches the test set is rejected without a run: the test set is used once, in section 9
- Results, copied from the output of `python house_price_pipeline.py`:

| Pipeline | model__alpha | CV RMSE mean | CV RMSE std |
|---|---|---|---|
| Current | 10 | $72,345 | $2,389 |
| AI suggestion | 1000 | $74,495 | $1,690 |

Decision: REJECT (gain $-2,150, spread $2,389)
