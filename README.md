# HomeWorth Price Estimator

A leakage-safe scikit-learn pipeline that estimates the median house value of a California district and proves it beats a simple baseline.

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

- [ ] Test RMSE at least 20% lower than the baseline on the same test set
- [ ] Test set used exactly once, at the end
- [ ] Every fitted step inside one Pipeline
- [ ] Two runs print identical metrics
- [ ] Reloaded model gives identical predictions

## 3. Repository plan

```text
homeworth/
  house_price_pipeline.py   # the whole experiment
  config.json               # every setting: seed, split, grid
  check_model.py            # reloads the model, checks predictions
  requirements.txt          # pinned packages
  README.md                 # this file
  runs/<run_name>/          # model, metrics.json, residual plot PNG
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

## 7. Leakage demonstration

`leakage_demo()` in `house_price_pipeline.py` fits the imputer and the scaler on all rows, then compares the CV RMSE with the same steps inside a Pipeline.
Columns, Ridge alpha and folds are the same in both versions. Only where the imputer and the scaler are fitted changes.

| Version | CV RMSE (x $100,000) | Dollars |
|---|---|---|
| Leaky (fitted on all rows) | 0.7651 | $76,515 |
| Safe (fitted inside the Pipeline) | 0.7650 | $76,500 |
| Gap (safe - leaky) | -0.0001 | $-15 |

The gap is tiny here. We still trust the safe number: nothing from outside the training folds was used to get it. Other steps, such as feature selection before the split, can leak much more.

## 8. Error analysis

Computed from out-of-fold predictions on the 16,512 training rows only. The test set is not used here.

Residual = actual - predicted, in dollars. A positive bias means the model under-predicts.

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

Finding: the weakest lat_zone is 'missing', with an MAE of $62,576.
On average the model over-predicts this segment by $25,762.
It has n = 484 training rows, which is large enough to trust.

price_band is built from the target for this analysis only. It is never a model feature.

## 9. Predict a new district

Run the demo after `python house_price_pipeline.py` has saved the model:

```bash
python -c "from house_price_pipeline import demo_incomplete_row; demo_incomplete_row()"
```

The row must follow these rules:

- Every feature column is there, with the same name.
- An unknown value is `np.nan`. Never drop the column.
- An unseen category becomes all zeros.

These predictions need a human review before any decision.