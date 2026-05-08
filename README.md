# Bankruptcy Risk Forecasting

This repository contains the reproducible code for a CS439 final project on early-warning bankruptcy risk forecasting for U.S. public companies.

The final project frames bankruptcy prediction as a temporal rare-event screening task. The raw company-level failure label is converted into an event-year target: a failed company is labeled bankrupt only in its final listed fiscal year, while earlier observations for that company remain non-bankrupt/pre-bankruptcy firm-years. Models are evaluated with a time-based split so later years are never used to train models for earlier years.

## Repository Contents

```text
bankruptcy_forecasting/     Reusable data, feature, model, evaluation, and plotting code
scripts/                    Reproduction scripts for training, diagnostics, and report assets
data/.gitkeep               Placeholder for the Kaggle CSV, which is not committed
requirements.txt            Python dependencies
README.md                   Reproduction instructions
```

Generated artifacts, model files, raw data, and processed data are intentionally not tracked. Local copies can live under `tmp/`, `data/`, and `artifacts/`.

## Data

Download the Kaggle dataset:

[US Company Bankruptcy Prediction Dataset](https://www.kaggle.com/datasets/utkarshx27/american-companies-bankruptcy-prediction-dataset)

Place the CSV here:

```text
data/american_bankruptcy.csv
```

The data file is ignored by git because it is an external dataset and should not be pushed into the repository.

## Environment Setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The pipeline uses a fixed default random seed of `439`. The commands below assume the Kaggle CSV is saved as `data/american_bankruptcy.csv`. Use `--data path/to/file.csv` on the training and diagnostics commands if the file is stored somewhere else.

## Reproduce the Report Results

Run these commands from the repository root in this order:

```powershell
python scripts/train_pipeline.py
python scripts/train_pipeline.py --distress-enriched
python scripts/make_report_assets.py
```

The first command runs the full market-wide temporal benchmark. It uses the report defaults: five-year windows, temporal train/validation/test split, train-only preprocessing, 12 selected features, and one non-bankrupt training window per company.

The second command runs the distress-enriched temporal benchmark. It keeps all ultimately failed companies and samples never-failed companies with `alive_company_ratio=0.02`.

The third command builds the final report tables and figures from those two runs.

Optional predictor diagnostics:

```powershell
python scripts/analyze_predictors.py
```

Do not use `--run-name` if you are trying to reproduce the report exactly. The report asset script expects the default run folders shown below.

## Individual Commands

Run the full market-wide temporal benchmark used for the rare-event test:

```powershell
python scripts/train_pipeline.py
```

Run the distress-enriched temporal benchmark used in the report:

```powershell
python scripts/train_pipeline.py --distress-enriched
```

Create the report tables and figures from those two runs:

```powershell
python scripts/make_report_assets.py
```

## Expected Outputs

The main training run writes:

```text
artifacts/runs/early_warning_current/outputs/threshold_metrics.csv
artifacts/runs/early_warning_current/outputs/metrics.csv
artifacts/runs/early_warning_current/outputs/optimal_model.json
artifacts/runs/early_warning_current/outputs/test_predictions.csv
artifacts/runs/early_warning_current/outputs/meta_feature_importance.png
```

The distress-enriched run writes:

```text
artifacts/runs/temporal_balanced_companies_ratio002_practical/outputs/threshold_metrics.csv
artifacts/runs/temporal_balanced_companies_ratio002_practical/outputs/metrics.csv
artifacts/runs/temporal_balanced_companies_ratio002_practical/outputs/test_predictions.csv
artifacts/runs/temporal_balanced_companies_ratio002_practical/outputs/alive_company_sampling_summary.csv
```

The report asset script writes:

```text
artifacts/report/tables/early_warning_top4_high_recall.csv
artifacts/report/tables/early_warning_full_high_recall.csv
artifacts/report/tables/early_warning_practical_screening.csv
artifacts/report/tables/distress_enriched_ratio002_best_f1.csv
artifacts/report/figures/early_warning_top4_high_recall.png
artifacts/report/figures/early_warning_practical_screening.png
artifacts/report/figures/distress_enriched_ratio002_best_f1.png
artifacts/report/figures/meta_feature_importance.png
```

Use `early_warning_full_high_recall.csv` for the full rare-event table. The `early_warning_top4_high_recall.csv` file is used for the four-model comparison figure.

## Reported Results

Full market-wide temporal test set:

- Test windows: `9,851`
- Bankruptcy events: `103`
- Bankruptcy base rate: `1.05%`
- Best ROC-AUC: Random Forest, `0.9308`
- High-recall operating point: Random Forest identifies `92` of `103` bankrupt windows
- Practical watchlist: Random Forest top-5% risk threshold identifies `75` of `103` bankrupt windows

Distress-enriched temporal benchmark:

- Test windows: `247`
- Bankruptcy events: `103`
- Bankruptcy base rate: `41.70%`
- Best F1: Balanced bagged tree, `0.6756`
- Balanced bagged tree precision/recall: `0.6230` / `0.7379`

## Method Summary

1. Load the Kaggle bankruptcy panel.
2. Convert the company-level status label into a leakage-controlled event-year target.
3. Drop `company_name` from model inputs.
4. Engineer liquidity, leverage, profitability, operating-burden, and market-value ratios.
5. Build five-year rolling windows for each company.
6. Convert each base feature into current value, one-year change, five-year change, five-year mean, and five-year volatility.
7. Split by prediction year:
   - train: windows ending from `1999` through `2011`
   - validation: windows ending from `2012` through `2014`
   - test: windows ending from `2015` through `2018`
8. Fit imputation, clipping, scaling, feature selection, and models only on training windows.
9. Tune thresholds on validation and report final metrics on the held-out test years.

## Final Models

The final report compares:

- Altman-style proxy
- Boosted tree
- Random Forest
- Balanced bagged tree ensemble
- F1-weighted probability ensemble
