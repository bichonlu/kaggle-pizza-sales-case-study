# Pizza Sales — Staffing & Labor Planning

Analyzing one year of pizza restaurant transactions to produce actionable staffing recommendations.

## Source of Truth

The Jupyter notebook [`notebooks/staffing_analysis.ipynb`](notebooks/staffing_analysis.ipynb) is the primary deliverable. All analysis, modeling decisions, and interpretation in the notebook are human-authored. (~3hr)

Everything else in this repository — the `src/` pipeline, `reports/`, and `tests/` — is derived from that notebook and extends the same analysis into a reproducible, tested pipeline. These supporting files were built with AI-augmented tooling to demonstrate how the same work scales beyond a single notebook. (~30min)

## Problem

**When should the restaurant schedule more or fewer staff to match demand?**

This analysis forecasts hourly order volume, identifies peak demand windows, and translates predictions into a weekly staffing schedule that a restaurant operations manager can use directly.

## Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install
pip install -e ".[dev]"

# 3. Run the notebook
pip install -e ".[notebook]"
jupyter lab notebooks/staffing_analysis.ipynb

# 4. Run full pipeline
python pipeline.py

# 5. Run tests
pytest tests/ -v
```

## Project Structure

```
├── data/
│   └── raw/                  # Kaggle CSVs (CC0 license)
├── notebooks/
│   ├── staffing_analysis.ipynb  # Primary analysis (human-authored, source of truth)
│   └── artifacts/               # Notebook outputs (plots/ and data/)
├── reports/
│   ├── analysis.md           # Full written analysis (derived from notebook)
│   └── figures/              # Generated plots (from pipeline)
├── src/
│   └── pizza_analysis/
│       ├── __init__.py
│       ├── data.py           # Loading, joining, feature engineering
│       ├── eda.py            # Exploratory analysis & figures
│       └── model.py          # Forecasting models & evaluation
├── tests/
│   ├── test_data.py          # Data pipeline tests
│   ├── test_eda.py           # EDA visualization tests
│   └── test_model.py         # Model & staffing tests
├── pipeline.py
├── pyproject.toml
└── README.md
```

## Approach Summary

1. **Data:** Join 4 relational tables into a flat analysis frame. Engineer temporal features (hour, day-of-week, month) and cyclical Fourier features (sin/cos encoding).
2. **EDA:** Characterize demand patterns — daily, hourly, weekly. Identify peak windows and variability.
3. **Modeling:** Compare 5 approaches (baseline averages, Fourier regression, one-hot regression, random forest, SARIMA + hourly profile) on a temporal train/test split (Jan-Oct train, Nov-Dec test).
4. **Recommendations:** Translate best model's forecasts into a concrete weekly staffing matrix, with sensitivity analysis across throughput assumptions.

## Key Assumptions

See [`reports/analysis.md` Section 3](reports/analysis.md#3-assumptions) for full list. The critical one: staffing throughput is assumed at ~7 orders/staff/hour and needs operator calibration.

## Data

[Pizza Place Sales](https://www.kaggle.com/datasets/mysarahmadbhat/pizza-place-sales/data) (Kaggle, CC0 license). ~49K pizza-level transactions across ~21K orders in 2015. Included in `data/raw/`.