"""Demand forecasting models and staffing recommendations."""

from pathlib import Path
from dataclasses import dataclass
import polars as pl
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import matplotlib.pyplot as plt

from pizza_analysis.data import build_analysis_frame, build_hourly_demand, FIGURES_DIR


# ── Configuration ──

TRAIN_CUTOFF = "2015-10-31"
TARGET = "total_orders"
RANDOM_STATE = 42
FOURIER_FEATURES = [
    "hour_sin1", "hour_cos1", "hour_sin2", "hour_cos2",
    "dow_sin", "dow_cos", "month_sin", "month_cos",
]


@dataclass
class ModelResult:
    name: str
    mae: float
    rmse: float
    predictions: np.ndarray
    actuals: np.ndarray


# ── Train/test splitting ──

def temporal_split(
    df: pl.DataFrame,
    cutoff: str = TRAIN_CUTOFF,
    date_col: str = "date_parsed",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    cutoff_date = pl.Series([cutoff]).str.to_date("%Y-%m-%d").item()
    train = df.filter(pl.col(date_col) <= cutoff_date)
    test = df.filter(pl.col(date_col) > cutoff_date)
    return train, test


def _evaluate(name: str, actuals: np.ndarray, preds: np.ndarray) -> ModelResult:
    return ModelResult(
        name=name,
        mae=mean_absolute_error(actuals, preds),
        rmse=root_mean_squared_error(actuals, preds),
        predictions=preds,
        actuals=actuals,
    )


# ── Baseline model ──

def baseline_predict(train: pl.DataFrame, test: pl.DataFrame) -> ModelResult:
    avgs = (
        train.group_by(["day_of_week", "hour"])
        .agg(pl.col(TARGET).mean().alias("predicted"))
    )
    merged = test.join(avgs, on=["day_of_week", "hour"], how="left")
    preds = merged["predicted"].fill_null(0).to_numpy()
    actuals = merged[TARGET].to_numpy()
    return _evaluate("Baseline (DOW x Hour Avg)", actuals, preds)


# ── Regression models ──

def regression_predict_fourier(train: pl.DataFrame, test: pl.DataFrame) -> ModelResult:
    X_train = train.select(FOURIER_FEATURES).to_numpy()
    y_train = train[TARGET].to_numpy()
    X_test = test.select(FOURIER_FEATURES).to_numpy()
    y_test = test[TARGET].to_numpy()

    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    preds = np.maximum(model.predict(X_test), 0)
    return _evaluate("Regression (Fourier)", y_test, preds)


def regression_predict_onehot(train: pl.DataFrame, test: pl.DataFrame) -> ModelResult:
    def make_onehot(df):
        return pd.get_dummies(
            df.select("hour", "day_of_week", "month").to_pandas(),
            columns=["hour", "day_of_week", "month"],
            dtype=float,
        )

    X_train = make_onehot(train)
    X_test = make_onehot(test)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    y_train = train[TARGET].to_numpy()
    y_test = test[TARGET].to_numpy()

    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    preds = np.maximum(model.predict(X_test), 0)
    return _evaluate("Regression (One-Hot)", y_test, preds)


def random_forest_predict(train: pl.DataFrame, test: pl.DataFrame) -> ModelResult:
    def make_features(df):
        base = df.select(FOURIER_FEATURES + ["is_weekend"]).to_pandas()
        base["is_weekend"] = base["is_weekend"].astype(float)
        oh = pd.get_dummies(
            df.select("hour", "day_of_week").to_pandas(),
            columns=["hour", "day_of_week"],
            dtype=float,
        )
        return pd.concat([base, oh], axis=1)

    X_train = make_features(train)
    X_test = make_features(test)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

    y_train = train[TARGET].to_numpy()
    y_test = test[TARGET].to_numpy()

    model = RandomForestRegressor(
        n_estimators=200, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return _evaluate("Random Forest", y_test, preds)


# ── SARIMA ──

def _fill_daily_gaps(daily: pl.DataFrame) -> pl.DataFrame:
    """Fill missing dates with day-of-week mean so SARIMA sees a continuous series."""
    all_dates = pl.date_range(
        daily["date_parsed"].min(), daily["date_parsed"].max(), eager=True,
    ).cast(pl.Date).alias("date_parsed").to_frame()
    all_dates = all_dates.with_columns(
        pl.col("date_parsed").dt.weekday().alias("dow"),
    )
    dow_means = (
        daily.with_columns(pl.col("date_parsed").dt.weekday().alias("dow"))
        .group_by("dow").agg(pl.col(TARGET).mean().alias("dow_mean"))
    )
    filled = (
        all_dates.join(daily, on="date_parsed", how="left")
        .join(dow_means, on="dow", how="left")
        .with_columns(
            pl.col(TARGET).fill_null(pl.col("dow_mean")).alias(TARGET),
        )
        .drop("dow", "dow_mean")
        .sort("date_parsed")
    )
    return filled


def sarima_daily_predict(train: pl.DataFrame, test: pl.DataFrame) -> ModelResult:
    import pmdarima as pm

    # Aggregate to daily and fill gaps so weekly seasonality stays aligned
    train_daily = train.group_by("date_parsed").agg(pl.col(TARGET).sum()).sort("date_parsed")
    train_daily = _fill_daily_gaps(train_daily)

    test_daily = test.group_by("date_parsed").agg(pl.col(TARGET).sum()).sort("date_parsed")
    test_daily = _fill_daily_gaps(test_daily)

    y_train_daily = train_daily[TARGET].to_numpy().astype(float)

    model = pm.auto_arima(
        y_train_daily,
        seasonal=True, m=7,
        suppress_warnings=True, stepwise=True,
        max_p=3, max_q=3, max_P=2, max_Q=2,
    )

    daily_forecast = np.maximum(model.predict(n_periods=test_daily.shape[0]), 0)
    date_forecast_map = dict(zip(test_daily["date_parsed"].to_list(), daily_forecast))

    # Hourly distribution profile from training data
    profile = (
        train.group_by(["day_of_week", "hour"])
        .agg(pl.col(TARGET).mean().alias("mean_orders"))
    )
    dow_totals = profile.group_by("day_of_week").agg(pl.col("mean_orders").sum().alias("dow_total"))
    profile = profile.join(dow_totals, on="day_of_week").with_columns(
        (pl.col("mean_orders") / pl.col("dow_total")).alias("hour_frac")
    )
    profile_dict = {
        (r["day_of_week"], r["hour"]): r["hour_frac"]
        for r in profile.iter_rows(named=True)
    }

    # Distribute daily forecasts to hourly
    dates = test["date_parsed"].to_list()
    dows = test["day_of_week"].to_list()
    hours = test["hour"].to_list()
    preds = np.array([
        date_forecast_map.get(dates[i], 0) * profile_dict.get((dows[i], hours[i]), 0)
        for i in range(len(dates))
    ])
    preds = np.maximum(preds, 0)
    actuals = test[TARGET].to_numpy()
    return _evaluate("SARIMA + Hourly Profile", actuals, preds)


# ── Comparison ──

def compare_models(results: list[ModelResult]) -> pl.DataFrame:
    return pl.DataFrame([
        {"model": r.name, "mae": round(r.mae, 2), "rmse": round(r.rmse, 2)}
        for r in results
    ])


def plot_model_comparison(results: list[ModelResult], out_dir: Path = FIGURES_DIR) -> None:
    names = [r.name for r in results]
    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, [r.mae for r in results], width, label="MAE")
    ax.bar(x + width / 2, [r.rmse for r in results], width, label="RMSE")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Error (orders)")
    ax.set_title("Model Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=150)
    plt.close(fig)


def plot_predictions_vs_actual(result: ModelResult, out_dir: Path = FIGURES_DIR) -> None:
    n = min(200, len(result.actuals))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(range(n), result.actuals[:n], label="Actual", alpha=0.7)
    ax.plot(range(n), result.predictions[:n], label="Predicted", alpha=0.7)
    ax.set_xlabel("Time Index (hourly)")
    ax.set_ylabel("Orders")
    ax.set_title(f"{result.name}: Predicted vs Actual")
    ax.legend()
    fig.savefig(out_dir / "predictions_vs_actual.png", dpi=150)
    plt.close(fig)


def plot_residuals_by_hour(
    result: ModelResult,
    hourly_test: pl.DataFrame,
    out_dir: Path = FIGURES_DIR,
) -> None:
    """Boxplot of residuals grouped by hour to check for time-of-day bias."""
    residuals = result.predictions - result.actuals
    resid_df = pd.DataFrame({
        "hour": hourly_test["hour"].to_list(),
        "residual": residuals,
    })
    fig, ax = plt.subplots(figsize=(10, 5))
    resid_df.boxplot(column="residual", by="hour", ax=ax)
    ax.axhline(0, color="red", linestyle="--", linewidth=0.8)
    ax.set(
        title="Baseline Residuals by Hour",
        xlabel="Hour",
        ylabel="Residual (predicted \u2212 actual)",
    )
    plt.suptitle("")
    fig.tight_layout()
    fig.savefig(out_dir / "residuals_by_hour.png", dpi=150)
    plt.close(fig)


# ── Staffing translation ──

def build_staffing_recommendations(
    best_model: ModelResult,
    hourly_test: pl.DataFrame,
    orders_per_staff: int = 7,
) -> pl.DataFrame:
    pdf = hourly_test.select("day_of_week", "hour").to_pandas()
    pdf["predicted_orders"] = best_model.predictions
    pdf["staff_needed"] = np.ceil(pdf["predicted_orders"] / orders_per_staff).astype(int).clip(lower=1)

    schedule = (
        pdf.groupby(["day_of_week", "hour"])["staff_needed"]
        .mean()
        .apply(np.ceil)
        .astype(int)
        .reset_index()
    )
    return pl.from_pandas(schedule)


def sensitivity_analysis(
    best_model: ModelResult,
    hourly_test: pl.DataFrame,
    thresholds: list[int] | None = None,
) -> dict[int, pl.DataFrame]:
    """Run staffing recommendations at multiple throughput assumptions."""
    if thresholds is None:
        thresholds = [5, 7, 9]
    return {
        ops: build_staffing_recommendations(best_model, hourly_test, orders_per_staff=ops)
        for ops in thresholds
    }


def run_models():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Building features...")
    df = build_analysis_frame()
    hourly = build_hourly_demand(df)

    print(f"Splitting at {TRAIN_CUTOFF}...")
    train, test = temporal_split(hourly)
    print(f"  Train: {train.shape[0]:,} rows, Test: {test.shape[0]:,} rows")

    print("Fitting models...")
    results = []

    for name, fn in [
        ("Baseline", baseline_predict),
        ("Reg (Fourier)", regression_predict_fourier),
        ("Reg (OneHot)", regression_predict_onehot),
        ("Random Forest", random_forest_predict),
        ("SARIMA", sarima_daily_predict),
    ]:
        try:
            r = fn(train, test)
            results.append(r)
            print(f"  {name:<16} MAE={r.mae:.2f}  RMSE={r.rmse:.2f}")
        except Exception as e:
            print(f"  {name:<16} FAILED: {e}")

    if results:
        comparison = compare_models(results)
        print("\nModel Comparison:")
        print(comparison)

        best = min(results, key=lambda r: r.mae)
        print(f"\nBest model: {best.name}")
        plot_model_comparison(results)
        plot_predictions_vs_actual(best)

        staffing = build_staffing_recommendations(best, test)
        print("\nWeekly Staffing Schedule:")
        print(staffing)

        plot_residuals_by_hour(best, test)

        print("\nSensitivity Analysis (orders_per_staff = 5, 7, 9):")
        for ops, schedule in sensitivity_analysis(best, test).items():
            print(f"\n  orders_per_staff = {ops}")
            print(schedule)

    print("Modeling complete.")


if __name__ == "__main__":
    run_models()
