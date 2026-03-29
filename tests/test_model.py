"""
Tests for the demand forecasting / modeling module.

Unit tests use synthetic data; integration tests guard on DATA_AVAILABLE.

Run: pytest tests/test_model.py -v
"""

import polars as pl
import numpy as np
import pytest
import matplotlib

matplotlib.use("Agg")

from pizza_analysis.model import (
    ModelResult,
    temporal_split,
    baseline_predict,
    regression_predict_fourier,
    regression_predict_onehot,
    random_forest_predict,
    sarima_daily_predict,
    compare_models,
    plot_model_comparison,
    plot_predictions_vs_actual,
    plot_residuals_by_hour,
    build_staffing_recommendations,
    sensitivity_analysis,
)
from pizza_analysis.data import DATA_DIR


# ── Data availability guard ──

DATA_AVAILABLE = all((DATA_DIR / f).exists() for f in [
    "orders.csv", "order_details.csv", "pizzas.csv", "pizza_types.csv"
])
skip_no_data = pytest.mark.skipif(not DATA_AVAILABLE, reason="Raw data not in data/raw/")


# ── Helpers ──

def _make_hourly_df(start_date="2015-01-01", days=120):
    """Build a synthetic hourly demand DataFrame with all columns the models need."""
    from datetime import date as dt_date, timedelta
    rng = np.random.default_rng(42)
    rows = []
    parts = start_date.split("-")
    base_date = dt_date(int(parts[0]), int(parts[1]), int(parts[2]))
    for d in range(days):
        date = base_date + timedelta(days=d)
        dow = date.weekday() + 1  # 1=Mon..7=Sun
        month = date.month
        week = date.isocalendar()[1]
        is_weekend = dow >= 6
        for hour in range(24):
            orders = max(1, int(rng.normal(10, 3)))
            rows.append({
                "date_parsed": date,
                "hour": hour,
                "day_of_week": dow,
                "month": month,
                "week": week,
                "is_weekend": is_weekend,
                "day_part": "lunch" if 11 <= hour <= 14 else "other",
                "total_pizzas": orders * 2,
                "total_orders": orders,
                "total_revenue": orders * 15.0,
                "hour_sin1": np.sin(2 * np.pi * hour / 24),
                "hour_cos1": np.cos(2 * np.pi * hour / 24),
                "hour_sin2": np.sin(4 * np.pi * hour / 24),
                "hour_cos2": np.cos(4 * np.pi * hour / 24),
                "dow_sin": np.sin(2 * np.pi * dow / 7),
                "dow_cos": np.cos(2 * np.pi * dow / 7),
                "month_sin": np.sin(2 * np.pi * month / 12),
                "month_cos": np.cos(2 * np.pi * month / 12),
            })
    return pl.DataFrame(rows)


@pytest.fixture
def hourly_df():
    return _make_hourly_df(start_date="2015-01-01", days=120)


@pytest.fixture
def train_test(hourly_df):
    """Split synthetic data at day 90 (roughly 2015-04-01)."""
    return temporal_split(hourly_df, cutoff="2015-03-31")


# ── Unit tests ──

class TestTemporalSplit:
    def test_split_sizes(self, hourly_df):
        train, test = temporal_split(hourly_df, cutoff="2015-03-31")
        assert train.shape[0] > 0
        assert test.shape[0] > 0
        assert train.shape[0] + test.shape[0] == hourly_df.shape[0]

    def test_no_leakage(self, hourly_df):
        train, test = temporal_split(hourly_df, cutoff="2015-03-31")
        cutoff = pl.Series(["2015-03-31"]).str.to_date("%Y-%m-%d").item()
        assert train["date_parsed"].max() <= cutoff
        assert test["date_parsed"].min() > cutoff


class TestBaselinePredict:
    def test_returns_model_result(self, train_test):
        train, test = train_test
        result = baseline_predict(train, test)
        assert isinstance(result, ModelResult)
        assert len(result.predictions) == test.shape[0]
        assert len(result.actuals) == test.shape[0]

    def test_non_negative_predictions(self, train_test):
        train, test = train_test
        result = baseline_predict(train, test)
        assert (result.predictions >= 0).all()

    def test_sensible_mae(self, train_test):
        train, test = train_test
        result = baseline_predict(train, test)
        assert result.mae >= 0
        assert result.mae < 50  # should be reasonable on synthetic data


class TestRegressionFourier:
    def test_returns_model_result(self, train_test):
        train, test = train_test
        result = regression_predict_fourier(train, test)
        assert isinstance(result, ModelResult)
        assert len(result.predictions) == test.shape[0]

    def test_non_negative_predictions(self, train_test):
        train, test = train_test
        result = regression_predict_fourier(train, test)
        assert (result.predictions >= 0).all()


class TestRegressionOneHot:
    def test_returns_model_result(self, train_test):
        train, test = train_test
        result = regression_predict_onehot(train, test)
        assert isinstance(result, ModelResult)
        assert len(result.predictions) == test.shape[0]

    def test_non_negative_predictions(self, train_test):
        train, test = train_test
        result = regression_predict_onehot(train, test)
        assert (result.predictions >= 0).all()


class TestRandomForest:
    def test_returns_model_result(self, train_test):
        train, test = train_test
        result = random_forest_predict(train, test)
        assert isinstance(result, ModelResult)
        assert len(result.predictions) == test.shape[0]

    def test_non_negative_predictions(self, train_test):
        train, test = train_test
        result = random_forest_predict(train, test)
        assert (result.predictions >= 0).all()


class TestCompareModels:
    def test_returns_correct_columns(self, train_test):
        train, test = train_test
        r1 = baseline_predict(train, test)
        r2 = regression_predict_fourier(train, test)
        comparison = compare_models([r1, r2])
        assert isinstance(comparison, pl.DataFrame)
        assert set(comparison.columns) == {"model", "mae", "rmse"}
        assert comparison.shape[0] == 2

    def test_values_non_negative(self, train_test):
        train, test = train_test
        r1 = baseline_predict(train, test)
        comparison = compare_models([r1])
        assert comparison["mae"].item() >= 0
        assert comparison["rmse"].item() >= 0


class TestPlotFunctions:
    def test_plot_model_comparison(self, train_test, tmp_path):
        train, test = train_test
        r1 = baseline_predict(train, test)
        r2 = regression_predict_fourier(train, test)
        plot_model_comparison([r1, r2], out_dir=tmp_path)
        assert (tmp_path / "model_comparison.png").exists()

    def test_plot_predictions_vs_actual(self, train_test, tmp_path):
        train, test = train_test
        result = baseline_predict(train, test)
        plot_predictions_vs_actual(result, out_dir=tmp_path)
        assert (tmp_path / "predictions_vs_actual.png").exists()


class TestPlotResidualsByHour:
    def test_produces_png(self, train_test, tmp_path):
        train, test = train_test
        result = baseline_predict(train, test)
        plot_residuals_by_hour(result, test, out_dir=tmp_path)
        assert (tmp_path / "residuals_by_hour.png").exists()


class TestStaffingRecommendations:
    def test_returns_dataframe(self, train_test):
        train, test = train_test
        result = baseline_predict(train, test)
        staffing = build_staffing_recommendations(result, test, orders_per_staff=7)
        assert isinstance(staffing, pl.DataFrame)
        assert "staff_needed" in staffing.columns
        assert "day_of_week" in staffing.columns
        assert "hour" in staffing.columns

    def test_minimum_one_staff(self, train_test):
        train, test = train_test
        result = baseline_predict(train, test)
        staffing = build_staffing_recommendations(result, test, orders_per_staff=7)
        assert staffing["staff_needed"].min() >= 1

    def test_non_negative_staff(self, train_test):
        train, test = train_test
        result = baseline_predict(train, test)
        staffing = build_staffing_recommendations(result, test, orders_per_staff=7)
        assert (staffing["staff_needed"] >= 0).all()


class TestSensitivityAnalysis:
    def test_returns_correct_keys(self, train_test):
        train, test = train_test
        result = baseline_predict(train, test)
        schedules = sensitivity_analysis(result, test)
        assert set(schedules.keys()) == {5, 7, 9}

    def test_all_schedules_have_minimum_one_staff(self, train_test):
        train, test = train_test
        result = baseline_predict(train, test)
        for ops, schedule in sensitivity_analysis(result, test).items():
            assert schedule["staff_needed"].min() >= 1, f"Failed for orders_per_staff={ops}"

    def test_lower_threshold_means_more_staff(self, train_test):
        train, test = train_test
        result = baseline_predict(train, test)
        schedules = sensitivity_analysis(result, test)
        total_5 = schedules[5]["staff_needed"].sum()
        total_9 = schedules[9]["staff_needed"].sum()
        assert total_5 >= total_9


class TestSarima:
    def test_returns_model_result(self, train_test):
        train, test = train_test
        result = sarima_daily_predict(train, test)
        assert isinstance(result, ModelResult)
        assert len(result.predictions) == test.shape[0]

    def test_non_negative_predictions(self, train_test):
        train, test = train_test
        result = sarima_daily_predict(train, test)
        assert (result.predictions >= 0).all()


# ── Integration tests (require real data) ──

@skip_no_data
class TestIntegrationWithRealData:
    """Run models against real pizza data if available."""

    @pytest.fixture(autouse=True)
    def setup_real_data(self):
        from pizza_analysis.data import build_analysis_frame, build_hourly_demand
        df = build_analysis_frame()
        self.hourly = build_hourly_demand(df)
        self.train, self.test = temporal_split(self.hourly)

    def test_baseline_on_real_data(self):
        result = baseline_predict(self.train, self.test)
        assert result.mae < 10  # hourly orders; should be well under 10

    def test_fourier_regression_on_real_data(self):
        result = regression_predict_fourier(self.train, self.test)
        assert result.mae < 15

    def test_random_forest_on_real_data(self):
        result = random_forest_predict(self.train, self.test)
        assert result.mae < 10
