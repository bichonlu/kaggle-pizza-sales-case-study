"""
Smoke tests for the EDA plotting module.

Each plot function is tested against minimal synthetic data to confirm
it runs without error and writes the expected PNG to disk.

Run: pytest tests/test_eda.py -v
"""

import polars as pl
import numpy as np
import pytest
import matplotlib

matplotlib.use("Agg")  # non-interactive backend for CI

from pizza_analysis.eda import (
    setup_style,
    plot_daily_orders,
    plot_hourly_heatmap,
    plot_demand_by_hour,
    plot_demand_by_dow,
    plot_monthly_trend,
    plot_hourly_variability,
)

# ── Fixtures ──

@pytest.fixture
def daily_df():
    """Synthetic daily demand DataFrame."""
    dates = pl.date_range(pl.date(2015, 1, 1), pl.date(2015, 3, 31), eager=True)
    n = len(dates)
    return pl.DataFrame({
        "date_parsed": dates,
        "total_orders": np.random.default_rng(42).integers(40, 120, size=n).tolist(),
        "day_of_week": [d.weekday() + 1 for d in dates.to_list()],
        "month": [d.month for d in dates.to_list()],
    })


@pytest.fixture
def hourly_df():
    """Synthetic hourly demand DataFrame covering 7 days x 24 hours."""
    rows = []
    rng = np.random.default_rng(42)
    for day in range(1, 8):  # day_of_week 1-7
        for hour in range(24):
            rows.append({
                "day_of_week": day,
                "hour": hour,
                "total_orders": int(rng.integers(1, 20)),
            })
    return pl.DataFrame(rows)


# ── Tests ──

class TestSetupStyle:
    def test_runs_without_error(self):
        setup_style()  # should not raise


class TestPlotDailyOrders:
    def test_produces_png(self, daily_df, tmp_path):
        plot_daily_orders(daily_df, out_dir=tmp_path)
        assert (tmp_path / "daily_orders.png").exists()


class TestPlotHourlyHeatmap:
    def test_produces_png(self, hourly_df, tmp_path):
        plot_hourly_heatmap(hourly_df, out_dir=tmp_path)
        assert (tmp_path / "hourly_heatmap.png").exists()


class TestPlotDemandByHour:
    def test_produces_png(self, hourly_df, tmp_path):
        plot_demand_by_hour(hourly_df, out_dir=tmp_path)
        assert (tmp_path / "demand_by_hour.png").exists()


class TestPlotDemandByDow:
    def test_produces_png(self, daily_df, tmp_path):
        plot_demand_by_dow(daily_df, out_dir=tmp_path)
        assert (tmp_path / "demand_by_dow.png").exists()


class TestPlotMonthlyTrend:
    def test_produces_png(self, daily_df, tmp_path):
        plot_monthly_trend(daily_df, out_dir=tmp_path)
        assert (tmp_path / "monthly_trend.png").exists()


class TestPlotHourlyVariability:
    def test_produces_png(self, hourly_df, tmp_path):
        plot_hourly_variability(hourly_df, out_dir=tmp_path)
        assert (tmp_path / "hourly_variability.png").exists()
