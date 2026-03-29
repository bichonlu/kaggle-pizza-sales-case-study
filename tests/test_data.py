"""
Tests for the data loading and feature engineering pipeline.

Run: pytest tests/ -v
"""

import polars as pl
import numpy as np
import pytest

from pizza_analysis.data import (
    load_raw,
    validate_raw,
    join_all,
    add_temporal_features,
    add_cyclical_features,
    add_revenue,
    build_hourly_demand,
    build_daily_demand,
    DATA_DIR,
)


# ── Skip if data not present ──
DATA_AVAILABLE = all((DATA_DIR / f).exists() for f in [
    "orders.csv", "order_details.csv", "pizzas.csv", "pizza_types.csv"
])
skip_no_data = pytest.mark.skipif(not DATA_AVAILABLE, reason="Raw data not in data/raw/")


@skip_no_data
class TestLoadAndValidate:
    """Tests that run against real data files."""

    def test_load_returns_four_frames(self):
        frames = load_raw()
        assert set(frames.keys()) == {"orders", "order_details", "pizzas", "pizza_types"}

    def test_validation_passes(self):
        frames = load_raw()
        validate_raw(frames)  # Should not raise

    def test_orders_has_expected_columns(self):
        frames = load_raw()
        assert "order_id" in frames["orders"].columns
        assert "date" in frames["orders"].columns
        assert "time" in frames["orders"].columns

    def test_order_details_has_expected_columns(self):
        frames = load_raw()
        assert "order_details_id" in frames["order_details"].columns
        assert "pizza_id" in frames["order_details"].columns
        assert "quantity" in frames["order_details"].columns

    def test_no_null_join_keys(self):
        frames = load_raw()
        for name, col in [
            ("orders", "order_id"),
            ("order_details", "order_id"),
            ("order_details", "pizza_id"),
            ("pizzas", "pizza_id"),
            ("pizza_types", "pizza_type_id"),
        ]:
            assert frames[name].select(pl.col(col).is_null().sum()).item() == 0


class TestJoin:
    """Tests using synthetic data to verify join logic."""

    def _make_synthetic(self):
        orders = pl.DataFrame({
            "order_id": [1, 2],
            "date": ["2015-01-01", "2015-01-02"],
            "time": ["12:00:00", "18:30:00"],
        })
        order_details = pl.DataFrame({
            "order_details_id": [1, 2, 3],
            "order_id": [1, 1, 2],
            "pizza_id": ["hawaiian_m", "pepperoni_l", "hawaiian_m"],
            "quantity": [2, 1, 1],
        })
        pizzas = pl.DataFrame({
            "pizza_id": ["hawaiian_m", "pepperoni_l"],
            "pizza_type_id": ["hawaiian", "pepperoni"],
            "size": ["M", "L"],
            "price": [13.25, 15.50],
        })
        pizza_types = pl.DataFrame({
            "pizza_type_id": ["hawaiian", "pepperoni"],
            "name": ["The Hawaiian Pizza", "The Pepperoni Pizza"],
            "category": ["Classic", "Classic"],
            "ingredients": ["Ham, Pineapple, Mozzarella", "Pepperoni, Mozzarella"],
        })
        return {
            "orders": orders,
            "order_details": order_details,
            "pizzas": pizzas,
            "pizza_types": pizza_types,
        }

    def test_join_row_count(self):
        frames = self._make_synthetic()
        joined = join_all(frames)
        # 3 order_detail rows, all should resolve
        assert joined.shape[0] == 3

    def test_join_has_all_columns(self):
        frames = self._make_synthetic()
        joined = join_all(frames)
        expected = {"order_details_id", "order_id", "pizza_id", "quantity",
                    "date", "time", "pizza_type_id", "size", "price",
                    "name", "category", "ingredients"}
        assert expected.issubset(set(joined.columns))

    def test_revenue_calculation(self):
        frames = self._make_synthetic()
        joined = join_all(frames)
        joined = add_revenue(joined)
        # Row 0: quantity=2, price=13.25 -> revenue=26.50
        row0 = joined.filter(
            (pl.col("order_id") == 1) & (pl.col("pizza_id") == "hawaiian_m")
        )
        assert abs(row0["revenue"].item() - 26.50) < 0.01


class TestCyclicalFeatures:
    """Verify sin/cos features have correct properties."""

    def _make_hours_frame(self):
        """Minimal frame with an hour column."""
        return pl.DataFrame({"hour": list(range(24))})

    def test_sin_cos_range(self):
        df = self._make_hours_frame()
        df = df.with_columns(
            (2 * np.pi * pl.col("hour") / 24).sin().alias("hour_sin1"),
            (2 * np.pi * pl.col("hour") / 24).cos().alias("hour_cos1"),
        )
        assert df["hour_sin1"].min() >= -1.0
        assert df["hour_sin1"].max() <= 1.0
        assert df["hour_cos1"].min() >= -1.0
        assert df["hour_cos1"].max() <= 1.0

    def test_midnight_adjacency(self):
        """Hour 23 and hour 0 should be close in Fourier space."""
        df = self._make_hours_frame()
        df = df.with_columns(
            (2 * np.pi * pl.col("hour") / 24).sin().alias("s"),
            (2 * np.pi * pl.col("hour") / 24).cos().alias("c"),
        )
        h0 = df.filter(pl.col("hour") == 0).select("s", "c").row(0)
        h23 = df.filter(pl.col("hour") == 23).select("s", "c").row(0)
        dist = np.sqrt((h0[0] - h23[0])**2 + (h0[1] - h23[1])**2)
        # Should be close — distance between adjacent hours on unit circle
        assert dist < 0.30  # ~0.26 for 1/24 of a circle


class TestAggregation:
    """Verify aggregation functions produce correct granularity."""

    def _make_joined_synthetic(self):
        frames = TestJoin()._make_synthetic()
        joined = join_all(frames)
        joined = add_temporal_features(joined)
        joined = add_cyclical_features(joined)
        joined = add_revenue(joined)
        return joined

    def test_hourly_demand_groups_correctly(self):
        df = self._make_joined_synthetic()
        hourly = build_hourly_demand(df)
        # 2 distinct (date, hour) combinations
        assert hourly.shape[0] == 2

    def test_daily_demand_groups_correctly(self):
        df = self._make_joined_synthetic()
        daily = build_daily_demand(df)
        # 2 distinct dates
        assert daily.shape[0] == 2

    def test_daily_total_pizzas(self):
        df = self._make_joined_synthetic()
        daily = build_daily_demand(df)
        # Day 1: qty 2 + qty 1 = 3; Day 2: qty 1
        day1 = daily.filter(pl.col("date_parsed") == pl.date(2015, 1, 1))
        assert day1["total_pizzas"].item() == 3
