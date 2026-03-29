"""
Data loading, joining, and feature engineering.

Reads the four raw CSVs, joins them into a single analysis-ready dataframe,
and engineers temporal + cyclical features for demand forecasting.
"""

from pathlib import Path
import polars as pl
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
FIGURES_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"

# Expected raw files
RAW_FILES = {
    "orders": "orders.csv",
    "order_details": "order_details.csv",
    "pizzas": "pizzas.csv",
    "pizza_types": "pizza_types.csv",
}


def load_raw(data_dir: Path = DATA_DIR) -> dict[str, pl.DataFrame]:
    """Load all four raw CSVs into a dict of polars DataFrames."""
    frames = {}
    for key, filename in RAW_FILES.items():
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {filename} in {data_dir}. "
                f"Download from https://www.kaggle.com/datasets/mysarahmadbhat/pizza-place-sales/data"
            )
        encoding = "latin1" if key == "pizza_types" else "utf8"
        frames[key] = pl.read_csv(str(path), encoding=encoding)
    return frames


def validate_raw(frames: dict[str, pl.DataFrame]) -> None:
    """Run basic data quality checks. Raises ValueError on failure."""
    orders = frames["orders"]
    details = frames["order_details"]
    pizzas = frames["pizzas"]
    pizza_types = frames["pizza_types"]

    # Check for nulls in join keys
    for name, df, col in [
        ("orders", orders, "order_id"),
        ("order_details", details, "order_id"),
        ("order_details", details, "pizza_id"),
        ("pizzas", pizzas, "pizza_id"),
        ("pizzas", pizzas, "pizza_type_id"),
        ("pizza_types", pizza_types, "pizza_type_id"),
    ]:
        null_count = df.select(pl.col(col).is_null().sum()).item()
        if null_count > 0:
            raise ValueError(f"{name}.{col} has {null_count} nulls")

    # Check referential integrity: all order_ids in details exist in orders
    detail_ids = set(details["order_id"].to_list())
    order_ids = set(orders["order_id"].to_list())
    orphans = detail_ids - order_ids
    if orphans:
        raise ValueError(f"{len(orphans)} order_ids in order_details not found in orders")

    # Check for non-positive quantities
    bad_qty = details.filter(pl.col("quantity") <= 0).height
    if bad_qty > 0:
        raise ValueError(f"{bad_qty} rows with quantity <= 0 in order_details")


def join_all(frames: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """
    Join the four tables into a single flat dataframe.

    Join path:
        order_details -> orders     (on order_id)
        order_details -> pizzas     (on pizza_id)
        pizzas        -> pizza_types (on pizza_type_id)

    Returns one row per pizza sold with all dimensional attributes attached.
    """
    df = (
        frames["order_details"]
        .join(frames["orders"], on="order_id", how="inner")
        .join(frames["pizzas"], on="pizza_id", how="inner")
        .join(frames["pizza_types"], on="pizza_type_id", how="inner")
    )
    return df


def add_temporal_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Add time-based features from date and time columns.

    Creates: datetime, hour, day_of_week (0=Mon), month, week, is_weekend, day_part.
    """
    df = df.with_columns(
        pl.col("date").str.to_date("%Y-%m-%d").alias("date_parsed"),
        pl.col("time").str.to_time("%H:%M:%S").alias("time_parsed"),
    )

    df = df.with_columns(
        pl.col("date_parsed").dt.weekday().alias("day_of_week"),      # 1=Mon, 7=Sun
        pl.col("date_parsed").dt.month().alias("month"),
        pl.col("date_parsed").dt.week().alias("week"),
        pl.col("time_parsed").cast(pl.Duration).dt.total_hours().alias("hour"),
    )

    df = df.with_columns(
        (pl.col("day_of_week") >= 6).alias("is_weekend"),             # Sat=6, Sun=7
        pl.when(pl.col("hour") < 11).then(pl.lit("morning"))
          .when(pl.col("hour") < 14).then(pl.lit("lunch"))
          .when(pl.col("hour") < 17).then(pl.lit("afternoon"))
          .when(pl.col("hour") < 21).then(pl.lit("dinner"))
          .otherwise(pl.lit("late"))
          .alias("day_part"),
    )

    return df


def add_cyclical_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Add sin/cos Fourier features for cyclical variables.

    Encodes hour (period=24), day_of_week (period=7), and month (period=12).
    Includes 2nd harmonic for hour to capture bimodal lunch/dinner pattern.
    """
    df = df.with_columns(
        # Hour: 1st harmonic
        (2 * np.pi * pl.col("hour") / 24).sin().alias("hour_sin1"),
        (2 * np.pi * pl.col("hour") / 24).cos().alias("hour_cos1"),
        # Hour: 2nd harmonic (captures bimodality)
        (2 * np.pi * 2 * pl.col("hour") / 24).sin().alias("hour_sin2"),
        (2 * np.pi * 2 * pl.col("hour") / 24).cos().alias("hour_cos2"),
        # Day of week
        (2 * np.pi * pl.col("day_of_week") / 7).sin().alias("dow_sin"),
        (2 * np.pi * pl.col("day_of_week") / 7).cos().alias("dow_cos"),
        # Month
        (2 * np.pi * pl.col("month") / 12).sin().alias("month_sin"),
        (2 * np.pi * pl.col("month") / 12).cos().alias("month_cos"),
    )
    return df


def add_revenue(df: pl.DataFrame) -> pl.DataFrame:
    """Add line-item revenue: price * quantity."""
    return df.with_columns(
        (pl.col("price") * pl.col("quantity")).alias("revenue")
    )


def build_analysis_frame(data_dir: Path = DATA_DIR) -> pl.DataFrame:
    """Full pipeline: load -> validate -> join -> engineer features."""
    frames = load_raw(data_dir)
    validate_raw(frames)
    df = join_all(frames)
    df = add_temporal_features(df)
    df = add_cyclical_features(df)
    df = add_revenue(df)
    return df


def build_hourly_demand(df: pl.DataFrame) -> pl.DataFrame:
    """
    Aggregate to hourly demand: one row per (date, hour).

    This is the primary modeling granularity for staffing forecasts.
    """
    hourly = (
        df.group_by(["date_parsed", "hour", "day_of_week", "month", "week", "is_weekend", "day_part"])
        .agg(
            pl.col("quantity").sum().alias("total_pizzas"),
            pl.col("order_id").n_unique().alias("total_orders"),
            pl.col("revenue").sum().alias("total_revenue"),
            # Carry forward cyclical features (constant within group)
            pl.col("hour_sin1").first(),
            pl.col("hour_cos1").first(),
            pl.col("hour_sin2").first(),
            pl.col("hour_cos2").first(),
            pl.col("dow_sin").first(),
            pl.col("dow_cos").first(),
            pl.col("month_sin").first(),
            pl.col("month_cos").first(),
        )
        .sort(["date_parsed", "hour"])
    )
    return hourly


def build_daily_demand(df: pl.DataFrame) -> pl.DataFrame:
    """
    Aggregate to daily demand: one row per date.

    Used for SARIMA modeling and trend analysis.
    """
    daily = (
        df.group_by(["date_parsed", "day_of_week", "month", "week", "is_weekend"])
        .agg(
            pl.col("quantity").sum().alias("total_pizzas"),
            pl.col("order_id").n_unique().alias("total_orders"),
            pl.col("revenue").sum().alias("total_revenue"),
            pl.col("dow_sin").first(),
            pl.col("dow_cos").first(),
            pl.col("month_sin").first(),
            pl.col("month_cos").first(),
        )
        .sort("date_parsed")
    )
    return daily


def run_data():
    print("Loading and validating raw data...")
    df = build_analysis_frame()
    print(f"  Merged frame: {df.shape[0]:,} rows x {df.shape[1]} cols")

    hourly = build_hourly_demand(df)
    print(f"  Hourly demand: {hourly.shape[0]:,} rows")

    daily = build_daily_demand(df)
    print(f"  Daily demand:  {daily.shape[0]:,} rows")

    date_range = df.select(pl.col("date_parsed").min().alias("min_dt"), pl.col("date_parsed").max().alias("max_dt"))
    print(f"  Date range: {date_range.row(0)[0]} to {date_range.row(0)[1]}")
    print("Data pipeline complete.")


if __name__ == "__main__":
    run_data()
