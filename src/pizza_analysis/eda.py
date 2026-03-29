"""Exploratory Data Analysis — generates figures for reports/figures/."""

from pathlib import Path
import polars as pl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np

from pizza_analysis.data import build_analysis_frame, build_hourly_demand, build_daily_demand, FIGURES_DIR

DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def setup_style():
    sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.2,
    })


def plot_daily_orders(daily: pl.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    pdf = daily.select("date_parsed", "total_orders").sort("date_parsed").to_pandas()
    fig, ax = plt.subplots()
    ax.plot(pdf["date_parsed"], pdf["total_orders"], linewidth=0.8, alpha=0.6)
    pdf["rolling_7d"] = pdf["total_orders"].rolling(7).mean()
    ax.plot(pdf["date_parsed"], pdf["rolling_7d"], color="red", linewidth=1.5, label="7-day avg")
    ax.set_xlabel("Date")
    ax.set_ylabel("Orders")
    ax.set_title("Daily Order Volume (2015)")
    ax.legend()
    fig.savefig(out_dir / "daily_orders.png")
    plt.close(fig)


def plot_hourly_heatmap(hourly: pl.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    pivot = (
        hourly.group_by(["day_of_week", "hour"])
        .agg(pl.col("total_orders").mean().alias("mean_orders"))
        .sort(["day_of_week", "hour"])
        .to_pandas()
        .pivot(index="hour", columns="day_of_week", values="mean_orders")
    )
    pivot.columns = DOW_LABELS
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax)
    ax.set_title("Mean Orders: Hour × Day of Week")
    ax.set_ylabel("Hour")
    fig.savefig(out_dir / "hourly_heatmap.png")
    plt.close(fig)


def plot_demand_by_hour(hourly: pl.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    stats = (
        hourly.group_by("hour")
        .agg(
            pl.col("total_orders").mean().alias("mean"),
            pl.col("total_orders").std().alias("std"),
        )
        .sort("hour")
        .to_pandas()
    )
    fig, ax = plt.subplots()
    ax.plot(stats["hour"], stats["mean"], marker="o")
    ax.fill_between(
        stats["hour"],
        stats["mean"] - stats["std"],
        stats["mean"] + stats["std"],
        alpha=0.2,
    )
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Orders")
    ax.set_title("Average Hourly Demand (± 1 SD)")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    fig.savefig(out_dir / "demand_by_hour.png")
    plt.close(fig)


def plot_demand_by_dow(daily: pl.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    pdf = daily.select("day_of_week", "total_orders").to_pandas()
    fig, ax = plt.subplots()
    sns.boxplot(x="day_of_week", y="total_orders", data=pdf, ax=ax)
    ax.set_xticks(range(len(DOW_LABELS)))
    ax.set_xticklabels(DOW_LABELS)
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Orders")
    ax.set_title("Daily Order Distribution by Day of Week")
    fig.savefig(out_dir / "demand_by_dow.png")
    plt.close(fig)


def plot_monthly_trend(daily: pl.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    monthly = (
        daily.group_by("month")
        .agg(pl.col("total_orders").sum().alias("total_orders"))
        .sort("month")
        .to_pandas()
    )
    fig, ax = plt.subplots()
    ax.bar(monthly["month"], monthly["total_orders"], color="steelblue", alpha=0.7)
    z = np.polyfit(monthly["month"], monthly["total_orders"], 1)
    ax.plot(monthly["month"], np.polyval(z, monthly["month"]), "r--", label="Trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Orders")
    ax.set_title("Monthly Order Volume")
    ax.legend()
    fig.savefig(out_dir / "monthly_trend.png")
    plt.close(fig)


def plot_hourly_variability(hourly: pl.DataFrame, out_dir: Path = FIGURES_DIR) -> None:
    stats = (
        hourly.group_by("hour")
        .agg(
            pl.col("total_orders").mean().alias("mean"),
            pl.col("total_orders").std().alias("std"),
        )
        .with_columns((pl.col("std") / pl.col("mean")).alias("cv"))
        .sort("hour")
        .to_pandas()
    )
    fig, ax = plt.subplots()
    ax.bar(stats["hour"], stats["cv"], color="mediumpurple")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Coefficient of Variation")
    ax.set_title("Hourly Demand Variability (CV)")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
    fig.savefig(out_dir / "hourly_variability.png")
    plt.close(fig)


def run_eda():
    setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Building analysis frame...")
    df = build_analysis_frame()
    hourly = build_hourly_demand(df)
    daily = build_daily_demand(df)

    print("Generating EDA figures...")
    plot_daily_orders(daily)
    plot_hourly_heatmap(hourly)
    plot_demand_by_hour(hourly)
    plot_demand_by_dow(daily)
    plot_monthly_trend(daily)
    plot_hourly_variability(hourly)

    print(f"EDA complete. Figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    run_eda()
