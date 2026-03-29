# Pizza Place Sales — Staffing & Labor Planning Analysis

## Reproduction

```bash
# Clone and setup
git clone <repo-url>
cd pizza-sales-case-study

# Install and run
pip install -e ".[dev]"
python pipeline.py        # runs: data -> eda -> model
pytest tests/ -v          # run unit tests
```

---

## 1. Problem Statement

**Operational question:** When should the restaurant schedule more or fewer staff to match demand?

**Stakeholder:** Restaurant operations manager responsible for weekly labor scheduling.

**Day-to-day use:** This analysis produces a recommended staffing matrix (staff count by day-of-week x hour) that the manager uses to build next week's schedule. Updated monthly as new data accumulates.

**What "good" looks like:** Recommendations specific enough to act on ("add 1 line cook Friday 5-8pm") and honest about uncertainty ("plus or minus 15% on any given day, but weekly patterns are stable").

---

## 2. Data Overview

**Source:** Pizza Place Sales dataset (Kaggle / Maven Analytics). One year of transactional data (2015) from a fictional Greek-inspired pizza restaurant.

**Tables:** 4 CSVs joined into a single analysis frame.

| Table | Rows | Key Columns |
|-------|------|-------------|
| orders | 21,350 | order_id, date, time |
| order_details | 48,620 | order_details_id, order_id, pizza_id, quantity |
| pizzas | 96 | pizza_id, pizza_type_id, size, price |
| pizza_types | 32 | pizza_type_id, name, category, ingredients |

**After joining:** 48,620 rows x 29 columns. One row per pizza sold.

**Date range:** Jan 1 - Dec 31, 2015 (358 days with orders).

**Missing dates (7):** Sep 24-25, Oct 5/12/19/26 (four consecutive Mondays), and Dec 25. The October gaps align with Mondays, suggesting weekly closures or a data collection issue during that period. Dec 25 is Christmas. These dates are excluded from daily averages.

---

## 3. Assumptions

1. **Missing dates are closures**, not data collection failures. Excluded from daily averages.
2. **No external factors modeled.** Weather, promotions, local events, and holidays are not in the data. Recommendations reflect baseline demand only.
3. **Staffing throughput: ~7 orders/staff/hour.** This is a stated assumption for translating forecasts to headcount. Operators should calibrate to their actual throughput.
4. **Price proxies ingredient cost.** Without cost-of-goods data, we cannot compute true contribution margin.
5. **2015 patterns are representative.** With only one year, we cannot assess year-over-year trends.
6. **Consistent operating hours across all days.** The staffing schedule assumes the restaurant is open the same hours every day. Missing (day, hour) combinations in the data are treated as minimum-staff hours, not closures.

---

## 4. Exploratory Data Analysis

### 4.1 Daily Order Volume

![Daily Orders](figures/daily_orders.png)

The restaurant averages ~60 orders/day with substantial day-to-day volatility. The 7-day rolling average reveals a largely flat trend across the year — no obvious growth or decline. July shows a slight peak; the late-December drop corresponds to the holiday period. The daily noise (swings of 30-110 orders) is driven almost entirely by day-of-week effects rather than any secular trend.

### 4.2 Hourly Demand Curve

![Hourly Demand](figures/demand_by_hour.png)

Demand follows a clear **bimodal pattern**: a lunch peak at 12-1pm (~7 orders/hour) and a dinner peak at 5-6pm (~6-7 orders/hour), with a trough at 2-3pm (~4 orders/hour). The shaded band (plus or minus 1 SD) shows that peak hours are more predictable (CV ~0.41) than shoulder hours. Operations open around 11am and taper to near-zero by 11pm.

### 4.3 Day-of-Week Patterns

![Day of Week](figures/demand_by_dow.png)

**Friday is the clear outlier**, averaging 71 orders/day vs. 57-62 for Monday-Thursday. Saturday drops back to ~61, and **Sunday is the slowest day** at ~50 orders. Thursday shows the widest spread (outliers above 100), suggesting occasional event-driven spikes. The Monday-Wednesday block is remarkably stable.

### 4.4 Hour x Day Heatmap

![Heatmap](figures/hourly_heatmap.png)

The hottest cells are **Friday 12pm (8.4 orders/hour)** and **Thursday 12pm (8.3)**. The lunch peak (12-1pm) is consistently the busiest window across all days. Dinner demand (5-7pm) is more spread out and slightly weaker than lunch. Saturday and Sunday show muted lunch peaks compared to weekdays — likely reflecting different customer mix (fewer office workers). The heatmap confirms that staffing adjustments should focus on the **weekday lunch rush (Tue-Fri, 12-1pm)**.

### 4.5 Hourly Variability (Coefficient of Variation)

![Hourly CV](figures/hourly_variability.png)

The most **predictable hours** are the core lunch (12-1pm, CV ~0.42) and dinner (5-6pm, CV ~0.38-0.40) windows — the same hours with highest volume. The **least predictable** are late evening (9-10pm, CV >0.61) and the 11am opening hour (CV ~0.52). This matters for staffing: at peak hours, the forecast is reliable and staff can be scheduled tightly. At fringe hours, demand is noisy and a fixed minimum staff is appropriate regardless of forecast.

### 4.6 Monthly Trend

![Monthly](figures/monthly_trend.png)

Monthly volume is remarkably flat, ranging from ~1,646 orders (October) to ~1,853 (May). The trend line shows a very slight downward slope but the magnitude is negligible (~5% from January to December). July is the single busiest month at ~1,935 orders. **Seasonality does not warrant month-specific staffing adjustments** — the day-of-week and hour-of-day effects dominate.

---

## 5. Modeling Approach

### 5.1 Forecasting Target

Hourly order count: `total_orders` per (date, hour) combination.

### 5.2 Train/Test Split

Temporal split at October 31, 2015.
- **Train:** Jan - Oct (10 months, 3,482 rows)
- **Test:** Nov - Dec (2 months, 699 rows)

No future leakage. This simulates forecasting demand for upcoming weeks using historical data.

### 5.3 Models Compared

| Model | Features | Rationale |
|-------|----------|-----------|
| **Baseline** | day_of_week x hour averages | Minimum viable benchmark. If a model can't beat this, it's not useful. |
| **Linear Regression (Fourier)** | sin/cos features for hour (2 harmonics), day-of-week, month | Tests whether smooth cyclical encoding captures demand shape. Parsimonious. |
| **Linear Regression (One-Hot)** | Indicator variables for each hour, day-of-week, month | Nonparametric — each time unit gets a free parameter. More flexible, more parameters. |
| **Random Forest** | Combined Fourier + one-hot + is_weekend | Captures interactions (e.g., Friday x dinner hour) automatically. |
| **SARIMA + Hourly Profile** | Daily SARIMA(p,d,q)(P,D,Q,7) + hourly distribution by day-of-week | Classical time series approach. Distributes daily forecast to hours using historical proportions. |

### 5.4 Evaluation Metrics

- **MAE** (Mean Absolute Error): Average absolute miss in orders. Directly interpretable.
- **RMSE** (Root Mean Squared Error): Penalizes large misses more. Relevant because understaffing during a rush is costlier than overstaffing at a quiet hour.

### 5.5 Results

| Model | MAE | RMSE |
|-------|-----|------|
| **Baseline (DOW x Hour Avg)** | **1.80** | **2.33** |
| Regression (Fourier) | 2.07 | 2.63 |
| Regression (One-Hot) | 1.88 | 2.40 |
| Random Forest | 1.90 | 2.48 |
| SARIMA + Hourly Profile | 1.85 | 2.39 |

![Model Comparison](figures/model_comparison.png)

**The Baseline model wins.** The simple day-of-week x hour average achieves the lowest MAE (1.80) and RMSE (2.33). This is a meaningful result, not a disappointing one: it tells us that **demand at this restaurant is highly regular** and that the weekly pattern is the dominant signal. More complex models add noise without capturing additional structure.

SARIMA comes close (MAE 1.85) and would be preferred if there were trend or drift in the data — but we showed in Section 4.6 that monthly volume is essentially flat. The Fourier regression performs worst because smooth sinusoidal curves cannot capture the sharp lunch/dinner peaks; the One-Hot regression recovers some of this but still underperforms the direct average.

### 5.6 Best Model: Predictions vs. Actual

![Predictions](figures/predictions_vs_actual.png)

The baseline tracks the actual demand pattern well. The predicted curve captures the bimodal lunch/dinner shape and day-of-week variation. Residuals are centered around zero with no systematic bias. The largest misses occur during atypical spikes (likely event-driven days), which no model in this comparison could predict without external data.

### 5.7 Residual Diagnostics by Hour

![Residuals by Hour](figures/residuals_by_hour.png)

Residuals are widest during the lunch (12–1pm) and dinner (5–6pm) peaks, where the model tends to undershoot on busy days. Off-peak hours show tight, symmetric errors. This is expected: variance scales with volume, and rare high-traffic days pull the peak-hour distributions wider. The staffing buffer matters most at those hours — see Section 6.3 for the sensitivity analysis.

---

## 6. Staffing Recommendations

### 6.1 Recommended Weekly Staffing Schedule

Based on the best model (Baseline: DOW x Hour Average) with a throughput assumption of 7 orders/staff/hour:

| Day-Part | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|----------|-----|-----|-----|-----|-----|-----|-----|
| Morning (before 11am) | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| Lunch (11am-2pm) | 2 | 2 | 2 | 2 | 2 | 1 | 1 |
| Afternoon (2-5pm) | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| Dinner (5-9pm) | 1 | 1 | 1 | 2 | 2 | 2 | 1 |
| Late (9pm-close) | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

### 6.2 Key Recommendations

1. **Add 1 staff member during the weekday lunch rush (Mon-Fri, 12-1pm).** This is the window where predicted demand consistently exceeds 7 orders/hour. The heatmap shows 7-8+ orders/hour on Mon-Fri at noon — a single extra person covers this spike.

2. **Add 1 staff member during Thu-Sat dinner (5-7pm).** At the 7 orders/hour threshold, Thursday, Friday, and Saturday dinner demand is high enough to warrant a second person. This is driven by Friday's overall higher volume and Thursday/Saturday spillover.

3. **Hold a flat minimum of 1 elsewhere.** Demand during morning, afternoon, and late hours stays below 7 orders/hour across all days. Sunday stays at 1 staff throughout — it is the slowest day.

4. **Monitor Sunday for potential understaffing during dinner.** Sunday is the slowest day (50 orders) but shows occasional spikes in the boxplot. If the restaurant sees Sunday dinner events, a flexible on-call arrangement is more cost-effective than permanently adding staff.

5. **Revisit the 7 orders/staff/hour assumption.** The staffing matrix is sensitive to this parameter — at 8 orders/staff/hour the dinner slots drop back to 1 staff; at 5, afternoon windows also hit 2. Operators should time-study their own kitchen. See Section 6.3 for the full sensitivity comparison.

### 6.3 Sensitivity to Throughput Assumption

The pipeline produces staffing schedules at three throughput thresholds (5, 7, 9 orders/staff/hour) for comparison:

- **At 5 orders/staff/hour:** More hours require 2+ staff, including most of the lunch window and some dinner slots. This represents a conservative, well-buffered schedule.
- **At 7 orders/staff/hour (default):** 2 staff needed primarily during the weekday lunch rush (Tue–Fri, 12–1pm). This is the notebook's baseline assumption.
- **At 9 orders/staff/hour:** Nearly all hours stay at 1 staff; only the busiest Friday/Thursday noon slots hit 2. This assumes a highly efficient kitchen.

The difference is most visible at peak lunch and dinner hours, where a lower throughput assumption adds an extra person per shift. Operators should time-study their actual throughput before committing to a schedule.

---

## 7. Limitations & Risks

1. **Single year of data.** Cannot capture year-over-year trends or one-off anomalies.
2. **No external covariates.** Weather, events, and promotions drive real demand variation not captured here.
3. **Throughput assumption is uncalibrated.** The "7 orders/staff/hour" needs validation from operations.
4. **Test period is Nov-Dec.** Holiday patterns may not generalize to summer months. A rolling cross-validation would be more robust.
5. **No cost modeling.** We can recommend staffing levels but cannot quantify the dollar impact of over- vs. under-staffing without labor cost data.

---

## 8. Notebook vs. Enhanced Pipeline

The notebook ([`notebooks/staffing_analysis.ipynb`](../notebooks/staffing_analysis.ipynb)) is the human-authored source of truth — written entirely without AI assistance. The `src/` pipeline extends it into a reproducible, tested analysis built with AI-augmented tooling:

| Dimension | Notebook (Source of Truth) | Enhanced Pipeline |
|-----------|---------------------------|-------------------|
| Models | 3 (Baseline, Ridge Fourier, SARIMA) | 5 (+One-Hot Regression, Random Forest) |
| Data validation | Inline null check, missing date scan | Schema checks, referential integrity, null detection |
| Feature engineering | Inline, 4 Fourier features + day/month | Modular functions, 8 Fourier features + is_weekend + day_part + revenue |
| EDA visualizations | 5 plots | 6 plots (+ day-of-week boxplot, monthly trend, CV analysis) |
| Diagnostics | Residual boxplot by hour | Residual boxplot by hour + sensitivity analysis (5/7/9 orders/staff) |
| Testing | None | pytest suite covering data, joins, cyclical features, aggregation |
| Reproducibility | Jupyter (re-run cells) | `python pipeline.py` end-to-end |
| Report | In-notebook output | Standalone written analysis with interpretation and appendix |

Both arrive at the same conclusion: the Baseline (DOW x Hour Average) wins on MAE. The enhanced pipeline confirms this holds against two additional model families and provides the written analysis an operations manager would need to act on the recommendations.

---

## 9. Next Steps

1. **Validate with operators.** Review the staffing matrix with the ops team. Calibrate the throughput assumption.
2. **Collect additional data:** weather (daily high/low), local events calendar, promotion schedule.
3. **Implement rolling retraining.** Re-fit the model monthly with the latest 6-12 months of data.
4. **A/B test recommendations.** Run the recommended schedule for 2 weeks and compare service metrics (wait time, order throughput) against the previous schedule.
5. **Expand to ingredient-level forecasting.** Use the same demand model to drive prep and inventory planning.

---

## Appendix: Technical Details

### A.1 Feature Engineering

All features are derived from the raw `date` and `time` columns:

| Feature | Formula | Purpose |
|---------|---------|---------|
| `hour` | Extract from time | Primary demand driver |
| `day_of_week` | 1=Mon ... 7=Sun | Weekly seasonality |
| `month` | 1-12 | Annual seasonality |
| `week` | ISO week number | Alternative time grain |
| `is_weekend` | day_of_week >= 6 | Binary weekend flag |
| `day_part` | morning/lunch/afternoon/dinner/late | Categorical time bucket |
| `hour_sin1`, `hour_cos1` | sin/cos(2*pi*hour/24) | 1st Fourier harmonic for hour |
| `hour_sin2`, `hour_cos2` | sin/cos(2*pi*2*hour/24) | 2nd harmonic (captures bimodal lunch/dinner) |
| `dow_sin`, `dow_cos` | sin/cos(2*pi*dow/7) | Fourier encoding for day-of-week |
| `month_sin`, `month_cos` | sin/cos(2*pi*month/12) | Fourier encoding for month |

The 2nd harmonic for hour is critical: a single sinusoid peaks once per cycle, but hourly demand is bimodal (lunch + dinner). The 2nd harmonic allows the Fourier model to represent two peaks within a 24-hour period.

### A.2 SARIMA Order Selection

`pmdarima.auto_arima` selected **SARIMAX(2, 0, 2)(1, 0, 2, 7)** on daily order totals:

- **Non-seasonal:** AR(2), MA(2), no differencing — the daily series is stationary
- **Seasonal:** AR(1), MA(2) at lag 7, no seasonal differencing — weekly pattern is stable
- **AIC:** 2110.2

The model was fit on 298 training days (Jan-Oct, excluding 7 missing dates). Hourly forecasts were derived by distributing the daily SARIMA forecast across hours using the historical hourly proportion for each day-of-week.

Ljung-Box test (Q=0.59, p=0.44) indicates no significant residual autocorrelation. However, the Jarque-Bera test (JB=767.9, p=0.00) flags non-normal residuals with positive skew (1.57) and heavy tails (kurtosis 10.2), likely driven by the occasional high-demand outlier days.

### A.3 Residual Diagnostics

The baseline model's residuals (actual minus predicted) across the 699-row test set show:

- **No systematic bias:** the model doesn't consistently over- or under-predict
- **Largest errors coincide with atypical demand days** — likely events, weather, or holidays not captured in the data
- **Error magnitude is small relative to the staffing threshold:** an MAE of 1.80 orders/hour against a staffing threshold of 7 orders/staff means the forecast is typically within a fraction of a staff member

These diagnostics support using the baseline for staffing decisions, with the caveat that ~5% of hours will see demand 4+ orders above forecast. A buffer strategy (e.g., one on-call staff during peak hours) would mitigate these outliers.
