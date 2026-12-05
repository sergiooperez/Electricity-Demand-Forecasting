"""
ECON 5371: Time-Series Forecasting
Author: Sergio O. Perez
University of Texas at El Paso

Purpose:
    Compare fixed-origin and rolling-origin forecasts
    of monthly U.S. commercial electricity sales
    during the 2022–2025 evaluation period.

Input:
    data/clean/electricity_sales_weather_2010_2025.csv

Outputs:
    Annual and overall forecast accuracy comparisons,
    individual monthly forecasts, and comparison figures.

Output directory:
    output/trend_stationarity_results/

Estimation period:
    January 2010 through December 2021.

Evaluation period:
    January 2022 through December 2025.

Selected model:
    SARIMA(0,1,1)(0,1,1,12)

Forecasting methodology:
    Fixed-origin forecasts use the December 2021
    information set for all 48 forecast months.

    Rolling-origin forecasts update the model state
    with newly observed monthly electricity sales
    while holding estimated parameters fixed.

Required libraries:
    numpy, pandas, matplotlib, statsmodels.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Define portable repository paths for reproducibility.
ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"

OUT = ROOT / "output" / "trend_stationarity_results"
OUT.mkdir(parents=True, exist_ok=True)

# Load the cleaned monthly electricity data.
df = pd.read_csv(
    CLEAN / "electricity_sales_weather_2010_2025.csv",
    parse_dates=["date"]
)

df = df.set_index("date").sort_index().asfreq("MS")

expected = pd.date_range(
    "2010-01-01", "2025-12-01", freq="MS"
)

assert df.index.equals(expected)
assert df.index.is_unique
assert df["sales_mwh"].notna().all()
assert (df["sales_mwh"] > 0).all()

# 2. DEFINE ESTIMATION AND EVALUATION PERIODS
train = df.loc["2010-01":"2021-12", "sales_mwh"]
test = df.loc["2022-01":"2025-12", "sales_mwh"]

assert len(train) == 144
assert len(test) == 48

log_train = np.log(train)

# 3. FIT THE SELECTED MODEL THROUGH DECEMBER 2021
model = SARIMAX(
    log_train,
    order=(0, 1, 1),
    seasonal_order=(0, 1, 1, 12),
    trend="n",
    enforce_stationarity=True,
    enforce_invertibility=True
)

fit = model.fit(
    disp=False,
    method="powell",
    maxiter=1000
)

converged = fit.mle_retvals.get(
    "converged", False
)

print("MODEL CONVERGED:", converged)

if not converged:
    raise RuntimeError("Model did not converge.")

# 4. FIXED-ORIGIN FORECASTS
fixed_log = fit.get_forecast(
    steps=48
).predicted_mean

fixed_predictions = np.exp(
    np.asarray(fixed_log)
)

# 5. ROLLING ONE-STEP-AHEAD FORECASTS
# Parameters stay fixed at the pre-2022 estimates.
# New actual sales enter only AFTER each forecast.

rolling_predictions = []

rolling_fit = fit

for date, actual in test.items():

    forecast_log = rolling_fit.get_forecast(
        steps=1
    ).predicted_mean.iloc[0]

    prediction = float(np.exp(forecast_log))

    rolling_predictions.append(prediction)

    # Update the state with the newly observed month
    new_observation = pd.Series(
        [np.log(actual)],
        index=pd.DatetimeIndex([date]), 
        name=log_train.name
    )

    rolling_fit = rolling_fit.append(
        new_observation,
        refit=False
    )

    print(
        f"Completed forecast for {date:%Y-%m}"
    )

# 6. BUILD MONTHLY COMPARISON DATASET
results = pd.DataFrame({
    "date": test.index,
    "actual_mwh": test.to_numpy(),
    "fixed_forecast_mwh": fixed_predictions,
    "rolling_forecast_mwh": rolling_predictions
})

results["fixed_error_mwh"] = (
    results["actual_mwh"]
    - results["fixed_forecast_mwh"]
)

results["rolling_error_mwh"] = (
    results["actual_mwh"]
    - results["rolling_forecast_mwh"]
)

results["year"] = results["date"].dt.year

# 7. CALCULATE FORECAST ACCURACY BY YEAR
def summarize(group, error_column):
    errors = group[error_column].to_numpy()

    return {
        "MAE_million_MWh": np.mean(
            np.abs(errors)
        ) / 1e6,

        "RMSE_million_MWh": np.sqrt(
            np.mean(errors ** 2)
        ) / 1e6,

        "Mean_error_million_MWh": np.mean(
            errors
        ) / 1e6,

        "Underpredicted_months": int(
            np.sum(errors > 0)
        )
    }

summary_rows = []

for year, group in results.groupby("year"):

    for name, error_column in [
        ("Fixed-origin", "fixed_error_mwh"),
        ("Rolling-origin", "rolling_error_mwh")
    ]:

        row = summarize(group, error_column)

        row["Year"] = year
        row["Model"] = name

        summary_rows.append(row)

# Add overall 2022–2025 results
for name, error_column in [
    ("Fixed-origin", "fixed_error_mwh"),
    ("Rolling-origin", "rolling_error_mwh")
]:

    row = summarize(results, error_column)

    row["Year"] = "2022–2025"
    row["Model"] = name

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

summary = summary[
    [
        "Year",
        "Model",
        "MAE_million_MWh",
        "RMSE_million_MWh",
        "Mean_error_million_MWh",
        "Underpredicted_months"
    ]
]

print("\nPOST-2022 FORECAST COMPARISON")
print(summary.to_string(index=False))

# 8. SAVE TABLES
results.to_csv(
    OUT / "post2022_rolling_forecasts.csv",
    index=False
)

summary.to_csv(
    OUT / "post2022_rolling_summary.csv",
    index=False
)

# 9. GENERATE COMPARISON FIGURE
plt.figure(figsize=(12, 6))

plt.plot(
    results["date"],
    results["actual_mwh"] / 1e6,
    label="Actual electricity sales",
    linewidth=2
)

plt.plot(
    results["date"],
    results["fixed_forecast_mwh"] / 1e6,
    label="Fixed-origin forecast"
)

plt.plot(
    results["date"],
    results["rolling_forecast_mwh"] / 1e6,
    label="Rolling one-month-ahead forecast"
)

plt.xlabel("Year")
plt.ylabel("Million MWh")

plt.title(
    "Commercial Electricity Sales: "
    "Fixed vs. Rolling Forecasts, 2022–2025"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "post2022_rolling_comparison.png",
    dpi=180
)

plt.close()

print("\nResults saved to:", OUT.resolve())
