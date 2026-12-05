# ECON 5371 — Historical electricity forecasting replication
# Author of original analysis: Sergio O. Perez
# Purpose: reproduce exploratory SARIMA results recovered from IPython session 134.
# Input: data/clean/commercial_electricity_2010_2025.csv (192 monthly observations).
# Outputs: output/historical_replication/ (nine historical CSVs, stationarity
# tests CSV and four PNG figures). Existing outputs are not overwritten.
# Historical settings are retained for comparison, not for final model selection.
# Run electricity_analysis.py before this script.

from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Save figures without requiring an interactive display.

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "output" / "historical_replication"
OUT.mkdir(parents=True, exist_ok=True)


# Recovered command 5
import pandas as pd

df = pd.read_csv(CLEAN / "commercial_electricity_2010_2025.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)
assert pd.DatetimeIndex(df["date"]).equals(pd.date_range("2010-01-01", "2025-12-01", freq="MS"))
assert df["sales_mwh"].notna().all() and (df["sales_mwh"] > 0).all()

print("Number of observations:", len(df))
print(df.head())
print(df.tail())

# Recovered command 6
# STEP 3: Generate Figure 1
import matplotlib.pyplot as plt

# Convert the date column to datetime
df["date"] = pd.to_datetime(df["date"])

# Convert electricity sales to millions of MWh
df["sales_million_mwh"] = df["sales_mwh"] / 1_000_000

# Create the graph
plt.figure(figsize=(12, 6))

plt.plot(
    df["date"],
    df["sales_million_mwh"],
    color="navy",
    linewidth=1.5
)

plt.title(
    "Figure 1. Monthly U.S. Commercial Electricity Sales (2010–2025)"
)

plt.xlabel("Year")
plt.ylabel("Commercial Electricity Sales (Million MWh)")

plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save the figure
plt.savefig(OUT / "figure1_raw_series.png", dpi=300)

# Display the figure
plt.close()

# Recovered command 7
import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss

# Use only the estimation sample: 2010–2021
train = df[
    (df["date"] >= "2010-01-01") &
    (df["date"] <= "2021-12-01")
].copy()

# Original commercial electricity sales
y = train["sales_mwh"].astype(float)

# Log transformation
log_y = np.log(y)

# First difference of log sales
diff_log_y = log_y.diff().dropna()

# Seasonal difference (12 months)
seasonal_diff_log_y = log_y.diff(12).dropna()

# First and seasonal differencing
both_diff_log_y = log_y.diff().diff(12).dropna()

# Record the original test results for reproducibility.
stationarity_rows = []

# Function to run both tests
def stationarity_tests(series, name):
    """Report ADF and KPSS tests using the original session settings."""
    adf_result = adfuller(series, autolag="AIC")
    kpss_result = kpss(
        series,
        regression="c",
        nlags="auto"
    )

    stationarity_rows.append({"Series": name, "ADF_statistic": adf_result[0], "ADF_pvalue": adf_result[1], "KPSS_statistic": kpss_result[0], "KPSS_pvalue": kpss_result[1]})
    print("\n", name)
    print("ADF p-value:", round(adf_result[1], 4))
    print("KPSS p-value:", round(kpss_result[1], 4))

# Run the tests
stationarity_tests(y, "Original Series")
stationarity_tests(log_y, "Log Series")
stationarity_tests(diff_log_y, "First Difference of Log")
stationarity_tests(
    seasonal_diff_log_y,
    "Seasonal Difference of Log"
)
stationarity_tests(
    both_diff_log_y,
    "First and Seasonal Difference of Log"
)

pd.DataFrame(stationarity_rows).to_csv(OUT / "historical_stationarity_tests.csv", index=False)

# Recovered command 9
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Use monthly observations from 2010 through 2021 only
train_series = train.set_index("date")["sales_mwh"].asfreq("MS")

# Model the logarithm of electricity sales
log_train = np.log(train_series)

# Candidate specifications
candidates = [
    ((0, 1, 1), (0, 1, 1, 12)),
    ((1, 1, 1), (0, 1, 1, 12)),
    ((1, 1, 1), (1, 1, 1, 12)),
    ((1, 1, 1), (1, 0, 0, 12)),
    ((1, 1, 1), (1, 0, 1, 12))
]

results = []
fitted_models = {}

for order, seasonal_order in candidates:
    name = f"SARIMA{order}x{seasonal_order}"

    model = SARIMAX(
        log_train,
        order=order,
        seasonal_order=seasonal_order,
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fit = model.fit(disp=False)
    fitted_models[name] = fit

    results.append({
        "Model": name,
        "AIC": fit.aic,
        "BIC": fit.bic,
        "Converged": fit.mle_retvals.get("converged")
    })

# Create model comparison table
comparison = pd.DataFrame(results)

print(comparison.sort_values("BIC").to_string(index=False))

# Save results
comparison.to_csv(
    OUT / "table3_sarima_model_comparison.csv",
    index=False
)

# Recovered command 10
from statsmodels.stats.diagnostic import acorr_ljungbox

diagnostic_results = []

for name, fitted_model in fitted_models.items():

    # Exclude early observations affected by initialization
    residuals = fitted_model.resid.iloc[24:].dropna()

    # Historical convention: model_df=4 for every candidate, even when
    # the actual parameter count differs. Retained for exact comparison.
    # See electricity_residual_diagnostics.py for updated diagnostics.
    # Test residual autocorrelation at 12 and 24 months
    ljung_box = acorr_ljungbox(
        residuals,
        lags=[12, 24],
        model_df=4,
        return_df=True
    )

    diagnostic_results.append({
        "Model": name,
        "LB_pvalue_12": ljung_box.loc[12, "lb_pvalue"],
        "LB_pvalue_24": ljung_box.loc[24, "lb_pvalue"]
    })

diagnostics = pd.DataFrame(diagnostic_results)

print("\nLjung-Box Residual Diagnostic Results:")
print(diagnostics.to_string(index=False))

diagnostics.to_csv(
    OUT / "table4_ljung_box_diagnostics.csv",
    index=False
)

# Recovered command 11
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Define the initial preferred model
model_name = "SARIMA(1, 1, 1)x(1, 0, 1, 12)"

best_model = fitted_models[model_name]

# Actual sales during the evaluation period
test_series = (
    df.set_index("date")["sales_mwh"]
    .loc["2022-01":"2025-12"]
    .asfreq("MS")
)

# Generate 48-month forecasts
prediction = best_model.get_forecast(steps=len(test_series))

# Forecasts and 95% prediction intervals
forecast_log = prediction.predicted_mean
interval_log = prediction.conf_int(alpha=0.05)

# Convert from log scale to original MWh scale
forecast = pd.DataFrame({
    "Actual_MWh": test_series,
    "Forecast_MWh": np.exp(forecast_log),
    "Lower_95": np.exp(interval_log.iloc[:, 0]),
    "Upper_95": np.exp(interval_log.iloc[:, 1])
})

# Identify observations exceeding the upper limit
forecast["Above_Upper_95"] = (
    forecast["Actual_MWh"] > forecast["Upper_95"]
)

print("\nForecast Results:")
print(forecast.head())

print(
    "\nMonths above upper 95% interval:",
    forecast["Above_Upper_95"].sum()
)

# Save the forecast results
forecast.to_csv(
    OUT / "table5_monthly_forecasts.csv",
    index_label="date"
)

# Recovered command 12
import numpy as np
import pandas as pd

# Actual and forecast electricity sales
actual = forecast["Actual_MWh"]
predicted = forecast["Forecast_MWh"]

# Forecast errors
errors = actual - predicted

# Mean Absolute Error
mae = np.mean(np.abs(errors))

# Root Mean Squared Error
rmse = np.sqrt(np.mean(errors ** 2))

# Prediction interval coverage
inside_interval = (
    (actual >= forecast["Lower_95"]) &
    (actual <= forecast["Upper_95"])
)

coverage = inside_interval.mean() * 100

# Months exceeding upper forecast limit
above_upper = (
    actual > forecast["Upper_95"]
).sum()

# Months falling below lower forecast limit
below_lower = (
    actual < forecast["Lower_95"]
).sum()

# Display results
print("\nFORECAST EVALUATION RESULTS")
print("---------------------------")
print(f"MAE: {mae / 1_000_000:.3f} million MWh")
print(f"RMSE: {rmse / 1_000_000:.3f} million MWh")
print(f"95% Prediction Interval Coverage: {coverage:.2f}%")
print(f"Months Above Upper 95% Limit: {above_upper}")
print(f"Months Below Lower 95% Limit: {below_lower}")

# Save the results
evaluation = pd.DataFrame({
    "Metric": [
        "MAE (Million MWh)",
        "RMSE (Million MWh)",
        "95% Interval Coverage (%)",
        "Months Above Upper 95%",
        "Months Below Lower 95%"
    ],
    "Value": [
        mae / 1_000_000,
        rmse / 1_000_000,
        coverage,
        above_upper,
        below_lower
    ]
})

evaluation.to_csv(
    OUT / "table6_forecast_evaluation.csv",
    index=False
)

# Recovered command 13
import numpy as np
import pandas as pd

# The last 12 observed months of the training sample
last_year = train_series.iloc[-12:].to_numpy()

# Repeat the 2021 monthly pattern for all 48 forecast months
seasonal_naive = np.tile(last_year, 4)

# Use the same evaluation sample as SARIMA
actual_values = test_series.to_numpy()

# Calculate benchmark errors
naive_errors = actual_values - seasonal_naive

naive_mae = np.mean(np.abs(naive_errors))
naive_rmse = np.sqrt(np.mean(naive_errors ** 2))

# Create comparison table
benchmark_comparison = pd.DataFrame({
    "Model": [
        "SARIMA(1,1,1)(1,0,1)12",
        "Seasonal Naive"
    ],
    "MAE_Million_MWh": [
        mae / 1_000_000,
        naive_mae / 1_000_000
    ],
    "RMSE_Million_MWh": [
        rmse / 1_000_000,
        naive_rmse / 1_000_000
    ]
})

print("\nSARIMA vs. Seasonal-Naive Benchmark")
print(benchmark_comparison.to_string(index=False))

benchmark_comparison.to_csv(
    OUT / "table7_benchmark_comparison.csv",
    index=False
)

# Recovered command 14
import numpy as np
import pandas as pd

# Actual monthly sales: January 2022 to December 2025
actual = test_series.astype(float)

robustness_results = []
robustness_forecasts = pd.DataFrame(
    {"Actual_MWh": actual}
)

# Evaluate all five previously estimated SARIMA models
for model_name, fitted_model in fitted_models.items():

    # Generate 48 forecasts without re-estimating
    prediction = fitted_model.get_forecast(
        steps=len(actual)
    )

    # Get predicted log sales and 95% intervals
    predicted_log = prediction.predicted_mean
    intervals_log = prediction.conf_int(alpha=0.05)

    # Transform back into MWh
    predicted = np.exp(predicted_log.to_numpy())
    lower = np.exp(intervals_log.iloc[:, 0].to_numpy())
    upper = np.exp(intervals_log.iloc[:, 1].to_numpy())

    actual_values = actual.to_numpy()

    # Calculate forecasting errors
    errors = actual_values - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    bias = np.mean(errors)

    # Check forecast interval performance
    inside = (
        (actual_values >= lower) &
        (actual_values <= upper)
    )

    above = actual_values > upper
    below = actual_values < lower

    # Store evaluation statistics
    robustness_results.append({
        "Model": model_name,
        "MAE_Million_MWh": mae / 1_000_000,
        "RMSE_Million_MWh": rmse / 1_000_000,
        "Bias_Million_MWh": bias / 1_000_000,
        "Coverage_95_Percent": inside.mean() * 100,
        "Months_Above_95": int(above.sum()),
        "Months_Below_95": int(below.sum())
    })

    # Store each model's 48 forecasts
    robustness_forecasts[model_name] = predicted

# Create comparison table
robustness_table = pd.DataFrame(
    robustness_results
)

# Sort models by lowest RMSE
robustness_table = robustness_table.sort_values(
    "RMSE_Million_MWh"
)

print("\nSTEP 11: ROBUSTNESS RESULTS")
print("---------------------------")
print(
    robustness_table.round(3).to_string(index=False)
)

# Save the results
robustness_table.to_csv(
    OUT / "table8_robustness_comparison.csv",
    index=False
)

robustness_forecasts.to_csv(
    OUT / "table9_all_model_forecasts.csv",
    index_label="date"
)

print("\nRobustness comparison files saved!")

# Recovered command 15
# Use the original selected SARIMA model's forecasts
yearly = forecast.copy()

yearly["Year"] = yearly.index.year

# Positive values indicate underprediction
yearly["Error_MWh"] = (
    yearly["Actual_MWh"] - yearly["Forecast_MWh"]
)

yearly["Absolute_Error_MWh"] = (
    yearly["Error_MWh"].abs()
)

yearly["Above_95"] = (
    yearly["Actual_MWh"] > yearly["Upper_95"]
)

yearly_summary = yearly.groupby("Year").agg(
    MAE_MWh=("Absolute_Error_MWh", "mean"),
    Bias_MWh=("Error_MWh", "mean"),
    Months_Above_95=("Above_95", "sum")
)

# Express errors in millions of MWh
yearly_summary["MAE_Million_MWh"] = (
    yearly_summary["MAE_MWh"] / 1_000_000
)

yearly_summary["Bias_Million_MWh"] = (
    yearly_summary["Bias_MWh"] / 1_000_000
)

yearly_summary = yearly_summary[[
    "MAE_Million_MWh",
    "Bias_Million_MWh",
    "Months_Above_95"
]]

print("\nFORECAST PERFORMANCE BY YEAR")
print(yearly_summary.round(3))

yearly_summary.to_csv(
    OUT / "table10_yearly_forecast_performance.csv"
)

# Recovered command 16
import numpy as np
import pandas as pd

interval_results = []

for name, model in fitted_models.items():

    # Generate the 48-month forecast
    prediction = model.get_forecast(steps=48)

    # Obtain 95% prediction intervals
    intervals = prediction.conf_int(alpha=0.05)

    # Convert from logs back to MWh
    lower = np.exp(intervals.iloc[:, 0].to_numpy())
    upper = np.exp(intervals.iloc[:, 1].to_numpy())

    # Calculate interval widths
    widths = upper - lower

    interval_results.append({
        "Model": name,
        "Average_Width_Million_MWh":
            np.mean(widths) / 1_000_000,
        "Final_Month_Width_Million_MWh":
            widths[-1] / 1_000_000
    })

# Create comparison table
interval_table = pd.DataFrame(interval_results)

print("\nPREDICTION INTERVAL WIDTH COMPARISON")
print("------------------------------------")
print(interval_table.round(3).to_string(index=False))

# Save results
interval_table.to_csv(
    OUT / "table11_prediction_interval_widths.csv",
    index=False
)

# Recovered command 17
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Use log electricity sales after first differencing
series = diff_log_y.dropna()

# Create ACF graph
fig, ax = plt.subplots(figsize=(10, 5))

plot_acf(series, lags=36, ax=ax, zero=False)

ax.set_title("ACF of First-Differenced Log Electricity Sales")
ax.set_xlabel("Lag (Months)")
ax.set_ylabel("Autocorrelation")

plt.tight_layout()
plt.savefig(OUT / "figure2_acf.png", dpi=300)
plt.close()

# Recovered command 18
# Create PACF graph
fig, ax = plt.subplots(figsize=(10, 5))

plot_pacf(series, lags=36, ax=ax, zero=False, method="ywm")

ax.set_title("PACF of First-Differenced Log Electricity Sales")
ax.set_xlabel("Lag (Months)")
ax.set_ylabel("Partial Autocorrelation")

plt.tight_layout()
plt.savefig(OUT / "figure3_pacf.png", dpi=300)
plt.close()

# Recovered command 19
# Figure 4: Observed values versus forecasts
fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    train_series.index,
    train_series / 1_000_000,
    label="Estimation sample (2010–2021)"
)

ax.plot(
    test_series.index,
    test_series / 1_000_000,
    label="Actual sales (2022–2025)"
)

ax.plot(
    forecast.index,
    forecast["Forecast_MWh"] / 1_000_000,
    label="SARIMA forecast",
    linestyle="--"
)

ax.fill_between(
    forecast.index,
    forecast["Lower_95"] / 1_000_000,
    forecast["Upper_95"] / 1_000_000,
    alpha=0.2,
    label="95% prediction interval"
)

ax.axvline(
    pd.Timestamp("2022-01-01"),
    color="gray",
    linestyle=":"
)

ax.set_title(
    "SARIMA Forecasts of U.S. Commercial Electricity Sales"
)

ax.set_xlabel("Year")
ax.set_ylabel("Commercial electricity sales (Million MWh)")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT / "figure4_sarima_forecasts.png", dpi=300)
plt.close()

print("Historical outputs saved to:", OUT)
