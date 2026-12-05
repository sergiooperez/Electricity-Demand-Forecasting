"""
ECON 5371: Time-Series Forecasting
Author: Sergio O. Perez
University of Texas at El Paso

Purpose:
    Compare alternative electricity forecasting models
    using expanding-window rolling-origin validation.

Input:
    data/clean/Commercial Electricity Sales_2010_to_2025.csv

Outputs:
    Rolling-origin forecast comparisons and
    individual monthly forecast results.

Output directory:
    output/trend_stationarity_results/

Validation period:
    January 2018 through December 2019.

Model selection:
    Based on out-of-sample MAE and RMSE without using
    observations from the 2022–2025 evaluation period.

Required libraries:
    pandas, numpy, statsmodels.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ----------------------------------------------------
# 1. INPUT AND OUTPUT
# ----------------------------------------------------

# Define portable paths to ensure reproducibility.
ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"

CSV_FILE = CLEAN / "Commercial Electricity Sales_2010_to_2025.csv"

OUT = ROOT / "output" / "trend_stationarity_results"
OUT.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------
# 2. LOAD AND CLEAN ELECTRICITY DATA
# -------------------------------------------------------

raw = pd.read_csv(CSV_FILE, skiprows=2)

# Original file has three columns: Year, MONTH, Sales.
raw = raw.iloc[:, :3].copy()
raw.columns = ["Year", "MONTH", "commercial_sales_mwh"]

for col in ["Year", "MONTH"]:
    raw[col] = pd.to_numeric(raw[col], errors="coerce")

raw["commercial_sales_mwh"] = pd.to_numeric(
    raw["commercial_sales_mwh"]
       .astype(str)
       .str.replace(",", "", regex=False),
    errors="coerce"
)

raw = raw.dropna(
    subset=["Year", "MONTH", "commercial_sales_mwh"]
)

raw = raw.loc[
    raw["Year"].between(2010, 2025)
    & raw["MONTH"].between(1, 12)
].copy()

raw["date"] = pd.to_datetime(
    dict(
        year=raw["Year"].astype(int),
        month=raw["MONTH"].astype(int),
        day=1
    )
)

raw = raw.set_index("date").sort_index()

y = raw["commercial_sales_mwh"].loc[
    "2010-01":"2021-12"
].asfreq("MS")

if len(y) != 144 or y.isna().any() or (y <= 0).any():
    raise ValueError(
        "Expected 144 complete positive monthly observations "
        "from January 2010 through December 2021."
    )

log_y = np.log(y)

# -------------------------------------------------------
# 3. DETERMINISTIC TREND AND MONTHLY INDICATORS
# -------------------------------------------------------

def exog(index):
    """
    Construct a deterministic time trend and monthly
    seasonal indicators for the trend-stationary model.

    Parameters:
        index: Monthly datetime index.

    Returns:
        Explanatory variables for model estimation
        and forecasting.
    """
    t = (index.year - 2010) * 12 + index.month - 1

    X = pd.DataFrame(
        {
            "constant": np.ones(len(index)),
            "time": np.asarray(t, dtype=float) / 12.0
        },
        index=index
    )

    for month in range(2, 13):
        X[f"month_{month:02d}"] = (
            index.month == month
        ).astype(float)

    return X

# -------------------------------------------------------
# 4. MODEL SPECIFICATIONS
# -------------------------------------------------------

models = {
    "Seasonal SARIMA": {
        "order": (0, 1, 1),
        "seasonal_order": (0, 1, 1, 12),
        "use_exog": False
    },

    "Trend-stationary model": {
        "order": (1, 0, 1),
        "seasonal_order": (1, 0, 0, 12),
        "use_exog": True
    },

    "Original SARIMA": {
        "order": (1, 1, 1),
        "seasonal_order": (1, 0, 1, 12),
        "use_exog": False
    },

    "Simplified seasonal SARIMA": {
        "order": (0, 0, 1),
        "seasonal_order": (0, 1, 0, 12),
        "use_exog": False
    },

    "Alternative seasonal SARIMA": {
        "order": (0, 1, 1),
        "seasonal_order": (0, 1, 0, 12),
        "use_exog": False
    }
}

# -------------------------------------------------------
# 5. ROLLING-ORIGIN VALIDATION
# -------------------------------------------------------

# Every forecast is ONE month ahead.
# Training expands from December 2017 onward.

validation_dates = pd.date_range(
    "2018-01-01",
    "2019-12-01",
    freq="MS"
)

records = []

for target_date in validation_dates:

    history = log_y.loc[:target_date - pd.offsets.MonthBegin(1)]
    actual = float(y.loc[target_date])

    print(f"Evaluating {target_date:%Y-%m}")

    for name, spec in models.items():

        try:
            X_train = (
                exog(history.index)
                if spec["use_exog"]
                else None
            )

            X_future = (
                exog(pd.DatetimeIndex([target_date]))
                if spec["use_exog"]
                else None
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                model = SARIMAX(
                    history,
                    exog=X_train,
                    order=spec["order"],
                    seasonal_order=spec["seasonal_order"],
                    trend="n",
                    enforce_stationarity=True,
                    enforce_invertibility=True
                )

                fit = model.fit(
                    disp=False,
                     method="powell",
                     maxiter=1000
                )

                if not fit.mle_retvals.get("converged", False):
                    print(
                        f"NONCONVERGENCE: {name}, "
                        f"date={target_date}, "
                        f"iterations={fit.mle_retvals.get('iterations')}, "
                        f"warning_flag={fit.mle_retvals.get('warnflag')}"
                    )

                if not fit.mle_retvals.get("converged", False):
                    print(
                        f"NONCONVERGENCE: {name}, "
                        f"forecast date={target_date}, "
                        f"iterations={fit.mle_retvals.get('iterations')}"
                        f"warning flag={fit.mle_retvals.get('warnflag')}, "
                        f"gradient={fit.mle_retvals.get('gopt')}"
                    )

                forecast_log = float(
                    fit.get_forecast(
                        steps=1,
                        exog=X_future
                    ).predicted_mean.iloc[0]
                )

            prediction = float(np.exp(forecast_log))

            records.append({
                "date": target_date,
                "model": name,
                "actual_mwh": actual,
                "forecast_mwh": prediction,
                "error_mwh": actual - prediction,
                "converged": bool(
                    fit.mle_retvals.get("converged", False)
                )
            })

        except Exception as exc:
            print(f"  {name} failed: {exc}")
            continue

    # Seasonal-naive forecast:
    # same month of the preceding year.
    naive = float(y.loc[target_date - pd.DateOffset(years=1)])

    records.append({
        "date": target_date,
        "model": "Seasonal naive",
        "actual_mwh": actual,
        "forecast_mwh": naive,
        "error_mwh": actual - naive,
        "converged": True
    })

# -------------------------------------------------------
# 6. CHECK RESULTS AND CALCULATE ACCURACY
# -------------------------------------------------------

forecasts = pd.DataFrame(records)

if forecasts.empty:
    raise ValueError("No forecasts were produced.")

expected_models = list(models.keys()) + ["Seasonal naive"]

for name in expected_models:
    subset = forecasts.loc[forecasts["model"] == name]

    if len(subset) != 24:
        raise ValueError(
            f"{name}: expected 24 forecasts, got {len(subset)}."
        )

    if not subset["converged"].all():
        print(f"WARNING: {name} had nonconverged fits.")

summary = (
    forecasts.groupby("model")
    .agg(
        MAE_MWh=(
            "error_mwh",
            lambda x: np.mean(np.abs(x))
        ),
        RMSE_MWh=(
            "error_mwh",
            lambda x: np.sqrt(np.mean(np.square(x)))
        ),
        forecasts=("error_mwh", "count"),
        all_converged=("converged", "all")
    )
    .reset_index()
    .sort_values("RMSE_MWh")
)

summary["MAE_million_MWh"] = summary["MAE_MWh"] / 1e6
summary["RMSE_million_MWh"] = summary["RMSE_MWh"] / 1e6

# -------------------------------------------------------
# 7. SAVE RESULTS
# -------------------------------------------------------

forecasts.to_csv(
    OUT / "rolling_origin_forecasts.csv",
    index=False
)

summary.to_csv(
    OUT / "rolling_origin_comparison.csv",
    index=False
)

print("\nROLLING-ORIGIN VALIDATION RESULTS")
print(
    summary[
        [
            "model",
            "MAE_million_MWh",
            "RMSE_million_MWh",
            "forecasts",
            "all_converged"
        ]
    ].to_string(index=False)
)

print("\nFiles saved in:", OUT.resolve())