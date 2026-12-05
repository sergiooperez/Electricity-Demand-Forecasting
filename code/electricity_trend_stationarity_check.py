"""
ECON 5371: Time-Series Forecasting
Author: Sergio O. Perez
University of Texas at El Paso

Purpose:
    Examine trend stationarity and evaluate alternative
    forecasting models for U.S. commercial electricity sales.

Input:
    data/clean/Commercial Electricity Sales_2010_to_2025.csv

Outputs:
    Stationarity tests, model validation results,
    forecast comparisons, and generated figures.

Output directory:
    output/trend_stationarity_results/

Sample period:
    January 2010 through December 2025.

Required libraries:
    pandas, numpy, statsmodels, matplotlib.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.regression.linear_model import OLS
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

# Define portable repository paths for reproducibility.
ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"

CSV_FILE = CLEAN / "Commercial Electricity Sales_2010_to_2025.csv"
DATE_COLUMN = "date"
SALES_COLUMN = "commercial_sales_mwh"

# Store statistical results in the designated output folder.
OUT = ROOT / "output" / "trend_stationarity_results"
OUT.mkdir(parents=True, exist_ok=True)


raw = pd.read_csv(CSV_FILE, skiprows=2)

# Match the columns in the electricity sales file
raw.columns = ['Year', 'MONTH', 'commercial_sales_mwh']

# Convert year and month into numbers
raw['Year'] = pd.to_numeric(raw['Year'], errors='coerce')
raw['MONTH'] = pd.to_numeric(raw['MONTH'], errors='coerce')

# Remove invalid year and month entries
raw = raw.dropna(subset=['Year', 'MONTH'])

# Keep valid months only
raw = raw[raw['MONTH'].between(1, 12)]

# Create the monthly date column
raw['date'] = pd.to_datetime(
    dict(
        year=raw['Year'].astype(int),
        month=raw['MONTH'].astype(int),
        day=1
    ),
    errors='coerce'
)

raw = raw.dropna(subset=['date'])

# Convert electricity sales to numeric values
raw['commercial_sales_mwh'] = pd.to_numeric(
    raw['commercial_sales_mwh']
    .astype(str)
    .str.replace(',', '', regex=False),
    errors='coerce'
)

# Set date as the index and sort chronologically
raw = raw.set_index('date').sort_index()

# Select January 2010 through December 2025
y = raw.loc[
    '2010-01':'2025-12',
    'commercial_sales_mwh'
].asfreq('MS')

# Verify the 192 monthly observations
if len(y) != 192 or y.isna().any() or (y <= 0).any():
    raise ValueError(
        'Expected 192 consecutive positive monthly observations.'
    )

log_y = np.log(y)

# Use only observations before 2022 for estimation
train = log_y.loc[:'2021-12']


# Remove deterministic monthly means only for a supplemental deseasonalized test.
# The time trend is deliberately NOT removed here, since ct tests must detect it.
months = pd.get_dummies(train.index.month, drop_first=True, dtype=float)
months.index = train.index
month_fit = OLS(train, np.column_stack((np.ones(len(train)), months.to_numpy()))).fit()
deseason = pd.Series(train.to_numpy() - (month_fit.fittedvalues - month_fit.params.iloc[0]), index=train.index)

def tests(s, name):
    adf = adfuller(s, regression='ct', autolag='AIC')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # KPSS lookup-table boundary warnings
        kp = kpss(s, regression='ct', nlags='auto')
    return {'series': name, 'ADF statistic': adf[0], 'ADF p-value': adf[1],
            'ADF lags': adf[2], 'KPSS statistic': kp[0],
            'KPSS p-value (table bound if .01/.10)': kp[1], 'KPSS lags': kp[2]}

results = pd.DataFrame([tests(train, 'Log sales, raw monthly'),
                        tests(deseason, 'Log sales, monthly means removed')])
print('\nTREND-STATIONARITY TESTS (2010-2021):\n', results.to_string(index=False))
results.to_csv(OUT / 'trend_stationarity_tests.csv', index=False)

# Deterministic intercept, centered linear time trend, and 11 month indicators.
# SARIMAX error is ARMA(1,1) with seasonal AR(1), and NO differencing (d=D=0).
def exog(index):
    t = (index.year - 2010) * 12 + index.month - 1
    X = pd.DataFrame({'constant': np.ones(len(index)), 'time': t / 12.0}, index=index)
    for m in range(2, 13):
        X[f'month_{m:02d}'] = (index.month == m).astype(float)
    return X.astype(float)

# One fixed origin in Dec 2017 for a 24-month historical validation window.
fit_y = log_y.loc[:'2017-12']
valid_y = log_y.loc['2018-01':'2019-12']
options = {
    'Trend + month dummies + stationary ARMA errors': dict(
        order=(1, 0, 1), seasonal_order=(1, 0, 0, 12), use_exog=True),
    'Original SARIMA(1,1,1)(1,0,1)12': dict(
        order=(1, 1, 1), seasonal_order=(1, 0, 1, 12), use_exog=False),
    'Seasonal SARIMA(0,1,1)(0,1,1)12': dict(
        order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), use_exog=False),
}

def fit_and_predict(spec, fitted, future):
    X_fit = exog(fitted.index) if spec['use_exog'] else None
    X_future = exog(future.index) if spec['use_exog'] else None
    model = SARIMAX(fitted, exog=X_fit, order=spec['order'],
                    seasonal_order=spec['seasonal_order'], trend='n',
                    enforce_stationarity=True, enforce_invertibility=True)
    res = model.fit(disp=False, maxiter=500)
    pred = res.get_forecast(steps=len(future), exog=X_future).predicted_mean
    pred.index = future.index
    return res, np.exp(pred)  # original-scale forecast median, comparable to prior paper

validation = []
for name, spec in options.items():
    try:
        fit_res, pred = fit_and_predict(spec, fit_y, valid_y)
        e = np.exp(valid_y) - pred
        validation.append({'Model': name, 'MAE MWh': np.abs(e).mean(),
                           'RMSE MWh': np.sqrt((e ** 2).mean()),
                           'Converged': fit_res.mle_retvals.get('converged', False)})
    except Exception as exc:
        print(f'FAILED {name}: {exc}')

# Matching fixed-origin seasonal-naive forecast: repeat monthly pattern from 2017.
naive_base = np.exp(fit_y).loc['2017-01':'2017-12'].to_numpy()
naive_pred = np.tile(naive_base, 2)
e_naive = np.exp(valid_y).to_numpy() - naive_pred
validation.append({'Model': 'Fixed-origin seasonal naive',
                   'MAE MWh': np.abs(e_naive).mean(),
                   'RMSE MWh': np.sqrt(np.mean(e_naive ** 2)),
                   'Converged': True})
comparison = pd.DataFrame(validation).sort_values('RMSE MWh')
comparison.to_csv(OUT / 'pre2020_validation.csv', index=False)
print('\nPRE-2020 VALIDATION (Dec 2017 origin, Jan 2018-Dec 2019):\n',
      comparison.to_string(index=False))

# Refit the trend-stationary candidate on all data available by Dec 2021.
trend_spec = options['Trend + month dummies + stationary ARMA errors']
trend_res, trend_pred = fit_and_predict(trend_spec, train, log_y.loc['2022-01':'2025-12'])
trend_err = y.loc['2022-01':'2025-12'] - trend_pred
print('\nTREND MODEL FIXED-ORIGIN HOLDOUT (EXPLORATORY; do not select using this):')
print('MAE (million MWh):', round(np.abs(trend_err).mean() / 1e6, 3))
print('RMSE (million MWh):', round(np.sqrt((trend_err ** 2).mean()) / 1e6, 3))
print('Ljung-Box p at lag 24:',
      acorr_ljungbox(trend_res.resid, lags=[24], return_df=True)['lb_pvalue'].iloc[0])
print('Trend model converged:', trend_res.mle_retvals.get('converged', False))
pd.DataFrame({'actual_mwh': y.loc['2022-01':'2025-12'],
              'trend_model_median_forecast_mwh': trend_pred,
              'error_mwh': trend_err}).to_csv(OUT / 'trend_model_2022_2025_forecasts.csv', index_label='date')

plt.figure(figsize=(11, 5))
plt.plot(y.index, y.to_numpy() / 1e6, label='Actual')
plt.plot(trend_pred.index, trend_pred.to_numpy() / 1e6, label='Trend model fixed-origin forecast')
plt.axvline(pd.Timestamp('2022-01-01'), linestyle='--', linewidth=1)
plt.ylabel('Commercial electricity sales (million MWh)')
plt.xlabel('Year')
plt.title('Trend-stationary model versus actual electricity sales')
plt.legend()
plt.tight_layout()
plt.savefig(OUT / 'trend_model_forecast.png', dpi=180)
print('\nSaved outputs to', OUT.resolve())
