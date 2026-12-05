# Forecasting U.S. Commercial Electricity Demand in an Era of Data-Center Expansion

## A Seasonal Time-Series Analysis of Monthly Electricity Sales, 2010–2025

**Author:** Sergio O. Perez  
**Institution:** University of Texas at El Paso  
**Course:** ECON 5371 — Time-Series Forecasting  
**Year:** 2026  

## Research Deliverables

- [Interactive Research Dashboard](https://sergiooperez.github.io/Electricity-Demand-Forecasting/)
- [Final Research Paper](paper/Forecasting_Electricity_Demand_Sergio_O_Perez.pdf)
- [Python Replication Scripts](code/)
- [Original Source Data](data/raw/)
- [Cleaned Research Data](data/clean/)
- [Statistical Results and Figures](output/)
- [Software Requirements](requirements.txt)

## 1. Project Description

This research examines whether historical patterns in U.S. commercial electricity sales can accurately forecast electricity consumption during the recent expansion of artificial intelligence and data-center activity.

The study uses monthly electricity sales from January 2010 through December 2025 and applies seasonal time-series forecasting models to evaluate whether observed electricity consumption during 2022–2025 exceeded historical forecasts.

The analysis also examines whether accounting for weather conditions, incorporating a temporary pandemic intervention, and updating forecasts with newly available observations improves forecasting accuracy.

### Research Question

To what extent can historical U.S. commercial electricity-sales patterns forecast future electricity consumption, and do observed sales during the recent expansion of data-center activity fall outside forecast intervals estimated from earlier demand patterns?

The study evaluates predictive accuracy rather than attempting to establish a causal relationship between AI data-center expansion and aggregate commercial electricity consumption.

## 2. Data Sources

### 2.1 U.S. Energy Information Administration (EIA)

Source: Form EIA-861M, formerly Form EIA-826.

URL:
https://www.eia.gov/electricity/data/eia861m/

Variable: Monthly U.S. commercial electricity sales.

Measurement: Megawatt-hours (MWh).

Frequency: Monthly.

Sample period: January 2010–December 2025.

Total observations: 192.

Historical electricity sales are available through the EIA sales and revenue historical workbook.

The extracted electricity sales CSV used by the Python scripts is:

data/clean/Commercial Electricity Sales_2010_to_2025.csv

The original workbook and its exact extraction procedure remain to be documented.

### 2.2 National Oceanic and Atmospheric Administration (NOAA)

Source: National Centers for Environmental Information.

Climate at a Glance:
https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/

Variables:

- Cooling Degree Days (CDD)
- Heating Degree Days (HDD)

Geographic coverage: Contiguous United States.

Frequency: Monthly.

Sample period: January 2010–December 2025.

Original input files:

- data/raw/Average Temperature (Cooling).csv
- data/raw/Average Temperature (Heating).csv

The NOAA observations are processed and merged with monthly commercial electricity sales.

### 2.3 Federal Reserve Economic Data (FRED)

Series: Industrial Production: Utilities: Commercial and Other Electricity Sales.

Series ID: IPN22112CS.

URL:
https://fred.stlouisfed.org/series/IPN22112CS

Frequency: Monthly.

The FRED series provides a supplementary comparison with the general pattern of commercial electricity activity.

It is not used as the dependent variable in the principal forecasting models.

## 3. Sample Construction

The complete dataset contains 192 monthly observations.

| Sample | Period | Observations |
|---|---|---:|
| Full sample | January 2010–December 2025 | 192 |
| Estimation sample | January 2010–December 2021 | 144 |
| Pre-pandemic validation | January 2018–December 2019 | 24 |
| Evaluation sample | January 2022–December 2025 | 48 |

The Python scripts validate the completeness of the monthly dates, the absence of missing observations, and the positivity of electricity sales.

The final merged dataset contains:

| Variable | Description |
|---|---|
| date | Monthly observation date |
| sales_mwh | Commercial electricity sales in MWh |
| CDD | Cooling degree days |
| HDD | Heating degree days |

Electricity sales are logarithmically transformed for model estimation. Weather variables are standardized using estimation-period means and standard deviations.

## 4. Methodology

The study employs the following statistical procedures:

- Descriptive statistics
- Augmented Dickey-Fuller stationarity tests
- KPSS stationarity tests
- Autocorrelation and partial autocorrelation analysis
- Seasonal ARIMA estimation
- Seasonal-naive benchmarking
- Trend-stationarity analysis
- Rolling-origin model validation
- Ljung-Box residual diagnostics
- Exploratory Diebold-Mariano forecast comparison
- Weather-adjusted SARIMAX forecasting
- Pandemic intervention analysis
- Fixed-origin and rolling-origin forecast comparisons

The primary forecasting model is:

SARIMA(0,1,1)(0,1,1,12)

This specification was selected using forecasting performance during the 2018–2019 rolling-origin validation period.

Forecast accuracy is evaluated using mean absolute error (MAE), root mean squared error (RMSE), mean forecast error, prediction-interval coverage, and underprediction frequency, where applicable.

The final fixed-origin forecasts use observations through December 2021.

The rolling-origin forecasts update the model state with subsequently observed monthly electricity sales while holding estimated model parameters fixed.

## 5. Software Requirements

The analysis was conducted using Python in the Positron integrated development environment.

### Python Environment

Python version: 3.11.13

Conda environment: econ5371

### Principal Python Libraries

| Library | Version |
|---|---|
| NumPy | 2.2.6 |
| pandas | 3.0.6 |
| SciPy | 1.15.3 |
| Matplotlib | 3.11.2 |
| statsmodels | 0.15.0 |

The principal package versions are also recorded in requirements.txt.

The original environment passed the pip dependency compatibility check. Installation in a fresh environment remains to be verified.

## 6. Repository Structure

    Electricity-Demand-Forecasting/
    |
    |-- data/
    |   |-- raw/
    |   |-- clean/
    |
    |-- code/
    |   |-- archive/
    |
    |-- output/
    |   |-- trend_stationarity_results/
    |
    |-- paper/
    |-- dashboard/
    |-- docs/
    |-- README.md
    |-- requirements.txt
    |-- .gitignore

### Folder Descriptions

- data/raw/: Original downloaded weather and supplementary FRED data.
- data/clean/: Extracted and processed datasets used in statistical estimation.
- code/: Python data preparation and forecasting scripts.
- code/archive/: Exploratory analyses excluded from the final paper.
- output/: Statistical tables, forecast results, diagnostic tests, and figures.
- paper/: Research paper in PDF format.
- dashboard/: Quarto dashboard source files.
- docs/: Intended location of the rendered dashboard website.

## 7. Replication Instructions

### Step 1. Clone the Repository

```bash
git clone https://github.com/sergiooperez/Electricity-Demand-Forecasting.git

cd Electricity-Demand-Forecasting
```

### Step 2. Create the Python Environment

```bash
conda create -n econ5371 python=3.11.13 -y

conda activate econ5371
```

### Step 3. Install the Required Libraries

```bash
python -m pip install -r requirements.txt
```

Verify dependency compatibility:

```bash
python -m pip check
```

### Step 4. Prepare Electricity Sales Data

```bash
python code/electricity_analysis.py
```

Output:

- `data/clean/commercial_electricity_2010_2025.csv`

The script validates 192 monthly electricity sales observations.

### Verify Original EIA Data Extraction

The original monthly commercial electricity sales data
are preserved in the following EIA workbook:

`data/raw/sales_revenue.xlsx`

The data were extracted from the US-YTD worksheet using:

- Column A: Year
- Column B: Month
- Column I: Commercial electricity sales (MWh)

To reproduce and verify the original data extraction, run:

```bash
python code/electricity_extract_eia.py
```

The extraction is restricted to January 2010 through
December 2025.

Verification results:

- Total monthly observations: 192
- Exact matches: 192
- Different observations: 0
- Missing observations: 0
- Maximum absolute difference: 0 MWh

Output:

`data/clean/eia_extracted_2010_2025.csv`

The extracted dataset matches the validated research
dataset exactly. The original research data are preserved
without modification.


### Generate Descriptive Statistics

After preparing the cleaned electricity sales dataset, run:

```bash
python code/electricity_descriptive_statistics.py
```

This script calculates descriptive statistics for the
192 monthly observations from January 2010 through
December 2025.

Statistics include the mean, standard deviation,
minimum, maximum, median, and quartiles.

Results are reported in MWh and million MWh.

Output:

- `output/descriptive_statistics.csv`


### Step 4A. Reproduce the Original Historical Analysis

Run the historical replication script after preparing
the cleaned electricity sales dataset.

```bash
python code/electricity_historical_analysis.py
```

This script reproduces the original statistical analysis
recovered from IPython Session 134.

The original estimation settings are preserved to ensure
consistency with the historical results reported in the paper.

The script generates:

- ADF and KPSS stationarity tests.
- Original SARIMA model comparisons.
- Ljung-Box residual diagnostics.
- Fixed-origin forecasts.
- Forecast accuracy statistics.
- Seasonal-naive benchmark comparisons.
- Model robustness comparisons.
- Annual forecast performance.
- Prediction interval widths.
- Four historical forecasting and diagnostic figures.

All 14 generated files are saved in:

output/historical_replication/

### Replication Verification

All nine regenerated historical CSV tables were compared
against the original statistical output files using
byte-for-byte file comparisons.

All nine tables matched exactly.

The historical results use the default L-BFGS optimizer
without imposing stationarity and invertibility constraints.
Subsequent forecasting analyses use different estimation
settings, including Powell optimization and parameter
constraints.

These methodological differences explain why the historical
and subsequent forecasting accuracy statistics are not
numerically identical.

### Generate the FRED and EIA Comparison

Run:

```bash
python code/electricity_fred_comparison.py
```

This script compares monthly EIA commercial electricity
sales with the supplementary FRED industrial production
index (IPN22112CS).

Both series are normalized to January 2010 = 100
to facilitate comparison.

The comparison includes 192 monthly observations
from January 2010 through December 2025.

Results:

- Monthly observations: 192
- Missing observations: 0
- Correlation coefficient: 0.3787

Outputs:

- `output/fred_eia_comparison.csv`
- `output/fred_eia_comparison.png`

The FRED series serves as supplementary descriptive
evidence rather than an identical measure of EIA
commercial electricity sales.


### Step 5. Prepare NOAA Weather Data

```bash
python code/electricity_weather_robustness.py
```

Output:

- data/clean/noaa_monthly_weather_2010_2025.csv

The script combines and validates monthly heating and cooling degree days.

### Step 6. Merge Electricity and Weather Data

```bash
python code/electricity_weather_merge.py
```

Output:

- data/clean/electricity_sales_weather_2010_2025.csv

Expected observations: 192.

Expected missing values: zero.

### Step 7. Conduct Trend-Stationarity Analysis

```bash
python code/electricity_trend_stationarity_check.py
```

Principal outputs:

- trend_stationarity_tests.csv
- pre2020_validation.csv
- trend_model_2022_2025_forecasts.csv
- trend_model_forecast.png

### Step 8. Conduct Rolling-Origin Model Validation

```bash
python code/electricity_rolling_validation.py
```

Outputs:

- rolling_origin_comparison.csv
- rolling_origin_forecasts.csv

The script evaluates forecasting performance during January 2018–December 2019.

### Step 9. Conduct the Rolling Diebold-Mariano Comparison

```bash
python code/electricity_rolling_dm_test.py
```

Outputs:

- rolling_dm_comparison.csv
- rolling_dm_ljung_box.csv

The script compares the selected SARIMA model with the seasonal-naive benchmark using 24 paired one-month-ahead forecast errors.

### Step 10. Conduct Residual Diagnostics

```bash
python code/electricity_residual_diagnostics.py
```

Outputs:

- selected_sarima_ljung_box.csv
- selected_sarima_model_summary.txt

The script evaluates residual autocorrelation at lags 12 and 24.

### Step 11. Estimate the Weather-Adjusted Model

```bash
python code/electricity_weather_sarimax.py
```

Outputs:

- weather_adjusted_forecasts.csv
- weather_adjusted_forecast.png

### Step 12. Compare Weather and Baseline Models

```bash
python code/electricity_weather_comparison.py
```

Outputs:

- weather_model_comparison.csv
- weather_model_monthly_forecasts.csv
- weather_model_comparison.png

### Step 13. Conduct Pandemic Robustness Analysis

```bash
python code/electricity_pandemic_robustness.py
```

Outputs:

- pandemic_model_comparison.csv
- pandemic_model_monthly_forecasts.csv
- pandemic_model_comparison.png
- pandemic_coefficient_diagnostics.csv

The temporary pandemic intervention covers March through December 2020.

### Step 14. Compare Fixed-Origin and Rolling-Origin Forecasts

```bash
python code/electricity_post2022_rolling.py
```

Outputs:

- post2022_rolling_forecasts.csv
- post2022_rolling_summary.csv
- post2022_rolling_comparison.png

Statistical outputs from Steps 7–14 are stored in:

output/trend_stationarity_results/

## 8. Principal Empirical Findings

### 8.1 Pre-Pandemic Model Validation

| Model | MAE | RMSE |
|---|---:|---:|
| Selected seasonal SARIMA | 1.6642 | 2.0953 |
| Seasonal naive | 2.1845 | 2.8616 |

Forecast errors are measured in million MWh.

The selected seasonal SARIMA model performs better than the seasonal-naive benchmark during pre-pandemic validation.

The exploratory Diebold-Mariano comparison produces:

- Test statistic: -1.9402
- Approximate p-value: 0.0647

The difference is not statistically significant at the 5 percent level under the implemented test.

### 8.2 Residual Diagnostics

| Ljung-Box lag | Statistic | p-value |
|---|---:|---:|
| 12 | 14.88583 | 0.136280 |
| 24 | 25.40966 | 0.277888 |

The tests do not detect statistically significant residual autocorrelation at the tested lags.

### 8.3 Weather and Pandemic Robustness

| Model | MAE | RMSE |
|---|---:|---:|
| Baseline SARIMA | 8.6794 | 9.6093 |
| Weather-adjusted SARIMAX | 7.8492 | 8.7399 |
| Weather and pandemic SARIMAX | 9.4219 | 10.3845 |

Incorporating observed weather conditions reduces conditional MAE by approximately 9.6 percent.

Adding the temporary pandemic intervention increases MAE by approximately 20 percent relative to the weather-only model.

### 8.4 Fixed-Origin and Rolling-Origin Forecasts

| Year | Fixed-Origin MAE | Rolling-Origin MAE |
|---|---:|---:|
| 2022 | 4.6898 | 2.2501 |
| 2023 | 6.1352 | 1.9227 |
| 2024 | 9.7443 | 1.6375 |
| 2025 | 14.1481 | 1.9017 |
| Overall | 8.6794 | 1.9280 |

All forecast errors are measured in million MWh.

Rolling-origin forecasts reduce overall MAE by approximately 77.8 percent relative to fixed-origin forecasts.

The fixed-origin model underpredicts 47 of 48 months, while the rolling-origin model underpredicts 30 of 48 months.

These findings demonstrate the importance of forecast horizons and newly available observations when evaluating electricity demand forecasts.

## 9. Research Limitations

The analysis does not directly measure AI data-center electricity consumption and therefore cannot establish a causal relationship between data-center expansion and aggregate commercial electricity sales.

Weather-conditioned forecasts incorporate observed weather conditions during the evaluation period rather than advance weather predictions.

The pandemic intervention represents a temporary disruption and does not explicitly model the subsequent return to offices or broader commercial economic recovery.

Differences between fixed-origin and rolling-origin forecasts reflect both forecast horizon and differences in available information.

Prediction-interval coverage varies across model specifications. Consequently, systematic point-forecast underprediction does not necessarily establish that realized consumption exceeded well-calibrated probabilistic expectations.

## 10. Archived Analysis

The following exploratory script is retained for transparency:

code/archive/electricity_dm_test.py

The original fixed-origin Diebold-Mariano comparison is excluded from the final research findings because its statistical implementation and interpretation require additional verification.

It should not be executed as part of the principal replication procedure.

The retained comparison is implemented in:

code/electricity_rolling_dm_test.py

## 11. Research Paper and Dashboard

The research paper is located in the paper/ directory.

The dashboard/ directory is reserved for the Quarto dashboard source files.

The docs/ directory is reserved for the rendered dashboard website.

Dashboard rendering instructions and the published dashboard URL will be added once the dashboard is completed.

## 12. Reproducibility Status

All 11 existing active Python scripts have been executed successfully in the original project environment.

The principal rolling-validation, residual-diagnostic, weather, pandemic, and fixed-versus-rolling forecast results have been reproduced.

Remaining verification includes:

- Original EIA workbook and extraction documentation.
- Reproduction of every historical table and figure.
- Verification of all required software dependencies.
- Installation in a fresh Python environment.
- Completion and rendering of the Quarto dashboard.
- End-to-end repository replication testing.

## 13. Author

Sergio O. Perez

University of Texas at El Paso

ECON 5371 — Time-Series Forecasting

2026