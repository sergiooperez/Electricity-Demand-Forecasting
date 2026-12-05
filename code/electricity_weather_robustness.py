"""
ECON 5371: Time-Series Forecasting
Author: Sergio O. Perez
University of Texas at El Paso

Purpose:
    Prepare monthly NOAA heating and cooling degree-day
    observations for electricity demand forecasting.

Inputs:
    data/raw/Average Temperature (Cooling).csv
    data/raw/Average Temperature (Heating).csv

Output:
    data/clean/noaa_monthly_weather_2010_2025.csv

Sample period:
    January 2010 through December 2025.

Required library:
    pandas.
"""

from pathlib import Path
import pandas as pd

# Define portable repository paths for reproducibility.
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"

CLEAN.mkdir(parents=True, exist_ok=True)

# Load the original NOAA cooling degree-day observations.
cooling = pd.read_csv(
    RAW / "Average Temperature (Cooling).csv",
    skiprows=1
)

# Load the original NOAA heating degree-day observations.
heating = pd.read_csv(
    RAW / "Average Temperature (Heating).csv",
    skiprows=1
)

# Rename variables
cooling = cooling.rename(columns={"Value": "CDD"})
heating = heating.rename(columns={"Value": "HDD"})

# Combine by month
weather = cooling.merge(
    heating,
    on="Date",
    validate="one_to_one"
)

# Convert dates from YYYYMM to proper monthly dates
weather["date"] = pd.to_datetime(
    weather["Date"].astype(str),
    format="%Y%m"
)

weather = weather[["date", "CDD", "HDD"]]

# Sort monthly weather observations chronologically.
weather = weather.sort_values("date").reset_index(drop=True)

# Verify the complete monthly study period.
expected_dates = pd.date_range(
    start="2010-01-01",
    end="2025-12-01",
    freq="MS"
)

assert len(weather) == 192, "Incorrect number of observations."
assert pd.DatetimeIndex(weather["date"]).equals(expected_dates)
assert not weather.isna().any().any(), "Missing weather data."
assert (weather["CDD"] >= 0).all()
assert (weather["HDD"] >= 0).all()

# Save the processed weather dataset for subsequent models.
weather.to_csv(
    CLEAN / "noaa_monthly_weather_2010_2025.csv",
    index=False
)

print("Weather dataset validation successful.")

print(weather.head(12))
print("\nTotal observations:", len(weather))
print("\nMissing values:")
print(weather.isna().sum())
