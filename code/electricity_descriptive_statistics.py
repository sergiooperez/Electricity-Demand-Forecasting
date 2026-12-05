# ==========================================================
# ECON 5371 - Electricity Demand Forecasting
# Author: Sergio O. Perez
#
# Purpose:
# Generate descriptive statistics for monthly U.S.
# commercial electricity sales, 2010-2025.
#
# Input:
# data/clean/commercial_electricity_2010_2025.csv
#
# Output:
# output/descriptive_statistics.csv
# ==========================================================

from pathlib import Path
import pandas as pd

# Define portable repository paths.
ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "output"

OUT.mkdir(parents=True, exist_ok=True)

# Load the validated monthly electricity dataset.
df = pd.read_csv(
    CLEAN / "commercial_electricity_2010_2025.csv",
    parse_dates=["date"]
)

# Confirm sample completeness and valid observations.
assert len(df) == 192
assert df["sales_mwh"].notna().all()
assert (df["sales_mwh"] > 0).all()

# Convert electricity sales into millions of MWh
# to improve readability and economic interpretation.
df["sales_million_mwh"] = df["sales_mwh"] / 1e6

# Generate summary statistics in both measurement units.
summary = df[
    ["sales_mwh", "sales_million_mwh"]
].describe()

# Display the descriptive statistics.
print("\nDESCRIPTIVE STATISTICS")
print(summary.round(4).to_string())

# Export the table for academic replication.
summary.to_csv(
    OUT / "descriptive_statistics.csv",
    index_label="Statistic"
)

print("\nResults saved to:")
print(OUT / "descriptive_statistics.csv")
