# ECON 5371 - Electricity Demand Forecasting
# Author: Sergio O. Perez
#
# Purpose:
# Compare EIA commercial electricity sales with the
# supplementary FRED electricity sales index.
#
# Both series are normalized to January 2010 = 100.
# ==========================================================

from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Define portable repository paths.
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "output"

OUT.mkdir(parents=True, exist_ok=True)

# 1. Load the validated EIA electricity dataset.
eia = pd.read_csv(
    CLEAN / "commercial_electricity_2010_2025.csv",
    parse_dates=["date"]
)

# 2. Locate the original FRED dataset.
fred_files = list(RAW.glob("Industrial*.csv"))

assert len(fred_files) == 1, (
    "Expected exactly one FRED electricity CSV file."
)

fred = pd.read_csv(fred_files[0])

# 3. Prepare the FRED observations.
fred["date"] = pd.to_datetime(
    fred["observation_date"],
    format="%m/%d/%y"
)

fred["fred_index"] = pd.to_numeric(
    fred["IPN22112CS"],
    errors="coerce"
)

fred = fred[["date", "fred_index"]]

# Restrict FRED observations to the research period.
fred = fred.loc[
    fred["date"].between(
        "2010-01-01",
        "2025-12-01"
    )
].copy()

# 4. Merge the two monthly datasets.
comparison = eia.merge(
    fred,
    on="date",
    how="inner",
    validate="one_to_one"
)

comparison = comparison.sort_values(
    "date"
).reset_index(drop=True)

# 5. Validate the merged dataset.
expected_dates = pd.date_range(
    "2010-01-01",
    "2025-12-01",
    freq="MS"
)

assert len(comparison) == 192

assert pd.DatetimeIndex(
    comparison["date"]
).equals(expected_dates)

assert not comparison.isna().any().any()
assert (comparison["sales_mwh"] > 0).all()
assert (comparison["fred_index"] > 0).all()

# 6. Normalize both series to January 2010 = 100.
comparison["eia_normalized"] = (
    comparison["sales_mwh"]
    / comparison["sales_mwh"].iloc[0]
    * 100
)

comparison["fred_normalized"] = (
    comparison["fred_index"]
    / comparison["fred_index"].iloc[0]
    * 100
)

# 7. Calculate descriptive correlation.
correlation = comparison[
    ["eia_normalized", "fred_normalized"]
].corr().iloc[0, 1]

# 8. Save the comparison dataset.
comparison.to_csv(
    OUT / "fred_eia_comparison.csv",
    index=False
)

# 9. Generate the comparison figure.
plt.figure(figsize=(12, 6))

plt.plot(
    comparison["date"],
    comparison["eia_normalized"],
    label="EIA Commercial Electricity Sales",
    color="navy",
    linewidth=1.5
)

plt.plot(
    comparison["date"],
    comparison["fred_normalized"],
    label="FRED Electricity Sales Index",
    color="darkorange",
    linewidth=1.5
)

plt.axhline(
    100,
    color="gray",
    linestyle="--",
    alpha=0.5
)

plt.title(
    "U.S. Commercial Electricity Sales: "
    "EIA and FRED Comparison, 2010-2025"
)

plt.xlabel("Year")
plt.ylabel("Index (January 2010 = 100)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUT / "fred_eia_comparison.png",
    dpi=300
)

plt.close()

# 10. Report results.
print("\nFRED AND EIA COMPARISON SUCCESSFUL")
print("Monthly observations:", len(comparison))
print("Missing observations:", comparison.isna().sum().sum())
print(f"Correlation: {correlation:.4f}")

print("\nResults saved to:")
print(OUT / "fred_eia_comparison.csv")
print(OUT / "fred_eia_comparison.png")
