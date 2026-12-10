"""
GROUP C: MAGALA MUHUSINU   MBUYA CHRISTINE FRIDAH
Part A, Q3: cleaning, validity checks and feature engineering
Input : {ACCESS}_raw.csv   (district-day weather, two rainfall sources)
Output: {ACCESS}_clean.csv

Convention: each row is day t. The target is heavy rain on day t+1.
Names ending in _lag1 mean "today (day t)", i.e. one day before the target.
"""
import numpy as np
import pandas as pd

ACCESS = "B40820_B36111"  
HEAVY_MM = 20.0

df = pd.read_csv(f"{ACCESS}_raw.csv", parse_dates=["date"])
print("Loaded:", df.shape)

# ---------- 1. Structure checks ----------
dups = df.duplicated(["district", "date"]).sum()
print("Duplicate district-days:", dups)
df = df.drop_duplicates(["district", "date"]).sort_values(["district", "date"]).reset_index(drop=True)

# every district must have a complete daily calendar, or shifts would be wrong
full = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
gaps = {d: len(full) - len(g) for d, g in df.groupby("district") if len(g) != len(full)}
print("Districts with missing calendar days:", gaps if gaps else "none")

# ---------- 2. Validity checks (impossible values) ----------
rules = {
    "rain_power": (0, 400), "rain_era5": (0, 400),
    "temp": (5, 40), "humidity": (0, 100),
    "wind": (0, 30), "pressure": (70, 105), "solar": (0, 40),
}
bad_total = 0
for col, (lo, hi) in rules.items():
    bad = ((df[col] < lo) | (df[col] > hi))
    n = int(bad.sum())
    bad_total += n
    print(f"  {col}: {n} impossible values, {int(df[col].isna().sum())} missing")
    df.loc[bad, col] = np.nan

# ---------- 3. Missing values ----------
# short gaps (up to 2 days) are interpolated within district; longer gaps are dropped
weather = ["temp", "humidity", "wind", "pressure", "solar", "rain_power", "rain_era5"]
df[weather] = df.groupby("district")[weather].transform(lambda s: s.interpolate(limit=2))

# ---------- 4. Source agreement ----------
print("Correlation POWER vs ERA5 rainfall:", round(df["rain_power"].corr(df["rain_era5"]), 3))
print("Heavy-day rate  POWER:", f"{(df['rain_power'] >= HEAVY_MM).mean():.2%}",
      " ERA5:", f"{(df['rain_era5'] >= HEAVY_MM).mean():.2%}")

# ---------- 5. Feature engineering ----------
g = df.groupby("district")

# target: heavy rain tomorrow (POWER is primary; ERA5 version kept for sensitivity analysis)
df["rain_next"] = g["rain_power"].shift(-1)
df["heavy_next"] = (df["rain_next"] >= HEAVY_MM).astype(float)
df.loc[df["rain_next"].isna(), "heavy_next"] = np.nan
df["rain_next_era5"] = g["rain_era5"].shift(-1)
df["heavy_next_era5"] = (df["rain_next_era5"] >= HEAVY_MM).astype(float)
df.loc[df["rain_next_era5"].isna(), "heavy_next_era5"] = np.nan

# rainfall features: only information up to day t
df["rain_lag1"] = df["rain_power"]                       # today
df["rain_lag2"] = g["rain_power"].shift(1)               # yesterday
df["rain_roll3"] = g["rain_power"].transform(lambda s: s.rolling(3).sum())
df["rain_roll7"] = g["rain_power"].transform(lambda s: s.rolling(7).sum())
df["rain_era5_lag1"] = df["rain_era5"]                   # for the sensitivity swap
df["rain_era5_roll7"] = g["rain_era5"].transform(lambda s: s.rolling(7).sum())

# humidity and pressure are partly consequences of rain, so they are used as lagged values
df["humidity_lag1"] = df["humidity"]
df["pressure_lag1"] = df["pressure"]
df["pressure_change"] = df["pressure"] - g["pressure"].shift(1)

# calendar features describe the target day (t+1), which is known in advance
target_date = df["date"] + pd.Timedelta(days=1)
month = target_date.dt.month
season_map = {3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
              9: "SON", 10: "SON", 11: "SON", 12: "DJF", 1: "DJF", 2: "DJF"}
df["season_next"] = month.map(season_map)
df["rainy_season_next"] = month.isin([3, 4, 5, 9, 10, 11]).astype(int)
df["rainy_season_label"] = np.where(df["rainy_season_next"] == 1, "rainy", "dry")
df["month_next"] = month

# elevation group: data-driven median split across the districts
elev = df.groupby("district")["elevation"].first()
cut = elev.median()
df["highland"] = (df["elevation"] > cut).astype(int)
print(f"Elevation split at median {cut:.0f} m")
print(elev.sort_values().round(0).to_string())

# ---------- 6. Drop rows that cannot be used ----------
need = ["heavy_next", "heavy_next_era5", "rain_lag2", "rain_roll7", "rain_era5_roll7",
        "temp", "humidity", "wind", "pressure", "solar", "pressure_change"]
before = len(df)
df = df.dropna(subset=need).reset_index(drop=True)
print(f"Dropped {before - len(df)} rows (edge of series or unresolved gaps)")

# ---------- 7. Encode ----------
# District and season are kept as labels plus one-hot columns.
# Numeric scaling is NOT done here: scaling is fitted on the training set inside
# the Part B pipelines, which prevents leakage.
season_d = pd.get_dummies(df["season_next"], prefix="season", dtype=int)
df = pd.concat([df, season_d], axis=1)

df["heavy_next"] = df["heavy_next"].astype(int)
df["heavy_next_era5"] = df["heavy_next_era5"].astype(int)

# ---------- 8. Save ----------
df.to_csv(f"{ACCESS}_clean.csv", index=False)
print("Saved clean:", df.shape)
print("Heavy-day rate (target):", f"{df['heavy_next'].mean():.2%}")
print("\nRate by district:\n", df.groupby("district")["heavy_next"].mean().round(4).to_string())
print("\nRate by season:\n", df.groupby("season_next")["heavy_next"].mean().round(4).to_string())
print("\nRate by highland (1) / lowland (0):\n", df.groupby("highland")["heavy_next"].mean().round(4).to_string())
