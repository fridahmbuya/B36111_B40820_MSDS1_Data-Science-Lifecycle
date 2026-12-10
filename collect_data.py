"""
GROUP C: MAGALA MUHUSINU     MBUYA CHRISTINE FRIDAH
Part A, Q2: reproducible data collection
Project: next-day heavy-rain warning for district agricultural officers (Uganda)

Outputs :
  {ACCESS}_raw.csv   district-day weather + rainfall from two sources
  {ACCESS}_text.csv  news metadata (title, url, date, domain), no full text
  grid_check.csv     unique weather grid cells per district

"""
import time
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ACCESS = "B40820_B36111"        
START, END = "2019-01-01", "2025-12-31"
OUT = Path(".")
SEED = 42
np.random.seed(SEED)

# Approximate district centre coordinates (lat, lon). Verify before use.
DISTRICTS = {
    "Mbale":       (1.0806, 34.1753),
    "Soroti":      (1.7150, 33.6110),
    "Gulu":        (2.7746, 32.2990),
    "Arua":        (3.0200, 30.9110),
    "Pakwach":     (2.4600, 31.5000),
    "Fort Portal": (0.6710, 30.2750),
    "Kasese":      (0.1833, 30.0833),
    "Mbarara":     (-0.6072, 30.6545),
    "Kabale":      (-1.2490, 29.9900),
    "Masaka":      (-0.3136, 31.7413),
}

POWER_PARAMS = "PRECTOTCORR,T2M,RH2M,WS2M,PS,ALLSKY_SFC_SW_DWN"


def haversine_km(a, b):
    r = 6371.0
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def power_cell(lat, lon):
    """Approximate MERRA-2 cell used by POWER (0.5 deg lat x 0.625 deg lon)."""
    return (round((lat + 90) / 0.5), round((lon + 180) / 0.625))


def get_json(url, params, retries=4, pause=5):
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return r.json()
            print(f"  HTTP {r.status_code}, retry {i + 1}")
        except requests.RequestException as e:
            print(f"  error {e}, retry {i + 1}")
        time.sleep(pause * (i + 1))
    raise RuntimeError(f"Failed: {url}")


# ---------- 1. District spacing and grid-cell check ----------
def check_spacing():
    names = list(DISTRICTS)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = haversine_km(DISTRICTS[a], DISTRICTS[b])
            if d < 50:
                rows.append((a, b, round(d, 1)))
    if rows:
        print("WARNING: district pairs closer than 50 km:", rows)
    cells = {n: power_cell(*DISTRICTS[n]) for n in names}
    cell_df = pd.DataFrame({"district": names, "power_cell": [cells[n] for n in names]})
    n_unique = cell_df["power_cell"].nunique()
    print(f"Unique POWER grid cells: {n_unique} of {len(names)} districts")
    cell_df.to_csv(OUT / "grid_check.csv", index=False)
    if n_unique < len(names):
        print("Districts share a cell. Drop or replace duplicates before modelling.")
    return cell_df


# ---------- 2. NASA POWER (primary) ----------
def fetch_power(name, lat, lon):
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    p = {"parameters": POWER_PARAMS, "community": "AG", "longitude": lon, "latitude": lat,
         "start": START.replace("-", ""), "end": END.replace("-", ""), "format": "JSON"}
    j = get_json(url, p)
    par = j["properties"]["parameter"]
    df = pd.DataFrame(par)
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.replace(-999, np.nan)
    df.index.name = "date"
    df = df.reset_index()
    df.columns = ["date", "rain_power", "temp", "humidity", "wind", "pressure", "solar"]
    df["district"] = name
    df["lat"], df["lon"] = lat, lon
    df["elevation"] = j["geometry"]["coordinates"][2]
    return df


# ---------- 3. Open-Meteo ERA5 (second rainfall source) ----------
def fetch_openmeteo(name, lat, lon):
    url = "https://archive-api.open-meteo.com/v1/archive"
    p = {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
         "daily": "precipitation_sum", "timezone": "Africa/Kampala"}
    j = get_json(url, p)
    df = pd.DataFrame({"date": pd.to_datetime(j["daily"]["time"]),
                       "rain_era5": j["daily"]["precipitation_sum"]})
    df["district"] = name
    return df


def build_raw():
    frames = []
    for name, (lat, lon) in DISTRICTS.items():
        print("Fetching", name)
        a = fetch_power(name, lat, lon)
        time.sleep(2)
        b = fetch_openmeteo(name, lat, lon)
        time.sleep(2)
        m = a.merge(b, on=["date", "district"], how="outer", indicator=True)
        n_fail = (m["_merge"] != "both").sum()
        print(f"  rows {len(m)}, failed merges {n_fail}")
        frames.append(m.drop(columns="_merge"))
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.sort_values(["district", "date"]).reset_index(drop=True)
    raw.to_csv(OUT / f"{ACCESS}_raw.csv", index=False)
    print("Saved raw:", raw.shape)
    rate = (raw["rain_power"] >= 20).mean()
    print(f"Heavy-rain rate (POWER >= 20 mm): {rate:.2%}")
    print("Collected on:", date.today().isoformat(), "(record this in the README)")
    return raw


# ---------- 4. Text: GDELT DOC API (metadata only) ----------
def build_text(min_docs=300):
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    query = ('Uganda (flood OR floods OR flooding OR "heavy rain" OR landslide OR '
             'drought OR "crop loss" OR "farmers") sourcelang:english')
    rows = []
    for y in range(2019, 2026):
        for start_m, end_m in [(1, 3), (4, 6), (7, 9), (10, 12)]:
            s = f"{y}{start_m:02d}01000000"
            e = f"{y}{end_m:02d}{28 if end_m == 2 else 30}235959"
            p = {"query": query, "mode": "artlist", "maxrecords": 250, "format": "json",
                 "startdatetime": s, "enddatetime": e}
            try:
                r = requests.get(url, params=p, timeout=90)
                arts = r.json().get("articles", []) if r.status_code == 200 else []
            except Exception as ex:
                print("GDELT error", ex)
                arts = []
            for a in arts:
                rows.append({"title": a.get("title"), "url": a.get("url"),
                             "seendate": a.get("seendate"), "domain": a.get("domain"),
                             "source_country": a.get("sourcecountry")})
            time.sleep(6)  # GDELT asks for about one request per 5 seconds
    df = pd.DataFrame(rows).drop_duplicates(subset="url").dropna(subset=["title"])
    df["date"] = pd.to_datetime(df["seendate"], format="%Y%m%dT%H%M%SZ", errors="coerce")
    df = df.drop(columns="seendate").sort_values("date").reset_index(drop=True)
    df.to_csv(OUT / f"{ACCESS}_text.csv", index=False)
    print("Saved text:", df.shape)
    if len(df) < min_docs:
        print(f"Only {len(df)} documents. Add RSS feeds (Daily Monitor, New Vision) within their terms.")
    return df


if __name__ == "__main__":
    check_spacing()
    build_raw()
    build_text()
