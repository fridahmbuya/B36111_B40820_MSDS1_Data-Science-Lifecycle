"""
GROUP C: MAGALA MUHUSINU     MBUYA CHRISTINE FRIDAH
Part A, Q2: text collection (metadata only)
Replaces the GDELT step, which only covers about the last 3 months.
Source: Google News RSS with monthly date windows, 2019-2025.
Stores title, url, date, source. No full article text is saved.

Run:  python collect_text.py
"""
import time
import calendar
import xml.etree.ElementTree as ET

import pandas as pd
import requests

ACCESS = " B40820_B36111"  
MIN_DOCS = 300
QUERY = 'Uganda (flood OR floods OR landslide OR "heavy rain" OR drought OR crops OR farmers)'
URL = "https://news.google.com/rss/search"
HEADERS = {"User-Agent": "Mozilla/5.0 (academic coursework; DSC8203)"}


def fetch_window(start, end):
    params = {"q": f"{QUERY} after:{start} before:{end}",
              "hl": "en-UG", "gl": "UG", "ceid": "UG:en"}
    for attempt in range(3):
        try:
            r = requests.get(URL, params=params, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                root = ET.fromstring(r.content)
                out = []
                for it in root.iter("item"):
                    src = it.find("source")
                    out.append({
                        "title": (it.findtext("title") or "").strip(),
                        "url": (it.findtext("link") or "").strip(),
                        "date": it.findtext("pubDate"),
                        "source": src.text.strip() if src is not None and src.text else None,
                    })
                return out
            print(f"  HTTP {r.status_code}, retry {attempt + 1}")
        except Exception as e:
            print(f"  error {e}, retry {attempt + 1}")
        time.sleep(5 * (attempt + 1))
    return []


rows = []
for y in range(2019, 2026):
    for m in range(1, 13):
        last = calendar.monthrange(y, m)[1]
        start = f"{y}-{m:02d}-01"
        end = f"{y}-{m:02d}-{last}"
        got = fetch_window(start, end)
        print(f"{y}-{m:02d}: {len(got)} items")
        rows.extend(got)
        time.sleep(2)

if not rows:
    raise SystemExit("No items returned. Check your internet connection and rerun.")

df = pd.DataFrame(rows)
df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_localize(None)
df = (df.dropna(subset=["title", "date"])
        .drop_duplicates(subset=["title", "date"])
        .sort_values("date")
        .reset_index(drop=True))
df.to_csv(f"{ACCESS}_text.csv", index=False)

print("Saved text:", df.shape)
print(df.groupby(df["date"].dt.year).size())
if len(df) < MIN_DOCS:
    print(f"Only {len(df)} documents, fewer than {MIN_DOCS}. Tell me and I will widen the query.")
