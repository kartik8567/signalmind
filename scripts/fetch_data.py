"""Build data/hourly_profile.csv from the UCI Metro Interstate Traffic Volume dataset.

Source: https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume (CC BY 4.0),
hourly traffic counts from 2012 to 2018. This keeps weekdays only, averages the volume for
each hour of the day, and stores each hour as a share of the busiest hour.
"""

from __future__ import annotations

import csv
import gzip
import io
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "metro_interstate.zip"
OUT = ROOT / "data" / "hourly_profile.csv"


def main() -> None:
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, RAW)
    with zipfile.ZipFile(RAW) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv.gz") or n.endswith(".csv"))
        data = z.read(name)
    if name.endswith(".gz"):
        data = gzip.decompress(data)

    sums: dict[int, float] = defaultdict(float)
    counts: dict[int, int] = defaultdict(int)
    rows = 0
    for r in csv.DictReader(io.StringIO(data.decode("utf-8"))):
        ts = datetime.strptime(r["date_time"], "%Y-%m-%d %H:%M:%S")
        if ts.weekday() >= 5:
            continue
        sums[ts.hour] += float(r["traffic_volume"])
        counts[ts.hour] += 1
        rows += 1

    means = {h: sums[h] / counts[h] for h in range(24)}
    peak = max(means.values())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hour", "mean_vehicles_per_hour", "share_of_peak"])
        for h in range(24):
            w.writerow([h, round(means[h], 1), round(means[h] / peak, 4)])
    print(f"{rows:,} weekday hourly records -> {OUT}")


if __name__ == "__main__":
    main()
