"""Download ATP results (default 2019-2022; python fetch_old.py 2014 2018 for other years) from ESPN into cache_old/ (not committed). Used by exp5.py only."""
import json, os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import predictor as P

OUT = os.path.join(P.ROOT, "cache_old", "espn", "atp")
os.makedirs(OUT, exist_ok=True)
import sys
Y0, Y1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (2019, 2022)
days, d = [], date(Y0, 1, 1)
while d < date(Y1 + 1, 1, 1):
    days.append(d); d += timedelta(days=6)


def one(d):
    path = os.path.join(OUT, d.strftime("%Y%m%d") + ".json")
    if os.path.exists(path):
        return 0
    data = P.get_json(P.ESPN.format(tour="atp", d=d.strftime("%Y%m%d")))
    if data is None:
        return 0
    with open(path, "w", encoding="utf-8") as f:
        json.dump(P.slim(data, "atp"), f)
    return 1


with ThreadPoolExecutor(4) as ex:
    print("fetched", sum(ex.map(one, days)), "of", len(days))
