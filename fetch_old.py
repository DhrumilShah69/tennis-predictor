"""Download ATP results 2019-2022 from ESPN into cache_old/ (not committed). Used by exp5.py only."""
import json, os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import predictor as P

OUT = os.path.join(P.ROOT, "cache_old", "espn", "atp")
os.makedirs(OUT, exist_ok=True)
days, d = [], date(2019, 1, 1)
while d < date(2023, 1, 1):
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
