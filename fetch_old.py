"""Download old ESPN results into cache_old/espn/<tour>/: python fetch_old.py 2014 2022 [atp|wta]."""
import json, os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import predictor as P

import sys
Y0, Y1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (2019, 2022)
TOUR = sys.argv[3] if len(sys.argv) > 3 else "atp"
OUT = os.path.join(P.ROOT, "cache_old", "espn", TOUR)
os.makedirs(OUT, exist_ok=True)
days, d = [], date(Y0, 1, 1)
while d < date(Y1 + 1, 1, 1):
    days.append(d); d += timedelta(days=6)


def one(d):
    path = os.path.join(OUT, d.strftime("%Y%m%d") + ".json")
    if os.path.exists(path):
        return 0
    data = P.get_json(P.ESPN.format(tour=TOUR, d=d.strftime("%Y%m%d")))
    if data is None:
        return 0
    with open(path, "w", encoding="utf-8") as f:
        json.dump(P.slim(data, TOUR), f)
    return 1


with ThreadPoolExecutor(4) as ex:
    print("fetched", sum(ex.map(one, days)), "of", len(days))
