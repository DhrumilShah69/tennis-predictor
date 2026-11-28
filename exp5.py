"""Round 5 (28 Nov 2026): does adding ATP history 2019-2022 (~10k+ men's matches) make men's picks better?
Train on more history, test only on men's matches the model has not seen:
  - month-by-month replay Jan 2024 -> Nov 2026 (each month predicted from earlier data only)
  - plus the last-12-months holdout the dashboard uses
Run: python fetch_old.py  then  python exp5.py [fetchbios]
"""
import json, os, sys, zlib
from datetime import date

import numpy as np
from sklearn.linear_model import LogisticRegression

import experiment as E
import exp2
import predictor as P

NET_GET = P.get_json
E.load_all()  # side effect: cache-only network for everything below
OLD = os.path.join(P.ROOT, "cache_old", "espn", "atp")


def events(with_old):
    ev = E.load_cached_events()
    if with_old:
        for fn in sorted(os.listdir(OLD)):
            for e in json.load(open(os.path.join(OLD, fn), encoding="utf-8")).get("events", []):
                ev.append(("atp", e))
    seen = {}
    for t, e in ev:
        seen[(t, e["id"])] = (t, e)
    return list(seen.values())


def dataset(with_old, bios):
    done, _ = P.parse_matches(events(with_old))
    cities = {m["city"] for m in done if m["city"] and not m["indoor"]}
    wx = P.weather_table(cities, date(2026, 11, 28))
    eng, X, y, ids = P.Engine(bios), [], [], []
    for m in done:
        when, w = P.when_of(m), P.wx_of(m, wx)
        a, b = m["p"][0]["id"], m["p"][1]["id"]
        if zlib.crc32(m["id"].encode()) % 2:  # same random side for a match in every dataset
            a, b = b, a
        X.append(eng.features(m, a, b, w, when))
        y.append(int(m["p"][0]["winner"] == (m["p"][0]["id"] == a)))
        ids.append(m["id"])
        eng.update(m, w, when)
    return done, np.array(X), np.array(y), np.array(ids)


if "fetchbios" in sys.argv:
    done, _ = P.parse_matches(events(True))
    P.get_json = NET_GET
    exp2.NET_GET = NET_GET
    exp2.fetch_bios({("atp", x["id"]) for m in done for x in m["p"]})
    print("bios", len(exp2.load_bios())); sys.exit()

bios = exp2.load_bios()
base = dataset(False, bios)
more = dataset(True, bios)
print(f"matches: current {len(base[2])}, with 2019-22 ATP {len(more[2])} (+{len(more[2]) - len(base[2])})", flush=True)

months = [f"{y}-{m:02d}" for y in (2024, 2025, 2026) for m in range(1, 13) if f"{y}-{m:02d}" <= "2026-11"]


def run(ds, train_from, atp_only=False):
    """-> {match id: prob} for ATP matches, month-by-month replay + 12-month holdout."""
    done, X, y, ids = ds
    d = np.array([m["date"][:10] for m in done]); t = np.array([m["tour"] for m in done])
    rep, hold = {}, {}
    for mo in months:
        start = train_from if mo > train_from[:7] else "2023-07-01"  # Jan 2024 needs some earlier rows
        tr = (d >= start) & (d < mo + "-01")
        if atp_only:
            tr &= t == "atp"
        te = np.array([x.startswith(mo) for x in d]) & (t == "atp")
        if te.any():
            p = LogisticRegression(C=1.0, max_iter=4000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            rep.update(zip(ids[te], zip(p, y[te])))
    tr = (d >= train_from) & (d < "2025-11-28")
    if atp_only:
        tr &= t == "atp"
    te = (d >= "2025-11-28") & (t == "atp")
    p = LogisticRegression(C=1.0, max_iter=4000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    hold.update(zip(ids[te], zip(p, y[te])))
    return rep, hold


def score(res, ref, keys):
    pp = np.array([res[k][0] for k in keys]); yy = np.array([res[k][1] for k in keys])
    hit = (pp > .5) == yy
    ll = -(yy * np.log(pp) + (1 - yy) * np.log(1 - pp))
    s = f"acc {hit.mean()*100:5.2f}%  logloss {ll.mean():.4f}  80%+ {hit[np.maximum(pp,1-pp)>=.8].mean()*100:4.1f}%"
    if ref is not None:
        rp = np.array([ref[k][0] for k in keys]); ry = np.array([ref[k][1] for k in keys])
        diff = hit.astype(float) - ((rp > .5) == ry)
        rng = np.random.default_rng(0)
        bs = [diff[rng.integers(0, len(diff), len(diff))].mean() * 100 for _ in range(2000)]
        s += f"  vs current {diff.mean()*100:+.2f} pts [95% {np.percentile(bs,2.5):+.2f}, {np.percentile(bs,97.5):+.2f}]"
    return s


variants = {
    "current (2023+, train from 2024)": run(base, "2024-01-01"),
    "+ATP 2019-22, Elo warm-up only": run(more, "2024-01-01"),
    "+ATP 2019-22, train from 2020": run(more, "2020-01-01"),
    "+ATP 2019-22, men-only, from 2020": run(more, "2020-01-01", True),
}
ref = variants["current (2023+, train from 2024)"]
keys_r = sorted(set.intersection(*(set(v[0]) for v in variants.values())))
keys_h = sorted(set.intersection(*(set(v[1]) for v in variants.values())))
print(f"\nmonth-by-month replay, {len(keys_r)} men's matches (Jan 2024 - Nov 2026):")
for k, v in variants.items():
    print(f"  {k:36s} {score(v[0], None if v is ref else ref[0], keys_r)}")
print(f"\nlast 12 months holdout, {len(keys_h)} men's matches:")
for k, v in variants.items():
    print(f"  {k:36s} {score(v[1], None if v is ref else ref[1], keys_h)}")
