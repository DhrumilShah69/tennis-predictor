"""Round 8 (28 Nov 2026): ~40k men's matches. How far back should ratings and training go, and should old
matches count less (Federer/Nadal era != today)? Judged ONLY on men's matches the model has not seen:
  - month-by-month replay Jul 2024 -> Nov 2026
  - last-12-months holdout
Primary metric log loss; paired bootstrap clustered by tournament.
Run: python fetch_old.py 2014 2018 ; python fetch_old.py ; python exp5.py fetchbios ; python exp8.py
"""
import json, os, zlib
from datetime import date

import numpy as np
from sklearn.linear_model import LogisticRegression

import experiment as E
import exp2
import predictor as P

E.load_all()  # cache-only network from here
OLD = os.path.join(P.ROOT, "cache_old", "espn", "atp")
bios = exp2.load_bios()


def events(since):
    ev = {(t, e["id"]): (t, e) for t, e in E.load_cached_events()}
    for fn in sorted(os.listdir(OLD)):
        if fn[:4] >= str(since):
            for e in json.load(open(os.path.join(OLD, fn), encoding="utf-8")).get("events", []):
                ev[("atp", e["id"])] = ("atp", e)
    return list(ev.values())


def dataset(since):
    done, _ = P.parse_matches(events(since))
    wx = P.weather_table({m["city"] for m in done if m["city"] and not m["indoor"]}, date(2026, 11, 28))
    eng, X, y = P.Engine(bios), [], []
    for m in done:
        when, w = P.when_of(m), P.wx_of(m, wx)
        a, b = m["p"][0]["id"], m["p"][1]["id"]
        if zlib.crc32(m["id"].encode()) % 2:
            a, b = b, a
        X.append(eng.features(m, a, b, w, when)); y.append(int(m["p"][0]["winner"] == (m["p"][0]["id"] == a)))
        eng.update(m, w, when)
    return {"X": np.array(X), "y": np.array(y), "id": np.array([m["id"] for m in done]),
            "d": np.array([m["date"][:10] for m in done]), "t": np.array([m["tour"] for m in done]),
            "ev": np.array([m["tour"] + m["event_id"] for m in done]),
            "day": np.array([P.when_of(m).timestamp() / 86400 for m in done])}


months = [f"{y}-{m:02d}" for y in (2024, 2025, 2026) for m in range(1, 13) if "2024-07" <= f"{y}-{m:02d}" <= "2026-11"]


def run(ds, train_from, men_only=False, half=None):
    """{match id: (p, y)} on men's matches: replay + holdout."""
    X, y, d, t, day, ids = ds["X"], ds["y"], ds["d"], ds["t"], ds["day"], ds["id"]

    def fit(tr, te):
        if men_only:
            tr = tr & (t == "atp")
        w = None if half is None else 0.5 ** ((day[tr].max() - day[tr]) / half)
        return LogisticRegression(C=1.0, max_iter=4000, fit_intercept=False).fit(X[tr], y[tr], sample_weight=w).predict_proba(X[te])[:, 1]

    rep = {}
    for mo in months:
        te = np.char.startswith(d, mo) & (t == "atp")
        if te.any():
            rep.update(zip(ids[te], zip(fit((d >= train_from) & (d < mo + "-01"), te), y[te])))
    te = (d >= "2025-11-28") & (t == "atp")
    hold = dict(zip(ids[te], zip(fit((d >= train_from) & (d < "2025-11-28"), te), y[te])))
    return rep, hold


print("building datasets ...", flush=True)
DS = {s: dataset(s) for s in (2023, 2019, 2014)}
for s, ds in DS.items():
    print(f"  ratings from {s}: {len(ds['y'])} matches ({(ds['t'] == 'atp').sum()} men's)", flush=True)
evmap = dict(zip(DS[2023]["id"], DS[2023]["ev"]))

V = {
    "current: ratings 2023, train 2023-07+": run(DS[2023], "2023-07-01"),
    "ratings from 2019, train 2023-07+": run(DS[2019], "2023-07-01"),
    "ratings from 2014, train 2023-07+": run(DS[2014], "2023-07-01"),
    "ratings 2014, train 2015+ (all equal)": run(DS[2014], "2015-01-01"),
    "ratings 2014, train 2015+, old count less (2y half-life)": run(DS[2014], "2015-01-01", half=730),
    "ratings 2014, men-only train 2015+, 2y half-life": run(DS[2014], "2015-01-01", men_only=True, half=730),
}


def score(name, res, ref, keys):
    pp = np.array([res[k][0] for k in keys]); yy = np.array([res[k][1] for k in keys])
    ll = -(yy * np.log(pp) + (1 - yy) * np.log(1 - pp)); hit = (pp > .5) == yy
    s = f"  {name:56s} acc {hit.mean()*100:5.2f}%  logloss {ll.mean():.4f}  80%+ {hit[np.maximum(pp, 1-pp) >= .8].mean()*100:4.1f}%"
    if ref is not None:
        rp = np.array([ref[k][0] for k in keys])
        diff = -(yy * np.log(rp) + (1 - yy) * np.log(1 - rp)) - ll  # positive = better than current
        evs = np.array([evmap[k] for k in keys]); uev = np.unique(evs); idx = {e: np.flatnonzero(evs == e) for e in uev}
        rng = np.random.default_rng(0)
        bs = [diff[np.concatenate([idx[e] for e in rng.choice(uev, len(uev))])].mean() for _ in range(1000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        s += f"  ({diff.mean()*1000:+.2f}e-3 [{lo*1000:+.2f}, {hi*1000:+.2f}]) {'BETTER' if lo > 0 else 'WORSE' if hi < 0 else 'no clear effect'}"
    print(s, flush=True)


ref = V["current: ratings 2023, train 2023-07+"]
for i, label in ((0, "month-by-month replay"), (1, "last 12 months holdout")):
    keys = sorted(set.intersection(*(set(v[i]) for v in V.values())))
    print(f"\n{label}: {len(keys)} men's matches")
    for k, v in V.items():
        score(k, v[i], None if v is ref else ref[i], keys)
