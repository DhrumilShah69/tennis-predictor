"""Phase 2b (28 Nov 2026): combine the Phase 2 survivors, try removing dead weight, add Wikipedia attention (F13).
Stability check: effect reported separately for Jul 2024-Dec 2025 and Jan-Nov 2026 (the protocol wants a gain to hold in a later period).
Run: python wiki.py  then  python exp7.py
"""
import json, math, os
from datetime import timedelta

import numpy as np

import exp6 as X6
import wiki

titles = json.load(open(wiki.TITLES, encoding="utf-8"))
views = {}
for t in {t for t in titles.values() if t}:
    p = os.path.join(wiki.DIR, "views", "".join(c if c.isalnum() else "_" for c in t) + ".json")
    if os.path.exists(p):
        views[t] = json.load(open(p))


def buzz(name, when):
    """ln(views the day before / median daily views over the year before that), 0 if unknown."""
    v = views.get(titles.get(name) or "")
    if not v:
        return 0.0
    day = when - timedelta(days=1)
    hist = [v.get((day - timedelta(days=k)).strftime("%Y%m%d"), 0) for k in range(1, 366, 3)]
    med = float(np.median(hist)) if hist else 0.0
    return math.log((v.get(day.strftime("%Y%m%d"), 0) + 1) / (med + 1))


names = {x["id"]: x["name"] for m in X6.done for x in m["p"]}
wcol = np.array([buzz(names[a], w) - buzz(names[b], w) for (a, b), w in zip(X6.sides, X6.whens)])
known = np.array([bool(views.get(titles.get(names[a]) or "")) and bool(views.get(titles.get(names[b]) or "")) for a, b in X6.sides])
X6.X = np.column_stack([X6.X, wcol])
WIKI = X6.X.shape[1] - 1
print(f"wikipedia: {len(views)} articles; both players known in {known[X6.test].mean():.0%} of test matches", flush=True)

C, F = X6.COL, X6.P.Engine.FEATURES
base = list(range(X6.NB))
f6 = [C[f] for f in X6.FAMILIES["F6 load"]]; f11 = [C[f] for f in X6.FAMILIES["F11 qualifier"]]
deadweight = {"h2h", "h2h_surface", "heat", "wind", "home"}
lean = [c for c in base if F[c] not in deadweight]

y, d = X6.y, X6.d
early, late = X6.test & (d < "2026-01-01"), X6.test & (d >= "2026-01-01")
p0 = X6.replay(base)


def show(name, cols):
    p = X6.replay(cols)
    X6.cmp(name, p, p0)
    for lab, s in (("Jul 2024-Dec 2025", early), ("Jan-Nov 2026", late)):
        g = (X6.ll(p0)[s] - X6.ll(p)[s]).mean() * 1000
        print(f"      {lab}: {g:+.2f}e-3 log loss, acc {((p[s] > .5) == y[s]).mean()*100:.2f}% vs {((p0[s] > .5) == y[s]).mean()*100:.2f}%")


show("+ load + qualifier", base + f6 + f11)
show("- h2h - weather/home (lean)", lean)
show("lean + load + qualifier", lean + f6 + f11)
if views:
    show("+ Wikipedia buzz", base + [WIKI])
    show("lean + load + qualifier + wiki", lean + f6 + f11 + [WIKI])
else:
    print("Wikipedia views NOT AVAILABLE yet (rate-limited): F13 not tested")
