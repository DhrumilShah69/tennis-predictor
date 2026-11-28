"""Round 4 (28 Nov 2026): men's matches only, judged on a month-by-month replay since Jan 2024 (~10k ATP picks).
Each month: train on every match before it, predict that month. Variants:
  all      = shipped model (trained on ATP + WTA)
  atp      = trained on ATP matches only
  atp+C    = ATP only, stronger / weaker regularisation
  K=...    = Elo ratings moving faster / slower (rebuilds all factors)
Run: python exp4.py
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

import experiment as E
import exp2
import predictor as P

done, whens, wxs, sides, y = E.load_all()
bios = exp2.load_bios()
d = np.array([m["date"][:10] for m in done])
tour = np.array([m["tour"] for m in done])
qual = np.array(["qual" in m["round"].lower() for m in done])
slam = np.array([m["slam"] for m in done])
months = sorted({x[:7] for x in d if x >= "2024-01"})
NF = len(P.Engine.FEATURES)


def build(K0=None):
    old = P.Engine.K0
    if K0:
        P.Engine.K0 = K0
    try:
        return exp2.build_X(done, whens, wxs, sides, bios)[:, :NF]
    finally:
        P.Engine.K0 = old


def replay(X, train_on="all", C=1.0):
    p = np.full(len(y), np.nan)
    for mo in months:
        tr = (d >= "2024-01-01") & (d < mo + "-01") if mo > "2024-01" else (d >= "2023-07-01") & (d < "2024-01-01")
        if train_on == "atp":
            tr &= tour == "atp"
        te = np.array([x.startswith(mo) for x in d]) & (tour == "atp")
        if te.any():
            p[te] = LogisticRegression(C=C, max_iter=4000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def report(name, p, base=None):
    m = ~np.isnan(p)
    yy, pp = y[m], p[m]
    hit = (pp > .5) == yy
    ll = -(yy * np.log(pp) + (1 - yy) * np.log(1 - pp))
    s = f"{name:22s} n={m.sum():5d}  acc {hit.mean()*100:5.2f}%  logloss {ll.mean():.4f}"
    for lab, sel in (("main draw", ~qual[m]), ("Slams", slam[m]), ("80%+", np.maximum(pp, 1 - pp) >= .8)):
        s += f" | {lab} {hit[sel].mean()*100:4.1f}% ({sel.sum()})"
    if base is not None:  # paired bootstrap on accuracy vs the shipped model
        bh = (base[m] > .5) == yy
        diff = hit.astype(float) - bh
        rng = np.random.default_rng(0)
        bs = [diff[rng.integers(0, len(diff), len(diff))].mean() * 100 for _ in range(2000)]
        s += f" | vs shipped {diff.mean()*100:+.2f} pts [95% {np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"
    print(s, flush=True)


X = build()
base = replay(X)
report("shipped (ATP+WTA)", base)
elo = 1 / (1 + 10 ** (-X[:, 0] / 4)); elo[np.isnan(base)] = np.nan
report("Elo alone", elo, base)
report("men-only model", replay(X, "atp"), base)
for C in (0.1, 10.0):
    report(f"men-only, C={C}", replay(X, "atp", C), base)
for K in (200, 320):
    report(f"Elo speed K0={K}", replay(build(K)), base)
