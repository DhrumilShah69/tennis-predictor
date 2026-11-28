"""Phase 4 (28 Nov 2026, research protocol): robustness. Where does the shipped model hold up and where not?
Uses the walk-forward predictions exp9.py saved (each match predicted from earlier months only), Jul 2024 -> Nov 2026.
Per slice: accuracy, log loss, gain over plain Elo (tournament-clustered 95% CI), and said vs happened.
Run: python exp9.py ; python exp10.py
"""
import math, os
from collections import Counter

import numpy as np

import experiment as E
import exp9
import predictor as P

ds = exp9.dataset()
pr = np.load(os.path.join(P.ROOT, "cache_old", "exp9_preds.npz"))
p, judged = pr["lr"], pr["judged"]
X, y, d, t, ev, pa, pb = (ds[k] for k in ("X", "y", "d", "t", "ev", "pa", "pb"))

done, _ = P.parse_matches(E.load_cached_events())
old, _ = P.parse_matches(P.load_old_atp())
ids = {(m["tour"], m["id"]) for m in done}
done = sorted([m for m in old if (m["tour"], m["id"]) not in ids] + done, key=lambda m: m["date"])
assert len(done) == len(y) and all(m["date"][:10] == x for m, x in zip(done, d)), "match order differs from exp9 dataset"


def retired(m):
    w, l = (m["p"][0], m["p"][1]) if m["p"][0]["winner"] else (m["p"][1], m["p"][0])
    return sum(a > b for a, b in zip(w["sets"], l["sets"])) < math.ceil(m["best_of"] / 2)


seen, exp_min = Counter(), []
for a, b in zip(pa, pb):  # matches each player had in our data before this one
    exp_min.append(min(seen[a], seen[b])); seen[a] += 1; seen[b] += 1
exp_min = np.array(exp_min)
f = lambda fn: np.array([fn(m) for m in done])
rnd = f(lambda m: "qualifying" if "qual" in m["round"].lower() else "late (QF+)" if m["round"] in ("Quarterfinal", "Semifinal", "Final") else "early rounds")
elo = 1 / (1 + 10 ** (-X[:, 0] / 4))
gap = np.abs(X[:, 0]) * 100
ll = exp9.ll
rng = np.random.default_rng(0)


def line(name, sel):
    sel = sel & judged
    n = int(sel.sum())
    if n < 150:
        return print(f"  {name:28s} n={n:5d}  too few to judge")
    pp, yy = p[sel], y[sel]
    diff = ll(elo[sel], yy) - ll(pp, yy)
    evs = ev[sel]; uev = np.unique(evs); idx = {e: np.flatnonzero(evs == e) for e in uev}
    lo, hi = np.percentile([diff[np.concatenate([idx[e] for e in rng.choice(uev, len(uev))])].mean() for _ in range(500)], [2.5, 97.5])
    conf, hit = np.maximum(pp, 1 - pp), (pp > .5) == yy
    se = math.sqrt(hit.mean() * (1 - hit.mean()) / n)
    off = (conf.mean() - hit.mean()) / se
    flag = "OVERCONFIDENT" if off > 2 else "UNDERCONFIDENT" if off < -2 else ""
    print(f"  {name:28s} n={n:5d}  acc {hit.mean()*100:5.1f}%  logloss {ll(pp, yy).mean():.4f}  vs Elo {diff.mean()*1000:+5.1f}e-3 [{lo*1000:+5.1f},{hi*1000:+5.1f}]"
          f"  said {conf.mean()*100:4.1f}% happened {hit.mean()*100:4.1f}% {flag}", flush=True)


def block(title, pairs):
    print(f"\n{title}")
    for name, sel in pairs:
        line(name, sel)


atp, wta = t == "atp", t == "wta"
block("Overall", [("all", judged), ("men", atp), ("women", wta)])
for lab, tour in (("men", atp), ("women", wta)):
    block(f"Surface ({lab})", [(s, tour & (f(lambda m: m["surface"]) == s) & ~f(lambda m: m["indoor"])) for s in ("hard", "clay", "grass")]
          + [("indoor", tour & f(lambda m: m["indoor"]))])
    block(f"Round ({lab})", [(r, tour & (rnd == r)) for r in ("qualifying", "early rounds", "late (QF+)")])
    block(f"Tournament ({lab})", [("Grand Slam main draw", tour & f(lambda m: m["slam"]) & (rnd != "qualifying")), ("everything else", tour & ~(f(lambda m: m["slam"]) & (rnd != "qualifying")))])
    block(f"Rating gap ({lab})", [("close (<50 Elo)", tour & (gap < 50)), ("medium (50-150)", tour & (gap >= 50) & (gap < 150)), ("lopsided (150+)", tour & (gap >= 150))])
    block(f"Least-known player ({lab})", [("under 10 past matches", tour & (exp_min < 10)), ("10-39", tour & (exp_min >= 10) & (exp_min < 40)), ("40+", tour & (exp_min >= 40))])
    block(f"Over time ({lab})", [(h, tour & (d >= a) & (d < b)) for h, a, b in (("2024 H2", "2024-07", "2025-01"), ("2025 H1", "2025-01", "2025-07"),
          ("2025 H2", "2025-07", "2026-01"), ("2026 H1", "2026-01", "2026-07"), ("2026 H2", "2026-07", "2027-01"))])
block("Season start (Jan, both tours)", [("January", np.char.find(d, "-01-") == 4), ("rest of year", np.char.find(d, "-01-") != 4)])
ret = f(retired)
block("Ended by retirement", [("retirement", ret), ("played to the end", ~ret)])
# symmetry (swap the players -> 1 - p) is checked in predictor.py --selftest; the model has no intercept
