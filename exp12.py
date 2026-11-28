"""Phase 6 (28 Nov 2026, research protocol): year-by-year validation + leakage audit of the shipped model.
A. Expanding window: train on everything before year Y, test year Y. Men 2017-2026, women 2024-2026 (data coverage).
   2026 is NOT an untouched holdout any more: earlier rounds already looked at it. Said so in the report.
B. Leakage audit:
   1. truncation: rebuild the factors from matches before 2025 only; they must equal the full-run factors row for row
      (if any factor peeked at later matches, the numbers would differ)
   2. independent plain Elo written from scratch (fixed K=32): should be in the same ballpark, and correlate with ours
   3. shuffled labels: a model trained on scrambled winners must fall to a coin flip
   4. planted leak: a factor that secretly contains the result must send accuracy to ~100% (proves the harness can see a leak)
   5. duplicates, side balance, "too good to be true" check against the literature
Run: python exp9.py ; python exp12.py
"""
import json, os, zlib
from collections import Counter, defaultdict
from datetime import date

import numpy as np
from sklearn.linear_model import LogisticRegression

import experiment as E
import exp2
import exp9
import predictor as P

ds = exp9.dataset()
X, y, d, t, day, ev, pa, pb = (ds[k] for k in ("X", "y", "d", "t", "day", "ev", "pa", "pb"))
n = len(y)
ll = exp9.ll
rng = np.random.default_rng(0)


def fit(Xm, tr, w, yy=y):
    return LogisticRegression(C=1.0, max_iter=4000, fit_intercept=False).fit(Xm[tr], yy[tr], sample_weight=w)


def rows(tour, before):
    if tour == "atp":
        r = (t == "atp") & (d >= P.MEN_FROM) & (d < before)
        return r, 0.5 ** ((day[r].max() - day[r]) / P.MEN_HALF_LIFE)
    r = (t == "wta") & (d >= exp9.WTA_FROM) & (d < before)
    return r, None


def ci(v, evs):
    uev = np.unique(evs); idx = {e: np.flatnonzero(evs == e) for e in uev}
    bs = [v[np.concatenate([idx[e] for e in rng.choice(uev, len(uev))])].mean() for _ in range(500)]
    return np.percentile(bs, [2.5, 97.5])


elo_p = 1 / (1 + 10 ** (-X[:, 0] / 4))
print("A. Year by year (train on all earlier years, test on that year)")
for tour, years in (("atp", range(2017, 2027)), ("wta", range(2024, 2027))):
    print(f"  {'men' if tour == 'atp' else 'women'}")
    for Y in years:
        te = (t == tour) & np.char.startswith(d, str(Y))
        tr, w = rows(tour, f"{Y}-01-01")
        if te.sum() < 200 or tr.sum() < 500:
            continue
        p = fit(X, tr, w).predict_proba(X[te])[:, 1]
        g = ll(elo_p[te], y[te]) - ll(p, y[te]); lo, hi = ci(g, ev[te])
        conf, hit = np.maximum(p, 1 - p), (p > .5) == y[te]
        print(f"    {Y}: n={te.sum():5d} trained on {tr.sum():5d}  acc {hit.mean()*100:5.1f}%  logloss {ll(p, y[te]).mean():.4f}  "
              f"vs plain Elo {g.mean()*1000:+5.1f}e-3 [{lo*1000:+5.1f},{hi*1000:+5.1f}]  said {conf.mean()*100:4.1f}% happened {hit.mean()*100:4.1f}%", flush=True)

print("\nB. Leakage audit")
te = d >= "2025-11-28"
base = {}
for tour in ("atp", "wta"):
    s = te & (t == tour); tr, w = rows(tour, "2025-11-28")
    base[tour] = (s, tr, w)
p0 = np.full(n, np.nan)
for tour, (s, tr, w) in base.items():
    p0[s] = fit(X, tr, w).predict_proba(X[s])[:, 1]
print(f"  reference, last 12 months: acc {((p0[te] > .5) == y[te]).mean()*100:.1f}%  logloss {ll(p0[te], y[te]).mean():.4f}  (n={te.sum()})")

# 3. shuffled labels
ys = y.copy(); ys[~te] = rng.permutation(ys[~te])
ps = np.full(n, np.nan)
for tour, (s, tr, w) in base.items():
    ps[s] = fit(X, tr, w, ys).predict_proba(X[s])[:, 1]
print(f"  3. trained on scrambled winners: acc {((ps[te] > .5) == y[te]).mean()*100:.1f}%  logloss {ll(ps[te], y[te]).mean():.4f}  (must be ~50% / ~0.693)")

# 4. planted leak
Xl = np.column_stack([X, (2 * y - 1) + rng.normal(0, 0.5, n)])
pl = np.full(n, np.nan)
for tour, (s, tr, w) in base.items():
    pl[s] = fit(Xl, tr, w).predict_proba(Xl[s])[:, 1]
print(f"  4. with a planted leak factor: acc {((pl[te] > .5) == y[te]).mean()*100:.1f}%  (must jump to ~98%: a real leak would be this visible)")

# 5. duplicates / balance
pair = Counter((dd, tt) + tuple(sorted((a, b))) for dd, tt, a, b in zip(d, t, pa, pb))
print(f"  5. same two players twice on one date: {sum(c > 1 for c in pair.values())} cases; side A wins {y.mean()*100:.2f}% (must be ~50%)")
same_ts = Counter(zip(day, pa)) + Counter(zip(day, pb))
print(f"     player with two matches at the exact same timestamp: {sum(c > 1 for c in same_ts.values())} cases")

# 2. independent Elo, written from scratch: fixed K, no surface, no margin
r = defaultdict(lambda: 1500.0); gap = np.zeros(n)
for i in range(n):
    a, b = pa[i], pb[i]
    gap[i] = r[a] - r[b]
    e = 1 / (1 + 10 ** (-gap[i] / 400))
    r[a] += 32 * (y[i] - e); r[b] -= 32 * (y[i] - e)
pe = 1 / (1 + 10 ** (-gap / 400))
print(f"  2. independent plain Elo (K=32): acc {((pe[te] > .5) == y[te]).mean()*100:.1f}%  logloss {ll(pe[te], y[te]).mean():.4f}; "
      f"our Elo gap alone: acc {((elo_p[te] > .5) == y[te]).mean()*100:.1f}%  logloss {ll(elo_p[te], y[te]).mean():.4f}; "
      f"correlation of the two gaps {np.corrcoef(gap[te], X[te, 0])[0, 1]:.3f}")

# 1. truncation test (slow: rebuilds every factor)
CUT = "2025-01-01"
P.get_json = lambda url, cache_file=None, max_age_h=None: (
    json.load(open(cache_file, encoding="utf-8")) if cache_file and os.path.exists(cache_file) else None)
P.time.sleep = lambda s: None
done, _ = P.parse_matches(E.load_cached_events())
old, _ = P.parse_matches(P.load_old_atp())
ids = {(m["tour"], m["id"]) for m in done}
done = sorted([m for m in old if (m["tour"], m["id"]) not in ids] + done, key=lambda m: m["date"])
assert len(done) == n
done = [m for m in done if m["date"][:10] < CUT]
wx = P.weather_table({m["city"] for m in done if m["city"] and not m["indoor"] and m["date"] >= P.START.isoformat()}, date(2026, 11, 28))
eng, Xt = P.Engine(exp2.load_bios()), []
for m in done:
    when, w = P.when_of(m), P.wx_of(m, wx)
    a, b = m["p"][0]["id"], m["p"][1]["id"]
    if zlib.crc32(m["id"].encode()) % 2:
        a, b = b, a
    Xt.append(eng.features(m, a, b, w, when)); eng.update(m, w, when)
Xt = np.array(Xt)
diff = np.abs(Xt - X[:len(Xt)])
print(f"  1. truncation: factors rebuilt from matches before {CUT} only ({len(Xt)} rows) vs full run: biggest difference {diff.max():.2e} "
      f"({'IDENTICAL: no factor looks at later matches' if diff.max() < 1e-9 else 'DIFFERENT: ' + ', '.join(P.Engine.FEATURES[j] for j in np.flatnonzero(diff.max(0) >= 1e-9))})")
