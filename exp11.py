"""Phase 5 (28 Nov 2026, research protocol): hidden-pattern hunt, plus the family ablation the PDF's Phase 4 asks for.
Each hypothesis below was written down with a mechanism and expected direction BEFORE it was run.
Test: add the one feature to the shipped model, month-by-month replay (each month predicted from earlier months only).
  explore = Jul 2024-Dec 2025, confirm = Jan-Nov 2026 (later period), log loss gain, bootstrap clustered by tournament,
  Benjamini-Hochberg across all hypotheses on the confirm period, placebo = same feature shuffled.
  Raw effect = in matches where the pattern applies, how many points the affected player did better/worse than the shipped model said.
Run: python exp9.py ; python exp11.py
"""
import json, math, os
from collections import Counter, defaultdict, deque
from datetime import date, datetime

import numpy as np
from sklearn.linear_model import LogisticRegression

import experiment as E
import exp2
import exp9
import predictor as P

ds = exp9.dataset()
X, y, d, t, day, ev, pa, pb = (ds[k] for k in ("X", "y", "d", "t", "day", "ev", "pa", "pb"))
n = len(y)
P.get_json = lambda url, cache_file=None, max_age_h=None: (
    json.load(open(cache_file, encoding="utf-8")) if cache_file and os.path.exists(cache_file) else None)
P.time.sleep = lambda s: None  # cache-only
done, _ = P.parse_matches(E.load_cached_events())
old, _ = P.parse_matches(P.load_old_atp())
ids = {(m["tour"], m["id"]) for m in done}
done = sorted([m for m in old if (m["tour"], m["id"]) not in ids] + done, key=lambda m: m["date"])
assert len(done) == n and all(m["date"][:10] == x for m, x in zip(done, d)), "match order differs from exp9 dataset"
wx = P.weather_table({m["city"] for m in done if m["city"] and not m["indoor"] and m["date"] >= P.START.isoformat()}, date(2026, 11, 28))
bios = exp2.load_bios()

# name: (mechanism, expected sign of the effect on the affected player, clean = idea did not come from looking at this test window)
HYP = {
    "H1 long match then short rest": ("last match went the distance or 30+ games and was under 30 hours ago: legs not recovered", -1, True),
    "H2 heavy load x age 30+": ("games in the last 3 days hurt players aged 30+ more than the model's flat load factor says", -1, True),
    "H3 taller player on fast court": ("height = serve proxy; grass and indoor reward serve more", +1, True),
    "H4 2nd-3rd match back from layoff": ("60+ days off: model handles the first match back (rust), but timing is still off for the next two", -1, True),
    "H5 title hangover": ("won a title in the last 14 days: tired and flat at the next event", -1, True),
    "H6 heat x age 30+": ("30C+ outdoors is harder on older players", -1, True),
    "H7 giant-killer letdown": ("just won a match they had under 30% (Elo) to win, same event: emotional and physical letdown next round", -1, True),
    "H8 previous opponent retired": ("opponent retired last round, same event: fresher than the model thinks", +1, True),
    "H9 rating gap counts more in best-of-5": ("longer format = less luck, favourites win more than the rating says", +1, False),
    "H10 rating gap counts less with thin history": ("a player with under 40 matches has a noisy rating, so the gap should be trusted less", -1, False),
}


def retired(m):
    w, l = (m["p"][0], m["p"][1]) if m["p"][0]["winner"] else (m["p"][1], m["p"][0])
    return sum(a > b for a, b in zip(w["sets"], l["sets"])) < math.ceil(m["best_of"] / 2)


def bio(m, pid, when):
    b = bios.get((m["tour"], pid)) or {}
    age = (when - datetime.fromisoformat(b["dob"].replace("Z", "+00:00"))).days / 365.25 if b.get("dob") else 26.0
    return age, b.get("height") or None


# ---------------------------------------------------------------- walk every match once, state known BEFORE the match only
hist = defaultdict(lambda: deque(maxlen=40))   # (day, games)
last = {}                                      # player -> dict about the previous match
since_layoff = defaultdict(lambda: 99)         # matches played since a 60+ day gap
title = {}                                     # player -> day of last title
seen = Counter()
F = {k: np.zeros(n) for k in HYP}
A = {k: np.zeros(n) for k in HYP}  # +1 pattern applies to side a only, -1 side b only, 0 neither/both (for the raw effect)
elo_p = 1 / (1 + 10 ** (-X[:, 0] / 4))

for i, m in enumerate(done):
    when = P.when_of(m)
    a, b = pa[i], pb[i]
    w = P.wx_of(m, wx)
    hot = bool(w) and w[0] is not None and w[0] >= 30
    fast = m["indoor"] or m["surface"] == "grass"
    v = {}
    for side, p in (("a", a), ("b", b)):
        L = last.get(p)
        age, height = bio(m, p[3:], when)
        hrs = (day[i] - L["day"]) * 24 if L else 1e9
        same_ev = bool(L) and L["ev"] == ev[i]
        back = since_layoff[p] + (0 if hrs < 60 * 24 else -99)  # this match is the first one back if the gap is 60+ days
        v[side] = {
            "H1 long match then short rest": float(hrs <= 30 and (L["long"] if L else False)),
            "H2 heavy load x age 30+": sum(g for dd, g in hist[p] if day[i] - dd <= 3) / 40 * (age >= 30),
            "H3 taller player on fast court": ((height - 72) / 4 if height else 0.0) * fast,
            "H4 2nd-3rd match back from layoff": float(back in (0, 1)),  # counter is 0 right after the first match back
            "H5 title hangover": float(p in title and 0 < day[i] - title[p] <= 14 and not same_ev),
            "H6 heat x age 30+": float(hot and age >= 30),
            "H7 giant-killer letdown": float(same_ev and L["won"] and L["p"] < 0.3),
            "H8 previous opponent retired": float(same_ev and L["won"] and L["ret"]),
        }
    for k in v["a"]:
        F[k][i] = v["a"][k] - v["b"][k]
        A[k][i] = np.sign(F[k][i])
    thin = min(seen[a], seen[b]) < 40
    F["H9 rating gap counts more in best-of-5"][i] = X[i, 0] * (m["best_of"] == 5)
    F["H10 rating gap counts less with thin history"][i] = X[i, 0] * thin
    fav = 1 if X[i, 0] > 0 else -1  # "affected player" = the favourite, in the matches the idea is about
    A["H9 rating gap counts more in best-of-5"][i] = fav * (m["best_of"] == 5)
    A["H10 rating gap counts less with thin history"][i] = fav * thin
    # ---- update state with this match's result
    games = sum(m["p"][0]["sets"]) + sum(m["p"][1]["sets"])
    nsets = len(m["p"][0]["sets"])
    ret = retired(m)
    for p, won, pe in ((a, y[i] == 1, elo_p[i]), (b, y[i] == 0, 1 - elo_p[i])):
        gap = (day[i] - last[p]["day"]) if p in last else 0
        since_layoff[p] = 0 if gap >= 60 else since_layoff[p] + 1
        hist[p].append((day[i], games)); seen[p] += 1
        last[p] = {"day": day[i], "ev": ev[i], "won": bool(won), "p": pe, "ret": ret,
                   "long": (nsets == m["best_of"] and not ret) or games >= 30}
        if won and m["round"] == "Final":
            title[p] = day[i]

# ---------------------------------------------------------------- replay
T0, MID = "2024-07-01", "2026-01-01"
months = [f"{yy}-{mm:02d}" for yy in (2024, 2025, 2026) for mm in range(1, 13) if "2024-07" <= f"{yy}-{mm:02d}" <= "2026-11"]
test = d >= T0


def replay(Xm):
    p = np.full(n, np.nan); coef = []
    for mo in months:
        for tour in ("atp", "wta"):
            te = (t == tour) & np.char.startswith(d, mo)
            if not te.any():
                continue
            if tour == "atp":
                tr = (t == "atp") & (d >= P.MEN_FROM) & (d < mo + "-01"); w = 0.5 ** ((day[tr].max() - day[tr]) / P.MEN_HALF_LIFE)
            else:
                tr = (t == "wta") & (d >= exp9.WTA_FROM) & (d < mo + "-01"); w = None
            mod = LogisticRegression(C=1.0, max_iter=4000, fit_intercept=False).fit(Xm[tr], y[tr], sample_weight=w)
            p[te] = mod.predict_proba(Xm[te])[:, 1]; coef.append(mod.coef_[0][-1])
    return p, float(np.mean(coef))


ll = exp9.ll
rng = np.random.default_rng(0)


def boot(v, sel, B=1000):
    """mean, 95% CI and one-sided p (share of resamples <= 0), resampling whole tournaments."""
    x, evs = v[sel], ev[sel]
    uev = np.unique(evs); idx = {e: np.flatnonzero(evs == e) for e in uev}
    bs = np.array([x[np.concatenate([idx[e] for e in rng.choice(uev, len(uev))])].mean() for _ in range(B)])
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (np.sum(bs <= 0) + 1) / (B + 1)


p0, _ = replay(X)
l0 = ll(p0[test], y[test]); full0 = np.full(n, np.nan); full0[test] = l0
early, late = test & (d < MID), test & (d >= MID)
print(f"{n} matches; judged {test.sum()} (explore {early.sum()}, confirm {late.sum()}); shipped log loss {l0.mean():.4f}\n", flush=True)

res = {}
for k, (mech, sign, clean) in HYP.items():
    p1, c = replay(np.column_stack([X, F[k]]))
    g = full0 - ll(p1, y)
    perm = F[k].copy()
    for tour in ("atp", "wta"):
        s = np.flatnonzero(t == tour); perm[s] = perm[s][np.random.default_rng(1).permutation(len(s))]
    gp = full0 - ll(replay(np.column_stack([X, perm]))[0], y)
    app = test & (A[k] != 0)
    raw = np.where(A[k] > 0, y - p0, (1 - y) - (1 - p0))  # affected player's result minus what the shipped model said
    r = boot(np.where(app, raw, 0.0), app) if app.sum() >= 30 else (float("nan"),) * 4
    res[k] = dict(c=c, sign=sign, clean=clean, n=int(app.sum()), raw=r, e=boot(g, early), l=boot(g, late), pl=boot(gp, test),
                  yr=[g[test & np.char.startswith(d, yy)].mean() * 1000 for yy in ("2024", "2025", "2026")])
    print(f"done {k}", flush=True)

# Benjamini-Hochberg at 10% on the confirm-period p-values
ks = sorted(res, key=lambda k: res[k]["l"][3]); passed = set(); mtests = len(ks)
for rank, k in enumerate(ks, 1):
    if res[k]["l"][3] <= 0.10 * rank / mtests:
        passed = set(ks[:rank])
print()
for k, r in res.items():
    right = (r["c"] > 0) == (r["sign"] > 0)
    verdict = ("CONFIRMED" if k in passed and right and r["e"][0] > 0
               else "weak" if right and r["e"][0] > 0 and r["l"][0] > 0 else "rejected")
    print(f"{k}{'' if r['clean'] else '  (idea came from Phase 4 slices: not a clean test)'}\n    why: {HYP[k][0]}\n"
          f"    applies to {r['n']} judged matches; affected player vs shipped model: {r['raw'][0]*100:+.1f} pts [{r['raw'][1]*100:+.1f}, {r['raw'][2]*100:+.1f}]\n"
          f"    weight {r['c']:+.3f} (expected {'+' if r['sign'] > 0 else '-'}) {'right way' if right else 'WRONG WAY'}\n"
          f"    log loss gain: explore {r['e'][0]*1000:+.2f}e-3 [{r['e'][1]*1000:+.2f},{r['e'][2]*1000:+.2f}]  confirm {r['l'][0]*1000:+.2f}e-3 [{r['l'][1]*1000:+.2f},{r['l'][2]*1000:+.2f}] p={r['l'][3]:.3f}"
          f"  by year 2024/25/26: {r['yr'][0]:+.2f} {r['yr'][1]:+.2f} {r['yr'][2]:+.2f}\n"
          f"    placebo (shuffled): {r['pl'][0]*1000:+.2f}e-3 [{r['pl'][1]*1000:+.2f},{r['pl'][2]*1000:+.2f}]   -> {verdict}\n", flush=True)

# ---------------------------------------------------------------- PDF Phase 4 gap: ablation by factor family (drop it, see what it costs)
FAM = {"strength (Elo, surface, peak)": ["elo", "surface_elo", "peak_elo"],
       "form + games won": ["form_last10", "elo_trend_60d", "games_share", "games_share_vs_expected"],
       "format + pressure records": ["best_of_5_skill", "best_of_3_skill", "deciding_set", "tiebreaks"],
       "venue records": ["this_tournament", "grand_slams", "indoor"],
       "load + rest": ["fatigue_7d", "games_1d", "games_3d", "games_14d", "back_to_back", "rest_days"],
       "layoff": ["rust", "elo_x_rust"], "career (experience, age)": ["experience", "age"], "entry (qualifier, lucky loser)": ["qualifier", "lucky_loser"]}
C = {f: i for i, f in enumerate(P.Engine.FEATURES)}
print("Ablation: log loss cost of removing one family (positive = the family helps)")
for name, fs in FAM.items():
    keep = [i for f, i in C.items() if f not in fs]
    cost = ll(replay(X[:, keep])[0], y) - full0
    out = [boot(cost, test & (t == tour)) for tour in ("atp", "wta")]
    print(f"  {name:32s} men {out[0][0]*1000:+6.2f}e-3 [{out[0][1]*1000:+.2f},{out[0][2]*1000:+.2f}]   women {out[1][0]*1000:+6.2f}e-3 [{out[1][1]*1000:+.2f},{out[1][2]*1000:+.2f}]", flush=True)
