"""Phase 2 (28 Nov 2026, research protocol): new factor families from data we already have.
Each family is added to the shipped model and judged on a month-by-month replay (each month predicted from
earlier months only), primary metric log loss, paired bootstrap clustered by tournament.
Also: ablation of the shipped families (drop one, see if log loss gets worse) and a retirement sensitivity test.
Run: python exp6.py
"""
import math
from collections import defaultdict, deque

import numpy as np
from sklearn.linear_model import LogisticRegression

import experiment as E
import exp2
import predictor as P

done, whens, wxs, sides, y = E.load_all()  # also makes all network calls cache-only
bios = exp2.load_bios()


def ll_of(city):
    return P.geocode(city) if city else None


def km(a, b):
    if not a or not b:
        return 0.0
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def retired(m):
    w = m["p"][0] if m["p"][0]["winner"] else m["p"][1]
    l = m["p"][1] if w is m["p"][0] else m["p"][0]
    return sum(a > b for a, b in zip(w["sets"], l["sets"])) < math.ceil(m["best_of"] / 2)


FAMILIES = {
    "F6 load": ["games_1d", "games_3d", "games_14d", "back_to_back", "rest_days"],
    "F7 travel": ["travel_km", "time_zones", "surface_switch", "indoor_switch"],
    "F1 strength+": ["elo_chg_30", "elo_chg_90", "elo_chg_180", "elo_decayed"],
    "F10 career": ["age_sq", "young_rising"],
    "F11 qualifier": ["qualifier", "lucky_loser"],
    "F8 health": ["recent_retirement"],
}
NEW = [f for fs in FAMILIES.values() for f in fs]


class Eng(P.Engine):
    def __init__(self, bios):
        super().__init__(bios)
        self.h = defaultdict(lambda: deque(maxlen=60))  # (when, games, latlon, surface, indoor, retired_loss)
        self.qual = set(); self.lost_qual = set()

    def features(self, m, a, b, wx, when):
        f = super().features(m, a, b, wx, when)
        here = ll_of(m["city"])
        main = "qual" not in m["round"].lower()

        def games(pid, days):
            return sum(g for d, g, *_ in self.h[pid] if (when - d).total_seconds() <= days * 86400)

        def last(pid):
            return self.h[pid][-1] if self.h[pid] else None

        def rest(pid):
            x = last(pid)
            return min((when - x[0]).total_seconds() / 86400, 3) if x else 3

        def b2b(pid):
            x = last(pid)
            return int(bool(x) and (when - x[0]).total_seconds() <= 30 * 3600)

        def travel(pid):
            x = last(pid)
            return math.log1p(km(x[2], here) / 1000) if x else 0.0

        def tz(pid):
            x = last(pid)
            return min(abs(x[2][1] - here[1]) / 15, 12) / 4 if x and x[2] and here else 0.0

        def sw(pid, i):
            x = last(pid)
            return int(bool(x) and x[i] != (m["surface"] if i == 3 else m["indoor"]))

        def chg(pid, days):
            Pl = self.pl[pid]
            old = [e for d, e in Pl.elo_log if (when - d).days >= days]
            return (Pl.elo - old[-1]) / 100 if old else 0.0

        def decayed(pid):
            Pl = self.pl[pid]
            x = last(pid)
            off = min((when - x[0]).days, 365) if x else 365
            return (Pl.elo - (Pl.elo - 1500) * 0.3 * off / 365) / 100

        def age(pid):
            d = (self.bios.get((m["tour"], pid)) or {}).get("dob")
            return (when - P.datetime.fromisoformat(d.replace("Z", "+00:00"))).days / 365.25 if d else 26.0

        def rec_ret(pid):
            return int(any(r and (when - d).days <= 30 for d, _, _, _, _, r in self.h[pid]))

        ev = m["event_id"]
        return f + [
            (games(a, 1) - games(b, 1)) / 20, (games(a, 3) - games(b, 3)) / 40, (games(a, 14) - games(b, 14)) / 100,
            b2b(a) - b2b(b), rest(a) - rest(b),
            travel(a) - travel(b), tz(a) - tz(b), sw(a, 3) - sw(b, 3), sw(a, 4) - sw(b, 4),
            chg(a, 30) - chg(b, 30), chg(a, 90) - chg(b, 90), chg(a, 180) - chg(b, 180), decayed(a) - decayed(b),
            ((age(a) - 26) ** 2 - (age(b) - 26) ** 2) / 25,
            chg(a, 180) * (age(a) < 23) - chg(b, 180) * (age(b) < 23),
            (int(main and (ev, a) in self.qual) - int(main and (ev, b) in self.qual)),
            (int(main and (ev, a) in self.lost_qual) - int(main and (ev, b) in self.lost_qual)),
            rec_ret(a) - rec_ret(b),
        ]

    def update(self, m, wx, when):
        super().update(m, wx, when)
        here, ret = ll_of(m["city"]), retired(m)
        for x in m["p"]:
            self.h[x["id"]].append((when, sum(x["sets"]) + sum(o["sets"]) if False else sum(s for p in m["p"] for s in p["sets"]),
                                   here, m["surface"], m["indoor"], ret and not x["winner"]))
            if "qual" in m["round"].lower():
                self.qual.add((m["event_id"], x["id"]))
                if not x["winner"]:
                    self.lost_qual.add((m["event_id"], x["id"]))


print("building factors ...", flush=True)
eng, rows = Eng(bios), []
for m, w, wx, (a, b) in zip(done, whens, wxs, sides):
    rows.append(eng.features(m, a, b, wx, w)); eng.update(m, wx, w)
X = np.array(rows)
NB = len(P.Engine.FEATURES)
COL = {n: i for i, n in enumerate(P.Engine.FEATURES + NEW)}
d = np.array([m["date"][:10] for m in done]); tour = np.array([m["tour"] for m in done])
evid = np.array([m["tour"] + m["event_id"] for m in done]); ret = np.array([retired(m) for m in done])
months = sorted({x[:7] for x in d if "2024-07" <= x[:7] <= "2026-11"})
test = (d >= "2024-07-01")


def replay(cols, drop_ret=False):
    p = np.full(len(y), np.nan)
    for mo in months:
        tr = (d >= "2023-07-01") & (d < mo + "-01")
        if drop_ret:
            tr &= ~ret
        te = np.array([x.startswith(mo) for x in d])
        p[te] = LogisticRegression(C=1.0, max_iter=4000, fit_intercept=False).fit(X[tr][:, cols], y[tr]).predict_proba(X[te][:, cols])[:, 1]
    return p


def ll(p):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


ev_ids = np.unique(evid[test]); ev_idx = {e: np.flatnonzero(test & (evid == e)) for e in ev_ids}


def cmp(name, p, base):
    diff = ll(base) - ll(p)  # positive = new is better
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(1000):  # bootstrap whole tournaments
        pick = np.concatenate([ev_idx[e] for e in rng.choice(ev_ids, len(ev_ids))])
        bs.append(diff[pick].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    acc = lambda q, s: ((q[s] > .5) == y[s]).mean() * 100
    atp = test & (tour == "atp")
    verdict = "KEEP" if lo > 0 else "drop" if hi < 0 else "no clear effect"
    print(f"  {name:30s} logloss {ll(p)[test].mean():.4f} ({diff[test].mean()*1000:+.2f}e-3 [{lo*1000:+.2f}, {hi*1000:+.2f}])  "
          f"acc {acc(p, test):.2f}% (men {acc(p, atp):.2f}%)  -> {verdict}", flush=True)


if __name__ == "__main__":
    base_cols = list(range(NB))
    base = replay(base_cols)
    print(f"\nreplay {months[0]}..{months[-1]}: {test.sum()} matches, {len(ev_ids)} tournaments")
    print(f"  {'shipped model':30s} logloss {ll(base)[test].mean():.4f}  acc {((base[test] > .5) == y[test]).mean()*100:.2f}%")
    print("\n-- add one new family --")
    for fam, fs in FAMILIES.items():
        cmp("+ " + fam, replay(base_cols + [COL[f] for f in fs]), base)
    cmp("+ all new families", replay(base_cols + [COL[f] for f in NEW]), base)
    print("\n-- retirement sensitivity (drop retired matches from training rows) --")
    cmp("train without retirements", replay(base_cols, drop_ret=True), base)
    print("\n-- ablation: remove one shipped family (positive = removing it HELPS) --")
    SHIPPED = {"strength (Elo, surface, peak, trend, layoff)": ["elo", "surface_elo", "peak_elo", "elo_trend_60d", "elo_x_rust"],
               "form + games share": ["form_last10", "games_share", "games_share_vs_expected"],
               "head to head": ["h2h", "h2h_surface"],
               "situational records": ["best_of_5_skill", "best_of_3_skill", "deciding_set", "tiebreaks", "this_tournament", "grand_slams", "indoor"],
               "weather + home": ["heat", "wind", "home"],
               "load + rust": ["fatigue_7d", "rust"],
               "experience + age": ["experience", "age"]}
    for fam, fs in SHIPPED.items():
        cmp("- " + fam, replay([c for c in base_cols if P.Engine.FEATURES[c] not in fs]), base)
