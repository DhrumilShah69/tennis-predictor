"""Round 2 experiments (28 Nov 2026): new factors (age, height, lefty, Glicko-style uncertainty,
tournament level) + new models (small neural net). Same splits as experiment.py.
Run: python exp2.py fetch   (player bios from ESPN, cached)
     python exp2.py         (experiments)
"""
import json, math, os, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import predictor as P
NET_GET = P.get_json

BIO = os.path.join(P.CACHE, "athletes")
URL = "https://sports.core.api.espn.com/v2/sports/tennis/leagues/{t}/athletes/{i}"


def bio_path(t, i):
    return os.path.join(BIO, t, i + ".json")


def fetch_bios(ids):
    def one(ti):
        t, i = ti
        if os.path.exists(bio_path(t, i)):
            return
        d = NET_GET(URL.format(t=t, i=i))
        if not d:
            return
        slim = {"dob": d.get("dateOfBirth"), "height": d.get("height"),
                "hand": ((d.get("hand") or {}).get("type") or (d.get("hand") or {}).get("displayValue")), "_fetched": d.get("_fetched", 0)}
        os.makedirs(os.path.dirname(bio_path(t, i)), exist_ok=True)
        json.dump(slim, open(bio_path(t, i), "w"))

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, sorted(ids)))


def load_bios():
    out = {}
    for t in ("atp", "wta"):
        d = os.path.join(BIO, t)
        for fn in os.listdir(d) if os.path.isdir(d) else []:
            out[(t, fn[:-5])] = json.load(open(os.path.join(d, fn)))
    return out


LEVEL = {"slam": 1.0, "masters": 0.6, "other": 0.0}
MASTERS = ("indian wells", "bnp", "miami", "monte", "madrid", "internazionali", "italian", "rome", "canada", "national bank",
           "cincinnati", "western", "shanghai", "paris masters", "rolex paris", "wuhan", "beijing", "china open", "dubai",
           "qatar", "doha", "finals")


class Eng(P.Engine):
    """Shipped engine + extra factors + optional match-importance K weighting."""
    EXTRA = ["age", "age_x_elo", "height", "lefty_edge", "uncert_x_elo", "level_skill", "qual"]

    def __init__(self, bios, kslam=1.0):
        super().__init__()
        self.bios, self.kslam = bios, kslam
        self.last = {}

    def level(self, m):
        n = m["event"].lower()
        return "slam" if m["slam"] else "masters" if any(k in n for k in MASTERS) else "other"

    def contexts(self, m, wx):
        return super().contexts(m, wx) + ["lvl:" + self.level(m)]

    def features(self, m, a, b, wx, when):
        f = super().features(m, a, b, wx, when)
        bio = lambda pid: self.bios.get((m["tour"], pid)) or {}

        def age(pid):
            d = bio(pid).get("dob")
            return (when - datetime.fromisoformat(d.replace("Z", "+00:00"))).days / 365.25 if d else 26.0

        def ht(pid):
            h = bio(pid).get("height")
            return h if h and 55 < h < 90 else (73.0 if m["tour"] == "atp" else 68.0)

        def lefty(pid):
            return int(str(bio(pid).get("hand") or "").upper().startswith("L"))

        A, B = self.pl[a], self.pl[b]
        da = (A.elo - B.elo) / 100
        unc = 1 / math.sqrt(1 + min(A.n, B.n) / 10)  # fewer matches -> less sure of the gap
        lv = self.level(m)
        r = lambda Pl: P.shrunk(*Pl.res["lvl:" + lv]) if ("lvl:" + lv) in Pl.res else 0.0
        q = "qual" in m["round"].lower()
        return f + [
            (age(a) - age(b)) / 5,
            da * ((min(age(a), age(b)) < 23) * 1.0),  # young players' Elo lags their real level
            (ht(a) - ht(b)) / 4,
            lefty(a) - lefty(b),
            da * unc,
            r(A) - r(B),
            da * q,
        ]

    def k(self, n):
        return super().k(n) * getattr(self, "_kmul", 1.0)

    def update(self, m, wx, when):
        self._kmul = self.kslam if m["slam"] else 1.0
        super().update(m, wx, when)
        self._kmul = 1.0


def build_X(done, whens, wxs, sides, bios, kslam=1.0):
    eng = Eng(bios, kslam)
    X = []
    for m, w, wx, (a, b) in zip(done, whens, wxs, sides):
        X.append(eng.features(m, a, b, wx, w))
        eng.update(m, wx, w)
    return np.array(X)


def main():
    import experiment as E
    done, whens, wxs, sides, y = E.load_all()
    if "fetch" in sys.argv:
        fetch_bios({(m["tour"], x["id"]) for m in done for x in m["p"]})
        print("bios:", len(load_bios())); return
    bios = load_bios()
    print("bios", len(bios))
    d = np.array([m["date"][:10] for m in done])
    tour = np.array([m["tour"] for m in done])
    tr, va, te = (d >= "2024-01-01") & (d < "2025-06-01"), (d >= "2025-06-01") & (d < "2025-11-28"), d >= "2025-11-28"
    trf = (d >= "2024-01-01") & (d < "2025-11-28")  # train for the test year = train + val
    nb = len(P.Engine.FEATURES)

    def lr(Xa, ya, Xb, C=1.0):
        s = StandardScaler(with_mean=False).fit(Xa)
        return LogisticRegression(C=C, max_iter=4000).fit(s.transform(Xa), ya).predict_proba(s.transform(Xb))[:, 1]

    def mlp(Xa, ya, Xb):
        s = StandardScaler(with_mean=False).fit(Xa)
        Xa2, Xb2 = s.transform(Xa), s.transform(Xb)
        ps = []
        for seed in range(5):  # symmetric training: every match seen from both sides
            m = MLPClassifier((32, 16), alpha=1e-2, max_iter=300, early_stopping=True, random_state=seed)
            m.fit(np.vstack([Xa2, -Xa2]), np.concatenate([ya, 1 - ya]))
            ps.append((m.predict_proba(Xb2)[:, 1] + 1 - m.predict_proba(-Xb2)[:, 1]) / 2)
        return np.mean(ps, 0)

    def score(p, msk):
        yy = y[msk]; p = np.clip(p, 1e-6, 1 - 1e-6)
        conf = np.maximum(p, 1 - p); hi = conf >= 0.8
        return (round(np.mean((p > .5) == yy) * 100, 2), round(float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p))), 4),
                round(float(np.mean((p[hi] > .5) == yy[hi]) * 100), 1), round(float(hi.mean() * 100), 1))

    def run(name, X, cols, fit=lr, **kw):
        Xc = X[:, cols]
        v = score(fit(Xc[tr], y[tr], Xc[va], **kw), va)
        t = score(fit(Xc[trf], y[trf], Xc[te], **kw), te)
        print(f"{name:34s} val acc {v[0]} ll {v[1]} | TEST acc {t[0]} ll {t[1]} 80%+: {t[2]}% of {t[3]}%", flush=True)
        return v, t

    X = build_X(done, whens, wxs, sides, bios)
    base = list(range(nb))
    run("shipped (raw LR)", X, base, fit=lambda a, b, c: LogisticRegression(C=1.0, max_iter=4000).fit(a, b).predict_proba(c)[:, 1])
    run("shipped, scaled", X, base)
    for C in (0.01, 0.1):
        run(f"shipped, scaled C={C}", X, base, C=C)
    for j, n in enumerate(Eng.EXTRA):
        run("+ " + n, X, base + [nb + j])
    allx = base + list(range(nb, nb + len(Eng.EXTRA)))
    run("+ all new", X, allx)
    run("MLP 32-16 (deep-ish net), base", X, base, fit=mlp)
    run("MLP 32-16, all new", X, allx, fit=mlp)
    for ks in (1.2, 1.5):
        Xk = build_X(done, whens, wxs, sides, bios, ks)
        run(f"slam K x{ks}", Xk, base)


if __name__ == "__main__":
    main()
