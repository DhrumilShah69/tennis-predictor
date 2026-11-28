"""Phase 3 (28 Nov 2026, research protocol): does a stronger model beat the shipped logistic regression?
Tested on the live setup (26 factors, men's model on ATP 2015+ with 2-year half-life, separate women's model):
  1. gradient-boosted trees (tuned on Jan-Jun 2024 only, then frozen) + trees that only fix what LR misses
  2. Bradley-Terry with time-decayed player strengths (refit every week), alone and as an extra factor
  3. calibration (slope/Platt = symmetric beta, isotonic) learned only from earlier out-of-sample predictions
  4. stacked ensemble, trained only on earlier out-of-sample predictions
Everything is walk-forward: a match is always predicted from matches before its month (BT: before its week).
Judged Jul 2024 -> Nov 2026, primary metric log loss, paired bootstrap clustered by tournament.
Run: python exp9.py
"""
import json, os, sys, zlib
from datetime import date

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

import experiment as E
import exp2
import predictor as P

NPZ = os.path.join(P.ROOT, "cache_old", "exp9_ds.npz")
VAL0, T0, END = "2024-01-01", "2024-07-01", "2026-11-28"  # burn-in/tuning starts, judged from, data ends
WTA_FROM = "2023-07-01"  # replay needs women's rows before 2024 (live uses 2024+ as of today)


def dataset():
    if os.path.exists(NPZ):
        return dict(np.load(NPZ, allow_pickle=False))
    P.get_json = lambda url, cache_file=None, max_age_h=None: (
        json.load(open(cache_file, encoding="utf-8")) if cache_file and os.path.exists(cache_file) else None)
    P.time.sleep = lambda s: None  # cache-only: no network from here
    done, _ = P.parse_matches(E.load_cached_events())
    old, _ = P.parse_matches(P.load_old_atp())
    ids = {(m["tour"], m["id"]) for m in done}
    done = sorted([m for m in old if (m["tour"], m["id"]) not in ids] + done, key=lambda m: m["date"])
    wx = P.weather_table({m["city"] for m in done if m["city"] and not m["indoor"] and m["date"] >= P.START.isoformat()}, date(2026, 11, 28))
    eng, X, y, pa, pb = P.Engine(exp2.load_bios()), [], [], [], []
    for m in done:
        when, w = P.when_of(m), P.wx_of(m, wx)
        a, b = m["p"][0]["id"], m["p"][1]["id"]
        if zlib.crc32(m["id"].encode()) % 2:
            a, b = b, a
        X.append(eng.features(m, a, b, w, when)); y.append(int(m["p"][0]["winner"] == (m["p"][0]["id"] == a)))
        pa.append(m["tour"] + a); pb.append(m["tour"] + b)
        eng.update(m, w, when)
    ds = {"X": np.array(X), "y": np.array(y), "pa": np.array(pa), "pb": np.array(pb),
          "d": np.array([m["date"][:10] for m in done]), "t": np.array([m["tour"] for m in done]),
          "ev": np.array([m["tour"] + m["event_id"] for m in done]),
          "day": np.array([P.when_of(m).timestamp() / 86400 for m in done])}
    np.savez_compressed(NPZ, **ds)
    return ds


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    ds = dataset()
    X, y, d, t, day, ev, pa, pb = (ds[k] for k in ("X", "y", "d", "t", "day", "ev", "pa", "pb"))
    n = len(y)
    print(f"{n} matches ({(t == 'atp').sum()} men's), {X.shape[1]} factors", flush=True)
    months = [f"{yy}-{mm:02d}" for yy in (2024, 2025, 2026) for mm in range(1, 13) if f"{yy}-{mm:02d}" <= END[:7]]

    def train_rows(tour, before):
        """Same rule as the live model (women: own rows; men: own rows from 2015, old ones count less)."""
        if tour == "atp":
            r = (t == "atp") & (d >= P.MEN_FROM) & (d < before)
            return r, 0.5 ** ((day[r].max() - day[r]) / P.MEN_HALF_LIFE)
        r = (t == "wta") & (d >= WTA_FROM) & (d < before)
        return r, np.ones(int(r.sum()))

    def lr_fit(Xm, tr, w):
        return LogisticRegression(C=1.0, max_iter=4000, fit_intercept=False).fit(Xm[tr], y[tr], sample_weight=w)

    def sym(Xtr, ytr, w):
        """Mirror every match (swap the two players) so trees cannot learn a side bias."""
        return np.vstack([Xtr, -Xtr]), np.concatenate([ytr, 1 - ytr]), np.concatenate([w, w])

    def hgb_fit(tr, w, hp):
        Xs, ys, ws = sym(X[tr], y[tr], w)
        return HistGradientBoostingClassifier(early_stopping=False, random_state=0, **hp).fit(Xs, ys, sample_weight=ws)

    def hgb_p(mod, Xte):
        return (mod.predict_proba(Xte)[:, 1] + 1 - mod.predict_proba(-Xte)[:, 1]) / 2  # exactly symmetric

    # ---------------------------------------------------------------- 1a. tune trees on Jan-Jun 2024 men's only
    tr, w = train_rows("atp", VAL0)
    va = (t == "atp") & (d >= VAL0) & (d < T0)
    base_val = ll(lr_fit(X, tr, w).predict_proba(X[va])[:, 1], y[va]).mean()
    print(f"\ntuning trees on {va.sum()} men's matches Jan-Jun 2024 (LR there: {base_val:.4f})", flush=True)
    grid = [dict(max_depth=dp, max_iter=it, learning_rate=lr, min_samples_leaf=200, l2_regularization=1.0)
            for dp in (2, 3) for it, lr in ((100, 0.06), (300, 0.03), (300, 0.06), (600, 0.02))]
    mono = [1 if f in ("elo", "surface_elo", "peak_elo", "form_last10") else 0 for f in P.Engine.FEATURES]
    grid += [dict(g, monotonic_cst=mono) for g in grid[:2]]
    best, HP = 9, None
    for hp in grid:
        s = ll(hgb_p(hgb_fit(tr, w, hp), X[va]), y[va]).mean()
        print(f"  depth {hp['max_depth']} trees {hp['max_iter']:3d} rate {hp['learning_rate']} {'monotone' if 'monotonic_cst' in hp else '':8s} {s:.4f}", flush=True)
        if s < best:
            best, HP = s, hp
    print(f"  chosen: {HP}", flush=True)

    # ---------------------------------------------------------------- 2a. Bradley-Terry, time-decayed, weekly refit
    def bt_walk(tour, start, stop, half, C, years=4):
        """Strength gap (a minus b) for every match in [start, stop), each from a fit on earlier matches only."""
        out = np.zeros(n)
        m = t == tour
        for w0 in np.arange(start, stop, 7.0):
            te = np.flatnonzero(m & (day >= w0) & (day < w0 + 7))
            trn = np.flatnonzero(m & (day < w0) & (day >= w0 - years * 365))
            if not len(te) or len(trn) < 200:
                continue
            idx = {p: i for i, p in enumerate(np.unique(np.concatenate([pa[trn], pb[trn]])))}
            r = np.repeat(np.arange(len(trn)), 2)
            c = np.column_stack([[idx[p] for p in pa[trn]], [idx[p] for p in pb[trn]]]).ravel()
            S = csr_matrix((np.tile([1.0, -1.0], len(trn)), (r, c)), shape=(len(trn), len(idx)))
            s = LogisticRegression(C=C, fit_intercept=False, max_iter=500).fit(
                S, y[trn], sample_weight=0.5 ** ((w0 - day[trn]) / half)).coef_[0]
            out[te] = [(s[idx[a]] if a in idx else 0.0) - (s[idx[b]] if b in idx else 0.0) for a, b in zip(pa[te], pb[te])]
        return out

    dnum = lambda s: date.fromisoformat(s).toordinal() - date(1970, 1, 1).toordinal()
    print("\ntuning Bradley-Terry on the same Jan-Jun 2024 men's matches", flush=True)
    best, BT = 9, None
    for half in (180, 365, 730):
        for C in (0.3, 1.0, 3.0):
            s = ll(sig(bt_walk("atp", dnum(VAL0), dnum(T0), half, C)[va]), y[va]).mean()
            print(f"  half-life {half:3d} days, C {C}: {s:.4f}", flush=True)
            if s < best:
                best, BT = s, (half, C)
    print(f"  chosen: half-life {BT[0]} days, C {BT[1]}; full weekly walk ...", flush=True)
    bt = bt_walk("atp", dnum("2015-01-01"), dnum(END) + 1, *BT) + bt_walk("wta", dnum(WTA_FROM), dnum(END) + 1, *BT)
    Xb = np.column_stack([X, bt])

    # ---------------------------------------------------------------- monthly replay of the base models
    names = ["lr", "trees", "lr+treefix", "bt", "lr+bt"]
    Pm = {k: np.full(n, np.nan) for k in names}
    Pm["bt"] = sig(bt)
    for mo in months:
        for tour in ("atp", "wta"):
            te = (t == tour) & np.char.startswith(d, mo)
            tr, w = train_rows(tour, mo + "-01")
            if not te.any() or tr.sum() < 300:
                continue
            m_lr = lr_fit(X, tr, w)
            Pm["lr"][te] = m_lr.predict_proba(X[te])[:, 1]
            Pm["trees"][te] = hgb_p(hgb_fit(tr, w, HP), X[te])
            Xs, _, ws = sym(X[tr], y[tr], w)
            res = np.concatenate([y[tr], 1 - y[tr]]) - m_lr.predict_proba(Xs)[:, 1]  # what LR got wrong
            fix = HistGradientBoostingRegressor(max_depth=2, max_iter=100, learning_rate=0.03, min_samples_leaf=200,
                                                l2_regularization=1.0, early_stopping=False, random_state=0).fit(Xs, res, sample_weight=ws)
            Pm["lr+treefix"][te] = np.clip(Pm["lr"][te] + (fix.predict(X[te]) - fix.predict(-X[te])) / 2, 0.01, 0.99)
            Pm["lr+bt"][te] = lr_fit(Xb, tr, w).predict_proba(Xb[te])[:, 1]
        print(f"  replay {mo}", end="\r", flush=True)

    # ---------------------------------------------------------------- 3 + 4. calibration and stacking on earlier OOS predictions
    Pm.update({k: np.full(n, np.nan) for k in ("lr slope-calibrated", "lr isotonic", "stack lr+trees", "stack all four")})
    ok = ~np.isnan(Pm["lr"])
    for mo in [m for m in months if m >= T0[:7]]:
        for tour in ("atp", "wta"):
            te = ok & (t == tour) & np.char.startswith(d, mo)
            past = ok & (t == tour) & (d >= VAL0) & (d < mo + "-01")
            if not te.any() or past.sum() < 300:
                continue
            z = logit(Pm["lr"])
            a = LogisticRegression(C=1e6, fit_intercept=False).fit(z[past, None], y[past])
            Pm["lr slope-calibrated"][te] = a.predict_proba(z[te, None])[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(
                np.concatenate([Pm["lr"][past], 1 - Pm["lr"][past]]), np.concatenate([y[past], 1 - y[past]]))
            Pm["lr isotonic"][te] = (iso.predict(Pm["lr"][te]) + 1 - iso.predict(1 - Pm["lr"][te])) / 2
            for name, cols in (("stack lr+trees", ["lr", "trees"]), ("stack all four", ["lr", "trees", "bt", "lr+bt"])):
                Z = np.column_stack([logit(Pm[c]) for c in cols])
                Pm[name][te] = LogisticRegression(C=10.0, fit_intercept=False).fit(Z[past], y[past]).predict_proba(Z[te])[:, 1]

    # ---------------------------------------------------------------- report
    judged = ok & (d >= T0) & ~np.isnan(Pm["stack all four"])
    rng = np.random.default_rng(0)

    def cmp(name, sel):
        p, p0, yy = Pm[name][sel], Pm["lr"][sel], y[sel]
        diff = ll(p0, yy) - ll(p, yy)  # positive = better than the shipped model
        evs = ev[sel]; uev = np.unique(evs); idx = {e: np.flatnonzero(evs == e) for e in uev}
        bs = [diff[np.concatenate([idx[e] for e in rng.choice(uev, len(uev))])].mean() for _ in range(1000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        conf = np.maximum(p, 1 - p) >= 0.8
        return (f"logloss {ll(p, yy).mean():.4f} ({diff.mean()*1000:+.2f}e-3 [{lo*1000:+.2f}, {hi*1000:+.2f}]) "
                f"brier {((p - yy) ** 2).mean():.4f} acc {((p > .5) == yy).mean()*100:.2f}% 80%+ {(((p > .5) == yy)[conf]).mean()*100:.1f}% "
                f"{'BETTER' if lo > 0 else 'WORSE' if hi < 0 else 'no clear effect'}")

    groups = [("ALL", judged), ("men", judged & (t == "atp")), ("women", judged & (t == "wta")),
              ("Jul 2024-Dec 2025", judged & (d < "2026-01-01")), ("Jan-Nov 2026", judged & (d >= "2026-01-01"))]
    print(f"\n\nJudged on {judged.sum()} matches, {len(np.unique(ev[judged]))} tournaments, Jul 2024 -> Nov 2026")
    for name in Pm:
        print(f"\n{name}")
        for lab, sel in groups:
            print(f"  {lab:18s} n={sel.sum():5d}  {cmp(name, sel)}", flush=True)
    sel = judged
    print("\nreliability of the shipped LR (said vs happened), favourite's side:")
    conf = np.maximum(Pm["lr"][sel], 1 - Pm["lr"][sel]); hit = (Pm["lr"][sel] > .5) == y[sel]
    for lo in (0.5, 0.6, 0.7, 0.8, 0.9):
        b = (conf >= lo) & (conf < lo + 0.1)
        print(f"  {int(lo*100)}-{int(lo*100)+10}%: said {conf[b].mean()*100:.1f}%, happened {hit[b].mean()*100:.1f}% (n={b.sum()})")
    np.savez_compressed(os.path.join(P.ROOT, "cache_old", "exp9_preds.npz"), judged=judged, **{k.replace(" ", "_").replace("+", "_"): v for k, v in Pm.items()})


if __name__ == "__main__":
    sys.exit(main())
