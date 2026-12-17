"""17 Dec 2026 check-up: is the model getting better, where does it go wrong, and which ideas help on held-out matches.
Every prediction here is walk-forward: a match is predicted by a model trained only on matches before its month
(ratings/factors only ever see earlier matches, see predictor.Engine). Cache-only, no network.
  python exp13.py report   -> record Jan 2024 -> today, trend, breakdowns
  python exp13.py ideas    -> each idea vs the live setup: explore Jul 2024-Dec 2025, confirm Jan-Dec 2026
"""
import json, os, sys, zlib
from collections import defaultdict
from datetime import date

import numpy as np
from sklearn.linear_model import LogisticRegression

import experiment as E
import exp2
import importlib
PRED = os.environ.get("PRED", "predictor")  # PRED=predictor_orig: the code before the 17 Dec id fix
P = importlib.import_module(PRED)

OUT = os.path.join(P.ROOT, "cache_old")
OLD_WTA = os.path.join(P.ROOT, "cache_old", "espn", "wta")


def load_old(folder, tour):
    out = {}
    for fn in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        with open(os.path.join(folder, fn), encoding="utf-8") as f:
            for e in json.load(f).get("events", []):
                out[e["id"]] = (tour, e)
    return list(out.values())


def dataset(old_wta=False, tag="base"):
    path = os.path.join(OUT, f"exp13_{tag}_{PRED}.npz")
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=False))
    P.get_json = lambda url, cache_file=None, max_age_h=None: (
        json.load(open(cache_file, encoding="utf-8")) if cache_file and os.path.exists(cache_file) else None)
    done, _ = P.parse_matches(E.load_cached_events())
    old = load_old(os.path.join(P.OLD, "atp"), "atp") + (load_old(OLD_WTA, "wta") if old_wta else [])
    old, _ = P.parse_matches(old)
    ids = {(m["tour"], m["id"]) for m in done}
    done = sorted([m for m in old if (m["tour"], m["id"]) not in ids] + done, key=lambda m: m["date"])
    eng, X, y, meta = P.Engine(exp2.load_bios()), [], [], []
    for m in done:
        when = P.when_of(m)
        a, b = m["p"][0]["id"], m["p"][1]["id"]
        if zlib.crc32(m["id"].encode()) % 2:
            a, b = b, a
        X.append(eng.features(m, a, b, None, when)); y.append(int(m["p"][0]["winner"] == (m["p"][0]["id"] == a)))
        rnd = m["round"].lower()
        meta.append((m["date"][:10], m["tour"], m["tour"] + m["event_id"], when.timestamp() / 86400, m["surface"] + ("-indoor" if m["indoor"] else ""),
                     int(m["slam"]), "qual" if "qual" in rnd else "late" if any(k in rnd for k in ("quarter", "semi", "final")) else "early",
                     min(eng.pl[P.pk(m["tour"], a) if hasattr(P, "pk") else a].n, eng.pl[P.pk(m["tour"], b) if hasattr(P, "pk") else b].n), m["id"], a))
        eng.update(m, None, when)
    cols = list(zip(*meta))
    ds = {"X": np.array(X), "y": np.array(y), "d": np.array(cols[0]), "t": np.array(cols[1]), "ev": np.array(cols[2]),
          "day": np.array(cols[3]), "surf": np.array(cols[4]), "slam": np.array(cols[5]), "stage": np.array(cols[6]),
          "nmin": np.array(cols[7]), "id": np.array(cols[8]), "a": np.array(cols[9])}
    np.savez_compressed(path, **ds)
    return ds


def walk(ds, wta_from="2023-07-01", wta_half=None, C=1.0, extra=None, start="2024-01"):
    """Monthly refit, live rules. Returns p (nan where not predicted)."""
    X, y, d, t, day = ds["X"], ds["y"], ds["d"], ds["t"], ds["day"]
    if extra is not None:
        X = np.column_stack([X, extra])
    p = np.full(len(y), np.nan)
    months = sorted({x[:7] for x in d if x[:7] >= start})
    for mo in months:
        nxt = f"{int(mo[:4]) + (mo[5:] == '12')}-{1 if mo[5:] == '12' else int(mo[5:]) + 1:02d}"
        for tour in ("atp", "wta"):
            if tour == "atp":
                r, half = (t == "atp") & (d >= P.TRAIN_FROM) & (d < mo + "-01"), P.HALF_LIFE
            else:
                r, half = (t == "wta") & (d >= wta_from) & (d < mo + "-01"), wta_half
            w = 0.5 ** ((day[r].max() - day[r]) / half) if half else None
            m = LogisticRegression(C=C, max_iter=4000, fit_intercept=False).fit(X[r], y[r], sample_weight=w)
            te = (t == tour) & (d >= mo + "-01") & (d < nxt + "-01")
            if te.any():
                p[te] = m.predict_proba(X[te])[:, 1]
    return p


def ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def row(p, y, sel):
    pp, yy = p[sel], y[sel]
    conf = np.maximum(pp, 1 - pp)
    return {"n": int(sel.sum()), "acc": round(100 * float(((pp > .5) == yy).mean()), 1),
            "said": round(100 * float(conf.mean()), 1), "ll": round(float(ll(pp, yy).mean()), 4)}


def report():
    ds = dataset()
    y, d, t, X = ds["y"], ds["d"], ds["t"], ds["X"]
    p = walk(ds)
    ok = ~np.isnan(p)
    elo = 1 / (1 + 10 ** (-X[:, 0] / 4))
    print(f"walk-forward predictions: {ok.sum()} matches, {min(d[ok])} -> {max(d[ok])}\n")

    def show(title, groups):
        print(title)
        for lab, sel in groups:
            sel = sel & ok
            if sel.sum() >= 30:
                r, e = row(p, y, sel), row(elo, y, sel)
                print(f"  {lab:28s} n={r['n']:6d}  right {r['acc']:5.1f}%  (it said {r['said']:5.1f}%)  logloss {r['ll']:.4f}   plain Elo {e['acc']:5.1f}%")
        print()

    show("by half-year", [(f"{yy} {'Jan-Jun' if h == 0 else 'Jul-Dec'}", (d >= f"{yy}-{'01' if h == 0 else '07'}-01") & (d < (f"{yy}-07-01" if h == 0 else f"{yy + 1}-01-01")))
                          for yy in (2024, 2025, 2026) for h in (0, 1)])
    show("by year and tour", [(f"{yy} {tt}", (d >= f"{yy}") & (d < f"{yy + 1}") & (t == tt)) for tt in ("atp", "wta") for yy in (2024, 2025, 2026)])
    show("by surface", [(s, ds["surf"] == s) for s in sorted(set(ds["surf"]))])
    show("by level / stage", [("Grand Slams", ds["slam"] == 1), ("other events", ds["slam"] == 0), ("qualifying", ds["stage"] == "qual"),
                              ("main draw, before QF", ds["stage"] == "early"), ("quarter-final onward", ds["stage"] == "late")])
    show("by how much it knows the players (fewer past matches of the two)",
         [("under 10 matches", ds["nmin"] < 10), ("10-39", (ds["nmin"] >= 10) & (ds["nmin"] < 40)), ("40-149", (ds["nmin"] >= 40) & (ds["nmin"] < 150)), ("150+", ds["nmin"] >= 150)])
    fav = np.sign(X[:, 0]) == np.sign(p - .5)  # model backs the higher-rated (Elo) player
    show("favourite vs underdog (favourite = higher Elo rating)", [("model backs the favourite", fav), ("model backs the underdog", ~fav)])
    conf = np.maximum(p, 1 - p)
    show("by how confident it was", [(f"{lo}-{lo + 10}%", (conf * 100 >= lo) & (conf * 100 < lo + 10)) for lo in (50, 60, 70, 80, 90)])
    # misses: big upsets
    miss = ok & ((p > .5) != y)
    print(f"misses: {miss.sum()} of {ok.sum()}; misses where it said 75%+: {(miss & (conf >= .75)).sum()}  ({100 * (miss & (conf >= .75)).sum() / max(1, (ok & (conf >= .75)).sum()):.1f}% of its 75%+ picks)")


def compare(name, p, p0, ds, groups):
    y, ev = ds["y"], ds["ev"]
    rng = np.random.default_rng(0)
    print(name)
    for lab, sel in groups:
        sel = sel & ~np.isnan(p) & ~np.isnan(p0)
        diff = ll(p0[sel], y[sel]) - ll(p[sel], y[sel])
        dacc = ((p[sel] > .5) == y[sel]).astype(float) - ((p0[sel] > .5) == y[sel])
        evs = ev[sel]; uev = np.unique(evs); idx = {e: np.flatnonzero(evs == e) for e in uev}
        bs, ba = [], []
        for _ in range(1000):
            j = np.concatenate([idx[e] for e in rng.choice(uev, len(uev))])
            bs.append(diff[j].mean()); ba.append(dacc[j].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        alo, ahi = np.percentile(ba, [2.5, 97.5])
        print(f"  {lab:20s} n={sel.sum():5d}  acc {100 * ((p0[sel] > .5) == y[sel]).mean():.2f} -> {100 * ((p[sel] > .5) == y[sel]).mean():.2f} "
              f"({100 * dacc.mean():+.2f} [{100 * alo:+.2f},{100 * ahi:+.2f}])  logloss gain {diff.mean() * 1000:+.2f}e-3 [{lo * 1000:+.2f},{hi * 1000:+.2f}] "
              f"{'BETTER' if lo > 0 else 'WORSE' if hi < 0 else 'no clear effect'}", flush=True)


def ideas():
    base = dataset()
    p0 = walk(base)
    t, d = base["t"], base["d"]
    G = lambda ds: [("explore 24H2-25", (ds["d"] >= "2024-07-01") & (ds["d"] < "2026-01-01")), ("confirm 2026", ds["d"] >= "2026-01-01"),
                    ("  men 2026", (ds["d"] >= "2026-01-01") & (ds["t"] == "atp")), ("  women 2026", (ds["d"] >= "2026-01-01") & (ds["t"] == "wta"))]
    which = sys.argv[2:] or ["C", "halflife", "slam", "oldwta"]
    if "idfix" in which:
        orig = os.path.join(OUT, "exp13_base_predictor_orig.npz")
        ob = dict(np.load(orig))
        assert (ob["y"] == base["y"]).all()
        compare("\nfix: same ESPN id on both tours kept apart (before -> after)", p0, walk(ob), base, G(base))
    if "C" in which:
        for c in (0.1, 10.0):
            compare(f"\nregularisation C={c} (live 1.0)", walk(base, C=c), p0, base, G(base))
    if "halflife" in which:
        compare("\nwomen: recent matches count more (1-year half-life)", walk(base, wta_half=365), p0, base, G(base))
    if "slam" in which:
        compare("\nrating gap counts differently at Grand Slams (elo x slam)", walk(base, extra=base["X"][:, 0] * base["slam"]), p0, base, G(base))
    if "oldwta" in which and os.path.isdir(OLD_WTA):
        ow = dataset(old_wta=True, tag="oldwta")
        nb = int((base["d"] < "2023-01-01").sum())
        print(f"\nold women's results: {len(ow['y']) - len(base['y'])} extra rows before 2023")

        def back(pp):  # rows from 2023 on are the same matches in the same order in both datasets
            out = np.full(len(base["y"]), np.nan)
            out[nb:] = pp[ow["d"] >= "2023-01-01"]
            return out
        assert (ow["d"] >= "2023-01-01").sum() == (base["d"] >= "2023-01-01").sum(), "row mismatch"
        assert (ow["y"][ow["d"] >= "2023-01-01"] == base["y"][base["d"] >= "2023-01-01"]).all()
        compare("\nwomen 2014-22 history: ratings warm-up only (train 2023-07+ as now)", back(walk(ow)), p0, base, G(base))
        compare("\nwomen 2014-22 history + train women 2015+ with 2-year half-life (= men's recipe)",
                back(walk(ow, wta_from="2015-01-01", wta_half=730)), p0, base, G(base))


if __name__ == "__main__":
    {"report": report, "ideas": ideas, "build": dataset}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
