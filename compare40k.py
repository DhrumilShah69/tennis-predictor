"""Old setup vs 40k men's setup, same matches, same fixed sides (28 Nov). Run: python compare40k.py"""
import json, shutil
from datetime import date
import numpy as np
import predictor as P

shutil.copy(P.MODEL, P.MODEL + ".bak")
real_get = P.get_json
P.get_json = lambda url, cache_file=None, max_age_h=None: (json.load(open(cache_file, encoding="utf-8")) if cache_file and __import__("os").path.exists(cache_file) else None)
P.fetch_odds = lambda: ([], {"connected": False})
P.update_ledger = lambda preds, done, tag, path=None: ({}, 0)
res = {}
OLD = P.OLD_ATP
for name, old_dir, split, wo in (("old: 2023+, one model", "nowhere", False, False), ("new: men 2014+, men's model", OLD, True, False),
                                 ("new + women-only women's model", OLD, True, True), ("old + women-only women's model", "nowhere", False, True)):
    P.OLD_ATP, P.SPLIT_MEN, P.WOMEN_ONLY = old_dir, split, wo
    d = P.build(date(2026, 11, 28))
    res[name] = d["backtest"]
shutil.move(P.MODEL + ".bak", P.MODEL)
for name, b in res.items():
    sp = {s["key"]: s for s in b["splits"]}
    print(f"{name:32s} acc {b['accuracy']}% ll {b['logloss']} brier {b['brier']} 80%+ {b['high']['accuracy']}% | "
          f"MEN acc {sp['ATP']['acc']}% ll {sp['ATP']['ll']} | WOMEN acc {sp['WTA']['acc']}% ll {sp['WTA']['ll']}")
