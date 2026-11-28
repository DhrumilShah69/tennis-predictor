"""Round 3 (28 Nov 2026): do recent matches deserve more weight when training? Same splits as exp2.py.
Run: python exp3.py
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

import experiment as E
import exp2
import predictor as P

done, whens, wxs, sides, y = E.load_all()
X = exp2.build_X(done, whens, wxs, sides, exp2.load_bios())[:, :len(P.Engine.FEATURES)]  # = shipped factors (incl. age)
d = np.array([m["date"][:10] for m in done])
day = np.array([w.timestamp() / 86400 for w in whens])
tr, va, te = (d >= "2024-01-01") & (d < "2025-06-01"), (d >= "2025-06-01") & (d < "2025-11-28"), d >= "2025-11-28"
trf = (d >= "2024-01-01") & (d < "2025-11-28")


def run(a, b, half):
    w = None if half is None else 0.5 ** ((day[a].max() - day[a]) / half)
    p = LogisticRegression(C=1.0, max_iter=4000).fit(X[a], y[a], sample_weight=w).predict_proba(X[b])[:, 1]
    yy = y[b]
    return round(np.mean((p > .5) == yy) * 100, 2), round(float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p))), 4)


for half in (None, 730, 365, 180, 90):
    print(f"half-life {str(half):>4} days   val {run(tr, va, half)}   TEST {run(trf, te, half)}", flush=True)
