"""Phase 1 data audit (research protocol, 28 Nov 2026). Read-only: prints a report, changes nothing.
Run: python audit.py
"""
import math, os
from collections import Counter, defaultdict
from datetime import date

import experiment as E
import exp2
import predictor as P

done, whens, wxs, sides, y = E.load_all()
bios = exp2.load_bios()
MASTERS = exp2.MASTERS


def tier(m):
    n = m["event"].lower()
    if m["slam"]:
        return "Grand Slam"
    if "125" in n or "challenger" in n:
        return "125 / Challenger"
    if any(k in n for k in MASTERS):
        return "1000 / Finals"
    return "250 / 500 / other"


def outcome(m):
    w = m["p"][0] if m["p"][0]["winner"] else m["p"][1]
    l = m["p"][1] if w is m["p"][0] else m["p"][0]
    if not sum(w["sets"]) and not sum(l["sets"]):
        return "walkover"
    need = math.ceil(m["best_of"] / 2)
    won = sum(a > b for a, b in zip(w["sets"], l["sets"]))
    return "completed" if won >= need else "retirement"


print("=== 1. Coverage by year and tour ===")
c = Counter((m["date"][:4], m["tour"]) for m in done)
for yr in sorted({k[0] for k in c}):
    print(f"  {yr}: ATP {c[(yr, 'atp')]:6d}  WTA {c[(yr, 'wta')]:6d}")
print("  last match in data:", done[-1]["date"][:16], "| total", len(done))

print("\n=== 2. Coverage by tier (all years) ===")
for (t, tr), n in sorted(Counter((m["tour"], tier(m)) for m in done).items()):
    print(f"  {t.upper()} {tr:20s} {n:6d}")
q = sum("qual" in m["round"].lower() for m in done)
print(f"  qualifying-round matches: {q} ({q / len(done):.0%})")

print("\n=== 3. Walkovers and retirements (protocol: exclude walkovers; exclude retirements from the target by default) ===")
oc = Counter(outcome(m) for m in done)
for k, v in oc.items():
    print(f"  {k:11s} {v:6d} ({v / len(done):.1%})")
print("  -> current code: walkovers AND retirements update Elo and are training rows")

print("\n=== 4. Duplicates and ID conflicts ===")
pairs = Counter((m["date"][:10], tuple(sorted(x["id"] for x in m["p"]))) for m in done)
print("  same two players, same day, more than once:", sum(v - 1 for v in pairs.values() if v > 1))
ids_per_name, names_per_id = defaultdict(set), defaultdict(set)
for m in done:
    for x in m["p"]:
        ids_per_name[(m["tour"], x["name"])].add(x["id"]); names_per_id[x["id"]].add((m["tour"], x["name"]))
multi_id = {k: v for k, v in ids_per_name.items() if len(v) > 1}
multi_name = {k: v for k, v in names_per_id.items() if len(v) > 1}
print("  same name, several IDs:", len(multi_id), list(multi_id)[:5])
print("  same ID, several names/tours:", len(multi_name), [sorted(v) for v in list(multi_name.values())[:3]])

print("\n=== 5. Surface mapping (ESPN has no surface field; mapped from tournament names) ===")
unmatched = Counter()
for m in done:
    n = m["event"].lower()
    if not any(kw in n and (t is None or t == m["tour"]) for kw, _, _, t in P.SURFACES):
        unmatched[m["event"]] += 1
tot = sum(unmatched.values())
print(f"  matches on events with NO keyword (defaulted to outdoor hard): {tot} ({tot / len(done):.0%}), {len(unmatched)} events")
for ev, n in unmatched.most_common(40):
    print(f"    {n:5d}  {ev}")

print("\n=== 6. Missing values ===")
pl = {(m["tour"], x["id"]) for m in done for x in m["p"]}
print(f"  players with birth date: {sum(1 for k in pl if (bios.get(k) or {}).get('dob'))}/{len(pl)}")
row_age = sum(all((bios.get((m['tour'], x['id'])) or {}).get('dob') for x in m['p']) for m in done)
print(f"  matches where both ages known: {row_age / len(done):.1%}")
outdoor = [(m, w) for m, w in zip(done, wxs) if not m["indoor"]]
print(f"  outdoor matches with weather: {sum(w is not None for _, w in outdoor) / len(outdoor):.1%}")
print(f"  matches with no city: {sum(not m['city'] for m in done)}")
print(f"  matches with no start time (midnight UTC stamp): {sum(m['date'][11:16] == '00:00' for m in done)}")
thin = sum(1 for m in done[-10000:] if min(1, 1) and False)

print("\n=== 7. Ordering within a day (protocol: later rounds must never leak backwards) ===")
ORDER = ["qual", "1st", "round 1", "2nd", "round 2", "3rd", "round 3", "4th", "round of 16", "quarter", "semi", "final"]
def rank(r):
    r = r.lower()
    return next((i for i, k in enumerate(ORDER) if k in r), -1)
bad = 0
by_ev = defaultdict(list)
for i, m in enumerate(done):
    by_ev[(m["tour"], m["event_id"])].append((i, m))
for ms in by_ev.values():
    for (i1, a), (i2, b) in zip(ms, ms[1:]):
        if rank(a["round"]) > rank(b["round"]) >= 0 and a["date"][:10] == b["date"][:10]:
            bad += 1
print(f"  same-day pairs where a later round is processed before an earlier one: {bad}")
