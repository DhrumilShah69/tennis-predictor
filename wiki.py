"""F13 attention (research protocol): Wikipedia daily page views per player (Wikimedia API, data CC0).
1. match each player to an English Wikipedia article whose short description mentions tennis
2. download daily views 2023-01-01 -> yesterday, cached in cache/wiki/
Polite by design: ~1 request/second to Wikipedia, waits when told to (HTTP 429), saves progress as it goes,
and a failed request never counts as "no article".
Run: python -u wiki.py            (match names + views)
     python -u wiki.py viewsonly   (views only, after a rate-limit block)
"""
import json, os, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import experiment as E
import predictor as P

_sleep = time.sleep  # experiment.load_all() swaps time.sleep for a no-op; keep the real one
UA = {"User-Agent": "tennis-predictor/1.0 (personal research)"}
DIR = os.path.join(P.CACHE, "wiki")
TITLES = os.path.join(DIR, "titles.json")
FAILED = object()
_lock, _last = threading.Lock(), [0.0]


def get(url, gap=1.0):
    """JSON, None for 404, FAILED after repeated errors. At most one request per `gap` seconds overall."""
    for i in range(6):
        with _lock:
            wait = _last[0] + gap - time.time()
            if wait > 0:
                _sleep(wait)
            _last[0] = time.time()
        try:
            with urlopen(Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except HTTPError as e:
            if e.code == 404:
                return None
            _sleep(int(e.headers.get("Retry-After") or 0) or 15 * (i + 1))
        except Exception:
            _sleep(5 * (i + 1))
    return FAILED


def describe(titles):
    """{asked title: (final title, description)} for existing pages, or FAILED."""
    d = get("https://en.wikipedia.org/w/api.php?action=query&format=json&redirects=1&prop=description&maxlag=5&titles="
            + quote("|".join(titles)))
    if d is FAILED or d is None:
        return FAILED
    q = d.get("query", {})
    redir = {r["from"]: r["to"] for r in q.get("normalized", []) + q.get("redirects", [])}
    desc = {p["title"]: p.get("description", "") for p in q.get("pages", {}).values() if "missing" not in p}
    out = {}
    for t in titles:
        t2 = redir.get(t, t); t2 = redir.get(t2, t2)
        if t2 in desc:
            out[t] = (t2, desc[t2])
    return out


def resolve(names, save):
    """Fills {name: title or None}; calls save() after each batch so a stop loses nothing."""
    out = {}
    names = sorted(names)
    for i in range(0, len(names), 25):
        chunk = names[i:i + 25]
        info = describe([t for n in chunk for t in (n, n + " (tennis)")])
        if info is FAILED:
            print("  batch failed, will retry next run:", chunk[0], flush=True)
            continue
        for n in chunk:
            out[n] = next((info[t][0] for t in (n + " (tennis)", n) if t in info and "tennis" in info[t][1].lower()), None)
        save(out)
        if i % 250 == 0:
            print(f"  matched {sum(1 for v in out.values() if v)}/{len(out)} so far", flush=True)
    for n in [n for n, t in out.items() if t is None]:  # accents etc: one search, still demand a tennis description
        d = get("https://en.wikipedia.org/w/api.php?action=query&format=json&list=search&srlimit=1&maxlag=5&srsearch="
                + quote(n + " tennis player"))
        if d is FAILED:
            out.pop(n)  # unknown, not "no article": retried next run
            continue
        res = (d or {}).get("query", {}).get("search", [])
        if res and P.same_player(n, res[0]["title"].split(" (")[0]):
            info = describe([res[0]["title"]])
            if info is not FAILED and any("tennis" in v[1].lower() for v in info.values()):
                out[n] = res[0]["title"]
    save(out)
    return out


def views_path(title):
    return os.path.join(DIR, "views", "".join(c if c.isalnum() else "_" for c in title) + ".json")


def views(title, end):
    path = views_path(title)
    if os.path.exists(path):
        old = json.load(open(path))
        if old.get("_end", "") >= end:
            return old
    d = get("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
            f"{quote(title.replace(' ', '_'), safe='')}/daily/20230101/{end.replace('-', '')}", gap=1.0)
    if d is FAILED:
        return {}
    v = {it["timestamp"][:8]: it["views"] for it in (d or {}).get("items", [])}
    v["_end"] = end
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(v, open(path, "w"))
    return v


if __name__ == "__main__":
    done, *_ = E.load_all()
    names = {x["name"] for m in done for x in m["p"]}
    os.makedirs(DIR, exist_ok=True)
    known = json.load(open(TITLES, encoding="utf-8")) if os.path.exists(TITLES) else {}
    todo = set() if "viewsonly" in __import__("sys").argv else names - set(known)  # viewsonly: skip name matching
    print(f"{len(names)} players, {len(todo)} to match", flush=True)

    def save(part):
        json.dump({**known, **part}, open(TITLES, "w", encoding="utf-8"), indent=0, ensure_ascii=False)

    known.update(resolve(todo, save))
    found = sorted({t for t in known.values() if t})
    print(f"matched {len(found)}/{len(names)} players to a tennis article", flush=True)
    end = (date.today() - timedelta(days=1)).isoformat()
    with ThreadPoolExecutor(2) as ex:
        n = sum(1 for v in ex.map(lambda t: views(t, end), found) if len(v) > 1)
    print("views downloaded for", n, "articles", flush=True)
