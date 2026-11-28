"""Tennis win predictor: ESPN results + Open-Meteo weather -> features -> logistic model -> dashboard.html

Run:  python predictor.py            (fetch new data, retrain, rebuild dashboard)
      python predictor.py --selftest (asserts on the feature engine, no network)
"""
import json, math, os, sys, time, html, statistics, unicodedata
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from urllib.request import urlopen, Request
from urllib.parse import quote

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "cache")
START = date(2023, 1, 1)
AHEAD = 70  # days of schedule to look ahead (tournament list); matchups only exist once draws are out
TOURS = {"atp": "Men's Singles", "wta": "Women's Singles"}
ESPN = "https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/scoreboard?dates={d}"

# ---------------------------------------------------------------- tournaments
# ESPN gives no surface, so map by name keyword. First match wins. Anything unknown = outdoor hard.
SURFACES = [  # (keyword, surface, indoor, tour or None)
    ("porsche", "clay", True, None), ("stuttgart", "grass", False, "atp"), ("boss open", "grass", False, None),
    ("roland", "clay", False, None), ("french open", "clay", False, None), ("monte", "clay", False, None),
    ("madrid", "clay", False, None), ("internazionali", "clay", False, None), ("italian", "clay", False, None),
    ("rome", "clay", False, None), ("barcelona", "clay", False, None), ("hamburg", "clay", False, None),
    ("gstaad", "clay", False, None), ("kitzb", "clay", False, None), ("umag", "clay", False, None),
    ("croatia", "clay", False, None), ("bastad", "clay", False, None), ("nordea", "clay", False, None),
    ("estoril", "clay", False, None), ("munich", "clay", False, None), ("bmw open", "clay", False, None),
    ("geneva", "clay", False, None), ("lyon", "clay", False, None), ("houston", "clay", False, None),
    ("clay court", "clay", False, None), ("marrakech", "clay", False, None), ("hassan", "clay", False, None),
    ("argentina open", "clay", False, None), ("buenos aires", "clay", False, None), ("rio open", "clay", False, None),
    ("chile", "clay", False, None), ("cordoba", "clay", False, None), ("bucharest", "clay", False, None),
    ("tiriac", "clay", False, None), ("charleston", "clay", False, None), ("credit one", "clay", False, None),
    ("strasbourg", "clay", False, None), ("rabat", "clay", False, None), ("bogota", "clay", False, None),
    ("colsanitas", "clay", False, None), ("palermo", "clay", False, None), ("prague", "clay", False, None),
    ("budapest", "clay", False, None), ("iasi", "clay", False, None), ("lausanne", "clay", False, None),
    ("parma", "clay", False, None), ("mexican open", "hard", False, None),
    ("wimbledon", "grass", False, None), ("queen", "grass", False, None), ("hsbc", "grass", False, None),
    ("cinch", "grass", False, None), ("halle", "grass", False, None), ("terra wortmann", "grass", False, None),
    ("hertogenbosch", "grass", False, None), ("libema", "grass", False, None), ("mallorca", "grass", False, None),
    ("eastbourne", "grass", False, None), ("newport", "grass", False, None), ("hall of fame", "grass", False, None),
    ("birmingham", "grass", False, None), ("nottingham", "grass", False, None), ("rothesay", "grass", False, None),
    ("berlin", "grass", False, None), ("bad homburg", "grass", False, None),
    ("paris masters", "hard", True, None), ("rolex paris", "hard", True, None), ("atp finals", "hard", True, None),
    ("nitto", "hard", True, None), ("next gen", "hard", True, None), ("wta finals", "hard", True, None),
    ("vienna", "hard", True, None), ("erste", "hard", True, None), ("basel", "hard", True, None),
    ("swiss indoors", "hard", True, None), ("stockholm", "hard", True, None), ("antwerp", "hard", True, None),
    ("european open", "hard", True, None), ("moselle", "hard", True, None), ("metz", "hard", True, None),
    ("rotterdam", "hard", True, None), ("abn", "hard", True, None), ("open 13", "hard", True, None),
    ("marseille", "hard", True, None), ("montpellier", "hard", True, None), ("occitanie", "hard", True, None),
    ("dallas", "hard", True, None), ("sofia", "hard", True, None), ("ostrava", "hard", True, None),
    ("linz", "hard", True, None), ("transylvania", "hard", True, None), ("cluj", "hard", True, None),
    ("belgrade", "hard", True, None), ("davis cup", "hard", True, None), ("billie jean", "hard", True, None),
]


def tournament_info(name, tour):
    n = name.lower()
    for kw, surface, indoor, t in SURFACES:
        if kw in n and (t is None or t == tour):
            return surface, indoor
    return "hard", False


SLAMS = ("australian open", "roland", "french open", "wimbledon", "us open")

# ESPN venue country -> ESPN flag name, where they differ
COUNTRY_ALIAS = {"usa": "united states", "great britain": "united kingdom", "uk": "united kingdom",
                 "england": "united kingdom", "czechia": "czech republic", "turkiye": "turkey"}


def norm_country(s):
    s = (s or "").strip().lower()
    return COUNTRY_ALIAS.get(s, s)


# ---------------------------------------------------------------- http + cache
def get_json(url, cache_file=None, max_age_h=None):
    if cache_file and os.path.exists(cache_file):
        with open(cache_file, encoding="utf-8") as f:
            cached = json.load(f)
        # download time lives inside the file: git checkout resets mtimes
        if max_age_h is None or (time.time() - cached.get("_fetched", 0)) / 3600 < max_age_h:
            return cached
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "tennis-predictor/1.0"}), timeout=30) as r:
                data = json.load(r)
            break
        except Exception as e:  # network blips: retry, then give up on this one url
            if attempt == 2:
                print("  fetch failed:", url, e)
                return None
            time.sleep(2 * (attempt + 1))
    if cache_file:
        data["_fetched"] = time.time()
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f)
    return data


# ---------------------------------------------------------------- ESPN matches
def slim(data, tour):
    """ESPN days are up to 4 MB (doubles, links, logos). Keep only singles fields we use."""
    out = []
    for ev in (data or {}).get("events", []):
        groups = [{"grouping": {"displayName": g["grouping"]["displayName"]},
                   "competitions": [{k: c.get(k) for k in ("id", "date", "status", "format", "round", "venue")} |
                                    {"competitors": [{k: x.get(k) for k in ("id", "winner", "linescores")} |
                                                     {"athlete": x.get("athlete") and {"displayName": x["athlete"].get("displayName"),
                                                                                        "flag": {"alt": (x["athlete"].get("flag") or {}).get("alt", "")}}}
                                                     for x in c.get("competitors", [])]}
                                    for c in g.get("competitions", [])]}
                  for g in ev.get("groupings", []) if g["grouping"]["displayName"] == TOURS[tour]]
        out.append({"id": ev["id"], "name": ev["name"], "major": ev.get("major"), "date": ev.get("date"), "endDate": ev.get("endDate"), "venue": ev.get("venue"), "groupings": groups})
    return {"events": out}


def fetch_events(today):
    """One ESPN scoreboard call returns every match of every event running that day (whole draw).
    Every event lasts 6+ days, so stepping 6 days catches each one; keep the newest copy."""
    events = {}
    for tour in TOURS:
        days = []
        d = START
        while d <= today + timedelta(days=AHEAD):
            days.append(d)
            d += timedelta(days=6)
        days += [today + timedelta(days=i) for i in range(-6, 4)]  # always refresh the current week

        def one(d):
            key = d.strftime("%Y%m%d")
            path = os.path.join(CACHE, "espn", tour, key + ".json")
            # past days are final -> cache forever; recent/future days refresh every 3 h
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    cached = json.load(f)
                if d < today - timedelta(days=30) or time.time() - cached.get("_fetched", 0) < 3 * 3600:
                    return d, cached
            data = get_json(ESPN.format(tour=tour, d=key))
            if data is None:
                return d, None
            data = slim(data, tour)
            data["_fetched"] = time.time()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            print(f"  {tour} {key}: {len(data['events'])} events", flush=True)
            return d, data

        with ThreadPoolExecutor(4) as ex:
            for d, data in sorted(ex.map(one, days), key=lambda x: x[0]):
                for ev in (data or {}).get("events", []):
                    events[(tour, ev["id"])] = (tour, ev)  # later day overwrites -> newest
    return list(events.values())


def parse_matches(events):
    done, upcoming = [], []
    now = (datetime.now(timezone.utc) - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M")  # ESPN leaves stale "pre" stubs
    for tour, ev in events:
        surface, indoor = tournament_info(ev["name"], tour)
        venue = (ev.get("venue") or {}).get("displayName", "")
        city, _, country = venue.partition(",")
        is_slam = bool(ev.get("major")) or any(s in ev["name"].lower() for s in SLAMS)
        for g in ev.get("groupings", []):
            if g["grouping"]["displayName"] != TOURS[tour]:
                continue
            for c in g["competitions"]:
                comps = c.get("competitors", [])
                if len(comps) != 2 or not all(x.get("athlete") for x in comps):
                    continue
                status = c["status"]["type"]["name"]
                p = [{"id": x["id"], "name": x["athlete"]["displayName"],
                      "country": (x["athlete"].get("flag") or {}).get("alt", ""),
                      "sets": [s.get("value", 0) for s in (x.get("linescores") or [])],
                      "tb": [s.get("tiebreak") for s in (x.get("linescores") or [])],
                      "winner": x.get("winner", False)} for x in comps]
                m = {"id": c["id"], "tour": tour, "date": c["date"], "event": ev["name"], "event_id": ev["id"],
                     "round": (c.get("round") or {}).get("displayName", ""), "surface": surface, "indoor": indoor,
                     "slam": is_slam, "best_of": (c.get("format") or {}).get("regulation", {}).get("periods", 3),
                     "city": city.strip(), "country": country.strip(), "court": (c.get("venue") or {}).get("court", ""),
                     "p": p}
                if status == "STATUS_FINAL" and (p[0]["winner"] or p[1]["winner"]):
                    done.append(m)
                elif (c["status"]["type"]["state"] == "pre" and m["date"] >= now
                      and "TBD" not in (p[0]["name"], p[1]["name"])):
                    upcoming.append(m)
    done.sort(key=lambda m: m["date"])
    upcoming.sort(key=lambda m: m["date"])
    return done, upcoming


# ---------------------------------------------------------------- player bios (age)
BIO_URL = "https://sports.core.api.espn.com/v2/sports/tennis/leagues/{t}/athletes/{i}"


def fetch_bios(matches):
    """{(tour, id): {"dob": ...}}. Cached forever; only new players hit ESPN."""
    ids = {(m["tour"], x["id"]) for m in matches for x in m["p"]}

    def one(ti):
        t, i = ti
        path = os.path.join(CACHE, "athletes", t, i + ".json")
        if not os.path.exists(path):
            d = get_json(BIO_URL.format(t=t, i=i))
            if not d:
                return ti, {}
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"dob": d.get("dateOfBirth"), "height": d.get("height"),
                           "hand": (d.get("hand") or {}).get("type")}, f)
        with open(path, encoding="utf-8") as f:
            return ti, json.load(f)

    with ThreadPoolExecutor(6) as ex:
        return dict(ex.map(one, sorted(ids)))


# ---------------------------------------------------------------- bookmaker odds (The Odds API, free plan)
# Free plan = 500 credits/month. /sports is free; each /odds call = 1 credit (1 region x 1 market).
# 4 runs/day x up to 3 open tennis tournaments = <=12/day. Stops itself when credits run low.
ODDS_API = "https://api.the-odds-api.com/v4"
ODDS_LOG = os.path.join(ROOT, "odds_log.jsonl")  # every snapshot, kept to train a model+market blend later
MAX_ODDS_CALLS, MIN_CREDITS = 3, 40


def name_key(n):
    n = unicodedata.normalize("NFKD", n or "").encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in n if ch.isalpha() or ch == " ").split()


def same_player(a, b):
    """Odds API and ESPN spell names a bit differently: match on surname + first initial."""
    ka, kb = name_key(a), name_key(b)
    return bool(ka and kb) and ka[-1] == kb[-1] and ka[0][0] == kb[0][0]


def fetch_odds():
    """-> (list of {home, away, start, p_home, books, sport}, status dict). No key -> nothing, site still works."""
    key = os.environ.get("ODDS_API_KEY", "").strip()
    if not key:
        return [], {"connected": False, "note": "no key"}

    def call(path):
        with urlopen(Request(f"{ODDS_API}{path}{'&' if '?' in path else '?'}apiKey={quote(key)}",
                             headers={"User-Agent": "tennis-predictor/1.0"}), timeout=30) as r:
            return json.load(r), r.headers.get("x-requests-remaining")

    try:
        sports, left = call("/sports")
    except Exception as e:  # never print the url: it carries the key
        return [], {"connected": False, "note": f"odds feed error ({type(e).__name__})"}
    open_ = [x["key"] for x in sports if x["key"].startswith("tennis_") and x.get("active")]
    out, used = [], 0
    for sk in open_[:MAX_ODDS_CALLS]:
        if left is not None and left.isdigit() and int(left) < MIN_CREDITS:
            break
        try:
            events, left = call(f"/sports/{sk}/odds?regions=eu&markets=h2h&oddsFormat=decimal")
            used += 1
        except Exception as e:
            print("  odds failed for", sk, type(e).__name__)
            continue
        for ev in events:
            probs = []
            for bk in ev.get("bookmakers", []):
                for mk in bk.get("markets", []):
                    prices = {o["name"]: o["price"] for o in mk.get("outcomes", []) if o.get("price")}
                    if mk.get("key") == "h2h" and len(prices) == 2 and ev["home_team"] in prices:
                        inv = {k: 1 / v for k, v in prices.items()}
                        probs.append(inv[ev["home_team"]] / sum(inv.values()))  # strip the bookmaker margin
            if probs:
                out.append({"sport": sk, "home": ev["home_team"], "away": ev["away_team"], "start": ev["commence_time"],
                            "p_home": round(statistics.median(probs), 4), "books": len(probs)})
    status = {"connected": True, "open_tournaments": len(open_), "matches_priced": len(out), "calls": used,
              "credits_left": int(left) if left and left.isdigit() else None}
    return out, status


def attach_odds(preds, odds):
    for p in preds:
        for o in odds:
            if abs((datetime.fromisoformat(o["start"].replace("Z", "+00:00")) - datetime.fromisoformat(p["date"].replace("Z", "+00:00"))).total_seconds()) > 36 * 3600:
                continue
            if same_player(o["home"], p["a"]["name"]) and same_player(o["away"], p["b"]["name"]):
                p["market_a"] = round(o["p_home"] * 100, 1)
            elif same_player(o["home"], p["b"]["name"]) and same_player(o["away"], p["a"]["name"]):
                p["market_a"] = round((1 - o["p_home"]) * 100, 1)
            else:
                continue
            p["books"] = o["books"]
            break


def log_odds(odds, preds):
    if not odds:
        return
    now = datetime.now(timezone.utc).isoformat(timespec="minutes")
    with open(ODDS_LOG, "a", encoding="utf-8") as f:
        for o in odds:
            mh = None  # model's chance for the odds' "home" player, when the match is in our list
            for p in preds:
                if same_player(o["home"], p["a"]["name"]) and same_player(o["away"], p["b"]["name"]):
                    mh = p["prob_a"]
                elif same_player(o["home"], p["b"]["name"]) and same_player(o["away"], p["a"]["name"]):
                    mh = round(100 - p["prob_a"], 1)
            f.write(json.dumps({"at": now, **o, "model_home": mh}) + "\n")


# ---------------------------------------------------------------- weather
def geocode(city):
    if not city:
        return None
    r = get_json("https://geocoding-api.open-meteo.com/v1/search?count=1&name=" + quote(city),
                 os.path.join(CACHE, "geo", "".join(ch for ch in city if ch.isalnum()) + ".json"))
    res = (r or {}).get("results") or []
    return (res[0]["latitude"], res[0]["longitude"]) if res else None


def weather_table(cities, today):
    """{(city, 'YYYY-MM-DD'): (max temp C, max wind km/h, rain mm)} for history + 16-day forecast."""
    table = {}
    daily = "temperature_2m_max,wind_speed_10m_max,precipitation_sum"
    for city in sorted(cities):
        ll = geocode(city)
        if not ll:
            continue
        safe = "".join(ch for ch in city if ch.isalnum())
        if not os.path.exists(os.path.join(CACHE, "wx", safe + "_hist.json")):
            time.sleep(1.5)  # Open-Meteo free tier rate-limits bursts
        end = (today - timedelta(days=7)).isoformat()
        arch = get_json(f"https://archive-api.open-meteo.com/v1/archive?latitude={ll[0]}&longitude={ll[1]}"
                        f"&start_date={START}&end_date={end}&daily={daily}&timezone=auto",
                        os.path.join(CACHE, "wx", safe + "_hist.json"), 24 * 60)  # forecast's past_days=92 covers the gap
        fc = get_json(f"https://api.open-meteo.com/v1/forecast?latitude={ll[0]}&longitude={ll[1]}"
                      f"&daily={daily}&timezone=auto&past_days=92&forecast_days=16",
                      os.path.join(CACHE, "wx", safe + "_fc.json"), 3)
        for src in (arch, fc):
            dd = (src or {}).get("daily") or {}
            for i, day in enumerate(dd.get("time", [])):
                t, w, r = dd["temperature_2m_max"][i], dd["wind_speed_10m_max"][i], dd["precipitation_sum"][i]
                if t is not None:
                    table[(city, day)] = (t, w or 0, r or 0)
    return table


# ---------------------------------------------------------------- feature engine
def shrunk(num, n, k=8):
    """Average with k pseudo-matches of 0: small samples pull toward 'no effect'."""
    return num / (n + k)


class Player:
    def __init__(self):
        self.elo = 1500.0
        self.selo = defaultdict(lambda: 1500.0)  # per surface
        self.n = 0
        self.sn = defaultdict(int)
        self.recent = deque(maxlen=10)  # 1/0 results
        self.history = deque(maxlen=60)  # (datetime, sets played)
        self.elo_log = deque(maxlen=40)  # (datetime, elo)
        self.res = defaultdict(lambda: [0.0, 0])  # context -> [sum(actual-expected), n]
        self.tb = [0, 0]  # tiebreaks won, played
        self.decider = [0, 0]  # deciding sets won, played
        self.gs = deque(maxlen=20)  # (games share - 0.5, games share - Elo-expected share)


class Engine:
    """Walks matches in date order. features() only sees matches before this one (no peeking)."""
    FEATURES = ["elo", "surface_elo", "form_last10", "elo_trend_60d", "h2h", "h2h_surface",
                "best_of_5_skill", "best_of_3_skill", "deciding_set", "tiebreaks", "this_tournament",
                "grand_slams", "heat", "wind", "indoor", "home", "fatigue_7d", "rust", "experience",
                "games_share", "games_share_vs_expected", "elo_x_rust", "peak_elo", "age"]
    # tuned 28 Nov 2026 on a validation slice (experiment.py): test 65.4% -> 66.3%, log loss 0.6156 -> 0.6104
    K0, SHAPE, BLEND, MOV = 250, 0.5, 0.3, 4.0

    def __init__(self, bios=None):
        self.bios = bios or {}
        self.pl = defaultdict(Player)
        self.h2h = defaultdict(lambda: [0, 0])  # (a,b) -> [wins a, wins b] with a<b
        self.h2hs = defaultdict(lambda: [0, 0])

    @staticmethod
    def k(n):
        return Engine.K0 / (n + 5) ** Engine.SHAPE  # FiveThirtyEight-style: new players move fast

    def contexts(self, m, wx):
        t, w, _ = wx or (None, 0, 0)
        ctx = ["bo5" if m["best_of"] == 5 else "bo3", "ev:" + m["event"].lower()]
        if m["slam"]:
            ctx.append("slam")
        if m["indoor"]:
            ctx.append("indoor")
        elif t is not None:
            if t >= 29:
                ctx.append("heat")
            if w >= 25:
                ctx.append("wind")
        return ctx

    def features(self, m, a, b, wx, when):
        A, B = self.pl[a], self.pl[b]
        s = m["surface"]
        key = tuple(sorted((a, b)))
        hh, hs = self.h2h[key], self.h2hs[(key, s)]
        sign = 1 if a == key[0] else -1
        ctx = self.contexts(m, wx)

        def r(P, c):
            v = P.res.get(c)
            return shrunk(v[0], v[1]) if v else 0.0

        def trend(P):
            old = [e for d, e in P.elo_log if (when - d).days >= 60]
            return (P.elo - old[-1]) / 100 if old else 0.0

        def fatigue(P):
            return sum(st for d, st in P.history if 0 <= (when - d).days <= 7)

        def rust(P):
            if not P.history:
                return 1.0
            return min((when - P.history[-1][0]).days, 60) / 60

        def rate(x):
            return shrunk(x[0] - x[1] / 2, x[1])

        nat = {x["id"]: norm_country(x["country"]) for x in m["p"]}
        here = norm_country(m["country"])
        home_a, home_b = int(bool(here) and nat[a] == here), int(bool(here) and nat[b] == here)
        bo5 = m["best_of"] == 5

        def surf(P):  # thin surface record leans on overall Elo
            return P.elo + (P.selo[s] - P.elo) * min(1.0, P.sn[s] / 15)

        def gs(P, i):
            return 10 * shrunk(sum(x[i] for x in P.gs), len(P.gs))

        def peak(P):
            return max((e for _, e in P.elo_log), default=1500.0)

        def age(pid):  # 28 Nov round 2 (exp2.py): only new factor that helped both val + test log loss
            d = (self.bios.get((m.get("tour"), pid)) or {}).get("dob")
            return (when - datetime.fromisoformat(d.replace("Z", "+00:00"))).days / 365.25 if d else 26.0

        return [
            (A.elo - B.elo) / 100,
            (surf(A) - surf(B)) / 100,
            (sum(A.recent) - len(A.recent) / 2) / 10 - (sum(B.recent) - len(B.recent) / 2) / 10,
            trend(A) - trend(B),
            sign * shrunk(hh[0] - hh[1], hh[0] + hh[1], 3),
            sign * shrunk(hs[0] - hs[1], hs[0] + hs[1], 3),
            (r(A, "bo5") - r(B, "bo5")) if bo5 else 0.0,
            (r(A, "bo3") - r(B, "bo3")) if not bo5 else 0.0,
            rate(A.decider) - rate(B.decider),
            rate(A.tb) - rate(B.tb),
            r(A, ctx[1]) - r(B, ctx[1]),
            (r(A, "slam") - r(B, "slam")) if m["slam"] else 0.0,
            (r(A, "heat") - r(B, "heat")) if "heat" in ctx else 0.0,
            (r(A, "wind") - r(B, "wind")) if "wind" in ctx else 0.0,
            (r(A, "indoor") - r(B, "indoor")) if m["indoor"] else 0.0,
            home_a - home_b,
            (fatigue(A) - fatigue(B)) / 10,
            rust(A) - rust(B),
            math.log1p(A.n) - math.log1p(B.n),
            gs(A, 0) - gs(B, 0),
            gs(A, 1) - gs(B, 1),
            (A.elo - B.elo) / 100 * max(rust(A), rust(B)),
            (peak(A) - peak(B)) / 100,
            (age(a) - age(b)) / 5,
        ]

    def update(self, m, wx, when):
        w = m["p"][0] if m["p"][0]["winner"] else m["p"][1]
        l = m["p"][1] if w is m["p"][0] else m["p"][0]
        W, L = self.pl[w["id"]], self.pl[l["id"]]
        s = m["surface"]
        exp = 1 / (1 + 10 ** ((L.elo - W.elo) / 400))
        sexp = 1 / (1 + 10 ** ((L.selo[s] - W.selo[s]) / 400))
        blend = Engine.BLEND * exp + (1 - Engine.BLEND) * sexp  # expected win prob used for residual skills
        gw, gl = sum(w["sets"]), sum(l["sets"])
        setsw = sum(x > y for x, y in zip(w["sets"], l["sets"]))
        mult = 1.0  # margin of victory: a 6-1 6-1 win moves ratings more than 7-6 7-6; retirements stay 1
        if gw + gl and setsw >= math.ceil(m["best_of"] / 2):
            mult = min(1.6, max(0.6, 1 + Engine.MOV * (gw / (gw + gl) - 0.57)))
        kw, kl = self.k(W.n) * mult, self.k(L.n) * mult
        W.elo += kw * (1 - exp); L.elo -= kl * (1 - exp)
        ksw, ksl = self.k(W.sn[s]) * mult, self.k(L.sn[s]) * mult
        W.selo[s] += ksw * (1 - sexp); L.selo[s] -= ksl * (1 - sexp)
        for c in self.contexts(m, wx):
            W.res[c][0] += 1 - blend; W.res[c][1] += 1
            L.res[c][0] -= 1 - blend; L.res[c][1] += 1
        nsets = len(w["sets"])
        for i in range(nsets):
            if w["tb"][i] is not None or (i < len(l["tb"]) and l["tb"][i] is not None):
                won = w["sets"][i] > l["sets"][i]
                W.tb[0] += won; W.tb[1] += 1; L.tb[0] += not won; L.tb[1] += 1
        if nsets == m["best_of"]:  # went the distance
            W.decider[0] += 1; W.decider[1] += 1; L.decider[1] += 1
        for P, res in ((W, 1), (L, 0)):
            P.n += 1; P.sn[s] += 1; P.recent.append(res)
            P.history.append((when, nsets)); P.elo_log.append((when, P.elo))
        key = tuple(sorted((w["id"], l["id"])))
        i = 0 if w["id"] == key[0] else 1
        self.h2h[key][i] += 1; self.h2hs[(key, s)][i] += 1
        if gw + gl:
            sh, es = gw / (gw + gl), 0.5 + 0.35 * (exp - 0.5)  # win prob .9 -> ~.64 games share
            W.gs.append((sh - 0.5, sh - es)); L.gs.append((0.5 - sh, es - sh))


def when_of(m):
    return datetime.fromisoformat(m["date"].replace("Z", "+00:00"))


def wx_of(m, wx_table):
    return None if m["indoor"] else wx_table.get((m["city"], m["date"][:10]))


# ---------------------------------------------------------------- explain + label
LABELS = {"elo": "Overall strength (Elo)", "surface_elo": "Strength on this surface", "form_last10": "Form, last 10 matches",
          "elo_trend_60d": "Rising / falling, last 60 days", "h2h": "Head to head", "h2h_surface": "Head to head on this surface",
          "best_of_5_skill": "Record in best-of-5", "best_of_3_skill": "Record in best-of-3", "deciding_set": "Deciding-set record",
          "tiebreaks": "Tiebreak record", "this_tournament": "Past results at this tournament", "grand_slams": "Grand Slam record",
          "heat": "Plays well in heat", "wind": "Plays well in wind", "indoor": "Indoor record", "home": "Home crowd",
          "fatigue_7d": "Sets played last 7 days (tiredness)", "rust": "Days since last match (rust)", "experience": "Tour experience",
          "games_share": "Share of games won, last 20", "games_share_vs_expected": "Games won vs expected, last 20",
          "elo_x_rust": "Rating gap after a layoff", "peak_elo": "Peak rating, recent", "age": "Age (younger = still improving)"}


def confidence(p, n_a, n_b):
    q = max(p, 1 - p)
    if min(n_a, n_b) < 10:
        return "Low data"
    return "Strong" if q >= 0.75 else "Lean" if q >= 0.6 else "Toss-up"


# ---------------------------------------------------------------- main
def build(today):
    print("1/5 fetching ESPN results + schedule ...")
    events = fetch_events(today)
    done, upcoming = parse_matches(events)
    print(f"    {len(done)} finished singles matches, {len(upcoming)} upcoming")
    print("2/5 weather ...")
    cities = {m["city"] for m in done + upcoming if m["city"] and not m["indoor"]}
    wx = weather_table(cities, today)
    print(f"    {len(cities)} cities, {len(wx)} city-days")
    bios = fetch_bios(done + upcoming)
    print(f"    {sum(1 for v in bios.values() if v.get('dob'))}/{len(bios)} players with birth date")

    print("3/5 features (walking every match in date order) ...")
    eng = Engine(bios)
    X, y, meta = [], [], []
    rng = np.random.default_rng(7)
    seen = {}  # (tour, id) -> (name, country, last match date)
    for m in done:
        when, w = when_of(m), wx_of(m, wx)
        a, b = m["p"][0]["id"], m["p"][1]["id"]
        if rng.random() < 0.5:
            a, b = b, a  # random side so the model can't learn "player 1 wins"
        X.append(eng.features(m, a, b, w, when))
        y.append(int(m["p"][0]["winner"] == (m["p"][0]["id"] == a)))
        meta.append((m["date"], eng.pl[a].n, eng.pl[b].n, m["tour"], m, a))
        for x in m["p"]:
            seen[(m["tour"], x["id"])] = (x["name"], x["country"], m["date"])
        eng.update(m, w, when)
    X, y = np.array(X), np.array(y)

    print("4/5 train + backtest ...")
    burn = [d >= "2024-01-01" for d, *_ in meta]  # first year only warms up the ratings
    cut = (today - timedelta(days=365)).isoformat()
    tr = np.array([b and d < cut for b, (d, *_) in zip(burn, meta)])
    te = np.array([d >= cut for d, *_ in meta])
    model = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])
    p = model.predict_proba(X[te])[:, 1]
    elo_only = 1 / (1 + 10 ** (-X[te][:, 0] / 4))
    yt = y[te]

    def acc(pp):
        return float(np.mean((pp > 0.5) == yt))

    def brier(pp):
        return float(np.mean((pp - yt) ** 2))

    buckets = []
    for lo in (0.5, 0.6, 0.7, 0.8, 0.9):
        conf = np.maximum(p, 1 - p)
        sel = (conf >= lo) & (conf < lo + 0.1)
        if sel.sum():
            buckets.append({"range": f"{int(lo*100)}-{int(lo*100)+10}%", "matches": int(sel.sum()),
                            "predicted": round(float(conf[sel].mean()) * 100, 1),
                            "actual": round(float(np.mean((p[sel] > 0.5) == yt[sel])) * 100, 1)})
    # last 100 finished matches, each predicted only from what was known before it was played
    last = []
    for i, pi in zip(np.flatnonzero(te)[-100:], p[-100:]):
        d, _, _, tour, m, a = meta[i]
        pa, pb = (m["p"][0], m["p"][1]) if m["p"][0]["id"] == a else (m["p"][1], m["p"][0])
        fav, pf = (pa, pi) if pi >= 0.5 else (pb, 1 - pi)
        last.append({"date": d, "tour": tour.upper(), "event": m["event"], "round": m["round"],
                     "pick": fav["name"], "other": (pb if fav is pa else pa)["name"], "prob": round(float(pf) * 100, 1),
                     "winner": (pa if pa["winner"] else pb)["name"], "correct": bool(fav["winner"])})
    last.reverse()
    conf_te = np.maximum(p, 1 - p)
    hi = conf_te >= 0.8
    high = {"threshold": 80, "matches": int(hi.sum()), "share": round(float(hi.mean()) * 100, 1),
            "accuracy": round(float(np.mean((p[hi] > 0.5) == yt[hi])) * 100, 1)}
    backtest = {"high": high, "last100": last, "last100_correct": sum(x["correct"] for x in last), "from": cut[:10], "to": today.isoformat(), "matches": int(te.sum()),
                "accuracy": round(acc(p) * 100, 1), "elo_only_accuracy": round(acc(elo_only) * 100, 1),
                "brier": round(brier(p), 4), "coin_flip_brier": 0.25, "buckets": buckets,
                "train_matches": int(tr.sum()), "monthly": [], "splits": []}
    # charts: accuracy per month and per tour / surface on the test year
    ti = np.flatnonzero(te)
    hit, ehit = (p > 0.5) == yt, (elo_only > 0.5) == yt
    groups = defaultdict(list)
    for j, i in enumerate(ti):
        d, _, _, tour, m, _ = meta[i]
        groups[("month", d[:7])].append(j)
        groups[("tour", tour.upper())].append(j)
        groups[("surface", m["surface"] + (" indoor" if m["indoor"] else ""))].append(j)
        groups[("level", "Grand Slam" if m["slam"] else "Other events")].append(j)
    for (kind, key), js in sorted(groups.items()):
        row = {"key": key, "n": len(js), "acc": round(float(hit[js].mean()) * 100, 1), "elo": round(float(ehit[js].mean()) * 100, 1)}
        if kind == "month":
            backtest["monthly"].append(row)
        elif len(js) >= 50:
            backtest["splits"].append({"kind": kind, **row})
    print(f"    backtest {backtest['matches']} matches: model {backtest['accuracy']}%, Elo alone {backtest['elo_only_accuracy']}%")

    # refit on everything for live predictions
    final = LogisticRegression(C=1.0, max_iter=2000).fit(X[np.array(burn)], y[np.array(burn)])
    coefs = dict(zip(Engine.FEATURES, final.coef_[0]))
    spread = dict(zip(Engine.FEATURES, X[np.array(burn)].std(0)))  # factors sit on different scales

    print("5/5 predicting upcoming ...")
    preds = []
    for m in upcoming:
        when, w = when_of(m), wx_of(m, wx)
        a, b = m["p"][0]["id"], m["p"][1]["id"]
        f = eng.features(m, a, b, w, when)
        pa = float(final.predict_proba([f])[0, 1])
        contrib = sorted(((LABELS[k], coefs[k] * v) for k, v in zip(Engine.FEATURES, f) if abs(coefs[k] * v) > 0.02),
                         key=lambda x: -abs(x[1]))
        A, B = eng.pl[a], eng.pl[b]
        preds.append({
            "date": m["date"], "tour": m["tour"].upper(), "event": m["event"], "round": m["round"], "slam": m["slam"],
            "surface": m["surface"] + (" (indoor)" if m["indoor"] else ""), "best_of": m["best_of"],
            "city": m["city"], "court": m["court"],
            "weather": None if not w else {"temp": w[0], "wind": w[1], "rain": w[2]},
            "a": {"name": m["p"][0]["name"], "country": m["p"][0]["country"], "elo": round(A.elo), "selo": round(A.selo[m["surface"]]),
                  "matches": A.n, "form": "".join("W" if x else "L" for x in list(A.recent)[-5:]), "hist": elo_hist(A)},
            "b": {"name": m["p"][1]["name"], "country": m["p"][1]["country"], "elo": round(B.elo), "selo": round(B.selo[m["surface"]]),
                  "matches": B.n, "form": "".join("W" if x else "L" for x in list(B.recent)[-5:]), "hist": elo_hist(B)},
            "h2h": eng.h2h[tuple(sorted((a, b)))][::1 if a < b else -1],  # [wins a, wins b]
            "prob_a": round(pa * 100, 1), "confidence": confidence(pa, A.n, B.n),
            "why": [{"factor": k, "favours": "a" if v > 0 else "b", "weight": round(abs(v), 2)} for k, v in contrib[:6]],
        })

    odds, odds_status = fetch_odds()
    attach_odds(preds, odds)
    log_odds(odds, preds)
    odds_status["matched"] = sum(1 for p in preds if "market_a" in p)
    print("    odds:", odds_status)
    coming = upcoming_events(events, eng, seen, preds, today, bios)
    rankings = player_rankings(eng, seen, bios, today)
    # weight x typical spread of the factor = how much it actually moves a prediction (comparable across factors)
    weights = sorted(({"factor": LABELS[k], "weight": round(float(v * spread[k]), 3)} for k, v in coefs.items()), key=lambda x: -abs(x["weight"]))
    return {"updated": datetime.now(timezone.utc).isoformat(timespec="minutes"), "today": today.isoformat(),
            "backtest": backtest, "weights": weights, "matches": preds, "events": coming, "rankings": rankings, "odds": odds_status, "history_matches": len(done)}


def elo_hist(P):
    return [[d.strftime("%Y-%m-%d"), round(e)] for d, e in list(P.elo_log)[-30:]]


def player_rankings(eng, seen, bios, today, top=60):
    """Top players per tour by Elo, active in the last 180 days."""
    active = (today - timedelta(days=180)).isoformat()
    out = {}
    for tour in TOURS:
        rows = []
        for (t, pid), (name, country, last) in seen.items():
            P = eng.pl[pid]
            if t != tour or last < active or P.n < 15:
                continue
            old = [e for d, e in P.elo_log if (today - d.date()).days >= 60]
            dob = (bios.get((t, pid)) or {}).get("dob")
            rows.append({"name": name, "country": country, "elo": round(P.elo), "matches": P.n,
                         "hard": round(P.selo["hard"]), "clay": round(P.selo["clay"]), "grass": round(P.selo["grass"]),
                         "trend": round(P.elo - old[-1]) if old else 0,
                         "age": round((today - date.fromisoformat(dob[:10])).days / 365.25, 1) if dob else None,
                         "form": "".join("W" if x else "L" for x in P.recent), "last": last[:10], "hist": elo_hist(P)})
        out[tour.upper()] = sorted(rows, key=lambda r: -r["elo"])[:top]
    return out


def upcoming_events(events, eng, seen, preds, today, bios):
    """Tournaments running now or starting in the next AHEAD days, with today's top 5 on that surface."""
    now, cut = today.isoformat(), (today + timedelta(days=AHEAD)).isoformat()
    active = (today - timedelta(days=180)).isoformat()
    out = []
    for tour, ev in events:
        start, end = (ev.get("date") or "")[:10], (ev.get("endDate") or "")[:10]
        if not start or end < now or start > cut:
            continue
        surface, indoor = tournament_info(ev["name"], tour)
        slam = bool(ev.get("major")) or any(x in ev["name"].lower() for x in SLAMS)

        def rating(pid):
            P = eng.pl[pid]
            return P.elo + (P.selo[surface] - P.elo) * min(1.0, P.sn[surface] / 15)

        def eligible(t, pid):  # Next Gen Finals = 20 and under that season
            if "next gen" not in ev["name"].lower():
                return True
            dob = (bios.get((t, pid)) or {}).get("dob") or ""
            return dob[:4].isdigit() and int(start[:4]) - int(dob[:4]) <= 20

        pool = [(rating(pid), pid, v) for (t, pid), v in seen.items()
                if t == tour and v[2] >= active and eng.pl[pid].n >= 15 and eligible(t, pid)]
        top = sorted(pool, key=lambda x: -x[0])[:5]
        out.append({"tour": tour.upper(), "name": ev["name"], "start": start, "end": end, "slam": slam,
                    "surface": surface + (" (indoor)" if indoor else ""),
                    "venue": (ev.get("venue") or {}).get("displayName", ""),
                    "predicted": sum(1 for p in preds if p["event"] == ev["name"]),
                    "favourites": [{"name": v[0], "country": v[1], "rating": round(r),
                                    "form": "".join("W" if x else "L" for x in list(eng.pl[pid].recent)[-5:])} for r, pid, v in top]})
    out.sort(key=lambda e: (e["start"], not e["slam"], e["tour"]))
    return out


def write_dashboard(data):
    with open(os.path.join(ROOT, "dashboard_template.html"), encoding="utf-8") as f:
        tpl = f.read()
    blob = json.dumps(data).replace("</", "<\\/")  # can't break out of the <script> tag
    out = os.path.join(ROOT, "site", "index.html")  # only site/ is published (Cloudflare Pages / Vercel)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(tpl.replace("/*__DATA__*/null", blob))
    with open(os.path.join(ROOT, "data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    print("wrote", out)


def selftest():
    eng = Engine()
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)

    def mk(i, w, l, bo=3, sets=((6, 4), (6, 4))):
        return {"id": str(i), "date": "", "event": "Test Open", "surface": "hard", "indoor": False, "slam": bo == 5,
                "best_of": bo, "country": "", "p": [
                    {"id": w, "country": "", "sets": [s[0] for s in sets], "tb": [None] * len(sets), "winner": True},
                    {"id": l, "country": "", "sets": [s[1] for s in sets], "tb": [None] * len(sets), "winner": False}]}

    for i in range(20):
        m = mk(i, "A", "B")
        f = eng.features(m, "A", "B", None, t0 + timedelta(days=i))
        eng.update(m, None, t0 + timedelta(days=i))
    assert f[0] > 0 and f[4] > 0, "A beat B 19 times before: Elo and H2H must favour A"
    fb = eng.features(mk(99, "A", "B"), "B", "A", None, t0 + timedelta(days=30))
    fa = eng.features(mk(99, "A", "B"), "A", "B", None, t0 + timedelta(days=30))
    assert all(abs(x + y) < 1e-9 for x, y in zip(fa, fb)), "swapping players must flip every feature"
    assert eng.pl["A"].elo + eng.pl["B"].elo < 3001 and eng.pl["A"].elo > 1700
    assert tournament_info("Wimbledon", "atp") == ("grass", False)
    assert tournament_info("Porsche Tennis Grand Prix", "wta") == ("clay", True)
    assert tournament_info("Boss Open Stuttgart", "atp")[0] == "grass"
    assert tournament_info("Rolex Paris Masters", "atp") == ("hard", True)
    assert same_player("Joao Fonseca", "João Fonseca") and same_player("A. Zverev", "Alexander Zverev")
    assert not same_player("Alexander Zverev", "Mischa Zverev")
    pr = [{"date": "2027-01-20T09:00Z", "a": {"name": "Jannik Sinner"}, "b": {"name": "Carlos Alcaraz"}}]
    attach_odds(pr, [{"home": "Carlos Alcaraz", "away": "Jannik Sinner", "start": "2027-01-20T08:00:00Z", "p_home": 0.4, "books": 9}])
    assert pr[0]["market_a"] == 60.0 and pr[0]["books"] == 9, pr
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        write_dashboard(build(date.today()))
