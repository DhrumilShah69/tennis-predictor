"""Tennis win predictor: ESPN results + Open-Meteo weather -> features -> logistic model -> dashboard.html

Run:  python predictor.py            (fetch new data, retrain, rebuild dashboard)
      python predictor.py --selftest (asserts on the feature engine, no network)
"""
import json, math, os, sys, time, html, statistics, unicodedata, zlib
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
OLD = os.path.join(ROOT, "cache_old", "espn")  # ESPN results 2014-2022 per tour, frozen (fetch_old.py)
# each tour's model trains on its own matches from 2015, a match 2 years older counts half
# (men since 28 Nov; women since 17 Dec, exp13.py: log loss +2.3e-3 [+0.4,+4.3] on Jul 2024-Dec 2026, accuracy flat)
TRAIN_FROM, HALF_LIFE = "2015-01-01", 730
AHEAD = 70  # days of schedule to look ahead (tournament list); matchups only exist once draws are out
TOURS = {"atp": "Men's Singles", "wta": "Women's Singles"}
ESPN = "https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/scoreboard?dates={d}"

# ---------------------------------------------------------------- tournaments
# ESPN gives no surface, so map by name keyword. First match wins. Anything unknown = outdoor hard.
SURFACES = [  # (keyword, surface, indoor, tour or None)
    ("six kings", "hard", True, "atp"),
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
    # 28 Nov audit: events whose ESPN name has no city keyword (surface known; doubtful ones left as hard)
    ("ilkley", "grass", False, None), ("veneto open", "grass", False, None),
    ("capfinances rouen", "clay", True, None), ("lalla meryem", "clay", False, None), ("valencia", "clay", False, None),
    ("saint malo", "clay", False, None), ("grand est open", "clay", False, None), ("generali open", "clay", False, None),
    ("solgirones", "clay", False, None), ("puglie", "clay", False, None), ("makarska", "clay", False, None),
    ("trophee clarins", "clay", False, None), ("jamor ladies", "clay", False, None), ("oeiras open", "clay", False, None),
    ("jamor indoor", "hard", True, None), ("megasaray", "clay", False, None), ("hungarian grand prix", "clay", False, None),
    ("auvergne-rhone-alpes (defunct)", "clay", False, None), ("srpska", "clay", False, None), ("firenze", "clay", False, None),
    ("istanbul open", "clay", False, None), ("grado", "clay", False, None), ("eugenio fontana", "clay", False, None),
    ("bolivia open", "clay", False, None), ("tucuman", "clay", False, None), ("lp open", "clay", False, None),
    ("atv bancomat", "clay", False, None), ("banorte", "clay", False, None),
]


def best_of(tour, event, slam, rnd):
    """ESPN says "5 sets" for most ATP events (28 Nov audit). Real best of 5: men's Slam main draw,
    Wimbledon's last qualifying round, Next Gen Finals (short sets)."""
    e, r = event.lower(), rnd.lower()
    if tour != "atp":
        return 3
    if slam and ("qual" not in r or ("wimbledon" in e and "final" in r)):
        return 5
    return 5 if "next gen" in e else 3


def tournament_info(name, tour):
    n = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()  # "Libéma" -> "libema"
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


def load_old():
    """Results 2014-2022, both tours (men 28 Nov round 8, women 17 Dec: ~24k + ~23k more matches = better ratings and models)."""
    out = {}
    for tour in TOURS:
        folder = os.path.join(OLD, tour)
        for fn in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            with open(os.path.join(folder, fn), encoding="utf-8") as f:
                for e in json.load(f).get("events", []):
                    out[(tour, e["id"])] = (tour, e)  # each event sits in several day files: keep the newest copy once
    return list(out.values())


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
                     # ESPN says "5 sets" for most ATP events (28 Nov audit): only men's Slam main draws are best of 5
                     "slam": is_slam, "best_of": best_of(tour, ev["name"], is_slam, (c.get("round") or {}).get("displayName", "")),
                     "city": city.strip(), "country": country.strip(), "court": (c.get("venue") or {}).get("court", ""),
                     "p": p}
                if status == "STATUS_FINAL" and (p[0]["winner"] or p[1]["winner"]):
                    done.append(m)
                elif (c["status"]["type"]["state"] == "pre" and m["date"] >= now
                      and "TBD" not in (p[0]["name"], p[1]["name"])):
                    upcoming.append(m)
    # ESPN lists some 2014-2022 matches twice under two ids, sometimes under two event ids (28 Nov leakage audit:
    # ~1,200 extra rows, 650 in 2022). Same two players within 36 hours = one match; keep the copy with a round name.
    kept = {}
    for m in sorted(done, key=lambda m: (not m["round"], m["date"])):
        ts = when_of(m).timestamp()
        seen = kept.setdefault((m["tour"],) + tuple(sorted(x["id"] for x in m["p"])), [])
        if all(abs(ts - t) > 36 * 3600 for t, _ in seen):
            seen.append((ts, m))
    done = sorted((m for v in kept.values() for _, m in v), key=lambda m: m["date"])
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
        self.results = deque(maxlen=100)
        self.recent = deque(maxlen=10)  # 1/0 results
        self.history = deque(maxlen=60)  # (datetime, sets played)
        self.elo_log = deque(maxlen=40)  # (datetime, elo)
        self.res = defaultdict(lambda: [0.0, 0])  # context -> [sum(actual-expected), n]
        self.tb = [0, 0]  # tiebreaks won, played
        self.decider = [0, 0]  # deciding sets won, played
        self.gs = deque(maxlen=20)  # (games share - 0.5, games share - Elo-expected share)


def pk(tour, pid):
    """Player key. ESPN numbers men and women separately, so the same id can be a man and a woman
    (17 Dec 2026: 2 such ids in the live data, 6 with old women's results). Without the tour they shared one rating."""
    return f"{tour}:{pid}"


class Engine:
    """Walks matches in date order. features() only sees matches before this one (no peeking)."""
    # 28 Nov Phase 2 (exp6/exp7): head-to-head, heat, wind and home crowd added nothing -> removed;
    # recent workload (games 1/3/14 days, back-to-back, rest) and qualifier / lucky loser -> added
    FEATURES = ["elo", "surface_elo", "form_last10", "elo_trend_60d",
                "best_of_5_skill", "best_of_3_skill", "deciding_set", "tiebreaks", "this_tournament",
                "grand_slams", "indoor", "fatigue_7d", "rust", "experience",
                "games_share", "games_share_vs_expected", "elo_x_rust", "peak_elo", "age",
                "games_1d", "games_3d", "games_14d", "back_to_back", "rest_days", "qualifier", "lucky_loser"]
    # tuned 28 Nov 2026 on a validation slice (experiment.py): test 65.4% -> 66.3%, log loss 0.6156 -> 0.6104
    K0, SHAPE, BLEND, MOV = 250, 0.5, 0.3, 4.0

    def __init__(self, bios=None):
        self.bios = bios or {}
        self.ranks, self.service = {}, {}
        self.identities = defaultdict(set)
        self.pl = defaultdict(Player)
        self.h2h = defaultdict(lambda: [0, 0])  # (a,b) -> [wins a, wins b] with a<b (shown on cards, not a factor)
        self.h2hs = defaultdict(lambda: [0, 0])
        self.load = defaultdict(lambda: deque(maxlen=40))  # player -> (when, games in that match)
        self.qual, self.lost_qual = set(), set()           # (event id, player) who played / lost qualifying there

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
        ra, rb = a, b  # ESPN's own ids (bios)
        a, b = pk(m.get("tour"), a), pk(m.get("tour"), b)
        A, B = self.pl[a], self.pl[b]
        s = m["surface"]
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

        bo5 = m["best_of"] == 5

        def games(pid, days):
            return sum(g for d, g in self.load[pid] if (when - d).total_seconds() <= days * 86400)

        def rest(pid):
            return min((when - self.load[pid][-1][0]).total_seconds() / 86400, 3) if self.load[pid] else 3

        def b2b(pid):
            return int(bool(self.load[pid]) and (when - self.load[pid][-1][0]).total_seconds() <= 30 * 3600)

        main, ev = "qual" not in m.get("round", "").lower(), m.get("event_id")

        def q(pid, pool):
            return int(main and (ev, pid) in pool)

        def surf(P):  # thin surface record leans on overall Elo
            return P.elo + (P.selo[s] - P.elo) * min(1.0, P.sn[s] / 15)

        def gs(P, i):
            return 10 * shrunk(sum(x[i] for x in P.gs), len(P.gs))

        def peak(P):
            return max((e for _, e in P.elo_log), default=1500.0)

        def age(pid):  # 28 Nov round 2 (exp2.py): only new factor that helped both val + test log loss
            d = (self.bios.get((m.get("tour"), pid)) or {}).get("dob")
            return (when - datetime.fromisoformat(d.replace("Z", "+00:00"))).days / 365.25 if d else 26.0

        def rank(pid):
            tour = m.get('tour')
            name = next((x.get('name','') for x in m['p'] if x['id'] == pid), '')
            key = tour, rank_key(name)
            if not key[1] or len(self.identities[key] | {pid}) > 1:
                return None
            return prior_rank(self.ranks.get(key, ()), when.date())

        ar, br = rank(ra), rank(rb)
        extra = [x-y for x,y in zip(new_signals(A, when), new_signals(B, when))]
        extra.append((A.elo-B.elo)/100 if m['slam'] else 0)
        def rates(pid):
            if m.get('tour') != 'atp':
                return None
            key = rank_key(next((x.get('name','') for x in m['p'] if x['id']==pid), ''))
            if len(self.identities['atp',key] | {pid})>1:
                return None
            return point_rates(self.service.get(key,()),when)
        u,v = rates(ra),rates(rb)
        extra.extend([10*(x-y) for x,y in zip(u,v)] if u and v else [0,0])
        extra.append(math.log(br/ar) if ar and br else 0)
        return [
            (A.elo - B.elo) / 100,
            (surf(A) - surf(B)) / 100,
            (sum(A.recent) - len(A.recent) / 2) / 10 - (sum(B.recent) - len(B.recent) / 2) / 10,
            trend(A) - trend(B),
            (r(A, "bo5") - r(B, "bo5")) if bo5 else 0.0,
            (r(A, "bo3") - r(B, "bo3")) if not bo5 else 0.0,
            rate(A.decider) - rate(B.decider),
            rate(A.tb) - rate(B.tb),
            r(A, ctx[1]) - r(B, ctx[1]),
            (r(A, "slam") - r(B, "slam")) if m["slam"] else 0.0,
            (r(A, "indoor") - r(B, "indoor")) if m["indoor"] else 0.0,
            (fatigue(A) - fatigue(B)) / 10,
            rust(A) - rust(B),
            math.log1p(A.n) - math.log1p(B.n),
            gs(A, 0) - gs(B, 0),
            gs(A, 1) - gs(B, 1),
            (A.elo - B.elo) / 100 * max(rust(A), rust(B)),
            (peak(A) - peak(B)) / 100,
            (age(ra) - age(rb)) / 5,
            (games(a, 1) - games(b, 1)) / 20, (games(a, 3) - games(b, 3)) / 40, (games(a, 14) - games(b, 14)) / 100,
            b2b(a) - b2b(b), rest(a) - rest(b),
            q(a, self.qual) - q(b, self.qual), q(a, self.lost_qual) - q(b, self.lost_qual),
        ] + extra

    def update(self, m, wx, when):
        w = m["p"][0] if m["p"][0]["winner"] else m["p"][1]
        l = m["p"][1] if w is m["p"][0] else m["p"][0]
        kw_, kl_ = pk(m.get("tour"), w["id"]), pk(m.get("tour"), l["id"])
        W, L = self.pl[kw_], self.pl[kl_]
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
            P.results.append((when, res, (1-exp) if res else (exp-1)))
            P.n += 1; P.sn[s] += 1; P.recent.append(res)
            P.history.append((when, nsets)); P.elo_log.append((when, P.elo))
        key = tuple(sorted((kw_, kl_)))
        i = 0 if kw_ == key[0] else 1
        self.h2h[key][i] += 1; self.h2hs[(key, s)][i] += 1
        if gw + gl:
            sh, es = gw / (gw + gl), 0.5 + 0.35 * (exp - 0.5)  # win prob .9 -> ~.64 games share
            W.gs.append((sh - 0.5, sh - es)); L.gs.append((0.5 - sh, es - sh))
        qround = "qual" in m.get("round", "").lower()
        for x in (kw_, kl_):
            self.load[x].append((when, gw + gl))
            if qround:
                self.qual.add((m.get("event_id"), x))
        if qround:
            self.lost_qual.add((m.get("event_id"), kl_))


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
          "elo_x_rust": "Rating gap after a layoff", "peak_elo": "Peak rating, recent", "age": "Age (younger = still improving)",
          "games_1d": "Games played yesterday", "games_3d": "Games played, last 3 days", "games_14d": "Games played, last 14 days",
          "back_to_back": "Played the day before", "rest_days": "Rest since last match",
          "qualifier": "Came through qualifying", "lucky_loser": "Lucky loser (lost in qualifying)"}


def confidence(p, n_a, n_b):
    q = max(p, 1 - p)
    if min(n_a, n_b) < 10:
        return "Low data"
    return "Strong" if q >= 0.75 else "Lean" if q >= 0.6 else "Toss-up"


# ---------------------------------------------------------------- main
# Verified draw and UTC starts from Netflix Tudum, Dec 29, 2026:
# https://www.netflix.com/tudum/articles/six-kings-slam-tennis-riyadh-season-2026
KINGS = "Six Kings Slam (exhibition)"
KINGS_DRAW = (
    ("2026-12-30T16:30Z", "Third place", "Carlos Alcaraz", "Alexander Zverev"),
    ("2026-12-30T18:00Z", "Final", "Novak Djokovic", "Lorenzo Musetti"),
)


def add_kings(events, upcoming, seen, now):
    if not date(2026, 12, 29) <= now.date() <= date(2026, 12, 30):
        return
    players = {}
    for (tour, pid), (name, country, last) in sorted(seen.items(), key=lambda item: item[1][2]):
        if tour == "atp":
            players[tuple(name_key(name))] = dict(id=pid, name=name, country=country)
    entrants = set()
    for start, rnd, a, b in KINGS_DRAW:
        if datetime.fromisoformat(start.replace("Z", "+00:00")) <= now:
            continue
        pair = [players.get(tuple(name_key(n))) for n in (a, b)]
        if not all(pair):
            print("Missing Six Kings player history:", a, b)
            continue
        entrants.update(x["id"] for x in pair)
        upcoming.append(dict(id="six-kings-2026-" + start[11:13], tour="atp", date=start,
                             event=KINGS, event_id="six-kings-2026", round=rnd, surface="hard",
                             indoor=True, slam=False, best_of=3, city="Riyadh", country="Saudi Arabia",
                             court="The Venue", p=pair))
    if entrants:
        events.append(("atp", dict(name=KINGS, date="2026-12-27", endDate="2026-12-30",
                                   entrants=entrants, venue={"displayName": "Riyadh, Saudi Arabia"})))
        upcoming.sort(key=lambda m: m["date"])


def tour_table(tour, today):
    """ESPN singles feed. Preserve the last validated snapshot if the feed is unavailable."""
    path = os.path.join(CACHE, 'athletes', tour + '_standings.json')
    old = load_json(path, {})
    if old.get('checked') == today.isoformat():
        return old
    url = 'https://site.api.espn.com/apis/site/v2/sports/tennis/' + tour + '/rankings'
    try:
        payload = get_json(url) or {}
        group = next(g for g in payload['rankings'] if g['name'].lower() == tour)
        rows = [dict(rank=int(r['current']),name=r['athlete']['displayName'],
                     id=str(r['athlete']['id']),points=int(r['points'])) for r in group['ranks']]
        stamp = (group.get('update') or '')[:10]
        if old.get('published','') > stamp or len(rows)<40 or rows[0]['rank']!=1 or len({x['id'] for x in rows})!=len(rows) or any(a['points'] < b['points'] or a['rank']>b['rank'] for a,b in zip(rows,rows[1:])):
            raise ValueError(f'Unverified {tour} table: {len(rows)} rows {rows[:2]}')
        obj = dict(checked=today.isoformat(), published=stamp, source=url, rows=rows)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_json(path, obj)
        print('Standings', tour, len(rows), rows[:2], flush=True)
        return obj
    except Exception as exc:
        print('Standings unavailable', tour, repr(exc), flush=True)
        return old


def rank_key(name):
    return ''.join(name_key(name))


def rank_history(today, standings):
    """TennisMyLife ATP pre-event ranks for noncommercial research. No raw CSV is republished.
    Accumulate dated snapshots for both tours using the date first observed, never backfill."""
    import csv, io
    history = defaultdict(set)
    service = defaultdict(list)
    for year in range(today.year-5, today.year+1):
        # The GitHub archive stops early in 2026. Prefer the maintained season files.
        urls = [f'https://raw.githubusercontent.com/Tennismylife/TML-Database/master/{year}.csv']
        if year >= 2026:
            urls.insert(0, f'https://stats.tennismylife.org/data/{year}.csv')
        try:
            data = ''
            for url in urls:
                try:
                    with urlopen(url, timeout=15) as res:
                        data = res.read(5000000).decode('utf-8-sig')
                    if 'winner_name' in data[:1000] and 'w_svpt' in data[:1000]:
                        break
                    data = ''
                except Exception as err:
                    print('Archive source unavailable', year, err, flush=True)
            if not data:
                continue
            dates = set()
            for row in csv.DictReader(io.StringIO(data)):
                day = (row.get('tourney_date') or '').replace('-', '')
                if len(day)!=8 or not day.isdigit():
                    continue
                try:
                    d = datetime.strptime(day,'%Y%m%d').date()
                except ValueError:
                    continue
                if d>today:
                    continue
                for side in ('winner','loser'):
                    player = rank_key(row.get(side+'_name'))
                    rank = row.get(side+'_rank') or ''
                    if player and rank.isdigit() and 0<int(rank)<3001:
                        history['atp',player].add((d.isoformat(),int(rank)))
                        dates.add(day)
                # The source dates events by start, not match end. Embargo the full
                # event plus a buffer so even finals cannot leak into earlier rounds.
                available = d + timedelta(days=21)
                if available > today:
                    continue
                try:
                    stat = []
                    for side in ('w','l'):
                        n = int(row[side+'_svpt'])
                        w = int(row[side+'_1stWon'])+int(row[side+'_2ndWon'])
                        if not 0 < w < n <= 500:
                            raise ValueError()
                        stat.append((w,n))
                except (KeyError,ValueError,TypeError):
                    continue
                for j,side in enumerate(('winner','loser')):
                    player = rank_key(row.get(side+'_name'))
                    won,total = stat[j]
                    opp,opp_total = stat[1-j]
                    if player:
                        service[player].append((available.toordinal(),won,total,opp_total-opp,opp_total))
            print('ATP rank dates',year,len(dates),max(dates,default='none'),flush=True)
        except Exception as exc:
            print('Rank history unavailable',year,exc,flush=True)
    path = os.path.join(CACHE,'athletes','observed_ranks.json')
    snapshots = load_json(path,{})
    for tour in TOURS:
        table = standings.get(tour.upper(),{})
        if table.get('rows') and table.get('checked') == today.isoformat():
            monday = (today - timedelta(days=today.weekday())).isoformat()
            snapshots.setdefault(tour+':'+monday, [today.isoformat(),{rank_key(p['name']):p['rank'] for p in table['rows']}])
    if snapshots:
        save_json(path,snapshots)
    for tag,(observed,values) in snapshots.items():
        for key,n in values.items():
            history[tag.split(':')[0],key].add((observed,n))
    return {k: sorted(v) for k,v in history.items()}, {k: sorted(v) for k,v in service.items()}


def point_rates(history, when):
    from bisect import bisect_left
    stop = when.date().toordinal()
    lo,hi = bisect_left(history,(stop-180,)), bisect_left(history,(stop,))
    sample = history[lo:hi]
    if not sample:
        return None
    _, won, total, returns, faced = map(sum,zip(*sample))
    return (won/total, returns/faced) if min(total,faced)>=200 else None


def prior_rank(records, day):
    from bisect import bisect_left
    i = bisect_left(records, (day.isoformat(),)) - 1
    if i < 0 or (day - date.fromisoformat(records[i][0])).days > 45:
        return None
    if i and records[i-1][0] == records[i][0]:
        return None
    return records[i][1]


EXTRA = {'gap90':'Return after a long break', 'idle_strength':'Strength after inactivity',
         'form30':'30-day form', 'form60':'60-day form', 'form90':'90-day form',
         'above90':'90-day results vs expectation', 'major_gap':'Grand Slam rating gap',
         'serve180':'Service points won', 'return180':'Return points won',
         'tour_rank':'Recent tour ranking'}
LABELS.update(EXTRA)
BASE = len(Engine.FEATURES)
Engine.FEATURES.extend(EXTRA)


def new_signals(P, when):
    gap = min(1.0, max(0, (when - P.history[-1][0]).days - 60) / 120) if P.history else 0.0
    out = [gap, gap * (P.elo - 1500) / 100]
    recent = [((when-d).days, win, surprise) for d,win,surprise in reversed(P.results) if 0 <= (when-d).days <= 90]
    for window in (30,60,90):
        sample = [win - 0.5 for age,win,_ in recent if age <= window]
        out.append(sum(sample) / (len(sample)+5))
    out.append(sum(v for _,_,v in recent) / (len(recent)+5))
    return out


def build(today):
    standings = {t.upper():tour_table(t, today) for t in TOURS}
    archives = rank_history(today, standings)
    print("1/5 fetching ESPN results + schedule ...")
    # Keep exhibitions out of tour training and avoid duplicating the supplemental draw.
    events = [(t, e) for t, e in fetch_events(today)
              if not ((e.get("date") or "").startswith("2026") and
                      any(k in e["name"].lower() for k in ("six kings", "6 kings")))]
    done, upcoming = parse_matches(events)
    old, _ = parse_matches(load_old())
    ids = {(m["tour"], m["id"]) for m in done}
    done = sorted([m for m in old if (m["tour"], m["id"]) not in ids] + done, key=lambda m: m["date"])
    print(f"    {len(done)} finished singles matches ({sum(m['tour'] == 'atp' for m in done)} men's), {len(upcoming)} upcoming")
    print("2/5 weather ...")
    cities = {m["city"] for m in done + upcoming if m["city"] and not m["indoor"] and m["date"] >= START.isoformat()}
    wx = weather_table(cities, today)
    print(f"    {len(cities)} cities, {len(wx)} city-days")
    bios = fetch_bios(done + upcoming)
    print(f"    {sum(1 for v in bios.values() if v.get('dob'))}/{len(bios)} players with birth date")

    print("3/5 features (walking every match in date order) ...")
    eng = Engine(bios)
    eng.ranks, eng.service = archives
    X, y, meta = [], [], []
    seen = {}  # (tour, id) -> (name, country, last match date)
    plog, since = defaultdict(list), (today - timedelta(days=730)).isoformat()  # last 2 years per player, for search
    for m in done:
        when, w = when_of(m), wx_of(m, wx)
        a, b = m["p"][0]["id"], m["p"][1]["id"]
        if zlib.crc32(m["id"].encode()) % 2:
            a, b = b, a  # random-looking but fixed side per match, so runs stay comparable
        X.append(eng.features(m, a, b, w, when))
        y.append(int(m["p"][0]["winner"] == (m["p"][0]["id"] == a)))
        meta.append((m["date"], eng.pl[pk(m["tour"], a)].n, eng.pl[pk(m["tour"], b)].n, m["tour"], m, a))
        for x in m["p"]:
            eng.identities[m['tour'], rank_key(x['name'])].add(x['id'])
            seen[(m["tour"], x["id"])] = (x["name"], x["country"], m["date"])
        if m["date"] >= since:
            log_match(plog, eng, m)
        eng.update(m, w, when)
    X, y = np.array(X), np.array(y)

    print("4/5 train + backtest ...")
    dates = np.array([d for d, *_ in meta]); tours = np.array([t for _, _, _, t, _, _ in meta])
    days = np.array([when_of(m).timestamp() / 86400 for *_, m, _ in meta])
    cut = (today - timedelta(days=365)).isoformat()
    te = dates >= cut

    def rows(tour, before):
        """Training rows + weights for one tour's model, using only matches before `before`."""
        r = (tours == tour) & (dates >= TRAIN_FROM) & (dates < before)
        return r, 0.5 ** ((days[r].max() - days[r]) / HALF_LIFE)

    # Compare against the original 26 inputs on two time-ordered folds.
    # The final 365 days never participate in feature selection.
    def fit_columns(train, weights, cols):
        model = LogisticRegression(C=1.0, max_iter=2000, fit_intercept=False).fit(X[train][:,cols], y[train], sample_weight=weights)
        # Pad disabled factors with exact zeros to keep inference and explanations aligned.
        coef = np.zeros((1, X.shape[1]))
        coef[:,cols] = model.coef_
        model.coef_, model.n_features_in_ = coef, X.shape[1]
        return model

    enabled, trials = {}, {}
    for t in TOURS:
        base = list(range(BASE))
        enabled[t] = base
        folds = []
        for k in (3,2):
            start = (today - timedelta(days=k*365)).isoformat()
            stop = (today - timedelta(days=(k-1)*365)).isoformat()
            train, weights = rows(t, start)
            valid = (tours == t) & (dates >= start) & (dates < stop)
            if train.sum() > 1000 and valid.sum() >= 500:
                folds.append((train, weights, valid))
        if len(folds) != 2:
            continue
        options = {'Original':base, 'Form and layoffs':list(range(BASE+6)),
                   'Form, layoffs and majors':list(range(BASE+7))}
        points_ok = all(np.count_nonzero(X[tr,BASE+7])>=500 and np.count_nonzero(X[va,BASE+7])>=300 for tr,_,va in folds)
        if points_ok:
            options['Original plus serve and return'] = base + [BASE+7,BASE+8]
            options['Form, layoffs, majors, serve and return'] = list(range(BASE+9))
        if all(np.count_nonzero(X[tr,-1]) >= 500 and np.count_nonzero(X[va,-1]) >= 300 for tr,_,va in folds):
            options['Form, layoffs, majors and rank'] = list(range(BASE+7))+[BASE+9]
            options['Original plus rank'] = base + [BASE+9]
            if points_ok:
                options['All inputs'] = list(range(BASE+10))
        scores = {}
        for title, cols in options.items():
            scores[title] = []
            for train, weights, valid in folds:
                prob = fit_columns(train, weights, cols).predict_proba(X[valid])[:,1]
                actual = y[valid]
                loss = float(np.mean(-np.log(np.clip(np.where(actual,prob,1-prob),1e-12,1))))
                scores[title].append([loss,float(np.mean((prob-actual)**2)),float(np.mean((prob>0.5)==actual))])
        ref = np.array(scores['Original'])
        def improves(key):
            diff = np.array(scores[key]) - ref
            return (diff[:,0].max() < 0 and diff[:,0].mean() < -0.0001 and
                    diff[:,1].mean() < 0 and diff[:,2].mean() >= 0)
        winner = min((k for k in options if improves(k)), key=lambda k: np.mean(scores[k],axis=0)[0], default='Original')
        enabled[t] = options[winner]
        trials[t.upper()] = dict(selected=winner, folds=scores, n=int(sum(v.sum() for _,_,v in folds)),
                                 points=int(sum(np.count_nonzero(X[v,BASE+7]) for _,_,v in folds)),
                                 ranked=int(sum(np.count_nonzero(X[v,-1]) for _,_,v in folds)))
        print('Selection', t, trials[t.upper()], flush=True)

    def fit_models(before):
        out = {}
        for t in TOURS:
            r, w = rows(t, before)
            out[t] = fit_columns(r, w, enabled[t])
        return out, sum(int(rows(t, before)[0].sum()) for t in TOURS)

    models, n_tr = fit_models(cut)
    p = np.zeros(int(te.sum()))
    for t in TOURS:
        sel = tours[te] == t
        p[sel] = models[t].predict_proba(X[te][sel])[:, 1]
        if t.upper() in trials and sel.any():
            tr, w = rows(t, cut)
            original = fit_columns(tr,w,list(range(BASE))).predict_proba(X[te][sel])[:,1]
            def report(z):
                actual = y[te][sel]
                return dict(n=len(z), accuracy=round(float(np.mean((z>0.5)==actual))*100,3),
                            brier=round(float(np.mean((z-actual)**2)),6),
                            loss=round(float(-np.log(np.clip(np.where(actual,z,1-z),1e-12,1)).mean()),6))
            trials[t.upper()].update(original=report(original), test=report(p[sel]),
                test_ranked=int(np.count_nonzero(X[te][sel,-1])),
                test_points=int(np.count_nonzero(X[te][sel,BASE+7])))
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
                "logloss": round(float(np.mean(-(yt * np.log(p) + (1 - yt) * np.log(1 - p)))), 4),
                "train_matches": n_tr, "monthly": [], "splits": []}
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
        row = {"key": key, "n": len(js), "acc": round(float(hit[js].mean()) * 100, 1), "elo": round(float(ehit[js].mean()) * 100, 1),
               "ll": round(float(np.mean(-(yt[js] * np.log(p[js]) + (1 - yt[js]) * np.log(1 - p[js])))), 4)}
        if kind == "month":
            backtest["monthly"].append(row)
        elif len(js) >= 50:
            backtest["splits"].append({"kind": kind, **row})
    print(f"    backtest {backtest['matches']} matches: model {backtest['accuracy']}%, Elo alone {backtest['elo_only_accuracy']}%")

    # refit on everything for live predictions
    final, n_all = fit_models("9999")
    final, model_status = choose_model(final, backtest, n_all)
    for t in TOURS:
        if t.upper() in trials:
            trials[t.upper()]['active'] = [LABELS[k] for k,c in zip(EXTRA, final[t].coef_[0][BASE:]) if abs(c)>1e-6]
    print("    model:", model_status["action"], "-", model_status["reason"])
    coefs = {t: dict(zip(Engine.FEATURES, final[t].coef_[0])) for t in TOURS}
    spread = {t: dict(zip(Engine.FEATURES, X[rows(t, "9999")[0]].std(0))) for t in TOURS}  # factors sit on different scales

    print("5/5 predicting upcoming ...")
    preds = []
    add_kings(events, upcoming, seen, datetime.now(timezone.utc))
    for m in upcoming:
        when, w = when_of(m), wx_of(m, wx)
        a, b = m["p"][0]["id"], m["p"][1]["id"]
        f = eng.features(m, a, b, w, when)
        pa = float(final[m["tour"]].predict_proba([f])[0, 1])
        cf = coefs[m["tour"]]
        contrib = sorted(((LABELS[k], cf[k] * v) for k, v in zip(Engine.FEATURES, f) if abs(cf[k] * v) > 0.02),
                         key=lambda x: -abs(x[1]))
        A, B = eng.pl[pk(m["tour"], a)], eng.pl[pk(m["tour"], b)]
        preds.append({
            "id": m["id"], "date": m["date"], "tour": m["tour"].upper(), "event": m["event"], "round": m["round"], "slam": m["slam"],
            "surface": m["surface"] + (" (indoor)" if m["indoor"] else ""), "best_of": m["best_of"],
            "city": m["city"], "court": m["court"],
            "weather": None if not w else {"temp": w[0], "wind": w[1], "rain": w[2]},
            "a": {"name": m["p"][0]["name"], "country": m["p"][0]["country"], "elo": round(A.elo), "selo": round(A.selo[m["surface"]]),
                  "matches": A.n, "form": "".join("W" if x else "L" for x in list(A.recent)[-5:]), "hist": elo_hist(A)},
            "b": {"name": m["p"][1]["name"], "country": m["p"][1]["country"], "elo": round(B.elo), "selo": round(B.selo[m["surface"]]),
                  "matches": B.n, "form": "".join("W" if x else "L" for x in list(B.recent)[-5:]), "hist": elo_hist(B)},
            "h2h": eng.h2h[tuple(sorted((pk(m["tour"], a), pk(m["tour"], b))))][::1 if pk(m["tour"], a) < pk(m["tour"], b) else -1],  # [wins a, wins b]
            "prob_a": round(pa * 100, 1), "confidence": confidence(pa, A.n, B.n),
            "why": [{"factor": k, "favours": "a" if v > 0 else "b", "weight": round(abs(v), 2)} for k, v in contrib[:6]],
            "contrib": {k: round(float(cf[k] * v), 3) for k, v in zip(Engine.FEATURES, f) if abs(cf[k] * v) > 0.02},
        })

    odds, odds_status = fetch_odds()
    attach_odds(preds, odds)
    log_odds(odds, preds)
    odds_status["matched"] = sum(1 for p in preds if "market_a" in p)
    print("    odds:", odds_status)
    led, graded = update_ledger([p for p in preds if p["event"] != KINGS], done, model_status["trained_at"])
    learning = {**review(led), "model": model_status, "graded_now": graded}
    print(f"    ledger: {learning['graded']} graded ({graded} new), {learning['waiting']} waiting")
    for p in preds:
        p.pop("contrib", None)  # kept in the ledger, not needed on the page
    coming = upcoming_events(events, eng, seen, preds, today, bios)
    rankings = player_rankings(eng, seen, bios, today)
    players = player_profiles(eng, seen, plog, bios, today)
    # weight x typical spread of the factor = how much it actually moves a prediction (comparable across factors)
    weights = {t.upper(): sorted(({"factor": LABELS[k], "weight": round(float(v * spread[t][k]), 3)} for k, v in coefs[t].items()),
                                 key=lambda x: -abs(x["weight"])) for t in TOURS}
    return {"updated": datetime.now(timezone.utc).isoformat(timespec="minutes"), "today": today.isoformat(),
            "backtest": backtest, "weights": weights, "matches": preds, "events": coming, "rankings": rankings, "odds": odds_status, "learning": learning, "history_matches": len(done),
            "standings": standings, "trials": trials, "players": players}


# ---------------------------------------------------------------- learning loop
LEDGER = os.path.join(ROOT, "ledger.json")  # every prediction, locked before the match, graded after
MODEL = os.path.join(ROOT, "model.json")    # the model in use (champion) + its backtest score
GATE_BRIER, GATE_ACC = 0.003, 1.0           # a retrained model may not be worse than this to replace the champion


def load_json(path, default):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


MODEL_VERSION = 3  # 2 = separate men's (2015+, time-weighted) and women's models; 3 = women also 2014+ history, same recipe


def choose_model(candidates, backtest, n_train, path=MODEL):
    """Safety check: keep the old models if the newly trained ones score clearly worse on the 12-month backtest
    (e.g. an ESPN data glitch). New factors / new setup / first run -> new models. candidates = {tour: model}."""
    champ = load_json(path, None)
    new = {"version": MODEL_VERSION, "features": Engine.FEATURES,
           "models": {t: {"coef": [round(float(c), 6) for c in m.coef_[0]], "intercept": round(float(m.intercept_[0]), 6)}
                      for t, m in candidates.items()},
           "trained_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
           "accuracy": backtest["accuracy"], "brier": backtest["brier"], "train_matches": n_train}
    # A 26-input production model is equivalent to zero weights on the new columns.
    if champ and champ.get('features') == Engine.FEATURES[:BASE+7] + ['tour_rank']:
        for previous in champ['models'].values():
            previous['coef'][-1:-1] = [0.0,0.0]
        champ['features'] = Engine.FEATURES
    if champ and champ.get('features') == Engine.FEATURES[:BASE]:
        for previous in champ['models'].values():
            previous['coef'] += [0.0] * len(EXTRA)
        champ['features'] = Engine.FEATURES
    same = bool(champ) and champ.get("version") == MODEL_VERSION and champ.get("features") == Engine.FEATURES \
        and set(champ["models"]) == set(candidates)
    if same and (backtest["brier"] > champ["brier"] + GATE_BRIER or backtest["accuracy"] < champ["accuracy"] - GATE_ACC):
        for t, m in candidates.items():
            m.coef_ = np.array([champ["models"][t]["coef"]])
            m.intercept_ = np.array([champ["models"][t]["intercept"]])
        return candidates, {"action": "kept", "reason": f"retrained model scored worse ({backtest['accuracy']}% / Brier {backtest['brier']} vs "
                                                       f"{champ['accuracy']}% / {champ['brier']})", **{k: champ[k] for k in ("trained_at", "accuracy", "brier")}}
    save_json(path, new)
    return candidates, {"action": "updated", "reason": "first model" if not champ else "new setup" if not same
                        else "passed the safety check", **{k: new[k] for k in ("trained_at", "accuracy", "brier")}}


def update_ledger(preds, done, model_tag, path=LEDGER):
    """Lock: the latest prediction made before a match starts. Grade: once ESPN has the result."""
    led = load_json(path, {})
    now = datetime.now(timezone.utc).isoformat(timespec="minutes")
    for p in preds:
        old = led.get(p["id"])
        if old and ("correct" in old or old.get("void")):
            continue
        led[p["id"]] = {"date": p["date"], "tour": p["tour"], "event": p["event"], "round": p["round"], "surface": p["surface"],
                        "a": p["a"]["name"], "b": p["b"]["name"], "prob_a": p["prob_a"], "market_a": p.get("market_a"),
                        "contrib": p["contrib"], "made_at": now, "model": model_tag}
    graded = 0
    for m in done:
        e = led.get(m["id"])
        if e and "correct" not in e and not e.get("void"):
            win = m["p"][0] if m["p"][0]["winner"] else m["p"][1]
            if not sum(win["sets"]):  # walkover: nobody played, nothing to learn
                e["void"] = "walkover"
                continue
            e["winner"] = win["name"]
            e["correct"] = (e["prob_a"] >= 50) == (win["name"] == e["a"])
            e["score"] = " ".join(f"{x}-{y}" for x, y in zip(win["sets"], (m["p"][1] if win is m["p"][0] else m["p"][0])["sets"]))
            graded += 1
    stale = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
    for e in led.values():  # cancelled or never reported: stop counting it as waiting
        if "correct" not in e and not e.get("void") and e["date"] < stale:
            e["void"] = "no result"
    save_json(path, led)
    return led, graded


def review(led):
    """What the locked predictions teach: live record, which reasons hold up, recent misses."""
    g = sorted((e for e in led.values() if "correct" in e), key=lambda e: e["date"])
    out = {"graded": len(g), "waiting": sum(1 for e in led.values() if "correct" not in e and not e.get("void"))}
    if not g:
        return out
    conf = [max(e["prob_a"], 100 - e["prob_a"]) / 100 for e in g]
    out.update({"correct": sum(e["correct"] for e in g), "expected": round(sum(conf), 1),
                "accuracy": round(100 * sum(e["correct"] for e in g) / len(g), 1)})
    bands = []
    for lo in (50, 60, 70, 80, 90):
        sel = [e for e, c in zip(g, conf) if lo <= c * 100 < lo + 10 or (lo == 90 and c * 100 >= 100)]
        if sel:
            bands.append({"range": f"{lo}-{lo + 10}%", "n": len(sel), "right": round(100 * sum(e["correct"] for e in sel) / len(sel), 1),
                          "said": round(sum(max(e["prob_a"], 100 - e["prob_a"]) for e in sel) / len(sel), 1)})
    out["bands"] = bands
    # a reason "holds up" when the player it favoured went on to win
    hold, main = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for e in g:
        a_won = e["winner"] == e["a"]
        for k, c in e["contrib"].items():
            if abs(c) >= 0.05:
                hold[k][0] += (c > 0) == a_won; hold[k][1] += 1
        if e["contrib"]:
            k = max(e["contrib"], key=lambda k: abs(e["contrib"][k]))
            main[k][0] += e["correct"]; main[k][1] += 1
    out["reasons"] = sorted(({"factor": LABELS.get(k, k), "n": n, "held": round(100 * w / n, 1)} for k, (w, n) in hold.items()),
                            key=lambda r: -r["n"])
    out["main"] = sorted(({"factor": LABELS.get(k, k), "n": n, "right": round(100 * w / n, 1)} for k, (w, n) in main.items()),
                         key=lambda r: -r["n"])
    out["misses"] = [{"date": e["date"][:10], "event": e["event"], "round": e["round"],
                      "pick": e["a"] if e["prob_a"] >= 50 else e["b"], "prob": max(e["prob_a"], round(100 - e["prob_a"], 1)),
                      "winner": e["winner"], "score": e.get("score", ""),
                      "reasons": [{"factor": LABELS.get(k, k), "for_pick": (c > 0) == (e["prob_a"] >= 50)}
                                  for k, c in sorted(e["contrib"].items(), key=lambda kv: -abs(kv[1]))[:3]]}
                     for e in reversed(g) if not e["correct"]][:25]
    return out


def elo_hist(P):
    return [[d.strftime("%Y-%m-%d"), round(e)] for d, e in list(P.elo_log)[-30:]]


def player_rankings(eng, seen, bios, today, top=200):
    """Top players per tour by Elo, active in the last 180 days."""
    active = (today - timedelta(days=180)).isoformat()
    out = {}
    for tour in TOURS:
        rows = []
        for (t, pid), (name, country, last) in seen.items():
            P = eng.pl[pk(t, pid)]
            if t != tour or last < active or P.n < 15:
                continue
            old = [e for d, e in P.elo_log if (today - d.date()).days >= 60]
            dob = (bios.get((t, pid)) or {}).get("dob")
            windows = {}
            for span in (30,60,90):
                games = [win for d,win,_ in P.results if 0 <= (today-d.date()).days < span]
                windows[str(span)] = [sum(games), len(games)]
            rows.append({"id": str(pid), "windows": windows, "idle": (today-date.fromisoformat(last[:10])).days,
                         "name": name, "country": country, "elo": round(P.elo), "matches": P.n,
                         "hard": round(P.selo["hard"]), "clay": round(P.selo["clay"]), "grass": round(P.selo["grass"]),
                         "trend": round(P.elo - old[-1]) if old else 0,
                         "age": round((today - date.fromisoformat(dob[:10])).days / 365.25, 1) if dob else None,
                         "form": "".join("W" if x else "L" for x in P.recent), "last": last[:10], "hist": elo_hist(P)})
        out[tour.upper()] = sorted(rows, key=lambda r: -r["elo"])[:top]
    return out


def log_match(plog, eng, m):
    """Each player's side of a finished match, with both ratings from before it (so 'chance' is an honest pre-match number)."""
    (p0, k0), (p1, k1) = ((x, pk(m["tour"], x["id"])) for x in m["p"])
    for me, km, op, ko in ((p0, k0, p1, k1), (p1, k1, p0, k0)):
        e_me, e_op = eng.pl[km].elo, eng.pl[ko].elo
        plog[km].append({"d": m["date"][:10], "ev": m["event"], "rd": m["round"], "s": m["surface"] + (" indoor" if m["indoor"] else ""),
                         "slam": m["slam"], "op": op["name"], "oc": op["country"], "w": bool(me["winner"]),
                         "sc": " ".join(f"{int(x)}-{int(y)}" for x, y in zip(me["sets"], op["sets"])),
                         "oe": round(e_op), "ch": round(100 / (1 + 10 ** ((e_op - e_me) / 400)))})


def player_profiles(eng, seen, plog, bios, today):
    """Everyone who played in the last 2 years: ratings, records, insights, last 20 matches. Written to site/players.json,
    which the page only downloads when someone searches for a player."""
    year_ago, season = (today - timedelta(days=365)).isoformat(), str(today.year)
    active = (today - timedelta(days=180)).isoformat()
    rank = {}
    for tour in TOURS:  # same rule as the Rankings tab: played in the last 6 months, 15+ matches
        pool = sorted((-eng.pl[pk(t, pid)].elo, pid) for (t, pid), v in seen.items()
                      if t == tour and v[2] >= active and eng.pl[pk(t, pid)].n >= 15)
        rank.update({(tour, pid): i + 1 for i, (_, pid) in enumerate(pool)})

    def wl(rows):
        w = sum(r["w"] for r in rows)
        return [w, len(rows) - w]

    out = []
    for (t, pid), (name, country, last) in seen.items():
        rows = plog.get(pk(t, pid))
        if not rows:
            continue
        P, yr = eng.pl[pk(t, pid)], [r for r in rows if r["d"] >= year_ago]
        dob = (bios.get((t, pid)) or {}).get("dob")
        wins = [r for r in yr if r["w"]]
        best = max(wins, key=lambda r: r["oe"], default=None)
        under = [r for r in yr if r["ch"] < 50]
        out.append({
            "name": name, "country": country, "tour": t.upper(), "rank": rank.get((t, pid)), "last": last[:10],
            "age": round((today - date.fromisoformat(dob[:10])).days / 365.25, 1) if dob else None,
            "elo": round(P.elo), "peak": round(max((e for _, e in P.elo_log), default=P.elo)), "matches": P.n,
            "selo": {s: round(P.selo[s]) for s in ("hard", "clay", "grass")},
            "form": "".join("W" if x else "L" for x in P.recent),
            "season": wl([r for r in rows if r["d"].startswith(season)]), "year": wl(yr),
            "surf": {s: wl([r for r in rows if r["s"].startswith(s)]) for s in ("hard", "clay", "grass")},  # last 2 years
            "slams": wl([r for r in rows if r["slam"]]),
            "upsets": [sum(r["w"] for r in under), len(under)],  # last 12 months as the lower-rated player: won, played
            "letdowns": [sum(not r["w"] for r in yr if r["ch"] >= 50), sum(r["ch"] >= 50 for r in yr)],  # lost as favourite, played as favourite
            "tb": P.tb, "decider": P.decider,
            "best": best and {k: best[k] for k in ("d", "ev", "rd", "op", "oe", "sc")},
            "hist": elo_hist(P), "recent": rows[::-1][:20]})
    return sorted(out, key=lambda p: (p["rank"] is None, p["rank"] or 0, -p["elo"]))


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
            P = eng.pl[pk(tour, pid)]
            return P.elo + (P.selo[surface] - P.elo) * min(1.0, P.sn[surface] / 15)

        def eligible(t, pid):  # Next Gen Finals = 20 and under that season
            if "entrants" in ev:
                return pid in ev["entrants"]
            if "next gen" not in ev["name"].lower():
                return True
            dob = (bios.get((t, pid)) or {}).get("dob") or ""
            return dob[:4].isdigit() and int(start[:4]) - int(dob[:4]) <= 20

        pool = [(rating(pid), pid, v) for (t, pid), v in seen.items()
                if t == tour and v[2] >= active and eng.pl[pk(t, pid)].n >= 15 and eligible(t, pid)]
        top = sorted(pool, key=lambda x: -x[0])[:5]
        out.append({"tour": tour.upper(), "name": ev["name"], "start": start, "end": end, "slam": slam,
                    "surface": surface + (" (indoor)" if indoor else ""),
                    "venue": (ev.get("venue") or {}).get("displayName", ""),
                    "predicted": sum(1 for p in preds if p["event"] == ev["name"]),
                    "favourites": [{"name": v[0], "country": v[1], "rating": round(r),
                                    "form": "".join("W" if x else "L" for x in list(eng.pl[pk(tour, pid)].recent)[-5:])} for r, pid, v in top]})
    out.sort(key=lambda e: (e["start"], not e["slam"], e["tour"]))
    return out


def write_dashboard(data):
    with open(os.path.join(ROOT, "dashboard_template.html"), encoding="utf-8") as f:
        tpl = f.read()
    players = data.pop("players", [])  # big: its own file, fetched by the page only when someone searches
    blob = json.dumps(data).replace("</", "<\\/")  # can't break out of the <script> tag
    out = os.path.join(ROOT, "site", "index.html")  # only site/ is published (Cloudflare Pages / Vercel)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(os.path.join(ROOT, "site", "players.json"), "w", encoding="utf-8") as f:
        f.write('{"updated":%s,"players":[\n%s]}' % (json.dumps(data["updated"]),  # one player per line: small git diffs
                                                     ",\n".join(json.dumps(p, separators=(",", ":")) for p in players)))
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
    assert f[0] > 0 and f[2] > 0, "A beat B 19 times before: Elo and form must favour A"
    assert len(f) == len(Engine.FEATURES) and all(k in LABELS for k in Engine.FEATURES)
    fb = eng.features(mk(99, "A", "B"), "B", "A", None, t0 + timedelta(days=30))
    fa = eng.features(mk(99, "A", "B"), "A", "B", None, t0 + timedelta(days=30))
    assert all(abs(x + y) < 1e-9 for x, y in zip(fa, fb)), "swapping players must flip every feature"
    assert eng.pl[pk(None, "A")].elo + eng.pl[pk(None, "B")].elo < 3001 and eng.pl[pk(None, "A")].elo > 1700
    e2 = Engine()  # same ESPN id on both tours = two different people
    e2.update({**mk(1, "7", "8"), "tour": "atp"}, None, t0)
    assert e2.pl[pk("atp", "7")].n == 1 and e2.pl[pk("wta", "7")].n == 0
    assert tournament_info("Wimbledon", "atp") == ("grass", False)
    assert tournament_info("Porsche Tennis Grand Prix", "wta") == ("clay", True)
    assert tournament_info("Boss Open Stuttgart", "atp")[0] == "grass"
    assert tournament_info("Rolex Paris Masters", "atp") == ("hard", True)
    assert tournament_info("Libéma Open", "wta") == ("grass", False) and tournament_info("Generali Open", "atp")[0] == "clay"
    assert best_of("atp", "US Open", True, "Round 1") == 5 and best_of("atp", "US Open", True, "Qualifying 1st Round") == 3
    assert best_of("atp", "Wimbledon", True, "Qualifying Final") == 5 and best_of("atp", "Miami Open", False, "Final") == 3
    assert best_of("wta", "Wimbledon", True, "Final") == 3
    assert same_player("Joao Fonseca", "João Fonseca") and same_player("A. Zverev", "Alexander Zverev")
    assert not same_player("Alexander Zverev", "Mischa Zverev")
    pr = [{"date": "2027-01-20T09:00Z", "a": {"name": "Jannik Sinner"}, "b": {"name": "Carlos Alcaraz"}}]
    attach_odds(pr, [{"home": "Carlos Alcaraz", "away": "Jannik Sinner", "start": "2027-01-20T08:00:00Z", "p_home": 0.4, "books": 9}])
    assert pr[0]["market_a"] == 60.0 and pr[0]["books"] == 9, pr
    import tempfile
    tmp = tempfile.mkdtemp()
    lp, mp = os.path.join(tmp, "l.json"), os.path.join(tmp, "m.json")
    pr = [{"id": "1", "date": "2027-01-20T09:00Z", "tour": "ATP", "event": "X", "round": "R1", "surface": "hard",
           "a": {"name": "A"}, "b": {"name": "B"}, "prob_a": 70.0, "contrib": {"elo": 0.4, "rust": -0.1}}]
    led, _ = update_ledger(pr, [], "t", lp)
    pr[0]["prob_a"] = 40.0  # a later pre-match run may still change it
    led, _ = update_ledger(pr, [], "t", lp)
    assert led["1"]["prob_a"] == 40.0
    fin = [{"id": "1", "p": [{"name": "A", "winner": True, "sets": [6, 6]}, {"name": "B", "winner": False, "sets": [3, 4]}]}]
    led, n = update_ledger(pr, fin, "t", lp)
    assert n == 1 and led["1"]["correct"] is False and led["1"]["score"] == "6-3 6-4", led["1"]  # picked B (40% for A), A won
    pr[0]["prob_a"] = 90.0
    led, n = update_ledger(pr, fin, "t", lp)
    assert n == 0 and led["1"]["prob_a"] == 40.0, "a graded prediction is locked forever"
    pr2 = [{**pr[0], "id": "2"}]
    update_ledger(pr2, [], "t", lp)
    wo = [{"id": "2", "p": [{"name": "A", "winner": True, "sets": []}, {"name": "B", "winner": False, "sets": []}]}]
    led, n = update_ledger([], wo, "t", lp)
    assert n == 0 and led["2"]["void"] == "walkover" and "correct" not in led["2"]
    rv = review(led)
    assert rv["waiting"] == 0, "a walkover is neither graded nor waiting"
    assert rv["graded"] == 1 and rv["correct"] == 0 and rv["misses"][0]["pick"] == "B" and rv["misses"][0]["prob"] == 60.0
    assert {r["factor"]: r["held"] for r in rv["reasons"]}[LABELS["elo"]] == 100.0  # elo favoured A, A won
    lr = LogisticRegression().fit(np.random.default_rng(0).normal(size=(40, len(Engine.FEATURES))), [0, 1] * 20)
    _, st = choose_model({"atp": lr, "wta": lr}, {"accuracy": 66.0, "brier": 0.21}, 40, mp)
    assert st["action"] == "updated"
    lr2 = LogisticRegression().fit(np.random.default_rng(1).normal(size=(40, len(Engine.FEATURES))), [0, 1] * 20)
    m2, st = choose_model({"atp": lr2, "wta": lr2}, {"accuracy": 60.0, "brier": 0.25}, 40, mp)
    assert st["action"] == "kept" and np.allclose(m2["atp"].coef_[0], lr.coef_[0], atol=1e-5), "worse model must not replace champion"
    lr3 = LogisticRegression().fit(np.random.default_rng(1).normal(size=(40, len(Engine.FEATURES))), [0, 1] * 20)
    _, st = choose_model({"atp": lr3, "wta": lr3}, {"accuracy": 65.5, "brier": 0.211}, 40, mp)
    assert st["action"] == "updated", "small wobble is allowed"
    sample = [('2024-01-01', 12), ('2024-01-02', 5)]
    assert prior_rank(sample, date(2024,1,2)) == 12
    assert prior_rank(sample, date(2024,4,1)) is None
    assert new_signals(eng.pl[pk(None,'A')], t0+timedelta(days=200))[0] == 1
    day = t0.date().toordinal()
    points = [(day,150,250,100,250)]
    assert point_rates(points,t0) is None and point_rates(points,t0+timedelta(days=1)) == (0.6,0.4)
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        selftest()
        write_dashboard(build(date.today()))
