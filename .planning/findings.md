# Findings (28 Nov 2026)
- Jeff Sackmann tennis_atp/wta GitHub repos: 404, gone.
- tennis-data.co.uk hides its xlsx under an obfuscated path: treat as "don't scrape", not used.
- Sofascore API: 403 for scripts.
- ESPN site.api scoreboard works, no key. One call with ?dates=YYYYMMDD returns EVERY match of each event running that day (whole draw incl. qualifying), so stepping 3 days is enough. No surface field: mapped by name in predictor.py SURFACES.
- ESPN only covers ATP/WTA tour + Slams (+ some 125s). No Challengers/ITF/UTR. Those need a paid API (api-tennis.com, Sportradar).
- 29 Nov 2026: no tour matches (off-season). Next: Next Gen Finals 8 Dec, then late-Dec season start.
- Open-Meteo: archive + forecast + geocoding free, no key.
- 28 Nov: experiment 6 (history from 2019, 60k matches) = 66.2%, Brier 0.2120 vs 66.3%/0.2116 from 2023. No gain, not shipped. START stays 2023.
- 28 Nov round 2: ESPN core API sports.core.api.espn.com/v2/sports/tennis/leagues/{atp|wta}/athletes/{id} gives dateOfBirth, height, hand (LEFT/RIGHT). Cached slim in cache/athletes/. exp2.py tests age/height/lefty/uncertainty/level + MLP.
- Literature: odds ~72% best, Elo ~70% (Kovalchik 2016, ATP only); 2026 benchmark preprint: tuned Elo 65.9%, best of 10 ML 66.3% on universally available features (= us). Previous round: HGB/blend/per-tour/isotonic all lost to LR.
- Round 2 results (exp2.py): age = only factor that helped val AND test (test ll 0.6104->0.6080, CI of gain [0.0015,0.0034]); accuracy flat 66.3%. Height, lefty, uncertainty x Elo, tournament level, qualifying, slam K weighting, MLP neural net: no reliable gain. Shipped age + weights table now shows weight x spread (comparable). NOT committed yet (needs user yes).
- 28 Nov round 3 (exp3.py): time-decay sample weights (half-life 90-730 days) = no steady gain (val flat/worse, test 66.3->66.3-66.6). Not shipped; Elo already favours recent results.
- Learning loop built: ledger.json (locked pre-match predictions, graded after, walkovers/no-result voided), model.json (champion; retrained model kept out if backtest Brier +0.003 or accuracy -1pt worse), learning panel on Accuracy tab. Fair "last 30 days" comparison is impossible when the old model already trained on those days, so the gate uses the rolling 12-month backtest.
- GitHub schedule: 0 scheduled runs as of 06:55 UTC 28 Nov (00:17 and 06:17 slots missed). Only manual + push runs.
- 28 Nov round 4 (exp4.py, month-by-month replay Jan 2024-Nov 2026, 11,445 ATP matches): current 64.6%; men-only model +0.24 (CI -0.16..+0.65, worse log loss); Elo speed K0 200/320 no change. Nothing shipped.
- 28 Nov round 5 (exp5.py, +11,175 ATP matches 2019-22 in cache_old/, gitignored, 22 MB): replay: Elo warm-up only +0.21 (ns), train from 2020 +0.44 (ns), men-only from 2020 +0.76 [CI +0.15,+1.35]. BUT last-12-months holdout (3,757 ATP): +0.29 / -0.05 / +0.03, all ns; 80%+ picks worse when trained on old rows. Replay gain mostly from early 2024 when the current model had little data. Only "warm-up only" improved log loss + 80%+ hit rate in BOTH tests. Not shipped yet, user to decide.
- 28 Nov PHASE 1 AUDIT (audit.py, per the user's research-protocol PDF):
  * BUG: ESPN "periods" says 5 sets for ~14k best-of-3 ATP matches -> best_of now inferred (best_of(): ATP Slam main draw, Wimbledon last qualifying round, Next Gen). MOV, bo3/bo5 skill, deciding-set record were broken for ATP before.
  * BUG: ~25 clay/grass events defaulted to hard (accents, sponsor names: Libema, Generali/Kitzbuhel, Rouen, Rabat...). Fixed keywords + accent normalising; doubtful 125s left hard (unverified).
  * Walkovers: ESPN shows none as final. Retirements detectable: 127 (0.3%, likely under-flagged by ESPN). Duplicates 0, ID conflicts 0. Birth dates 99.8% of matches, weather 99.5% outdoor. 18 per-player round-order anomalies (Merida 2023 labels).
  * Symmetry rule: intercept made P(A,B) != 1-P(B,A) by up to 0.27 pts -> fit_intercept=False.
  * After fixes: backtest 66.3 -> 66.6%, Brier 0.2107 -> 0.2103.
- Phase 0: Vargas 2026 preprint (preprints.org 202605.2002, 133,138 ATP): Elo 65.87, best ML 66.30, hybrid 67.52; full text 403 to bots, method unread. Sackmann data: CC BY-NC-SA mirror (HF Aneeshers/tennis-sackmann-archive), ends 2024 -> no current serve/return stats.
- 28 Nov round 8 (exp8.py): men's data 15,380 -> 39,694 (ESPN ATP 2014-2022 in cache_old/, pre-2022 is mostly main draw only).
  Replay Jul 2024-Nov 2026 (9,084 men's, log loss, tournament-clustered CI): ratings from 2019 +2.9e-3 BETTER; ratings from 2014 +2.7e-3 BETTER (acc 65.0 -> 65.4);
  ratings 2014 + train 2015+ +4.8e-3; + 2y half-life +4.4e-3; ratings 2014 + MEN-ONLY train 2015+ 2y half-life +6.4e-3 [+3.5,+9.5] BEST (80%+ 82.5 -> 85.0).
  Last-12-months holdout (3,757): all directionally better, none significant; men-only decay +2.6e-3 [-2.9,+7.9]; ratings-2014 warm-up acc 65.1 -> 66.0.
- 28 Nov PHASE 2 (exp6.py + exp7.py, replay Jul 2024-Nov 2026, 23,249 matches / 418 tournaments, log loss, tournament-clustered CI, 2023+ data):
  KEEP (weak but consistent in both periods): F6 load (games 1/3/14d, back-to-back, rest) + F11 qualifier/lucky loser: +0.76e-3 [+0.19,+1.36]; lean version +0.82e-3 [+0.21,+1.48].
  No effect: F7 travel, F1 extra strength (Elo change 30/90/180, decay), F10 career (age^2, young rising). Worse: F8 recent retirement; dropping retirements from training.
  Ablation: removing head-to-head and weather+home costs nothing (+0.04e-3) -> drop from model (keep weather on cards).
  F13 Wikipedia: names matched 1,498/2,161 (95% of recent player slots), page views NOT downloaded: Wikimedia rate-limited this IP (429) after the first, unpaced run. Retry later: python -u wiki.py viewsonly.
  Root cause of the burst: experiment.load_all() replaces time.sleep with a no-op for every module.
