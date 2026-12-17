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
- 28 Nov PHASE 3 (exp9.py, live setup 61,528 matches / 26 factors, replay Jul 2024-Nov 2026, 23,249 matches / 418 tournaments, log loss vs shipped LR 0.6098, tournament-clustered CI):
  Trees (HGB tuned on Jan-Jun 2024 men's, mirrored data, symmetric): 0.6119, WORSE -2.1e-3 [-3.4,-0.9].
  LR + trees fixing LR's errors: +0.32e-3 [+0.05,+0.62], too small, not significant for men or in Jul 2024-Dec 2025 -> NOT shipped.
  Bradley-Terry (time-decayed, half-life 365d, weekly refit): alone 0.6299 much WORSE (-20e-3, 63.95% acc); as extra factor +0.38e-3 ns (men +0.04e-3).
  Calibration: slope (= symmetric Platt = symmetric beta) -0.10e-3 ns; isotonic -0.58e-3 ns. LR already well calibrated (said 54.9/64.8/74.7/84.2/92.5 vs happened 54.1/63.9/74.3/83.6/93.6).
  Stacks: LR+trees +0.02e-3 ns; all four +0.25e-3 ns.
  Conclusion: model class is not the limit, information is. Nothing shipped. Next gains can only come from new data (odds, serve/return stats, Wikipedia).
- 28 Nov PHASE 4 robustness (exp10.py, shipped LR walk-forward preds from exp9, 23,249 matches Jul 2024-Nov 2026, "vs Elo" = log loss gain over plain overall Elo):
  Stable over time: every half-year, both tours, beats Elo (men +13..+18e-3, women +14..+29e-3); no decay. Beats Elo on every surface (men's grass + women's indoor: CI touches 0, small n).
  WEAK SPOTS: (1) men's late rounds QF+ (n=964): no gain over Elo (-0.2e-3 [-10.9,+9.4]). (2) Grand Slam main draws, both tours: 71-73% accuracy but no clear gain over Elo (+3.0 / +2.2e-3 ns) and slightly UNDERconfident (said 69.5/71.0, happened 71.3/73.0).
  (3) Small steady overconfidence outside Slams: said 66.7% vs happened 66.0% overall; worst men with 10-39 past matches (65.4 vs 62.9) and men 2025 H2 (66.9 vs 64.2). Phase 3 slope calibration did not fix it.
  Close matches (<50 Elo): 55.6% men / 57.5% women = near coin flip, as expected. Biggest edge over Elo: little-known players (<10 matches) and qualifying (women +39e-3).
  January (season start) fine (66.1%). Retirements: only 63 in window, cannot judge.
- NOTE: what was logged above as "PHASE 4 robustness" is really part of the PDF's Phase 6 (breakdowns). PDF Phase 4 = weighting; its missing piece (family ablation) is below.
- 28 Nov PHASE 5 pattern hunt (exp11.py; 10 pre-registered ideas, one feature each added to shipped LR, replay; explore Jul 2024-Dec 2025, confirm Jan-Nov 2026; BH 10%; placebo = shuffled feature):
  NONE confirmed (no idea passes Benjamini-Hochberg). All placebos ~0 as they should be.
  Weak, right direction, positive every year: H4 2nd-3rd match back from a 60+ day layoff (3,834 matches; affected player does 3.0 pts worse than model says [-4.4,-1.5]; confirm +0.46e-3 p=0.063). Best candidate, re-test on 2027 data.
  Weak: H10 rating gap trusted less with thin history (<40 matches) (confirm +0.66e-3 p=0.022 but explore ns, 2025 negative, idea came from the slices = not clean); H9 gap counts more in best-of-5 (+0.2e-3 ns, not clean); H1 long match + short rest (~0); H5 title hangover (341 matches, -3.6 pts ns).
  Rejected: H2 load x age 30+ (wrong sign), H3 height x fast court, H6 heat x age 30+ (worse in confirm), H7 giant-killer letdown (wrong sign).
  Untestable: H8 previous opponent retired (0 cases: ESPN barely flags retirements).
  Family ablation (cost of removing, e-3 log loss, men / women): strength +9.0 / +19.0; career (experience, age) +5.7 / +3.5; form +0.4ns / +1.8; load+rest +0.3ns / +0.9; layoff +0.7ns / +0.7ns; format+pressure records +0.5ns / +0.3ns; venue records +0.4ns / 0.0; entry (qualifier, LL) 0.0 / +0.3ns.
  => Two families carry the model (strength, career). Format/pressure, venue and entry families are not individually provable; kept (harmless, small positive point estimates).
- 28 Nov PHASE 6 (exp12.py): yearly expanding window + leakage audit.
  BUG FOUND: ESPN lists ~1,250 men's matches of 2014-2022 twice (two competition ids, sometimes two event ids; 650 in 2022). Second copy was predicted after the first copy's result = leak in old years
  (2022 looked like 68.1%, really 65.8%) and double-counted Elo/training rows. Not in the Jul 2024+ test windows. FIX in parse_matches: same two players within 36h = one match (keep the copy with a round name). 61,528 -> 60,275 matches.
  After fix, last-12-months: 66.3% / log loss 0.6065 (was 66.2 / 0.6068 in this harness). Phase 3/5 conclusions were on pre-fix training rows; test window unaffected, not re-run.
  Yearly (men, train < Y, test Y): 2017 66.8, 2018 65.4, 2019 65.5, 2020 64.6, 2021 65.0, 2022 65.8, 2023 65.2, 2024 65.6, 2025 64.3, 2026 65.7; beats plain Elo every year (+12..+25e-3, all CIs > 0). Women 2024 65.5, 2025 66.3, 2026 66.6.
  Overconfident in early years with little training data (2017 said 69.9 / happened 66.8); fine from 2021. 2026 is not an untouched holdout (seen in earlier rounds).
  Audit: truncation test IDENTICAL (factors rebuilt from pre-2025 matches only == full run, max diff 0); scrambled labels -> 49.2% / 0.695; planted leak -> 97.8%; independent plain Elo 63.0% vs our Elo gap 64.5%, corr 0.949; side balance 49.85%; 66% is in line with literature (65.9-67.5), not "too good".
  Wikipedia views: download works again but slow (rate limited), running.
- 17 Dec CHECK-UP (exp13.py; walk-forward = monthly refit, each match predicted only from earlier matches; 28,484 matches Jan 2024 -> 16 Dec 2026):
  Trend by half-year: 64.5 / 66.2 / 65.1 / 65.8 / 65.7 / 67.3% (plain Elo 64.1 / 63.8 / 63.9 / 64.0 / 64.0 / 65.2). Men flat (2024 65.4, 2025 64.4, 2026 65.8); women rising (65.2, 66.1, 66.7) as their ratings matured. Overconfident by 1-1.5 pts in 2024-25 (said 66.6, happened 65.1), fine in 2026.
  Weak: QF onward 64.1% (Elo 63.2), players with 10-39 past matches 64.4% (said 66.3). Strong: Slams 68.0%, little-known players 70.3% (Elo 63.7). Backs the Elo underdog in 4,012 matches: right 55.6% (Elo alone would be 44.5%). Calibration fine: said 55.0/64.8/74.6/84.2/92.5, happened 53.8/64.0/74.1/83.9/93.1. Surfaces all 65.6-66.5% (clay indoor 70.4%, n=257).
  Live ledger (locked before the match, 28 Nov -> 16 Dec, off-season WTA 125s + Next Gen): 63/103 = 61.2% vs 68.3 expected from its own %; replay gives the same pick in 101/103 (avg 0.6 pt diff) -> no live/backtest gap, small sample. 50-60% band 12/38 (replay 10/38) = noise at small events.
  BUG FIXED: ESPN numbers men and women separately; same id = a man and a woman shared one rating (2 ids now, 6 with old women's data). Engine keys players by tour (pk()). No measurable accuracy change (few players).
  Ideas (explore Jul 2024-Dec 2025 / confirm 2026, log loss gain e-3, tournament-clustered CI):
   SHIPPED women 2014-22 history (ESPN, cache_old/espn/wta, +23,392 matches) + women trained 2015+ with 2y half-life (= men's recipe): +1.60 / +1.15 (each CI touches 0), pooled women Jul 2024-Dec 2026 +2.31 [+0.38,+4.33]; 80%+ picks 85.1 -> 86.6%; accuracy flat. Gain fades: 2026 H2 +0.16 ns (ratings had matured anyway).
   Live 12-month backtest same data: 66.3 -> 66.4%, log loss 0.6064 -> 0.6046, Brier 0.2100 -> 0.2093, 80%+ 86.4 -> 86.7%; women 66.6 -> 66.9%, men unchanged.
   Rejected: C=0.1 / C=10 (no effect), women 1-year half-life (explore +0.03 ns, confirm +0.70: not consistent), Elo gap x Slam (ns both), warm-up only without the training change (ns).
