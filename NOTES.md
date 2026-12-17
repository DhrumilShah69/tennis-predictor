# Tennis predictor: everything in one place

Last updated: 17 Dec 2026. Personal project (own GitHub DhrumilShah69, not company work). Written so a fresh chat can pick up from here.

## 1. What it is and where it lives
- **Live site:** https://tennis-predictor-72u.pages.dev (Cloudflare Pages, account dhrumilsg3, Git-connected; only the `site/` folder is published, so the code stays private)
- **Repo:** private GitHub `DhrumilShah69/tennis-predictor`, branch `main`
- **On this PC:**
  - `C:\dev\tennis-predictor-wt` = the UP-TO-DATE copy (a git worktree on branch `improve-dec17`, same commits as `main` as of 17 Dec). Use this one.
  - `C:\dev\tennis-predictor` = the original folder. It is behind GitHub and has ~220 locally changed cache files from an old local run. The worktree above lives inside its `.git`, so do not delete this folder. To bring it up to date: discard the local cache changes (`git checkout -- cache`), then `git pull`.
  - Personal notes copy: `C:\dev\notes\tennis-predictor.md`
- **Runs by itself:** `.github/workflows/update.yml` runs every 6 hours (and on any push that changes `predictor.py`, `dashboard_template.html` or the workflow). It downloads new results, retrains, re-predicts and commits `site/index.html`, `site/players.json`, `data.json`, `ledger.json`, `model.json`, `cache/athletes` (as DhrumilShah69 noreply). Cloudflare redeploys on every push.
- **Secrets:** repo secret `ODDS_API_KEY` (The Odds API, free plan, 500 calls/month). Repo vars `AUTHOR_NAME` / `AUTHOR_EMAIL` for the bot commits.

## 2. How it works
- **Data:** ESPN scoreboard JSON (no key): ATP + WTA tour events, Grand Slams, WTA 125s, qualifying. No Challengers/ITF (not on ESPN). Player birth dates from the ESPN core athletes API. Weather from Open-Meteo (shown on cards, not a model factor). Bookmaker odds from The Odds API (logged to `odds_log.jsonl`, not used by the model yet).
- **History:** both tours since 2014 (about 84,000 finished singles matches). 2014-2022 are frozen downloads in `cache_old/espn/atp` and `cache_old/espn/wta` (`fetch_old.py 2014 2022 atp|wta`). 2023 onward lives in `cache/espn/<tour>/YYYYMMDD.json` (one file every 6 days; the Action re-downloads recent days and does NOT commit `cache/espn`).
- **Ratings:** Elo overall and per surface, margin-of-victory weighted, new players move faster (`Engine` in `predictor.py`, K0=250, SHAPE=0.5, MOV=4.0).
- **Model:** logistic regression, one for men and one for women, 26 factors (Elo gap, surface Elo, form, Elo trend, best-of-3/5 record, deciding sets, tiebreaks, this-tournament record, Slam record, indoor record, sets last 7 days, rust, experience, games share, games share vs expected, Elo x rust, peak Elo, age, games 1/3/14 days, back-to-back, rest days, qualifier, lucky loser). Each tour trains on its own matches from 2015 on, a match 2 years older counts half (`TRAIN_FROM`, `HALF_LIFE`). No intercept (so swapping the two players flips the chance exactly).
- **Safety gate:** `model.json` holds the champion. A retrain that is clearly worse on the 12-month backtest (Brier +0.003 or accuracy -1 pt) is not used. `MODEL_VERSION = 3` (bump it when the setup changes).
- **Live track record:** `ledger.json` locks each prediction before the match and grades it after (walkovers / no result are voided). Shown on the Accuracy tab.
- **Player profiles:** `player_profiles()` writes `site/players.json` (everyone who played in the last 2 years, ~1,670 players, ~4 MB raw / ~0.7 MB compressed, one player per line). The page fetches it only when someone searches.

## 3. Current numbers (last 12 months, ~10,100 matches never seen in training)
| | Before 17 Dec | Now (live) |
|---|---|---|
| Picked the winner | 66.3% | **66.4%** |
| Log loss (lower = better) | 0.6064 | 0.6046 |
| Brier (lower = better) | 0.2100 | 0.2093 |
| Picks rated 80%+ that won | 86.4% | 86.7% |
| Women | 66.6% | 66.9% |
| Men | 65.7% | 65.7% |
| Plain Elo alone | 64.5% | 64.6% |

For comparison: a 2026 research benchmark had tuned Elo 65.9% and the best ML model 66.3% on results-only data. Bookmaker odds get about 70-72%.

## 4. Check-up of 17 Dec 2026 (`exp13.py`)
Every match from Jan 2024 to 16 Dec 2026 (28,484) re-predicted with a model trained only on earlier months.
- **Getting better over time?** Slowly, only for women. Per half-year: 64.5, 66.2, 65.1, 65.8, 65.7, 67.3%. Men per year 65.4, 64.4, 65.8 (flat). Women 65.2, 66.1, 66.7 (rising as their ratings had more history).
- **Beats plain Elo** every half-year by about 0.4 to 2.4 points.
- **Weak spots:** quarter-finals onward 64.1%; players with only 10-39 past matches 64.4% (it said 66.3%).
- **Strong spots:** Grand Slams 68.0%; little-known players (<10 matches) 70.3% vs Elo 63.7%.
- **Favourite vs underdog:** when it backs the lower-rated player (4,012 matches) it wins 55.6% (Elo alone would be 44.5%).
- **Confidence is honest:** said 55.0 / 64.8 / 74.6 / 84.2 / 92.5%, happened 53.8 / 64.0 / 74.1 / 83.9 / 93.1%.
- **Surfaces:** clay 65.6, grass 65.9, hard 65.6, hard indoor 66.5, clay indoor 70.4% (small).
- **Live record so far** (off-season, small WTA 125s + Next Gen Finals): 63 of 103 = 61.2% (its own % expected 68). The replay gives the same pick in 101 of 103 (avg 0.6 pt difference), so live = backtest; the gap is just a small sample.

Run it again: `python exp13.py report` and `python exp13.py ideas` (cache only, no network; delete `cache_old/exp13_*.npz` after changing features or data).

## 5. What changed on 17 Dec (live)
Commits on `main`: d7a17a2, 695cc32 (bot rebuild 94a7109).
1. **Bug fix:** ESPN numbers men and women separately, so one id can be a man and a woman. They shared one rating (2 players live). Players are now keyed by tour (`pk()`).
2. **Women's 2014-2022 history** (+23,392 matches) and women trained like men. Women's log loss +2.3e-3 [CI +0.4, +4.3] over Jul 2024-Dec 2026, 80%+ picks 85.1 to 86.6%, accuracy flat. The gain fades (2026 H2 about zero) because women's ratings had filled up anyway.
3. **Player search:** the Matches search box finds any player from the last 2 years. Profile = insights (rank by rating, form, strongest surface by rating, record as underdog and as favourite, best win, tiebreaks, deciding sets, next match + chance), won-lost (season, 12 months, per surface, Slams), rating chart, last 20 matches with the pre-match rating chance. Word-start matching ("iga" finds Iga Swiatek, not Gigante).
4. **Opens on men's:** Matches and Tournaments start on the ATP filter. A search looks across both tours.
5. Tested and NOT shipped: regularisation C=0.1 / 10, women 1-year half-life (helped one test period only), Elo gap x Slam, women's history as rating warm-up only.

## 6. How to improve it (honest ranking)
The model type is not the limit: boosted trees, neural net, Bradley-Terry, calibration and stacking were all tested (28 Nov) and none beat the logistic regression. A GPU / Colab will not help; training takes seconds. Only new information helps.
1. **Bookmaker odds: biggest gain (about 66% to 70-72%).** Already connected; logging starts with the Jan 2027 season. Check after a week of the Australian Open that the odds note on the site says "X of our matches priced". Train and test the model + odds blend around April 2027 (~1,500 matches). If the free 500 calls/month run out, a paid plan of The Odds API also gives past odds (no waiting).
2. **Serve/return stats: about +0.5 to +1.5 points.** Checked 17 Dec: ESPN has none (even Grand Slam finals; its odds field is empty too). Free Sackmann data ends 2024 (training only, cannot keep live). Needs a paid feed (api-tennis.com, Sportradar). Not worth paying before the odds test.
3. **Challenger/ITF results:** would help lesser-known players (the 10-39 match weak spot). Paid feed only. A paid feed would give serve stats too.
4. Small (under +0.3 each): official ranking points, injury news, Wikipedia page views (download stopped at 400 of ~1,500 players: `python -u wiki.py viewsonly`).
5. Not worth it: GPU/deep learning, more factors from results, more tuning, men's data before 2014.

Realistic ceiling: results only 66-67%; + serve stats ~67-68%; + odds ~70-72%. 85% overall is not realistic in tennis; only the most confident picks reach it (already 86.7%).

## 7. Open items (in order)
1. Odds blend test around April 2027 (see 6.1).
2. Watch the live track record fill once the season starts (late Dec 2026 / Jan 2027).
3. Re-test the "2nd-3rd match back after a 60+ day layoff" effect on 2027 matches (28 Nov best candidate, p=0.063).
4. Optional: a site note that the model is weaker in men's late rounds.
5. Optional: Wikipedia page views (only if asked).

## 8. Commands
- Full local build (network): `python predictor.py` (writes `site/`, `data.json`, `ledger.json`, `model.json`; undo with `git checkout -- data.json ledger.json model.json site/index.html` and delete `site/players.json`, the Action makes the real ones)
- Self-test (no network): `python predictor.py --selftest` (needs the dashes, otherwise it runs a full build)
- Check-up / idea tests: `python exp13.py report`, `python exp13.py ideas [C halflife slam oldwta idfix]`
- Download old results: `python fetch_old.py 2014 2022 wta`
- Local preview of the up-to-date copy: preview entry "tennis-site-wt" (http://localhost:8773, serves `C:\dev\tennis-predictor-wt\site`). Entry "tennis-site" (port 8765) serves the old folder.

## 9. Gotchas
- `experiment.load_all()` turns `time.sleep` into a no-op for every module (caused a Wikipedia rate-limit ban once).
- ESPN reuses ids across men and women (fixed with `pk()`); ESPN listed ~1,250 old men's matches twice (fixed in `parse_matches`, same two players within 36 h = one match).
- `exp9.py` caches its dataset in `cache_old/exp9_ds.npz`, `exp13.py` in `cache_old/exp13_*.npz` (gitignored): delete after changing features or data.
- Hidden browser pane = requestAnimationFrame never fires; stub it for JS tests. Chart bar class is `.hb`, not `.bar`.
- Windows: Bash heredocs eat backslashes (use a file editor for code with escapes); PowerShell `Set-Content` mangles UTF-8.

## 10. Rules (yours)
- Pushing needs your yes (a push redeploys the site).
- No betting calls on the site (betting is illegal in India); chances and confidence only.
- Never use tennis-data.co.uk (their terms ban bots/AI).
- Research phases: stop after each phase for approval. Honest advice, not yes-man answers.
- Never use company accounts or the company API credit for this.

## 11. History
| Date | Change |
|---|---|
| 28 Nov 2026 | Built and went live (66.3%); odds feed; men's model on 40k matches; research phases 0-6 (`exp2.py`-`exp12.py`, details in `.planning/findings.md`) |
| 2 Dec 2026 | "Night session" redesign + animations (rally, ball drops, floodlights, scoreboard digits, card tilt) |
| 10 Dec 2026 | Used as "best AI/ML thing I built" on job forms |
| 17 Dec 2026 | Check-up; ID bug fix; women's 2014-22 history (66.3 to 66.4%); player search profiles; opens on men's; ESPN serve stats checked (none) |
