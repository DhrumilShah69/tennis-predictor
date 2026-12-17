# Tennis Match Predictor

Predicts the winner of ATP and WTA matches. Live: **https://tennis-predictor-72u.pages.dev**

- **66.4% accuracy**, checked on 28,000+ matches (Jan 2024 to Dec 2026), each predicted using only matches played before it
- **Honest confidence:** when it says 75%, the pick wins about 74% of the time; plain Elo alone gets 64.6%
- **Runs itself:** a GitHub Action fetches new results every 6 hours, retrains, re-predicts and redeploys the site

## How it works

1. **Data:** about 84,000 ATP and WTA singles matches since 2014 from ESPN public data, cached in `cache/` and `cache_old/`.
2. **Ratings:** Elo overall and per surface, weighted by margin of victory, updated match by match.
3. **Features:** 26 factors per match (Elo gaps, form, best-of-5 record, tiebreaks, fatigue and rest, rust, experience, age, qualifier status).
4. **Model:** logistic regression, one for men and one for women. In my tests it beat boosted trees on held-out data, and it stays well calibrated.
5. **Safety check:** a new model is only used if it beats the current one on recent held-out matches.
6. **Site:** `predictor.py` writes `site/index.html` and player profiles; Cloudflare Pages serves the `site/` folder.

## What I tested (experiments `exp2.py` to `exp13.py`)

| Idea | Result |
|---|---|
| Logistic regression vs gradient boosting | Logistic regression won on held-out log loss |
| Women's 2014-2022 history + same training as men | Kept: women's accuracy 66.6% to 66.9% |
| Fix player-ID collisions between tours | Kept: data correctness fix |
| More or less regularisation, recency weighting, Grand Slam weighting | No reliable gain, dropped |

Error analysis: about the same on all surfaces; strongest at Grand Slams (68%); weakest from quarter-finals on (64%) and for players with little history.

**Next:** bookmaker odds as a feature, the only change likely to add several points.

## Run it

```
pip install -r requirements.txt
python predictor.py
```

Built by [Dhrumil Shah](https://dhrumilportfolio.pages.dev).
