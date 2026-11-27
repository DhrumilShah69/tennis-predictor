# Findings (28 Nov 2026)
- Jeff Sackmann tennis_atp/wta GitHub repos: 404, gone.
- tennis-data.co.uk hides its xlsx under an obfuscated path: treat as "don't scrape", not used.
- Sofascore API: 403 for scripts.
- ESPN site.api scoreboard works, no key. One call with ?dates=YYYYMMDD returns EVERY match of each event running that day (whole draw incl. qualifying), so stepping 3 days is enough. No surface field: mapped by name in predictor.py SURFACES.
- ESPN only covers ATP/WTA tour + Slams (+ some 125s). No Challengers/ITF/UTR. Those need a paid API (api-tennis.com, Sportradar).
- 29 Nov 2026: no tour matches (off-season). Next: Next Gen Finals 8 Dec, then late-Dec season start.
- Open-Meteo: archive + forecast + geocoding free, no key.
- 28 Nov: experiment 6 (history from 2019, 60k matches) = 66.2%, Brier 0.2120 vs 66.3%/0.2116 from 2023. No gain, not shipped. START stays 2023.
