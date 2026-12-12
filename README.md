# Match Predictions (football + NBA)

Free-data prediction site. Run `./run.sh`, open http://localhost:8000. Run `./update.sh` daily (or press **Refresh**).

## How it works
- **Football** (22 leagues from football-data.co.uk, ~5 seasons): a time-weighted Dixon-Coles goals model rates every team's
  attack/defence, then a second stage adds recent form, rest days, head-to-head and (when available) bookmaker odds.
  Probabilities for 14 markets (1X2, double chance, over/under 1.5/2.5/3.5, BTTS). The "pick" is the market with the biggest
  lift over its normal base rate among those with 60%+ probability (tiers: lean 60-70, solid 70-80, strong 80+).
- **NBA** (ESPN public scoreboard, 4+ seasons): points-based team ratings + rest/back-to-back, form, head-to-head. Win picks only.
  **Over/under:** real closing totals for all ~5,600 games come from ESPN's core odds API (`data/nba_lines.json`). Backtest: our ratings do
  NOT beat the bookmaker's line (lean right 48%), so picks use a *safer alternative line* (65%+ likely) on the side our ratings lean, with
  probabilities taken from the historical (actual total - line) distribution. Calibrated (68.8% said / 68.2% hit) but priced fairly, so no edge.
  Handicap (spread) probabilities are shown but not backtested.

## Live record (won / lost marking)
- Every pick is logged to `data/prediction_log.json` **before kick-off** (matches already started are never logged late) and is frozen after that.
- On each refresh, finished matches are graded automatically: ✓ WON / ✗ LOST with the full-time score; no result after 10 days = void (not counted).
- The server refreshes both sports every 3 hours by itself (`AUTO_UPDATE_HOURS=0` turns it off). Football results arrive when football-data.co.uk
  publishes them (usually within a day); NBA results arrive the same day.

## Backtest findings (out of sample, see the Track record panel)
- Football picks hit 72% overall (lean 65, solid 76, strong 82) and the stated probabilities matched reality.
- Football 1X2 winner accuracy ~51%, same as the bookmaker. Form/h2h add very little on top of the goals model.
- Betting where the model disagrees with the bookmaker lost 11-16% of stakes, so there is no "value bets" feature.
- NBA winner accuracy 67% (home-always: 55%). Top tier ran ~3 points optimistic.
- NBA totals: bookmaker line beats our ratings (MAE 14.45 vs 15.27); over/under alt-line picks are calibrated but offer no edge.

## Files
- `backend/data.py` football data download/load · `model.py` Dixon-Coles · `features.py` form/h2h · `backtest.py` walk-forward
- `backend/tracker.py` locks picks + marks won/lost · `backend/stage2.py` second stage + evaluation · `predict.py` daily football pipeline · `nba.py` full NBA pipeline · `app.py` server
- `frontend/index.html` the site · `data/` caches and generated JSON
- Backtest check on its own: `cd backend && ../.venv/bin/python stage2.py`
