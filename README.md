# betting-model

Spank's sports betting + DFS model. Feeds the Claude Sheet "Betting & DFS tracker".

## Daily rebuild
```
pip install -r requirements.txt
python3 refresh.py          # downloads data (nflverse, sportsdataverse, kyleskom) -> out/ratings, model, players, goalies, pitchers, qbs, impact
python3 dfs_refresh.py      # -> out/dfsref.csv, out/wowy.csv
```
Or `bash run_daily.sh`.

## Pieces
- `load.py`, `model.py`, `ratings.py`: recency-weighted ridge team ratings (NFL, NCAAF, NBA, NCAAB, NHL, MLB)
- `backtest.py`, `tune.py`, `factors.py`, `nba_factors.py`: walk-forward backtests vs closing lines, factor tests
- `nfl_qb.py`: starting-QB value; `hoops_injury.py`: NBA player-out impact
- `players.py`: per-game player projections (mean/SD) incl. DK points
- `wowy.py`, `nba_minutes.py`: NBA minutes redistribution when teammates sit (with-or-without-you)
- `optimizer.py`: DraftKings classic + showdown lineup optimizer (PuLP)

Backtest results are recorded in the sheet's Model tab.
