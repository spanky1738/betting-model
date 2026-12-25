"""Load multi-year game results + closing lines into one common frame per sport.

Columns: sport, season, date, home, away, neutral, hs, as_ (scores), mkt_margin (expected home margin
implied by the closing spread, + = home favored), mkt_total, playoff
"""
import glob
import os
import sqlite3

import numpy as np
import pandas as pd

D = os.path.join(os.path.dirname(__file__), "data")


def _cat(pattern):
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(D, pattern)))], ignore_index=True)


def nfl():
    g = pd.read_csv(os.path.join(D, "nfl_games.csv"))
    out = pd.DataFrame({
        "season": g.season, "date": pd.to_datetime(g.gameday), "home": g.home_team, "away": g.away_team,
        "neutral": g.location.eq("Neutral"), "hs": g.home_score, "as_": g.away_score,
        "mkt_margin": g.spread_line, "mkt_total": g.total_line, "playoff": g.game_type.ne("REG"),
        "game_id": g.game_id,
    })
    # team relocations -> one franchise id
    ren = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    out["home"] = out.home.replace(ren)
    out["away"] = out.away.replace(ren)
    return out


def cfb():
    s = _cat("cfb_sched_*.parquet")
    b = _cat("cfb_bet_*.parquet")[["game_id", "home_team_spread", "over_under"]].drop_duplicates("game_id")
    s = s.merge(b, on="game_id", how="left")
    return pd.DataFrame({
        "season": s.season, "date": pd.to_datetime(s.start_date, utc=True, format="ISO8601").dt.tz_convert("US/Eastern").dt.tz_localize(None).dt.normalize(),
        "home": s.home_id.astype(str), "away": s.away_id.astype(str), "neutral": s.neutral_site.fillna(False).astype(bool),
        "hs": s.home_points, "as_": s.away_points, "mkt_margin": -s.home_team_spread, "mkt_total": s.over_under,
        "playoff": s.season_type.astype(str).ne("regular"), "game_id": s.game_id.astype(str),
        "home_name": s.home_team, "away_name": s.away_team,
    })


def _espn_hoops(pattern):
    s = _cat(pattern)
    s = s[s.status_type_completed.fillna(False).astype(bool) | s.home_score.isna()]
    dt = pd.to_datetime(s.date, utc=True, format="ISO8601").dt.tz_convert("US/Eastern").dt.tz_localize(None)
    return pd.DataFrame({
        "season": s.season, "date": dt.dt.normalize(), "home": s.home_id.astype(str), "away": s.away_id.astype(str),
        "neutral": s.neutral_site.fillna(False).astype(bool),
        "hs": pd.to_numeric(s.home_score, errors="coerce"), "as_": pd.to_numeric(s.away_score, errors="coerce"),
        "playoff": s.season_type.ne(2), "game_id": s.game_id.astype(str),
        "home_name": s.home_display_name, "away_name": s.away_display_name, "type": s.season_type,
    })


def nba():
    s = _espn_hoops("nba_sched_*.parquet")
    s = s[s.type.isin([2, 3])]  # regular + playoffs (drop preseason / all-star)
    # closing lines 2007-08 .. present (kyleskom/NBA-Machine-Learning-Sports-Betting, sourced from SBR)
    con = sqlite3.connect(os.path.join(D, "nba_odds.sqlite"))
    tabs = [r[0] for r in con.execute("select name from sqlite_master where type='table'") if r[0].startswith("odds_") or r[0][:4].isdigit()]
    o = pd.concat([pd.read_sql(f'select * from "{t}"', con) for t in tabs], ignore_index=True)
    o["date"] = pd.to_datetime(o.Date, errors="coerce").dt.normalize()
    o = o.dropna(subset=["date"]).drop_duplicates(["date", "Home"], keep="last")
    o["Home"] = o.Home.replace({"LA Clippers": "Los Angeles Clippers"})
    s["home_name"] = s.home_name.replace({"LA Clippers": "Los Angeles Clippers"})
    # tables mix sign conventions; use the moneyline to decide who is favored
    ml = pd.to_numeric(o.get("ML_Home"), errors="coerce")
    sp = pd.to_numeric(o.Spread, errors="coerce").abs()
    o["Spread"] = np.where(ml < 0, sp, np.where(ml > 0, -sp, np.nan))
    s = s.merge(o[["date", "Home", "OU", "Spread"]], left_on=["date", "home_name"], right_on=["date", "Home"], how="left")
    # spread sign check is done in backtest (must correlate positively with actual margin)
    s["mkt_margin"] = pd.to_numeric(s.Spread, errors="coerce")
    s["mkt_total"] = pd.to_numeric(s.OU, errors="coerce")
    return s.drop(columns=["Home", "OU", "Spread", "type"])


def ncaab():
    s = _espn_hoops("mbb_sched_*.parquet")
    s = s[s.type.isin([2, 3])]
    s["mkt_margin"] = np.nan
    s["mkt_total"] = np.nan
    return s.drop(columns=["type"])


def nhl():
    s = _cat("nhl_sched_*.parquet")
    s = s[s.game_type.isin(["R", "P"])]
    return pd.DataFrame({
        "season": s.season, "date": pd.to_datetime(s.game_date), "home": s.home_team_abbr, "away": s.away_team_abbr,
        "neutral": False, "hs": pd.to_numeric(s.home_score, errors="coerce"), "as_": pd.to_numeric(s.away_score, errors="coerce"),
        "mkt_margin": np.nan, "mkt_total": np.nan, "playoff": s.game_type.eq("P"), "game_id": s.game_id.astype(str),
    }).replace({"home": {"ARI": "UTA"}, "away": {"ARI": "UTA"}})


def mlb():
    s = _cat("mlb_sched_*.parquet")
    s = s[s.game_type.isin(["R", "F", "D", "L", "W"]) & s.abstract_state.eq("Final")]
    return pd.DataFrame({
        "season": s.season, "date": pd.to_datetime(s.game_date), "home": s.home_team_id.astype(str), "away": s.away_team_id.astype(str),
        "neutral": False, "hs": s.home_score, "as_": s.away_score, "mkt_margin": np.nan, "mkt_total": np.nan,
        "playoff": s.game_type.ne("R"), "game_id": s.game_pk.astype(str), "home_name": s.home_team_name, "away_name": s.away_team_name,
    })


LOADERS = {"NFL": nfl, "NCAAF": cfb, "NBA": nba, "NCAAB": ncaab, "NHL": nhl, "MLB": mlb}


def load(sport):
    d = LOADERS[sport]()
    d["sport"] = sport
    d = d.dropna(subset=["date", "home", "away"]).sort_values("date").reset_index(drop=True)
    return d
