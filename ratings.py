"""Current team ratings for every sport, keyed by ESPN abbreviation so the Sheet can look them up."""
import glob
import json
import os

import numpy as np
import pandas as pd

import load
import model

D = os.path.join(os.path.dirname(__file__), "data")
NFL_ESPN = {"LA": "LAR", "WAS": "WSH"}
NHL_ESPN = {"NJD": "NJ", "LAK": "LA", "SJS": "SJ", "TBL": "TB", "UTA": "UTAH"}
MLB_ESPN = {
    "Arizona Diamondbacks": "ARI", "Athletics": "ATH", "Oakland Athletics": "ATH", "Atlanta Braves": "ATL", "Baltimore Orioles": "BAL",
    "Boston Red Sox": "BOS", "Chicago Cubs": "CHC", "Chicago White Sox": "CHW", "Cincinnati Reds": "CIN", "Cleveland Guardians": "CLE",
    "Colorado Rockies": "COL", "Detroit Tigers": "DET", "Houston Astros": "HOU", "Kansas City Royals": "KC", "Los Angeles Angels": "LAA",
    "Los Angeles Dodgers": "LAD", "Miami Marlins": "MIA", "Milwaukee Brewers": "MIL", "Minnesota Twins": "MIN", "New York Mets": "NYM",
    "New York Yankees": "NYY", "Philadelphia Phillies": "PHI", "Pittsburgh Pirates": "PIT", "San Diego Padres": "SD",
    "San Francisco Giants": "SF", "Seattle Mariners": "SEA", "St. Louis Cardinals": "STL", "Tampa Bay Rays": "TB", "Texas Rangers": "TEX",
    "Toronto Blue Jays": "TOR", "Washington Nationals": "WSH",
}


def _id_map(pattern, idcol, abbcol, namecol):
    s = pd.concat([pd.read_parquet(f, columns=[idcol, abbcol, namecol]) for f in sorted(glob.glob(os.path.join(D, pattern)))[-2:]])
    s = s.dropna().drop_duplicates(idcol, keep="last")
    return dict(zip(s[idcol].astype(str), s[abbcol])), dict(zip(s[idcol].astype(str), s[namecol]))


def team_keys(sport, teams, d):
    if sport == "NFL":
        return [NFL_ESPN.get(t, t) for t in teams], list(teams)
    if sport == "NHL":
        return [NHL_ESPN.get(t, t) for t in teams], list(teams)
    if sport == "MLB":
        nm = dict(zip(d.home, d.home_name))
        names = [nm.get(t, t) for t in teams]
        return [MLB_ESPN.get(n, "") for n in names], names
    pat = {"NBA": ("nba_sched_*.parquet", "home_id", "home_abbreviation", "home_display_name"),
           "NCAAB": ("mbb_sched_*.parquet", "home_id", "home_abbreviation", "home_display_name"),
           "NCAAF": ("cfb_sched_*.parquet", "home_id", "home_abbreviation", "home_team")}[sport]
    ab, nm = _id_map(*pat)
    return [ab.get(t, "") for t in teams], [nm.get(t, t) for t in teams]


def current(sport, asof=None, backtest=None):
    d = load.load(sport)
    asof = pd.Timestamp(asof or pd.Timestamp.now().normalize())
    prm = model.PARAMS[sport]
    r = model.fit(d, asof, prm["half_life"], prm["alpha"], prm["window"], prm.get("min_games", 6))
    recent = d[(d.date < asof) & (d.date >= asof - pd.Timedelta(days=200))]
    active = set(recent.home) | set(recent.away)
    teams = [t for t in r["teams"] if t in active] or list(r["teams"])
    abbr, names = team_keys(sport, teams, d)
    rows = pd.DataFrame({"sport": sport, "team": names, "abbr": abbr,
                         "off": [r["off"][t] for t in teams], "def": [r["dfn"][t] for t in teams]})
    rows["net"] = rows["off"] + rows["def"]
    rows = rows[rows.abbr.astype(str).ne("")].sort_values("net", ascending=False)
    rows = rows.drop_duplicates("abbr")  # NCAAB/NCAAF: keep the D1/FBS team if two share an abbreviation
    rows["rank"] = np.arange(1, len(rows) + 1)
    bt = backtest or {}
    meta = dict(sport=sport, mu=float(r["mu"]), hfa=float(r["hfa"]), sigma_margin=bt.get("sigma_margin"),
                sigma_total=bt.get("sigma_total"), w_margin=bt.get("blend_weight_margin"), w_total=bt.get("blend_weight_total"),
                asof=str(asof.date()))
    return rows, meta
