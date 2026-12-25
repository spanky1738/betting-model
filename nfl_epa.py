"""NFL EPA layer: opponent-adjusted, recency-weighted EPA/play ratings from nflverse play-by-play.

Builds per team-game offensive EPA/play and success rate (competitive-game plays only), fits walk-forward
ridge ratings like model.py, then maps projected EPA edge to points with a regression fitted on training
seasons only.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

D = os.path.join(os.path.dirname(__file__), "data")
COLS = ["game_id", "season", "week", "game_date", "posteam", "defteam", "home_team", "play_type", "epa", "success", "wp", "pass", "rush"]
REN = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


def team_games():
    out = []
    for f in sorted(glob.glob(os.path.join(D, "pbp_*.parquet"))):
        p = pd.read_parquet(f, columns=COLS)
        p = p[p.play_type.isin(["pass", "run"]) & p.epa.notna() & p.wp.between(0.05, 0.95)]
        g = p.groupby(["game_id", "season", "game_date", "posteam", "defteam", "home_team"]).agg(
            epa=("epa", "mean"), sr=("success", "mean"), plays=("epa", "size"),
            pass_epa=("epa", lambda s: s[p.loc[s.index, "pass"] == 1].mean())).reset_index()
        out.append(g)
    t = pd.concat(out, ignore_index=True)
    for c in ["posteam", "defteam", "home_team"]:
        t[c] = t[c].replace(REN)
    t["date"] = pd.to_datetime(t.game_date)
    t["is_home"] = (t.posteam == t.home_team).astype(float)
    return t


def fit_epa(t, asof, half_life=180, alpha=6.0, window=730, col="epa"):
    h = t[(t.date < asof) & (t.date >= asof - pd.Timedelta(days=window))]
    if len(h) < 60:
        return None
    teams = pd.Index(pd.unique(pd.concat([h.posteam, h.defteam])))
    idx = {x: i for i, x in enumerate(teams)}
    T = len(teams)
    n = len(h)
    r = np.arange(n)
    X = sparse.csr_matrix((np.r_[np.ones(n), -np.ones(n), h.is_home.values],
                           (np.r_[r, r, r], np.r_[h.posteam.map(idx).values, h.defteam.map(idx).values + T, np.full(n, 2 * T)])),
                          shape=(n, 2 * T + 1))
    w = 0.5 ** ((asof - h.date).dt.days.values / half_life) * np.sqrt(h.plays.values)
    m = Ridge(alpha=alpha).fit(X, h[col].values, sample_weight=w)
    return pd.Series(m.coef_[:T], teams), pd.Series(m.coef_[T:2 * T], teams), m.coef_[2 * T]


def add_epa_features(preds, t, **kw):
    """preds: NFL walk-forward predictions (from model.walk_forward). Adds epa_edge (home minus away projected net EPA/play)."""
    preds = preds.copy()
    preds["epa_edge"] = np.nan
    preds["sr_edge"] = np.nan
    for asof, blk in preds.groupby(pd.Grouper(key="date", freq="7D")):
        if blk.empty:
            continue
        a = blk.date.min()
        r1 = fit_epa(t, a, col="epa", **kw)
        r2 = fit_epa(t, a, col="sr", **kw)
        if r1 is None:
            continue
        for (off, dfn, hfa), name in [(r1, "epa_edge"), (r2, "sr_edge")]:
            h_net = blk.home.map(off).fillna(0) - blk.away.map(dfn).fillna(0)
            a_net = blk.away.map(off).fillna(0) - blk.home.map(dfn).fillna(0)
            preds.loc[blk.index, name] = (h_net - a_net + np.where(blk.neutral, 0, hfa)).values
    return preds
