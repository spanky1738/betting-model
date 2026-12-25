"""Walk-forward team rating model (offense/defense points model with home edge).

For every game, each team's points = mu + home_edge*is_home + off[team] - def[opp].
Fitted by recency-weighted ridge regression on all games before the prediction date (no look-ahead).
Projected margin = home pts - away pts; projected total = home pts + away pts.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

# tuned per sport (see tune.py); half_life in days, alpha = ridge shrink, window = days of history used
PARAMS = {
    "NFL":   dict(half_life=200, alpha=8.0, window=730, step=7),
    "NCAAF": dict(half_life=250, alpha=1.0, window=600, step=7),
    "NBA":   dict(half_life=45,  alpha=4.0, window=500, step=3),
    "NCAAB": dict(half_life=70,  alpha=1.0, window=450, step=3, min_games=10),
    "NHL":   dict(half_life=300, alpha=15.0, window=500, step=3),
    "MLB":   dict(half_life=180, alpha=30.0, window=500, step=3),
}


def _design(g, teams):
    n = len(g)
    idx = {t: i for i, t in enumerate(teams)}
    T = len(teams)
    hi = g.home.map(idx).values
    ai = g.away.map(idx).values
    home_flag = (~g.neutral.values).astype(float)
    rows = np.arange(2 * n)
    # columns: [0:T) offense, [T:2T) defense, 2T home edge
    off = np.concatenate([hi, ai])
    dfn = np.concatenate([ai, hi]) + T
    data = np.concatenate([np.ones(2 * n), -np.ones(2 * n)])
    X = sparse.csr_matrix((data, (np.concatenate([rows, rows]), np.concatenate([off, dfn]))), shape=(2 * n, 2 * T + 1))
    hcol = sparse.csr_matrix((np.concatenate([home_flag, np.zeros(n)]), (rows, np.full(2 * n, 2 * T))), shape=(2 * n, 2 * T + 1))
    return (X + hcol).tocsr()


def fit(hist, asof, half_life, alpha, window, min_games=6):
    h = hist[(hist.date < asof) & (hist.date >= asof - pd.Timedelta(days=window))].dropna(subset=["hs", "as_"])
    # drop teams with too few games in the window (e.g. non-D1 / FCS one-off opponents) so they can't distort home edge
    for _ in range(3):
        cnt = pd.concat([h.home, h.away]).value_counts()
        ok = cnt[cnt >= min_games].index
        h = h[h.home.isin(ok) & h.away.isin(ok)]
    if len(h) < 30:
        return None
    teams = pd.Index(pd.unique(pd.concat([h.home, h.away])))
    X = _design(h, teams)
    y = np.concatenate([h.hs.values, h.as_.values]).astype(float)
    age = (asof - h.date).dt.days.values
    w = np.tile(0.5 ** (age / half_life), 2)
    m = Ridge(alpha=alpha, fit_intercept=True, solver="auto")
    m.fit(X, y, sample_weight=w)
    T = len(teams)
    return dict(teams=teams, off=pd.Series(m.coef_[:T], teams), dfn=pd.Series(m.coef_[T:2 * T], teams),
                hfa=m.coef_[2 * T], mu=m.intercept_)


def predict(r, g):
    off = g.home.map(r["off"]).fillna(0).values, g.away.map(r["off"]).fillna(0).values
    dfn = g.home.map(r["dfn"]).fillna(0).values, g.away.map(r["dfn"]).fillna(0).values
    h = (~g.neutral.values).astype(float) * r["hfa"]
    hp = r["mu"] + h + off[0] - dfn[1]
    ap = r["mu"] + off[1] - dfn[0]
    return hp, ap


def walk_forward(d, start_season, half_life, alpha, window, step, min_games=6, **_):
    """Predict every game from start_season on, refitting every `step` days on prior games only."""
    g = d[d.season >= start_season].copy()
    out = []
    dates = pd.Series(sorted(g.date.unique()))
    i = 0
    while i < len(dates):
        asof = dates[i]
        block_end = asof + pd.Timedelta(days=step)
        blk = g[(g.date >= asof) & (g.date < block_end)]
        r = fit(d, asof, half_life, alpha, window, min_games)
        if r is not None and len(blk):
            hp, ap = predict(r, blk)
            out.append(blk.assign(p_home=hp, p_away=ap))
        i = dates.searchsorted(block_end)
    p = pd.concat(out)
    p["p_margin"] = p.p_home - p.p_away
    p["p_total"] = p.p_home + p.p_away
    return p
