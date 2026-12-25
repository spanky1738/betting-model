"""NFL starting-QB values: shrunk, recency-weighted EPA per dropback; adjustment vs the team's usual QB."""
import glob, os
import numpy as np, pandas as pd
D = os.path.join(os.path.dirname(__file__), "data")
REN = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

def qb_games():
    out = []
    for f in sorted(glob.glob(os.path.join(D, "pbp_*.parquet"))):
        p = pd.read_parquet(f, columns=["game_id", "season", "game_date", "posteam", "passer_player_id", "passer_player_name", "qb_dropback", "qb_epa", "wp"])
        p = p[(p.qb_dropback == 1) & p.passer_player_id.notna() & p.qb_epa.notna()]
        g = p.groupby(["game_id", "season", "game_date", "posteam", "passer_player_id", "passer_player_name"]).agg(db=("qb_epa", "size"), epa=("qb_epa", "sum")).reset_index()
        out.append(g)
    g = pd.concat(out)
    g["posteam"] = g.posteam.replace(REN)
    g["date"] = pd.to_datetime(g.game_date)
    return g.sort_values("date")

def qb_value(g, asof, hl=12, prior_db=250, prior_epa=-0.05):
    """EPA/dropback per QB using games before asof, recency-weighted by game, shrunk toward a replacement-level prior."""
    h = g[g.date < asof].copy()
    h["k"] = h.groupby("passer_player_id").cumcount(ascending=False)
    w = 0.5 ** (h.k / hl)
    h["wdb"] = h.db * w
    h["wepa"] = h.epa * w
    a = h.groupby("passer_player_id").agg(wdb=("wdb", "sum"), wepa=("wepa", "sum"), db=("db", "sum"), name=("passer_player_name", "last"),
                                             last=("date", "max"), team=("posteam", "last")).reset_index()
    a["val"] = (a.wepa + prior_epa * prior_db) / (a.wdb + prior_db)
    return a

def starters(g):
    """starting QB per team-game = QB with most dropbacks."""
    return g.sort_values("db", ascending=False).drop_duplicates(["game_id", "posteam"])
