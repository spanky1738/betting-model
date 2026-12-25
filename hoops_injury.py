"""Missing-player impact for NBA / NCAAB: value of rotation players who sit, measured from box scores."""
import glob, os
import numpy as np, pandas as pd
D = os.path.join(os.path.dirname(__file__), "data")

def box(sport):
    pat = "nba_pbox_*.parquet" if sport == "NBA" else "mbb_pbox_*.parquet"
    cols = ["game_id","game_date","athlete_id","athlete_display_name","team_id","team_abbreviation","minutes","points","rebounds","assists","steals","blocks","turnovers","plus_minus","did_not_play"]
    fs = sorted(glob.glob(os.path.join(D, pat)))
    b = pd.concat([pd.read_parquet(f, columns=[c for c in cols if c in pd.read_parquet(f).columns]) for f in fs])
    b["date"] = pd.to_datetime(b.game_date); b["game_id"] = b.game_id.astype(str); b["team_id"] = b.team_id.astype(str)
    for c in ["minutes","points","rebounds","assists","steals","blocks","turnovers"]:
        b[c] = pd.to_numeric(b[c], errors="coerce").fillna(0)
    b["played"] = (~b.did_not_play.fillna(False).astype(bool)) & (b.minutes > 0)
    # simple per-game production value (points-scale): pts + 0.4*reb + 0.7*ast + stl + blk - tov
    b["prod"] = b.points + 0.4 * b.rebounds + 0.7 * b.assists + b.steals + b.blocks - b.turnovers
    return b.sort_values("date")

def player_values(b, asof, n=15):
    """per player, last n games played before asof (current team): avg minutes and production per minute above team-replacement."""
    h = b[(b.date < asof) & b.played]
    h = h.groupby("athlete_id").tail(n)
    a = h.groupby("athlete_id").agg(name=("athlete_display_name","last"), team=("team_id","last"), abbr=("team_abbreviation","last"),
                                    mpg=("minutes","mean"), prod=("prod","mean"), mins=("minutes","sum"), last=("date","max"), gp=("minutes","size"))
    a["ppm"] = a["prod"] / a.mins.clip(lower=1) * a.gp
    repl = 0.45  # replacement-level production per minute (bench filler)
    a["value"] = (a.ppm - repl).clip(lower=0) * a.mpg   # production above replacement over his usual minutes
    return a

def missing_by_game(b, games, sport):
    """for each game/team: sum of value of rotation players (mpg>=20) active in last 10 days but not playing today."""
    out = []
    for dt, blk in games.groupby("date"):
        v = player_values(b, dt)
        rot = v[(v.mpg >= (20 if sport == "NBA" else 22)) & ((dt - v["last"]).dt.days <= 10)]
        today = b[b.date == dt]
        played = set(today[today.played].athlete_id)
        for r in blk.itertuples():
            row = {"game_id": r.game_id}
            for side, team in [("h", r.home), ("a", r.away)]:
                mine = rot[rot.team == team]
                row[side + "_miss"] = float(mine[~mine.index.isin(played)].value.sum()) if team in set(today.team_id) else np.nan
            out.append(row)
    return pd.DataFrame(out)
