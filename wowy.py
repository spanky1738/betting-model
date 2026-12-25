"""With-or-without-you (WOWY): how a player's minutes and DK production per minute change
in games a specific teammate missed. Game-level, same team only, recency weighted, shrunk by sample size."""
import numpy as np, pandas as pd

def load_box(files=("data/nba_pbox_2026.parquet", "data/nba_pbox_2027.parquet")):
    b = pd.concat([pd.read_parquet(f) for f in files])
    b = b.dropna(subset=["athlete_id"])
    b["date"] = pd.to_datetime(b.game_date)
    b["pid"] = b.athlete_id.astype(int).astype(str)
    b["minutes"] = pd.to_numeric(b.minutes, errors="coerce").fillna(0)
    for c in ["points", "rebounds", "assists", "three_point_field_goals_made", "steals", "blocks", "turnovers",
              "field_goals_attempted", "free_throws_attempted"]:
        b[c] = pd.to_numeric(b[c], errors="coerce").fillna(0)
    b["dk"] = (b.points + 0.5 * b.three_point_field_goals_made + 1.25 * b.rebounds + 1.5 * b.assists
               + 2 * b.steals + 2 * b.blocks - 0.5 * b.turnovers)
    b["usg"] = b.field_goals_attempted + 0.44 * b.free_throws_attempted + b.turnovers
    b["played"] = (~b.did_not_play.fillna(False).astype(bool)) & (b.minutes > 0)
    b["team"] = b.team_abbreviation
    return b[["game_id", "date", "team", "pid", "athlete_display_name", "minutes", "dk", "usg", "played", "points", "rebounds", "assists"]]

class WOWY:
    def __init__(self, box, hl_days=90, k_min=6, k_rate=12, min_without=2, min_with=5):
        self.b = box[box.played].copy()
        self.hl, self.k_min, self.k_rate, self.min_without, self.min_with = hl_days, k_min, k_rate, min_without, min_with
        self.games = box.groupby(["team", "game_id"]).date.first().reset_index()
        self.played_sets = self.b.groupby(["team", "game_id"]).pid.apply(set).to_dict()

    def pair(self, team, x, y, asof):
        """Shrunk change in X's minutes and DK/min when Y is out. Returns (dmin, drate, n_without, n_with)."""
        bx = self.b[(self.b.team == team) & (self.b.pid == x) & (self.b.date < asof)]
        by = self.b[(self.b.team == team) & (self.b.pid == y) & (self.b.date < asof)]
        if bx.empty or by.empty:
            return 0.0, 0.0, 0, 0
        lo, hi = by.date.min(), by.date.max()  # Y's tenure on this team
        bx = bx[(bx.date >= lo)]  # only games during Y's tenure with this team
        ysets = set(by.game_id)
        w = 0.5 ** ((asof - bx.date).dt.days / self.hl)
        with_y = bx.game_id.isin(ysets)
        nw, nwo = int(with_y.sum()), int((~with_y).sum())
        if nwo < self.min_without or nw < self.min_with:
            return 0.0, 0.0, nwo, nw
        def wm(mask, col):
            return np.average(bx.loc[mask, col], weights=w[mask])
        def rate(mask):
            return (bx.loc[mask, "dk"] * w[mask]).sum() / max((bx.loc[mask, "minutes"] * w[mask]).sum(), 1)
        dmin = wm(~with_y, "minutes") - wm(with_y, "minutes")
        drate = rate(~with_y) - rate(with_y)
        dmin *= nwo / (nwo + self.k_min)
        drate *= nwo / (nwo + self.k_rate)
        return dmin, drate, nwo, nw

    def adjust(self, team_proj, out_ids, team, asof, fallback=0.5, max_min=40.0):
        """team_proj: rows with Player ID, MIN, DK. Returns adjusted copy without out players (adds dMIN, dRATE, WOWY n)."""
        t = team_proj[~team_proj["Player ID"].isin(out_ids)].copy()
        out = team_proj[team_proj["Player ID"].isin(out_ids)]
        if out.empty or t.empty:
            return t
        rate0 = t.DK / t.MIN.clip(lower=1)
        dmin = np.zeros(len(t)); drate = np.zeros(len(t)); nmin = np.zeros(len(t))
        for _, y in out.iterrows():
            gen = fallback * y.MIN * t.MIN.clip(lower=1) / t.MIN.clip(lower=1).sum()
            for i, x in enumerate(t["Player ID"]):
                dm, dr, nwo, nw = self.pair(team, x, y["Player ID"], asof)
                if nwo >= self.min_without and nw >= self.min_with:
                    dmin[i] += dm; drate[i] += dr; nmin[i] = max(nmin[i], nwo)
                else:
                    dmin[i] += gen.iloc[i]
        new_min = np.clip(t.MIN.values + dmin, 0, max_min)
        new_rate = np.clip(rate0.values + drate, 0.2, None)
        t["dMIN"] = new_min - t.MIN.values; t["dRATE"] = drate; t["WOWY n"] = nmin
        scale = new_min / t.MIN.clip(lower=1).values
        for s in ["PTS", "REB", "AST", "3PM", "STL", "BLK", "TOV", "PRA"]:
            if s in t: t[s] = t[s] * scale * (new_rate / rate0.values) ** (1 if s in ("PTS", "AST", "3PM", "PRA") else 0)
        t["MIN"] = new_min
        t["DK"] = new_min * new_rate
        return t
