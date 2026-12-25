"""Build DFS reference tables after refresh.py: out/dfsref.csv (DK proj/SD/MIN by Sport|name, kicker averages,
NFL team avg points) and out/wowy.csv (NBA with-or-without-you minutes changes)."""
import os, re, sys, numpy as np, pandas as pd
import wowy
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out"); DATA = os.path.join(HERE, "data")

def nk(s):
    s = re.sub(r"[^a-z ]", "", str(s).lower().replace("-", " "))
    for suf in (" jr", " sr", " iii", " ii"):
        s = s.replace(suf, "")
    return s.strip()

def season_now(asof):
    return asof.year if asof.month >= 8 else asof.year - 1

def kickers(asof):
    yrs = [season_now(asof) - 1, season_now(asof)]
    p = pd.concat([pd.read_parquet(os.path.join(DATA, f"nfl_pweek_{y}.parquet")) for y in yrs if os.path.exists(os.path.join(DATA, f"nfl_pweek_{y}.parquet"))])
    k = p[p.position.eq("K")].copy()
    for c in ["fg_made_0_19", "fg_made_20_29", "fg_made_30_39", "fg_made_40_49", "fg_made_50_59", "fg_made_60_", "fg_missed", "pat_made", "pat_missed"]:
        k[c] = pd.to_numeric(k[c], errors="coerce").fillna(0)
    k["dk"] = (3 * (k.fg_made_0_19 + k.fg_made_20_29 + k.fg_made_30_39) + 4 * k.fg_made_40_49
               + 5 * (k.fg_made_50_59 + k.fg_made_60_) + k.pat_made - k.fg_missed - k.pat_missed)
    k = k.sort_values(["season", "week"])
    g = k.groupby("player_display_name").agg(team=("team", "last"), dk=("dk", lambda s: s.ewm(halflife=8).mean().iloc[-1]), n=("dk", "size")).reset_index()
    g = g[g.n >= 3]
    return pd.DataFrame({"Key": "NFL|" + g.player_display_name.map(nk), "Sport": "NFL", "Player": g.player_display_name,
                         "Team": g.team, "Pos": "K", "DK proj": g.dk.round(2), "DK SD": 4.7, "MIN": ""})

def team_avg(asof):
    g = pd.read_csv(os.path.join(DATA, "nfl_games.csv"))
    g = g[(g.season == season_now(asof))].dropna(subset=["home_score"])
    L = pd.concat([g[["home_team", "home_score"]].set_axis(["t", "p"], axis=1), g[["away_team", "away_score"]].set_axis(["t", "p"], axis=1)])
    ta = L.groupby("t").p.mean().round(2)
    return pd.DataFrame({"Key": "NFL|_team|" + ta.index.map(lambda t: {"LA": "LAR", "WAS": "WSH"}.get(t, t)), "Sport": "NFL",
                         "Player": "_team avg pts", "Team": ta.index, "Pos": "", "DK proj": ta.values, "DK SD": "", "MIN": ""})

def dfsref(asof):
    p = pd.read_csv(os.path.join(OUT, "players.csv"))
    p["Pos"] = p.Pos.astype(str).str.replace(r" \(nan\)", "", regex=True)
    rows = []
    for sp in ["NFL", "NBA"]:
        q = p[(p.Sport == sp) & p.Stat.isin(["DK", "MIN"])].pivot_table(index=["Player", "Team", "Pos"], columns="Stat", values=["Proj", "SD"], aggfunc="first")
        q.columns = [f"{a}_{b}" for a, b in q.columns]; q = q.reset_index()
        for _, r in q.iterrows():
            if pd.isna(r.get("Proj_DK")): continue
            rows.append([f"{sp}|{nk(r.Player)}", sp, r.Player, r.Team, r.Pos, round(r.Proj_DK, 2), round(r.SD_DK, 2),
                         round(r.get("Proj_MIN", np.nan), 1) if sp == "NBA" else ""])
    ref = pd.DataFrame(rows, columns=["Key", "Sport", "Player", "Team", "Pos", "DK proj", "DK SD", "MIN"]).drop_duplicates("Key")
    kk = kickers(asof)
    ref = pd.concat([ref[~ref.Key.isin(kk.Key)], kk, team_avg(asof)])
    ref["Team"] = ref.Team.replace({"LA": "LAR", "WAS": "WSH"})
    ref.to_csv(os.path.join(OUT, "dfsref.csv"), index=False)
    return len(ref)

def wowy_table(asof):
    y = season_now(asof) + 1  # sportsdataverse NBA file year = season end year
    files = [os.path.join(DATA, f"nba_pbox_{y-1}.parquet"), os.path.join(DATA, f"nba_pbox_{y}.parquet")]
    box = wowy.load_box([f for f in files if os.path.exists(f)])
    W = wowy.WOWY(box, hl_days=180, k_min=10, k_rate=20)
    pl = box[box.played & (box.date >= pd.Timestamp(asof.year if asof.month >= 8 else asof.year - 1, 10, 1))]
    last = pl.sort_values("date").groupby("pid").agg(team=("team", "last"), name=("athlete_display_name", "last"),
                                                     mpg=("minutes", "mean"), gp=("game_id", "nunique")).reset_index()
    last = last[last.gp >= 3]
    rows = []
    for team, g in last.groupby("team"):
        for _, x in g.iterrows():
            for _, yy in g[g.mpg >= 15].iterrows():
                if x.pid == yy.pid: continue
                dm, dr, nwo, nw = W.pair(team, x.pid, yy.pid, asof)
                if nwo >= 2 and nw >= 5 and abs(dm) >= 0.3:
                    rows.append([f"NBA|{team}|{nk(x['name'])}|{nk(yy['name'])}", team, x["name"], yy["name"], round(dm, 2), nwo, nw])
    T = pd.DataFrame(rows, columns=["Key", "Team", "Player", "When out", "Min change (shrunk)", "Games without", "Games with"])
    T.to_csv(os.path.join(OUT, "wowy.csv"), index=False)
    return len(T)

if __name__ == "__main__":
    asof = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.today().normalize()
    print("dfsref rows", dfsref(asof)); print("wowy rows", wowy_table(asof))
