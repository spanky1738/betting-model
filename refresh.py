"""Daily refresh: download latest data, rebuild team ratings, player projections, goalie and pitcher ratings.

Usage: python3 refresh.py [YYYY-MM-DD]   -> writes out/ratings.csv, out/model.csv, out/players.csv, out/goalies.csv, out/pitchers.csv
Only GitHub-hosted sources are used (nflverse, sportsdataverse, kyleskom NBA odds, Chadwick register), so it runs
anywhere GitHub release downloads are allowed.
"""
import json
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")
SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
NFLV = "https://github.com/nflverse/nflverse-data/releases/download"


def get(url, name, force=False):
    path = os.path.join(D, name)
    if os.path.exists(path) and os.path.getsize(path) > 0 and not force:
        return
    r = subprocess.run(["curl", "-sfL", "-m", "300", "-o", path, url])
    if r.returncode != 0:
        print("MISS", name, file=sys.stderr)


def download(asof):
    os.makedirs(D, exist_ok=True)
    y = asof.year
    hoops_cur = y + 1 if asof.month >= 8 else y   # ESPN hoops/hockey season label = year the season ends
    fb_cur = y if asof.month >= 3 else y - 1        # football season label = year it starts
    # history (only fetched once)
    get("https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv", "nfl_games.csv", force=True)
    get("https://raw.githubusercontent.com/kyleskom/NBA-Machine-Learning-Sports-Betting/master/Data/OddsData.sqlite", "nba_odds.sqlite", force=True)
    for s in range(2015, hoops_cur + 1):
        cur = s >= hoops_cur - 1
        get(f"{SDV}/espn_nba_schedules/nba_schedule_{s}.parquet", f"nba_sched_{s}.parquet", force=cur)
        get(f"{SDV}/espn_mens_college_basketball_schedules/mbb_schedule_{s}.parquet", f"mbb_sched_{s}.parquet", force=cur)
        get(f"{SDV}/nhl_schedules/nhl_schedule_{s}.parquet", f"nhl_sched_{s}.parquet", force=cur)
    for s in range(2015, fb_cur + 1):
        cur = s >= fb_cur
        get(f"{SDV}/cfb_schedules/cfb_schedules_{s}.parquet", f"cfb_sched_{s}.parquet", force=cur)
        get(f"{SDV}/espn_cfb_betting/betting_{s}.parquet", f"cfb_bet_{s}.parquet", force=cur)
        get(f"{SDV}/mlb_schedules/mlb_schedule_{s}.parquet", f"mlb_sched_{s}.parquet", force=s >= y - 1)
    # player-level (recent seasons, current refreshed daily)
    for s in range(hoops_cur - 2, hoops_cur + 1):
        cur = s == hoops_cur
        get(f"{SDV}/espn_nba_player_boxscores/player_box_{s}.parquet", f"nba_pbox_{s}.parquet", force=cur)
        get(f"{SDV}/espn_mens_college_basketball_player_boxscores/player_box_{s}.parquet", f"mbb_pbox_{s}.parquet", force=cur)
        get(f"{SDV}/nhl_player_boxscores/player_box_{s}.parquet", f"nhl_pbox_{s}.parquet", force=cur)
    for s in range(fb_cur - 2, fb_cur + 1):
        cur = s == fb_cur
        get(f"{NFLV}/stats_player/stats_player_week_{s}.parquet", f"nfl_pweek_{s}.parquet", force=cur)
        get(f"{NFLV}/pbp/play_by_play_{s}.parquet", f"pbp_{s}.parquet", force=cur)
        get(f"{SDV}/espn_cfb_player_box/player_box_{s}.parquet", f"cfb_pbox_{s}.parquet", force=cur)
    get(f"{NFLV}/injuries/injuries_{fb_cur}.parquet", f"nfl_inj_{fb_cur}.parquet", force=True)
    for s in range(y - 3, y + 1):
        get(f"{SDV}/mlb_pitching_models/mlb_xera_{s}.parquet", f"mlb_xera_{s}.parquet", force=s >= y - 1)
    for i in "0123456789abcdef":
        get(f"https://raw.githubusercontent.com/chadwickbureau/register/master/data/people-{i}.csv", f"chad{i}.csv")


def stuff_command(asof):
    import glob
    y = asof.year
    for k in ["stuff_plus", "command_plus"]:
        for s in (y - 1, y):
            get(f"{SDV}/mlb_pitching_models/mlb_{k}_{s}.parquet", f"mlb_{k}_{s}.parquet", force=s == y)
    st = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(D, "mlb_stuff_plus_*.parquet")))[-2:]])
    cm = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(D, "mlb_command_plus_*.parquet")))[-2:]])
    st = st.groupby(["pitcher", "season"]).stuff_plus.mean().reset_index().sort_values("season").drop_duplicates("pitcher", keep="last")
    cm = cm.groupby(["pitcher", "season"]).command_plus.mean().reset_index().sort_values("season").drop_duplicates("pitcher", keep="last")
    out = st[["pitcher", "stuff_plus"]].merge(cm[["pitcher", "command_plus"]], on="pitcher", how="outer")
    return out.rename(columns={"pitcher": "MLBAM ID", "stuff_plus": "Stuff+", "command_plus": "Command+"}).round(1)


def main():
    asof = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.now(tz="America/Denver").tz_localize(None).normalize()
    sys.path.insert(0, HERE)
    download(asof)
    import players
    import ratings
    os.makedirs(OUT, exist_ok=True)
    bt = {}
    for s in ["NFL", "NCAAF", "NBA", "NCAAB", "NHL", "MLB"]:
        p = os.path.join(HERE, f"bt3_{s}.json")
        bt[s] = json.load(open(p)) if os.path.exists(p) else {}
    rr, mm = [], []
    for s in bt:
        r, m = ratings.current(s, asof, bt[s])
        rr.append(r)
        mm.append(m)
    R = pd.concat(rr)
    R.insert(0, "Key", R.sport + "|" + R.abbr)
    R[["Key", "sport", "team", "abbr", "off", "def", "net", "rank"]].round(2).to_csv(os.path.join(OUT, "ratings.csv"), index=False)
    pd.DataFrame(mm).to_csv(os.path.join(OUT, "model.csv"), index=False)
    pl, gdf, lg_sv, pit, lg_era = players.build(asof)
    pl["Player ID"] = pl["Player ID"].astype(str).str.replace(r"\.0$", "", regex=True)
    pl.insert(0, "Key", pl.Sport + "|" + pl["Player ID"] + "|" + pl.Stat)
    pl.to_csv(os.path.join(OUT, "players.csv"), index=False)
    gdf["team_espn"] = gdf.team.map(lambda t: ratings.NHL_ESPN.get(t, t))
    last = gdf.goalie.str.split(". ", n=1).str[-1].str.split(" ").str[-1].str.lower()
    pd.DataFrame({"Key": gdf.team_espn + "|" + last, "Goalie": gdf.goalie, "Team": gdf.team_espn, "NHL ID": gdf.player_id,
                  "Sv% (regressed)": gdf.sv_pct_reg, "Goals saved vs avg / game": gdf.gsaa_per_game, "Games": gdf.games,
                  "Last game": gdf.last_game}).sort_values(["Team", "Games"], ascending=[True, False]).to_csv(os.path.join(OUT, "goalies.csv"), index=False)
    pit = pit.copy()
    pd.DataFrame({"Key": pit.name.str.lower(), "Pitcher": pit.name, "MLBAM ID": pit.pitcher, "xERA (regressed)": pit.x_era_reg,
                  "xERA last season": pit.x_era_last, "Runs vs avg / start": pit.runs_vs_avg_per_start}).drop_duplicates("Key").sort_values(
        "xERA (regressed)").to_csv(os.path.join(OUT, "pitchers.csv"), index=False)
    # NFL starting-QB values + team baselines, NBA player impact
    import nfl_qb, hoops_injury
    import numpy as np
    g = nfl_qb.qb_games(); st = nfl_qb.starters(g); v = nfl_qb.qb_value(g, asof)
    rec = v[(asof - v["last"]).dt.days <= 400].copy()
    rec["te"] = rec.team.map(lambda t: ratings.NFL_ESPN.get(t, t))
    q = pd.DataFrame({"Key": rec.te + "|" + rec.name.str.split(".").str[-1].str.lower(), "QB": rec.name, "Team": rec.te, "GSIS ID": rec.passer_player_id,
                      "EPA/dropback (shrunk)": rec.val.round(4), "Dropbacks": rec.db.astype(int), "Last game": rec["last"].dt.date.astype(str)})
    vi = v.set_index("passer_player_id")
    base = []
    for t, x in st[st.date < asof].groupby("posteam"):
        l4 = x.tail(4); cnt = l4.passer_player_id.value_counts(); top = cnt[cnt == cnt.max()].index
        bid = l4[l4.passer_player_id.isin(top)].iloc[-1].passer_player_id; te = ratings.NFL_ESPN.get(t, t)
        base.append([te + "|_base", "Baseline: " + str(vi.name.get(bid, "")), te, bid, round(float(vi.val.get(bid, np.nan)), 4), None, None])
    pd.concat([q, pd.DataFrame(base, columns=q.columns)]).sort_values(["Team", "Key"]).to_csv(os.path.join(OUT, "qbs.csv"), index=False)
    b = hoops_injury.box("NBA"); pv = hoops_injury.player_values(b, asof)
    pv = pv[((asof - pv["last"]).dt.days <= 21) & (pv.mpg >= 12)]
    pd.DataFrame({"Key": pv.abbr + "|" + pv.name.str.lower(), "Player": pv.name, "Team": pv.abbr, "ESPN ID": pv.index.astype(float).astype(int).astype(str),
                  "MPG": pv.mpg.round(1), "Value (prod above repl)": pv.value.round(2), "Margin impact if out (pts)": (0.186 * pv.value).round(2)}
                 ).sort_values("Margin impact if out (pts)", ascending=False).to_csv(os.path.join(OUT, "impact.csv"), index=False)
    print(json.dumps({"asof": str(asof.date()), "ratings": len(R), "players": int(pl["Player ID"].nunique()), "player_rows": len(pl),
                      "goalies": len(gdf), "pitchers": len(pit)}))


if __name__ == "__main__":
    main()
