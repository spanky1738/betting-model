"""Player projections (per game) with IDs for NBA, NCAAB, NFL, NHL skaters/goalies, plus goalie and starting-pitcher ratings.

Method: recency-weighted rates over each player's recent games (half-life in games), playing time projected from the
most recent games, SD from the player's own game-to-game spread (floored with a Poisson-style term).
Output is long format: one row per player per stat. Matchup adjustment is applied at use time by scaling with the
team's implied total vs its season average (see daily task).
"""
import glob
import os

import numpy as np
import pandas as pd

D = os.path.join(os.path.dirname(__file__), "data")


def _cat(pat, cols=None):
    fs = sorted(glob.glob(os.path.join(D, pat)))
    return pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True)


def _wstats(g, stats, hl, n_recent):
    """g: one player's games sorted newest first. Returns weighted mean and sd per stat."""
    g = g.head(n_recent)
    w = 0.5 ** (np.arange(len(g)) / hl)
    out = {}
    for s in stats:
        x = g[s].astype(float).values
        m = np.average(x, weights=w)
        v = np.average((x - m) ** 2, weights=w) if len(x) > 1 else m
        out[s] = (m, float(np.sqrt(max(v, m * 0.6, 0.25))))
    return out


def _dk_nba(r):
    pts, reb, ast, tpm, stl, blk, tov = (r.get(k, 0) for k in ["PTS", "REB", "AST", "3PM", "STL", "BLK", "TOV"])
    return pts + 0.5 * tpm + 1.25 * reb + 1.5 * ast + 2 * stl + 2 * blk - 0.5 * tov


def hoops(sport, asof):
    pat = "nba_pbox_*.parquet" if sport == "NBA" else "mbb_pbox_*.parquet"
    p = _cat(pat)
    p["date"] = pd.to_datetime(p.game_date)
    p = p[(p.date < asof) & (p.date >= asof - pd.Timedelta(days=330))]
    p = p[~p.did_not_play.fillna(False).astype(bool)]
    p["minutes"] = pd.to_numeric(p.minutes, errors="coerce")
    p = p[p.minutes > 0]
    m = {"points": "PTS", "rebounds": "REB", "assists": "AST", "three_point_field_goals_made": "3PM",
         "steals": "STL", "blocks": "BLK", "turnovers": "TOV", "minutes": "MIN"}
    p = p.rename(columns=m)
    for c in m.values():
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0)
    p["PRA"] = p.PTS + p.REB + p.AST
    p["DK"] = p.apply(_dk_nba, axis=1)
    p = p.sort_values("date", ascending=False)
    last_team = p.groupby("athlete_id").first()
    stats = ["MIN", "PTS", "REB", "AST", "3PM", "STL", "BLK", "TOV", "PRA", "DK"]
    rows = []
    for pid, g in p.groupby("athlete_id", sort=False):
        lt = last_team.loc[pid]
        if (asof - lt.date).days > 21 or len(g) < 3:
            continue  # not active recently
        g = g[g.team_id == lt.team_id]  # games for current team only
        ws = _wstats(g, stats, hl=8 if sport == "NBA" else 6, n_recent=30)
        if ws["MIN"][0] < (12 if sport == "NBA" else 15):
            continue
        for s in stats:
            rows.append([sport, str(int(pid)), lt.athlete_display_name, lt.team_abbreviation, lt.athlete_position_abbreviation, s,
                         round(ws[s][0], 2), round(ws[s][1], 2), len(g), str(lt.date.date())])
    return rows


def nfl(asof):
    p = _cat("nfl_pweek_*.parquet")
    p = p[p.season_type.eq("REG") | p.season_type.eq("POST")]
    p = p[p.position.isin(["QB", "RB", "WR", "TE"])]
    p["order"] = p.season * 100 + p.week
    m = {"passing_yards": "PASS_YDS", "passing_tds": "PASS_TD", "passing_interceptions": "INT", "completions": "CMP",
         "attempts": "PASS_ATT", "carries": "RUSH_ATT", "rushing_yards": "RUSH_YDS", "rushing_tds": "RUSH_TD",
         "receptions": "REC", "targets": "TGT", "receiving_yards": "REC_YDS", "receiving_tds": "REC_TD"}
    p = p.rename(columns=m)
    for c in m.values():
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0)
    p["TD"] = p.RUSH_TD + p.REC_TD
    p["RUSH_REC_YDS"] = p.RUSH_YDS + p.REC_YDS
    p["DK"] = (0.04 * p.PASS_YDS + 4 * p.PASS_TD - p.INT + 0.1 * p.RUSH_YDS + 6 * p.RUSH_TD + p.REC + 0.1 * p.REC_YDS + 6 * p.REC_TD
               + 3 * (p.PASS_YDS >= 300) + 3 * (p.RUSH_YDS >= 100) + 3 * (p.REC_YDS >= 100))
    p = p.sort_values("order", ascending=False)
    cur = p.order.max()
    inj = pd.read_parquet(os.path.join(D, "nfl_inj_2026.parquet"))
    inj = inj[inj.week == inj.week.max()].set_index("gsis_id").report_status.to_dict()
    rows = []
    stat_by_pos = {"QB": ["PASS_YDS", "PASS_TD", "INT", "CMP", "PASS_ATT", "RUSH_YDS", "RUSH_ATT", "DK"],
                   "RB": ["RUSH_YDS", "RUSH_ATT", "RUSH_TD", "REC", "REC_YDS", "RUSH_REC_YDS", "TD", "DK"],
                   "WR": ["REC", "TGT", "REC_YDS", "REC_TD", "TD", "DK"], "TE": ["REC", "TGT", "REC_YDS", "REC_TD", "TD", "DK"]}
    for pid, g in p.groupby("player_id", sort=False):
        lt = g.iloc[0]
        if cur - lt.order > 3 or len(g) < 2:
            continue
        g = g[g.team == lt.team]
        ws = _wstats(g, stat_by_pos[lt.position], hl=5, n_recent=17)
        if ws["DK"][0] < 4:
            continue
        status = inj.get(pid, "")
        for s in stat_by_pos[lt.position]:
            rows.append(["NFL", pid, lt.player_display_name, lt.team, lt.position + (f" ({status})" if status else ""), s,
                         round(ws[s][0], 2), round(ws[s][1], 2), len(g), f"{lt.season} wk{lt.week}"])
    return rows


def _toi(x):
    try:
        mm, ss = str(x).split(":")
        return int(mm) + int(ss) / 60
    except Exception:
        return np.nan


def nhl(asof):
    p = _cat("nhl_pbox_*.parquet")
    p["date"] = pd.to_datetime(p.game_date)
    p = p[(p.date < asof) & (p.date >= asof - pd.Timedelta(days=400))].sort_values("date", ascending=False)
    p["TOI"] = p.toi.map(_toi)
    goalies = p[p.shots_against.notna()].copy()
    sk = p[p.shots_against.isna() & p.position.isin(["C", "L", "R", "D"])].copy()
    m = {"goals": "G", "assists": "A", "points": "PTS", "shots_on_goal": "SOG", "blocked_shots": "BLK", "power_play_goals": "PPG"}
    sk = sk.rename(columns=m)
    for c in m.values():
        sk[c] = pd.to_numeric(sk[c], errors="coerce").fillna(0)
    sk["DK"] = 8.5 * sk.G + 5 * sk.A + 1.5 * sk.SOG + 1.3 * sk.BLK + 3 * (sk.SOG >= 5) + 3 * (sk.BLK >= 3) + 3 * (sk.G >= 3)
    rows = []
    for pid, g in sk.groupby("player_id", sort=False):
        lt = g.iloc[0]
        if (asof - lt.date).days > 21 or len(g) < 5:
            continue
        g = g[g.team_abbrev == lt.team_abbrev]
        ws = _wstats(g, ["TOI", "SOG", "G", "A", "PTS", "BLK", "DK"], hl=15, n_recent=60)
        for s in ["TOI", "SOG", "G", "A", "PTS", "BLK", "DK"]:
            rows.append(["NHL", str(pid), lt.player_name, lt.team_abbrev, lt.position, s, round(ws[s][0], 3), round(ws[s][1], 3), len(g), str(lt.date.date())])
    # goalies: regressed save% (prior .900 worth 900 shots, recency weighted), goals saved above avg per game
    lg = goalies.saves.sum() / goalies.shots_against.sum()
    grows = []
    for pid, g in goalies.groupby("player_id", sort=False):
        lt = g.iloc[0]
        if (asof - lt.date).days > 60:
            continue
        g = g[g.team_abbrev == lt.team_abbrev].head(60)
        w = 0.5 ** (np.arange(len(g)) / 20)
        sa = float((g.shots_against * w).sum())
        sv = float((g.saves * w).sum())
        prior_n = 900
        svp = (sv + lg * prior_n) / (sa + prior_n)
        sa_pg = float(np.average(g.shots_against, weights=w))
        gsaa_pg = (svp - lg) * 28.5  # goals saved vs league-average goalie on a typical 28.5 shots
        starts = int(g.starter.fillna(False).astype(bool).sum()) if "starter" in g else len(g)
        grows.append([str(pid), lt.player_name, lt.team_abbrev, round(svp, 4), round(gsaa_pg, 3), len(g), starts, str(lt.date.date())])
    gdf = pd.DataFrame(grows, columns=["player_id", "goalie", "team", "sv_pct_reg", "gsaa_per_game", "games", "starts", "last_game"])
    return rows, gdf, lg


def mlb_pitchers():
    x = _cat("mlb_xera_*.parquet").sort_values("season")
    # blend last two seasons 2:1, regress toward league mean
    lg = x.groupby("season").x_era.median()
    x = x[(x.x_era > 1.0) & (x.x_era < 12)]  # drop tiny-sample outliers (position players etc.)
    x["x_era_c"] = x.x_era.clip(2.0, 8.0)
    piv = x.pivot_table(index="pitcher", columns="season", values="x_era_c")
    s = sorted(piv.columns)[-2:]
    a = piv[s[-1]]
    b = piv[s[0]] if len(s) > 1 else a
    blend = np.where(a.notna() & b.notna(), (2 * a + b) / 3, a.fillna(b))
    lg_now = float(lg.iloc[-1])
    reg = np.clip(0.65 * blend + 0.35 * lg_now, 2.5, 7.0)
    ppl = pd.concat([pd.read_csv(f, usecols=["key_mlbam", "name_first", "name_last", "mlb_played_last"], low_memory=False)
                     for f in sorted(glob.glob(os.path.join(D, "chad*.csv")))])
    ppl = ppl.dropna(subset=["key_mlbam"]).drop_duplicates("key_mlbam")
    ppl["key_mlbam"] = ppl.key_mlbam.astype(int)
    out = pd.DataFrame({"pitcher": piv.index, "x_era_reg": np.round(reg, 2), "x_era_last": np.round(a.values, 2)})
    out = out.merge(ppl, left_on="pitcher", right_on="key_mlbam", how="left")
    out["name"] = (out.name_first.fillna("") + " " + out.name_last.fillna("")).str.strip()
    # runs saved per start vs league average over ~5.3 innings
    out["runs_vs_avg_per_start"] = np.round((out.x_era_reg - lg_now) / 9 * 5.3, 2)
    return out[["pitcher", "name", "x_era_reg", "x_era_last", "runs_vs_avg_per_start"]].dropna(subset=["name"]), lg_now


COLS = ["Sport", "Player ID", "Player", "Team", "Pos", "Stat", "Proj", "SD", "Games used", "Last game"]


def build(asof):
    asof = pd.Timestamp(asof)
    rows = []
    rows += hoops("NBA", asof)
    rows += hoops("NCAAB", asof)
    rows += nfl(asof)
    sk, goalies, lg_sv = nhl(asof)
    rows += sk
    players = pd.DataFrame(rows, columns=COLS)
    pitchers, lg_era = mlb_pitchers()
    return players, goalies, lg_sv, pitchers, lg_era


if __name__ == "__main__":
    import sys
    players, goalies, lg_sv, pitchers, lg_era = build(sys.argv[1] if len(sys.argv) > 1 else pd.Timestamp.now().normalize())
    players.to_csv("players.csv", index=False)
    goalies.to_csv("goalies.csv", index=False)
    pitchers.to_csv("pitchers.csv", index=False)
    print(players.groupby("Sport").Player.nunique().to_dict(), len(players), "goalies", len(goalies), "lg_sv", round(lg_sv, 4),
          "pitchers", len(pitchers), "lg_xera", lg_era)
