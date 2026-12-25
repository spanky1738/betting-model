"""DraftKings lineup optimizer (integer programming) for NFL/NBA Classic and Showdown.

pool columns: Player, Team, Opp, Pos (e.g. 'PG/SG'), Salary, and a score column.
Rules: salary cap, roster slots, NFL stacking (QB + >=stack pass catchers, >=bring_back opponents),
no DST vs own offense, max players per team, uniqueness across multiple lineups.
"""
import pulp
import pandas as pd

SLOTS = {
    "NFL": {"QB": ["QB"], "RB1": ["RB"], "RB2": ["RB"], "WR1": ["WR"], "WR2": ["WR"], "WR3": ["WR"], "TE": ["TE"],
            "FLEX": ["RB", "WR", "TE"], "DST": ["DST"]},
    "NBA": {"PG": ["PG"], "SG": ["SG"], "SF": ["SF"], "PF": ["PF"], "C": ["C"], "G": ["PG", "SG"], "F": ["SF", "PF"],
            "UTIL": ["PG", "SG", "SF", "PF", "C"]},
}


def _elig(pos, allowed):
    return any(p in allowed for p in str(pos).split("/"))


def classic(pool, sport, score, n=1, cap=50000, stack=1, bring_back=0, max_per_team=None, min_unique=3, exclude=None):
    P = pool.reset_index(drop=True)
    slots = SLOTS[sport]
    lineups, used = [], []
    for k in range(n):
        m = pulp.LpProblem("dfs", pulp.LpMaximize)
        x = {(i, s): pulp.LpVariable(f"x_{i}_{s}", cat="Binary") for i in P.index for s in slots if _elig(P.Pos[i], slots[s])}
        y = {i: pulp.lpSum(x[i, s] for s in slots if (i, s) in x) for i in P.index}
        m += pulp.lpSum(P[score][i] * y[i] for i in P.index)
        for s in slots:
            m += pulp.lpSum(x[i, s] for i in P.index if (i, s) in x) == 1
        for i in P.index:
            m += y[i] <= 1
        m += pulp.lpSum(P.Salary[i] * y[i] for i in P.index) <= cap
        if exclude:
            for i in P.index[P.Player.isin(exclude)]:
                m += y[i] == 0
        teams = P.Team.unique()
        if max_per_team:
            for t in teams:
                m += pulp.lpSum(y[i] for i in P.index[P.Team == t]) <= max_per_team
        if sport == "NFL":
            for i in P.index[P.Pos == "QB"]:
                t, o = P.Team[i], P.Opp[i]
                if stack:
                    m += pulp.lpSum(y[j] for j in P.index[(P.Team == t) & P.Pos.isin(["WR", "TE"])]) >= stack * y[i]
                if bring_back:
                    m += pulp.lpSum(y[j] for j in P.index[(P.Team == o) & P.Pos.isin(["WR", "TE", "RB"])]) >= bring_back * y[i]
                for d in P.index[(P.Pos == "DST") & (P.Team == o)]:
                    m += y[i] + y[d] <= 1   # no DST against your own QB
        for prev in used:
            m += pulp.lpSum(y[i] for i in prev) <= len(prev) - min_unique
        m.solve(pulp.PULP_CBC_CMD(msg=0))
        if pulp.LpStatus[m.status] != "Optimal":
            break
        sel = [i for i in P.index if y[i].value() > 0.5]
        used.append(sel)
        L = P.loc[sel].copy()
        L["Slot"] = [next(s for s in slots if (i, s) in x and x[i, s].value() > 0.5) for i in sel]
        lineups.append(L)
    return lineups


def showdown(pool, score, n=1, cap=50000, gpp=False, min_unique=2, captains=None):
    """1 CPT (1.5x) + 5 FLEX. gpp=True adds correlation: QB/WR/TE captain needs a same-team QB-pass catcher link,
    at least one opposing player, and no DST with the opposing QB."""
    P = pool.reset_index(drop=True)
    lineups, used = [], []
    for k in range(n):
        m = pulp.LpProblem("sd", pulp.LpMaximize)
        c = {i: pulp.LpVariable(f"c_{i}", cat="Binary") for i in P.index}
        f = {i: pulp.LpVariable(f"f_{i}", cat="Binary") for i in P.index}
        m += pulp.lpSum(1.5 * P[score][i] * c[i] + P[score][i] * f[i] for i in P.index)
        m += pulp.lpSum(c.values()) == 1
        if captains:
            for i in P.index[~P.Player.isin(captains)]:
                m += c[i] == 0
        m += pulp.lpSum(f.values()) == 5
        for i in P.index:
            m += c[i] + f[i] <= 1
        m += pulp.lpSum(P.Salary[i] * (1.5 * c[i] + f[i]) for i in P.index) <= cap
        y = {i: c[i] + f[i] for i in P.index}
        teams = list(P.Team.unique())
        for t in teams:
            m += pulp.lpSum(y[i] for i in P.index[P.Team == t]) <= 5   # DK: max 5 from one team
        if gpp:
            for i in P.index:
                t = P.Team[i]
                if P.Pos[i] == "QB":
                    m += pulp.lpSum(f[j] for j in P.index[(P.Team == t) & P.Pos.isin(["WR", "TE"])]) >= c[i]
                if P.Pos[i] in ("WR", "TE"):
                    m += pulp.lpSum(f[j] for j in P.index[(P.Team == t) & (P.Pos == "QB")]) >= c[i]
            for t in teams:
                opp = [o for o in teams if o != t][0]
                m += pulp.lpSum(y[j] for j in P.index[P.Team == opp]) >= pulp.lpSum(c[i] for i in P.index[P.Team == t])
                for d in P.index[(P.Pos == "DST") & (P.Team == t)]:
                    for q in P.index[(P.Pos == "QB") & (P.Team == opp)]:
                        m += y[d] + y[q] <= 1
        for prev in used:
            m += pulp.lpSum(c[i] for i in prev[:1]) + pulp.lpSum(y[i] for i in prev) <= 6 + 1 - min_unique
        m.solve(pulp.PULP_CBC_CMD(msg=0))
        if pulp.LpStatus[m.status] != "Optimal":
            break
        cap_i = [i for i in P.index if c[i].value() > 0.5]
        fl = [i for i in P.index if f[i].value() > 0.5]
        used.append(cap_i + fl)
        L = P.loc[cap_i + fl].copy()
        L["Slot"] = ["CPT"] + ["FLEX"] * 5
        L["Salary used"] = [P.Salary[cap_i[0]] * 1.5] + list(P.Salary[fl])
        L["Pts"] = [1.5 * P[score][cap_i[0]]] + list(P[score][fl])
        lineups.append(L)
    return lineups
