"""Redistribute minutes (and a share of usage) of players who sit to their teammates."""
import numpy as np, pandas as pd

def redistribute(team_proj, out_ids, usage_bump=0.0, max_min=40.0, absorb=1.0, weight="room"):
    """team_proj: rows for one team with Player ID, MIN, and per-game stats (PTS, REB, AST, 3PM, STL, BLK, TOV, PRA, DK).
    Returns adjusted copy without the out players. Minutes of out players go to remaining players in proportion to their
    minutes; per-minute scoring/assist rates of everyone get bumped by usage_bump x (share of team production lost)."""
    t = team_proj.copy()
    out = t[t["Player ID"].isin(out_ids)]
    t = t[~t["Player ID"].isin(out_ids)].copy()
    if out.empty or t.empty:
        return t
    lost_min = out.MIN.sum() * absorb
    w = (36 - t.MIN).clip(lower=1) if weight == "room" else t.MIN.clip(lower=1)
    add = lost_min * w / w.sum()
    new_min = (t.MIN + add).clip(upper=max_min)
    scale = new_min / t.MIN.clip(lower=1)
    lost_share = out.DK.sum() / max(team_proj.DK.sum(), 1)
    rate_bump = 1 + usage_bump * lost_share
    for s in ["PTS", "REB", "AST", "3PM", "STL", "BLK", "TOV", "PRA", "DK"]:
        if s in t:
            bump = rate_bump if s in ("PTS", "AST", "3PM", "PRA", "DK", "TOV") else 1.0
            t[s] = t[s] * scale * bump
    t["MIN"] = new_min
    return t
