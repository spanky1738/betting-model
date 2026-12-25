"""Backtest: walk-forward predictions vs results and vs closing lines."""
import json
import sys

import numpy as np
import pandas as pd

import load
import model

TEST_SEASONS = 3  # last N completed seasons are held out for reporting


def evaluate(p, train_mask):
    p = p.dropna(subset=["hs", "as_"]).copy()
    p["act_m"] = p.hs - p.as_
    p["act_t"] = p.hs + p.as_
    res = {}
    te = p[~train_mask.reindex(p.index).fillna(False).values]
    tr = p[train_mask.reindex(p.index).fillna(False).values]
    res["test_games"] = int(len(te))
    res["model_mae_margin"] = float((te.p_margin - te.act_m).abs().mean())
    res["model_mae_total"] = float((te.p_total - te.act_t).abs().mean())
    res["model_winner_pct"] = float(((te.p_margin > 0) == (te.act_m > 0))[te.act_m != 0].mean())
    res["sigma_margin"] = float((tr.p_margin - tr.act_m).std())
    res["sigma_total"] = float((tr.p_total - tr.act_t).std())
    L = te.dropna(subset=["mkt_margin"])
    Ltr = tr.dropna(subset=["mkt_margin"])
    if len(L) > 100:
        res["lined_games"] = int(len(L))
        res["market_mae_margin"] = float((L.mkt_margin - L.act_m).abs().mean())
        res["model_mae_margin_same_games"] = float((L.p_margin - L.act_m).abs().mean())
        # blend weight fitted on training seasons only: act - mkt = w * (model - mkt)
        x = (Ltr.p_margin - Ltr.mkt_margin).values
        y = (Ltr.act_m - Ltr.mkt_margin).values
        w = float(np.clip((x @ y) / (x @ x), 0, 1)) if len(Ltr) > 100 else 0.0
        res["blend_weight_margin"] = w
        bl = L.mkt_margin + w * (L.p_margin - L.mkt_margin)
        res["blend_mae_margin"] = float((bl - L.act_m).abs().mean())
        edge = L.p_margin - L.mkt_margin
        cover = np.sign(L.act_m - L.mkt_margin)
        ats = {}
        for t in [0, 1, 2, 3, 4, 5, 7]:
            sel = (edge.abs() >= t) & (cover != 0)
            n = int(sel.sum())
            if n >= 20:
                hit = float((np.sign(edge[sel]) == cover[sel]).mean())
                ats[f">={t}"] = dict(n=n, hit=round(hit, 4))
        res["ats_by_edge"] = ats
        T = L.dropna(subset=["mkt_total"])
        Ttr = Ltr.dropna(subset=["mkt_total"])
        if len(T) > 100:
            res["market_mae_total"] = float((T.mkt_total - T.act_t).abs().mean())
            x = (Ttr.p_total - Ttr.mkt_total).values
            y = (Ttr.act_t - Ttr.mkt_total).values
            wt = float(np.clip((x @ y) / (x @ x), 0, 1)) if len(Ttr) > 100 else 0.0
            res["blend_weight_total"] = wt
            te_edge = T.p_total - T.mkt_total
            ou = np.sign(T.act_t - T.mkt_total)
            tot = {}
            for t in [0, 2, 4, 6, 8, 10]:
                sel = (te_edge.abs() >= t) & (ou != 0)
                n = int(sel.sum())
                if n >= 20:
                    tot[f">={t}"] = dict(n=n, hit=round(float((np.sign(te_edge[sel]) == ou[sel]).mean()), 4))
            res["totals_by_edge"] = tot
    return res


def run(sport, params=None):
    d = load.load(sport)
    prm = dict(model.PARAMS[sport], **(params or {}))
    seasons = sorted(d.dropna(subset=["hs"]).season.unique())
    p = model.walk_forward(d, seasons[1], **prm)
    done = sorted(p.dropna(subset=["hs"]).season.unique())
    test = set(done[-TEST_SEASONS:])
    train_mask = ~p.season.isin(test)
    r = evaluate(p, train_mask)
    r["sport"] = sport
    r["seasons"] = f"{seasons[0]}-{seasons[-1]}"
    r["test_seasons"] = sorted(int(s) for s in test)
    r["params"] = prm
    return r, p


if __name__ == "__main__":
    for s in sys.argv[1:]:
        r, p = run(s)
        p.to_parquet(f"preds_{s}.parquet")
        print(json.dumps(r))
