"""Factor tests: does a factor predict the result *relative to the closing line*?

Target = actual - market (margin residual) and actual total - market total (total residual).
Every factor is built walk-forward (only information before the game). Train on early seasons, test on the
last 3 held-out seasons. A factor is kept only if it adds out-of-sample signal.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def walk_mean(df, key, val, prior_n=40, min_n=0):
    """Shrunk running mean of `val` by `key`, using only earlier rows (df must be date-sorted)."""
    out = np.full(len(df), np.nan)
    s, n = {}, {}
    for i, (k, v) in enumerate(zip(df[key].values, df[val].values)):
        if k is not None and k == k:
            cs, cn = s.get(k, 0.0), n.get(k, 0)
            out[i] = cs / (cn + prior_n) if cn >= min_n else 0.0
            if v == v:
                s[k] = cs + v
                n[k] = cn + 1
    return out


def evaluate(df, feats, target, test_mask, label, alpha=10.0):
    d = df.dropna(subset=feats + [target])
    tr, te = d[~test_mask.loc[d.index]], d[test_mask.loc[d.index]]
    m = Ridge(alpha=alpha).fit(tr[feats], tr[target])
    pred = pd.Series(m.predict(te[feats]), te.index)
    y = te[target]
    res = {"label": label, "n_test": int(len(te)), "corr_test": round(float(np.corrcoef(pred, y)[0, 1]), 4),
           "coefs": {f: round(float(c), 4) for f, c in zip(feats, m.coef_)}}
    side = np.sign(y)
    for t in [0.5, 1.0, 1.5, 2.0, 3.0]:
        sel = (pred.abs() >= t) & (side != 0)
        if sel.sum() >= 30:
            res[f"hit>={t}"] = (int(sel.sum()), round(float((np.sign(pred[sel]) == side[sel]).mean()), 4))
    return res, m


def univariate(df, feats, target, test_mask):
    rows = []
    for f in feats:
        d = df.dropna(subset=[f, target])
        for part, msk in [("train", ~test_mask.loc[d.index]), ("test", test_mask.loc[d.index])]:
            x = d[msk]
            if x[f].std() > 0 and len(x) > 50:
                rows.append((f, part, len(x), round(float(np.corrcoef(x[f], x[target])[0, 1]), 4)))
    return pd.DataFrame(rows, columns=["factor", "part", "n", "corr_with_result_vs_line"])
