"""Metrics, leakage-free splitters and statistical tests.

All errors are computed per propeller first and then summarized across propellers, because the
propeller (not the measured point) is the unit we want to generalize to.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold

TARGETS = ("CT", "CP")
BANDS = (("low", -np.inf, 0.45), ("mid", 0.45, 0.75), ("cruise", 0.75, np.inf))
ETA_MIN_CT = 0.01        # efficiency is evaluated only where the measured thrust is clearly positive


def eta_from(J, CT, CP):
    CP = np.clip(np.asarray(CP, dtype=float), 1e-4, None)
    return np.asarray(J) * np.asarray(CT) / CP


def j_band(j_rel) -> pd.Series:
    """Advance-ratio band from J/(P/D): low (climb), mid, cruise (around peak efficiency)."""
    j_rel = pd.Series(j_rel)
    out = pd.Series(index=j_rel.index, dtype=object)
    for name, lo, hi in BANDS:
        out[(j_rel >= lo) & (j_rel < hi)] = name
    return out


def per_prop_errors(df: pd.DataFrame, pred: dict[str, np.ndarray]) -> pd.DataFrame:
    """RMSE, bias and normalized RMSE per propeller for CT, CP and efficiency."""
    d = df[["prop_id", "J", "CT", "CP", "eta"]].copy()
    d["CT_hat"], d["CP_hat"] = pred["CT"], pred["CP"]
    d["eta_hat"] = eta_from(d["J"], d["CT_hat"], d["CP_hat"])
    rows = []
    for pid, g in d.groupby("prop_id"):
        row = {"prop_id": pid, "n": len(g)}
        for t in TARGETS:
            e = g[f"{t}_hat"] - g[t]
            row[f"rmse_{t}"] = float(np.sqrt(np.mean(e ** 2)))
            row[f"bias_{t}"] = float(e.mean())
            row[f"nrmse_{t}"] = float(row[f"rmse_{t}"] / g[t].abs().mean())
        ge = g[g["CT"] >= ETA_MIN_CT]
        e = ge["eta_hat"] - ge["eta"]
        row["rmse_eta"] = float(np.sqrt(np.mean(e ** 2))) if len(ge) else np.nan
        row["bias_eta"] = float(e.mean()) if len(ge) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(per_prop: pd.DataFrame) -> dict[str, float]:
    """Median and interquartile range across propellers of each per-propeller error."""
    out = {}
    for col in per_prop.columns:
        if col.startswith(("rmse_", "nrmse_", "bias_")):
            v = per_prop[col].dropna()
            out[f"median_{col}"] = float(v.median())
            out[f"iqr_{col}"] = float(v.quantile(0.75) - v.quantile(0.25))
            out[f"mean_{col}"] = float(v.mean())
    return out


# ---------------------------------------------------------------- splitters
def repeated_group_kfold(groups, n_splits=5, n_repeats=5, seed=0):
    """Yield (repeat, fold, train_idx, test_idx); all points of a propeller stay in one fold."""
    groups = np.asarray(groups)
    X = np.zeros(len(groups))
    for r in range(n_repeats):
        gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for f, (tr, te) in enumerate(gkf.split(X, groups=groups)):
            yield r, f, tr, te


def leave_one_family_out(df: pd.DataFrame):
    for k, fam in enumerate(sorted(df["family"].unique())):
        te = np.where(df["family"].to_numpy() == fam)[0]
        tr = np.where(df["family"].to_numpy() != fam)[0]
        yield 0, k, tr, te, fam


def diameter_split(df: pd.DataFrame, train_max=14.0, test_min=16.0):
    tr = np.where(df["D_in"].to_numpy() <= train_max)[0]
    te = np.where(df["D_in"].to_numpy() >= test_min)[0]
    yield 0, 0, tr, te


# ---------------------------------------------------------------- statistics
def corrected_ttest(a, b, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test for paired CV scores (as in the Week 8 lab)."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = (1 / J + n_test / n_train) * d.var(ddof=1)
    t = d.mean() / np.sqrt(var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(t), float(p)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, adj, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def wilcoxon_vs(reference: pd.Series, others: dict[str, pd.Series]) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank tests across propellers, Holm-corrected."""
    raw, rows = {}, {}
    for name, s in others.items():
        a, b = reference.align(s, join="inner")
        res = stats.wilcoxon(a, b)
        raw[name] = float(res.pvalue)
        rows[name] = {"median_diff": float(np.median(b - a)), "n_props": int(len(a)),
                      "p_raw": float(res.pvalue)}
    adj = holm(raw)
    for k in rows:
        rows[k]["p_holm"] = adj[k]
    return pd.DataFrame(rows).T


def bootstrap_median_ci(values, n_boot=2000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    v = np.asarray(pd.Series(values).dropna())
    meds = np.median(rng.choice(v, size=(n_boot, len(v)), replace=True), axis=1)
    return float(np.quantile(meds, alpha / 2)), float(np.quantile(meds, 1 - alpha / 2))
