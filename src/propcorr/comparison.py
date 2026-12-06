"""Paired comparisons of models evaluated on the same grouped-CV splits.

Both tests use the metric the tables show (NRMSE for C_T and C_P, RMSE for efficiency):

* Primary: Wilcoxon signed-rank test across propellers, each propeller's error averaged over repeats.
  The propeller is the unit we want to generalize to; ranks keep a few extreme propellers from dominating.
* Secondary: Nadeau-Bengio corrected resampled t-test on the fold-level means. The training sets of the
  folds overlap, so it inflates the variance accordingly; it asks whether the advantage would survive a
  different sample of training propellers, and is the more conservative of the two.

Each test is Holm-corrected within a family of comparisons (for example, all models against APC for one
target). A result is called robust when both tests agree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import evaluation as ev

ALPHA = 0.05


def fold_values(per_prop: pd.DataFrame, col: str, how: str = "mean") -> np.ndarray:
    """One value per split: the mean (or median) of `col` over that split's test propellers."""
    return per_prop.groupby(["repeat", "fold"])[col].agg(how).sort_index().to_numpy()


def verdict(row: dict, alpha: float = ALPHA) -> str:
    """better_both / better_wilcoxon_only / worse_both / worse_wilcoxon_only / none."""
    if row["wilcoxon_p_holm"] >= alpha:
        return "none"
    better = row["median_diff"] < 0
    t_agrees = row["t_p_holm"] < alpha and (row["mean_fold_diff"] < 0) == better
    return ("better" if better else "worse") + ("_both" if t_agrees else "_wilcoxon_only")


def compare(ref: str, per_prop: dict[str, pd.DataFrame], col: str, n_train: float, n_test: float,
            models: list[str] | None = None) -> pd.DataFrame:
    """Compare each model in `models` with `ref` on `col`; one row per model."""
    models = models or [m for m in per_prop if m != ref]
    ref_p = per_prop[ref].groupby("prop_id")[col].mean()
    ref_f, ref_fm = fold_values(per_prop[ref], col), fold_values(per_prop[ref], col, "median")
    rows, raw = {}, {"w": {}, "t": {}, "tm": {}}
    for m in models:
        a, b = ref_p.align(per_prop[m].groupby("prop_id")[col].mean(), join="inner")
        ok = a.notna() & b.notna()
        a, b = a[ok], b[ok]
        f, fm = fold_values(per_prop[m], col), fold_values(per_prop[m], col, "median")
        t, p = ev.corrected_ttest(f, ref_f, n_train, n_test)
        tm, pm = ev.corrected_ttest(fm, ref_fm, n_train, n_test)
        rows[m] = {"target_metric": col, "vs": ref, "n_props": int(len(a)), "n_splits": int(len(f)),
                   "median_diff": float(np.median(b - a)), "mean_fold_diff": float(np.mean(f - ref_f)),
                   "share_props_better": float((b < a).mean()),
                   "wilcoxon_p": float(stats.wilcoxon(b, a).pvalue), "t": t, "t_p": p, "t_median": tm, "t_median_p": pm}
        raw["w"][m], raw["t"][m], raw["tm"][m] = rows[m]["wilcoxon_p"], p, pm
    holm = {k: ev.holm(v) for k, v in raw.items()}
    for m in models:
        rows[m] |= {"wilcoxon_p_holm": holm["w"][m], "t_p_holm": holm["t"][m], "t_median_p_holm": holm["tm"][m]}
        rows[m]["verdict"] = verdict(rows[m])
    out = pd.DataFrame(rows).T
    out.index.name = "model"
    return out
