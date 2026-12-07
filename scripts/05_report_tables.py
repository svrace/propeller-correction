"""Step 5: build the paper's tables and figures from the MLflow runs (every number keeps its run ID).

Reads the runs written by scripts 02-04 (experiment config.EXPERIMENT), checks that each per-propeller
result file matches the metrics logged in its run, runs the statistical comparisons and writes
results/*.csv, results/mlflow_runs.csv, paper/tables/*.tex and figures/*.pdf.

It also works from a clone of the repository, which has neither the MLflow store nor the prediction
files: it then reads the exported runs (results/mlflow_runs.csv) and the stored J-band errors
(results/baselines_by_band.csv), and keeps figures/examples_ct.pdf. Every table and number can thus be
checked in about a minute without the data.

Statistics (propcorr.comparison): Wilcoxon signed-rank across propellers (primary) and the corrected
resampled t-test over folds (secondary), both on the metric shown in the table, both Holm-corrected.

Run:  uv run python scripts/05_report_tables.py
"""
import json
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd

from propcorr import comparison as cmp, config, evaluation as ev, plotting

ORDER = ["B0_APC", "B1_linear", "B2_re_ridge", "B3_hgb", "B3_mlp", "B4_km_B", "B4_km_A", "H_hgb"]
BASELINES = ORDER[:-1]
HYBRID = "H_hgb"
LABEL = {"B0_APC": "B0 APC as published", "B1_linear": "B1 global linear", "B2_re_ridge": "B2 Reynolds ridge",
         "B3_hgb": "B3 gradient boosting", "B3_mlp": "B3 MLP", "B4_km_B": "B4 K\\&M model B",
         "B4_km_A": "B4 K\\&M model A (+ static)", "H_hgb": "Hybrid: APC + HGB residual"}
SHORT = {"B0_APC": "B0 APC", "B1_linear": "B1 linear", "B2_re_ridge": "B2 Re ridge", "B3_hgb": "B3 HGB",
         "B3_mlp": "B3 MLP", "B4_km_B": "B4 K&M-B", "B4_km_A": "B4 K&M-A", "H_hgb": "Hybrid"}
METRIC = {"CT": "nrmse_CT", "CP": "nrmse_CP", "eta": "rmse_eta"}        # what the tables show
MARK = {"better_both": "$^{*}$", "better_wilcoxon_only": "$^{(*)}$", "worse_both": "$^{\\times}$",
        "worse_wilcoxon_only": "$^{(\\times)}$", "none": ""}
TAB = config.ROOT / "paper" / "tables"


def runs_df():
    """Finished runs of the experiment: from the MLflow store, or from its export if there is no store."""
    store = config.ROOT / "mlflow.db"
    if config.MLFLOW_URI == f"sqlite:///{store}" and not store.exists():
        print("No MLflow store (mlflow.db): using the exported runs in results/mlflow_runs.csv.")
        return pd.read_csv(config.RESULTS_DIR / "mlflow_runs.csv", float_precision="round_trip")
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    r = mlflow.search_runs(experiment_names=[config.EXPERIMENT])
    r = r[r["status"] == "FINISHED"].sort_values(["start_time", "run_id"], ascending=[False, True])
    first = ["run_id", "experiment_id", "status", "artifact_uri", "start_time", "end_time"]
    r = r[first + sorted(c for c in r.columns if c not in first)]   # MLflow's column order varies between runs
    r.to_csv(config.RESULTS_DIR / "mlflow_runs.csv", index=False)
    return r


def latest_model_runs(runs):
    m = runs[runs["tags.level"] == "model"]
    return (m.sort_values("start_time").groupby(["tags.scheme", "tags.model"]).tail(1)
            .set_index(["tags.scheme", "tags.model"]))


def latest_analysis(runs, name):
    a = runs[(runs["tags.level"] == "analysis") & (runs["tags.analysis"] == name)]
    return a.sort_values("start_time").iloc[-1]


def grouped_scheme(latest):
    names = {s for s, _ in latest.index if s.startswith("grouped-cv-")}
    return max(names, key=lambda s: int(s.split("-")[2].split("x")[0]))      # the one with most repeats


def load_per_prop(scheme, latest):
    """Per-propeller errors of each model, after checking them against the run's logged medians."""
    out = {}
    for m in ORDER:
        if (scheme, m) not in latest.index:
            continue
        pp = pd.read_csv(config.RESULTS_DIR / scheme / f"{m}_per_prop.csv")
        summ = ev.summarize(pp.groupby("prop_id").mean(numeric_only=True).reset_index())
        run = latest.loc[(scheme, m)]
        for k in ("median_nrmse_CT", "median_nrmse_CP", "median_rmse_eta"):
            if not np.isclose(summ[k], run[f"metrics.{k}"], rtol=0, atol=1e-12):
                raise SystemExit(f"{scheme}/{m}: {k} = {summ[k]} in the CSV but {run[f'metrics.{k}']} in run {run['run_id']}")
        out[m] = pp
    return out


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(exist_ok=True)
    runs = runs_df()
    latest = latest_model_runs(runs)
    G = grouped_scheme(latest)
    schemes = [G, "lofo", "diameter-split"]

    # ---------------- main table: grouped CV, LOFO, diameter split (medians logged in each run)
    rows = []
    for s in schemes:
        for m in ORDER:
            if (s, m) in latest.index:
                r = latest.loc[(s, m)]
                rows.append({"scheme": s, "model": m, "run_id": r["run_id"],
                             **{k: r[f"metrics.{k}"] for k in ("median_nrmse_CT", "median_nrmse_CP", "median_rmse_eta",
                                                                 "iqr_nrmse_CT", "iqr_nrmse_CP", "iqr_rmse_eta",
                                                                 "median_rmse_CT", "median_rmse_CP")}})
    tab = pd.DataFrame(rows)
    tab.to_csv(config.RESULTS_DIR / "baselines_table.csv", index=False)
    per_scheme = {s: load_per_prop(s, latest) for s in schemes}
    pp = per_scheme[G]

    # ---------------- statistics on grouped CV: every model against APC, then the hybrid against the baselines
    n_tr = latest.loc[(G, "B0_APC"), "metrics.mean_n_train"]
    n_te = latest.loc[(G, "B0_APC"), "metrics.mean_n_test"]
    others = [m for m in ORDER if m in pp and m != "B0_APC"]
    st = pd.concat([cmp.compare("B0_APC", pp, col, n_tr, n_te, others).assign(target=k).reset_index()
                    for k, col in METRIC.items()], ignore_index=True)
    st.to_csv(config.RESULTS_DIR / "baselines_stats.csv", index=False)
    hy = hybrid_vs(pp, [m for m in BASELINES if m != "B0_APC" and m in pp], n_tr, n_te)   # B0 is in `st`
    hy.to_csv(config.RESULTS_DIR / "hybrid_stats.csv", index=False)

    # ---------------- J-band breakdown on one scale (propeller-mean denominator) and in absolute terms
    bands = band_breakdown(G, [m for m in ORDER if m in pp])
    bands.to_csv(config.RESULTS_DIR / "baselines_by_band.csv", index=False)

    # ---------------- optimism of point-wise CV
    opt = []
    for m in ("B3_hgb", HYBRID):
        if ("random-kfold", m) in latest.index and (G, m) in latest.index:
            a, b = latest.loc[("random-kfold", m)], latest.loc[(G, m)]
            opt.append({"model": m, "random_run": a["run_id"], "grouped_run": b["run_id"],
                        **{f"{s}_{k}": r[f"metrics.median_nrmse_{k}"] for s, r in (("random", a), ("grouped", b))
                           for k in ("CT", "CP")}})
    pd.DataFrame(opt).to_csv(config.RESULTS_DIR / "optimism.csv", index=False)

    tuning = tuning_summary(G)
    tuning.to_csv(config.RESULTS_DIR / "tuning_summary.csv", index=False)

    rq1, noise = latest_analysis(runs, "rq1"), latest_analysis(runs, "noise-floor")
    write_main_table(tab, st, G, per_scheme)
    write_rq1_bands(rq1)
    write_band_table(bands)
    write_run_ids(tab, G, rq1, noise)
    write_numbers(tab, st, hy, bands, pd.DataFrame(opt), tuning, rq1, noise, G, latest)
    write_readme_table(tab, st, G)
    figure_boxplots(pp)
    figure_examples(pp, G)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(tab.round(4).to_string())
        print(st[["target", "model", "median_diff", "share_props_better", "wilcoxon_p_holm", "t_p_holm",
                  "t_median_p_holm", "verdict"]].round(4).to_string())
        print(hy[["target", "model", "vs", "median_diff", "share_props_better", "wilcoxon_p_holm", "t_p_holm",
                  "verdict"]].round(4).to_string())
        print(bands.round(4).to_string())
        print(pd.DataFrame(opt).round(4).to_string())
        print(tuning.to_string())


def hybrid_vs(pp, refs, n_tr, n_te):
    """The hybrid against each reference model; Holm across the references within each target."""
    out = []
    for k, col in METRIC.items():
        d = pd.concat([cmp.compare(ref, pp, col, n_tr, n_te, [HYBRID]) for ref in refs]).reset_index()
        for key, src in (("wilcoxon_p_holm", "wilcoxon_p"), ("t_p_holm", "t_p"), ("t_median_p_holm", "t_median_p")):
            d[key] = d["vs"].map(ev.holm(dict(zip(d["vs"], d[src]))))
        d["verdict"] = [cmp.verdict(r) for r in d.to_dict("records")]
        out.append(d.assign(target=k))
    return pd.concat(out, ignore_index=True)


def band_breakdown(scheme, models):
    """Median over propellers (each averaged over repeats) of the error in each J band.

    nrmse_prop divides by the propeller's overall mean |C| (the denominator of the headline NRMSE), so the
    bands are on one scale; rmse is absolute. Efficiency only where measured C_T >= 0.01, as elsewhere.
    """
    files = [config.RESULTS_DIR / scheme / f"{m}_predictions.csv.gz" for m in models]
    if not all(f.exists() for f in files):          # prediction files are not in the repository
        print("No prediction files: using the stored J-band errors in results/baselines_by_band.csv.")
        out = pd.read_csv(config.RESULTS_DIR / "baselines_by_band.csv", float_precision="round_trip")
        out["band"] = pd.Categorical(out["band"], ["low", "mid", "cruise"])
        return out.sort_values(["model", "band"]).reset_index(drop=True)
    rows = []
    for m, f in zip(models, files):
        p = pd.read_csv(f)
        p["band"] = ev.j_band(p["J_rel"]).to_numpy()
        for c in ("CT", "CP"):
            p[f"s_{c}"] = p.groupby(["repeat", "prop_id"])[c].transform(lambda s: s.abs().mean())
            p[f"e2_{c}"] = (p[f"{c}_hat"] - p[c]) ** 2
        p["e2_eta"] = np.where(p["CT"] >= ev.ETA_MIN_CT, (ev.eta_from(p["J"], p["CT_hat"], p["CP_hat"]) - p["eta"]) ** 2, np.nan)
        g = p.groupby(["band", "repeat", "prop_id"])
        per = pd.DataFrame({"rmse_CT": np.sqrt(g["e2_CT"].mean()), "rmse_CP": np.sqrt(g["e2_CP"].mean()),
                            "rmse_eta": np.sqrt(g["e2_eta"].mean()), "s_CT": g["s_CT"].first(), "s_CP": g["s_CP"].first()})
        per["nrmse_prop_CT"], per["nrmse_prop_CP"] = per["rmse_CT"] / per["s_CT"], per["rmse_CP"] / per["s_CP"]
        per = per.groupby(["band", "prop_id"]).mean()
        for b, gb in per.groupby("band"):
            rows.append({"model": m, "band": b, "n_props": len(gb),
                         **{f"median_{k}": float(gb[k].median()) for k in
                            ("rmse_CT", "nrmse_prop_CT", "rmse_CP", "nrmse_prop_CP", "rmse_eta")}})
    out = pd.DataFrame(rows)
    out["band"] = pd.Categorical(out["band"], ["low", "mid", "cruise"])
    return out.sort_values(["model", "band"]).reset_index(drop=True)


def tuning_summary(scheme):
    """How stable the tuning was: the most frequently selected candidate per tuned model and target."""
    rows = []
    for m in ORDER:
        f = config.RESULTS_DIR / scheme / f"{m}_selected_params.csv"
        if not f.exists():
            continue
        sel = pd.read_csv(f)
        if "inner_nrmse" not in set(sel["name"]):          # B1 and B4 record fitted values, not tuning choices
            continue
        sel = sel[sel["name"] != "inner_nrmse"]
        for t, g in sel.groupby("target"):
            combos = g.sort_values("name").groupby(["repeat", "fold"]).apply(
                lambda d: "; ".join(f"{n}={v}" for n, v in zip(d["name"], d["value"])), include_groups=False)
            top = combos.value_counts()
            rows.append({"model": m, "target": t, "n_splits": int(len(combos)), "n_distinct_choices": int(len(top)),
                         "top_share": float(top.iloc[0] / len(combos)), "top_choice": top.index[0]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ LaTeX
def fmt(k, v):
    return f"{100 * v:.1f}" if k in ("CT", "CP") else f"{v:.3f}"


def write_main_table(tab, st, G, per_scheme):
    t = tab.set_index(["scheme", "model"])
    schemes = [G, "lofo", "diameter-split"]
    cols = [(s, k) for s in schemes for k in ("CT", "CP", "eta")]
    shown = {(s, k, m): fmt(k, t.loc[(s, m), f"median_{METRIC[k]}"])
             for s in schemes for m in ORDER if (s, m) in t.index for k in ("CT", "CP", "eta")}
    best_all = {c: min(float(v) for (s, k, m), v in shown.items() if (s, k) == c) for c in cols}
    best_base = {c: min(float(v) for (s, k, m), v in shown.items() if (s, k) == c and m in BASELINES) for c in cols}
    sig = st.set_index(["target", "model"])
    reps = int(G.split("-")[2].split("x")[0])
    n_dia = per_scheme["diameter-split"]["B0_APC"]["prop_id"].nunique()
    n_props = per_scheme[G]["B0_APC"]["prop_id"].nunique()
    lines = [r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
             rf" & \multicolumn{{3}}{{c}}{{Grouped {reps}$\times$5 CV ({n_props} propellers)}} & "
             r"\multicolumn{3}{c}{Leave one family out}"
             rf" & \multicolumn{{3}}{{c}}{{Diameter split ({n_dia} propellers $\ge$16\,in)}} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
             r"Model & $C_T$ (\%) & $C_P$ (\%) & $\eta$ & $C_T$ (\%) & $C_P$ (\%) & $\eta$ & $C_T$ (\%) & $C_P$ (\%) & $\eta$ \\",
             r"\midrule"]
    for m in ORDER:
        if (G, m) not in t.index:
            continue
        cells = []
        for (s, k) in cols:
            v = shown.get((s, k, m))
            if v is None:
                cells.append("--")
                continue
            c = v
            if m in BASELINES and float(v) == best_base[(s, k)]:
                c = rf"\underline{{{c}}}"
            if float(v) == best_all[(s, k)]:
                c = rf"\textbf{{{c}}}"
            if s == G and m != "B0_APC":
                c += MARK[sig.loc[(k, m), "verdict"]]
            cells.append(c)
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
        if m == "B4_km_A":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "baselines.tex").write_text("\n".join(lines) + "\n")


def write_rq1_bands(rq1):
    g = lambda band, k: rq1[f"metrics.by_J_band.{band}.{k}"]
    spec = [(r"Mean measured $C_T$", "mean_abs_CT", "{:.3f}", 1),
            (r"$C_T$ RMSE", "rmse_CT", "{:.4f}", 1),
            (r"$C_T$ error, \% of band mean", "nrmse_band_CT", "{:.1f}", 100),
            (r"$C_T$ error, \% of propeller mean", "nrmse_prop_CT", "{:.1f}", 100),
            (r"$C_P$ RMSE", "rmse_CP", "{:.4f}", 1),
            (r"$C_P$ error, \% of propeller mean", "nrmse_prop_CP", "{:.1f}", 100)]
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"$J/(P/D)$ band & low & mid & cruise \\", r"\midrule"]
    for lab, key, f, scale in spec:
        lines.append(f"{lab} & " + " & ".join(f.format(scale * g(b, key)) for b in ("low", "mid", "cruise")) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "rq1_bands.tex").write_text("\n".join(lines) + "\n")


def write_band_table(bands):
    b = bands.set_index(["model", "band"])
    show = [m for m in ("B0_APC", "B2_re_ridge", "B3_hgb", "B3_mlp", HYBRID) if m in set(bands["model"])]
    lines = [r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{$C_T$ (\%)} & \multicolumn{3}{c}{$C_P$ (\%)} & \multicolumn{3}{c}{$\eta$ RMSE} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
             r"Model & low & mid & cruise & low & mid & cruise & low & mid & cruise \\", r"\midrule"]
    for m in show:
        cells = [f"{100 * b.loc[(m, band), f'median_nrmse_prop_{c}']:.1f}" for c in ("CT", "CP") for band in ("low", "mid", "cruise")]
        cells += [f"{b.loc[(m, band), 'median_rmse_eta']:.3f}" for band in ("low", "mid", "cruise")]
        lines.append(f"{SHORT[m].replace('&', r'\&')} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "bands.tex").write_text("\n".join(lines) + "\n")


def write_run_ids(tab, G, rq1, noise):
    t = tab.set_index(["scheme", "model"])
    rid = lambda s, m: f"\\texttt{{{t.loc[(s, m), 'run_id'][:8]}}}" if (s, m) in t.index else "--"
    lines = [r"\begin{tabular}{@{}llll@{}}", r"\toprule", r"Model & Grouped CV & LOFO & Diameter \\", r"\midrule"]
    for m in ORDER:
        if (G, m) in t.index:
            lines.append(f"{SHORT[m].replace('&', r'\&')} & {rid(G, m)} & {rid('lofo', m)} & {rid('diameter-split', m)} \\\\")
    lines += [r"\midrule", rf"RQ1 analysis & \multicolumn{{3}}{{l}}{{\texttt{{{rq1['run_id'][:8]}}}}} \\",
              rf"Noise floor & \multicolumn{{3}}{{l}}{{\texttt{{{noise['run_id'][:8]}}}}} \\", r"\bottomrule", r"\end{tabular}"]
    (TAB / "run_ids.tex").write_text("\n".join(lines) + "\n")


def write_readme_table(tab, st, G):
    """results/README_results.md: the main results in Markdown, with run IDs, for the README."""
    t = tab.set_index(["scheme", "model"])
    sig = st.set_index(["target", "model"])
    sym = {"better_both": " *", "better_wilcoxon_only": " (*)", "worse_both": " x", "worse_wilcoxon_only": " (x)", "none": ""}
    rows = ["| Model | C_T NRMSE | C_P NRMSE | eta RMSE | LOFO C_T | LOFO C_P | LOFO eta | MLflow run (grouped CV) |",
            "|---|---|---|---|---|---|---|---|"]
    for m in ORDER:
        if (G, m) not in t.index:
            continue
        g, lo = t.loc[(G, m)], t.loc[("lofo", m)] if ("lofo", m) in t.index else None
        mk = lambda k: "" if m == "B0_APC" else sym[sig.loc[(k, m), "verdict"]]
        cells = [f"{100 * g['median_nrmse_CT']:.1f} %{mk('CT')}", f"{100 * g['median_nrmse_CP']:.1f} %{mk('CP')}",
                 f"{g['median_rmse_eta']:.3f}{mk('eta')}"]
        cells += ([f"{100 * lo['median_nrmse_CT']:.1f} %", f"{100 * lo['median_nrmse_CP']:.1f} %", f"{lo['median_rmse_eta']:.3f}"]
                  if lo is not None else ["--"] * 3)
        rows.append(f"| {LABEL[m].replace(chr(92) + '&', '&')} | " + " | ".join(cells) + f" | `{g['run_id'][:8]}` |")
    (config.RESULTS_DIR / "README_results.md").write_text("\n".join(rows) + "\n")


TOKEN = {"B0_APC": "apc", "B1_linear": "lin", "B2_re_ridge": "ridge", "B3_hgb": "hgb", "B3_mlp": "mlp",
         "B4_km_B": "kmB", "B4_km_A": "kmA", "H_hgb": "hyb"}
FAMILY = {"Slow Flyer": "sf", "Sport": "sp", "Thin Electric": "te"}


def num(x, d=1, scale=1.0, sign=False):
    """Number for LaTeX text; a minus sign is typeset as a real minus in text and math mode."""
    v = scale * float(x)
    s = f"{abs(v):.{d}f}"
    if v < 0 and float(s) != 0:
        return r"\ensuremath{-}" + s
    return ("+" if sign and float(s) != 0 else "") + s


def pval(p):
    return r"\ensuremath{p<0.001}" if p < 0.001 else rf"\ensuremath{{p={p:.2g}}}" if p < 0.01 else rf"\ensuremath{{p={p:.2f}}}"


def write_numbers(tab, st, hy, bands, opt, tuning, rq1, noise, G, latest):
    """paper/tables/numbers.tex: every result number used in the paper's text, as \\R{key}.

    Keys: <scheme>-<model>-<target> (scheme G grouped, L lofo, D diameter), st-<model>-<target>-{share,wp,tp},
    hy-<ref>-<target>-{share,wp,tp}, band-<model>-<band>-<target>, opt-<model>-..., tune-<model>-<target>-top,
    rq1-..., noise-....
    """
    n = {}
    t = tab.set_index(["scheme", "model"])
    for s, tok in ((G, "G"), ("lofo", "L"), ("diameter-split", "D")):
        for m in ORDER:
            if (s, m) in t.index:
                r = t.loc[(s, m)]
                n[f"{tok}-{TOKEN[m]}-CT"] = num(r["median_nrmse_CT"], 1, 100)
                n[f"{tok}-{TOKEN[m]}-CP"] = num(r["median_nrmse_CP"], 1, 100)
                n[f"{tok}-{TOKEN[m]}-eta"] = num(r["median_rmse_eta"], 3)
                n[f"{tok}-{TOKEN[m]}-rmseCT"] = num(r["median_rmse_CT"], 4)
                n[f"{tok}-{TOKEN[m]}-rmseCP"] = num(r["median_rmse_CP"], 4)
    for _, r in st.iterrows():
        key = f"st-{TOKEN[r['model']]}-{r['target']}"
        n |= {f"{key}-share": num(r["share_props_better"], 0, 100), f"{key}-wp": pval(r["wilcoxon_p_holm"]),
              f"{key}-tp": pval(r["t_p_holm"]), f"{key}-tmp": pval(r["t_median_p_holm"])}
    for _, r in hy.iterrows():
        key = f"hy-{TOKEN[r['vs']]}-{r['target']}"
        n |= {f"{key}-share": num(r["share_props_better"], 0, 100), f"{key}-wp": pval(r["wilcoxon_p_holm"]),
              f"{key}-tp": pval(r["t_p_holm"])}
    for _, r in bands.iterrows():
        key = f"band-{TOKEN[r['model']]}-{r['band']}"
        n |= {f"{key}-CT": num(r["median_nrmse_prop_CT"], 1, 100), f"{key}-CP": num(r["median_nrmse_prop_CP"], 1, 100),
              f"{key}-eta": num(r["median_rmse_eta"], 3)}
    for _, r in opt.iterrows():
        key = f"opt-{TOKEN[r['model']]}"
        n |= {f"{key}-random-CT": num(r["random_CT"], 1, 100), f"{key}-random-CP": num(r["random_CP"], 1, 100),
              f"{key}-ratio-CT": num(r["grouped_CT"] / r["random_CT"], 1), f"{key}-ratio-CP": num(r["grouped_CP"] / r["random_CP"], 1)}
    for _, r in tuning.iterrows():
        n[f"tune-{TOKEN[r['model']]}-{r['target']}-top"] = num(r["top_share"], 0, 100)
        n[f"tune-{TOKEN[r['model']]}-{r['target']}-distinct"] = str(int(r["n_distinct_choices"]))
    secs = sum(latest.loc[(G, m), "metrics.compute_seconds"] for m in ORDER if (G, m) in latest.index)
    n["runtime-G-h"] = num(secs / 3600, 1)
    n["G-repeats"] = G.split("-")[2].split("x")[0]
    n["G-splits"] = str(int(latest.loc[(G, "B0_APC"), "metrics.n_splits"]))

    q = lambda k: rq1[f"metrics.{k}"]
    for c in ("CT", "CP"):
        n |= {f"rq1-nrmse{c}": num(q(f"nrmse_{c}.median"), 1, 100), f"rq1-nrmse{c}-lo": num(q(f"nrmse_{c}.ci_lo"), 1, 100),
              f"rq1-nrmse{c}-hi": num(q(f"nrmse_{c}.ci_hi"), 1, 100), f"rq1-rmse{c}": num(q(f"rmse_{c}.median"), 4),
              f"rq1-nbias{c}": num(q(f"nbias_{c}.median"), 1, 100, sign=True),
              f"rq1-rhoRe{c}": num(q(f"spearman.e{c}_vs_log_Re75.rho"), 2), f"rq1-rhoRe{c}-lo": num(q(f"spearman.e{c}_vs_log_Re75.ci_lo"), 2),
              f"rq1-rhoRe{c}-hi": num(q(f"spearman.e{c}_vs_log_Re75.ci_hi"), 2), f"rq1-rhoJ{c}": num(q(f"spearman.e{c}_vs_J_rel.rho"), 2),
              f"rq1-rhoJ{c}-lo": num(q(f"spearman.e{c}_vs_J_rel.ci_lo"), 2), f"rq1-rhoJ{c}-hi": num(q(f"spearman.e{c}_vs_J_rel.ci_hi"), 2),
              f"rq1-relt50-nbias{c}": num(q(f"by_Re.lt50k.nbias_{c}"), 1, 100, sign=True),
              f"rq1-regt100-nbias{c}": num(q(f"by_Re.gt100k.nbias_{c}"), 1, 100, sign=True),
              f"rq1-noiseratio{c}": num(q(f"rmse_{c}.median") / noise[f"metrics.median_noise_{c}"], 0)}
        for fam, ft in FAMILY.items():
            f = fam.replace(" ", "_")
            n[f"rq1-rhoJ{c}-{ft}"] = num(q(f"spearman_J_rel_by_family.{f}.e{c}_vs_J_rel.rho"), 2, sign=True)
            for b in ("low", "mid", "cruise"):
                n[f"rq1-fam-{ft}-{b}-nbias{c}"] = num(q(f"by_family_J_band.{f}.{b}.nbias_prop_{c}"), 1, 100, sign=True)
        for b in ("low", "mid", "cruise"):
            n |= {f"rq1-band-{b}-mean{c}": num(q(f"by_J_band.{b}.mean_abs_{c}"), 3),
                  f"rq1-band-{b}-rmse{c}": num(q(f"by_J_band.{b}.rmse_{c}"), 4),
                  f"rq1-band-{b}-band{c}": num(q(f"by_J_band.{b}.nrmse_band_{c}"), 1, 100),
                  f"rq1-band-{b}-prop{c}": num(q(f"by_J_band.{b}.nrmse_prop_{c}"), 1, 100),
                  f"rq1-band-{b}-nbiasband{c}": num(q(f"by_J_band.{b}.nbias_band_{c}"), 1, 100, sign=True),
                  f"rq1-band-{b}-nbiasprop{c}": num(q(f"by_J_band.{b}.nbias_prop_{c}"), 1, 100, sign=True)}
    n["rq1-band-ratio-meanCT"] = num(q("by_J_band.low.mean_abs_CT") / q("by_J_band.cruise.mean_abs_CT"), 1)
    for c, key in (("CT0", "rel_err_CT0"), ("CP0", "rel_err_CP0")):
        n |= {f"rq1-static-{c}": num(q(f"static.{key}.median"), 1, 100, sign=True), f"rq1-static-{c}-lo": num(q(f"static.{key}.ci_lo"), 1, 100),
              f"rq1-static-{c}-hi": num(q(f"static.{key}.ci_hi"), 1, 100)}
    n |= {"rq1-peak-n": str(int(q("peak_eta.n_runs"))), "rq1-peak": num(q("peak_eta.rel_err.median"), 1, 100, sign=True),
          "rq1-peak-lo": num(q("peak_eta.rel_err.ci_lo"), 1, 100), "rq1-peak-hi": num(q("peak_eta.rel_err.ci_hi"), 1, 100)}
    for fam, ft in FAMILY.items():
        f = fam.replace(" ", "_")
        n[f"rq1-peak-{ft}"] = num(q(f"peak_eta.by_family.{f}.median_rel_err"), 1, 100, sign=True)
        n[f"rq1-peak-{ft}-share"] = num(q(f"peak_eta.by_family.{f}.share_overpredict"), 0, 100)
    n |= {"noise-pairs": str(int(noise["metrics.pairs_with_J_overlap"])), "noise-CT": num(noise["metrics.median_noise_CT"], 5),
          "noise-CP": num(noise["metrics.median_noise_CP"], 5), "noise-relCT": num(noise["metrics.median_rel_noise_CT"], 2, 100),
          "noise-relCP": num(noise["metrics.median_rel_noise_CP"], 2, 100)}

    lines = ["% Generated by scripts/05_report_tables.py from the MLflow runs; do not edit by hand.",
             f"% Experiment {config.EXPERIMENT}; grouped scheme {G}; RQ1 run {rq1['run_id']}; noise-floor run {noise['run_id']}.",
             r"\makeatletter",
             r"\newcommand{\R}[1]{\@ifundefined{r@#1}{\textbf{??\detokenize{#1}??}}{\@nameuse{r@#1}}}",
             r"\makeatother"]
    lines += [rf"\expandafter\def\csname r@{k}\endcsname{{{v}}}" for k, v in sorted(n.items())]
    (TAB / "numbers.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------ figures
def figure_boxplots(per_prop):
    """Per-propeller errors under grouped CV: C_T and C_P NRMSE and efficiency RMSE (each averaged over repeats)."""
    plotting.setup()
    models = [m for m in ORDER if m in per_prop]
    pm = {m: per_prop[m].groupby("prop_id").mean(numeric_only=True) for m in models}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=True)
    for ax, (k, title, scale) in zip(axes, (("nrmse_CT", r"$C_T$ NRMSE (%)", 100), ("nrmse_CP", r"$C_P$ NRMSE (%)", 100),
                                            ("rmse_eta", r"$\eta$ RMSE", 1))):
        data = [scale * pm[m][k].dropna().to_numpy() for m in models]
        ax.axvline(np.median(data[0]), color=plotting.NEUTRAL, lw=0.8, ls=(0, (3, 2)), zorder=0)   # APC median
        bp = ax.boxplot(data, orientation="horizontal", widths=0.55, patch_artist=True, showfliers=False,
                        medianprops={"color": plotting.INK, "lw": 1.2}, whiskerprops={"color": plotting.INK_2, "lw": 0.8},
                        capprops={"color": plotting.INK_2, "lw": 0.8}, boxprops={"lw": 0.8, "edgecolor": plotting.INK_2})
        for patch, m in zip(bp["boxes"], models):
            patch.set_facecolor(plotting.ACCENT if m == HYBRID else ("#d9d9d9" if m == "B0_APC" else "#f2f2f2"))
        ax.set_title(title)
        ax.set_xlim(0, None)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(1, len(models) + 1), [SHORT[m] for m in models])
    axes[0].invert_yaxis()
    fig.savefig(config.FIGURES_DIR / "baselines_box.pdf", metadata={"CreationDate": None})   # same file on every run
    plt.close(fig)


def figure_examples(per_prop, G):
    """Measured vs APC vs held-out predictions for a typical Thin Electric and a typical Sport propeller."""
    needed = [config.PROCESSED_DIR / "props.csv"] + [config.RESULTS_DIR / G / f"{m}_predictions.csv.gz"
                                                     for m in ("B3_hgb", HYBRID)]
    if not all(f.exists() for f in needed):
        print("No prediction files or processed data: keeping the existing figures/examples_ct.pdf.")
        return
    plotting.setup()
    b0 = per_prop["B0_APC"].groupby("prop_id").mean(numeric_only=True)
    meta = pd.read_csv(config.PROCESSED_DIR / "props.csv").set_index("prop_id")
    picks = []
    for fam in ("Thin Electric", "Sport"):
        ids = [p for p in b0.index if meta.loc[p, "family"] == fam]
        s = b0.loc[ids, "nrmse_CT"]
        picks.append((s - s.median()).abs().idxmin())
    preds = {m: pd.read_csv(config.RESULTS_DIR / G / f"{m}_predictions.csv.gz").query("repeat == 0")
             for m in ("B3_hgb", HYBRID)}
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.8), gridspec_kw={"wspace": 0.38})
    for ax, pid in zip(axes, picks):
        p0 = preds[HYBRID][preds[HYBRID]["prop_id"] == pid]
        run = p0.groupby("run_id").size().idxmax()
        r = p0[p0["run_id"] == run].sort_values("J")
        rb3 = preds["B3_hgb"].set_index(["run_id", "J"]).loc[run].sort_index()
        ax.plot(r["J"], r["CT"], "o", ms=2.8, color=plotting.INK, label="measured")
        ax.plot(r["J"], r["CT_apc"], color=plotting.NEUTRAL, lw=1.4, label="APC (B0)")
        ax.plot(rb3.index, rb3["CT_hat"], color="#f47230", lw=1.2, ls=(0, (1, 1)), label="B3 HGB")
        ax.plot(r["J"], r["CT_hat"], color=plotting.ACCENT, lw=1.4, ls="--", label="hybrid")
        ax.set_title(f"{meta.loc[pid, 'apc_name']}, {int(r['RPM'].iloc[0])} RPM")
        ax.set_xlabel(r"$J$")
    axes[0].set_ylabel(r"$C_T$")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.6,
               columnspacing=0.8)
    fig.savefig(config.FIGURES_DIR / "examples_ct.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    (config.RESULTS_DIR / "example_props.json").write_text(json.dumps(picks))


if __name__ == "__main__":
    main()
