"""Step 3 (RQ1): how large and how systematic are the errors of APC's published tables?

Everything here is B0 (APC as published) against UIUC measurements on the 8,499 points that lie
inside APC's tabulated RPM-J range. Errors are signed as APC minus measured, so a positive value
means APC over-predicts.

Run:  uv run python scripts/03_rq1_apc_error.py
"""
import json
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from scipy import stats

from propcorr import apc, config, evaluation as ev, pairing, plotting, tracking, uiuc

RNG = np.random.default_rng(config.SEED)


def per_prop(df):
    rows = []
    for pid, g in df.groupby("prop_id"):
        r = {"prop_id": pid, "family": g["family"].iloc[0], "volume": g["volume"].mode().iloc[0],
             "D_in": g["D_in"].iloc[0], "PD": g["PD"].iloc[0], "n": len(g)}
        for c in ("CT", "CP"):
            e = g[f"{c}_apc"] - g[c]
            r[f"rmse_{c}"] = float(np.sqrt(np.mean(e ** 2)))
            r[f"nrmse_{c}"] = r[f"rmse_{c}"] / float(g[c].abs().mean())
            r[f"nbias_{c}"] = float(e.mean()) / float(g[c].abs().mean())
        ge = g[g["CT"] >= ev.ETA_MIN_CT]
        e = ge["eta_apc"] - ge["eta"]
        r["rmse_eta"] = float(np.sqrt(np.mean(e ** 2))) if len(ge) else np.nan
        r["bias_eta"] = float(e.mean()) if len(ge) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def band_table(df):
    """APC's error by J band, median over propellers, with three scales:

    rmse_*        absolute RMSE of the coefficient;
    nrmse_band_*  RMSE / the band's own mean |C|  (grows wherever C itself is small, e.g. in cruise);
    nrmse_prop_*  RMSE / the propeller's overall mean |C|, the same fixed denominator as the headline NRMSE,
                  so bands are compared on one scale.
    """
    df = df.copy()
    for c in ("CT", "CP"):
        df[f"s_{c}"] = df.groupby("prop_id")[c].transform(lambda s: s.abs().mean())
    out = {}
    for b, g in df.groupby("band"):
        rows = []
        for _, h in g.groupby("prop_id"):
            r = {}
            for c in ("CT", "CP"):
                e = h[f"{c}_apc"] - h[c]
                rmse, m, s = float(np.sqrt(np.mean(e ** 2))), float(h[c].abs().mean()), float(h[f"s_{c}"].iloc[0])
                r |= {f"mean_abs_{c}": m, f"rmse_{c}": rmse, f"nrmse_band_{c}": rmse / m, f"nrmse_prop_{c}": rmse / s,
                      f"nbias_band_{c}": float(e.mean()) / m, f"nbias_prop_{c}": float(e.mean()) / s}
            rows.append(r)
        bp = pd.DataFrame(rows)
        out[b] = {k: float(v) for k, v in bp.median().items()} | {"n_points": int(len(g)), "n_props": int(len(bp))}
    return out


def med_ci(v):
    lo, hi = ev.bootstrap_median_ci(v, seed=config.SEED)
    return {"median": float(np.median(v)), "ci_lo": lo, "ci_hi": hi, "n": int(len(v))}


def cluster_spearman(df, x, y, n_boot=1000):
    """Spearman correlation with a propeller-cluster bootstrap 95 % CI."""
    rho = stats.spearmanr(df[x], df[y]).statistic
    ids = df["prop_id"].unique()
    groups = {k: g for k, g in df.groupby("prop_id")}
    boots = []
    for _ in range(n_boot):
        s = pd.concat([groups[i] for i in RNG.choice(ids, len(ids), replace=True)])
        boots.append(stats.spearmanr(s[x], s[y]).statistic)
    return {"rho": float(rho), "ci_lo": float(np.quantile(boots, 0.025)), "ci_hi": float(np.quantile(boots, 0.975))}


def peak_efficiency(df):
    """Per run: measured peak efficiency versus APC's peak over the same J points (interior peaks only)."""
    rows = []
    for rid, g in df.groupby("run_id"):
        g = g.sort_values("J")
        if len(g) < 5:
            continue
        i = int(np.argmax(g["eta"].to_numpy()))
        if i in (0, len(g) - 1):            # peak not resolved inside the measured range
            continue
        rows.append({"run_id": rid, "prop_id": g["prop_id"].iloc[0], "family": g["family"].iloc[0],
                     "eta_max_meas": float(g["eta"].iloc[i]), "eta_max_apc": float(g["eta_apc"].max()),
                     "J_peak_meas": float(g["J"].iloc[i]), "J_peak_apc": float(g["J"].iloc[int(np.argmax(g["eta_apc"]))])})
    r = pd.DataFrame(rows)
    r["rel_err"] = (r["eta_max_apc"] - r["eta_max_meas"]) / r["eta_max_meas"]
    return r


def static_comparison(static, props):
    """APC's J = 0 values versus UIUC static tests at the same RPM."""
    pz = uiuc.open_zip(config.APC_PERF_ZIP)
    rows = []
    for _, p in props.iterrows():
        _, table = apc.parse_per3(apc.read_zip_text(pz, apc.per3_name(p["apc_name"])))
        s = static[static["prop_id"] == p["prop_id"]]
        for _, row in s.iterrows():
            ct = apc.interpolate_per3(table, row["RPM"], np.array([0.0]), "Ct")[0]
            cp = apc.interpolate_per3(table, row["RPM"], np.array([0.0]), "Cp")[0]
            if np.isfinite(ct):
                rows.append({"prop_id": p["prop_id"], "family": p["family"], "RPM": row["RPM"],
                             "CT0": row["CT"], "CP0": row["CP"], "CT0_apc": ct, "CP0_apc": cp})
    r = pd.DataFrame(rows)
    r["rel_err_CT0"] = (r["CT0_apc"] - r["CT0"]) / r["CT0"]
    r["rel_err_CP0"] = (r["CP0_apc"] - r["CP0"]) / r["CP0"]
    return r


def fig_error_vs_jrel(df, path):
    plotting.setup()
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), sharex=True)
    bins = np.arange(0.1, 1.25, 0.1)
    for ax, c, lab in zip(axes, ("CT", "CP"), (r"$C_T$", r"$C_P$")):
        ax.axhline(0, color=plotting.INK_2, lw=0.8)
        for fam, col in plotting.FAMILY_COLORS.items():
            g = df[df["family"] == fam]
            rel = (g[f"{c}_apc"] - g[c]) / g.groupby("prop_id")[c].transform(lambda s: s.abs().mean())
            b = pd.cut(g["J_rel"], bins)
            q = rel.groupby(b, observed=True).quantile([0.25, 0.5, 0.75]).unstack()
            x = np.array([iv.mid for iv in q.index])
            ax.fill_between(x, 100 * q[0.25], 100 * q[0.75], color=col, alpha=0.15, lw=0)
            ax.plot(x, 100 * q[0.5], color=col, marker=plotting.FAMILY_MARKERS[fam], ms=2.5, lw=1.2, label=fam)
        ax.set_title(f"APC $-$ measured, {lab}")
        ax.set_xlabel(r"$J/(P/D)$")
    axes[0].set_ylabel("% of propeller mean")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               handlelength=1.5, columnspacing=1.0)
    fig.savefig(path)
    plt.close(fig)


def fig_peak_eta(peak, path):
    plotting.setup()
    pp = peak.groupby(["prop_id", "family"])[["eta_max_meas", "eta_max_apc"]].median().reset_index()
    fig, ax = plt.subplots(figsize=(1.75, 1.75))
    lim = (0.35, 0.85)
    ax.plot(lim, lim, color=plotting.INK_2, lw=0.8)
    for fam, col in plotting.FAMILY_COLORS.items():
        g = pp[pp["family"] == fam]
        ax.scatter(g["eta_max_meas"], g["eta_max_apc"], s=10, color=col, marker=plotting.FAMILY_MARKERS[fam],
                   edgecolor="white", linewidth=0.4, label=fam, zorder=3)
    ax.set(xlim=lim, ylim=lim, xlabel=r"measured $\eta_{max}$", ylabel=r"APC $\eta_{max}$")
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="lower right", handletextpad=0.2, borderaxespad=0.1)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    data = pairing.load()
    df = data["points"]
    df = df[df["in_range"]].copy()
    df["band"] = ev.j_band(df["J_rel"]).to_numpy()
    pp = per_prop(df)

    out = {"n_points": int(len(df)), "n_props": int(pp.shape[0])}
    for col in ("nrmse_CT", "nrmse_CP", "nbias_CT", "nbias_CP", "rmse_CT", "rmse_CP", "rmse_eta", "bias_eta"):
        out[col] = med_ci(pp[col].dropna())
    out["share_props_overpredict_CT"] = float((pp["nbias_CT"] > 0).mean())
    out["share_props_overpredict_CP"] = float((pp["nbias_CP"] > 0).mean())
    out["by_family"] = {fam: {c: float(g[c].median()) for c in ("nrmse_CT", "nrmse_CP", "nbias_CT", "nbias_CP", "bias_eta")}
                        | {"n_props": int(len(g))} for fam, g in pp.groupby("family")}
    out["by_campaign"] = {vol: {c: float(g[c].median()) for c in ("nrmse_CT", "nrmse_CP", "nbias_CT", "nbias_CP")}
                          | {"n_props": int(len(g))} for vol, g in pp.groupby("volume")}
    out["by_J_band"] = band_table(df)
    out["by_family_J_band"] = {fam: band_table(g) for fam, g in df.groupby("family")}
    df["re_bin"] = pd.cut(df["Re75"], [0, 50e3, 100e3, np.inf], labels=["<50k", "50-100k", ">100k"])
    out["by_Re"] = {str(b): {c: float(per_prop(g)[c].median()) for c in ("nrmse_CT", "nrmse_CP", "nbias_CT", "nbias_CP")}
                    | {"n_points": int(len(g))} for b, g in df.groupby("re_bin", observed=True)}
    df["eCT"], df["eCP"] = df["CT_apc"] - df["CT"], df["CP_apc"] - df["CP"]
    out["spearman"] = {f"{e}_vs_{x}": cluster_spearman(df, x, e) for e in ("eCT", "eCP") for x in ("log_Re75", "J_rel")}
    # the pooled J correlation can hide opposite slopes in different families
    out["spearman_J_rel_by_family"] = {fam: {f"{e}_vs_J_rel": cluster_spearman(g, "J_rel", e) for e in ("eCT", "eCP")}
                                       for fam, g in df.groupby("family")}

    peak = peak_efficiency(df)
    peak_pp = peak.groupby("prop_id")["rel_err"].median()
    out["peak_eta"] = {"n_runs": int(len(peak)), "n_props": int(peak_pp.shape[0]),
                       "rel_err": med_ci(peak_pp), "share_props_overpredict": float((peak_pp > 0).mean()),
                       "J_peak_shift_median": float((peak["J_peak_apc"] - peak["J_peak_meas"]).median())}
    fam_pp = peak.groupby(["prop_id", "family"])["rel_err"].median().reset_index()
    out["peak_eta"]["by_family"] = {fam: {"median_rel_err": float(g["rel_err"].median()),
                                          "share_overpredict": float((g["rel_err"] > 0).mean()), "n_props": int(len(g))}
                                    for fam, g in fam_pp.groupby("family")}
    stat = static_comparison(data["static"], data["props"])
    st_pp = stat.groupby("prop_id")[["rel_err_CT0", "rel_err_CP0"]].median()
    out["static"] = {"n_points": int(len(stat)), "n_props": int(st_pp.shape[0]),
                     "rel_err_CT0": med_ci(st_pp["rel_err_CT0"]), "rel_err_CP0": med_ci(st_pp["rel_err_CP0"])}

    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.FIGURES_DIR.mkdir(exist_ok=True)
    pp.to_csv(config.RESULTS_DIR / "rq1_per_prop.csv", index=False)
    peak.to_csv(config.RESULTS_DIR / "rq1_peak_eta.csv", index=False)
    stat.to_csv(config.RESULTS_DIR / "rq1_static.csv", index=False)
    fig_error_vs_jrel(df, config.FIGURES_DIR / "rq1_error_vs_jrel.pdf")
    fig_peak_eta(peak, config.FIGURES_DIR / "rq1_peak_eta.pdf")

    flat = {}
    def walk(prefix, obj):
        for k, v in obj.items():
            key = f"{prefix}{k}".replace(" ", "_").replace("<", "lt").replace(">", "gt").replace("-", "_")
            if isinstance(v, dict):
                walk(key + ".", v)
            elif isinstance(v, (int, float)) and np.isfinite(v):
                flat[key] = float(v)
    walk("", out)
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.EXPERIMENT)
    with mlflow.start_run(run_name="rq1-apc-error") as run:
        mlflow.set_tags({**tracking.base_tags(), "level": "analysis", "analysis": "rq1"})
        mlflow.log_metrics(flat)
        for f in ("rq1_per_prop.csv", "rq1_peak_eta.csv", "rq1_static.csv"):
            mlflow.log_artifact(str(config.RESULTS_DIR / f))
        for f in ("rq1_error_vs_jrel.pdf", "rq1_peak_eta.pdf"):
            mlflow.log_artifact(str(config.FIGURES_DIR / f))
        out["mlflow_run_id"] = run.info.run_id
    (config.RESULTS_DIR / "rq1_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
