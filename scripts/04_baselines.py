"""Step 4: evaluate baselines B0-B4 and the hybrid model under leakage-free validation.

Validation schemes (each is one parent MLflow run with one nested run per model):
  grouped-cv-10x5  repeated 5-fold GroupKFold over propellers, 10 repeats (50 splits)
  lofo             leave one propeller family out (Sport, Slow Flyer, Thin Electric)
  diameter-split   train on propellers <= 14 in, test on propellers >= 16 in
  random-kfold     point-wise 5-fold CV, run only to show how optimistic it is (leaky)

Tuned models (B2, B3, hybrid) all get the same budget: a random search over the same number of candidate
settings with propeller-grouped inner folds, scored by the mean per-propeller NRMSE (models.py).

Each split is checkpointed in results/<scheme>/_ckpt/<model>/ (not in git), so an interrupted run resumes
where it stopped. A model's MLflow run is written once all its splits are done; it holds the search space,
every split's selected hyperparameters (artifact selected_params.csv), fold-level scores and the summary.

Run:  uv run python scripts/04_baselines.py                    (several hours on 2 cores)
      uv run python scripts/04_baselines.py --quick            (1 repeat; smoke test)
      uv run python scripts/04_baselines.py --schemes lofo --models B3_mlp,H_hgb
      uv run python scripts/04_baselines.py --fresh            (discard checkpoints and start over)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import warnings

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore")          # also silences convergence warnings in worker processes

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from propcorr import config, evaluation as ev, models, pairing, tracking

warnings.filterwarnings("ignore")

FACTORIES = {
    "B0_APC": models.APCAsPublished,
    "B1_linear": models.GlobalLinear,
    "B2_re_ridge": models.ReynoldsRidge,
    "B3_hgb": models.DataDrivenHGB,
    "B3_mlp": models.DataDrivenMLP,
    "B4_km_B": lambda: models.KedarisettyManathara("B"),
    "B4_km_A": lambda: models.KedarisettyManathara("A"),
    "H_hgb": models.HybridHGB,
}
PRED_COLS = ["prop_id", "run_id", "RPM", "J", "J_rel", "family", "volume", "CT", "CP", "eta", "CT_apc", "CP_apc"]


def random_kfold(df, seed=config.SEED):
    for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(df)):
        yield 0, f, tr, te


def model_params(name: str) -> dict:
    """What a model's MLflow run records as parameters: the tuning protocol and search space."""
    cls = FACTORIES[name]()
    p = {"model": name}
    space = getattr(cls, "space", None)
    if space:
        p |= {"tuning": "RandomizedSearchCV", "n_iter": models.N_ITER, "inner_cv": "GroupKFold(3) by propeller",
              "inner_score": "mean per-propeller NRMSE"}
        p |= {f"space.{k}": v for k, v in models.describe_space(space).items()}
    return p


def run_split(name, df, split):
    r, f, tr, te = split[:4]
    t0 = time.time()
    model = FACTORIES[name]()
    train, test = df.iloc[tr], df.iloc[te]
    model.fit(train)
    pred = model.predict(test)
    pp = ev.per_prop_errors(test, pred).assign(repeat=r, fold=f)
    holdout = split[4] if len(split) > 4 else ""
    if holdout:
        pp["holdout"] = holdout
    sel = [{"repeat": r, "fold": f, "holdout": holdout, "target": t, "name": k, "value": v}
           for t, d in getattr(model, "selected", {}).items() for k, v in d.items()]
    preds = test[PRED_COLS].assign(CT_hat=pred["CT"], CP_hat=pred["CP"], repeat=r, fold=f)
    return {"per_prop": pp, "pred": preds, "selected": sel, "n_train": len(tr), "n_test": len(te),
            "seconds": time.time() - t0}


def fold_metrics(per_prop: pd.DataFrame) -> pd.DataFrame:
    """Per split: mean and median across that split's test propellers of the errors the paper reports."""
    rows = []
    for (r, f), g in per_prop.groupby(["repeat", "fold"], sort=True):
        row = {"repeat": r, "fold": f}
        for k in ("CT", "CP"):
            row |= {f"fold_mean_nrmse_{k}": g[f"nrmse_{k}"].mean(), f"fold_median_nrmse_{k}": g[f"nrmse_{k}"].median(),
                    f"fold_mean_rmse_{k}": g[f"rmse_{k}"].mean()}
        row |= {"fold_mean_rmse_eta": g["rmse_eta"].mean(), "fold_median_rmse_eta": g["rmse_eta"].median()}
        rows.append(row)
    return pd.DataFrame(rows)


def selection_summary(sel: pd.DataFrame) -> dict:
    """How often each value was chosen (categorical) or the median and range of the choices (numeric)."""
    out = {}
    for (t, n), g in sel.groupby(["target", "name"]):
        v = pd.to_numeric(g["value"], errors="coerce")
        if v.notna().all() and g["value"].nunique() > 3:
            out[f"{t}.{n}"] = {"median": float(v.median()), "min": float(v.min()), "max": float(v.max())}
        else:
            out[f"{t}.{n}"] = {str(k): int(c) for k, c in g["value"].astype(str).value_counts().items()}
    return out


def parent_run(scheme, df, tags, ckpt_root):
    path = ckpt_root / "parent_run_id.txt"
    if path.exists():
        return path.read_text().strip()
    with mlflow.start_run(run_name=scheme, tags={**tags, "scheme": scheme, "level": "scheme"}) as run:
        mlflow.log_input(mlflow.data.from_pandas(df, name="uiuc-apc-paired", targets="CT"), context="evaluation")
    path.write_text(run.info.run_id)
    return run.info.run_id


def evaluate(scheme: str, split_list: list, df: pd.DataFrame, name: str, tags: dict, out_dir):
    ckpt = out_dir / "_ckpt" / name
    ckpt.mkdir(parents=True, exist_ok=True)
    done = ckpt / "done.json"
    if done.exists():
        print(f"[{scheme}] {name}: already logged as run {json.loads(done.read_text())['run_id'][:8]}", flush=True)
        return
    stamp = {"git_commit": tags["git_commit"], "data_digest": tags["data_digest"], "n_iter": models.N_ITER}
    parts, t_start = [], time.time()
    for i, split in enumerate(split_list):
        path = ckpt / f"split_{split[0]:02d}_{split[1]:02d}.pkl"
        if path.exists():
            part = pd.read_pickle(path)
            if part["stamp"] != stamp:
                raise SystemExit(f"{path} was made with {part['stamp']}, now {stamp}: rerun with --fresh")
        else:
            part = run_split(name, df, split) | {"stamp": stamp}
            pd.to_pickle(part, path.with_suffix(".tmp"))
            os.replace(path.with_suffix(".tmp"), path)               # a split is either saved whole or not at all
            eta_min = (time.time() - t_start) / (i + 1) * (len(split_list) - i - 1) / 60
            print(f"[{scheme}] {name:12s} split {i + 1:2d}/{len(split_list)}  {part['seconds']:6.1f}s  "
                  f"(about {eta_min:4.0f} min left for this model)", flush=True)
        parts.append(part)

    per_prop = pd.concat([p["per_prop"] for p in parts], ignore_index=True)
    preds = pd.concat([p["pred"] for p in parts], ignore_index=True)
    sel = pd.DataFrame([s for p in parts for s in p["selected"]])
    folds = fold_metrics(per_prop)
    summary = ev.summarize(per_prop.groupby("prop_id").mean(numeric_only=True).reset_index())

    per_prop.to_csv(out_dir / f"{name}_per_prop.csv", index=False)
    preds.to_csv(out_dir / f"{name}_predictions.csv.gz", index=False)
    folds.to_csv(out_dir / f"{name}_folds.csv", index=False)
    files = [f"{name}_per_prop.csv", f"{name}_folds.csv"]
    if len(sel):
        sel.to_csv(out_dir / f"{name}_selected_params.csv", index=False)
        (out_dir / f"{name}_selection_summary.json").write_text(json.dumps(selection_summary(sel), indent=2))
        files += [f"{name}_selected_params.csv", f"{name}_selection_summary.json"]

    pid = parent_run(scheme, df, tags, out_dir / "_ckpt")
    with mlflow.start_run(run_name=name, parent_run_id=pid,
                          tags={**tags, "scheme": scheme, "model": name, "level": "model"}) as run:
        mlflow.log_params(model_params(name))
        for step, row in folds.reset_index(drop=True).iterrows():
            mlflow.log_metrics({k: float(v) for k, v in row.items() if k.startswith("fold_") and np.isfinite(v)},
                               step=int(step))
        mlflow.log_metrics(summary)
        mlflow.log_metrics({"n_splits": len(split_list), "mean_n_train": float(np.mean([p["n_train"] for p in parts])),
                            "mean_n_test": float(np.mean([p["n_test"] for p in parts])),
                            "compute_seconds": float(sum(p["seconds"] for p in parts))})
        for fn in files:
            mlflow.log_artifact(str(out_dir / fn))
    done.write_text(json.dumps({"run_id": run.info.run_id}))
    print(f"[{scheme}] {name:12s} logged as run {run.info.run_id[:8]}  "
          f"CT {summary['median_nrmse_CT']:.3f}  CP {summary['median_nrmse_CP']:.3f}  "
          f"eta {summary['median_rmse_eta']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="one repeat only (smoke test)")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--schemes", default="grouped,lofo,diameter-split,random-kfold")
    ap.add_argument("--models", default=",".join(FACTORIES))
    ap.add_argument("--fresh", action="store_true", help="delete checkpoints of the selected schemes first")
    args = ap.parse_args()

    df = pairing.load()["points"]
    df = df[df["in_range"]].reset_index(drop=True)          # same points for every model
    tags = {k: str(v) for k, v in {**tracking.base_tags(), "n_points": len(df),
                                   "n_props": df["prop_id"].nunique()}.items()}
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.EXPERIMENT)
    reps = 1 if args.quick else args.repeats
    grouped = f"grouped-cv-{reps}x5"
    schemes = {
        grouped: (lambda: ev.repeated_group_kfold(df["prop_id"], 5, reps, config.SEED), list(FACTORIES)),
        "lofo": (lambda: ev.leave_one_family_out(df), list(FACTORIES)),
        "diameter-split": (lambda: ev.diameter_split(df), list(FACTORIES)),
        "random-kfold": (lambda: random_kfold(df), ["B3_hgb", "H_hgb"]),
    }
    wanted = set(args.models.split(","))
    for s in args.schemes.split(","):
        s = grouped if s == "grouped" else s
        splits, names = schemes[s]
        out_dir = config.RESULTS_DIR / s
        if args.fresh and (out_dir / "_ckpt").exists():
            shutil.rmtree(out_dir / "_ckpt")
        out_dir.mkdir(parents=True, exist_ok=True)
        split_list = list(splits())
        for name in names:
            if name in wanted:
                evaluate(s, split_list, df, name, tags, out_dir)


if __name__ == "__main__":
    main()
