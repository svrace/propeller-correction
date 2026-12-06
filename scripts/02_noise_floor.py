"""Step 2: measurement-noise floor from repeat runs.

Two runs of the same propeller in the same campaign at RPMs within 2 % should give the same
coefficients. Where their advance-ratio ranges overlap, the second run is interpolated to the
first run's J points; the RMS difference / sqrt(2) estimates the scatter of a single measurement.

Run:  uv run python scripts/02_noise_floor.py
"""
import json
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import pandas as pd

from propcorr import config, pairing, tracking

MIN_OVERLAP = 0.05      # J
MIN_POINTS = 3

if __name__ == "__main__":
    pts = pairing.load()["points"]
    pairs = pairing.repeat_pairs(pts)
    runs = {rid: g.sort_values("J") for rid, g in pts.groupby("run_id")}
    rows = []
    for _, pr in pairs.iterrows():
        a, b = runs[pr["run_a"]], runs[pr["run_b"]]
        lo, hi = max(a["J"].min(), b["J"].min()), min(a["J"].max(), b["J"].max())
        if hi - lo < MIN_OVERLAP:
            continue
        aa = a[(a["J"] >= lo) & (a["J"] <= hi)]
        if len(aa) < MIN_POINTS:
            continue
        row = {"prop_id": pr["prop_id"], "run_a": pr["run_a"], "run_b": pr["run_b"], "n": len(aa)}
        for c in ("CT", "CP"):
            d = aa[c].to_numpy() - np.interp(aa["J"], b["J"], b[c])
            row[f"rms_diff_{c}"] = float(np.sqrt(np.mean(d ** 2)))
            row[f"noise_{c}"] = row[f"rms_diff_{c}"] / np.sqrt(2)
            row[f"rel_noise_{c}"] = row[f"noise_{c}"] / float(aa[c].abs().mean())
        rows.append(row)
    res = pd.DataFrame(rows)
    per_prop = res.groupby("prop_id")[["noise_CT", "noise_CP", "rel_noise_CT", "rel_noise_CP"]].median()
    summary = {
        "near_equal_rpm_pairs": int(len(pairs)),
        "pairs_with_J_overlap": int(len(res)),
        "props_with_usable_pairs": int(per_prop.shape[0]),
        "median_noise_CT": float(res["noise_CT"].median()),
        "median_noise_CP": float(res["noise_CP"].median()),
        "p90_noise_CT": float(res["noise_CT"].quantile(0.9)),
        "p90_noise_CP": float(res["noise_CP"].quantile(0.9)),
        "median_rel_noise_CT": float(res["rel_noise_CT"].median()),
        "median_rel_noise_CP": float(res["rel_noise_CP"].median()),
    }
    config.RESULTS_DIR.mkdir(exist_ok=True)
    res.to_csv(config.RESULTS_DIR / "noise_floor_pairs.csv", index=False)
    per_prop.to_csv(config.RESULTS_DIR / "noise_floor_per_prop.csv")
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.EXPERIMENT)
    with mlflow.start_run(run_name="noise-floor") as run:
        mlflow.set_tags({**tracking.base_tags(), "level": "analysis", "analysis": "noise-floor"})
        mlflow.log_params({"min_overlap_J": MIN_OVERLAP, "min_points": MIN_POINTS, "rpm_tol": 0.02})
        mlflow.log_metrics(summary)
        mlflow.log_artifact(str(config.RESULTS_DIR / "noise_floor_pairs.csv"))
        summary["mlflow_run_id"] = run.info.run_id
    (config.RESULTS_DIR / "noise_floor.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
