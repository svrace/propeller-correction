"""Pair UIUC wind-tunnel measurements with APC's published predictions.

Output is one row per measured point (propeller, run, J) carrying the measured coefficients,
APC's coefficients interpolated to the same RPM and J, flow features and blade geometry.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import apc, config, uiuc

STATIC_RPM_TOL = 150.0    # RPM; about half the median spacing of static test points (282 RPM)


def static_at_rpm(st: pd.DataFrame, rpm: float, tol: float = STATIC_RPM_TOL) -> tuple[float, float, bool]:
    """Static CT and CP of one static test at a wind-tunnel RPM.

    Linear interpolation inside the static RPM sweep; within `tol` RPM outside it, the nearest
    measured end point; beyond that, NaN. (np.interp alone would silently clamp at any distance.)
    Returns (CT0, CP0, inside_sweep).
    """
    s = st.sort_values("RPM")
    r = s["RPM"].to_numpy(dtype=float)
    if len(r) == 0 or rpm < r[0] - tol or rpm > r[-1] + tol:
        return np.nan, np.nan, False
    ct = float(np.interp(rpm, r, s["CT"].to_numpy(dtype=float)))
    cp = float(np.interp(rpm, r, s["CP"].to_numpy(dtype=float)))
    return ct, cp, bool(r[0] <= rpm <= r[-1])


def _flow_features(df: pd.DataFrame) -> pd.DataFrame:
    """Reynolds number at 75 % radius and helical tip Mach number from J, RPM and geometry."""
    n = df["RPM"] / 60.0                                   # rev/s
    D = df["D_in"] * config.INCH
    R = D / 2
    V = df["J"] * n * D                                    # airspeed, m/s
    omega = 2 * np.pi * n
    c75 = df["c_R_75"] * R
    v75 = np.sqrt(V ** 2 + (0.75 * omega * R) ** 2)
    df["Re75"] = v75 * c75 / config.NU_AIR
    df["log_Re75"] = np.log10(df["Re75"])
    df["Mach_tip"] = np.sqrt(V ** 2 + (omega * R) ** 2) / config.A_SOUND
    df["V_ms"] = V
    return df


def build(raw_dir: Path | None = None) -> dict:
    """Read the three archives and return points, propellers, static tests and an inventory."""
    raw_dir = Path(raw_dir or config.RAW_DIR)
    uz = uiuc.open_zip(raw_dir / config.UIUC_ZIP.name)
    pz = uiuc.open_zip(raw_dir / config.APC_PERF_ZIP.name)
    gz = uiuc.open_zip(raw_dir / config.APC_GEOM_ZIP.name)
    perf_names, geom_names = set(pz.namelist()), set(gz.namelist())

    groups: dict[tuple[str, str], list[uiuc.UiucFile]] = collections.defaultdict(list)
    for f in uiuc.list_files(uz):
        groups[(f.prefix, f.size)].append(f)

    points, props, statics, excluded = [], [], [], []
    versions = collections.Counter()
    for (prefix, size), files in sorted(groups.items()):
        runs = [f for f in files if f.kind == "run"]
        if not runs:
            continue
        if prefix not in config.FAMILIES:
            excluded.append(f"{prefix}_{size}")
            continue
        suffix, family = config.FAMILIES[prefix]
        apc_name = size.replace(".", "") + suffix
        if apc.per3_name(apc_name) not in perf_names:
            excluded.append(f"{prefix}_{size}")
            continue
        version, table = apc.parse_per3(apc.read_zip_text(pz, apc.per3_name(apc_name)))
        versions[version] += 1
        geom = None
        if apc.pe0_name(apc_name) in geom_names:
            geom = apc.geometry_descriptors(apc.parse_pe0(apc.read_zip_text(gz, apc.pe0_name(apc_name))))
        d_in, p_in = uiuc.parse_size(size)
        prop_id = f"{prefix}_{size}"

        st = [uiuc.read_table(uz, f.name).assign(volume=f.volume, testid=f.testid)
              for f in files if f.kind == "static"]
        st = pd.concat(st, ignore_index=True).sort_values("RPM") if st else pd.DataFrame()
        if len(st):
            statics.append(st.assign(prop_id=prop_id))

        prop_row = {"prop_id": prop_id, "apc_name": apc_name, "family": family, "D_in": d_in,
                    "P_in": p_in, "PD": p_in / d_in, "apc_version": version,
                    "volumes": ",".join(sorted({f.volume for f in runs})),
                    "n_runs": len(runs), "has_static": bool(len(st)), "has_pe0": geom is not None,
                    "CT0_med": float(st["CT"].median()) if len(st) else np.nan,
                    "CP0_med": float(st["CP"].median()) if len(st) else np.nan}
        if geom:
            prop_row.update(geom)
        props.append(prop_row)

        for f in runs:
            t = uiuc.read_table(uz, f.name)
            t = t.rename(columns={"eta": "eta"})
            t["prop_id"], t["family"], t["volume"] = prop_id, family, f.volume
            t["run_id"], t["testid"], t["RPM"] = Path(f.name).stem, f.testid, f.rpm
            for col_in, col_out in (("Ct", "CT_apc"), ("Cp", "CP_apc"), ("Pe", "eta_apc"),
                                    ("Reyn", "Re75_apc"), ("Mach", "Mach_apc")):
                t[col_out] = apc.interpolate_per3(table, f.rpm, t["J"].to_numpy(), col_in)
            if len(st):
                # static test of the same campaign as this run (one propeller has tests in two campaigns)
                same = st[st["volume"] == f.volume]
                t["CT0_rpm"], t["CP0_rpm"], t["static_in_sweep"] = static_at_rpm(same if len(same) else st, f.rpm)
            points.append(t)

    props_df = pd.DataFrame(props)
    pts = pd.concat(points, ignore_index=True)
    pts = pts.merge(props_df.drop(columns=["family"]), on="prop_id", how="left")
    pts["in_range"] = pts["CT_apc"].notna() & pts["CP_apc"].notna()
    pts = _flow_features(pts)
    pts["J_rel"] = pts["J"] / pts["PD"]                    # fraction of geometric pitch advance
    pts["dCT"] = pts["CT"] - pts["CT_apc"]
    pts["dCP"] = pts["CP"] - pts["CP_apc"]
    pts["eta_calc"] = pts["J"] * pts["CT"] / pts["CP"]
    static_df = pd.concat(statics, ignore_index=True) if statics else pd.DataFrame()

    inventory = {
        "matched_propellers": int(len(props_df)),
        "by_family": props_df["family"].value_counts().to_dict(),
        "diameter_in": [float(props_df["D_in"].min()), float(props_df["D_in"].max())],
        "wind_tunnel_runs": int(pts["run_id"].nunique()),
        "measured_points": int(len(pts)),
        "points_inside_apc_range": int(pts["in_range"].sum()),
        "with_static": int(props_df["has_static"].sum()),
        "with_pe0": int(props_df["has_pe0"].sum()),
        "apc_versions": dict(versions),
        "repeat_run_pairs": int(len(repeat_pairs(pts))),
        "runs_static_outside_sweep": int((~pts.groupby("run_id")["static_in_sweep"].first().astype(bool)).sum()),
        "runs_static_beyond_tol": int(pts.groupby("run_id")["CT0_rpm"].first().isna().sum()),
        "excluded": excluded,
    }
    return {"points": pts, "props": props_df, "static": static_df, "inventory": inventory}


def repeat_pairs(pts: pd.DataFrame, tol: float = 0.02) -> pd.DataFrame:
    """Pairs of runs of the same propeller in the same campaign with RPM within tol (relative)."""
    runs = pts.groupby("run_id").agg(prop_id=("prop_id", "first"), volume=("volume", "first"),
                                     RPM=("RPM", "first"), Jmin=("J", "min"), Jmax=("J", "max")).reset_index()
    out = []
    for (_, _), g in runs.groupby(["prop_id", "volume"]):
        g = g.sort_values("RPM").to_dict("records")
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g[i], g[j]
                if abs(a["RPM"] - b["RPM"]) <= tol * max(a["RPM"], b["RPM"]):
                    lo, hi = max(a["Jmin"], b["Jmin"]), min(a["Jmax"], b["Jmax"])
                    out.append({"prop_id": a["prop_id"], "run_a": a["run_id"], "run_b": b["run_id"],
                                "rpm_a": a["RPM"], "rpm_b": b["RPM"], "J_overlap": max(0.0, hi - lo)})
    return pd.DataFrame(out)


def save(result: dict, out_dir: Path | None = None) -> None:
    out_dir = Path(out_dir or config.PROCESSED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    result["points"].to_csv(out_dir / "points.csv", index=False)
    result["props"].to_csv(out_dir / "props.csv", index=False)
    result["static"].to_csv(out_dir / "static.csv", index=False)
    (out_dir / "inventory.json").write_text(json.dumps(result["inventory"], indent=2))


def load(out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir or config.PROCESSED_DIR)
    return {"points": pd.read_csv(out_dir / "points.csv"),
            "props": pd.read_csv(out_dir / "props.csv"),
            "static": pd.read_csv(out_dir / "static.csv"),
            "inventory": json.loads((out_dir / "inventory.json").read_text())}
