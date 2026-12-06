"""Read APC's published performance files (PER3_*.dat) and geometry files (*-PERF.PE0).

A PER3 file holds one block per RPM (1000, 2000, ...). Each block tabulates, against advance
ratio J, the efficiency Pe, thrust coefficient Ct, power coefficient Cp and dimensional
quantities, computed by APC with vortex theory and airfoil polars (not measured).
"""
from __future__ import annotations

import re
import zipfile

import numpy as np
import pandas as pd

PER3_COLUMNS = ["V_mph", "J", "Pe", "Ct", "Cp", "PWR_hp", "Torque_inlbf", "Thrust_lbf",
                "PWR_W", "Torque_Nm", "Thrust_N", "THR_PWR_gW", "Mach", "Reyn", "FOM"]
RPM_LINE = re.compile(r"PROP RPM\s*=\s*(\d+)")


def per3_name(apc_name: str) -> str:
    return f"PERFILES_WEB/PERFILES2/PER3_{apc_name}.dat"


def pe0_name(apc_name: str) -> str:
    return f"PE0-FILES_WEB/{apc_name}-PERF.PE0"


def parse_per3(text: str) -> tuple[str, pd.DataFrame]:
    """Return (code version, table with one row per tabulated point and an RPM column)."""
    lines = text.splitlines()
    version = lines[1].split()[0] if len(lines) > 1 and lines[1].split() else ""
    rows, rpm = [], None
    for ln in lines:
        m = RPM_LINE.search(ln)
        if m:
            rpm = int(m.group(1))
            continue
        toks = ln.split()
        if rpm is None or len(toks) < len(PER3_COLUMNS):
            continue
        try:
            vals = [float(t) for t in toks[: len(PER3_COLUMNS)]]
        except ValueError:
            continue
        rows.append([rpm, *vals])
    df = pd.DataFrame(rows, columns=["RPM", *PER3_COLUMNS])
    return version, df


def parse_pe0(text: str) -> dict:
    """Blade geometry: radius, hub radius, blade count and station table (inches, degrees)."""
    info: dict = {"version": text.splitlines()[1].split()[0] if len(text.splitlines()) > 1 else ""}
    rows = []
    for ln in text.splitlines():
        toks = ln.split()
        if len(toks) >= 2 and toks[0] in {"RADIUS:", "HUBRAD:", "HUBTRA:", "BLADES:"}:
            info[toks[0].rstrip(":").lower()] = float(toks[1])
            continue
        if len(toks) == 14:
            try:
                rows.append([float(t) for t in toks])
            except ValueError:
                pass
    cols = ["station", "chord", "pitch_quoted", "pitch_lete", "pitch_prather", "sweep", "rake",
            "thickness_ratio", "twist", "max_thick", "cross_section", "zhigh", "cgy", "cgz"]
    info["stations"] = pd.DataFrame(rows, columns=cols)
    return info


def geometry_descriptors(pe0: dict) -> dict:
    """Dimensionless blade-shape features from a PE0 file.

    c/R and blade angle at 25, 50 and 75 % radius, thickness ratio at 75 %, solidity at 75 %
    and the activity factor (an integral measure of blade area weighted towards the tip).
    """
    st = pe0["stations"]
    R = pe0["radius"]
    x = st["station"].to_numpy() / R
    c = st["chord"].to_numpy() / R
    pitch = st["pitch_quoted"].to_numpy()
    out = {}
    for frac in (0.25, 0.50, 0.75):
        out[f"c_R_{int(frac * 100)}"] = float(np.interp(frac, x, c))
        p_local = float(np.interp(frac, x, pitch))
        out[f"beta_{int(frac * 100)}"] = float(np.degrees(np.arctan(p_local / (2 * np.pi * frac * R))))
    out["tc_75"] = float(np.interp(0.75, x, st["thickness_ratio"].to_numpy()))
    blades = pe0.get("blades", 2.0)
    out["solidity_75"] = float(blades * out["c_R_75"] / np.pi)
    mask = x >= 0.15
    # activity factor AF = 100000/16 * integral_{0.15}^{1} (c/D) x^3 dx, with c/D = (c/R)/2
    out["activity_factor"] = float(100000 / 16 * np.trapezoid((c[mask] / 2) * x[mask] ** 3, x[mask]))
    out["blades"] = blades
    out["radius_in"] = R
    return out


def interpolate_per3(table: pd.DataFrame, rpm: float, J: np.ndarray, column: str) -> np.ndarray:
    """APC value at (rpm, J): linear in J within the two RPM blocks bracketing rpm, then linear in RPM.

    Returns NaN where rpm is outside the tabulated RPMs or J is outside either block's J range,
    so the table is never extrapolated.
    """
    J = np.atleast_1d(np.asarray(J, dtype=float))
    rpms = np.sort(table["RPM"].unique())
    out = np.full(J.shape, np.nan)
    if rpm < rpms[0] or rpm > rpms[-1]:
        return out
    lo = rpms[rpms <= rpm].max()
    hi = rpms[rpms >= rpm].min()

    def in_block(r):
        blk = table[table["RPM"] == r].sort_values("J")
        jj, vv = blk["J"].to_numpy(), blk[column].to_numpy()
        vals = np.interp(J, jj, vv)
        vals[(J < jj[0]) | (J > jj[-1])] = np.nan
        return vals

    v_lo = in_block(lo)
    if hi == lo:
        return v_lo
    v_hi = in_block(hi)
    w = (rpm - lo) / (hi - lo)
    return (1 - w) * v_lo + w * v_hi


def read_zip_text(zf: zipfile.ZipFile, name: str) -> str:
    return zf.read(name).decode("latin-1")
