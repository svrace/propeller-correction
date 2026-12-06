"""Paths, constants and the random seed used everywhere in the project."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = Path(os.environ.get("PROPCORR_RAW", ROOT / "data" / "raw"))
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = Path(os.environ.get("PROPCORR_RESULTS", ROOT / "results"))   # override only for smoke tests
FIGURES_DIR = ROOT / "figures"

UIUC_ZIP = RAW_DIR / "UIUC-propDB.zip"
APC_PERF_ZIP = RAW_DIR / "PERFILES_WEB-202602.zipx"   # LZMA-compressed zip, readable with zipfile
APC_GEOM_ZIP = RAW_DIR / "PE0-FILES_WEB-202602.zipx"

SEED = 0

# Air properties used to compute Reynolds and Mach numbers (ISA sea level).
# The UIUC tests ran at local conditions; these values give a consistent feature, not the exact test value.
NU_AIR = 1.4607e-5      # kinematic viscosity, m^2/s
A_SOUND = 340.29        # speed of sound, m/s
INCH = 0.0254           # m

# UIUC file prefix -> APC file-name suffix and family label.
# Only naming that maps one-to-one onto APC files is used; free-flight (apcff, apc29ff) and
# carbon-fiber (apccf) entries are excluded because their APC names are ambiguous.
FAMILIES = {
    "apce": ("E", "Thin Electric"),
    "apcsf": ("SF", "Slow Flyer"),
    "apcsp": ("", "Sport"),
}

MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
# Final-paper runs. The progress report used the experiment "propcorr-baselines",
# which stays in mlflow.db unchanged.
EXPERIMENT = os.environ.get("PROPCORR_EXPERIMENT", "propcorr-final")
