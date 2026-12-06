"""Tags shared by every MLflow run: code version, data fingerprint and seed.

With these tags each number in the paper can be traced to the exact code commit and input data.
"""
from __future__ import annotations

import hashlib
import subprocess

from . import config


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=config.ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def git_commit() -> str:
    return _git("rev-parse", "--short", "HEAD")


COMPUTE_FILES = ("src", "scripts/01_build_dataset.py", "scripts/02_noise_floor.py", "scripts/03_rq1_apc_error.py",
                 "scripts/04_baselines.py")


def git_dirty() -> bool:
    """True if any file that computes results had uncommitted changes when the run was made."""
    return bool(_git("status", "--porcelain", "--untracked-files=no", "--", *COMPUTE_FILES))


def data_digest(path=None) -> str:
    path = path or config.PROCESSED_DIR / "points.csv"
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


def base_tags() -> dict:
    return {"git_commit": git_commit(), "git_dirty": str(git_dirty()), "data_digest": data_digest(),
            "seed": config.SEED}
