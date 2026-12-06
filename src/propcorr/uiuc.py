"""Read the UIUC Propeller Database archive (wind-tunnel runs, static tests, geometry).

File names follow  volume-N/data/<prefix>_<D>x<P>_<testid>_<RPM>.txt  for wind-tunnel runs,
<prefix>_<D>x<P>_static_<testid>.txt for static tests and <prefix>_<D>x<P>_geom.txt for geometry.
Volume 4 writes decimal pitches without the dot (13x65 = 13 x 6.5 in).
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass

import pandas as pd

PATTERN = re.compile(r"UIUC-propDB/(volume-[124])/data/(apc[a-z0-9]*)_([0-9.]+x[0-9.]+)_(.+)\.txt$")
CAMPAIGN_YEARS = {"volume-1": "2005-2008", "volume-2": "2009-2015", "volume-4": "2021-2022"}


@dataclass(frozen=True)
class UiucFile:
    name: str          # path inside the zip
    volume: str        # volume-1, volume-2 or volume-4
    prefix: str        # apce, apcsf, apcsp, ...
    size: str          # e.g. 10x5, 11x5.5, 13x65
    kind: str          # run, static or geom
    testid: str        # e.g. kt0821 (empty for geometry)
    rpm: int | None    # nominal RPM of a wind-tunnel run


def parse_size(size: str) -> tuple[float, float]:
    """Diameter and pitch in inches from a UIUC size string; '13x65' means 13 x 6.5."""
    d_str, p_str = size.split("x")
    d, p = float(d_str), float(p_str)
    if p > 1.5 * d:          # pitch written without its decimal point (Volume 4)
        p /= 10.0
    return d, p


def list_files(zf: zipfile.ZipFile) -> list[UiucFile]:
    out = []
    for name in zf.namelist():
        m = PATTERN.match(name)
        if not m:
            continue
        volume, prefix, size, rest = m.groups()
        if rest == "geom":
            out.append(UiucFile(name, volume, prefix, size, "geom", "", None))
        elif rest.startswith("static"):
            out.append(UiucFile(name, volume, prefix, size, "static", rest.split("_")[-1], None))
        else:
            parts = rest.split("_")
            if len(parts) == 2 and parts[1].isdigit():
                out.append(UiucFile(name, volume, prefix, size, "run", parts[0], int(parts[1])))
    return out


def read_table(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    """Whitespace table with a one-line header (J CT CP eta, RPM CT CP or r/R c/R beta)."""
    text = zf.read(name).decode("latin-1")
    # one Volume 4 file starts with an extra 'RPM average = 3030' line before the header
    lines = [ln for ln in text.splitlines() if ln.strip() and "=" not in ln]
    header = lines[0].split()
    rows = []
    for ln in lines[1:]:
        try:
            rows.append([float(t) for t in ln.split()])
        except ValueError:
            continue
    return pd.DataFrame(rows, columns=header[: len(rows[0])] if rows else header)


def open_zip(path) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)


def read_text(zf: zipfile.ZipFile, name: str) -> io.StringIO:
    return io.StringIO(zf.read(name).decode("latin-1"))
