"""Pairing reproduces the counts reported in the proposal, and size strings parse correctly."""
import numpy as np
import pandas as pd
import pytest

from propcorr import config, pairing, uiuc


def test_static_at_rpm_interpolates_inside_and_refuses_far_outside():
    st = pd.DataFrame({"RPM": [4000.0, 2000.0, 3000.0], "CT": [0.12, 0.10, 0.11], "CP": [0.05, 0.04, 0.045]})
    ct, cp, inside = pairing.static_at_rpm(st, 2500)                 # unsorted input is sorted first
    assert inside and np.isclose(ct, 0.105) and np.isclose(cp, 0.0425)
    ct, cp, inside = pairing.static_at_rpm(st, 4100, tol=150)        # just outside: nearest end point, flagged
    assert not inside and np.isclose(ct, 0.12)
    ct, cp, inside = pairing.static_at_rpm(st, 4400, tol=150)        # far outside: no value instead of clamping
    assert np.isnan(ct) and np.isnan(cp) and not inside


def test_parse_size():
    assert uiuc.parse_size("10x5") == (10.0, 5.0)
    assert uiuc.parse_size("11x5.5") == (11.0, 5.5)
    assert uiuc.parse_size("13x65") == (13.0, 6.5)      # Volume 4 writes 6.5 as 65
    assert uiuc.parse_size("21x13") == (21.0, 13.0)


@pytest.mark.skipif(not config.UIUC_ZIP.exists(), reason="raw archives not in data/raw")
def test_inventory_matches_proposal():
    inv = pairing.build()["inventory"]
    assert inv["matched_propellers"] == 76
    assert inv["by_family"] == {"Thin Electric": 34, "Sport": 31, "Slow Flyer": 11}
    assert inv["wind_tunnel_runs"] == 529
    assert inv["measured_points"] == 8885
    assert inv["points_inside_apc_range"] == 8499
    assert inv["with_static"] == 76 and inv["with_pe0"] == 76
    assert inv["repeat_run_pairs"] == 214
    assert inv["runs_static_beyond_tol"] == 0          # every run is within 150 RPM of its static sweep
    assert len(inv["excluded"]) == 7
