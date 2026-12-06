"""The APC interpolation must reproduce APC's own tabulated points and never extrapolate."""
import numpy as np
import pytest

from propcorr import apc, config, uiuc

pytestmark = pytest.mark.skipif(not config.APC_PERF_ZIP.exists(), reason="raw APC archive not in data/raw")


@pytest.fixture(scope="module")
def table():
    pz = uiuc.open_zip(config.APC_PERF_ZIP)
    _, t = apc.parse_per3(apc.read_zip_text(pz, apc.per3_name("10x5E")))
    return t


def test_parsed_blocks(table):
    assert sorted(table["RPM"].unique())[:3] == [1000, 2000, 3000]
    assert {"J", "Ct", "Cp", "Pe"} <= set(table.columns)


@pytest.mark.parametrize("rpm", [1000, 5000, 12000])
def test_reproduces_tabulated_points(table, rpm):
    blk = table[table["RPM"] == rpm]
    for col in ("Ct", "Cp", "Pe"):
        got = apc.interpolate_per3(table, rpm, blk["J"].to_numpy(), col)
        np.testing.assert_allclose(got, blk[col].to_numpy(), rtol=0, atol=1e-12)


def test_midpoint_between_rpm_blocks_is_average(table):
    j = np.array([0.2])
    a = apc.interpolate_per3(table, 4000, j, "Ct")
    b = apc.interpolate_per3(table, 5000, j, "Ct")
    mid = apc.interpolate_per3(table, 4500, j, "Ct")
    np.testing.assert_allclose(mid, (a + b) / 2)


def test_no_extrapolation(table):
    assert np.isnan(apc.interpolate_per3(table, 500, np.array([0.2]), "Ct")).all()      # below lowest RPM
    jmax = table[table["RPM"] == 5000]["J"].max()
    assert np.isnan(apc.interpolate_per3(table, 5000, np.array([jmax + 0.05]), "Ct")).all()
