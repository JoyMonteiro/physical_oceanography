"""The box-mean data files read by the column and T-S notebooks."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
WOCE_SITES = ROOT / "data" / "woce_sites.nc"
FORCING = ROOT / "data" / "forcing_2011.nc"
REFERENCE = ROOT / "data" / "reference_2011.json"  # values from the 2011 files, not tracked


@pytest.fixture(scope="module")
def woce():
    with xr.open_dataset(WOCE_SITES) as ds:
        return ds.load()


@pytest.fixture(scope="module")
def forcing():
    if not FORCING.exists():
        pytest.skip("data/forcing_2011.nc is not in the repository")
    with xr.open_dataset(FORCING) as ds:
        return ds.load()


@pytest.fixture(scope="module")
def reference():
    if not REFERENCE.exists():
        pytest.skip("data/reference_2011.json is not in the repository")
    return json.loads(REFERENCE.read_text())


def test_box_mean_weights_by_cos_latitude_and_drops_missing():
    from extract_column_data import box_mean

    field = xr.DataArray(
        [[1.0, 1.0], [4.0, 1e20], [100.0, 100.0]],
        coords={"LAT": [0.0, 60.0, 70.0], "LON": [10.0, 11.0]},
        dims=("LAT", "LON"),
    )
    mean = box_mean(field, (0, 60, 10, 11), "LAT", "LON")
    # weights 1, 1 (equator) and 0.5 (60 N, one point missing); 70 N is outside the box
    assert float(mean) == pytest.approx((1 + 1 + 0.5 * 4) / 2.5)


def test_woce_layout(woce):
    from extract_column_data import PLACES, TS_SITES

    boxes = {**PLACES, **TS_SITES}
    assert list(woce.site.values) == list(boxes)
    for name in ("theta", "salinity", "gamma_n"):
        assert woce[name].dims == ("site", "depth")
    lat_s, lat_n, lon_w, lon_e = boxes["Oyashio"]
    assert float(woce.lat.sel(site="Oyashio")) == (lat_s + lat_n) / 2
    assert float(woce.lon.sel(site="Oyashio")) == (lon_w + lon_e) / 2
    assert "WOCE" in woce.attrs["source"]


def test_woce_known_values(woce):
    s = woce.sel(site="Subtropical North Pacific")
    assert float(s.salinity.sel(depth=600)) == pytest.approx(34.05, abs=0.02)
    assert float(s.gamma_n.sel(depth=600)) == pytest.approx(26.82, abs=0.03)


def test_woce_surface_is_present_at_every_site(woce):
    for name in ("theta", "salinity", "gamma_n"):
        surface = woce[name].sel(depth=0)
        assert surface.size == 12
        assert np.isfinite(surface).all(), name


def test_woce_says_what_deep_means_cover(woce):
    assert "deep enough to have data" in woce.attrs["comment"]


def test_extraction_leaves_the_reference_file_alone(tmp_path, monkeypatch):
    """The reference file also holds limits that no script can make again."""
    import extract_column_data as extract

    lat, lon = np.arange(-89.0, 90, 2), np.arange(1.0, 360, 2)
    ones = np.ones((2, len(lat), len(lon)))
    source, out = tmp_path / "source", tmp_path / "out"
    for folder in (source / "Assignment-WaterMasses", source / "DataFolder", out):
        folder.mkdir(parents=True)
    xr.Dataset({name: (("ZAX", "LAT", "LON"), ones) for name in extract.WOCE_VARIABLES},
               coords={"ZAX": [0.0, 10.0], "LAT": lat, "LON": lon},
               ).to_netcdf(source / "Assignment-WaterMasses" / "WOCE.nc")
    for name, variable, y, x in (
            ("surface_heating", "net_heating", "yt_ocean", "xt_ocean"),
            ("mixed_layer_depths", "mlp", "yt_ocean", "xt_ocean"),
            ("zonal_wind_stress", "taux", "yu_ocean", "xu_ocean"),
            ("meridional_wind_stress", "tauy", "yu_ocean", "xu_ocean")):
        xr.Dataset({variable: (("time", y, x), np.repeat(ones[:1], 12, axis=0))},
                   coords={"time": np.arange(12.0), y: lat, x: lon},
                   ).to_netcdf(source / "DataFolder" / f"2011_{name}.nc")
    reference = out / "reference_2011.json"
    reference.write_text('{"class7_limits": {"made up": {"below": 1}}}\n')
    before = reference.read_bytes()
    monkeypatch.setattr("sys.argv", ["extract", "--source", str(source), "--out", str(out)])
    for _ in range(2):  # also when the other two files are there already
        extract.main()
        assert reference.read_bytes() == before
    assert sorted(path.name for path in out.iterdir()) == [
        "forcing_2011.nc", "reference_2011.json", "woce_sites.nc"]


def test_forcing_layout(forcing):
    from extract_column_data import PLACES

    assert list(forcing.place.values) == list(PLACES)
    np.testing.assert_array_equal(forcing.month, np.arange(1, 13))
    for name in ("heating", "stress", "mld"):
        assert forcing[name].dims == ("place", "month")
        assert np.isfinite(forcing[name]).all()
    assert (forcing.stress >= 0).all()
    assert forcing.lat.dims == ("place",)
    assert forcing.attrs["source"] == "2011 ocean model output, origin untraced"


def test_forcing_mixed_layer_peaks(forcing, reference):
    peak = forcing.mld.max("month")
    for place, value in reference["mld_peak"].items():
        assert float(peak.sel(place=place)) == pytest.approx(value, abs=1)


@pytest.mark.parametrize("name", ["heating", "stress"])
def test_forcing_monthly_values(forcing, reference, name):
    for place, months in reference[name].items():
        for month, value in months.items():
            found = float(forcing[name].sel(place=place, month=int(month)))
            assert found == pytest.approx(value, rel=1e-4), (place, month)


@pytest.mark.parametrize("path", ["data/forcing_2011.nc", "data/reference_2011.json"])
def test_2011_files_are_not_tracked(path):
    assert subprocess.run(["git", "check-ignore", path], cwd=ROOT).returncode == 0
