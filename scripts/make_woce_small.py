"""Cut WOCE.nc (0.5 degree, 300 MB) down to a 1-degree file small enough for a class in Colab.

    python scripts/make_woce_small.py <path to WOCE.nc>

Keeps every second grid point, so whole degrees only, with no averaging: every value is one from
the original file, rounded to 0.001. Keeps in-situ and potential temperature and salinity.
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

OUT = Path(__file__).resolve().parents[1] / "data" / "woce_small.nc"
KEEP = {"Temp": "temperature as measured", "Tpoten": "potential temperature", "Salinity": "practical salinity"}

with xr.open_dataset(sys.argv[1]) as ds:
    small = ds[list(KEEP)].isel(LAT=slice(None, None, 2), LON=slice(None, None, 2)).load()
small = small.drop_encoding()  # the original's missing-value settings would clash with ours
for name, label in KEEP.items():
    small[name].attrs = {"long_name": label, "units": "" if name == "Salinity" else "degC"}
small.ZAX.attrs = {"long_name": "depth", "units": "m", "positive": "down"}
small.attrs = {
    "source": "WOCE global hydrographic climatology, annual mean (WOCE.nc)",
    "comment": "Every second point of the 0.5 degree grid, rounded to 0.001",
}
packing = {"dtype": "int16", "scale_factor": 0.001, "add_offset": 10.0, "_FillValue": -32768,
           "zlib": True, "complevel": 9, "shuffle": True}
small.to_netcdf(OUT, encoding={name: packing for name in KEEP})

with xr.open_dataset(OUT) as back:  # nothing lost but the rounding
    for name in KEEP:
        assert np.array_equal(np.isnan(back[name]), np.isnan(small[name])), name
        assert float(abs(back[name] - small[name]).max()) < 0.00051, name
print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
