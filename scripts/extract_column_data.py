"""Box means for the column and T-S notebooks, cut from large source files.

    python scripts/extract_column_data.py --source <Oceanography folder> --out data

``--source`` holds ``Assignment-WaterMasses/WOCE.nc`` and ``DataFolder/2011_*.nc``. Writes
``woce_sites.nc`` (annual-mean WOCE profiles at the sites of both notebooks) and
``forcing_2011.nc`` (monthly surface heating, wind stress and mixed-layer depth at the column
sites). Box means are weighted by the cosine of latitude. ``forcing_2011.nc`` is not tracked by git.
Nothing else in the ``--out`` folder is touched: ``reference_2011.json`` holds limits for
``check_columns.py`` that no script can make again.
"""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

# Boxes are (lat_s, lat_n, lon_w, lon_e), longitudes from 0 to 360.
PLACES = {
    "North Atlantic": (50, 60, 325, 345),
    "North Pacific": (50, 60, 185, 215),
    "Arabian Sea": (12, 20, 60, 68),
    "Bay of Bengal": (12, 20, 86, 92),
    "Southeast Pacific": (-58, -52, 250, 280),
    "South of Indian Ocean": (-58, -52, 60, 100),
}

TS_SITES = {
    "Subtropical North Pacific": (25, 35, 160, 200),
    "Oyashio": (45, 52, 150, 160),
    "Kuroshio Extension": (33, 37, 145, 160),
    "Northern Arabian Sea": (20, 24, 60, 66),
    "Southern Arabian Sea": (5, 8, 60, 66),
    "Gulf of Aden": (12, 14, 46, 50),
}

WOCE_VARIABLES = {"Tpoten": "theta", "Salinity": "salinity", "Gamman": "gamma_n"}
WOCE_SOURCE = "WOCE global hydrographic climatology, annual mean, 0.5 degree (WOCE.nc)"
FORCING_SOURCE = "2011 ocean model output, origin untraced"
MISSING = 1e10  # values larger than this in magnitude are missing


def box_mean(field, box, lat, lon):
    """Mean of ``field`` over ``box``, weighted by cos(latitude), ignoring missing values.

    ``lat`` and ``lon`` name the latitude and longitude dimensions of ``field``.
    """
    lat_s, lat_n, lon_w, lon_e = box
    part = field.sel({lat: slice(lat_s, lat_n), lon: slice(lon_w, lon_e)}).load()
    part = part.where(np.abs(part) < MISSING)
    return part.weighted(np.cos(np.deg2rad(part[lat]))).mean((lat, lon))


def site_coords(boxes, dim):
    """Coordinates ``lat`` and ``lon`` of the box centres along dimension ``dim``."""
    return {
        dim: list(boxes),
        "lat": (dim, [(s + n) / 2 for s, n, _, _ in boxes.values()]),
        "lon": (dim, [(w + e) / 2 for _, _, w, e in boxes.values()]),
    }


def woce_sites(source):
    """Annual-mean WOCE profiles at the column sites and the T-S sites."""
    boxes = {**PLACES, **TS_SITES}
    path = source / "Assignment-WaterMasses" / "WOCE.nc"
    with xr.open_dataset(path, decode_times=False) as woce:
        data = {}
        for old, new in WOCE_VARIABLES.items():
            profiles = [box_mean(woce[old], box, "LAT", "LON") for box in boxes.values()]
            data[new] = xr.concat(profiles, dim="site").rename(ZAX="depth")
    out = xr.Dataset(data).assign_coords(site_coords(boxes, "site"))
    out.depth.attrs = {"units": "m", "positive": "down"}
    out.theta.attrs = {"long_name": "potential temperature", "units": "degC"}
    out.salinity.attrs = {"long_name": "practical salinity", "units": "1"}
    out.gamma_n.attrs = {"long_name": "neutral density", "units": "kg/m3"}
    out.attrs["source"] = WOCE_SOURCE
    out.attrs["comment"] = (
        "At depth each box mean covers only the cells deep enough to have data."
    )
    return out


def monthly_box_means(source, name, variable, lat, lon):
    """``variable`` of ``DataFolder/2011_<name>.nc`` averaged over each column site, by month."""
    path = source / "DataFolder" / f"2011_{name}.nc"
    with xr.open_dataset(path, decode_times=False) as ds:
        means = [box_mean(ds[variable], box, lat, lon) for box in PLACES.values()]
    out = xr.concat(means, dim="place").rename(time="month")
    return out.assign_coords(month=np.arange(1, 13))


def forcing_2011(source):
    """Monthly heating, wind-stress magnitude and mixed-layer depth at the column sites."""
    heating = monthly_box_means(source, "surface_heating", "net_heating", "yt_ocean", "xt_ocean")
    mld = monthly_box_means(source, "mixed_layer_depths", "mlp", "yt_ocean", "xt_ocean")
    taux = monthly_box_means(source, "zonal_wind_stress", "taux", "yu_ocean", "xu_ocean")
    tauy = monthly_box_means(source, "meridional_wind_stress", "tauy", "yu_ocean", "xu_ocean")
    stress = np.hypot(taux, tauy)  # magnitude of the box-mean vector
    coords = site_coords(PLACES, "place")
    del coords["lon"]
    out = xr.Dataset({"heating": heating, "stress": stress, "mld": mld}).assign_coords(coords)
    out = out.transpose("place", "month")
    out.heating.attrs = {"long_name": "net surface heating of the ocean", "units": "W/m2"}
    out.stress.attrs = {"long_name": "magnitude of the mean wind stress", "units": "N/m2"}
    out.mld.attrs = {"long_name": "mixed-layer depth", "units": "m"}
    out.attrs["source"] = FORCING_SOURCE
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="the Oceanography folder")
    parser.add_argument("--out", type=Path, required=True, help="directory for the two files")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    woce_sites(args.source).to_netcdf(args.out / "woce_sites.nc", format="NETCDF3_64BIT")
    forcing_2011(args.source).to_netcdf(args.out / "forcing_2011.nc", format="NETCDF3_64BIT")


if __name__ == "__main__":
    main()
