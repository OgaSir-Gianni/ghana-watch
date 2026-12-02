"""River turbidity time series for Ghana from Sentinel-2 surface reflectance.

For each station (a small box on a river) and each low-cloud Sentinel-2 scene:
  1. mask cloud, shadow and no-data with the Scene Classification Layer (SCL)
  2. keep water pixels: Modified Normalised Difference Water Index (MNDWI) > threshold
  3. report the median Normalised Difference Turbidity Index (NDTI) of those pixels
       NDTI  = (red - green) / (red + green)      higher = browner, more sediment
       MNDWI = (green - swir) / (green + swir)

Data: Element 84 Earth Search (public, no account needed).
Runs incrementally: only scenes newer than the last stored date are fetched.
"""
import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"
BAD_SCL = [0, 1, 3, 8, 9, 10, 11]  # no data, defective, shadow, cloud (med/high), cirrus, snow
HALF_BOX_DEG = 0.02
DEFAULT_START = "2019-01-01"


def indices(red, green, swir, scl, mndwi_min=0.0, min_water=15):
    """Median NDTI over water pixels, or None if too few clear water pixels."""
    red, green, swir = (np.asarray(a, dtype="float64") for a in (red, green, swir))
    valid = ~np.isin(scl, BAD_SCL) & (red > 0) & (green > 0) & (swir > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mndwi = (green - swir) / (green + swir)
        ndti = (red - green) / (red + green)
    water = valid & (mndwi > mndwi_min)
    n = int(water.sum())
    if n < min_water:
        return None
    return {"ndti": round(float(np.median(ndti[water])), 4), "n": n}


def boa_offset(props):
    """Reflectance offset to subtract (processing baseline 04.00+ adds 1000)."""
    if props.get("earthsearch:boa_offset_applied"):
        return 0
    try:
        baseline = float(props.get("s2:processing_baseline", 0))
    except (TypeError, ValueError):
        baseline = 0
    return 1000 if baseline >= 4.0 else 0


def read_box(href, bbox, shape=None):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    with rasterio.open(href) as src:
        bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
        window = from_bounds(*bounds, transform=src.transform)
        return src.read(
            1, window=window, out_shape=shape, boundless=True, fill_value=0,
            resampling=Resampling.average if shape else Resampling.nearest,
        )


def station_series(client, station, start, end, max_cloud):
    lat, lon = station["lat"], station["lon"]
    bbox = [lon - HALF_BOX_DEG, lat - HALF_BOX_DEG, lon + HALF_BOX_DEG, lat + HALF_BOX_DEG]
    search = client.search(
        collections=[COLLECTION], bbox=bbox, datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    best = {}
    for item in search.items():
        date = item.datetime.date().isoformat()
        try:
            a = item.assets
            scl = read_box(a["scl"].href, bbox)
            off = boa_offset(item.properties)
            red, green, swir = (
                read_box(a[k].href, bbox, shape=scl.shape).astype("float64") - off
                for k in ("red", "green", "swir16")
            )
        except Exception as exc:  # one bad scene must not stop the run
            print(f"  skip {item.id}: {exc}")
            continue
        res = indices(red, green, swir, scl)
        if res and (date not in best or res["n"] > best[date]["n"]):
            best[date] = {"date": date, **res}
    return [best[d] for d in sorted(best)]


def main():
    import rasterio
    from pystac_client import Client

    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", default="docs/data/stations.json")
    ap.add_argument("--out", default="docs/data/turbidity.json")
    ap.add_argument("--start", default=None, help="force a start date (YYYY-MM-DD)")
    ap.add_argument("--max-cloud", type=float, default=60)
    args = ap.parse_args()

    stations = json.loads(Path(args.stations).read_text())["turbidity"]
    out_path = Path(args.out)
    data = json.loads(out_path.read_text()) if out_path.exists() else {"series": {}}
    end = dt.date.today().isoformat()
    client = Client.open(STAC_URL)

    with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for st in stations:
            old = data["series"].get(st["id"], [])
            if args.start:
                start = args.start
            elif old:
                start = (dt.date.fromisoformat(old[-1]["date"]) + dt.timedelta(days=1)).isoformat()
            else:
                start = DEFAULT_START
            if start > end:
                continue
            print(f"{st['id']}: {start} to {end}")
            new = station_series(client, st, start, end, args.max_cloud)
            merged = {r["date"]: r for r in old}
            merged.update({r["date"]: r for r in new})
            data["series"][st["id"]] = [merged[d] for d in sorted(merged)]
            data["updated"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            out_path.write_text(json.dumps(data, separators=(",", ":")))
            print(f"  +{len(new)} observations")


if __name__ == "__main__":
    main()
