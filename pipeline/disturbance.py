"""New land disturbance (bare ground and ponds replacing vegetation) in Ghana's mining belt, from Sentinel-2.

Two steps, both resumable:

  composite --year Y   Build a yearly land class map at 20 m:
                         for every pixel keep the greenest cloud-free observation of the year
                         (maximum Normalised Difference Vegetation Index, NDVI) and count how often
                         it was water. Classes: 1 vegetation, 2 bare all year, 3 water, 4 turbid water,
                         5 sparse/mixed, 0 no data. Saved to data/cache/.
  change               Compare every year with the baseline year. A pixel is "newly disturbed" in the
                         first year it turns from vegetation to bare ground or water and stays that way
                         the following year. Patches smaller than 0.4 ha are dropped. Patches that
                         contain a pond are labelled "likely mining"; the rest "other clearing"
                         (roads, building, quarries). Writes a map overlay and yearly area statistics
                         to docs/data/.

Bare-all-year is the key idea: farmland greens up at some point in the year, mined land does not.
This is a rule-based detector, not a trained model, and has not yet been validated against reference data.
"""
import argparse
import datetime as dt
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"
CRS = "EPSG:32630"          # UTM zone 30N: all of Ghana west of the Greenwich meridian
RES = 20
DEFAULT_BBOX = [-2.4, 5.0, -1.3, 6.3]   # Prestea, Tarkwa, Dunkwa, Obuasi, Twifo Praso
BASELINE = 2019
BAD_SCL = [0, 1, 3, 8, 9, 10, 11]
DRY_MONTHS = {11, 12, 1, 2, 3}
VEG, BARE, WATER, TURBID, MIXED = 1, 2, 3, 4, 5
MIN_PIXELS = 10             # 10 x 400 m2 = 0.4 ha


# ---------- pure logic (unit-tested) ----------

def classify(best_ndvi, n_valid, n_water, n_turbid):
    cls = np.full(best_ndvi.shape, MIXED, dtype="uint8")
    cls[best_ndvi >= 0.5] = VEG
    cls[best_ndvi < 0.3] = BARE
    water = (n_valid > 0) & (n_water * 2 >= n_valid)
    cls[water] = WATER
    cls[water & (n_turbid * 2 >= n_water)] = TURBID
    cls[n_valid == 0] = 0
    return cls


def first_disturbance(stack, years):
    """stack[0] is the baseline year. Returns the first year each pixel was disturbed (0 = never)."""
    base_veg = stack[0] == VEG
    nonveg = np.isin(stack, [BARE, WATER, TURBID])
    first = np.zeros(stack.shape[1:], dtype="uint16")
    for i in range(1, len(years)):
        cand = base_veg & nonveg[i] & (first == 0)
        if i + 1 < len(years):                      # must persist (missing data is tolerated)
            cand &= nonveg[i + 1] | (stack[i + 1] == 0)
        first[cand] = years[i]
    return first


def filter_patches(first, pond, min_pixels=MIN_PIXELS):
    """Drop small patches; flag patches containing a pond. Returns (first, likely_mining)."""
    from scipy import ndimage
    lab, _ = ndimage.label(first > 0, structure=np.ones((3, 3)))
    flat = lab.ravel()
    size = np.bincount(flat)
    ponds = np.bincount(flat, weights=(pond & (first > 0)).ravel())
    keep = size >= min_pixels
    keep[0] = False
    first = np.where(keep[lab], first, 0).astype("uint16")
    likely = (ponds > 0)[lab] & (first > 0)
    return first, likely


def year_colour(i, n):
    """Yellow (earliest) to red to magenta (latest)."""
    t = i / max(1, n - 1)
    stops = [(255, 221, 51), (255, 122, 0), (229, 30, 60), (214, 36, 159)]
    x = t * (len(stops) - 1)
    k = min(len(stops) - 2, int(x))
    f = x - k
    return tuple(int(round(a + (b - a) * f)) for a, b in zip(stops[k], stops[k + 1]))


# ---------- raster input/output ----------

def target_grid(bbox):
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds
    l, b, r, t = transform_bounds("EPSG:4326", CRS, *bbox)
    l, b = np.floor(l / RES) * RES, np.floor(b / RES) * RES
    r, t = np.ceil(r / RES) * RES, np.ceil(t / RES) * RES
    shape = (int(round((t - b) / RES)), int(round((r - l) / RES)))
    return (l, b, r, t), shape, from_origin(l, t, RES, RES)


def read_overlap(href, bounds, resampling):
    """Read the part of a scene that overlaps the target grid. Returns (array, row slice, col slice) or None."""
    import rasterio
    from rasterio.windows import from_bounds
    l, b, r, t = bounds
    with rasterio.open(href) as src:
        if src.crs is None or src.crs.to_epsg() != 32630:
            return None
        sb = src.bounds
        il, ib, ir, it = max(l, sb.left), max(b, sb.bottom), min(r, sb.right), min(t, sb.top)
        if ir - il < RES or it - ib < RES:
            return None
        h, w = int(round((it - ib) / RES)), int(round((ir - il) / RES))
        arr = src.read(1, window=from_bounds(il, ib, ir, it, transform=src.transform),
                       out_shape=(h, w), resampling=resampling)
        r0, c0 = int(round((t - it) / RES)), int(round((il - l) / RES))
        return arr, slice(r0, r0 + h), slice(c0, c0 + w)


def boa_offset(props):
    if props.get("earthsearch:boa_offset_applied"):
        return 0
    try:
        return 1000 if float(props.get("s2:processing_baseline", 0)) >= 4.0 else 0
    except (TypeError, ValueError):
        return 0


def pick_items(client, bbox, year, per_season):
    end = min(dt.date(year, 12, 31), dt.date.today())
    search = client.search(collections=[COLLECTION], bbox=bbox, datetime=f"{year}-01-01/{end.isoformat()}",
                           query={"eo:cloud_cover": {"lt": 60}})
    groups = defaultdict(list)
    for it in search.items():
        tile = it.properties.get("grid:code") or it.properties.get("s2:mgrs_tile") or it.id[:9]
        season = "dry" if it.datetime.month in DRY_MONTHS else "wet"
        groups[(tile, season)].append(it)
    chosen = []
    for key in sorted(groups):
        chosen += sorted(groups[key], key=lambda i: i.properties.get("eo:cloud_cover", 100))[:per_season]
    return chosen


def cache_path(cache_dir, year, bbox):
    tag = hashlib.md5(json.dumps([round(v, 4) for v in bbox]).encode()).hexdigest()[:8]
    return Path(cache_dir) / f"class_{year}_{tag}.tif"


def composite(args):
    import rasterio
    from rasterio.enums import Resampling
    from pystac_client import Client

    bbox = args.bbox
    out = cache_path(args.cache, args.year, bbox)
    this_year = dt.date.today().year
    if out.exists() and args.year < this_year and not args.force:
        print(f"{out} exists, skipping")
        return
    bounds, shape, transform = target_grid(bbox)
    print(f"year {args.year}: grid {shape[1]} x {shape[0]} pixels at {RES} m")
    best = np.full(shape, -2, dtype="float32")
    n_valid, n_water, n_turbid = (np.zeros(shape, dtype="uint8") for _ in range(3))

    with rasterio.Env(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                      GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2"):
        items = pick_items(Client.open(STAC_URL), bbox, args.year, args.per_season)
        print(f"  {len(items)} scenes selected")
        for n, item in enumerate(items, 1):
            try:
                a = item.assets
                got = read_overlap(a["scl"].href, bounds, Resampling.nearest)
                if got is None:
                    continue
                scl, rs, cs = got
                off = boa_offset(item.properties)
                red, green, nir, swir = (
                    read_overlap(a[k].href, bounds, Resampling.average)[0].astype("float32") - off
                    for k in ("red", "green", "nir", "swir16"))
            except Exception as exc:
                print(f"  skip {item.id}: {exc}")
                continue
            valid = ~np.isin(scl, BAD_SCL) & (red > 0) & (green > 0) & (nir > 0) & (swir > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                ndvi = (nir - red) / (nir + red)
                water = valid & ((green - swir) / (green + swir) > 0)
                turbid = water & ((red - green) / (red + green) > 0)
            sub = best[rs, cs]
            np.maximum(sub, np.where(valid, ndvi, -2), out=sub)
            for counter, mask in ((n_valid, valid), (n_water, water), (n_turbid, turbid)):
                view = counter[rs, cs]
                view[mask & (view < 255)] += 1
            print(f"  [{n}/{len(items)}] {item.id}")

    cls = classify(best, n_valid, n_water, n_turbid)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", driver="GTiff", height=shape[0], width=shape[1], count=1, dtype="uint8",
                       crs=CRS, transform=transform, compress="deflate", predictor=2, tiled=True, nodata=0) as dst:
        dst.write(cls, 1)
        dst.update_tags(bbox=json.dumps(bbox), year=str(args.year), scenes=str(len(items)))
    print(f"  wrote {out}; no-data share {float((cls == 0).mean()):.1%}")


def change(args):
    import rasterio
    from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

    bbox = args.bbox
    years, layers, profile = [], [], None
    for y in range(BASELINE, dt.date.today().year + 1):
        p = cache_path(args.cache, y, bbox)
        if p.exists():
            with rasterio.open(p) as src:
                layers.append(src.read(1))
                profile = src.profile
            years.append(y)
    if len(years) < 2 or years[0] != BASELINE:
        raise SystemExit(f"need the {BASELINE} baseline and at least one later year; have {years}")
    stack = np.stack(layers)
    first = first_disturbance(stack, years)
    pond = np.isin(stack[1:], [WATER, TURBID]).any(axis=0) & ~np.isin(stack[0], [WATER, TURBID])
    first, likely = filter_patches(first, pond)

    ha = RES * RES / 10000
    stats = [{"year": y,
              "likely_mining_ha": round(float(((first == y) & likely).sum()) * ha, 1),
              "other_clearing_ha": round(float(((first == y) & ~likely).sum()) * ha, 1)} for y in years[1:]]

    # display raster: 0 none, 1..n year index (likely mining), 200 other clearing; halve resolution with max-pooling
    viz = np.zeros(first.shape, dtype="uint8")
    for i, y in enumerate(years[1:], 1):
        viz[(first == y) & likely] = i
    viz[(first > 0) & ~likely & (viz == 0)] = 200
    h2, w2 = viz.shape[0] // 2 * 2, viz.shape[1] // 2 * 2
    v = viz[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2)
    small = np.where((v < 200) & (v > 0), v, 0).max(axis=(1, 3))          # mining wins over "other"
    small = np.where(small == 0, v.max(axis=(1, 3)), small).astype("uint8")
    src_t = profile["transform"] * profile["transform"].scale(2, 2)
    left, top = profile["transform"].c, profile["transform"].f
    sb = (left, top - h2 * RES, left + w2 * RES, top)
    dst_t, dw, dh = calculate_default_transform(CRS, "EPSG:3857", small.shape[1], small.shape[0], *sb)
    merc = np.zeros((dh, dw), dtype="uint8")
    reproject(small, merc, src_transform=src_t, src_crs=CRS, dst_transform=dst_t, dst_crs="EPSG:3857",
              resampling=Resampling.nearest)
    rgba = np.zeros((4, dh, dw), dtype="uint8")
    colours = {}
    for i, y in enumerate(years[1:], 1):
        c = year_colour(i - 1, len(years) - 1)
        colours[str(y)] = "#%02x%02x%02x" % c
        m = merc == i
        for b in range(3):
            rgba[b][m] = c[b]
        rgba[3][m] = 235
    other = merc == 200
    rgba[0][other], rgba[1][other], rgba[2][other], rgba[3][other] = 120, 200, 255, 150

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_dir / "disturbance.png", "w", driver="PNG", height=dh, width=dw, count=4, dtype="uint8") as dst:
        dst.write(rgba)
    for junk in out_dir.glob("disturbance.png.aux.xml"):
        junk.unlink()
    mb = (dst_t.c, dst_t.f + dst_t.e * dh, dst_t.c + dst_t.a * dw, dst_t.f)
    w, s, e, n = transform_bounds("EPSG:3857", "EPSG:4326", *mb)
    meta = {"updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "bbox": bbox,
            "baseline": BASELINE, "years": years[1:], "bounds": [[s, w], [n, e]], "colours": colours,
            "other_colour": "#78c8ff", "stats": stats, "latest_year_unconfirmed": True,
            "method": "Vegetation in baseline year turned to year-round bare ground or water, persisting the next year; "
                      "patches under 0.4 ha removed; patches with a pond labelled likely mining. Not validated."}
    (out_dir / "disturbance.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["composite", "change"])
    ap.add_argument("--year", type=int)
    ap.add_argument("--bbox", type=lambda s: [float(v) for v in s.split(",")], default=DEFAULT_BBOX,
                    help="west,south,east,north")
    ap.add_argument("--per-season", type=int, default=4, help="scenes per tile and season (least cloudy first)")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out-dir", default="docs/data")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if len(args.bbox) != 4:
        ap.error("--bbox needs four numbers")
    if args.step == "composite":
        if not args.year:
            ap.error("composite needs --year")
        composite(args)
    else:
        change(args)


if __name__ == "__main__":
    main()
