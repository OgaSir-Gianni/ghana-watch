"""Convert the published Ghana gold-mining footprint to a web overlay.

Source: Barenblitt et al. (2021), "Ghana Annual Conversion to Gold Mining 2007-2017 and Total
Conversion up to 2019", Mendeley Data, doi:10.17632/s4rfcckr39.2 (30 m resolution).

Usage: python pipeline/footprint.py <zip or folder> [...]
Reads every shapefile found, prints its columns (so the log documents the schema), and writes
docs/data/mining_footprint_2019.geojson from the layer that has a MineType column.
"""
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import geopandas as gpd

OUT = Path("docs/data/mining_footprint_2019.geojson")
MAX_BYTES = 12_000_000
TYPES = {1: "artisanal", 2: "industrial"}


def find_shapefiles(sources):
    for src in map(Path, sources):
        if src.is_dir():
            yield from src.rglob("*.shp")
            for z in src.rglob("*.zip"):
                yield from find_shapefiles([z])
        elif src.suffix.lower() == ".zip":
            tmp = Path(tempfile.mkdtemp())
            with zipfile.ZipFile(src) as zf:
                zf.extractall(tmp)
            yield from find_shapefiles([tmp])


def main():
    shps = sorted(set(find_shapefiles(sys.argv[1:])))
    if not shps:
        raise SystemExit("no shapefiles found")
    chosen = None
    for shp in shps:
        gdf = gpd.read_file(shp)
        print(f"{shp.name}: {len(gdf)} features, crs={gdf.crs}, columns={list(gdf.columns)}")
        cols = {c.lower(): c for c in gdf.columns}
        if "minetype" in cols and (chosen is None or "2017" not in shp.name):
            chosen = (shp, gdf, cols["minetype"])
    if chosen is None:
        raise SystemExit("no layer with a MineType column; check the columns printed above")
    shp, gdf, col = chosen
    print(f"using {shp.name}")
    gdf = gdf[gdf.geometry.notna()].to_crs(4326)
    gdf["type"] = gdf[col].map(lambda v: TYPES.get(int(v), "unknown") if v is not None else "unknown")
    gdf = gdf[["type", "geometry"]].dissolve(by="type").reset_index().explode(index_parts=False)
    for tol in (0.0001, 0.0002, 0.0004, 0.0008):
        simp = gdf.copy()
        simp["geometry"] = simp.geometry.simplify(tol, preserve_topology=True)
        simp = simp[~simp.geometry.is_empty]
        text = simp.to_json(drop_id=True)
        if len(text) <= MAX_BYTES:
            break
    data = json.loads(text)
    for f in data["features"]:      # trim coordinates to about 1 m
        f["geometry"]["coordinates"] = json.loads(
            json.dumps(f["geometry"]["coordinates"]), parse_float=lambda s: round(float(s), 5))
    data["source"] = "Barenblitt et al. 2021, Mendeley Data, doi:10.17632/s4rfcckr39.2 (CC BY 4.0)"
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT}: {len(data['features'])} polygons, {OUT.stat().st_size / 1e6:.1f} MB, tolerance {tol}")


if __name__ == "__main__":
    main()
