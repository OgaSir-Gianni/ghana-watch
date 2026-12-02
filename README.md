# Ghana Environmental Watch

Open, reproducible monitoring of two environmental pressures in Ghana, built only on public data:

1. **River turbidity** downstream of small-scale mining (galamsey) areas, from Sentinel-2 satellite imagery.
2. **Flood risk**: live river discharge forecasts and rainfall at key points.

Live site: https://ogasir-gianni.github.io/ghana-watch/ (plain-language summary) and `/map.html` (full map).

## How it works

| Layer | Source | Refresh |
|---|---|---|
| River turbidity | Sentinel-2 Level-2A via Element 84 Earth Search (no account) | Daily GitHub Actions run, incremental |
| River discharge | Global Flood Awareness System (GloFAS) via Open-Meteo Flood API | Live, on page load |
| Rainfall | Open-Meteo forecast API | Live, on page load |
| New land disturbance | Sentinel-2 yearly land class maps, `pipeline/disturbance.py` | Monthly GitHub Actions run |
| Mining footprint to 2019 | Barenblitt et al. 2021, Mendeley Data doi:10.17632/s4rfcckr39.2 (CC BY 4.0) | Static |
| Before/after imagery | EOxCloudless yearly Sentinel-2 mosaics, 2018 onward (CC BY-NC-SA 4.0, non-commercial) | Yearly |
| Satellite image | NASA Global Imagery Browse Services (GIBS) | Daily |

`pipeline/turbidity.py` samples a small box at each station in `docs/data/stations.json`, masks cloud,
keeps water pixels, and stores the median Normalised Difference Turbidity Index (NDTI) per scene in
`docs/data/turbidity.json`.

## Run locally

    pip install -r pipeline/requirements.txt
    python tests/test_indices.py
    python pipeline/turbidity.py            # first run backfills from 2019

## Scope and limits

- This project maps changes in land and water. It does not identify people, companies or site ownership.
- NDTI is a proxy for suspended sediment, not a laboratory water-quality measurement.
- Station coordinates are approximate until verified against imagery.
- Discharge is modelled, not gauged. Nothing here is an official warning.

## Roadmap

- [ ] Verify station coordinates; add upstream/downstream pairs
- [x] Mining land-disturbance detection (rule-based, first version)
- [ ] Validate disturbance detection against reference data (e.g. SmallMinesDS)
- [ ] Flood extent from Sentinel-1 radar and exposure (buildings, population, health facilities)
- [ ] Preprint (see `paper/outline.md`)

Data credits: Copernicus Sentinel data; Open-Meteo (CC BY 4.0); Copernicus Emergency Management Service; NASA GIBS; OpenStreetMap contributors; EOxCloudless (https://cloudless.eox.at) by EOX IT Services GmbH.
