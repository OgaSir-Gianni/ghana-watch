# Preprint outline (working draft)

**Working title:** An open, continuously updated satellite monitor of river turbidity and flood risk in Ghana

**Target:** EarthArXiv preprint, data-paper format. Code and data archived with a DOI (Zenodo) at submission.

1. **Introduction** - small-scale mining and river sediment; flood exposure; the gap: no open, continuously updated, reproducible monitor.
2. **Data** - Sentinel-2 Level-2A; GloFAS discharge; rainfall; station selection (mining-affected vs reference).
3. **Methods** - cloud masking, water masking (MNDWI), NDTI, per-scene median, monthly aggregation; automated pipeline design.
4. **Results** (to fill from pipeline output)
   - R1: NDTI time series 2019 to present, mining-affected vs reference stations
   - R2: seasonality (wet vs dry season) and trend per station
   - R3: upstream/downstream contrasts
5. **Validation** - sensitivity to water-mask threshold and box size; comparison with any published in-situ turbidity values; visual checks against true-colour imagery.
6. **Limitations** - proxy index, narrow rivers vs 10-20 m pixels, cloud gaps in wet season, modelled discharge.
7. **Data and code availability**

**Needed before writing results:** first full pipeline run; verified station coordinates; at least one independent turbidity source for comparison.
