# VRA Zonification: elevation + slope + NDVI

Python pipeline to generate **management zones** within a field,
combining a DEM, derived slope, and Sentinel-2 NDVI in an applied GIS workflow.

Classifies into 3 zones with natural **Jenks** breaks, prescribes **variable-rate**
doses with their costs, analyzes the NDVI-topography relationship (Spearman +
Kruskal-Wallis) and emits a **technical PDF report**.

## Case Study

Built this geospatial pipeline to generate management zones within a rice
field, combining elevation data (Copernicus GLO-30 DEM via Google Earth
Engine), slope, and NDVI (Sentinel-2). Goal: test whether higher-elevation
zones show better crop vigor than lower zones, and produce a variable-rate
application (VRA) dose-prescription map from that zonification.

**What was done:**
- Downloaded and processed raster layers (DEM, slope, NDVI) via Google Earth
  Engine and `rasterio`, with reprojection and grid alignment.
- Built a weighted combined index (elevation 35%, slope 15%, NDVI 50%) and
  classified it into 3 management zones using natural Jenks breaks, with a
  modal filter to generalize the map.
- Calculated area per zone (in UTM) and compared a purely topographic
  zonification against one that incorporates NDVI (49.4% spatial agreement
  between the two).
- Ran statistical analysis: Spearman correlation between elevation and
  NDVI, and a Kruskal-Wallis test for NDVI differences across zones.
- Auto-generated a technical PDF report with maps, charts, and a dose
  (kg/ha) and input-cost prescription per zone.

**Notable finding:** the statistical analysis did not confirm the initial
hypothesis (that higher ground would show better NDVI due to less
waterlogging) — the Spearman correlation between elevation and NDVI was
negative (rho = -0.085, p < 0.001), even though NDVI differences between
zones were highly significant (Kruskal-Wallis, p < 0.001). This illustrates
a key point of the analysis: a combined zonification that includes NDVI is
not the same as a purely topographic one, and results need field validation
before applying real doses — the map is a spatial hypothesis, not a recipe.

**Tech stack:** Python (`rasterio`, `geopandas`, `numpy`, `scipy`,
`jenkspy`, `matplotlib`), Google Earth Engine, QGIS, automated PDF report
generation.

## Pipeline

1. **Input loading**: field (shapefile) + DEM + slope + NDVI.
2. **Focal smoothing and grid alignment** (processed in EPSG:4326):
   elevation → mask → 9×9 focal mean; slope → 7×7 focal mean → mask;
   NDVI → bilinear resampling to DEM grid → 5×5 focal mean →
   10 hole-filling passes → mask.
3. **Weighted combined index** (min-max normalized layers):
  `0.35·Elev + 0.15·Slope + 0.50·NDVI`, followed by optional Gaussian
  smoothing (disabled in the default config, sigma = 0), and a topographic-only
  reference index `0.70·Elev + 0.30·Slope`. Reprojected to UTM for area
  measurement.
4. **Jenks classification** into 3 zones (Low / Medium / High) + **modal filter**
  (11×11 window) for generalization. Final management polygons are rounded
  with a 16 m morphological closing+opening pass and simplified with a 2 m
  topology-preserving tolerance for cleaner map edges.
5. **Comparison** of combined vs. topographic-only zonification (cross-table,
   % spatial agreement, discrepancy map).
6. **VRA prescription**: 30/60/100 kg/ha doses by zone, total input and cost.
7. **NDVI statistics per zone**: mean/median/min/max, elevation and slope means;
   Spearman correlation (elevation vs NDVI) and Kruskal-Wallis test.
8. **Charts** p1–p7 (PNG) and a **PDF report** with full narrative.

## Structure

```
vra-zonification-elevation-ndvi/
├ elevation_costs_ndvi.py   # main script (full pipeline)
├ geo_utils.py               # reusable raster/vector utilities
├ requirements.txt
├ data/                      # example inputs (field + 3 rasters)
│   ├── final_zonification_boundary_green2.shp (+ .shx/.dbf/.prj/.cpg)
│   ├── contour1_elevation_gee.tif    # DEM Copernicus GLO-30 (via GEE)
│   ├── contour1_slope_gee.tif        # slope in degrees (derived from DEM)
│   └── ndvi_rice_2025_12_18.tif      # harmonized Sentinel-2 NDVI
└ outputs/                   # created at runtime (PNG + PDF)
```

## Installation

Requires Python 3.10+ (tested with 3.12 on Windows).

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac
pip install -r requirements.txt
```

## Usage

```bash
python elevation_costs_ndvi.py
```

All parameters are set in the `CONFIG` dictionary at the top of the script
(paths, index weights, number of zones, doses, input price, focal windows,
area CRS). Outputs are created in `outputs/`:

- `p1_area_by_zone.png` … `p7_combined_vs_topo_discrepancy.png`
- `Elevation_Costs_Report_YYYYMMDD.pdf`

## Notes

- **Area CRS**: `CONFIG["area_crs"] = "auto"` estimates the UTM zone from the
  field (for the example data this results in **EPSG:32721**). If you prefer
  to set it manually, use the EPSG code of the UTM zone that corresponds to
  the actual field location (e.g. "EPSG:32720" for UTM 20S, Corrientes/Mesopotamia region).
- **Jenks**: the `jenkspy` package is used (exact Fisher-Jenks on all pixels).
- **Sample data**: the field boundary and raster layers under `data/` are
  real precision-agriculture outputs (elevation, slope, NDVI values), but
  their coordinates have been shifted to an arbitrary location for privacy.
  Field shape, pixel values, and all analysis results are unchanged — only
  the absolute geographic position differs from the real field.

## License

See [LICENSE](LICENSE). Shared for portfolio purposes only — all rights reserved.

## Author

Agustín Medina — applied GIS portfolio project.