# -*- coding: utf-8 -*-
# © 2026 Agustín Medina — Raster Agro (rasteragro.com)
# Shared for portfolio purposes only. All rights reserved.
#
# =============================================================================
# elevation_costs_ndvi.py
#
# VRA zonification combining ELEVATION + SLOPE + NDVI,
# with variable-rate dose prescription.
#
# Processing workflow using rasterio / geopandas / numpy / scipy / jenkspy / matplotlib:
#   1)   Input loading (field + DEM + slope + NDVI)
#   2)   Focal smoothing and grid alignment (processed in EPSG:4326)
#   3)   Combined weighted index and topographic-only index
#   4)   Jenks classification into 3 zones + modal filter
#   4.5) Comparison of combined vs. topographic-only zonification
#   5)   Variable-rate doses and input costs
#   5.5) NDVI statistics per zone (Spearman + Kruskal-Wallis)
#   6)   Charts p1..p7 (PNG in outputs/)
#   7)   Technical PDF report (outputs/Elevation_Costs_Report_YYYYMMDD.pdf)
#
# Author: Agustin Medina
# Purpose: educational portfolio example demonstrating an applied GIS workflow.
# =============================================================================

from __future__ import annotations

import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: only saves files to disk

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from rasterio.transform import array_bounds
from scipy import stats as scipy_stats

import geo_utils as gu

# =============================================================================
# CONFIGURATION - field- and season-specific parameters
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent

CONFIG = {
    # --- input -------------------------------------------------------------
    "data_folder": BASE_DIR / "data",
    "field": "rice.shp",                                  # field polygon
    "elevation": "contour1_elevation_gee.tif",            # DEM (Copernicus GLO-30 via GEE)
    "slope": "contour1_slope_gee.tif",                    # slope in degrees (derived from DEM)
    "ndvi": "ndvi_rice_2025_12_18.tif",                   # NDVI Sentinel-2 (if missing, ndvi_*.tif is searched)
    "processing_crs": "EPSG:4326",                        # CRS of input grids
    # CRS for area measurements. "auto" = estimated UTM zone from the field
    # (recommended). If you prefer to set it manually, use the EPSG code of the
    # UTM zone that corresponds to the actual field location (e.g. "EPSG:32720"
    # for UTM 20S, Corrientes/Mesopotamia region).
    "area_crs": "auto",
    # --- zonification -----------------------------------------------------
    "n_zones": 3,
    "labels": ["Low", "Medium", "High"],
    "weights": {"elevation": 0.35, "slope": 0.15, "ndvi": 0.50},  # weights must sum to 1
    "topo_weights": {"elevation": 0.70, "slope": 0.30},           # reference index
    # --- smoothing / generalization -----------------------------------------
    "elevation_focal_window": 9,      # 9x9 moving average over elevation
    "slope_focal_window": 7,          # 7x7 moving average over slope
    "average_radius_px": 2,           # NDVI: 2 -> 5x5 window
    "filling_passes": 10,             # NDVI: hole-filling passes
    "modal_window_px": 5,                    # 11x11 (subio de 9x9 (antes 9x9))
    "combined_gaussian_sigma": 0.0,          # sigue desactivado
    "combined_fill_window": 5,        # 5x5 window used to close residual NaN gaps
    "combined_fill_passes": 0,               # sigue desactivado
    "polygon_simplify_tolerance_m": 2.0,     # subio de 1.5 (antes 1.5)
    "polygon_smooth_buffer_m": 16.0,         # subi� de 12.0
    # --- prescription / costs -----------------------------------------------
    "input_price": 1.5,                                    # USD/kg
    "vra_doses": {"Low": 30, "Medium": 60, "High": 100},    # kg/ha by zone
    # --- output --------------------------------------------------------------
    "output_folder": BASE_DIR / "outputs",
}

# Zone colors (agronomic traffic-light scheme: Low=red, Medium=yellow, High=green)
ZONE_COLORS = {"Low": "#d73027", "Medium": "#fee08b", "High": "#1a9850"}

# Continuous colormaps for intermediate map variables
SLOPE_CMAP = LinearSegmentedColormap.from_list("slope", ["white", "orange", "red"])
NDVI_CMAP = LinearSegmentedColormap.from_list("ndvi", ["red", "yellow", "darkgreen"])


# =============================================================================
# Console and chart helpers
# =============================================================================
def _print_title(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def _plot_raster(fig, ax, data, transform, cmap, title, vmin=None, vmax=None,
                  cbar_label=None):
    """Clean raster map: no axes, thin frame, optional colorbar.

    interpolation="bilinear" is purely a rendering choice for imshow - it
    smooths how pixels are drawn on screen, it does not touch `data` or any
    upstream calculation. At the DEM's native 30 m resolution the raw pixel
    grid looks blocky on a ~178 ha field; this only affects the picture.
    """
    height, width = data.shape
    left, bottom, right, top = array_bounds(height, width, transform)
    im = ax.imshow(
        np.ma.masked_invalid(data), cmap=cmap,
        extent=[left, right, bottom, top], vmin=vmin, vmax=vmax,
        interpolation="bilinear",
    )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(mpatches.Rectangle(
        (0, 0), 1, 1, transform=ax.transAxes, fill=False,
        edgecolor="#4a4a4a", linewidth=1.2, clip_on=False,
    ))
    ax.set_title(title, fontsize=13)
    if cbar_label:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, shrink=0.8)
        cbar.set_label(cbar_label)
    return im


def _save(fig, name, folder):
    path = folder / name
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  [ok] {path.name}")
    return path


# =============================================================================
# 1) Input loading
# =============================================================================
def step_1_load_inputs(cfg):
    _print_title("1) Loading inputs (field + DEM + slope + NDVI)")
    data_folder = cfg["data_folder"]

    elev = gu.read_raster(data_folder / cfg["elevation"])
    slope = gu.read_raster(data_folder / cfg["slope"])

    # The DEM export encodes holes as 0, not as nodata.
    elev["data"][elev["data"] <= 0] = np.nan
    print(f"  [debug] after initial mask: zeros={np.sum(elev['data'] == 0)}, "
          f"nan={np.sum(np.isnan(elev['data']))}")

    # NDVI: configured file or, if missing, the first ndvi_*.tif available
    ndvi_path = data_folder / cfg["ndvi"]
    if not ndvi_path.exists():
        candidates = sorted(data_folder.glob("ndvi_*.tif"))
        if not candidates:
            raise FileNotFoundError(f"No NDVI found in {data_folder}")
        ndvi_path = candidates[0]
    ndvi = gu.read_raster(ndvi_path)
    cfg["ndvi"] = ndvi_path.name  # save the actual file name used (for the report)
    print(f"  NDVI loaded from: {ndvi_path.name}")

    field = gu.read_field(data_folder / cfg["field"], dst_crs=elev["crs"])

    # Reproject everything to the processing CRS (in practice it already comes in EPSG:4326)
    elev["data"], elev["transform"], elev["crs"] = gu.reproject_raster(
        elev["data"], elev["transform"], elev["crs"], cfg["processing_crs"])
    print(f"  [debug] after reproject: zeros={np.sum(elev['data'] == 0)}, "
          f"nan={np.sum(np.isnan(elev['data']))}")
    slope["data"], slope["transform"], slope["crs"] = gu.reproject_raster(
        slope["data"], slope["transform"], slope["crs"], cfg["processing_crs"])
    ndvi["data"], ndvi["transform"], ndvi["crs"] = gu.reproject_raster(
        ndvi["data"], ndvi["transform"], ndvi["crs"], cfg["processing_crs"])
    field = gu.read_field(data_folder / cfg["field"], dst_crs=cfg["processing_crs"])

    print(f"  Field: {len(field)} geometries | Area: {gu.area_ha(field):.2f} ha")
    print(f"  DEM: {elev['data'].shape[1]}x{elev['data'].shape[0]} px | "
          f"Slope: {slope['data'].shape[1]}x{slope['data'].shape[0]} px | "
          f"NDVI: {ndvi['data'].shape[1]}x{ndvi['data'].shape[0]} px")
    return field, elev, slope, ndvi


# =============================================================================
# 2) Grid alignment and quality control of layers
# =============================================================================
def _align_to_dem_grid(elev, slope, ndvi, field):
    """
    References all input layers to a common grid: the DEM. The DEM is used as
    the reference grid because the other two layers depend on it (slope is
    derived directly from the DEM) or have a native resolution different from
    the DEM's (Sentinel-2 NDVI, 10 m). Without this step, pixel-by-pixel
    operations between layers would be misaligned.

    Additionally, elevation is clipped to the field in this same step (before
    any smoothing): since it is the reference layer, defining its valid
    domain from the start keeps the quality control from "seeing" data
    outside the field when averaging near the edges.
    """
    elev_grid = gu.clip_to_field(elev["data"], elev["transform"], field)
    slope_grid = gu.reproject_to_grid(
        slope["data"], slope["transform"], slope["crs"],
        elev["transform"], elev["data"].shape, elev["crs"],
    )
    ndvi_grid = gu.reproject_to_grid(
        ndvi["data"], ndvi["transform"], ndvi["crs"],
        elev["transform"], elev["data"].shape, elev["crs"],
    )
    return elev_grid, slope_grid, ndvi_grid


def _quality_control_layers(cfg, elev_grid, slope_grid, ndvi_grid, elev_transform, field):
    """
    Applies quality control to each aligned layer according to its nature,
    and finally clips them all to the field polygon:

    - Elevation: wide window (sensor noise / DEM rounding, smooth terrain variation).
    - Slope: narrower window because, being a DEM derivative, it amplifies
      high-frequency noise and it is not convenient to over-smooth it.
    - NDVI: narrow window + iterative gap filling, since it may carry missing
      data from clouds or scene edges that do not appear in the topographic layers.
    """
    elev_smooth = gu.focal_mean(elev_grid, cfg["elevation_focal_window"])
    slope_smooth = gu.focal_mean(slope_grid, cfg["slope_focal_window"])
    ndvi_window = 2 * cfg["average_radius_px"] + 1
    ndvi_smooth = gu.smooth_index(ndvi_grid, ndvi_window, cfg["filling_passes"])

    elev_final = gu.clip_to_field(elev_smooth, elev_transform, field)
    slope_final = gu.clip_to_field(slope_smooth, elev_transform, field)
    ndvi_final = gu.clip_to_field(ndvi_smooth, elev_transform, field)
    return elev_final, slope_final, ndvi_final, ndvi_window


def step_2_process(cfg, field, elev, slope, ndvi):
    _print_title("2) Grid alignment and layer quality control")

    elev_grid, slope_grid, ndvi_grid = _align_to_dem_grid(elev, slope, ndvi, field)
    print(f"  [debug] DEM clipped to field (reference grid): "
          f"zeros={np.sum(elev_grid == 0)}, nan={np.sum(np.isnan(elev_grid))}")

    elev_smooth, slope_smooth, ndvi_field, ndvi_window = _quality_control_layers(
        cfg, elev_grid, slope_grid, ndvi_grid, elev["transform"], field)
    print(f"  [debug] elevation after quality control: "
          f"near_zero(<5)={np.sum((elev_smooth > 0) & (elev_smooth < 5))}, "
          f"nan={np.sum(np.isnan(elev_smooth))}")

    print(f"  Elevation: focal mean {cfg['elevation_focal_window']}x{cfg['elevation_focal_window']}")
    print(f"  Slope: focal mean {cfg['slope_focal_window']}x{cfg['slope_focal_window']}")
    print(f"  NDVI: focal mean {ndvi_window}x{ndvi_window} + "
          f"{cfg['filling_passes']} hole-filling passes")
    return elev_smooth, slope_smooth, ndvi_field


# =============================================================================
# 3) Combined weighted index + topographic-only index
# =============================================================================
def step_3_indices(cfg, field, elev, elev_smooth, slope_smooth, ndvi_field):
    _print_title("3) Combined weighted index (min-max normalization + weighting)")

    elev_n = gu.normalize_minmax(elev_smooth)
    slope_n = gu.normalize_minmax(slope_smooth)
    ndvi_n = gu.normalize_minmax(ndvi_field)

    w = cfg["weights"]
    combined_index = w["elevation"] * elev_n + w["slope"] * slope_n + w["ndvi"] * ndvi_n
    combined_index = gu.clip_to_field(combined_index, elev["transform"], field)
    # Close residual internal NaN gaps (e.g. a leftover cloud-shadow edge in NDVI
    # that the earlier NDVI hole-filling didn't fully reach) so the final
    # classification doesn't leave small unclassified holes inside the field.
    # na_only=True never overwrites a pixel that already has a valid value.
    for _ in range(cfg["combined_fill_passes"]):
        combined_index = gu.focal_mean(combined_index, cfg["combined_fill_window"], na_only=True)
    combined_index = gu.clip_to_field(combined_index, elev["transform"], field)
    combined_index = gu.gaussian_smooth(combined_index, cfg["combined_gaussian_sigma"])
    combined_index = gu.clip_to_field(combined_index, elev["transform"], field)

    tw = cfg["topo_weights"]
    topo_index = tw["elevation"] * elev_n + tw["slope"] * slope_n
    topo_index = gu.clip_to_field(topo_index, elev["transform"], field)

    # Area CRS: estimated UTM zone ("auto") or set in CONFIG
    if str(cfg["area_crs"]).lower() == "auto":
        area_crs = field.estimate_utm_crs().to_string()
        print(f"  Area CRS: {area_crs} (UTM zone estimated from field)")
    else:
        area_crs = cfg["area_crs"]
        print(f"  Area CRS: {area_crs} (set in CONFIG)")

    combined_index_utm, transform_utm, crs_utm = gu.reproject_raster(
        combined_index, elev["transform"], elev["crs"], area_crs)
    # The topographic index is brought to the SAME UTM grid as the combined
    # index, so both zonifications can be compared pixel by pixel later.
    topo_index_utm = gu.reproject_to_grid(
        topo_index, elev["transform"], elev["crs"],
        transform_utm, combined_index_utm.shape, crs_utm)

    print(f"  Combined weights: {w['elevation']}*Elev + {w['slope']}*Slope + {w['ndvi']}*NDVI")
    print(f"  Topographic weights: {tw['elevation']}*Elev + {tw['slope']}*Slope")
    return combined_index_utm, topo_index_utm, transform_utm, crs_utm


# =============================================================================
# 4) Jenks classification + modal filter
# =============================================================================
def _validate_index(raster, name):
    """Confirms the index has enough valid pixels before classifying it;
    fails early with a clear error if not."""
    vals = raster[np.isfinite(raster)]
    if vals.size == 0:
        raise ValueError(f"The '{name}' index has no valid pixels for zonification.")
    return vals


def _generate_intervals(vals, n_zones, name):
    """Calculates the breaks that split the index into n_zones environments,
    with a small margin at the extremes so no value ends up just outside the
    range due to floating point error."""
    breaks = gu.jenks_breaks(vals, n_classes=n_zones)
    breaks[0] -= 1e-6
    breaks[-1] += 1e-6
    print(f"  Natural Jenks breaks for {name}:")
    print("   ", [round(b, 4) for b in breaks])
    return breaks


def _assign_zones(raster, breaks):
    """Assigns each pixel a zone number according to which interval it falls into."""
    return gu.classify_by_breaks(raster, breaks)


def _generalize_zones(classes, n_zones, w_mode):
    """Smooths the pixel-by-pixel classification with a spatial modal filter,
    so environments become coherent patches instead of a mosaic of isolated pixels."""
    return gu.modal_filter(classes, w_mode, n_zones)


def _validate_zones(classes, raster):
    """Restricts the generalized result to the domain where the original index
    had valid data (the modal filter may have 'invented' zones in pixels that
    were originally NaN, outside the area of interest)."""
    classes = classes.copy()
    classes[~np.isfinite(raster)] = np.nan
    return classes


def _zonify(raster, n_zones, w_mode, name):
    """Zonification pipeline: validates the input index, generates
    classification intervals, assigns zones, generalizes the result
    spatially, and validates the final domain."""
    vals = _validate_index(raster, name)
    breaks = _generate_intervals(vals, n_zones, name)
    classes = _assign_zones(raster, breaks)
    classes = _generalize_zones(classes, n_zones, w_mode)
    classes = _validate_zones(classes, raster)
    return classes, breaks


def step_4_zonification(cfg, combined_index, topo_index):
    w_mode = 2 * cfg["modal_window_px"] + 1
    _print_title(f"4) Jenks classification into {cfg['n_zones']} zones + "
                 f"{w_mode}x{w_mode} modal filter")
    classes, breaks = _zonify(combined_index, cfg["n_zones"], w_mode, "combined index")
    topo_classes, _ = _zonify(topo_index, cfg["n_zones"], w_mode, "topographic index")
    return classes, topo_classes, breaks


# =============================================================================
# 4.5) Combined vs. topographic-only zonification comparison
# =============================================================================
def step_4_5_comparison(cfg, classes, topo_classes):
    _print_title("4.5) Comparison: combined vs. topographic-only zonification")
    labels = cfg["labels"]

    m = np.isfinite(classes) & np.isfinite(topo_classes)
    df = pd.DataFrame({
        "combined": classes[m].astype(int),
        "topo": topo_classes[m].astype(int),
    })
    crosstab = pd.crosstab(df["combined"], df["topo"],
                            rownames=["combined"], colnames=["topo"])
    crosstab = crosstab.reindex(
        index=range(1, cfg["n_zones"] + 1), columns=range(1, cfg["n_zones"] + 1),
        fill_value=0)

    print("\n  Cross-tabulation (pixel count):")
    print(crosstab.to_string())

    agreement = float(np.trace(crosstab.values)) / float(crosstab.values.sum()) * 100
    print(f"\n  Spatial agreement between combined vs. topo zonification: {agreement:.1f}%")

    # Discrepancy raster: class difference (combined - topo)
    diff_raster = classes - topo_classes
    diff_raster[~m] = np.nan

    labeled_crosstab = crosstab.copy()
    labeled_crosstab.index = labels
    labeled_crosstab.columns = labels
    return crosstab, labeled_crosstab, agreement, diff_raster


# =============================================================================
# 5) Variable-rate doses and input costs
# =============================================================================
def step_5_costs(cfg, classes, transform_utm):
    _print_title("5) VRA prescription: doses, input, and costs")
    labels = cfg["labels"]
    doses = cfg["vra_doses"]

    res_x = abs(transform_utm.a)
    res_y = abs(transform_utm.e)
    area_px_ha = (res_x * res_y) / 10000.0
    print(f"  Grid resolution: {res_x:.2f} x {res_y:.2f} m "
          f"({area_px_ha * 10000:.1f} m2/px = {area_px_ha:.6f} ha/px)")

    valid_classes = classes[np.isfinite(classes)].astype(int)
    counts = np.bincount(valid_classes, minlength=cfg["n_zones"] + 1)[1:]

    field_stats = pd.DataFrame({
        "zone": labels,
        "n_pixels": counts,
        "area_ha": counts * area_px_ha,
        "dose_kg_ha": [doses[e] for e in labels],
    })
    field_stats["input_kg"] = field_stats["area_ha"] * field_stats["dose_kg_ha"]
    field_stats["cost_usd"] = field_stats["input_kg"] * cfg["input_price"]

    print("\n  Prescription by management zone:")
    print(field_stats.round(3).to_string(index=False))
    print(f"\n  Total area:  {field_stats['area_ha'].sum():.2f} ha")
    print(f"  Total input: {field_stats['input_kg'].sum():.1f} kg")
    print(f"  Total cost:  USD {field_stats['cost_usd'].sum():.2f}")
    return field_stats, area_px_ha


# =============================================================================
# 5.5) NDVI statistics per zone + NDVI-topography relationship
# =============================================================================
def step_5_5_ndvi_stats(cfg, field, elev, classes, transform_utm, crs_utm,
                         elev_smooth, slope_smooth, ndvi_field, area_px_ha):
    _print_title("5.5) NDVI statistics per zone and NDVI-topography relationship")
    labels = cfg["labels"]
    shape_utm = classes.shape

    # Reproject the (masked) layers onto the index's UTM grid
    ndvi_utm = gu.reproject_to_grid(
        ndvi_field, elev["transform"], elev["crs"], transform_utm, shape_utm, crs_utm)
    elev_utm = gu.reproject_to_grid(
        elev_smooth, elev["transform"], elev["crs"], transform_utm, shape_utm, crs_utm)
    slope_utm = gu.reproject_to_grid(
        slope_smooth, elev["transform"], elev["crs"], transform_utm, shape_utm, crs_utm)

    m = (np.isfinite(classes) & np.isfinite(ndvi_utm)
         & np.isfinite(elev_utm) & np.isfinite(slope_utm))
    df_ndvi = pd.DataFrame({
        "zone": classes[m].astype(int),
        "ndvi": ndvi_utm[m],
        "elev": elev_utm[m],
        "slope": slope_utm[m],
    })

    ndvi_stats = (
        df_ndvi.groupby("zone")
        .agg(n_px=("ndvi", "size"),
             ndvi_mean=("ndvi", "mean"), ndvi_median=("ndvi", "median"),
             ndvi_sd=("ndvi", "std"), ndvi_min=("ndvi", "min"),
             ndvi_max=("ndvi", "max"),
             elev_mean=("elev", "mean"), slope_mean=("slope", "mean"))
        .reset_index()
    )
    ndvi_stats["zone_label"] = [labels[z - 1] for z in ndvi_stats["zone"]]
    ndvi_stats["area_ha"] = ndvi_stats["n_px"] * area_px_ha
    ndvi_stats = ndvi_stats[
        ["zone_label", "n_px", "area_ha", "ndvi_mean", "ndvi_median", "ndvi_sd",
         "ndvi_min", "ndvi_max", "elev_mean", "slope_mean"]]

    print("\n  NDVI statistics per zone:")
    print(ndvi_stats.round(3).to_string(index=False))

    spearman = scipy_stats.spearmanr(df_ndvi["elev"], df_ndvi["ndvi"])
    groups = [g["ndvi"].values for _, g in df_ndvi.groupby("zone")]
    kruskal = scipy_stats.kruskal(*groups)

    print(f"\n  Spearman correlation (Elevation vs NDVI): "
          f"rho = {spearman.statistic:.3f}, p-value = {spearman.pvalue:.3e}")
    print(f"  Kruskal-Wallis (NDVI ~ zone): "
          f"chi2 = {kruskal.statistic:.2f}, p-value = {kruskal.pvalue:.3e}")

    df_ndvi["zone_label"] = pd.Categorical(
        [labels[z - 1] for z in df_ndvi["zone"]],
        categories=labels, ordered=True)
    return ndvi_stats, spearman, kruskal, df_ndvi


# =============================================================================
# 6) Charts p1..p7
# =============================================================================
def step_6_charts(cfg, field, elev, classes, transform_utm, crs_utm, diff_raster,
                   field_stats, spearman, df_ndvi, elev_smooth, slope_smooth, ndvi_field):
    _print_title("6) Generating charts p1..p7")
    folder = cfg["output_folder"]
    folder.mkdir(parents=True, exist_ok=True)
    labels = cfg["labels"]
    colors = [ZONE_COLORS[e] for e in labels]
    figs = {}

    # --- p1: area by zone -------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(field_stats["zone"], field_stats["area_ha"], color=colors,
                   edgecolor="0.3")
    ax.bar_label(bars, fmt="%.2f ha", padding=3)
    ax.set_xlabel("Management zone")
    ax.set_ylabel("Area (ha)")
    ax.set_title("Area by management zone (VRA)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, "p1_area_by_zone.png", folder)
    figs["p1"] = fig

    # --- p2: VRA map (class raster -> dissolved polygons) -------------------
    zones_gdf = gu.rasterize_to_polygons(
        classes, transform_utm, crs_utm, field_col="zone_id",
        simplify_tolerance=cfg["polygon_simplify_tolerance_m"],
        smooth_buffer=cfg["polygon_smooth_buffer_m"],
    )
    # `field` comes in cfg["processing_crs"] (EPSG:4326), but zones_gdf is
    # already in crs_utm (meters) from rasterize_to_polygons above. Both
    # geometries must share a CRS before comparing/filling gaps between them.
    field_utm = field.to_crs(crs_utm)
    zones_gdf = gu.fill_zone_gaps(zones_gdf, field_utm, field_col="zone_id")
    zones_gdf["zone_label"] = [labels[z - 1] for z in zones_gdf["zone_id"]]
    total_input = field_stats["input_kg"].sum()
    w = cfg["weights"]
    fig, ax = plt.subplots(figsize=(8, 7))
    zones_gdf.plot(ax=ax, color=[ZONE_COLORS[a] for a in zones_gdf["zone_label"]],
                    edgecolor="0.2", linewidth=0.3, legend=False)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(mpatches.Rectangle(
        (0, 0), 1, 1, transform=ax.transAxes, fill=False,
        edgecolor="#4a4a4a", linewidth=1.2, clip_on=False,
    ))
    ax.set_title("Management zone map (VRA)", fontsize=13)
    # Add the index summary below the map because the axes are hidden.
    fig.text(0.5, 0.02,
              f"Index = {w['elevation']}*Elev + {w['slope']}*Slope + "
              f"{w['ndvi']}*NDVI  |  Total input: {total_input:.1f} kg",
              ha="center", fontsize=9)
    handles = [mpatches.Patch(color=ZONE_COLORS[e], label=e) for e in labels]
    ax.legend(handles=handles, title="Zone", loc="upper right", frameon=True)
    fig.tight_layout()
    _save(fig, "p2_vra_zone_map.png", folder)
    figs["p2"] = fig

    # --- p3: elevation -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 7))
    _plot_raster(fig, ax, elev_smooth, elev["transform"], "terrain",
                 "Elevation (m)", cbar_label="m")
    fig.tight_layout()
    _save(fig, "p3_elevation.png", folder)
    figs["p3"] = fig

    # --- p4: slope -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 7))
    _plot_raster(fig, ax, slope_smooth, elev["transform"], SLOPE_CMAP,
                 "Slope (degrees)", cbar_label="degrees")
    fig.tight_layout()
    _save(fig, "p4_slope.png", folder)
    figs["p4"] = fig

    # --- p5: NDVI ----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 7))
    _plot_raster(fig, ax, ndvi_field, elev["transform"], NDVI_CMAP,
                 "NDVI", cbar_label="NDVI")
    fig.tight_layout()
    _save(fig, "p5_ndvi.png", folder)
    figs["p5"] = fig

    # --- p6: NDVI boxplot by zone ------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    box_data = [df_ndvi.loc[df_ndvi["zone_label"] == e, "ndvi"].values for e in labels]
    bp = ax.boxplot(box_data, tick_labels=labels, patch_artist=True,
                     medianprops={"color": "black"})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.set_xlabel("Zone (management environment)")
    ax.set_ylabel("NDVI")
    ax.set_title(f"NDVI distribution by zone\n"
                 f"Spearman rho = {spearman.statistic:.2f} | "
                 f"p-value = {spearman.pvalue:.2e}", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _save(fig, "p6_ndvi_boxplot.png", folder)
    figs["p6"] = fig

    # --- p7: combined vs. topo discrepancy ---------------------------------------
    fig, ax = plt.subplots(figsize=(8, 7))
    _plot_raster(fig, ax, diff_raster, transform_utm, "bwr",
                 "Zonification discrepancy: combined index vs. topo",
                 vmin=-2, vmax=2, cbar_label="Class difference (combined - topo)")
    # White pixels mean "no class difference" (perfect agreement) only *inside*
    # the field; outside the field they simply mean "no data". Drawing the
    # field boundary makes that distinction visible instead of leaving both
    # cases indistinguishable white.
    field_utm.boundary.plot(ax=ax, color="#4a4a4a", linewidth=0.8)
    fig.tight_layout()
    _save(fig, "p7_combined_vs_topo_discrepancy.png", folder)
    figs["p7"] = fig

    return figs


# =============================================================================
# 7) Technical PDF report
# =============================================================================
A4_PORTRAIT = (8.27, 11.69)
A4_LANDSCAPE = (11.69, 8.27)


def _save_page(pdf, fig, size=A4_PORTRAIT):
    """Saves `fig` as a PDF page with a fixed A4 size.

    Does not use bbox_inches="tight": that mode crops the sheet to the
    actual content, which is why some pages would come out large (full A4)
    and others small (cropped to the drawing). Fixing the figure size before
    saving keeps every report page the same size.
    """
    original = fig.get_size_inches().copy()
    fig.set_size_inches(*size)
    fig.set_dpi(180)
    fig.patch.set_facecolor("white")
    fig.patch.set_edgecolor("#4a4a4a")
    fig.patch.set_linewidth(1.0)
    pdf.savefig(fig)
    fig.set_size_inches(*original)  # does not affect the PNG already exported to disk


def _text_pages(pdf, blocks):
    """Lays out (style, text) blocks on A4 pages with wrapped text."""
    styles = {"h1": (15, "bold", 58), "h2": (12, "bold", 72), "p": (10, "normal", 98)}
    lines = []  # (fontsize, weight, leading_space, text)
    for style, text in blocks:
        fs, weight, width = styles[style]
        for paragraph in text.split("\n"):
            wrapped = textwrap.wrap(paragraph, width=width) or [""]
            for i, ln in enumerate(wrapped):
                lines.append((fs, weight, 10 if i == 0 else 0, ln))
        lines.append((fs, weight, 0, ""))

    per_page = 40
    for i in range(0, len(lines), per_page):
        chunk = lines[i:i + per_page]
        fig = plt.figure(figsize=(8.27, 11.69))  # A4
        y = 0.97
        for fs, weight, leading, ln in chunk:
            y -= leading / 720.0
            fig.text(0.09, y, ln, fontsize=fs, fontweight=weight,
                     family="sans-serif", va="top")
            y -= (fs + 6) / 720.0
        pdf.savefig(fig)
        plt.close(fig)


def _table_page(pdf, df, title, note=None):
    """Renders a DataFrame as a table on a landscape A4 page."""
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    integer_columns = {"n_px", "n_pixels"}
    cell_text = []
    for row in df.itertuples(index=False, name=None):
        cells = []
        for column, value in zip(df.columns, row):
            if isinstance(value, (float, np.floating)):
                fmt = ".0f" if column in integer_columns else ".2f"
                cells.append(format(value, fmt))
            else:
                cells.append(str(value))
        cell_text.append(cells)
    table = ax.table(cellText=cell_text,
                      colLabels=[str(c) for c in df.columns],
                      rowLabels=[str(i) for i in df.index] if df.index.name else None,
                      loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    for j in range(len(df.columns)):
        table[0, j].set_text_props(fontweight="bold")
        table[0, j].set_facecolor("#e8e8e8")
    if note:
        fig.text(0.5, 0.06, note, ha="center", fontsize=9, style="italic")
    _save_page(pdf, fig, A4_LANDSCAPE)
    plt.close(fig)


def step_7_report(cfg, figs, ndvi_file_name, breaks, crosstab, agreement,
                   field_stats, ndvi_stats, spearman, kruskal):
    _print_title("7) Generating technical PDF report")
    folder = cfg["output_folder"]
    date = datetime.now()
    pdf_path = folder / f"Elevation_Costs_Report_{date:%Y%m%d}.pdf"
    w = cfg["weights"]

    with PdfPages(pdf_path) as pdf:
        # --- cover page ---------------------------------------------------------
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.5, 0.62, "Technical Report", ha="center", fontsize=16)
        fig.text(0.5, 0.56, "Elevation and NDVI Zonification\nfor Variable-Rate Application (VRA)",
                 ha="center", fontsize=22, fontweight="bold")
        fig.text(0.5, 0.44, "Applied GIS portfolio project",
                 ha="center", fontsize=12)
        fig.text(0.5, 0.38, f"Date: {date:%m/%d/%Y}", ha="center", fontsize=12)
        fig.text(0.5, 0.10, "Automatically generated by elevation_costs_ndvi.py",
                 ha="center", fontsize=9, style="italic")
        pdf.savefig(fig)
        plt.close(fig)

        # --- 1. question and hypothesis + inputs --------------------------------
        _text_pages(pdf, [
            ("h1", "1. Question and hypothesis"),
            ("p", "Question: within the field, do the high zones (rises) show better "
                  "crop development (measured by NDVI) than the low zones?"),
            ("p", "Hypothesis: in rice, the higher ground tends to show better crop "
                  "vigor because water does not pool excessively there; the low areas "
                  "may suffer from prolonged flooding. If the hypothesis holds, the "
                  "elevation + NDVI zonification should show NDVI increasing toward "
                  "the High zone."),
            ("h1", "2. Inputs used"),
            ("p", f"- DEM (elevation): Copernicus GLO-30 downloaded via Google Earth "
                  f"Engine ({cfg['elevation']})."),
            ("p", f"- Slope: derived from the DEM in GEE ({cfg['slope']}), in degrees."),
            ("p", f"- NDVI: Sentinel-2 harmonized, scene {ndvi_file_name}."),
            ("p", f"- Field: {cfg['field']}."),
            ("h1", "3. Method"),
            ("p", f"Combined index = {w['elevation']}*Elev + {w['slope']}*Slope + "
                  f"{w['ndvi']}*NDVI (min-max normalized layers), Gaussian-smoothed "
                  f"(sigma={cfg['combined_gaussian_sigma']}) before classification. "
                  f"Classification by natural Jenks breaks into {cfg['n_zones']} zones "
                  f"and a modal filter "
                  f"(window {2 * cfg['modal_window_px'] + 1}x{2 * cfg['modal_window_px'] + 1}) "
                  f"for spatial generalization. After vectorization, zone boundaries are "
                  f"rounded with a morphological closing+opening pass "
                  f"({cfg['polygon_smooth_buffer_m']} m buffer) and simplified "
                  f"({cfg['polygon_simplify_tolerance_m']} m tolerance) for a cleaner "
                  f"cartographic output. Grid processing in {cfg['processing_crs']} and "
                  f"area calculation in a UTM CRS."),
        ])

        # --- weights table ------------------------------------------------------
        weights_df = pd.DataFrame({
            "Layer": ["Elevation", "Slope", "NDVI"],
            "Weight": [w["elevation"], w["slope"], w["ndvi"]],
        })
        _table_page(pdf, weights_df, "Combined index weights")

        # --- 4. input layers ---------------------------------------------------
        _text_pages(pdf, [("h1", "4. Input layers"),
                          ("p", "Elevation and slope smoothed with a focal mean; "
                                "NDVI realigned to the DEM grid and smoothed.")])
        for key in ("p3", "p4", "p5"):
            _save_page(pdf, figs[key])

        # --- 5. zonification --------------------------------------------------------
        _text_pages(pdf, [
            ("h1", "5. VRA zonification"),
            ("p", f"Jenks breaks of the combined index: "
                  f"{[round(b, 4) for b in breaks]}. Labels: "
                  f"{', '.join(cfg['labels'])}."),
        ])
        _save_page(pdf, figs["p1"])
        _save_page(pdf, figs["p2"])

        # --- 6. NDVI vs. topo comparison ----------------------------------------------
        _text_pages(pdf, [
            ("h1", "6. Comparison: combined vs. topographic-only zonification"),
            ("p", "How much does the zonification change if NDVI is added on top of "
                  "topography? The discrepancy map shows the class difference "
                  "(combined - topo): blue = the combined zone ended up lower, "
                  "red = higher, white = no change."),
            ("p", f"Spatial agreement between both zonifications: {agreement:.1f}%."),
        ])
        _save_page(pdf, figs["p7"])
        _table_page(pdf, crosstab,
                    "Cross-tabulation (pixel count): combined vs. topo")

        # --- 7. NDVI-topography relationship ------------------------------------------
        _text_pages(pdf, [
            ("h1", "7. NDVI - topography relationship"),
            ("p", f"Spearman correlation (Elevation vs NDVI): "
                  f"rho = {spearman.statistic:.3f}, p-value = {spearman.pvalue:.3e}."),
            ("p", f"Kruskal-Wallis (NDVI ~ zone): chi2 = {kruskal.statistic:.2f}, "
                  f"p-value = {kruskal.pvalue:.3e}."),
            ("p", "If rho > 0 with a low p-value and median NDVI increases from the "
                  "Low zone to the High zone, the 'high ground' hypothesis is supported."),
        ])
        _save_page(pdf, figs["p6"])
        _table_page(pdf, ndvi_stats.round(2),
                    "NDVI statistics by zone")

        # --- 8. prescription and input costs ---------------------------------------------
        _text_pages(pdf, [
            ("h1", "8. Prescription and input costs"),
            ("p", f"Dose by zone (kg/ha): {cfg['vra_doses']}. "
                  f"Input price: USD {cfg['input_price']}/kg."),
            ("p", f"Total area: {field_stats['area_ha'].sum():.2f} ha | "
                  f"Total input: {field_stats['input_kg'].sum():.1f} kg | "
                  f"Total cost: USD {field_stats['cost_usd'].sum():.2f}."),
            ("p", "The spread in doses reflects how differentiated the zones are: "
                  "the more contrast between environments, the more sense variable-"
                  "rate application makes compared to a uniform dose."),
        ])
        _table_page(pdf, field_stats.round(3),
                    "Dose, input, and cost by management zone")

        # --- 9. recommendations + technical summary ------------------------------------
        _text_pages(pdf, [
            ("h1", "9. What to do with this"),
            ("p", "- Validate the zones in the field before applying real doses: the "
                  "map is a spatial hypothesis, not a recipe."),
            ("p", "- Repeat the analysis with NDVI from other dates to check the "
                  "temporal stability of the environments."),
            ("p", "- Compare against yield maps if available: the environments should "
                  "explain part of the yield variability."),
            ("p", "- Adjust the doses with local agronomic recommendations; the values "
                  "in this report are for didactic example purposes only."),
            ("h1", "10. Technical summary"),
            ("p", "- DEM: Copernicus GLO-30 (30 m) via Google Earth Engine."),
            ("p", "- NDVI: Sentinel-2 harmonized (10 m, resampled to the DEM grid)."),
            ("p", "- Classification: natural Jenks breaks + modal filter."),
            ("p", f"- CRS: processing in {cfg['processing_crs']}, areas in UTM."),
            ("p", "- Software: Python (rasterio, geopandas, numpy, scipy, jenkspy, "
                  "matplotlib)."),
        ])

    print(f"  [ok] {pdf_path.name}")


# =============================================================================
# main
# =============================================================================
def main():
    cfg = CONFIG
    cfg["output_folder"].mkdir(parents=True, exist_ok=True)

    field, elev, slope, ndvi = step_1_load_inputs(cfg)
    elev_smooth, slope_smooth, ndvi_field = step_2_process(cfg, field, elev, slope, ndvi)
    combined_index, topo_index, transform_utm, crs_utm = step_3_indices(
        cfg, field, elev, elev_smooth, slope_smooth, ndvi_field)
    classes, topo_classes, breaks = step_4_zonification(cfg, combined_index, topo_index)
    crosstab, _, agreement, diff_raster = step_4_5_comparison(cfg, classes, topo_classes)
    field_stats, area_px_ha = step_5_costs(cfg, classes, transform_utm)
    ndvi_stats, spearman, kruskal, df_ndvi = step_5_5_ndvi_stats(
        cfg, field, elev, classes, transform_utm, crs_utm,
        elev_smooth, slope_smooth, ndvi_field, area_px_ha)
    figs = step_6_charts(cfg, field, elev, classes, transform_utm, crs_utm, diff_raster,
                          field_stats, spearman, df_ndvi,
                          elev_smooth, slope_smooth, ndvi_field)
    step_7_report(cfg, figs, cfg["ndvi"], breaks, crosstab, agreement,
                   field_stats, ndvi_stats, spearman, kruskal)

    _print_title("Pipeline complete. Outputs in: " + str(cfg["output_folder"]))


if __name__ == "__main__":
    main()
