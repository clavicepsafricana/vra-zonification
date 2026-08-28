# © 2026 Agustín Medina — Raster Agro (rasteragro.com)
# Shared for portfolio purposes only. All rights reserved.
#
# =============================================================================
# geo_utils.py
# Shared geospatial utilities for raster and vector processing.
#
# Core raster/vector handling functions (reading, reprojection, masking,
# focal filters, break classification, and vectorization) reused across
# the course's various zonification pipelines.
#
# Author: Agustin Medina
# Purpose: reusable utilities for an applied GIS zonification workflow.
# =============================================================================

from __future__ import annotations

import numpy as np
import geopandas as gpd
import rasterio
from rasterio import features
from rasterio.crs import CRS
from rasterio.transform import array_bounds
from rasterio.warp import calculate_default_transform, reproject, Resampling
from scipy.ndimage import gaussian_filter, uniform_filter
from shapely.geometry import shape


# -----------------------------------------------------------------------------
# Input reading
# -----------------------------------------------------------------------------
def read_field(path, dst_crs=None):
    """
    Reads the field shapefile and returns it as a GeoDataFrame.
    If dst_crs is not None, reprojects it to that CRS.
    """
    field = gpd.read_file(path)
    if len(field) == 0:
        raise ValueError(f"The field shapefile is empty: {path}")
    # buffer(0) repairs invalid geometries (self-intersections)
    field["geometry"] = field.geometry.buffer(0)
    field = field[~field.geometry.is_empty].copy()
    if dst_crs is not None and field.crs != CRS.from_user_input(dst_crs):
        field = field.to_crs(dst_crs)
    return field


def read_raster(path):
    """
    Reads a single-band raster and returns a simple dictionary:
    {"data": np.float32 2D, "transform": Affine, "crs": CRS, "name": str}
    Infinite values are converted to NaN.
    """
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)
        name = src.descriptions[0] if src.descriptions and src.descriptions[0] else src.name
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
        data[~np.isfinite(data)] = np.nan
        return {
            "data": data,
            "transform": src.transform,
            "crs": src.crs,
            "name": name,
        }


# -----------------------------------------------------------------------------
# Reprojection and resampling
# -----------------------------------------------------------------------------
def reproject_raster(data, transform, crs, dst_crs, resampling=Resampling.bilinear):
    """
    Reprojects a 2D array to another CRS, automatically calculating an
    appropriate output grid (resolution and extent) for the destination CRS.
    If already in dst_crs, does nothing. Returns (data, transform, crs).
    """
    dst_crs = CRS.from_user_input(dst_crs)
    if crs == dst_crs:
        return data, transform, crs
    height, width = data.shape
    left, bottom, right, top = array_bounds(height, width, transform)
    dst_transform, dst_width, dst_height = calculate_default_transform(
        crs, dst_crs, width, height, left, bottom, right, top
    )
    dst = np.full((dst_height, dst_width), np.nan, dtype=np.float32)
    reproject(
        source=data,
        destination=dst,
        src_transform=transform,
        src_crs=crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=resampling,
    )
    return dst, dst_transform, dst_crs


def reproject_to_grid(data, transform, crs, dst_transform, dst_shape, dst_crs,
                       resampling=Resampling.bilinear):
    """
    Resamples a 2D array to be pixel-aligned with an exact destination grid
    (same CRS, transform, and shape as another layer).
    Used to bring two rasters with different resolution/origin onto a common
    grid before operating between them.
    """
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    reproject(
        source=data,
        destination=dst,
        src_transform=transform,
        src_crs=crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=resampling,
    )
    return dst


# -----------------------------------------------------------------------------
# Masking with the field polygon
# -----------------------------------------------------------------------------
def clip_to_field(data, transform, field):
    """
    Sets NaN outside the field polygon (same grid, no extent cropping).
    `field` must be in the raster's CRS.
    """
    geoms = [g.__geo_interface__ for g in field.geometry]
    mask = features.geometry_mask(
        geoms, out_shape=data.shape, transform=transform, invert=True
    )
    output = data.copy()
    output[~mask] = np.nan
    return output


# -----------------------------------------------------------------------------
# Focal filters
# -----------------------------------------------------------------------------
def focal_mean(a, w, na_only=False):
    """
    Calculates a spatial w x w moving average, ignoring missing values
    (NaN) both in the window and in the central pixel. With na_only=True,
    it acts as a fill pass: only writes to pixels that were originally NaN
    and have at least one valid neighbor, leaving pixels that already had
    data untouched.
    """
    valid = np.isfinite(a)
    values = uniform_filter(np.where(valid, a, 0.0), size=w, mode="constant", cval=0.0)
    counts = uniform_filter(valid.astype(np.float64), size=w, mode="constant", cval=0.0)
    output = np.full_like(a, np.nan)
    np.divide(values, counts, out=output, where=counts > 0)
    if na_only:
        output = np.where(valid, a, output)
    return output


def smooth_index(a, window, fill_passes):
    """
    Smooths a continuous raster with a moving average and then fills NaN gaps
    with `fill_passes` passes of neighborhood mean (each pass can only fill a
    NaN pixel that has at least one valid neighbor).
    """
    smoothed = focal_mean(a, window)
    for _ in range(fill_passes):
        smoothed = focal_mean(smoothed, window, na_only=True)
    return smoothed


def gaussian_smooth(a, sigma):
    """Applies Gaussian smoothing while ignoring NaN values in each window."""
    if sigma <= 0:
        return a.copy()
    valid = np.isfinite(a)
    values = gaussian_filter(np.where(valid, a, 0.0), sigma=sigma, mode="constant", cval=0.0)
    weights = gaussian_filter(valid.astype(np.float64), sigma=sigma, mode="constant", cval=0.0)
    output = np.full_like(a, np.nan)
    np.divide(values, weights, out=output, where=weights > 0)
    return output


def modal_filter(classes, w, n_classes):
    """
    w x w modal filter for classes 1..n_classes: replaces each pixel with the
    most frequent class within its window, even in pixels where the original
    value was NaN. Used to spatially generalize a classification (removing
    isolated pixels / border noise). The final mask (which clips to the area
    of interest) is applied by the caller, with whatever criteria fits each
    pipeline.
    """
    valid = np.isfinite(classes)
    if not valid.any():
        return classes.copy()
    c = np.where(valid, classes, 0).astype(np.int32)
    counts = np.stack(
        [uniform_filter((c == k).astype(np.float64), size=w, mode="constant", cval=0.0)
         for k in range(1, n_classes + 1)]
    )
    has_data = counts.sum(axis=0) > 0
    winner = counts.argmax(axis=0) + 1
    output = winner.astype(np.float32)
    output[~has_data] = np.nan
    return output


# -----------------------------------------------------------------------------
# Jenks break classification
# -----------------------------------------------------------------------------
def jenks_breaks(values, n_classes):
    """
    Jenks breaks (exact Fisher-Jenks, via jenkspy) on finite values:
    minimizes within-class variance and maximizes between-class variance.
    Returns a list of n_classes+1 cut points (min ... max).
    """
    import jenkspy

    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError("No valid values to compute Jenks breaks.")
    return [float(b) for b in jenkspy.jenks_breaks(vals, n_classes=n_classes)]


def classify_by_breaks(a, breaks):
    """
    Classifies a continuous raster into classes 1..n according to breaks
    [b0..bn].
    Intervals are [lo, hi) except the last, which closes at hi; with a small
    padding of +/-1e-6 at the extremes to cover the entire range
    (include.lowest).
    """
    output = np.full(a.shape, np.nan, dtype=np.float32)
    n = len(breaks) - 1
    for k in range(n):
        lo, hi = breaks[k], breaks[k + 1]
        if k == n - 1:
            m = (a >= lo) & (a <= hi)
        else:
            m = (a >= lo) & (a < hi)
        output[m] = k + 1
    return output


# -----------------------------------------------------------------------------
# Zone vectorization
# -----------------------------------------------------------------------------
def smooth_polygons(geometry, smooth_buffer):
    """
    Morphological smoothing of polygon edges: a closing pass (dilate then
    erode) followed by an opening pass (erode then dilate), both with round
    joins. This rounds off the staircase edges left by raster-to-vector
    conversion (closing fills small notches / smooths convex jaggedness;
    opening removes small protrusions / smooths concave jaggedness) without
    touching which class each area was assigned in the source raster -
    smooth_buffer only reshapes the boundary that was already decided by
    the classification, it does not reclassify anything.
    `smooth_buffer` is in the geometry's CRS linear units (e.g. meters in a
    UTM CRS). A good starting point is 1-2x the raster's pixel size.
    """
    if smooth_buffer <= 0:
        return geometry
    return (
        geometry
        .buffer(smooth_buffer, join_style=1)
        .buffer(-smooth_buffer, join_style=1)
        .buffer(-smooth_buffer, join_style=1)
        .buffer(smooth_buffer, join_style=1)
    )


def rasterize_to_polygons(classes, transform, crs, field_col="zone_id",
                           simplify_tolerance=0.0, smooth_buffer=0.0):
    """
    Converts the class raster into dissolved polygons per class.
    Returns a GeoDataFrame with column `field_col` and the raster's CRS.

    `smooth_buffer` (optional): if > 0, applies `smooth_polygons` to round
    off the raster-to-vector staircase edges before simplification. This is
    purely a cartographic/visual generalization step - the zone each patch
    belongs to was already fixed by the classified raster; smoothing only
    reshapes its boundary.
    `simplify_tolerance` (optional): Douglas-Peucker vertex reduction,
    applied after smoothing, to keep polygon files lighter.

    Note: since `smooth_buffer` is applied independently per class, the
    erosion pass of neighboring zones can shrink by slightly different
    amounts along a shared border, leaving thin unclassified gaps between
    zones. Run the result through `fill_zone_gaps` (with the field polygon)
    if you need a gap-free zone map for cartographic output.
    """
    valid = np.isfinite(classes)
    columns = [field_col, "geometry"]
    if not valid.any():
        return gpd.GeoDataFrame(columns=columns, geometry="geometry", crs=crs)

    mask = valid.astype(np.uint8)
    c = np.where(valid, classes, 0).astype(np.int32)
    results = []
    for shape_geom, value in features.shapes(c, mask=mask, transform=transform):
        v = int(value)
        if v <= 0:
            continue
        results.append((v, shape(shape_geom)))
    if not results:
        return gpd.GeoDataFrame(columns=columns, geometry="geometry", crs=crs)

    gdf = gpd.GeoDataFrame(results, columns=columns, geometry="geometry", crs=crs)
    dissolved = gdf.dissolve(by=field_col, as_index=False)
    dissolved["geometry"] = dissolved.geometry.buffer(0)
    if smooth_buffer > 0:
        dissolved["geometry"] = smooth_polygons(dissolved.geometry, smooth_buffer)
    if simplify_tolerance > 0:
        dissolved["geometry"] = dissolved.geometry.simplify(
            simplify_tolerance, preserve_topology=True
        )
    return dissolved


def fill_zone_gaps(zones_gdf, field, field_col="zone_id"):
    """
    Post-processes independently-smoothed zones (smooth_polygons applied
    per class in rasterize_to_polygons): fills the micro-gaps left between
    neighboring zones by assigning each gap to whichever zone it shares the
    most border length with. This does not reclassify anything - it only
    closes the thin unclassified slivers produced by each polygon's
    independent buffer erosion pass.

    `zones_gdf`: already-smoothed GeoDataFrame (one row per zone), with
    column `field_col` and geometry in the same CRS as `field`.
    `field`: field boundary GeoDataFrame, same CRS as `zones_gdf`.
    """
    union_zones = zones_gdf.geometry.union_all()
    field_union = field.geometry.union_all()
    gaps = field_union.difference(union_zones)

    if gaps.is_empty:
        return zones_gdf

    gap_polys = [gaps] if gaps.geom_type == "Polygon" else list(gaps.geoms)
    zones_gdf = zones_gdf.copy()

    for gap in gap_polys:
        # discard sub-millimeter geometric noise
        if gap.area < 1e-8:
            continue
        best_idx, best_len = None, -1
        for idx, geom in zones_gdf.geometry.items():
            shared = gap.buffer(1e-6).intersection(geom.buffer(1e-6)).length
            if shared > best_len:
                best_len, best_idx = shared, idx
        if best_idx is not None:
            zones_gdf.loc[best_idx, "geometry"] = (
                zones_gdf.loc[best_idx, "geometry"].union(gap)
            )

    return zones_gdf


# -----------------------------------------------------------------------------
# Misc
# -----------------------------------------------------------------------------
def normalize_minmax(a):
    """Min-max normalization on finite values: (x - min) / (max - min)."""
    vals = a[np.isfinite(a)]
    if vals.size == 0:
        raise ValueError("No valid values to normalize.")
    min_val, max_val = float(vals.min()), float(vals.max())
    if max_val == min_val:
        return np.zeros_like(a)
    return (a - min_val) / (max_val - min_val)


def area_ha(field):
    """Total field area in hectares (projects to an estimated UTM zone)."""
    if field.crs is None:
        raise ValueError("The field has no CRS defined.")
    if field.crs.is_geographic:
        field = field.to_crs(field.estimate_utm_crs())
    return float(field.geometry.area.sum() / 10000.0)