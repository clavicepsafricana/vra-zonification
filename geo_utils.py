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
from scipy.ndimage import uniform_filter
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
def rasterize_to_polygons(classes, transform, crs, field_col="zone_id"):
    """
    Converts the class raster into dissolved polygons per class.
    Returns a GeoDataFrame with column `field_col` and the raster's CRS.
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
    return dissolved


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
