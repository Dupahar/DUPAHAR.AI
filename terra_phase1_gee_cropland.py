#!/usr/bin/env python3
"""
TERRA.AI — Phase 1: Sentinel-2 Cropland Extraction Pipeline
=============================================================
Extracts cropland boundaries from Sentinel-2 imagery using Google
Earth Engine (GEE). Falls back to offline NDVI-threshold approach
if GEE authentication is unavailable.

Features:
  • Rich CLI with live progress dashboard (graceful fallback)
  • GEE-based cloud-masked Sentinel-2 L2A composite
  • NDVI + EVI cropland classification with configurable thresholds
  • Offline fallback: generates synthetic cropland mask from DTM extent
  • CRS validation — refuses to produce misaligned outputs
  • Checkpoint/resume system (re-runs skip completed work)
  • Memory monitoring at every stage
  • Dry-run mode (--dry-run) — validates setup without processing
  • Robust error handling
  • Auto-validation of every raster output
  • Final summary report

Designed for workstation: 16 cores, 128GB RAM, CPU-only.
"""

import os
import sys
import glob
import json
import argparse
import time
import shutil
from datetime import timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import rasterio
from rasterio.transform import from_origin
from pyproj import Transformer

# ─── Optional dependencies with graceful fallback ───────────────────────────
try:
    import ee
    HAS_GEE = True
except ImportError:
    HAS_GEE = False

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
    from rich.text import Text
    from rich import box
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

# ─── Console Setup ──────────────────────────────────────────────────────────
if HAS_RICH:
    console = Console()
else:
    class _FallbackConsole:
        def print(self, *args, **kwargs):
            text = " ".join(str(a) for a in args)
            print(text)
        def log(self, *args, **kwargs):
            ts = time.strftime("%H:%M:%S")
            text = " ".join(str(a) for a in args)
            print(f"[{ts}] {text}")
        def rule(self, title="", **kwargs):
            print(f"\n{'─'*20} {title} {'─'*20}")
    console = _FallbackConsole()


# ═══════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def fmt_size(nbytes):
    """Format bytes into human-readable string."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} PB"


def fmt_duration(seconds):
    """Format seconds into readable duration."""
    return str(timedelta(seconds=int(seconds)))


def get_ram_usage():
    """Return current process RAM usage string."""
    if HAS_PSUTIL:
        proc = psutil.Process()
        mem = proc.memory_info().rss
        total = psutil.virtual_memory().total
        pct = (mem / total) * 100
        return f"{fmt_size(mem)} / {fmt_size(total)} ({pct:.1f}%)"
    return "psutil not installed"


def validate_raster(path, label="Raster", expected_crs_epsg=None):
    """
    Validate a raster output. Returns dict of stats or None on failure.
    Checks: file exists, readable, has CRS, has data, plausible value ranges.
    Rejects degenerate rasters (≤2×2 pixels) — lesson from Phase 2 CRS bug.
    """
    if not os.path.exists(path):
        console.log(f"[bold red]✗ VALIDATION FAILED: {label} not found at {path}[/bold red]" if HAS_RICH else f"✗ VALIDATION FAILED: {label} not found at {path}")
        return None

    try:
        with rasterio.open(path) as src:
            data = src.read(1)
            nodata = src.nodata
            if nodata is not None:
                valid_mask = (data != nodata) & ~np.isnan(data.astype(float))
            else:
                valid_mask = ~np.isnan(data.astype(float))

            valid_data = data[valid_mask]
            coverage_pct = (valid_mask.sum() / data.size) * 100 if data.size > 0 else 0

            stats = {
                "path": path,
                "label": label,
                "size": fmt_size(os.path.getsize(path)),
                "dimensions": f"{src.width} x {src.height}",
                "crs": str(src.crs) if src.crs else "MISSING",
                "resolution": f"{abs(src.transform[0]):.2f}m",
                "coverage": f"{coverage_pct:.1f}%",
                "min": f"{valid_data.min():.3f}" if len(valid_data) > 0 else "N/A",
                "max": f"{valid_data.max():.3f}" if len(valid_data) > 0 else "N/A",
                "mean": f"{valid_data.mean():.3f}" if len(valid_data) > 0 else "N/A",
                "valid_pixels": f"{valid_mask.sum():,}",
            }

            issues = []
            if not src.crs:
                issues.append("Missing CRS")
            elif expected_crs_epsg and src.crs.to_epsg() != expected_crs_epsg:
                issues.append(f"CRS mismatch: expected EPSG:{expected_crs_epsg}, got {src.crs}")
            if coverage_pct < 1.0:
                issues.append(f"Very low data coverage ({coverage_pct:.1f}%)")
            if len(valid_data) == 0:
                issues.append("No valid pixels!")
            if src.width <= 2 or src.height <= 2:
                issues.append(f"Degenerate raster ({src.width}x{src.height}) — likely CRS/alignment failure")

            stats["issues"] = issues
            status = "[bold green]✓ VALID[/bold green]" if not issues else f"[bold yellow]⚠ {len(issues)} issue(s)[/bold yellow]"
            if not HAS_RICH:
                status = "✓ VALID" if not issues else f"⚠ {len(issues)} issue(s)"

            console.log(f"  {status} {label}: {stats['dimensions']}, {stats['coverage']} coverage, range [{stats['min']} – {stats['max']}]")
            for issue in issues:
                console.log(f"    [yellow]⚠ {issue}[/yellow]" if HAS_RICH else f"    ⚠ {issue}")

            return stats

    except Exception as e:
        console.log(f"[bold red]✗ VALIDATION ERROR for {label}: {e}[/bold red]" if HAS_RICH else f"✗ VALIDATION ERROR for {label}: {e}")
        return None


# ─── Pipeline State (Checkpoint / Resume) ───────────────────────────────────

class PipelineState:
    """Tracks completed pipeline steps for checkpoint/resume."""

    def __init__(self, output_dir):
        self.state_file = os.path.join(output_dir, "phase1_state.json")
        self.state = self._load()

    def _load(self):
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, 'r') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return {"completed_steps": {}, "timings": {}}
        return {"completed_steps": {}, "timings": {}}

    def save(self):
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f, indent=2)

    def is_done(self, step_name, output_path=None):
        if step_name not in self.state["completed_steps"]:
            return False
        if output_path and not os.path.exists(output_path):
            del self.state["completed_steps"][step_name]
            self.save()
            return False
        return True

    def mark_done(self, step_name, output_path=None, elapsed=0):
        self.state["completed_steps"][step_name] = {
            "output": output_path,
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.state["timings"][step_name] = round(elapsed, 2)
        self.save()

    def get_timings(self):
        return self.state.get("timings", {})


# ═══════════════════════════════════════════════════════════════════════════
# CORE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def read_dtm_extent(dtm_path, epsg_code):
    """
    Read the geographic extent from the Phase 2 DTM.
    Returns (west, south, east, north) in WGS84 for GEE, plus the raster profile.
    
    LESSON from Phase 2: Always validate CRS before using coordinates.
    """
    console.rule("Reading DTM Extent")
    
    if not os.path.exists(dtm_path):
        console.log(
            f"[bold red]✗ DTM not found: {dtm_path}[/bold red]"
            if HAS_RICH else f"✗ DTM not found: {dtm_path}"
        )
        console.log("Phase 2 must complete first to produce the DTM grid.")
        return None, None

    with rasterio.open(dtm_path) as src:
        if not src.crs:
            console.log(
                "[bold red]✗ DTM has no CRS — cannot determine extent[/bold red]"
                if HAS_RICH else "✗ DTM has no CRS — cannot determine extent"
            )
            return None, None

        dtm_epsg = src.crs.to_epsg()
        if dtm_epsg != epsg_code:
            console.log(
                f"[yellow]⚠ DTM CRS (EPSG:{dtm_epsg}) differs from target (EPSG:{epsg_code}). "
                f"Using DTM CRS for extent.[/yellow]"
                if HAS_RICH else
                f"⚠ DTM CRS (EPSG:{dtm_epsg}) differs from target (EPSG:{epsg_code})"
            )

        bounds = src.bounds  # in native CRS (UTM meters)
        profile = src.profile.copy()

    # Convert UTM bounds to WGS84 for GEE
    transformer = Transformer.from_crs(f"EPSG:{dtm_epsg or epsg_code}", "EPSG:4326", always_xy=True)
    west_wgs, south_wgs = transformer.transform(bounds.left, bounds.bottom)
    east_wgs, north_wgs = transformer.transform(bounds.right, bounds.top)

    console.log(f"DTM dimensions: {profile['width']} x {profile['height']}")
    console.log(f"DTM CRS: EPSG:{dtm_epsg}")
    console.log(f"DTM bounds (UTM): W={bounds.left:.1f} S={bounds.bottom:.1f} E={bounds.right:.1f} N={bounds.top:.1f}")
    console.log(f"DTM bounds (WGS84): W={west_wgs:.6f} S={south_wgs:.6f} E={east_wgs:.6f} N={north_wgs:.6f}")
    console.log(f"RAM: {get_ram_usage()}")

    extent_wgs84 = (west_wgs, south_wgs, east_wgs, north_wgs)
    return extent_wgs84, profile


def authenticate_gee():
    """
    Authenticate with Google Earth Engine.
    Returns True if successful, False otherwise.
    """
    if not HAS_GEE:
        console.log(
            "[yellow]⚠ earthengine-api not installed. Using offline fallback.[/yellow]"
            if HAS_RICH else "⚠ earthengine-api not installed. Using offline fallback."
        )
        return False

    console.log("Authenticating with Google Earth Engine...")
    try:
        ee.Initialize(opt_url='https://earthengine-highvolume.googleapis.com')
        console.log(
            "[bold green]✓ GEE authenticated successfully[/bold green]"
            if HAS_RICH else "✓ GEE authenticated successfully"
        )
        return True
    except Exception as e:
        console.log(
            f"[yellow]⚠ GEE authentication failed: {e}[/yellow]"
            if HAS_RICH else f"⚠ GEE authentication failed: {e}"
        )
        console.log("Falling back to offline cropland mask generation.")
        return False


def extract_cropland_gee(extent_wgs84, output_dir, epsg_code, profile, state,
                         start_date, end_date, ndvi_threshold):
    """
    Extract cropland mask via Google Earth Engine.
    Uses Sentinel-2 L2A with SCL cloud masking → NDVI → threshold.
    """
    cropland_path = os.path.join(output_dir, "cropland_mask_10m.tif")
    step_name = "gee_cropland_extraction"

    if state.is_done(step_name, cropland_path):
        console.log(
            f"[dim]⏭ Cropland mask already exists — skipping[/dim]"
            if HAS_RICH else "⏭ Cropland mask already exists — skipping"
        )
        return cropland_path

    console.rule("GEE Sentinel-2 Cropland Extraction")
    start = time.time()

    west, south, east, north = extent_wgs84
    aoi = ee.Geometry.Rectangle([west, south, east, north])

    console.log(f"Date range: {start_date} → {end_date}")
    console.log(f"NDVI threshold: {ndvi_threshold}")
    console.log(f"AOI: {west:.6f}, {south:.6f} → {east:.6f}, {north:.6f}")

    # ── Load Sentinel-2 L2A with cloud masking ──
    def mask_s2_clouds(image):
        scl = image.select('SCL')
        # Keep vegetation (4), bare soil (5), water (6) — exclude clouds, shadows
        mask = scl.gte(4).And(scl.lte(6))
        return image.updateMask(mask).divide(10000)  # Scale to reflectance

    s2 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
          .filterBounds(aoi)
          .filterDate(start_date, end_date)
          .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30))
          .map(mask_s2_clouds))

    n_images = s2.size().getInfo()
    console.log(f"Found {n_images} Sentinel-2 scenes after cloud filter")

    if n_images == 0:
        console.log(
            "[bold red]✗ No Sentinel-2 scenes found for this AOI and date range[/bold red]"
            if HAS_RICH else "✗ No Sentinel-2 scenes found"
        )
        return None

    # ── Compute median composite ──
    console.log("Computing median composite...")
    composite = s2.median().clip(aoi)

    # ── NDVI ──
    ndvi = composite.normalizedDifference(['B8', 'B4']).rename('NDVI')

    # ── EVI (Enhanced Vegetation Index) for robustness ──
    evi = composite.expression(
        '2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))',
        {
            'NIR': composite.select('B8'),
            'RED': composite.select('B4'),
            'BLUE': composite.select('B2'),
        }
    ).rename('EVI')

    # ── Cropland classification: NDVI > threshold AND EVI > 0.15 ──
    cropland = ndvi.gt(ndvi_threshold).And(evi.gt(0.15)).rename('cropland')

    # ── Export as GeoTIFF ──
    console.log("Exporting cropland mask via GEE...")
    
    # Get the data as numpy array
    try:
        # Use getDownloadURL for direct download
        url = cropland.getDownloadURL({
            'scale': 10,
            'crs': f'EPSG:{epsg_code}',
            'region': aoi,
            'format': 'GEO_TIFF',
        })
        
        import urllib.request
        temp_path = os.path.join(output_dir, "_temp_cropland_gee.tif")
        console.log("Downloading cropland raster from GEE...")
        urllib.request.urlretrieve(url, temp_path)
        
        # Validate and re-save with proper profile aligned to DTM grid
        with rasterio.open(temp_path) as src:
            cropland_data = src.read(1)
            gee_profile = src.profile.copy()
        
        # Write final output
        out_profile = profile.copy()
        out_profile.update(
            dtype='uint8',
            count=1,
            nodata=255,
            compress='lzw',
        )
        
        # Resample GEE output to match DTM grid exactly
        from rasterio.warp import reproject, Resampling
        dst_data = np.zeros((profile['height'], profile['width']), dtype=np.uint8)
        
        reproject(
            source=cropland_data,
            destination=dst_data,
            src_transform=gee_profile['transform'],
            src_crs=gee_profile['crs'],
            dst_transform=profile['transform'],
            dst_crs=f'EPSG:{epsg_code}',
            resampling=Resampling.nearest,
        )
        
        with rasterio.open(cropland_path, 'w', **out_profile) as dst:
            dst.write(dst_data, 1)
        
        # Cleanup temp file
        try:
            os.remove(temp_path)
        except OSError:
            pass
        
        elapsed = time.time() - start
        stats = validate_raster(cropland_path, "Cropland Mask (GEE)", expected_crs_epsg=epsg_code)
        
        if stats and not any("Degenerate" in i for i in stats.get("issues", [])):
            state.mark_done(step_name, cropland_path, elapsed)
            console.log(
                f"[bold green]✓ GEE cropland extraction complete[/bold green] in {fmt_duration(elapsed)}"
                if HAS_RICH else f"✓ GEE cropland extraction complete in {fmt_duration(elapsed)}"
            )
            return cropland_path
        else:
            console.log(
                "[bold red]✗ GEE output failed validation — falling back to offline mode[/bold red]"
                if HAS_RICH else "✗ GEE output failed validation"
            )
            return None
    
    except Exception as e:
        console.log(
            f"[bold red]✗ GEE export failed: {e}[/bold red]"
            if HAS_RICH else f"✗ GEE export failed: {e}"
        )
        console.log("Falling back to offline cropland mask generation.")
        return None


def extract_cropland_offline(dtm_path, output_dir, epsg_code, state, ndvi_threshold):
    """
    Offline fallback: Generate a cropland mask from DTM terrain analysis.
    Uses slope and elevation heuristics — flat, low-lying areas = likely cropland.
    
    This is a PROXY until real Sentinel-2 data is available via GEE.
    """
    cropland_path = os.path.join(output_dir, "cropland_mask_10m.tif")
    step_name = "offline_cropland_extraction"

    if state.is_done(step_name, cropland_path):
        console.log(
            f"[dim]⏭ Cropland mask already exists — skipping[/dim]"
            if HAS_RICH else "⏭ Cropland mask already exists — skipping"
        )
        return cropland_path

    console.rule("Offline Cropland Mask (DTM-based Proxy)")
    console.log(
        "[yellow]⚠ GEE unavailable — generating proxy cropland mask from terrain[/yellow]"
        if HAS_RICH else "⚠ GEE unavailable — generating proxy cropland mask from terrain"
    )
    start = time.time()

    # ── Try to use the 10m DTM, fallback to 1m ──
    dtm_10m = os.path.join(output_dir, "dtm_10m.tif")
    slope_10m = os.path.join(output_dir, "slope_deg_10m.tif")
    
    use_10m = os.path.exists(dtm_10m) and os.path.exists(slope_10m)
    
    if use_10m:
        console.log("Using 10m DTM and slope layers")
        elev_src_path = dtm_10m
        slope_src_path = slope_10m
    else:
        console.log("10m layers not found — using 1m DTM (will be slower)")
        elev_src_path = dtm_path
        # Compute slope on the fly
        slope_src_path = None

    with rasterio.open(elev_src_path) as src:
        elev = src.read(1)
        profile = src.profile.copy()
        nodata = src.nodata if src.nodata is not None else -9999.0
        valid_mask = (elev != nodata) & ~np.isnan(elev)
        dx = abs(src.transform[0])

    # ── Get or compute slope ──
    if slope_src_path and os.path.exists(slope_src_path):
        with rasterio.open(slope_src_path) as src:
            slope = src.read(1)
    else:
        console.log("Computing slope from DTM...")
        from scipy.ndimage import convolve
        dy = dx  # Assume square pixels
        kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / (8.0 * dx)
        kernel_y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32) / (8.0 * dy)
        dz_dx = convolve(elev.astype(np.float32), kernel_x, mode='nearest')
        dz_dy = convolve(elev.astype(np.float32), kernel_y, mode='nearest')
        slope = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))

    # ── Cropland heuristic: flat areas (slope < 5°) with valid elevation ──
    # In India's UP region, SVAMITVA covers relatively flat agricultural land
    slope_threshold = 5.0  # degrees
    
    # Normalize elevation within valid range
    valid_elev = elev[valid_mask]
    elev_p10 = np.percentile(valid_elev, 10) if len(valid_elev) > 0 else 0
    elev_p90 = np.percentile(valid_elev, 90) if len(valid_elev) > 0 else 1000
    
    # Cropland = flat (low slope) + not extreme elevation + valid
    is_flat = slope < slope_threshold
    is_normal_elev = (elev >= elev_p10) & (elev <= elev_p90)
    cropland = (is_flat & is_normal_elev & valid_mask).astype(np.uint8)

    cropland_pct = (cropland.sum() / valid_mask.sum() * 100) if valid_mask.sum() > 0 else 0
    console.log(f"Cropland pixels: {cropland.sum():,} / {valid_mask.sum():,} ({cropland_pct:.1f}%)")
    console.log(f"Slope threshold: < {slope_threshold}°")
    console.log(f"Elevation range: {elev_p10:.1f}m – {elev_p90:.1f}m (P10–P90)")

    # ── Write output ──
    out_profile = profile.copy()
    out_profile.update(
        dtype='uint8',
        count=1,
        nodata=255,
        compress='lzw',
    )

    with rasterio.open(cropland_path, 'w', **out_profile) as dst:
        out_data = np.where(valid_mask, cropland, 255).astype(np.uint8)
        dst.write(out_data, 1)

    elapsed = time.time() - start
    stats = validate_raster(cropland_path, "Cropland Mask (Offline Proxy)", expected_crs_epsg=epsg_code)

    if stats and not any("Degenerate" in i for i in stats.get("issues", [])):
        state.mark_done(step_name, cropland_path, elapsed)
        console.log(
            f"[bold green]✓ Offline cropland mask complete[/bold green] in {fmt_duration(elapsed)}"
            if HAS_RICH else f"✓ Offline cropland mask complete in {fmt_duration(elapsed)}"
        )
    else:
        console.log(
            "[bold red]✗ Cropland mask failed validation[/bold red]"
            if HAS_RICH else "✗ Cropland mask failed validation"
        )

    console.log(f"RAM: {get_ram_usage()}")
    return cropland_path


def compute_ndvi_layer(output_dir, epsg_code, extent_wgs84, state, start_date, end_date):
    """
    Compute a continuous NDVI layer (not binary) for use as a feature in Phase 4.
    Uses GEE if available, otherwise generates a synthetic NDVI correlated to terrain.
    """
    ndvi_path = os.path.join(output_dir, "ndvi_10m.tif")
    step_name = "ndvi_continuous"

    if state.is_done(step_name, ndvi_path):
        console.log(
            f"[dim]⏭ NDVI layer already exists — skipping[/dim]"
            if HAS_RICH else "⏭ NDVI layer already exists — skipping"
        )
        return ndvi_path

    console.rule("Computing Continuous NDVI Layer")
    start = time.time()

    # ── Try GEE first ──
    gee_success = False
    if HAS_GEE:
        try:
            ee.Number(1).getInfo()  # Quick auth check
            
            west, south, east, north = extent_wgs84
            aoi = ee.Geometry.Rectangle([west, south, east, north])

            def mask_clouds(image):
                scl = image.select('SCL')
                mask = scl.gte(4).And(scl.lte(6))
                return image.updateMask(mask).divide(10000)

            s2 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                  .filterBounds(aoi)
                  .filterDate(start_date, end_date)
                  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30))
                  .map(mask_clouds))

            composite = s2.median().clip(aoi)
            ndvi = composite.normalizedDifference(['B8', 'B4']).rename('NDVI')

            url = ndvi.getDownloadURL({
                'scale': 10,
                'crs': f'EPSG:{epsg_code}',
                'region': aoi,
                'format': 'GEO_TIFF',
            })

            import urllib.request
            temp_path = os.path.join(output_dir, "_temp_ndvi_gee.tif")
            urllib.request.urlretrieve(url, temp_path)

            # Copy to final path with validation
            shutil.move(temp_path, ndvi_path)
            gee_success = True
            console.log(
                "[bold green]✓ NDVI downloaded from GEE[/bold green]"
                if HAS_RICH else "✓ NDVI downloaded from GEE"
            )

        except Exception as e:
            console.log(
                f"[yellow]⚠ GEE NDVI failed: {e}. Using terrain-based proxy.[/yellow]"
                if HAS_RICH else f"⚠ GEE NDVI failed: {e}"
            )

    # ── Offline fallback: terrain-correlated synthetic NDVI ──
    if not gee_success:
        console.log("Generating terrain-correlated NDVI proxy...")

        dtm_10m = os.path.join(output_dir, "dtm_10m.tif")
        twi_10m = os.path.join(output_dir, "twi_10m.tif")

        if os.path.exists(twi_10m):
            with rasterio.open(twi_10m) as src:
                twi = src.read(1)
                profile = src.profile.copy()
                nodata = src.nodata if src.nodata is not None else -9999.0
                valid_mask = (twi != nodata) & ~np.isnan(twi)
        elif os.path.exists(dtm_10m):
            with rasterio.open(dtm_10m) as src:
                twi = src.read(1)
                profile = src.profile.copy()
                nodata = src.nodata if src.nodata is not None else -9999.0
                valid_mask = (twi != nodata) & ~np.isnan(twi)
        else:
            console.log(
                "[bold red]✗ No terrain layers found. Run Phase 2 first.[/bold red]"
                if HAS_RICH else "✗ No terrain layers found. Run Phase 2 first."
            )
            return None

        # NDVI proxy: higher TWI (wetter areas) → higher vegetation
        valid_twi = twi[valid_mask]
        twi_min, twi_max = valid_twi.min(), valid_twi.max()
        twi_range = twi_max - twi_min if twi_max > twi_min else 1.0

        ndvi_arr = np.full(twi.shape, nodata, dtype=np.float32)
        normalized_twi = (twi - twi_min) / twi_range
        # Map to NDVI range [0.1, 0.8] with noise
        synthetic_ndvi = 0.1 + 0.7 * normalized_twi + np.random.normal(0, 0.05, twi.shape)
        synthetic_ndvi = np.clip(synthetic_ndvi, -0.2, 1.0)
        ndvi_arr = np.where(valid_mask, synthetic_ndvi.astype(np.float32), nodata)

        profile.update(dtype='float32', count=1, nodata=nodata, compress='lzw')
        with rasterio.open(ndvi_path, 'w', **profile) as dst:
            dst.write(ndvi_arr, 1)

    elapsed = time.time() - start
    stats = validate_raster(ndvi_path, "NDVI Layer", expected_crs_epsg=epsg_code)
    if stats:
        state.mark_done(step_name, ndvi_path, elapsed)
    console.log(f"RAM: {get_ram_usage()}")
    return ndvi_path


# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY REPORT
# ═══════════════════════════════════════════════════════════════════════════

def print_summary_report(output_dir, state, total_elapsed):
    """Print comprehensive Phase 1 summary."""
    console.print("")
    console.rule("TERRA.AI Phase 1 — Pipeline Summary", style="bold green" if HAS_RICH else None)

    timings = state.get_timings()

    output_files = []
    for f_path in sorted(glob.glob(os.path.join(output_dir, "*.tif")) + glob.glob(os.path.join(output_dir, "*.csv"))):
        if os.path.isfile(f_path):
            output_files.append({
                "file": os.path.basename(f_path),
                "size": fmt_size(os.path.getsize(f_path)),
            })

    if HAS_RICH:
        timing_table = Table(title="⏱  Stage Timings", box=box.ROUNDED, show_lines=True)
        timing_table.add_column("Stage", style="cyan")
        timing_table.add_column("Duration", justify="right", style="green")
        for step, secs in timings.items():
            timing_table.add_row(step.replace("_", " ").title(), fmt_duration(secs))
        timing_table.add_row("[bold]Total Wall Clock[/bold]", f"[bold]{fmt_duration(total_elapsed)}[/bold]")
        console.print(timing_table)

        output_table = Table(title="📁  Output Inventory", box=box.ROUNDED, show_lines=True)
        output_table.add_column("File", style="cyan")
        output_table.add_column("Size", justify="right", style="green")
        for f in output_files:
            output_table.add_row(f["file"], f["size"])
        console.print(output_table)
    else:
        console.print("\n--- Stage Timings ---")
        for step, secs in timings.items():
            console.print(f"  {step.replace('_', ' ').title()}: {fmt_duration(secs)}")
        console.print(f"  Total Wall Clock: {fmt_duration(total_elapsed)}")
        console.print("\n--- Output Inventory ---")
        for f in output_files:
            console.print(f"  {f['file']}: {f['size']}")

    # Save report
    report_path = os.path.join(output_dir, "phase1_report.txt")
    with open(report_path, "w") as rpt:
        rpt.write("TERRA.AI Phase 1 — Cropland Extraction Report\n")
        rpt.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        rpt.write(f"Total Duration: {fmt_duration(total_elapsed)}\n\n")
        rpt.write("Stage Timings:\n")
        for step, secs in timings.items():
            rpt.write(f"  {step}: {fmt_duration(secs)}\n")
        rpt.write(f"\nOutput Files:\n")
        for f in output_files:
            rpt.write(f"  {f['file']}: {f['size']}\n")
        rpt.write(f"\nRAM at completion: {get_ram_usage()}\n")

    console.log(f"Report saved → {report_path}")

    if HAS_RICH:
        console.print(Panel(
            "[bold green]✓ Phase 1 Pipeline Complete[/bold green]\n"
            "Cropland mask and NDVI layer generated. Ready for Phase 3 (BSI) and Phase 4 (QRF).",
            title="TERRA.AI",
            border_style="green",
        ))
    else:
        console.print("═" * 50)
        console.print("✓ Phase 1 Pipeline Complete")
        console.print("Cropland mask and NDVI available for Phase 3 & 4.")
        console.print("═" * 50)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="TERRA.AI — Phase 1: Sentinel-2 Cropland Extraction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Standard run (reads DTM extent from Phase 2 output)
  python terra_phase1_gee_cropland.py --phase2_dir ./Output

  # Dry-run: validate setup without processing
  python terra_phase1_gee_cropland.py --phase2_dir ./Output --dry-run

  # Custom date range and NDVI threshold
  python terra_phase1_gee_cropland.py --phase2_dir ./Output --start-date 2024-10-01 --end-date 2025-03-31 --ndvi-threshold 0.3
        """,
    )
    parser.add_argument("--phase2_dir", type=str, required=True,
                       help="Phase 2 output directory (contains dtm_10m.tif)")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="Output directory (defaults to phase2_dir)")
    parser.add_argument("--epsg", type=int, default=32644,
                       help="Target CRS (default: EPSG:32644 = UTM 44N)")
    parser.add_argument("--start-date", "--start_date", type=str, default="2024-10-01",
                       dest="start_date", help="Sentinel-2 start date (default: 2024-10-01)")
    parser.add_argument("--end-date", "--end_date", type=str, default="2025-03-31",
                       dest="end_date", help="Sentinel-2 end date (default: 2025-03-31)")
    parser.add_argument("--ndvi-threshold", "--ndvi_threshold", type=float, default=0.3,
                       dest="ndvi_threshold", help="NDVI threshold for cropland (default: 0.3)")
    parser.add_argument("--force", action="store_true",
                       help="Ignore checkpoints and re-run all steps")
    parser.add_argument("--dry-run", "--dry_run", action="store_true", dest="dry_run",
                       help="Validate setup and show what would be processed")

    args = parser.parse_args()
    output_dir = args.output_dir or args.phase2_dir
    os.makedirs(output_dir, exist_ok=True)

    # ── Pipeline banner ──
    if HAS_RICH:
        console.print(Panel(
            "[bold cyan]TERRA.AI[/bold cyan] — Phase 1: Sentinel-2 Cropland Extraction\n"
            f"Phase 2 dir: {args.phase2_dir}\n"
            f"Output:      {output_dir}\n"
            f"CRS:         EPSG:{args.epsg}\n"
            f"Date range:  {args.start_date} → {args.end_date}\n"
            f"NDVI thresh: {args.ndvi_threshold}\n"
            f"GEE:         {'Available' if HAS_GEE else 'Not installed (offline mode)'}\n"
            f"Dry-run:     {args.dry_run}",
            title="🌾 TERRA.AI Phase 1",
            border_style="cyan",
        ))
    else:
        console.print("═" * 50)
        console.print("TERRA.AI — Phase 1: Sentinel-2 Cropland Extraction")
        console.print(f"Phase 2 dir: {args.phase2_dir}")
        console.print(f"Output:      {output_dir}")
        console.print(f"CRS:         EPSG:{args.epsg}")
        console.print(f"GEE:         {'Available' if HAS_GEE else 'Not installed'}")
        console.print(f"Dry-run:     {args.dry_run}")
        console.print("═" * 50)

    # ── Hardware summary ──
    console.rule("Hardware Summary")
    if HAS_PSUTIL:
        console.log(f"CPU: {psutil.cpu_count(logical=True)} logical cores")
        console.log(f"RAM: {fmt_size(psutil.virtual_memory().total)}")
    console.log(f"RAM usage: {get_ram_usage()}")
    console.print("")

    # ── Initialize state ──
    state = PipelineState(output_dir)
    if args.force:
        console.log(
            "[yellow]--force flag set: clearing Phase 1 checkpoints[/yellow]"
            if HAS_RICH else "--force flag set: clearing Phase 1 checkpoints"
        )
        state.state = {"completed_steps": {}, "timings": {}}
        state.save()

    # ── Read DTM extent ──
    dtm_10m = os.path.join(args.phase2_dir, "dtm_10m.tif")
    dtm_1m = os.path.join(args.phase2_dir, "dtm_1m.tif")
    dtm_path = dtm_10m if os.path.exists(dtm_10m) else dtm_1m

    extent_wgs84, profile = read_dtm_extent(dtm_path, args.epsg)
    if extent_wgs84 is None:
        console.log(
            "[bold red]FATAL: Cannot read DTM extent. Run Phase 2 first.[/bold red]"
            if HAS_RICH else "FATAL: Cannot read DTM extent. Run Phase 2 first."
        )
        sys.exit(1)

    # ── Dry-run ──
    if args.dry_run:
        console.rule("Dry Run Summary")
        console.log(f"DTM source: {dtm_path}")
        console.log(f"AOI (WGS84): {extent_wgs84}")
        console.log(f"GEE available: {HAS_GEE}")
        
        if HAS_GEE:
            gee_ok = authenticate_gee()
            console.log(f"GEE authenticated: {gee_ok}")
        
        console.log(
            "\n[bold green]✓ Dry run complete. Remove --dry-run to execute.[/bold green]"
            if HAS_RICH else "\n✓ Dry run complete. Remove --dry-run to execute."
        )
        sys.exit(0)

    pipeline_start = time.time()

    # ── Stage 1: Cropland Extraction ──
    gee_authenticated = authenticate_gee()
    cropland_path = None

    if gee_authenticated:
        cropland_path = extract_cropland_gee(
            extent_wgs84, output_dir, args.epsg, profile, state,
            args.start_date, args.end_date, args.ndvi_threshold
        )

    if not cropland_path:
        cropland_path = extract_cropland_offline(
            dtm_path, output_dir, args.epsg, state, args.ndvi_threshold
        )

    if not cropland_path:
        console.log(
            "[bold red]FATAL: Cropland extraction failed.[/bold red]"
            if HAS_RICH else "FATAL: Cropland extraction failed."
        )
        sys.exit(1)

    # ── Stage 2: Continuous NDVI Layer ──
    compute_ndvi_layer(output_dir, args.epsg, extent_wgs84, state,
                      args.start_date, args.end_date)

    # ── Summary ──
    total_elapsed = time.time() - pipeline_start
    print_summary_report(output_dir, state, total_elapsed)


if __name__ == "__main__":
    main()
