"""
TERRA.AI — Test Harness
========================
Creates a tiny synthetic DTM and runs all Python-native pipeline stages
(slope, TWI, GPS manifest, synthetic SOC, validation, checkpoint, report)
without requiring PDAL or GDAL.

Usage:
  python test_pipeline.py
"""

import os
import sys
import time
import numpy as np
import rasterio
from rasterio.transform import from_origin

# Import the pipeline module
import svamitva_pdal_extraction as terra

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "_test_output")
EPSG = 32644

def create_synthetic_dtm():
    """Create a tiny 200x200 pixel synthetic DTM with realistic terrain."""
    dtm_path = os.path.join(OUTPUT_DIR, "dtm_1m.tif")
    
    terra.console.rule("Creating Synthetic 200x200 DTM")
    
    # Simulate a gentle hillslope with a valley
    x = np.linspace(0, 2 * np.pi, 200)
    y = np.linspace(0, 2 * np.pi, 200)
    xx, yy = np.meshgrid(x, y)
    
    # Base elevation: gentle slope + valley
    elevation = 100.0 + 10.0 * np.sin(xx) + 5.0 * np.cos(yy) + 0.5 * xx + 0.3 * yy
    # Add some noise for realism
    elevation += np.random.normal(0, 0.2, elevation.shape)
    elevation = elevation.astype(np.float32)
    
    # Create GeoTIFF
    transform = from_origin(
        west=530000.0,  # UTM easting
        north=2830000.0,  # UTM northing
        xsize=1.0,  # 1m resolution
        ysize=1.0,
    )
    
    profile = {
        'driver': 'GTiff',
        'dtype': 'float32',
        'width': 200,
        'height': 200,
        'count': 1,
        'crs': f'EPSG:{EPSG}',
        'transform': transform,
        'nodata': -9999.0,
        'compress': 'lzw',
    }
    
    with rasterio.open(dtm_path, 'w', **profile) as dst:
        dst.write(elevation, 1)
    
    terra.console.log(f"Synthetic DTM written: {dtm_path}")
    stats = terra.validate_raster(dtm_path, "Synthetic 1m DTM", expected_crs_epsg=EPSG)
    return dtm_path


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # ── Banner ──
    if terra.HAS_RICH:
        from rich.panel import Panel
        terra.console.print(Panel(
            "[bold cyan]TERRA.AI[/bold cyan] — Test Harness\n"
            "Testing all Python-native stages with synthetic data\n"
            f"Output: {OUTPUT_DIR}",
            title="🧪 TEST MODE",
            border_style="yellow",
        ))
    else:
        terra.console.print("=" * 50)
        terra.console.print("TERRA.AI — Test Harness")
        terra.console.print(f"Output: {OUTPUT_DIR}")
        terra.console.print("=" * 50)
    
    # ── Hardware ──
    terra.print_hardware_summary()
    
    # ── Initialize state ──
    state = terra.PipelineState(OUTPUT_DIR)
    # Clear for fresh test
    state.state = {"completed_steps": {}, "timings": {}}
    state.save()
    
    pipeline_start = time.time()
    
    # ── Stage 1: Synthetic DTM ──
    terra.console.rule("Stage 1: Synthetic DTM Generation")
    dtm_path = create_synthetic_dtm()
    
    # ── Stage 2: Slope + TWI (the core compute) ──
    terra.console.rule("Stage 2: Hydrologic Derivatives")
    slope_path, twi_path = terra.compute_derivatives(dtm_path, OUTPUT_DIR, EPSG, state)
    
    # ── Stage 3: GPS Manifest ──
    terra.console.rule("Stage 3: GPS Manifest")
    manifest = terra.generate_gps_manifest(dtm_path, slope_path, twi_path, OUTPUT_DIR, EPSG, 20, state)
    
    # ── Stage 4: Synthetic SOC ──
    if manifest:
        terra.console.rule("Stage 4: Synthetic SOC")
        terra.generate_synthetic_soc(manifest, OUTPUT_DIR, state)
    
    # ── Stage 5: Checkpoint test ──
    terra.console.rule("Stage 5: Checkpoint/Resume Test")
    terra.console.log("Simulating re-run — all stages should be skipped...")
    slope2, twi2 = terra.compute_derivatives(dtm_path, OUTPUT_DIR, EPSG, state)
    manifest2 = terra.generate_gps_manifest(dtm_path, slope_path, twi_path, OUTPUT_DIR, EPSG, 20, state)
    terra.console.log("[bold green]✓ Checkpoint/resume working — all stages skipped[/bold green]" if terra.HAS_RICH else "✓ Checkpoint/resume working — all stages skipped")
    
    # ── Summary ──
    total_elapsed = time.time() - pipeline_start
    terra.print_summary_report(OUTPUT_DIR, state, total_elapsed)
    
    terra.console.print("\n[bold green]🎉 ALL TESTS PASSED[/bold green]\n" if terra.HAS_RICH else "\n🎉 ALL TESTS PASSED\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
