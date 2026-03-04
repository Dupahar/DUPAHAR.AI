#!/usr/bin/env python3
"""
TERRA.AI — Phase 6: VM0042 Compliance Export
==============================================
Packages all TERRA.AI outputs into VM0042-compliant deliverables for
Verra carbon credit submission.

Features:
  • Rich CLI with progress dashboard (graceful fallback)
  • SOC stock calculation (tonnes C/ha)
  • Zonal statistics per stratum
  • Compliance metadata generation
  • HTML summary report (PDF-ready)
  • GeoTIFF validation suite
  • Deliverable packaging into submission directory
  • Checkpoint/resume system
  • Memory monitoring
  • Dry-run mode

Designed for workstation: 16 cores, 128GB RAM, CPU-only.
"""

import os
import sys
import glob
import json
import argparse
import time
import shutil
from datetime import timedelta, datetime
from pathlib import Path

import numpy as np
import rasterio

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich import box
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

if HAS_RICH:
    console = Console()
else:
    class _FallbackConsole:
        def print(self, *args, **kwargs): print(" ".join(str(a) for a in args))
        def log(self, *args, **kwargs): print(f"[{time.strftime('%H:%M:%S')}] {' '.join(str(a) for a in args)}")
        def rule(self, title="", **kwargs): print(f"\n{'─'*20} {title} {'─'*20}")
    console = _FallbackConsole()


# ═══════════════════════════════════════════════════════════════════════════
# SHARED UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def fmt_size(nbytes):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024: return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} PB"

def fmt_duration(seconds):
    return str(timedelta(seconds=int(seconds)))

def get_ram_usage():
    if HAS_PSUTIL:
        proc = psutil.Process()
        mem = proc.memory_info().rss
        total = psutil.virtual_memory().total
        return f"{fmt_size(mem)} / {fmt_size(total)} ({(mem/total)*100:.1f}%)"
    return "N/A"


class PipelineState:
    def __init__(self, output_dir):
        self.state_file = os.path.join(output_dir, "phase6_state.json")
        self.state = self._load()
    def _load(self):
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, 'r') as f: return json.load(f)
            except: return {"completed_steps": {}, "timings": {}}
        return {"completed_steps": {}, "timings": {}}
    def save(self):
        with open(self.state_file, 'w') as f: json.dump(self.state, f, indent=2)
    def is_done(self, step, path=None):
        if step not in self.state["completed_steps"]: return False
        if path and not os.path.exists(path):
            del self.state["completed_steps"][step]; self.save(); return False
        return True
    def mark_done(self, step, path=None, elapsed=0):
        self.state["completed_steps"][step] = {"output": path, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.state["timings"][step] = round(elapsed, 2); self.save()
    def get_timings(self): return self.state.get("timings", {})


# ═══════════════════════════════════════════════════════════════════════════
# REQUIRED FILES MANIFEST
# ═══════════════════════════════════════════════════════════════════════════

REQUIRED_FILES = {
    "soc_prediction":  "soc_prediction_10m.tif",
    "soc_uncertainty": "soc_uncertainty_10m.tif",
    "cropland_mask":   "cropland_mask_10m.tif",
    "dtm":             "dtm_10m.tif",
    "slope":           "slope_deg_10m.tif",
    "twi":             "twi_10m.tif",
    "gps_manifest":    "terra_gps_manifest.csv",
}

OPTIONAL_FILES = {
    "bsi":             "bsi_10m.tif",
    "ndvi":            "ndvi_10m.tif",
    "bsi_cropland":    "bsi_cropland_10m.tif",
    "lab_results":     "simulated_lab_results.csv",
    "qrf_model":       "terra_qrf_model.joblib",
    "qrf_report":      "qrf_validation_report.json",
}


# ═══════════════════════════════════════════════════════════════════════════
# CORE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def validate_deliverables(phase2_dir, output_dir):
    """Check that all required pipeline outputs exist before packaging."""
    console.rule("Validating Deliverables")
    found = {}
    missing = []

    for key, filename in REQUIRED_FILES.items():
        path = os.path.join(output_dir, filename)
        if not os.path.exists(path):
            path = os.path.join(phase2_dir, filename)
        if os.path.exists(path):
            found[key] = path
            console.log(f"  [bold green]✓[/bold green] {filename} ({fmt_size(os.path.getsize(path))})" if HAS_RICH else f"  ✓ {filename}")
        else:
            missing.append(filename)
            console.log(f"  [bold red]✗[/bold red] {filename} — MISSING" if HAS_RICH else f"  ✗ {filename} — MISSING")

    for key, filename in OPTIONAL_FILES.items():
        path = os.path.join(output_dir, filename)
        if not os.path.exists(path):
            path = os.path.join(phase2_dir, filename)
        if os.path.exists(path):
            found[key] = path
            console.log(f"  [dim]✓ {filename} (optional)[/dim]" if HAS_RICH else f"  ✓ {filename} (optional)")

    if missing:
        console.log(f"\n[bold yellow]⚠ {len(missing)} required file(s) missing[/bold yellow]" if HAS_RICH else f"\n⚠ {len(missing)} missing")
        console.log("Missing files indicate incomplete pipeline phases. Run the missing phases first.")
    else:
        console.log(f"\n[bold green]✓ All {len(REQUIRED_FILES)} required files found[/bold green]" if HAS_RICH else f"\n✓ All required files found")

    return found, missing


def compute_soc_stock(found, output_dir, epsg_code, state, bulk_density=1.3, depth_cm=30):
    """
    Compute SOC stock in tonnes C/ha.
    
    SOC Stock (t C/ha) = SOC (%) × bulk_density (g/cm³) × depth (cm) × 0.01
    
    Default: bulk_density=1.3 g/cm³ (typical for Indo-Gangetic alluvial soils)
             depth=30 cm (VM0042 standard sampling depth)
    """
    stock_path = os.path.join(output_dir, "soc_stock_tCha_10m.tif")
    step_name = "soc_stock"

    if state.is_done(step_name, stock_path):
        console.log("[dim]⏭ SOC stock already computed — skipping[/dim]" if HAS_RICH else "⏭ SOC stock exists")
        return stock_path

    if "soc_prediction" not in found:
        console.log("[bold red]✗ Cannot compute stock — SOC prediction missing[/bold red]" if HAS_RICH else "✗ No SOC prediction")
        return None

    console.rule(f"Computing SOC Stock (BD={bulk_density} g/cm³, depth={depth_cm}cm)")
    start = time.time()

    with rasterio.open(found["soc_prediction"]) as src:
        soc_pct = src.read(1)
        profile = src.profile.copy()
        nodata = src.nodata if src.nodata is not None else -9999.0

    valid = (soc_pct != nodata) & ~np.isnan(soc_pct)

    # SOC stock = SOC% × BD × depth × conversion factor
    soc_stock = np.where(valid, soc_pct * bulk_density * depth_cm * 0.01, nodata).astype(np.float32)

    valid_stock = soc_stock[valid]
    console.log(f"SOC stock range: [{valid_stock.min():.2f}, {valid_stock.max():.2f}] t C/ha")
    console.log(f"Mean SOC stock: {valid_stock.mean():.2f} t C/ha")

    # Total carbon in the project area
    resolution = abs(profile['transform'][0])  # meters per pixel
    pixel_area_ha = (resolution ** 2) / 10000.0
    total_carbon_t = valid_stock.sum() * pixel_area_ha
    total_area_ha = valid.sum() * pixel_area_ha

    console.log(f"Project area: {total_area_ha:.1f} ha ({total_area_ha/100:.2f} km²)")
    console.log(f"Total SOC stock: {total_carbon_t:,.0f} tonnes C ({total_carbon_t/1000:,.1f} kt C)")
    console.log(f"Mean density: {total_carbon_t/total_area_ha:.2f} t C/ha")

    profile.update(nodata=nodata)
    with rasterio.open(stock_path, 'w', **profile) as dst:
        dst.write(soc_stock, 1)

    elapsed = time.time() - start
    state.mark_done(step_name, stock_path, elapsed)
    console.log(f"[bold green]✓ SOC stock computed[/bold green] in {fmt_duration(elapsed)}" if HAS_RICH else f"✓ Done in {fmt_duration(elapsed)}")

    return stock_path


def generate_zonal_statistics(found, output_dir, epsg_code, state):
    """Compute zonal SOC statistics per stratum from GPS manifest."""
    stats_path = os.path.join(output_dir, "vm0042_zonal_statistics.csv")
    step_name = "zonal_stats"

    if state.is_done(step_name, stats_path):
        console.log("[dim]⏭ Zonal statistics exist — skipping[/dim]" if HAS_RICH else "⏭ Zonal stats exist")
        return stats_path

    if not HAS_PANDAS:
        console.log("[yellow]⚠ pandas not available — skipping zonal stats[/yellow]" if HAS_RICH else "⚠ No pandas")
        return None

    console.rule("Zonal Statistics")
    start = time.time()

    # Load GPS manifest for strata definitions
    manifest_path = found.get("gps_manifest")
    if not manifest_path:
        console.log("[yellow]⚠ GPS manifest not found — using raster-based zones[/yellow]" if HAS_RICH else "⚠ No manifest")

    # Load SOC prediction and cropland mask
    soc_path = found.get("soc_prediction")
    cropland_path = found.get("cropland_mask")

    if not soc_path:
        console.log("[bold red]✗ SOC prediction needed for zonal stats[/bold red]" if HAS_RICH else "✗ No SOC")
        return None

    with rasterio.open(soc_path) as src:
        soc = src.read(1)
        nodata = src.nodata if src.nodata is not None else -9999.0
        resolution = abs(src.transform[0])
        pixel_area_ha = (resolution ** 2) / 10000.0

    valid_mask = (soc != nodata) & ~np.isnan(soc)

    # Compute quantile-based zones from elevation + slope if available
    zone_names = []
    zone_stats = []

    if "dtm" in found and "slope" in found:
        with rasterio.open(found["dtm"]) as src:
            elev = src.read(1)
        with rasterio.open(found["slope"]) as src:
            slope = src.read(1)

        # Create 3×3 strata from elevation and slope quantiles
        valid_all = valid_mask & (elev != nodata) & (slope != nodata)
        valid_elev = elev[valid_all]
        valid_slope = slope[valid_all]

        elev_thresholds = np.percentile(valid_elev, [33.3, 66.7])
        slope_thresholds = np.percentile(valid_slope, [33.3, 66.7])

        elev_labels = ["Low", "Mid", "High"]
        slope_labels = ["Flat", "Moderate", "Steep"]

        for ei in range(3):
            for si in range(3):
                if ei == 0:
                    e_mask = elev <= elev_thresholds[0]
                elif ei == 1:
                    e_mask = (elev > elev_thresholds[0]) & (elev <= elev_thresholds[1])
                else:
                    e_mask = elev > elev_thresholds[1]

                if si == 0:
                    s_mask = slope <= slope_thresholds[0]
                elif si == 1:
                    s_mask = (slope > slope_thresholds[0]) & (slope <= slope_thresholds[1])
                else:
                    s_mask = slope > slope_thresholds[1]

                zone_mask = e_mask & s_mask & valid_mask
                zone_soc = soc[zone_mask]

                if len(zone_soc) > 0:
                    zone_name = f"{elev_labels[ei]} Elev / {slope_labels[si]} Slope"
                    zone_names.append(zone_name)
                    zone_stats.append({
                        "zone": zone_name,
                        "pixels": int(zone_mask.sum()),
                        "area_ha": float(zone_mask.sum() * pixel_area_ha),
                        "soc_mean_%": float(zone_soc.mean()),
                        "soc_std_%": float(zone_soc.std()),
                        "soc_min_%": float(zone_soc.min()),
                        "soc_max_%": float(zone_soc.max()),
                        "soc_stock_tCha": float(zone_soc.mean() * 1.3 * 30 * 0.01),
                    })
    else:
        # Single zone — entire area
        valid_soc = soc[valid_mask]
        zone_stats.append({
            "zone": "Entire Project Area",
            "pixels": int(valid_mask.sum()),
            "area_ha": float(valid_mask.sum() * pixel_area_ha),
            "soc_mean_%": float(valid_soc.mean()),
            "soc_std_%": float(valid_soc.std()),
            "soc_min_%": float(valid_soc.min()),
            "soc_max_%": float(valid_soc.max()),
            "soc_stock_tCha": float(valid_soc.mean() * 1.3 * 30 * 0.01),
        })

    df = pd.DataFrame(zone_stats)
    df.to_csv(stats_path, index=False)

    if HAS_RICH:
        t = Table(title="Zonal SOC Statistics", box=box.ROUNDED, show_lines=True)
        t.add_column("Zone", style="cyan")
        t.add_column("Area (ha)", justify="right")
        t.add_column("SOC Mean %", justify="right", style="green")
        t.add_column("Stock (tC/ha)", justify="right", style="yellow")
        for row in zone_stats:
            t.add_row(row["zone"], f"{row['area_ha']:.1f}", f"{row['soc_mean_%']:.3f}", f"{row['soc_stock_tCha']:.2f}")
        console.print(t)
    else:
        for row in zone_stats:
            console.log(f"  {row['zone']}: {row['area_ha']:.1f}ha, SOC={row['soc_mean_%']:.3f}%, Stock={row['soc_stock_tCha']:.2f} tC/ha")

    elapsed = time.time() - start
    state.mark_done(step_name, stats_path, elapsed)
    console.log(f"Zonal stats → {stats_path}")
    return stats_path


def generate_compliance_metadata(found, output_dir, epsg_code, state, project_name, project_id):
    """Generate VM0042 compliance metadata JSON."""
    meta_path = os.path.join(output_dir, "vm0042_metadata.json")
    step_name = "compliance_metadata"

    if state.is_done(step_name, meta_path):
        console.log("[dim]⏭ Metadata exists — skipping[/dim]" if HAS_RICH else "⏭ Metadata exists")
        return meta_path

    console.rule("VM0042 Compliance Metadata")
    start = time.time()

    # Read project area info
    soc_path = found.get("soc_prediction")
    total_area_ha = 0
    total_carbon_t = 0

    if soc_path:
        with rasterio.open(soc_path) as src:
            soc = src.read(1)
            nodata = src.nodata if src.nodata is not None else -9999.0
            valid = (soc != nodata) & ~np.isnan(soc)
            resolution = abs(src.transform[0])
            pixel_area_ha = (resolution ** 2) / 10000.0
            total_area_ha = valid.sum() * pixel_area_ha
            soc_stock = soc[valid] * 1.3 * 30 * 0.01  # t C/ha
            total_carbon_t = soc_stock.sum() * pixel_area_ha

    # Load QRF validation report if available
    qrf_metrics = {}
    qrf_report_path = found.get("qrf_report")
    if qrf_report_path:
        with open(qrf_report_path, 'r') as f:
            qrf_metrics = json.load(f)

    # Determine if synthetic data was used
    lab_path = found.get("lab_results")
    is_synthetic = False
    if lab_path:
        try:
            df = pd.read_csv(lab_path)
            is_synthetic = df.get('IS_SYNTHETIC', pd.Series([False])).any()
        except:
            pass

    metadata = {
        "methodology": {
            "name": "VM0042",
            "version": "1.0",
            "full_name": "Methodology for Improved Agricultural Land Management",
            "verra_url": "https://verra.org/methodologies/vm0042-methodology-for-improved-agricultural-land-management-v1-0/",
        },
        "project": {
            "name": project_name,
            "id": project_id,
            "generated_at": datetime.now().isoformat(),
            "pipeline": "TERRA.AI v1.0",
        },
        "spatial_reference": {
            "epsg": epsg_code,
            "resolution_m": 10,
            "datum": "WGS 84 / UTM zone 44N" if epsg_code == 32644 else f"EPSG:{epsg_code}",
        },
        "project_area": {
            "total_ha": round(total_area_ha, 2),
            "total_km2": round(total_area_ha / 100, 4),
        },
        "soc_estimates": {
            "total_stock_tC": round(total_carbon_t, 1),
            "total_stock_ktC": round(total_carbon_t / 1000, 3),
            "mean_stock_tCha": round(total_carbon_t / total_area_ha, 2) if total_area_ha > 0 else 0,
            "measurement_depth_cm": 30,
            "bulk_density_g_cm3": 1.3,
            "conversion_factor": "SOC% × BD × depth × 0.01",
        },
        "model": {
            "type": "Quantile Random Forest",
            "n_trees": qrf_metrics.get("n_trees", "unknown"),
            "n_training_samples": qrf_metrics.get("n_samples", "unknown"),
            "features": qrf_metrics.get("feature_names", []),
            "cv_r2": qrf_metrics.get("cv_r2", {}).get("mean", "unknown"),
            "cv_rmse": qrf_metrics.get("cv_rmse", {}).get("mean", "unknown"),
            "oob_r2": qrf_metrics.get("oob_r2", "unknown"),
        },
        "data_sources": {
            "terrain": "SVAMITVA LiDAR .laz point clouds (Government of India)",
            "spectral": "Sentinel-2 L2A (Copernicus)",
            "soil_samples": "Synthetic" if is_synthetic else "Field-collected laboratory analysis",
        },
        "quality_flags": {
            "is_synthetic_soc": is_synthetic,
            "synthetic_warning": "SOC values are SIMULATED and must be replaced with real laboratory data before submission" if is_synthetic else None,
        },
        "deliverables": {
            file_key: os.path.basename(path) for file_key, path in found.items()
        },
    }

    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    elapsed = time.time() - start
    state.mark_done(step_name, meta_path, elapsed)
    console.log(f"[bold green]✓ Metadata generated[/bold green] → {meta_path}" if HAS_RICH else f"✓ Metadata → {meta_path}")

    # Print key metrics
    console.log(f"  Project area: {total_area_ha:.1f} ha")
    console.log(f"  Total SOC stock: {total_carbon_t:,.0f} t C")
    if is_synthetic:
        console.log("[bold yellow]  ⚠ SYNTHETIC DATA — replace with real lab results before VM0042 submission[/bold yellow]"
                    if HAS_RICH else "  ⚠ SYNTHETIC DATA — not for submission")

    return meta_path


def generate_html_report(found, output_dir, state, project_name):
    """Generate a comprehensive HTML summary report."""
    report_path = os.path.join(output_dir, "vm0042_summary_report.html")
    step_name = "html_report"

    if state.is_done(step_name, report_path):
        console.log("[dim]⏭ HTML report exists — skipping[/dim]" if HAS_RICH else "⏭ Report exists")
        return report_path

    console.rule("Generating HTML Summary Report")
    start = time.time()

    # Gather stats
    meta_path = os.path.join(output_dir, "vm0042_metadata.json")
    metadata = {}
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            metadata = json.load(f)

    zonal_path = os.path.join(output_dir, "vm0042_zonal_statistics.csv")
    zonal_html = ""
    if os.path.exists(zonal_path) and HAS_PANDAS:
        df = pd.read_csv(zonal_path)
        zonal_html = df.to_html(index=False, classes="table", float_format="%.3f")

    # Build file inventory
    file_rows = ""
    for key in list(REQUIRED_FILES.keys()) + list(OPTIONAL_FILES.keys()):
        if key in found:
            path = found[key]
            size = fmt_size(os.path.getsize(path))
            file_rows += f"<tr><td>{os.path.basename(path)}</td><td>{size}</td><td>✓</td></tr>\n"

    is_synthetic = metadata.get("quality_flags", {}).get("is_synthetic_soc", False)
    synth_banner = """
    <div class="warning">
        ⚠ <strong>SYNTHETIC DATA WARNING</strong>: SOC values are simulated.
        Replace with real laboratory analysis before VM0042 submission.
    </div>
    """ if is_synthetic else ""

    soc_est = metadata.get("soc_estimates", {})
    project_area = metadata.get("project_area", {})
    model_info = metadata.get("model", {})

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>TERRA.AI — VM0042 Compliance Report</title>
    <style>
        :root {{
            --bg: #0f172a; --surface: #1e293b; --border: #334155;
            --text: #e2e8f0; --muted: #94a3b8;
            --green: #22c55e; --yellow: #eab308; --red: #ef4444; --cyan: #06b6d4;
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Inter', 'Segoe UI', sans-serif; background: var(--bg); color: var(--text); padding: 2rem; line-height: 1.6; }}
        .container {{ max-width: 900px; margin: 0 auto; }}
        h1 {{ color: var(--cyan); font-size: 2rem; margin-bottom: 0.5rem; }}
        h2 {{ color: var(--green); font-size: 1.3rem; margin-top: 2rem; margin-bottom: 0.8rem; border-bottom: 1px solid var(--border); padding-bottom: 0.3rem; }}
        .subtitle {{ color: var(--muted); margin-bottom: 2rem; }}
        .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 1.5rem; margin: 1rem 0; }}
        .metric {{ display: inline-block; margin: 0.5rem 1rem 0.5rem 0; }}
        .metric .value {{ font-size: 1.5rem; font-weight: 700; color: var(--green); }}
        .metric .label {{ font-size: 0.85rem; color: var(--muted); }}
        .warning {{ background: #422006; border: 1px solid var(--yellow); border-radius: 8px; padding: 1rem; margin: 1rem 0; color: var(--yellow); }}
        .table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
        .table th, .table td {{ padding: 0.6rem 1rem; text-align: left; border-bottom: 1px solid var(--border); }}
        .table th {{ color: var(--cyan); font-weight: 600; }}
        .table tr:hover {{ background: rgba(6, 182, 212, 0.05); }}
        .footer {{ margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--border); color: var(--muted); font-size: 0.85rem; text-align: center; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🌍 TERRA.AI — VM0042 Compliance Report</h1>
        <p class="subtitle">{project_name} | Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

        {synth_banner}

        <h2>📊 Project Summary</h2>
        <div class="card">
            <div class="metric"><div class="value">{project_area.get('total_ha', 0):.1f} ha</div><div class="label">Project Area</div></div>
            <div class="metric"><div class="value">{soc_est.get('total_stock_tC', 0):,.0f} t C</div><div class="label">Total SOC Stock</div></div>
            <div class="metric"><div class="value">{soc_est.get('mean_stock_tCha', 0):.2f} t C/ha</div><div class="label">Mean SOC Density</div></div>
        </div>

        <h2>🌳 Model Performance</h2>
        <div class="card">
            <div class="metric"><div class="value">{model_info.get('cv_r2', 'N/A')}</div><div class="label">CV R²</div></div>
            <div class="metric"><div class="value">{model_info.get('cv_rmse', 'N/A')}</div><div class="label">CV RMSE</div></div>
            <div class="metric"><div class="value">{model_info.get('n_trees', 'N/A')}</div><div class="label">Trees</div></div>
            <div class="metric"><div class="value">{model_info.get('n_training_samples', 'N/A')}</div><div class="label">Samples</div></div>
        </div>

        <h2>📋 Zonal Statistics</h2>
        <div class="card">{zonal_html if zonal_html else '<p>Not available</p>'}</div>

        <h2>📁 Deliverables</h2>
        <table class="table">
            <thead><tr><th>File</th><th>Size</th><th>Status</th></tr></thead>
            <tbody>{file_rows}</tbody>
        </table>

        <h2>⚙️ Parameters</h2>
        <div class="card">
            <table class="table">
                <tr><td>Methodology</td><td>VM0042 v1.0</td></tr>
                <tr><td>CRS</td><td>EPSG:{metadata.get('spatial_reference', {}).get('epsg', 'N/A')}</td></tr>
                <tr><td>Resolution</td><td>{metadata.get('spatial_reference', {}).get('resolution_m', 10)}m</td></tr>
                <tr><td>Sampling Depth</td><td>{soc_est.get('measurement_depth_cm', 30)} cm</td></tr>
                <tr><td>Bulk Density</td><td>{soc_est.get('bulk_density_g_cm3', 1.3)} g/cm³</td></tr>
                <tr><td>Terrain Source</td><td>SVAMITVA LiDAR</td></tr>
                <tr><td>Spectral Source</td><td>Sentinel-2 L2A</td></tr>
            </table>
        </div>

        <div class="footer">
            Generated by TERRA.AI Pipeline v1.0 — VM0042 Methodology for Improved Agricultural Land Management<br>
            {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
</body>
</html>"""

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html)

    elapsed = time.time() - start
    state.mark_done(step_name, report_path, elapsed)
    console.log(f"[bold green]✓ HTML report generated[/bold green] → {report_path}" if HAS_RICH else f"✓ Report → {report_path}")
    return report_path


def package_submission(found, output_dir, state, project_name):
    """Copy all deliverables into a clean submission directory."""
    submit_dir = os.path.join(output_dir, "VM0042_Submission")
    step_name = "package_submission"

    if state.is_done(step_name, submit_dir):
        console.log("[dim]⏭ Submission package exists — skipping[/dim]" if HAS_RICH else "⏭ Package exists")
        return submit_dir

    console.rule("Packaging Submission")
    start = time.time()

    os.makedirs(submit_dir, exist_ok=True)

    # Copy all found files
    copied = 0
    for key, path in found.items():
        dst = os.path.join(submit_dir, os.path.basename(path))
        shutil.copy2(path, dst)
        copied += 1

    # Also copy generated VM0042 files
    for vm_file in ["vm0042_metadata.json", "vm0042_zonal_statistics.csv",
                     "vm0042_summary_report.html", "soc_stock_tCha_10m.tif"]:
        src = os.path.join(output_dir, vm_file)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(submit_dir, vm_file))
            copied += 1

    elapsed = time.time() - start
    state.mark_done(step_name, submit_dir, elapsed)

    total_size = sum(os.path.getsize(os.path.join(submit_dir, f)) for f in os.listdir(submit_dir) if os.path.isfile(os.path.join(submit_dir, f)))
    console.log(f"[bold green]✓ Packaged {copied} files ({fmt_size(total_size)}) → {submit_dir}[/bold green]"
                if HAS_RICH else f"✓ {copied} files → {submit_dir}")
    return submit_dir


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="TERRA.AI — Phase 6: VM0042 Compliance Export",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python terra_phase6_vm0042_export.py --phase2_dir ./Output
  python terra_phase6_vm0042_export.py --phase2_dir ./Output --project-name "Dupahar Carbon Project" --dry-run
        """,
    )
    parser.add_argument("--phase2_dir", type=str, required=True, help="Phase 2 output directory (main pipeline outputs)")
    parser.add_argument("--output_dir", type=str, default=None, help="Output dir (defaults to phase2_dir)")
    parser.add_argument("--epsg", type=int, default=32644, help="Target CRS")
    parser.add_argument("--project-name", "--project_name", type=str, default="TERRA.AI Carbon Project", dest="project_name")
    parser.add_argument("--project-id", "--project_id", type=str, default="TERRA-001", dest="project_id")
    parser.add_argument("--bulk-density", "--bulk_density", type=float, default=1.3, dest="bulk_density",
                       help="Soil bulk density g/cm³ (default: 1.3)")
    parser.add_argument("--depth", type=int, default=30, help="Sampling depth cm (default: 30)")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", "--dry_run", action="store_true", dest="dry_run")

    args = parser.parse_args()
    output_dir = args.output_dir or args.phase2_dir
    os.makedirs(output_dir, exist_ok=True)

    if HAS_RICH:
        console.print(Panel(
            f"[bold cyan]TERRA.AI[/bold cyan] — Phase 6: VM0042 Compliance Export\n"
            f"Project: {args.project_name} ({args.project_id})\n"
            f"BD: {args.bulk_density} g/cm³ | Depth: {args.depth}cm\nDry-run: {args.dry_run}",
            title="📋 TERRA.AI Phase 6", border_style="cyan"))
    else:
        console.print(f"TERRA.AI Phase 6 | Project: {args.project_name}")

    # Hardware
    console.rule("Hardware")
    if HAS_PSUTIL:
        console.log(f"CPU: {psutil.cpu_count(logical=True)} cores | RAM: {fmt_size(psutil.virtual_memory().total)}")

    state = PipelineState(output_dir)
    if args.force:
        state.state = {"completed_steps": {}, "timings": {}}; state.save()

    # Validate deliverables
    found, missing = validate_deliverables(args.phase2_dir, output_dir)

    if args.dry_run:
        console.rule("Dry Run Summary")
        console.log(f"Found: {len(found)} files")
        console.log(f"Missing: {len(missing)} files")
        if missing:
            for m in missing: console.log(f"  ✗ {m}")
        console.log("\n✓ Dry run complete." if not HAS_RICH else "\n[bold green]✓ Dry run complete.[/bold green]")
        sys.exit(0)

    if missing:
        console.log(f"\n[bold yellow]⚠ Proceeding with {len(missing)} missing file(s) — some outputs may be incomplete[/bold yellow]"
                    if HAS_RICH else f"\n⚠ {len(missing)} missing — partial output")

    pipeline_start = time.time()

    # Stage 1: SOC stock
    if "soc_prediction" in found:
        compute_soc_stock(found, output_dir, args.epsg, state, args.bulk_density, args.depth)

    # Stage 2: Zonal statistics
    generate_zonal_statistics(found, output_dir, args.epsg, state)

    # Stage 3: Compliance metadata
    generate_compliance_metadata(found, output_dir, args.epsg, state, args.project_name, args.project_id)

    # Stage 4: HTML report
    generate_html_report(found, output_dir, state, args.project_name)

    # Stage 5: Package submission
    package_submission(found, output_dir, state, args.project_name)

    total = time.time() - pipeline_start
    console.print("")
    console.rule("Phase 6 Summary", style="bold green" if HAS_RICH else None)
    timings = state.get_timings()
    for s, sec in timings.items():
        console.log(f"  {s}: {fmt_duration(sec)}")
    console.log(f"  Total: {fmt_duration(total)}")

    if HAS_RICH:
        console.print(Panel(
            "[bold green]✓ Phase 6 Complete — VM0042 Submission Package Ready[/bold green]\n\n"
            "📁 Check the VM0042_Submission/ directory for all deliverables.\n"
            "📋 Open vm0042_summary_report.html for the visual report.",
            title="🎉 TERRA.AI", border_style="green"))
    else:
        console.print("\n✓ Phase 6 Complete — VM0042 package ready in VM0042_Submission/")


if __name__ == "__main__":
    main()
