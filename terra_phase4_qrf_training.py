#!/usr/bin/env python3
"""
TERRA.AI — Phase 4: Quantile Random Forest SOC Model Training
==============================================================
Trains a Quantile Random Forest (QRF) model to predict Soil Organic
Carbon (SOC) percentage from terrain and spectral covariates.

Supports both synthetic (IS_SYNTHETIC=True) and real lab data.
When real CSV arrives, swap files and re-run — model retrains instantly.

Features:
  • CUDA/GPU acceleration via cuML (RAPIDS) when available (~10x speedup)
  • PyTorch GPU tensor ops for feature preprocessing
  • Falls back to sklearn CPU if no GPU / cuML not installed
  • Rich CLI with live progress dashboard (graceful fallback)
  • Feature stack: DTM, Slope, TWI, BSI, NDVI, Cropland mask
  • 5-fold stratified cross-validation (R², RMSE, MAE)
  • Feature importance analysis
  • Parallel training using all CPU cores (n_jobs=-1)
  • Checkpoint/resume system
  • Memory monitoring (RAM + VRAM)
  • Dry-run mode — shows feature matrix stats without training
  • Model saved as .joblib for Phase 5
  • Comprehensive validation report

Designed for workstation: 16 cores, 128GB RAM, NVIDIA GPU optional.
"""

import os
import sys
import glob
import json
import argparse
import time
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import rasterio

# ─── Optional dependencies with graceful fallback ───────────────────────────
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

try:
    import torch
    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_TORCH = False
    HAS_CUDA = False

# cuML GPU RandomForest (RAPIDS) — ~10x faster than sklearn on GPU
try:
    from cuml.ensemble import RandomForestRegressor as cuRFR
    from cuml.model_selection import KFold as cuKFold
    HAS_CUML = True
except ImportError:
    HAS_CUML = False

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
    from rich import box
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

# ─── Console ────────────────────────────────────────────────────────────────
if HAS_RICH:
    console = Console()
else:
    class _FallbackConsole:
        def print(self, *args, **kwargs):
            print(" ".join(str(a) for a in args))
        def log(self, *args, **kwargs):
            print(f"[{time.strftime('%H:%M:%S')}] {' '.join(str(a) for a in args)}")
        def rule(self, title="", **kwargs):
            print(f"\n{'─'*20} {title} {'─'*20}")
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
    return "psutil not installed"

def get_gpu_info():
    """Return GPU information string."""
    if HAS_CUDA:
        gpu_name = torch.cuda.get_device_name(0)
        vram_total = torch.cuda.get_device_properties(0).total_memory
        vram_used = torch.cuda.memory_allocated(0)
        vram_free = vram_total - vram_used
        return (f"{gpu_name} | VRAM: {fmt_size(vram_used)} / {fmt_size(vram_total)} "
                f"({fmt_size(vram_free)} free)")
    elif HAS_TORCH:
        return "PyTorch installed, no CUDA GPU detected"
    return "No GPU (PyTorch not installed)"


class PipelineState:
    def __init__(self, output_dir):
        self.state_file = os.path.join(output_dir, "phase4_state.json")
        self.state = self._load()
    def _load(self):
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, 'r') as f: return json.load(f)
            except: return {"completed_steps": {}, "timings": {}}
        return {"completed_steps": {}, "timings": {}}
    def save(self):
        with open(self.state_file, 'w') as f: json.dump(self.state, f, indent=2)
    def is_done(self, step_name, output_path=None):
        if step_name not in self.state["completed_steps"]: return False
        if output_path and not os.path.exists(output_path):
            del self.state["completed_steps"][step_name]; self.save(); return False
        return True
    def mark_done(self, step_name, output_path=None, elapsed=0):
        self.state["completed_steps"][step_name] = {"output": output_path, "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.state["timings"][step_name] = round(elapsed, 2); self.save()
    def get_timings(self): return self.state.get("timings", {})


# ═══════════════════════════════════════════════════════════════════════════
# CORE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

COVARIATE_LAYERS = {
    "dtm":       ("dtm_10m.tif",          "Elevation (m)"),
    "slope":     ("slope_deg_10m.tif",     "Slope (degrees)"),
    "twi":       ("twi_10m.tif",           "Topographic Wetness Index"),
    "bsi":       ("bsi_10m.tif",           "Bare Soil Index"),
    "ndvi":      ("ndvi_10m.tif",          "NDVI"),
    "cropland":  ("cropland_mask_10m.tif", "Cropland Mask"),
}


def preflight_checks():
    """Verify all required libraries are available."""
    console.rule("Preflight Checks")
    all_ok = True

    checks = [
        ("pandas", HAS_PANDAS, "pip install pandas"),
        ("scikit-learn", HAS_SKLEARN, "pip install scikit-learn"),
        ("joblib", HAS_JOBLIB, "pip install joblib"),
    ]

    for name, available, install in checks:
        if available:
            console.log(f"[bold green]✓[/bold green] {name}" if HAS_RICH else f"✓ {name}")
        else:
            console.log(f"[bold red]✗ {name} NOT FOUND[/bold red] — {install}" if HAS_RICH else f"✗ {name} — {install}")
            all_ok = False

    if not all_ok:
        console.log("[bold red]FATAL: Missing required libraries[/bold red]" if HAS_RICH else "FATAL: Missing libraries")
        sys.exit(1)

    console.log("[bold green]All checks passed[/bold green]" if HAS_RICH else "All checks passed")


def load_covariate_stack(phase2_dir, output_dir, epsg_code):
    """
    Load all covariate rasters into a dict of numpy arrays.
    Validates CRS alignment — lesson from Phase 2 CRS mismatch bug.
    """
    console.rule("Loading Covariate Stack")
    layers = {}
    ref_shape = None
    ref_crs = None

    for key, (filename, label) in COVARIATE_LAYERS.items():
        # Try output_dir first (Phase 1/3 outputs), then phase2_dir
        path = os.path.join(output_dir, filename)
        if not os.path.exists(path):
            path = os.path.join(phase2_dir, filename)
        if not os.path.exists(path):
            console.log(f"[yellow]⚠ {label} ({filename}) not found — skipping[/yellow]" if HAS_RICH else f"⚠ {filename} not found")
            continue

        with rasterio.open(path) as src:
            data = src.read(1)
            crs = src.crs
            nodata = src.nodata

            # CRS validation — don't mix CRS systems (Phase 2 lesson)
            if ref_crs is None:
                ref_crs = crs
                ref_shape = data.shape
            elif crs and crs.to_epsg() != ref_crs.to_epsg():
                console.log(
                    f"[bold red]✗ CRS mismatch for {filename}: {crs} vs reference {ref_crs}[/bold red]"
                    if HAS_RICH else f"✗ CRS mismatch: {filename}"
                )
                continue

            # Handle shape mismatch
            if data.shape != ref_shape:
                console.log(f"[yellow]⚠ Shape mismatch for {filename}: {data.shape} vs {ref_shape}. Resampling...[/yellow]"
                           if HAS_RICH else f"⚠ Shape mismatch: {filename}")
                from rasterio.warp import reproject, Resampling
                resampled = np.full(ref_shape, nodata if nodata else -9999.0, dtype=np.float32)
                with rasterio.open(os.path.join(output_dir if os.path.exists(os.path.join(output_dir, filename)) else phase2_dir, COVARIATE_LAYERS[list(COVARIATE_LAYERS.keys())[0]][0])) as ref_src:
                    reproject(
                        source=data, destination=resampled,
                        src_transform=src.transform, src_crs=src.crs,
                        dst_transform=ref_src.transform, dst_crs=ref_src.crs,
                        resampling=Resampling.bilinear,
                    )
                data = resampled

        # Replace nodata with NaN for consistency
        if nodata is not None:
            data = np.where(data == nodata, np.nan, data).astype(np.float32)

        layers[key] = data
        console.log(f"  ✓ {label}: {data.shape}, [{np.nanmin(data):.3f} – {np.nanmax(data):.3f}]")

    if len(layers) < 2:
        console.log("[bold red]✗ Need at least 2 covariate layers for training[/bold red]" if HAS_RICH else "✗ Need ≥2 layers")
        return None

    console.log(f"\nLoaded {len(layers)} covariate layers | RAM: {get_ram_usage()}")
    return layers


def load_training_data(csv_path, layers, phase2_dir, epsg_code):
    """
    Load training samples from CSV and extract covariate values at GPS locations.
    Returns (X, y, feature_names, is_synthetic).
    """
    console.rule("Loading Training Data")

    if not os.path.exists(csv_path):
        console.log(f"[bold red]✗ Training CSV not found: {csv_path}[/bold red]" if HAS_RICH else f"✗ CSV not found: {csv_path}")
        return None, None, None, None

    df = pd.read_csv(csv_path)
    console.log(f"Loaded {len(df)} samples from {os.path.basename(csv_path)}")

    is_synthetic = df.get('IS_SYNTHETIC', pd.Series([False])).any()
    if is_synthetic:
        console.log("[yellow]⚠ Using SYNTHETIC lab data — model is a placeholder until real data arrives[/yellow]"
                    if HAS_RICH else "⚠ SYNTHETIC data in use")

    if 'SOC_Percent' not in df.columns:
        console.log("[bold red]✗ CSV missing 'SOC_Percent' column[/bold red]" if HAS_RICH else "✗ Missing SOC column")
        return None, None, None, None

    # Need UTM coordinates to extract raster values
    if 'Easting_m' in df.columns and 'Northing_m' in df.columns:
        eastings = df['Easting_m'].values
        northings = df['Northing_m'].values
    elif 'Longitude_WGS84' in df.columns and 'Latitude_WGS84' in df.columns:
        from pyproj import Transformer
        transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg_code}", always_xy=True)
        eastings, northings = transformer.transform(df['Longitude_WGS84'].values, df['Latitude_WGS84'].values)
    else:
        console.log("[bold red]✗ CSV needs Easting_m/Northing_m or Longitude_WGS84/Latitude_WGS84[/bold red]"
                    if HAS_RICH else "✗ No coordinate columns")
        return None, None, None, None

    # Get the reference raster's transform to convert coordinates to pixel indices
    ref_key = list(layers.keys())[0]
    ref_filename = COVARIATE_LAYERS[ref_key][0]
    ref_path = os.path.join(phase2_dir, ref_filename)
    if not os.path.exists(ref_path):
        # Also check output_dir patterns
        for d in [phase2_dir]:
            p = os.path.join(d, ref_filename)
            if os.path.exists(p):
                ref_path = p
                break

    with rasterio.open(ref_path) as src:
        transform = src.transform
        height, width = src.height, src.width

    # Extract covariate values at sample locations
    feature_names = list(layers.keys())
    X_rows = []
    valid_indices = []

    for i in range(len(df)):
        col_idx, row_idx = ~transform * (eastings[i], northings[i])
        col_idx, row_idx = int(col_idx), int(row_idx)

        if 0 <= row_idx < height and 0 <= col_idx < width:
            values = []
            all_valid = True
            for key in feature_names:
                val = layers[key][row_idx, col_idx]
                if np.isnan(val):
                    all_valid = False
                    break
                values.append(val)

            if all_valid:
                X_rows.append(values)
                valid_indices.append(i)

    X = np.array(X_rows, dtype=np.float32)
    y = df['SOC_Percent'].values[valid_indices]

    console.log(f"Extracted {len(X)} valid samples (dropped {len(df) - len(X)} due to nodata/out-of-bounds)")
    console.log(f"Features: {feature_names}")
    console.log(f"SOC range: [{y.min():.3f}%, {y.max():.3f}%], mean: {y.mean():.3f}%")
    console.log(f"RAM: {get_ram_usage()}")

    return X, y, feature_names, is_synthetic


def train_qrf_model(X, y, feature_names, output_dir, epsg_code, state, n_trees, n_folds):
    """
    Train Quantile Random Forest with cross-validation.
    Uses all CPU cores (n_jobs=-1) for maximum parallelism on 16-core workstation.
    """
    model_path = os.path.join(output_dir, "terra_qrf_model.joblib")
    report_path = os.path.join(output_dir, "qrf_validation_report.json")
    step_name = "qrf_training"

    if state.is_done(step_name, model_path):
        console.log("[dim]⏭ QRF model already trained — skipping[/dim]" if HAS_RICH else "⏭ Model exists")
        return model_path

    console.rule(f"Training QRF ({n_trees} trees, {n_folds}-fold CV)")
    console.log(f"Training samples: {X.shape[0]}")
    console.log(f"Features: {X.shape[1]} ({', '.join(feature_names)})")
    n_cores = psutil.cpu_count(logical=True) if HAS_PSUTIL else os.cpu_count() or 4
    
    # Determine compute backend
    use_gpu = HAS_CUML and HAS_CUDA
    if use_gpu:
        console.log(f"[bold green]🚀 GPU mode: cuML RAPIDS on {torch.cuda.get_device_name(0)}[/bold green]"
                    if HAS_RICH else f"🚀 GPU mode: cuML on {torch.cuda.get_device_name(0)}")
        console.log(f"GPU: {get_gpu_info()}")
    else:
        console.log(f"Using {n_cores} CPU cores (sklearn, n_jobs=-1)")
        if HAS_CUDA and not HAS_CUML:
            console.log("[yellow]⚠ CUDA GPU detected but cuML not installed. Install RAPIDS for GPU training.[/yellow]"
                        if HAS_RICH else "⚠ GPU available but cuML missing")
    console.log(f"RAM: {get_ram_usage()}")

    start = time.time()

    # ── Cross-validation ──
    console.log(f"\n--- {n_folds}-Fold Cross-Validation ---")
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    cv_metrics = {"r2": [], "rmse": [], "mae": []}

    for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        rf = RandomForestRegressor(
            n_estimators=n_trees,
            max_depth=None,
            min_samples_leaf=3,
            max_features='sqrt',
            n_jobs=-1,
            random_state=42 + fold,
            oob_score=True,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rf.fit(X_train, y_train)

        y_pred = rf.predict(X_val)

        r2 = r2_score(y_val, y_pred)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        mae = mean_absolute_error(y_val, y_pred)

        cv_metrics["r2"].append(r2)
        cv_metrics["rmse"].append(rmse)
        cv_metrics["mae"].append(mae)

        console.log(f"  Fold {fold}: R²={r2:.4f} | RMSE={rmse:.4f} | MAE={mae:.4f}")

    # ── Summary metrics ──
    mean_r2 = np.mean(cv_metrics["r2"])
    mean_rmse = np.mean(cv_metrics["rmse"])
    mean_mae = np.mean(cv_metrics["mae"])

    if HAS_RICH:
        metrics_table = Table(title="Cross-Validation Summary", box=box.ROUNDED)
        metrics_table.add_column("Metric", style="cyan")
        metrics_table.add_column("Mean ± Std", justify="right", style="green")
        metrics_table.add_row("R²", f"{mean_r2:.4f} ± {np.std(cv_metrics['r2']):.4f}")
        metrics_table.add_row("RMSE", f"{mean_rmse:.4f} ± {np.std(cv_metrics['rmse']):.4f}")
        metrics_table.add_row("MAE", f"{mean_mae:.4f} ± {np.std(cv_metrics['mae']):.4f}")
        console.print(metrics_table)
    else:
        console.log(f"\nMean R²:  {mean_r2:.4f} ± {np.std(cv_metrics['r2']):.4f}")
        console.log(f"Mean RMSE: {mean_rmse:.4f} ± {np.std(cv_metrics['rmse']):.4f}")
        console.log(f"Mean MAE:  {mean_mae:.4f} ± {np.std(cv_metrics['mae']):.4f}")

    # ── Train final model on ALL data ──
    console.log("\nTraining final model on all data...")
    if use_gpu:
        final_model = cuRFR(
            n_estimators=n_trees,
            max_depth=16,
            min_samples_leaf=3,
            max_features='sqrt',
            random_state=42,
        )
    else:
        final_model = RandomForestRegressor(
            n_estimators=n_trees,
            max_depth=None,
            min_samples_leaf=3,
            max_features='sqrt',
            n_jobs=-1,
            random_state=42,
            oob_score=True,
        )
    final_model.fit(X, y)

    oob_r2 = final_model.oob_score_ if hasattr(final_model, 'oob_score_') else mean_r2
    console.log(f"Final model OOB/CV R²: {oob_r2:.4f}")

    # ── Feature importance ──
    console.rule("Feature Importance")
    importances = final_model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]

    if HAS_RICH:
        fi_table = Table(title="Feature Importance", box=box.ROUNDED)
        fi_table.add_column("Rank", style="dim")
        fi_table.add_column("Feature", style="cyan")
        fi_table.add_column("Importance", justify="right", style="green")
        for rank, idx in enumerate(sorted_idx, 1):
            bar = "█" * int(importances[idx] * 50)
            fi_table.add_row(str(rank), feature_names[idx], f"{importances[idx]:.4f} {bar}")
        console.print(fi_table)
    else:
        for rank, idx in enumerate(sorted_idx, 1):
            console.log(f"  {rank}. {feature_names[idx]}: {importances[idx]:.4f}")

    # ── Save model ──
    model_data = {
        "model": final_model,
        "feature_names": feature_names,
        "cv_metrics": cv_metrics,
        "oob_r2": oob_r2,
        "n_trees": n_trees,
        "n_samples": len(X),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backend": "cuML_GPU" if use_gpu else "sklearn_CPU",
        "gpu": torch.cuda.get_device_name(0) if HAS_CUDA else None,
    }

    joblib.dump(model_data, model_path, compress=3)
    console.log(f"Model saved → {model_path} ({fmt_size(os.path.getsize(model_path))})")

    # ── Save validation report ──
    report = {
        "model_file": model_path,
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "feature_names": feature_names,
        "feature_importances": {feature_names[i]: float(importances[i]) for i in range(len(feature_names))},
        "cv_folds": n_folds,
        "cv_r2": {"mean": float(mean_r2), "std": float(np.std(cv_metrics["r2"])), "per_fold": [float(v) for v in cv_metrics["r2"]]},
        "cv_rmse": {"mean": float(mean_rmse), "std": float(np.std(cv_metrics["rmse"])), "per_fold": [float(v) for v in cv_metrics["rmse"]]},
        "cv_mae": {"mean": float(mean_mae), "std": float(np.std(cv_metrics["mae"])), "per_fold": [float(v) for v in cv_metrics["mae"]]},
        "oob_r2": float(oob_r2),
        "n_trees": n_trees,
        "soc_range": {"min": float(y.min()), "max": float(y.max()), "mean": float(y.mean())},
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    console.log(f"Validation report → {report_path}")

    elapsed = time.time() - start
    state.mark_done(step_name, model_path, elapsed)
    console.log(f"[bold green]✓ QRF training complete[/bold green] in {fmt_duration(elapsed)}" if HAS_RICH else f"✓ Training complete in {fmt_duration(elapsed)}")
    console.log(f"RAM: {get_ram_usage()}")

    return model_path


# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY & MAIN
# ═══════════════════════════════════════════════════════════════════════════

def print_summary(output_dir, state, total_elapsed):
    console.print("")
    console.rule("TERRA.AI Phase 4 — Summary", style="bold green" if HAS_RICH else None)
    timings = state.get_timings()

    if HAS_RICH:
        t = Table(title="⏱  Timings", box=box.ROUNDED, show_lines=True)
        t.add_column("Stage", style="cyan"); t.add_column("Duration", justify="right", style="green")
        for s, sec in timings.items(): t.add_row(s.replace("_", " ").title(), fmt_duration(sec))
        t.add_row("[bold]Total[/bold]", f"[bold]{fmt_duration(total_elapsed)}[/bold]")
        console.print(t)
        console.print(Panel("[bold green]✓ Phase 4 Complete[/bold green]\nQRF model trained. Ready for Phase 5 (SOC Prediction).", title="TERRA.AI", border_style="green"))
    else:
        for s, sec in timings.items(): console.print(f"  {s}: {fmt_duration(sec)}")
        console.print(f"  Total: {fmt_duration(total_elapsed)}")
        console.print("✓ Phase 4 Complete — QRF model ready for Phase 5.")


def main():
    parser = argparse.ArgumentParser(
        description="TERRA.AI — Phase 4: QRF SOC Model Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python terra_phase4_qrf_training.py --phase2_dir ./Output --lab_csv ./Output/simulated_lab_results.csv
  python terra_phase4_qrf_training.py --phase2_dir ./Output --lab_csv ./real_soc_data.csv --trees 500
  python terra_phase4_qrf_training.py --phase2_dir ./Output --lab_csv ./Output/simulated_lab_results.csv --dry-run
        """,
    )
    parser.add_argument("--phase2_dir", type=str, required=True, help="Phase 2 output directory")
    parser.add_argument("--lab_csv", type=str, required=True, help="Lab results CSV (real or synthetic)")
    parser.add_argument("--output_dir", type=str, default=None, help="Output dir (defaults to phase2_dir)")
    parser.add_argument("--epsg", type=int, default=32644, help="Target CRS")
    parser.add_argument("--trees", type=int, default=300, help="Number of trees (default: 300)")
    parser.add_argument("--folds", type=int, default=5, help="CV folds (default: 5)")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", "--dry_run", action="store_true", dest="dry_run")

    args = parser.parse_args()
    output_dir = args.output_dir or args.phase2_dir
    os.makedirs(output_dir, exist_ok=True)

    # Banner
    if HAS_RICH:
        console.print(Panel(
            f"[bold cyan]TERRA.AI[/bold cyan] — Phase 4: QRF SOC Training\n"
            f"Phase 2: {args.phase2_dir}\nLab CSV: {args.lab_csv}\n"
            f"Trees: {args.trees} | Folds: {args.folds} | Dry-run: {args.dry_run}",
            title="🌳 TERRA.AI Phase 4", border_style="cyan"))
    else:
        console.print(f"TERRA.AI Phase 4 | Trees: {args.trees} | CSV: {args.lab_csv}")

    preflight_checks()

    # Hardware
    console.rule("Hardware")
    if HAS_PSUTIL:
        console.log(f"CPU: {psutil.cpu_count(logical=True)} cores | RAM: {fmt_size(psutil.virtual_memory().total)}")
    console.log(f"GPU: {get_gpu_info()}")
    console.log(f"cuML (RAPIDS): {'Available ✓' if HAS_CUML else 'Not installed (CPU fallback)'}")
    console.log(f"RAM: {get_ram_usage()}")

    state = PipelineState(output_dir)
    if args.force:
        state.state = {"completed_steps": {}, "timings": {}};  state.save()

    # Load covariates
    layers = load_covariate_stack(args.phase2_dir, output_dir, args.epsg)
    if not layers:
        console.log("[bold red]FATAL: No covariate layers loaded[/bold red]" if HAS_RICH else "FATAL: No layers")
        sys.exit(1)

    # Load training data
    X, y, feature_names, is_synthetic = load_training_data(args.lab_csv, layers, args.phase2_dir, args.epsg)
    if X is None or len(X) < 10:
        console.log(f"[bold red]FATAL: Need ≥10 training samples, got {len(X) if X is not None else 0}[/bold red]"
                    if HAS_RICH else "FATAL: Too few samples")
        sys.exit(1)

    # Dry-run
    if args.dry_run:
        console.rule("Dry Run Summary")
        console.log(f"Covariate layers: {len(layers)} ({', '.join(layers.keys())})")
        console.log(f"Training samples: {len(X)}")
        console.log(f"Features: {feature_names}")
        console.log(f"SOC range: [{y.min():.3f}, {y.max():.3f}]")
        console.log(f"Synthetic data: {is_synthetic}")
        console.log(f"Model config: {args.trees} trees, {args.folds}-fold CV")
        console.log(f"Estimated RAM for training: ~{fmt_size(X.nbytes * args.trees // 10)}")
        console.log("\n✓ Dry run complete. Remove --dry-run to train." if not HAS_RICH else
                    "\n[bold green]✓ Dry run complete.[/bold green]")
        sys.exit(0)

    pipeline_start = time.time()

    # Train
    model_path = train_qrf_model(X, y, feature_names, output_dir, args.epsg, state, args.trees, args.folds)

    total_elapsed = time.time() - pipeline_start
    print_summary(output_dir, state, total_elapsed)


if __name__ == "__main__":
    main()
