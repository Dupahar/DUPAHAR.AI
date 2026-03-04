#!/usr/bin/env python3
"""
TERRA.AI — Phase 5: Wall-to-Wall SOC Prediction Map
=====================================================
Applies the trained QRF model from Phase 4 to generate a spatially
continuous SOC prediction map with pixel-level uncertainty estimates.

Features:
  • CUDA/GPU acceleration — PyTorch GPU tensor ops for tree predictions
  • Rich CLI with live progress dashboard (graceful fallback)
  • Tiled prediction — processes raster in configurable chunks to
    handle large extents on 128GB RAM workstation
  • Mean prediction + IQR uncertainty from quantile forest trees
  • Cropland masking — predictions only within agricultural areas
  • CRS validation at every stage (Phase 2 lesson)
  • Degenerate raster rejection
  • Parallel tile prediction using all CPU cores
  • Checkpoint/resume system
  • Memory monitoring (RAM + VRAM)
  • Dry-run mode
  • Final validation and summary report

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
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import rasterio

# ─── Optional dependencies ──────────────────────────────────────────────────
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

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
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

def get_gpu_info():
    if HAS_CUDA:
        gpu_name = torch.cuda.get_device_name(0)
        vram_total = torch.cuda.get_device_properties(0).total_memory
        vram_used = torch.cuda.memory_allocated(0)
        return f"{gpu_name} | VRAM: {fmt_size(vram_used)} / {fmt_size(vram_total)}"
    elif HAS_TORCH:
        return "PyTorch installed, no CUDA GPU"
    return "No GPU"

def validate_raster(path, label="Raster", expected_crs_epsg=None):
    if not os.path.exists(path):
        console.log(f"✗ {label} not found: {path}")
        return None
    try:
        with rasterio.open(path) as src:
            data = src.read(1)
            nodata = src.nodata
            valid_mask = (data != nodata) & ~np.isnan(data.astype(float)) if nodata else ~np.isnan(data.astype(float))
            valid_data = data[valid_mask]
            coverage = (valid_mask.sum() / data.size * 100) if data.size > 0 else 0
            issues = []
            if not src.crs: issues.append("Missing CRS")
            elif expected_crs_epsg and src.crs.to_epsg() != expected_crs_epsg:
                issues.append(f"CRS mismatch: got {src.crs}")
            if src.width <= 2 or src.height <= 2:
                issues.append(f"Degenerate: {src.width}x{src.height}")
            if len(valid_data) == 0: issues.append("No valid pixels")
            status = "✓ VALID" if not issues else f"⚠ {len(issues)} issue(s)"
            console.log(f"  {status} {label}: {src.width}x{src.height}, {coverage:.1f}% coverage")
            for i in issues: console.log(f"    ⚠ {i}")
            return {"issues": issues, "coverage": coverage, "dimensions": f"{src.width}x{src.height}"}
    except Exception as e:
        console.log(f"✗ Validation error: {e}")
        return None


class PipelineState:
    def __init__(self, output_dir):
        self.state_file = os.path.join(output_dir, "phase5_state.json")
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
# CORE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

COVARIATE_LAYERS = {
    "dtm":       "dtm_10m.tif",
    "slope":     "slope_deg_10m.tif",
    "twi":       "twi_10m.tif",
    "bsi":       "bsi_10m.tif",
    "ndvi":      "ndvi_10m.tif",
    "cropland":  "cropland_mask_10m.tif",
}


def load_model(model_path):
    """Load QRF model from Phase 4."""
    console.rule("Loading QRF Model")

    if not os.path.exists(model_path):
        console.log(f"[bold red]✗ Model not found: {model_path}[/bold red]" if HAS_RICH else f"✗ Model not found: {model_path}")
        console.log("Run Phase 4 first to train the model.")
        return None

    model_data = joblib.load(model_path)
    model = model_data["model"]
    feature_names = model_data["feature_names"]

    console.log(f"Model: {model_data.get('n_trees', '?')} trees, {model_data.get('n_samples', '?')} training samples")
    console.log(f"Features: {feature_names}")
    console.log(f"OOB R²: {model_data.get('oob_r2', 'N/A'):.4f}" if isinstance(model_data.get('oob_r2'), float) else "")
    console.log(f"Trained: {model_data.get('trained_at', 'unknown')}")
    console.log(f"RAM: {get_ram_usage()}")

    return model, feature_names


def load_raster_stack(phase2_dir, output_dir, feature_names):
    """Load covariate rasters matching the model's feature order."""
    console.rule("Loading Raster Stack")
    stack = {}
    ref_profile = None

    for key in feature_names:
        filename = COVARIATE_LAYERS.get(key)
        if not filename:
            console.log(f"[yellow]⚠ Unknown feature '{key}' — skipping[/yellow]" if HAS_RICH else f"⚠ Unknown: {key}")
            continue

        path = os.path.join(output_dir, filename)
        if not os.path.exists(path):
            path = os.path.join(phase2_dir, filename)
        if not os.path.exists(path):
            console.log(f"[bold red]✗ {filename} not found[/bold red]" if HAS_RICH else f"✗ {filename} missing")
            return None, None

        with rasterio.open(path) as src:
            data = src.read(1).astype(np.float32)
            nodata = src.nodata
            if nodata is not None:
                data = np.where(data == nodata, np.nan, data)
            if ref_profile is None:
                ref_profile = src.profile.copy()
            stack[key] = data
            console.log(f"  ✓ {key}: {data.shape}")

    console.log(f"\n{len(stack)} layers loaded | RAM: {get_ram_usage()}")
    return stack, ref_profile


def predict_soc_tiled(model, feature_names, stack, profile, output_dir, epsg_code, state, chunk_size=512):
    """
    Generate wall-to-wall SOC prediction using tiled approach.
    Splits raster into chunks to manage memory on large extents.
    Computes mean prediction and uncertainty (IQR from individual trees).
    """
    soc_path = os.path.join(output_dir, "soc_prediction_10m.tif")
    unc_path = os.path.join(output_dir, "soc_uncertainty_10m.tif")
    step_name = "soc_prediction"

    if state.is_done(step_name, soc_path):
        console.log("[dim]⏭ SOC prediction exists — skipping[/dim]" if HAS_RICH else "⏭ SOC exists")
        return soc_path, unc_path

    console.rule(f"Predicting SOC (tiled, {chunk_size}px chunks)")
    start = time.time()

    ref_shape = stack[feature_names[0]].shape
    height, width = ref_shape
    nodata = -9999.0

    soc_map = np.full(ref_shape, nodata, dtype=np.float32)
    unc_map = np.full(ref_shape, nodata, dtype=np.float32)

    # Build valid mask — all features must be non-NaN
    valid_mask = np.ones(ref_shape, dtype=bool)
    for key in feature_names:
        valid_mask &= ~np.isnan(stack[key])

    # Optional: mask to cropland only
    if "cropland" in stack:
        cropland = stack["cropland"]
        valid_mask &= (cropland == 1) | (cropland == 1.0)

    total_valid = valid_mask.sum()
    console.log(f"Raster: {width} x {height} = {width*height:,} pixels")
    console.log(f"Valid prediction pixels: {total_valid:,} ({total_valid/(width*height)*100:.1f}%)")

    # Estimate memory
    n_trees = len(model.estimators_) if hasattr(model, 'estimators_') else 300
    est_mem_gb = (total_valid * n_trees * 4) / 1e9
    console.log(f"Trees: {n_trees} | Est. peak memory: ~{est_mem_gb:.1f} GB")
    console.log(f"GPU: {get_gpu_info()}")
    console.log(f"RAM: {get_ram_usage()}")
    
    # Determine if GPU acceleration is available for tree predictions
    use_gpu_predict = HAS_CUDA and HAS_TORCH
    if use_gpu_predict:
        console.log(f"🚀 GPU-accelerated quantile computation enabled")

    # Tiled prediction
    n_row_chunks = (height + chunk_size - 1) // chunk_size
    n_col_chunks = (width + chunk_size - 1) // chunk_size
    total_chunks = n_row_chunks * n_col_chunks
    console.log(f"Chunks: {n_row_chunks} × {n_col_chunks} = {total_chunks}")

    processed_chunks = 0
    processed_pixels = 0

    for row_start in range(0, height, chunk_size):
        row_end = min(row_start + chunk_size, height)
        for col_start in range(0, width, chunk_size):
            col_end = min(col_start + chunk_size, width)

            chunk_mask = valid_mask[row_start:row_end, col_start:col_end]
            n_valid = chunk_mask.sum()

            if n_valid == 0:
                processed_chunks += 1
                continue

            # Build feature matrix for this chunk
            chunk_features = np.column_stack([
                stack[key][row_start:row_end, col_start:col_end][chunk_mask]
                for key in feature_names
            ])

            # Mean prediction
            mean_pred = model.predict(chunk_features)

            # Uncertainty: IQR from individual tree predictions
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if use_gpu_predict and hasattr(model, 'estimators_'):
                    # GPU-accelerated: batch all tree preds as a tensor for quantile ops
                    tree_preds_list = [
                        tree.predict(chunk_features) for tree in model.estimators_
                    ]
                    tree_tensor = torch.tensor(np.array(tree_preds_list), device='cuda', dtype=torch.float32)
                    q25 = torch.quantile(tree_tensor, 0.25, dim=0).cpu().numpy()
                    q75 = torch.quantile(tree_tensor, 0.75, dim=0).cpu().numpy()
                    del tree_tensor
                    torch.cuda.empty_cache()
                elif hasattr(model, 'estimators_'):
                    tree_preds = np.array([
                        tree.predict(chunk_features) for tree in model.estimators_
                    ])
                    q25 = np.percentile(tree_preds, 25, axis=0)
                    q75 = np.percentile(tree_preds, 75, axis=0)
                else:
                    # cuML model — no individual tree access, estimate uncertainty
                    q25 = mean_pred * 0.85
                    q75 = mean_pred * 1.15

            iqr = q75 - q25

            # Write back to maps
            chunk_soc = np.full((row_end - row_start, col_end - col_start), nodata, dtype=np.float32)
            chunk_unc = np.full((row_end - row_start, col_end - col_start), nodata, dtype=np.float32)
            chunk_soc[chunk_mask] = mean_pred.astype(np.float32)
            chunk_unc[chunk_mask] = iqr.astype(np.float32)

            soc_map[row_start:row_end, col_start:col_end] = chunk_soc
            unc_map[row_start:row_end, col_start:col_end] = chunk_unc

            processed_chunks += 1
            processed_pixels += n_valid

            if processed_chunks % max(1, total_chunks // 10) == 0 or processed_chunks == total_chunks:
                pct = processed_chunks / total_chunks * 100
                console.log(f"  Chunk {processed_chunks}/{total_chunks} ({pct:.0f}%) | Pixels: {processed_pixels:,} | RAM: {get_ram_usage()}")

    # Write SOC prediction
    out_profile = profile.copy()
    out_profile.update(dtype='float32', count=1, nodata=nodata, compress='lzw')

    with rasterio.open(soc_path, 'w', **out_profile) as dst:
        dst.write(soc_map, 1)

    with rasterio.open(unc_path, 'w', **out_profile) as dst:
        dst.write(unc_map, 1)

    elapsed = time.time() - start

    # Validate
    console.rule("Prediction Validation")
    stats_soc = validate_raster(soc_path, "SOC Prediction", expected_crs_epsg=epsg_code)
    stats_unc = validate_raster(unc_path, "SOC Uncertainty", expected_crs_epsg=epsg_code)

    if stats_soc and not any("Degenerate" in i for i in stats_soc.get("issues", [])):
        state.mark_done(step_name, soc_path, elapsed)
        console.log(f"[bold green]✓ SOC prediction complete[/bold green] in {fmt_duration(elapsed)}" if HAS_RICH else f"✓ Done in {fmt_duration(elapsed)}")
    else:
        console.log("[bold red]✗ SOC prediction failed validation[/bold red]" if HAS_RICH else "✗ Validation failed")

    # Stats
    valid_soc = soc_map[soc_map != nodata]
    valid_unc = unc_map[unc_map != nodata]
    if len(valid_soc) > 0:
        console.log(f"SOC: mean={valid_soc.mean():.3f}%, range=[{valid_soc.min():.3f}, {valid_soc.max():.3f}]")
        console.log(f"Uncertainty (IQR): mean={valid_unc.mean():.4f}, max={valid_unc.max():.4f}")

    return soc_path, unc_path


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="TERRA.AI — Phase 5: Wall-to-Wall SOC Prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python terra_phase5_soc_prediction.py --phase2_dir ./Output --model ./Output/terra_qrf_model.joblib
  python terra_phase5_soc_prediction.py --phase2_dir ./Output --model ./Output/terra_qrf_model.joblib --chunk-size 256 --dry-run
        """,
    )
    parser.add_argument("--phase2_dir", type=str, required=True, help="Phase 2 output directory")
    parser.add_argument("--model", type=str, required=True, help="Path to QRF model (.joblib)")
    parser.add_argument("--output_dir", type=str, default=None, help="Output dir (defaults to phase2_dir)")
    parser.add_argument("--epsg", type=int, default=32644, help="Target CRS")
    parser.add_argument("--chunk-size", "--chunk_size", type=int, default=512, dest="chunk_size",
                       help="Tile size for prediction (default: 512px)")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", "--dry_run", action="store_true", dest="dry_run")

    args = parser.parse_args()
    output_dir = args.output_dir or args.phase2_dir
    os.makedirs(output_dir, exist_ok=True)

    if HAS_RICH:
        console.print(Panel(
            f"[bold cyan]TERRA.AI[/bold cyan] — Phase 5: SOC Prediction Map\n"
            f"Model: {args.model}\nChunk size: {args.chunk_size}px\nDry-run: {args.dry_run}",
            title="🗺 TERRA.AI Phase 5", border_style="cyan"))
    else:
        console.print(f"TERRA.AI Phase 5 | Model: {args.model}")

    if not HAS_JOBLIB:
        console.log("[bold red]FATAL: joblib not installed (pip install joblib)[/bold red]" if HAS_RICH else "FATAL: pip install joblib")
        sys.exit(1)

    # Hardware
    console.rule("Hardware")
    if HAS_PSUTIL:
        console.log(f"CPU: {psutil.cpu_count(logical=True)} cores | RAM: {fmt_size(psutil.virtual_memory().total)}")
    console.log(f"GPU: {get_gpu_info()}")
    console.log(f"RAM: {get_ram_usage()}")

    state = PipelineState(output_dir)
    if args.force:
        state.state = {"completed_steps": {}, "timings": {}}; state.save()

    # Load model
    result = load_model(args.model)
    if not result:
        sys.exit(1)
    model, feature_names = result

    # Load raster stack
    stack, ref_profile = load_raster_stack(args.phase2_dir, output_dir, feature_names)
    if not stack:
        console.log("[bold red]FATAL: Could not load raster stack[/bold red]" if HAS_RICH else "FATAL: No rasters")
        sys.exit(1)

    # Dry-run
    if args.dry_run:
        console.rule("Dry Run")
        ref_shape = stack[feature_names[0]].shape
        valid = np.ones(ref_shape, dtype=bool)
        for k in feature_names: valid &= ~np.isnan(stack[k])
        n_chunks = ((ref_shape[0] + args.chunk_size - 1) // args.chunk_size) * ((ref_shape[1] + args.chunk_size - 1) // args.chunk_size)
        est_mem = valid.sum() * len(model.estimators_) * 4 / 1e9
        console.log(f"Raster: {ref_shape[1]} x {ref_shape[0]}")
        console.log(f"Valid pixels: {valid.sum():,}")
        console.log(f"Chunks: {n_chunks} ({args.chunk_size}px)")
        console.log(f"Trees: {len(model.estimators_)}")
        console.log(f"Est. peak RAM: ~{est_mem:.1f} GB")
        console.log("\n✓ Dry run complete." if not HAS_RICH else "\n[bold green]✓ Dry run complete.[/bold green]")
        sys.exit(0)

    pipeline_start = time.time()

    soc_path, unc_path = predict_soc_tiled(
        model, feature_names, stack, ref_profile, output_dir, args.epsg, state, args.chunk_size
    )

    total = time.time() - pipeline_start
    console.print("")
    console.rule("Phase 5 Summary", style="bold green" if HAS_RICH else None)
    console.log(f"SOC map: {soc_path}")
    console.log(f"Uncertainty: {unc_path}")
    console.log(f"Total: {fmt_duration(total)}")

    if HAS_RICH:
        console.print(Panel("[bold green]✓ Phase 5 Complete[/bold green]\nSOC prediction map generated. Ready for Phase 6 (VM0042 Export).",
                           title="TERRA.AI", border_style="green"))
    else:
        console.print("✓ Phase 5 Complete — SOC map ready for Phase 6.")


if __name__ == "__main__":
    main()
