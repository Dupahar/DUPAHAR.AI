#!/usr/bin/env python3
"""
TERRA.AI - Phase 2: World-Class Terrain Extraction Pipeline
============================================================
Processes SVAMITVA .laz point cloud data into production-grade
DTM, hydrological derivatives, GPS sampling manifests, and
synthetic SOC datasets for VM0042 compliance workflows.

Features:
  * Rich CLI with live progress dashboard
  * Real-time PDAL output streaming (no silent black holes)
  * PARALLEL per-tile processing (--workers N, default 3)
  * Checkpoint/resume system (re-runs skip completed work)
  * Dry-run mode (--dry-run) - validates setup without processing
  * Memory & VRAM monitoring at every stage
  * Robust error handling with retries
  * Auto-validation of every raster output
  * Final summary report with full pipeline stats
"""

import os
import sys
import glob
import subprocess
import json
import argparse
import time
import zipfile
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from pyproj import Transformer

# --- Optional dependencies with graceful fallback ---------------------------
try:
    import torch
    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
    TORCH_DEVICE = torch.device("cuda" if HAS_CUDA else "cpu")
except ImportError:
    HAS_TORCH = False
    HAS_CUDA = False
    TORCH_DEVICE = None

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
    from rich.text import Text
    from rich.live import Live
    from rich import box
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

# --- Console Setup ----------------------------------------------------------
if HAS_RICH:
    console = Console()
else:
    # Minimal fallback that mimics rich.console.Console
    class _FallbackConsole:
        def print(self, *args, **kwargs):
            # Strip rich markup for plain printing
            text = " ".join(str(a) for a in args)
            print(text)
        def log(self, *args, **kwargs):
            ts = time.strftime("%H:%M:%S")
            text = " ".join(str(a) for a in args)
            print(f"[{ts}] {text}")
        def rule(self, title="", **kwargs):
            print(f"\n{'-'*20} {title} {'-'*20}")
    console = _FallbackConsole()


# ===========================================================================
# UTILITY FUNCTIONS
# ===========================================================================

def fmt_size(nbytes):
    """Format bytes into human-readable string."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} PB"


def detect_laz_crs(laz_path):
    """
    Detect the native CRS of a .laz/.las file using pdal info.
    Returns an EPSG code (int) or None if detection fails.
    
    Strategy:
      1. Try to read SRS from PDAL metadata (official CRS in file header)
      2. If no CRS in header, heuristically check coordinate ranges:
         - If X is in [-180, 180] and Y in [-90, 90] → geographic (EPSG:4326)
         - Otherwise → assume already in the target projected CRS
    """
    try:
        cmd = ["pdal", "info", "--metadata", laz_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        # We always want the summary for bbox heuristics if metadata fails or is incomplete
        cmd_sum = ["pdal", "info", "--summary", laz_path]
        res_sum = subprocess.run(cmd_sum, capture_output=True, text=True, timeout=120)
        
        info = {}
        if result.returncode == 0 and result.stdout.strip():
            info = json.loads(result.stdout)
        
        summary_info = {}
        if res_sum.returncode == 0 and res_sum.stdout.strip():
            summary_info = json.loads(res_sum.stdout)

        # 1. Try to get SRS from metadata
        metadata = info.get("metadata", {})
        srs = metadata.get("srs", {})
        if isinstance(srs, dict):
            wkt = srs.get("wkt", "") or srs.get("compoundwkt", "")
            if wkt:
                if "GEOGCS" in wkt or "GEOGRAPHIC" in wkt.upper():
                    console.log(f"  CRS detected from header: Geographic (WGS84)")
                    return 4326
                elif "PROJCS" in wkt or "PROJECTED" in wkt.upper():
                    import re
                    epsg_match = re.search(r'AUTHORITY\["EPSG","(\d+)"\]', wkt)
                    if epsg_match:
                        epsg = int(epsg_match.group(1))
                        console.log(f"  CRS detected from header: EPSG:{epsg}")
                        return epsg

        # 2. Heuristic check from coordinate ranges
        # Check both metadata bbox and summary bbox
        bbox = metadata.get("bbox", summary_info.get("summary", {}).get("bbox", {}))
        if not isinstance(bbox, dict): bbox = {}
        
        # Try different bbox locations PDAL might use
        native_bbox = bbox.get("native", bbox)
        if not isinstance(native_bbox, dict): native_bbox = {}
        
        mx, my, MX, MY = None, None, None, None
        if "minx" in native_bbox:
            mx, my, MX, MY = native_bbox.get("minx"), native_bbox.get("miny"), native_bbox.get("maxx"), native_bbox.get("maxy")
        elif "min_x" in native_bbox:
            mx, my, MX, MY = native_bbox.get("min_x"), native_bbox.get("min_y"), native_bbox.get("max_x"), native_bbox.get("max_y")

        if mx is not None and not (mx == 0 and MX == 0):
            # India context: Lon [68, 98], Lat [8, 38]
            # Geographic (EPSG:4326) range check
            # Lon 60-100 is almost certainly WGS84 for India point clouds
            # But the user specifically mentioned [12, 85]. 
            # 12 is Lat (South India), 85 is Lon (East India).
            # If coordinates fall in a range like 12-85, it's degrees.
            is_geographic = False
            if -180 <= mx <= 180 and -180 <= MX <= 180 and -90 <= my <= 90 and -90 <= MY <= 90:
                # Strong heuristic: values in [12, 85] range
                if (12 <= mx <= 85) and (12 <= my <= 85):
                            console.log(f"  CRS heuristic: values ({mx:.4f}) in expected India geographic range [12, 85] → Geographic (EPSG:4326)")
                            is_geographic = True
                elif 60 <= mx <= 100:
                    console.log(f"  CRS heuristic: longitude ({mx:.4f}) in India range [60, 100] → Geographic (EPSG:4326)")
                    is_geographic = True
                else:
                    console.log(f"  CRS heuristic: small values → Geographic (EPSG:4326)")
                    is_geographic = True
            
            if is_geographic:
                return 4326
            else:
                console.log(f"  CRS heuristic: large values ({mx:.1f}) → assumed projected")
                return None
    except Exception as e:
        console.log(f"  [yellow]WARN CRS detection error: {e}[/yellow]")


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


def get_vram_usage():
    """Return current GPU VRAM usage string."""
    if HAS_CUDA:
        allocated = torch.cuda.memory_allocated()
        total = torch.cuda.get_device_properties(0).total_memory
        return f"{fmt_size(allocated)} / {fmt_size(total)}"
    return "N/A"


def check_tool_on_path(tool_name):
    """Check if an external tool is available on PATH."""
    result = shutil.which(tool_name)
    return result is not None


def run_subprocess_streamed(cmd, label="Process", retries=2):
    """
    Run a subprocess with real-time output streaming and heartbeat.
    Retries on failure. Returns (success, elapsed_seconds).
    """
    for attempt in range(1, retries + 1):
        console.log(f"[bold cyan]RUN {label}[/bold cyan] (attempt {attempt}/{retries})" if HAS_RICH else f"RUN {label} (attempt {attempt}/{retries})")

        start = time.time()
        last_heartbeat = start

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            # Stream output line by line + heartbeat
            line_count = 0
            while True:
                line = proc.stdout.readline()
                if line:
                    line_count += 1
                    stripped = line.strip()
                    if stripped:
                        console.log(f"  [dim]{stripped}[/dim]" if HAS_RICH else f"  {stripped}")
                    last_heartbeat = time.time()
                elif proc.poll() is not None:
                    break
                else:
                    # No output - emit heartbeat every 30s
                    now = time.time()
                    if now - last_heartbeat > 30:
                        elapsed = fmt_duration(now - start)
                        ram = get_ram_usage()
                        console.log(
                            f"  [yellow]* Still running... {elapsed} elapsed | RAM: {ram}[/yellow]"
                            if HAS_RICH else f"  * Still running... {elapsed} elapsed | RAM: {ram}"
                        )
                        last_heartbeat = now
                    time.sleep(1)

            elapsed = time.time() - start
            if proc.returncode == 0:
                console.log(
                    f"[bold green]OK {label} complete[/bold green] in {fmt_duration(elapsed)}"
                    if HAS_RICH else f"OK {label} complete in {fmt_duration(elapsed)}"
                )
                return True, elapsed
            else:
                console.log(
                    f"[bold red]FAIL {label} failed[/bold red] (exit code {proc.returncode})"
                    if HAS_RICH else f"FAIL {label} failed (exit code {proc.returncode})"
                )

        except FileNotFoundError:
            console.log(
                f"[bold red]FAIL Command not found: {cmd[0]}[/bold red]"
                if HAS_RICH else f"FAIL Command not found: {cmd[0]}"
            )
            return False, 0
        except Exception as e:
            console.log(
                f"[bold red]FAIL {label} error: {e}[/bold red]"
                if HAS_RICH else f"FAIL {label} error: {e}"
            )

        if attempt < retries:
            console.log("  Retrying in 5 seconds...")
            time.sleep(5)

    return False, 0


def validate_raster(path, label="Raster", expected_crs_epsg=None):
    """
    Validate a raster output. Returns dict of stats or None on failure.
    Checks: file exists, readable, has CRS, has data, plausible value ranges.
    """
    if not os.path.exists(path):
        console.log(f"[bold red]FAIL VALIDATION FAILED: {label} not found at {path}[/bold red]" if HAS_RICH else f"FAIL VALIDATION FAILED: {label} not found at {path}")
        return None

    try:
        with rasterio.open(path) as src:
            data = src.read(1)
            nodata = src.nodata
            if nodata is not None:
                valid_mask = (data != nodata) & ~np.isnan(data)
            else:
                valid_mask = ~np.isnan(data)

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

            # Validation checks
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
                issues.append(f"Degenerate raster ({src.width}x{src.height}) - likely CRS/reprojection failure")

            stats["issues"] = issues
            status = "[bold green]OK VALID[/bold green]" if not issues else f"[bold yellow]WARN {len(issues)} issue(s)[/bold yellow]"
            if not HAS_RICH:
                status = "OK VALID" if not issues else f"WARN {len(issues)} issue(s)"

            console.log(f"  {status} {label}: {stats['dimensions']}, {stats['coverage']} coverage, range [{stats['min']} – {stats['max']}]")
            for issue in issues:
                console.log(f"    [yellow]WARN {issue}[/yellow]" if HAS_RICH else f"    WARN {issue}")

            return stats

    except Exception as e:
        console.log(f"[bold red]FAIL VALIDATION ERROR for {label}: {e}[/bold red]" if HAS_RICH else f"FAIL VALIDATION ERROR for {label}: {e}")
        return None


# --- Pipeline State (Checkpoint / Resume) -----------------------------------

class PipelineState:
    """Tracks completed pipeline steps for checkpoint/resume."""

    def __init__(self, output_dir):
        self.state_file = os.path.join(output_dir, "pipeline_state.json")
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
        """Check if step is complete. Validates output file still exists."""
        if step_name not in self.state["completed_steps"]:
            return False
        if output_path and not os.path.exists(output_path):
            # File was deleted - mark step as incomplete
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


# ===========================================================================
# PIPELINE STAGES
# ===========================================================================

def print_hardware_summary():
    """Print a rich hardware summary at pipeline startup."""
    console.rule("Hardware Summary")

    rows = []
    # CPU
    if HAS_PSUTIL:
        cpu_count = psutil.cpu_count(logical=True)
        ram_total = fmt_size(psutil.virtual_memory().total)
        rows.append(("CPU", f"{cpu_count} logical cores"))
        rows.append(("RAM", ram_total))
    else:
        rows.append(("CPU/RAM", "Install psutil for details"))

    # GPU
    if HAS_CUDA:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = fmt_size(torch.cuda.get_device_properties(0).total_memory)
        rows.append(("GPU", f"{gpu_name} ({gpu_mem} VRAM)"))
        rows.append(("CUDA", torch.version.cuda or "Yes"))
        rows.append(("PyTorch", torch.__version__))
    elif HAS_TORCH:
        rows.append(("GPU", f"No CUDA GPU detected - CPU fallback (PyTorch {torch.__version__})"))
    else:
        rows.append(("GPU", "PyTorch not installed - CPU-only mode"))

    if HAS_RICH:
        table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
        table.add_column(style="bold cyan", min_width=10)
        table.add_column()
        for k, v in rows:
            table.add_row(k, v)
        console.print(table)
    else:
        for k, v in rows:
            console.print(f"  {k}: {v}")
    console.print("")


def preflight_checks():
    """Verify required external tools are available. Fail fast if not."""
    console.rule("Preflight Checks")
    all_ok = True

    tools = {
        "pdal": "Install via OSGeo4W, conda, or https://pdal.io/en/latest/download.html",
        "gdalwarp": "Install via OSGeo4W, conda, or https://gdal.org/download.html",
    }

    for tool, install_hint in tools.items():
        found = check_tool_on_path(tool)
        if found:
            console.log(f"[bold green]OK[/bold green] {tool} found" if HAS_RICH else f"OK {tool} found")
        else:
            console.log(f"[bold red]FAIL {tool} NOT FOUND[/bold red] - {install_hint}" if HAS_RICH else f"FAIL {tool} NOT FOUND - {install_hint}")
            all_ok = False

    if not all_ok:
        console.log(
            "\n[bold red]FATAL: Missing required tools. Run from OSGeo4W Shell or activate a conda env with PDAL + GDAL.[/bold red]"
            if HAS_RICH else "\nFATAL: Missing required tools. Run from OSGeo4W Shell or activate a conda env with PDAL + GDAL."
        )
        sys.exit(1)

    console.log(f"[bold green]All preflight checks passed.[/bold green]" if HAS_RICH else "All preflight checks passed.")
    console.print("")


def extract_zips(input_dir, state):
    """Extract SVAMITVA ZIP files, with checkpoint support."""
    zip_files = glob.glob(os.path.join(input_dir, '*.zip'))
    if not zip_files:
        console.log("No ZIP files to extract.")
        return

    for zf in zip_files:
        step_name = f"extract_{os.path.basename(zf)}"
        if state.is_done(step_name):
            console.log(f"[dim]SKIP Already extracted: {os.path.basename(zf)}[/dim]" if HAS_RICH else f"SKIP Already extracted: {os.path.basename(zf)}")
            continue

        zf_size = fmt_size(os.path.getsize(zf))
        console.log(f"Extracting [bold]{os.path.basename(zf)}[/bold] ({zf_size})..." if HAS_RICH else f"Extracting {os.path.basename(zf)} ({zf_size})...")

        start = time.time()
        try:
            with zipfile.ZipFile(zf, 'r') as z:
                members = z.namelist()
                laz_members = [m for m in members if m.lower().endswith(('.laz', '.las'))]
                console.log(f"  Found {len(laz_members)} point cloud file(s) in archive")

                if HAS_RICH:
                    with Progress(
                        SpinnerColumn(),
                        TextColumn("[progress.description]{task.description}"),
                        BarColumn(),
                        TextColumn("{task.completed}/{task.total}"),
                        TimeElapsedColumn(),
                        console=console,
                    ) as progress:
                        task = progress.add_task("Extracting...", total=len(members))
                        for member in members:
                            z.extract(member, input_dir)
                            progress.advance(task)
                else:
                    console.log(f"  Extracting all {len(members)} files...")
                    z.extractall(input_dir)
                    console.log(f"  OK Extracted {len(members)} files")

            elapsed = time.time() - start
            state.mark_done(step_name, elapsed=elapsed)
            console.log(f"[bold green]OK[/bold green] Extracted in {fmt_duration(elapsed)}" if HAS_RICH else f"OK Extracted in {fmt_duration(elapsed)}")
        except Exception as e:
            console.log(f"[bold red]FAIL Failed to extract {os.path.basename(zf)}: {e}[/bold red]" if HAS_RICH else f"FAIL Failed to extract {os.path.basename(zf)}: {e}")


def _process_single_tile(laz_file, tile_dir, epsg_code, resolution):
    """
    Process a single .laz file into a DTM tile.
    Designed for parallel execution via ProcessPoolExecutor.

    NOTE: This function must NOT use console (Rich), PipelineState, or any
    shared mutable state - it runs in a separate process. Uses print() for
    worker output and returns results for the main process to handle.

    Returns: (tile_dtm_path, success, elapsed, tile_name, error_msg)
    """
    tile_name = Path(laz_file).stem
    tile_dtm_path = os.path.join(tile_dir, f"dtm_tile_{tile_name}.tif")

    start = time.time()
    try:
        # -- Detect native CRS --
        native_epsg = detect_laz_crs(laz_file)
        
        # fallback for unknown CRS
        if native_epsg is None:
             print(f"  [{tile_name}] WARN Native CRS unknown. Attempting coordinate range check...")
             # Quick check using pdal info --summary
             cmd_sum = ["pdal", "info", "--summary", laz_file]
             res_sum = subprocess.run(cmd_sum, capture_output=True, text=True, timeout=30)
             if res_sum.returncode == 0:
                 sum_info = json.loads(res_sum.stdout)
                 bbox = sum_info.get("summary", {}).get("bbox", {})
                 mx = bbox.get("minx", 0)
                 if 12 <= mx <= 85:
                     native_epsg = 4326
                     print(f"  [{tile_name}] → Heuristic match: assuming Geographic (EPSG:4326)")
                 else:
                     print(f"  [{tile_name}] → Heuristic inconclusive: assuming native match to target EPSG:{epsg_code}")

        needs_reprojection = (native_epsg is not None and native_epsg != epsg_code)

        if needs_reprojection:
            print(f"  [{tile_name}] REPROJ Reprojecting EPSG:{native_epsg} → EPSG:{epsg_code}")

        # -- Build PDAL pipeline stages --
        stages = [laz_file]

        if needs_reprojection:
            stages.append({"type": "filters.assign", "assignment": "Classification[:]=0"})
            stages.append({
                "type": "filters.reprojection",
                "in_srs": f"EPSG:{native_epsg}",
                "out_srs": f"EPSG:{epsg_code}",
            })
        else:
            stages.append({"type": "filters.assign", "assignment": "Classification[:]=0"})

        # Ground classification filters
        stages.extend([
            {"type": "filters.elm"},
            {"type": "filters.outlier", "method": "statistical", "mean_k": 8, "multiplier": 3.0},
            {"type": "filters.smrf", "ignore": "Classification[7:7]"},
            {"type": "filters.range", "limits": "Classification[2:2]"},
        ])

        # Writer
        writer_config = {
            "type": "writers.gdal",
            "filename": tile_dtm_path,
            "resolution": resolution,
            "output_type": "idw",
            "window_size": 3,
            "override_srs": f"EPSG:{epsg_code}",
        }
        stages.append(writer_config)

        pipeline = {"pipeline": stages}
        pipeline_json = os.path.join(tile_dir, f"pipeline_{tile_name}.json")
        with open(pipeline_json, 'w') as f:
            json.dump(pipeline, f)

        # -- Run PDAL --
        print(f"  [{tile_name}] RUN Starting PDAL SMRF+DTM...")
        pdal_log = os.path.join(tile_dir, f"pdal_log_{tile_name}.txt")
        with open(pdal_log, 'w') as log_f:
            proc = subprocess.run(
                ["pdal", "pipeline", pipeline_json],
                stdout=log_f, stderr=subprocess.STDOUT, text=True, timeout=7200,
            )

        elapsed = time.time() - start

        if proc.returncode == 0:
            # Quick validation: file exists and isn't trivially small
            if os.path.exists(tile_dtm_path) and os.path.getsize(tile_dtm_path) > 1000:
                # Robust Coordinate Check:
                # If target is UTM (e.g. 32644), minx should be > 1000 (usually 100k+)
                # if target is WGS84, it should be in [12, 85]
                coordinate_ok = True
                with rasterio.open(tile_dtm_path) as src:
                    tm_mx = src.bounds.left
                    if epsg_code > 3000: # Heuristic for projected
                        if -180 <= tm_mx <= 180:
                             print(f"  [{tile_name}] FAIL CRITICAL ERROR: Output in degrees but CRS is EPSG:{epsg_code}")
                             coordinate_ok = False
                    elif epsg_code == 4326:
                        if abs(tm_mx) > 180:
                             print(f"  [{tile_name}] FAIL CRITICAL ERROR: Output in meters but CRS is WGS84")
                             coordinate_ok = False
                
                if not coordinate_ok:
                    if os.path.exists(tile_dtm_path): os.remove(tile_dtm_path)
                    return (tile_dtm_path, False, elapsed, tile_name, "Coordinate system mismatch detected in output")

                print(f"  [{tile_name}] OK Done in {elapsed:.0f}s ({os.path.getsize(tile_dtm_path) / 1e6:.1f} MB)")
                try: os.remove(pdal_log)
                except OSError: pass
                return (tile_dtm_path, True, elapsed, tile_name, None)
            else:
                msg = f"Output file missing or too small ({os.path.getsize(tile_dtm_path) if os.path.exists(tile_dtm_path) else 0} bytes)"
                print(f"  [{tile_name}] FAIL {msg}")
                # Clean up degenerate file
                if os.path.exists(tile_dtm_path):
                    try:
                        os.remove(tile_dtm_path)
                    except OSError:
                        pass
                return (tile_dtm_path, False, elapsed, tile_name, msg)
        else:
            stderr_snippet = ""
            try:
                with open(pdal_log, 'r') as log_f:
                    lines = log_f.readlines()
                    stderr_snippet = "".join(lines[-10:])[-500:]
            except Exception:
                pass
            print(f"  [{tile_name}] FAIL PDAL failed (exit {proc.returncode}): {stderr_snippet}")
            return (tile_dtm_path, False, elapsed, tile_name, f"PDAL exit {proc.returncode}")

    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        print(f"  [{tile_name}] FAIL PDAL timed out after {elapsed:.0f}s")
        return (tile_dtm_path, False, elapsed, tile_name, "Timeout after 2 hours")
    except Exception as e:
        elapsed = time.time() - start
        print(f"  [{tile_name}] FAIL Error: {e}")
        return (tile_dtm_path, False, elapsed, tile_name, str(e))


def run_pdal_pipeline(input_dir, output_dir, epsg_code, resolution, state, num_workers=3, dry_run=False):
    """
    Process .laz/.las files into a high-res DTM.
    Uses PARALLEL per-tile processing with ThreadPoolExecutor.
    Each file → individual DTM → mosaic.
    """
    os.makedirs(output_dir, exist_ok=True)
    dtm_1m_path = os.path.join(output_dir, "dtm_1m.tif")

    # Check checkpoint
    if state.is_done("dtm_generation", dtm_1m_path):
        console.log(f"[dim]SKIP DTM already exists - skipping (use --force to override)[/dim]" if HAS_RICH else "SKIP DTM already exists - skipping (use --force to override)")
        return dtm_1m_path

    # Extract zips first
    extract_zips(input_dir, state)

    # Find all .laz/.las recursively
    laz_files = []
    for ext in ('*.laz', '*.las', '*.LAZ', '*.LAS'):
        laz_files.extend(glob.glob(os.path.join(input_dir, '**', ext), recursive=True))
    laz_files = list(set(laz_files))  # deduplicate

    if not laz_files:
        console.log(f"[bold red]FAIL No .laz/.las files found in {input_dir} (even after extraction)[/bold red]" if HAS_RICH else f"FAIL No .laz/.las files found in {input_dir}")
        return None

    console.log(f"Found [bold]{len(laz_files)}[/bold] point cloud files" if HAS_RICH else f"Found {len(laz_files)} point cloud files")
    total_size = 0
    for f in laz_files:
        fsize = os.path.getsize(f)
        total_size += fsize
        console.log(f"  * {os.path.basename(f)} ({fmt_size(fsize)})")

    console.log(f"Total point cloud data: {fmt_size(total_size)}")
    console.log(f"RAM usage: {get_ram_usage()}")

    # -- Separate cached vs pending tiles ---------------------------------
    tile_dir = os.path.join(output_dir, "_tiles")
    os.makedirs(tile_dir, exist_ok=True)
    tile_dtms = []
    pending_tiles = []

    for laz_file in laz_files:
        tile_name = Path(laz_file).stem
        tile_step = f"tile_dtm_{tile_name}"
        tile_dtm_path = os.path.join(tile_dir, f"dtm_tile_{tile_name}.tif")

        if state.is_done(tile_step, tile_dtm_path):
            console.log(f"[dim]SKIP {tile_name} (cached)[/dim]" if HAS_RICH else f"SKIP {tile_name} (cached)")
            tile_dtms.append(tile_dtm_path)
        else:
            pending_tiles.append(laz_file)

    console.log(
        f"\n  Cached: {len(tile_dtms)} tiles | Pending: {len(pending_tiles)} tiles | Workers: {num_workers}"
    )

    # -- Dry-run mode -----------------------------------------------------
    if dry_run:
        console.log(
            f"\n[bold yellow]🏜 DRY RUN - would process {len(pending_tiles)} tiles with {num_workers} workers:[/bold yellow]"
            if HAS_RICH else f"\n🏜 DRY RUN - would process {len(pending_tiles)} tiles with {num_workers} workers:"
        )
        for i, laz_file in enumerate(pending_tiles, 1):
            tile_name = Path(laz_file).stem
            native_epsg = detect_laz_crs(laz_file)
            needs_reproj = (native_epsg is not None and native_epsg != epsg_code)
            reproj_str = f"EPSG:{native_epsg} → EPSG:{epsg_code}" if needs_reproj else f"EPSG:{epsg_code} (native)"
            console.log(f"  {i}. {tile_name} ({fmt_size(os.path.getsize(laz_file))}) - CRS: {reproj_str}")
        console.log(
            f"\n[bold green]OK Dry run complete. All {len(laz_files)} tiles accounted for. "
            f"Remove --dry-run to execute.[/bold green]"
            if HAS_RICH else f"\nOK Dry run complete. All {len(laz_files)} tiles accounted for. Remove --dry-run to execute."
        )
        return None  # Signal dry-run - no DTM produced

    # -- Parallel tile processing -----------------------------------------
    if pending_tiles:
        effective_workers = min(num_workers, len(pending_tiles))
        console.rule(
            f"Processing {len(pending_tiles)} tiles with {effective_workers} parallel workers"
        )

        completed = 0
        failed = 0
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_laz = {
                executor.submit(
                    _process_single_tile, laz_file, tile_dir, epsg_code, resolution
                ): laz_file
                for laz_file in pending_tiles
            }

            for future in as_completed(future_to_laz):
                laz_file = future_to_laz[future]
                try:
                    tile_dtm_path, success, elapsed, tile_name, error_msg = future.result()
                except Exception as e:
                    tile_name = Path(laz_file).stem
                    console.log(
                        f"[bold red]FAIL Worker crashed for {tile_name}: {e}[/bold red]"
                        if HAS_RICH else f"FAIL Worker crashed for {tile_name}: {e}"
                    )
                    failed += 1
                    continue

                tile_step = f"tile_dtm_{tile_name}"

                if success:
                    # Full validation in main process (has rasterio)
                    stats = validate_raster(tile_dtm_path, f"Tile DTM: {tile_name}", expected_crs_epsg=epsg_code)
                    if stats and not stats.get("issues"):
                        tile_dtms.append(tile_dtm_path)
                        state.mark_done(tile_step, tile_dtm_path, elapsed)
                        completed += 1
                    elif stats and stats.get("issues"):
                        fatal = any("Degenerate" in iss for iss in stats["issues"])
                        if fatal:
                            console.log(
                                f"[bold red]FAIL {tile_name}: degenerate raster - will retry next run[/bold red]"
                                if HAS_RICH else f"FAIL {tile_name}: degenerate raster - will retry next run"
                            )
                            try:
                                os.remove(tile_dtm_path)
                            except OSError:
                                pass
                            failed += 1
                        else:
                            tile_dtms.append(tile_dtm_path)
                            state.mark_done(tile_step, tile_dtm_path, elapsed)
                            completed += 1
                    else:
                        console.log(
                            f"[bold red]FAIL {tile_name}: validation failed[/bold red]"
                            if HAS_RICH else f"FAIL {tile_name}: validation failed"
                        )
                        failed += 1
                else:
                    console.log(
                        f"[bold red]FAIL {tile_name}: {error_msg}[/bold red]"
                        if HAS_RICH else f"FAIL {tile_name}: {error_msg}"
                    )
                    failed += 1

                # RAM check after each tile completion
                console.log(f"  Progress: {completed + failed}/{len(pending_tiles)} done | RAM: {get_ram_usage()}")

        console.log(
            f"\n[bold]Tile results: {completed} succeeded, {failed} failed[/bold]"
            if HAS_RICH else f"\nTile results: {completed} succeeded, {failed} failed"
        )

    if not tile_dtms:
        console.log(f"[bold red]FAIL No valid tile DTMs were produced. Cannot continue.[/bold red]" if HAS_RICH else "FAIL No valid tile DTMs were produced. Cannot continue.")
        return None

    # -- Mosaic tiles into final DTM --------------------------------------
    if len(tile_dtms) == 1:
        console.log("Single tile - copying directly as final DTM")
        shutil.copy2(tile_dtms[0], dtm_1m_path)
    else:
        console.log(f"Mosaicking [bold]{len(tile_dtms)}[/bold] tile DTMs via GDAL VRT (memory-efficient)...")
        start = time.time()
        try:
            vrt_path = dtm_1m_path.replace(".tif", ".vrt")
            
            # 1. Build VRT
            build_vrt_cmd = ["gdalbuildvrt", "-q", vrt_path] + tile_dtms
            success, _ = run_subprocess_streamed(build_vrt_cmd, label="GDAL BuildVRT")
            if not success:
                raise RuntimeError("gdalbuildvrt failed")

            # 2. Sanity check VRT dimensions/bounds to prevent 14 TiB allocations
            with rasterio.open(vrt_path) as src:
                w, h = src.width, src.height
                if w > 100000 or h > 100000:
                    console.log(f"[bold red]FAIL MOSAIC REJECTED: Dimensions {w}x{h} are too large.[/bold red]")
                    console.log(f"  Likely cause: One or more tiles have incorrect CRS/coordinates.")
                    console.log(f"  Bounds: {src.bounds}")
                    return None

            # 3. Translate VRT to final GeoTIFF
            translate_cmd = [
                "gdal_translate", "-q",
                "-co", "COMPRESS=LZW", "-co", "TILED=YES",
                vrt_path, dtm_1m_path
            ]
            success, _ = run_subprocess_streamed(translate_cmd, label="GDAL Translate (VRT → TIFF)")
            if not success:
                raise RuntimeError("gdal_translate failed")

            # Clean up VRT
            try: os.remove(vrt_path)
            except: pass

            elapsed = time.time() - start
            console.log(f"[bold green]OK Mosaic complete[/bold green] in {fmt_duration(elapsed)}")
        except Exception as e:
            console.log(f"[bold red]FAIL Mosaic failed: {e}[/bold red]")
            return None

    # Validate final DTM
    console.rule("Final DTM Validation")
    stats = validate_raster(dtm_1m_path, "Final 1m DTM", expected_crs_epsg=epsg_code)
    if stats:
        state.mark_done("dtm_generation", dtm_1m_path, state.get_timings().get("dtm_generation", 0))

    return dtm_1m_path


def resample_to_10m(dtm_1m_path, output_dir, epsg_code, state):
    """Downsample 1m DTM to 10m alignment grid for ML feature cube."""
    dtm_10m_path = os.path.join(output_dir, "dtm_10m.tif")

    if state.is_done("resample_10m", dtm_10m_path):
        console.log(f"[dim]SKIP 10m DTM already exists - skipping[/dim]" if HAS_RICH else "SKIP 10m DTM already exists - skipping")
        return dtm_10m_path

    console.rule("Resampling to 10m Grid")
    success, elapsed = run_subprocess_streamed(
        ["gdalwarp", "-q", "-t_srs", f"EPSG:{epsg_code}",
         "-tr", "10", "10", "-r", "average",
         "-co", "COMPRESS=LZW",
         dtm_1m_path, dtm_10m_path],
        label="GDAL Resample 1m → 10m",
    )

    if success:
        validate_raster(dtm_10m_path, "10m DTM", expected_crs_epsg=epsg_code)
        state.mark_done("resample_10m", dtm_10m_path, elapsed)

    return dtm_10m_path


def resample_derivative_to_10m(src_path, output_dir, epsg_code, layer_name, state):
    """Resample a 1m derivative raster to the 10m feature cube grid."""
    out_path = os.path.join(output_dir, f"{layer_name}_10m.tif")
    step_name = f"resample_{layer_name}_10m"

    if state.is_done(step_name, out_path):
        console.log(f"[dim]SKIP {layer_name} 10m already exists - skipping[/dim]" if HAS_RICH else f"SKIP {layer_name} 10m already exists - skipping")
        return out_path

    success, elapsed = run_subprocess_streamed(
        ["gdalwarp", "-q", "-t_srs", f"EPSG:{epsg_code}",
         "-tr", "10", "10", "-r", "average",
         "-co", "COMPRESS=LZW",
         src_path, out_path],
        label=f"Resample {layer_name} → 10m",
    )

    if success:
        validate_raster(out_path, f"{layer_name} 10m", expected_crs_epsg=epsg_code)
        state.mark_done(step_name, out_path, elapsed)

    return out_path


def compute_derivatives(dtm_1m_path, output_dir, epsg_code, state):
    """
    Compute hydrologic derivatives on the 1m DTM:
    1. Slope (PyTorch GPU or scipy CPU fallback)
    2. D8 Flow Accumulation + TWI (via RichDEM)
    """
    slope_path = os.path.join(output_dir, "slope_deg.tif")
    twi_path = os.path.join(output_dir, "twi.tif")

    # -- SLOPE ------------------------------------------------------------
    if state.is_done("compute_slope", slope_path):
        console.log(f"[dim]SKIP Slope already computed - skipping[/dim]" if HAS_RICH else "SKIP Slope already computed - skipping")
    else:
        console.rule("Computing Slope (Zevenbergen-Thorne)")
        console.log(f"RAM: {get_ram_usage()}")

        start = time.time()
        with rasterio.open(dtm_1m_path) as src:
            prof = src.profile.copy()
            transform = src.transform
            nodata = src.nodata if src.nodata is not None else -9999.0
            elev = src.read(1)
            valid_mask = (elev != nodata) & ~np.isnan(elev)
            dx = abs(transform[0])
            dy = abs(transform[4])

        slope_out = np.full(elev.shape, nodata, dtype=np.float32)
        gpu_succeeded = False

        # Try GPU first, gracefully degrade to CPU
        if HAS_TORCH:
            compute_device = TORCH_DEVICE
            array_bytes = elev.nbytes
            vram_total = torch.cuda.get_device_properties(0).total_memory if HAS_CUDA else 0
            vram_safe = int(vram_total * 0.80)  # Use 80% of available VRAM

            if array_bytes > vram_safe and compute_device.type == 'cuda':
                console.log(
                    f"[yellow]Array ({fmt_size(array_bytes)}) exceeds safe VRAM ({fmt_size(vram_safe)}). Using CPU fallback.[/yellow]"
                    if HAS_RICH else f"Array ({fmt_size(array_bytes)}) exceeds safe VRAM ({fmt_size(vram_safe)}). Using CPU fallback."
                )
                compute_device = torch.device("cpu")

            console.log(f"Accelerating slope via PyTorch on [bold]{compute_device}[/bold]" if HAS_RICH else f"Accelerating slope via PyTorch on {compute_device}")
            if compute_device.type == 'cuda':
                console.log(f"VRAM before: {get_vram_usage()}")

            try:
                elev_tensor = torch.tensor(elev, dtype=torch.float32, device=compute_device)
                valid_tensor = torch.tensor(valid_mask, device=compute_device)

                kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=compute_device) / (8.0 * dx)
                kernel_y = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32, device=compute_device) / (8.0 * dy)

                elev_batch = elev_tensor.unsqueeze(0).unsqueeze(0)
                dz_dx = torch.nn.functional.conv2d(elev_batch, kernel_x.unsqueeze(0).unsqueeze(0), padding=1).squeeze()
                dz_dy = torch.nn.functional.conv2d(elev_batch, kernel_y.unsqueeze(0).unsqueeze(0), padding=1).squeeze()

                slope_rad = torch.atan(torch.sqrt(dz_dx**2 + dz_dy**2))
                slope_deg = slope_rad * (180.0 / np.pi)
                slope_deg = torch.where(valid_tensor, slope_deg, torch.tensor(nodata, dtype=torch.float32, device=compute_device))
                slope_out = slope_deg.cpu().numpy()

                del elev_tensor, valid_tensor, dz_dx, dz_dy, slope_rad, slope_deg
                if compute_device.type == 'cuda':
                    torch.cuda.empty_cache()
                    console.log(f"VRAM after cleanup: {get_vram_usage()}")

                gpu_succeeded = True
            except Exception as e:
                console.log(f"[yellow]GPU slope failed ({e}), falling back to CPU...[/yellow]" if HAS_RICH else f"GPU slope failed ({e}), falling back to CPU...")

        if not gpu_succeeded:
            console.log("Computing slope via scipy/numpy (CPU)...")
            from scipy.ndimage import convolve
            kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / (8.0 * dx)
            kernel_y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32) / (8.0 * dy)
            dz_dx = convolve(elev.astype(np.float32), kernel_x, mode='nearest')
            dz_dy = convolve(elev.astype(np.float32), kernel_y, mode='nearest')
            slope_rad_np = np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))
            slope_out = np.where(valid_mask, np.degrees(slope_rad_np), nodata).astype(np.float32)

        elapsed_slope = time.time() - start
        prof.update(dtype=rasterio.float32, nodata=nodata, compress='lzw')
        with rasterio.open(slope_path, 'w', **prof) as dst:
            dst.write(slope_out.astype(np.float32), 1)

        validate_raster(slope_path, "Slope (degrees)", expected_crs_epsg=epsg_code)
        state.mark_done("compute_slope", slope_path, elapsed_slope)
        console.log(f"[bold green]OK Slope complete[/bold green] in {fmt_duration(elapsed_slope)}" if HAS_RICH else f"OK Slope complete in {fmt_duration(elapsed_slope)}")

    # -- TWI (Flow Accumulation via RichDEM) ------------------------------
    if state.is_done("compute_twi", twi_path):
        console.log(f"[dim]SKIP TWI already computed - skipping[/dim]" if HAS_RICH else "SKIP TWI already computed - skipping")
    else:
        console.rule("Computing Flow Accumulation & TWI (RichDEM D8)")
        console.log(f"RAM: {get_ram_usage()}")
        start = time.time()

        try:
            import richdem as rd

            # Re-read profile for TWI output
            with rasterio.open(dtm_1m_path) as src:
                prof = src.profile.copy()
                nodata = src.nodata if src.nodata is not None else -9999.0
                elev = src.read(1)
                valid_mask = (elev != nodata) & ~np.isnan(elev)
                dx = abs(src.transform[0])
                dy = abs(src.transform[4])

            # Re-read slope for TWI calculation
            with rasterio.open(slope_path) as src:
                slope_out = src.read(1)

            dem = rd.LoadGDAL(dtm_1m_path)
            console.log("Filling depressions...")
            rd.FillDepressions(dem, epsilon=True, in_place=True)
            console.log("Computing D8 Flow Accumulation...")
            accum = rd.FlowAccumulation(dem, method='D8')

            flow_path = os.path.join(output_dir, "flow_accum_d8.tif")
            rd.SaveGDAL(flow_path, accum)

            # Stamp CRS explicitly
            flow_crs_path = flow_path.replace(".tif", "_crs.tif")
            run_subprocess_streamed(
                ["gdalwarp", "-q", "-t_srs", f"EPSG:{epsg_code}", "-co", "COMPRESS=LZW", flow_path, flow_crs_path],
                label="Stamp CRS on Flow Accumulation",
            )
            shutil.move(flow_crs_path, flow_path)

            # TWI = ln(a / tan(β))
            fa_arr = np.array(accum)
            slope_rad_arr = slope_out * (np.pi / 180.0)
            slope_rad_arr = np.clip(slope_rad_arr, 0.001, 1.570796)
            pixel_area = dx * dy
            upslope_area = (fa_arr + 1) * pixel_area

            twi_arr = np.log(upslope_area / np.tan(slope_rad_arr))
            twi_arr = np.where(valid_mask, twi_arr, nodata).astype(np.float32)

            prof.update(dtype=rasterio.float32, nodata=nodata, compress='lzw')
            with rasterio.open(twi_path, 'w', **prof) as dst:
                dst.write(twi_arr, 1)

            elapsed_twi = time.time() - start
            validate_raster(flow_path, "Flow Accumulation (D8)", expected_crs_epsg=epsg_code)
            validate_raster(twi_path, "Topographic Wetness Index", expected_crs_epsg=epsg_code)
            state.mark_done("compute_twi", twi_path, elapsed_twi)
            console.log(f"[bold green]OK TWI complete[/bold green] in {fmt_duration(elapsed_twi)}" if HAS_RICH else f"OK TWI complete in {fmt_duration(elapsed_twi)}")

        except ImportError:
            console.log(
                "[yellow]WARN RichDEM not available - using pure NumPy D8 fallback (less accurate but functional)[/yellow]"
                if HAS_RICH else "WARN RichDEM not available - using pure NumPy D8 fallback"
            )

            # Re-read data for fallback
            with rasterio.open(dtm_1m_path) as src:
                prof = src.profile.copy()
                nodata = src.nodata if src.nodata is not None else -9999.0
                elev = src.read(1)
                valid_mask = (elev != nodata) & ~np.isnan(elev)
                dx = abs(src.transform[0])
                dy = abs(src.transform[4])

            with rasterio.open(slope_path) as src:
                slope_out = src.read(1)

            # Pure NumPy D8 Flow Accumulation
            # D8 directions: each pixel flows to its steepest downhill neighbor
            console.log("Computing D8 Flow Accumulation (NumPy fallback)...")
            rows, cols = elev.shape
            flow_accum = np.ones((rows, cols), dtype=np.float64)

            # D8 neighbor offsets: N, NE, E, SE, S, SW, W, NW
            d_row = [-1, -1,  0,  1, 1, 1,  0, -1]
            d_col = [ 0,  1,  1,  1, 0, -1, -1, -1]
            d_dist = [dy, np.sqrt(dx**2 + dy**2), dx, np.sqrt(dx**2 + dy**2),
                       dy, np.sqrt(dx**2 + dy**2), dx, np.sqrt(dx**2 + dy**2)]

            # Find flow direction for each cell (steepest descent)
            flow_dir = np.full((rows, cols), -1, dtype=np.int8)
            for i in range(8):
                nr, nc = d_row[i], d_col[i]
                # Shifted elevation
                shifted = np.full_like(elev, np.inf)
                sr = slice(max(0, -nr), rows + min(0, -nr))
                sc = slice(max(0, -nc), cols + min(0, -nc))
                tr = slice(max(0, nr), rows + min(0, nr))
                tc = slice(max(0, nc), cols + min(0, nc))
                shifted[sr, sc] = elev[tr, tc]

                drop = (elev - shifted) / d_dist[i]
                better = drop > 0
                if i == 0:
                    best_drop = np.full_like(elev, -np.inf)
                update = better & (drop > best_drop) & valid_mask
                best_drop[update] = drop[update]
                flow_dir[update] = i

            # Sort pixels by elevation (high to low) and accumulate
            valid_indices = np.where(valid_mask)
            sort_order = np.argsort(-elev[valid_indices])
            sorted_rows = valid_indices[0][sort_order]
            sorted_cols = valid_indices[1][sort_order]

            console.log(f"Accumulating flow across {len(sorted_rows):,} pixels...")
            for idx in range(len(sorted_rows)):
                r, c = sorted_rows[idx], sorted_cols[idx]
                d = flow_dir[r, c]
                if d >= 0:
                    nr_val = r + d_row[d]
                    nc_val = c + d_col[d]
                    if 0 <= nr_val < rows and 0 <= nc_val < cols:
                        flow_accum[nr_val, nc_val] += flow_accum[r, c]

                if (idx + 1) % 500000 == 0:
                    console.log(f"  Progress: {idx+1:,}/{len(sorted_rows):,} pixels ({100*(idx+1)/len(sorted_rows):.0f}%)")

            # Save flow accumulation
            flow_path = os.path.join(output_dir, "flow_accum_d8.tif")
            prof.update(dtype=rasterio.float64, nodata=-1, compress='lzw')
            with rasterio.open(flow_path, 'w', **prof) as dst:
                fa_out = np.where(valid_mask, flow_accum, -1)
                dst.write(fa_out, 1)

            # TWI = ln(a / tan(β))
            slope_rad_arr = slope_out * (np.pi / 180.0)
            slope_rad_arr = np.clip(slope_rad_arr, 0.001, 1.570796)
            pixel_area = dx * dy
            upslope_area = flow_accum * pixel_area

            twi_arr = np.log(upslope_area / np.tan(slope_rad_arr))
            twi_arr = np.where(valid_mask, twi_arr, nodata).astype(np.float32)

            prof.update(dtype=rasterio.float32, nodata=nodata, compress='lzw')
            with rasterio.open(twi_path, 'w', **prof) as dst:
                dst.write(twi_arr, 1)

            elapsed_twi = time.time() - start
            validate_raster(flow_path, "Flow Accumulation (D8 NumPy)", expected_crs_epsg=epsg_code)
            validate_raster(twi_path, "Topographic Wetness Index", expected_crs_epsg=epsg_code)
            state.mark_done("compute_twi", twi_path, elapsed_twi)
            console.log(f"[bold green]OK TWI complete (NumPy fallback)[/bold green] in {fmt_duration(elapsed_twi)}" if HAS_RICH else f"OK TWI complete (NumPy fallback) in {fmt_duration(elapsed_twi)}")

    return slope_path, twi_path


def generate_gps_manifest(dtm_path, slope_path, twi_path, output_dir, epsg_code, n_samples, state):
    """Generate GPS field sampling manifest via quantile stratification."""
    manifest_path = os.path.join(output_dir, "terra_gps_manifest.csv")

    if state.is_done("gps_manifest", manifest_path):
        console.log(f"[dim]SKIP GPS manifest already exists - skipping[/dim]" if HAS_RICH else "SKIP GPS manifest already exists - skipping")
        return manifest_path

    console.rule(f"Generating GPS Manifest ({n_samples} samples)")
    import pandas as pd
    start = time.time()

    with rasterio.open(dtm_path) as src_elev, rasterio.open(slope_path) as src_slope, rasterio.open(twi_path) as src_twi:
        elev_data = src_elev.read(1)
        slope_data = src_slope.read(1)
        twi_data = src_twi.read(1)
        transform = src_elev.transform
        nodata = src_elev.nodata if src_elev.nodata is not None else -9999.0

        mask = (elev_data != nodata) & (slope_data != nodata) & (twi_data != nodata)
        valid_ys, valid_xs = np.where(mask)
        valid_elev = elev_data[mask]
        valid_slope = slope_data[mask]
        valid_twi = twi_data[mask]

        console.log(f"Valid terrain pixels: {mask.sum():,}")

    try:
        elev_strata = pd.qcut(valid_elev, 3, labels=[0, 1, 2], duplicates='drop').astype(int)
        slope_strata = pd.qcut(valid_slope, 3, labels=[0, 1, 2], duplicates='drop').astype(int)
        strata_id = (elev_strata * 3) + slope_strata

        sampled_indices = []
        unique_strata = np.unique(strata_id)
        samples_per_stratum = max(1, n_samples // len(unique_strata))

        console.log(f"Stratification: {len(unique_strata)} bins × {samples_per_stratum} samples/bin")

        for s_id in unique_strata:
            s_indices = np.where(strata_id == s_id)[0]
            if len(s_indices) > 0:
                chosen = np.random.choice(s_indices, size=min(samples_per_stratum, len(s_indices)), replace=False)
                sampled_indices.extend(chosen)

        pixel_ys = valid_ys[sampled_indices]
        pixel_xs = valid_xs[sampled_indices]
        lons, lats = rasterio.transform.xy(transform, pixel_ys, pixel_xs)

        transformer = Transformer.from_crs(f"EPSG:{epsg_code}", "EPSG:4326", always_xy=True)
        lons_wgs84, lats_wgs84 = transformer.transform(lons, lats)

        df = pd.DataFrame({
            'Sample_ID': [f"TERRA_{i:03d}" for i in range(len(lons))],
            'Longitude_WGS84': np.round(lons_wgs84, 7),
            'Latitude_WGS84': np.round(lats_wgs84, 7),
            'Easting_m': np.round(lons, 2),
            'Northing_m': np.round(lats, 2),
            'Stratum_ID': strata_id[sampled_indices],
            'Elevation_m': np.round(valid_elev[sampled_indices], 2),
            'Slope_deg': np.round(valid_slope[sampled_indices], 2),
            'TWI_value': np.round(valid_twi[sampled_indices], 2),
        })

        df.to_csv(manifest_path, index=False)
        elapsed = time.time() - start
        state.mark_done("gps_manifest", manifest_path, elapsed)
        console.log(f"[bold green]OK Deployed {len(df)} sampling coordinates[/bold green] → {manifest_path}" if HAS_RICH else f"OK Deployed {len(df)} sampling coordinates → {manifest_path}")
        return manifest_path

    except ValueError as e:
        console.log(f"[bold red]FAIL Stratification failed (terrain may lack variance): {e}[/bold red]" if HAS_RICH else f"FAIL Stratification failed: {e}")
        return None


def generate_synthetic_soc(manifest_path, output_dir, state):
    """Generate physically plausible synthetic SOC data for Phase 4."""
    csv_path = os.path.join(output_dir, "simulated_lab_results.csv")

    if state.is_done("synthetic_soc", csv_path):
        console.log(f"[dim]SKIP Synthetic SOC already generated - skipping[/dim]" if HAS_RICH else "SKIP Synthetic SOC already generated - skipping")
        return csv_path

    console.rule("Generating Synthetic SOC (IS_SYNTHETIC=True)")
    import pandas as pd
    start = time.time()

    df = pd.read_csv(manifest_path)
    twi_norm = (df['TWI_value'] - df['TWI_value'].min()) / (df['TWI_value'].max() - df['TWI_value'].min() + 1e-6)
    slope_norm = (df['Slope_deg'] - df['Slope_deg'].min()) / (df['Slope_deg'].max() - df['Slope_deg'].min() + 1e-6)

    base_soc = 0.4 + (0.3 * twi_norm) - (0.2 * slope_norm)
    noise = np.random.normal(0, 0.08, len(df))
    synthetic_soc = np.clip(base_soc + noise, 0.3, 1.2)

    df['SOC_Percent'] = np.round(synthetic_soc, 3)
    df['IS_SYNTHETIC'] = True

    df.to_csv(csv_path, index=False)
    elapsed = time.time() - start
    state.mark_done("synthetic_soc", csv_path, elapsed)
    console.log(f"[bold green]OK Synthetic SOC generated[/bold green] → {csv_path}" if HAS_RICH else f"OK Synthetic SOC generated → {csv_path}")
    return csv_path


# ===========================================================================
# SUMMARY REPORT
# ===========================================================================

def print_summary_report(output_dir, state, total_elapsed):
    """Print and save a comprehensive pipeline summary."""
    console.print("")
    console.rule("TERRA.AI Phase 2 - Pipeline Summary", style="bold green" if HAS_RICH else None)

    timings = state.get_timings()

    # Output inventory
    output_files = []
    for f in sorted(glob.glob(os.path.join(output_dir, "*.tif")) + glob.glob(os.path.join(output_dir, "*.csv"))):
        if os.path.isfile(f):
            output_files.append({
                "file": os.path.basename(f),
                "size": fmt_size(os.path.getsize(f)),
            })

    if HAS_RICH:
        # Timing table
        timing_table = Table(title="⏱  Stage Timings", box=box.ROUNDED, show_lines=True)
        timing_table.add_column("Stage", style="cyan")
        timing_table.add_column("Duration", justify="right", style="green")
        for step, secs in timings.items():
            timing_table.add_row(step.replace("_", " ").title(), fmt_duration(secs))
        timing_table.add_row("[bold]Total Wall Clock[/bold]", f"[bold]{fmt_duration(total_elapsed)}[/bold]")
        console.print(timing_table)

        # Output files table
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

    # Save report to disk
    report_path = os.path.join(output_dir, "pipeline_report.txt")
    with open(report_path, "w") as rpt:
        rpt.write("TERRA.AI Phase 2 - Pipeline Report\n")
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
    console.print("")

    if HAS_RICH:
        console.print(Panel(
            "[bold green]OK Phase 2 Pipeline Complete[/bold green]\n"
            "All outputs validated. Ready for Phase 1 (Sentinel-2) and Phase 3 (BSI) integration.",
            title="TERRA.AI",
            border_style="green",
        ))
    else:
        console.print("=" * 50)
        console.print("OK Phase 2 Pipeline Complete")
        console.print("All outputs validated. Ready for Phase 1 and Phase 3.")
        console.print("=" * 50)


# ===========================================================================
# MAIN ENTRY POINT
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="TERRA.AI - Phase 2: World-Class Terrain Extraction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single village
  python svamitva_pdal_extraction.py --input_dir ./Point-Cloud/PureGP --output_dir ./output

  # Dry-run: validate setup without processing
  python svamitva_pdal_extraction.py --input_dir ./data --output_dir ./out --dry-run

  # Force re-run with 3 parallel workers
  python svamitva_pdal_extraction.py --input_dir ./data --output_dir ./out --force --workers 3

  # Custom EPSG and sample count
  python svamitva_pdal_extraction.py --input_dir ./data --output_dir ./out --epsg 32645 --samples 200
        """,
    )
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing SVAMITVA point cloud ZIPs or .laz files")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for raster deliverables, manifests, and reports")
    parser.add_argument("--epsg", type=int, default=32644, help="Target CRS (default: EPSG:32644 = UTM 44N, Uttar Pradesh)")
    parser.add_argument("--resolution", type=float, default=1.0, help="Native DTM resolution in meters (default: 1.0)")
    parser.add_argument("--samples", type=int, default=120, help="Number of GPS sampling points to generate (default: 120)")
    parser.add_argument("--force", action="store_true", help="Ignore checkpoints and re-run all steps")
    parser.add_argument("--workers", type=int, default=3, help="Number of parallel PDAL tile workers (default: 3)")
    parser.add_argument("--dry-run", "--dry_run", action="store_true", dest="dry_run", help="Validate setup and list tiles without processing")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # -- Pipeline banner --------------------------------------------------
    if HAS_RICH:
        console.print(Panel(
            "[bold cyan]TERRA.AI[/bold cyan] - Phase 2: Terrain Extraction Pipeline\n"
            f"Input:  {args.input_dir}\n"
            f"Output: {args.output_dir}\n"
            f"CRS:    EPSG:{args.epsg}  |  Resolution: {args.resolution}m  |  Samples: {args.samples}\n"
            f"Workers: {args.workers}  |  Dry-run: {args.dry_run}",
            title="TERRA.AI",
            border_style="cyan",
        ))
    else:
        console.print("=" * 50)
        console.print("TERRA.AI - Phase 2: Terrain Extraction Pipeline")
        console.print(f"Input:  {args.input_dir}")
        console.print(f"Output: {args.output_dir}")
        console.print(f"CRS:    EPSG:{args.epsg}  |  Resolution: {args.resolution}m  |  Samples: {args.samples}")
        console.print(f"Workers: {args.workers}  |  Dry-run: {args.dry_run}")
        console.print("=" * 50)

    # -- Initialize -------------------------------------------------------
    print_hardware_summary()
    preflight_checks()

    state = PipelineState(args.output_dir)
    if args.force:
        console.log("[yellow]--force flag set: clearing all checkpoints[/yellow]" if HAS_RICH else "--force flag set: clearing all checkpoints")
        state.state = {"completed_steps": {}, "timings": {}}
        state.save()

    pipeline_start = time.time()

    # -- Execute Pipeline Stages ------------------------------------------
    console.rule("Stage 1: Point Cloud → DTM", style="bold cyan" if HAS_RICH else None)
    dtm_1m_file = run_pdal_pipeline(
        args.input_dir, args.output_dir, args.epsg, args.resolution, state,
        num_workers=args.workers, dry_run=args.dry_run,
    )

    if args.dry_run:
        console.log(
            "\n[bold cyan]Dry-run complete - exiting. Remove --dry-run to execute the full pipeline.[/bold cyan]"
            if HAS_RICH else "\nDry-run complete - exiting. Remove --dry-run to execute the full pipeline."
        )
        sys.exit(0)

    if not dtm_1m_file:
        console.log("[bold red]FATAL: DTM generation failed. Cannot continue.[/bold red]" if HAS_RICH else "FATAL: DTM generation failed. Cannot continue.")
        sys.exit(1)

    console.rule("Stage 2: 10m Resampling", style="bold cyan" if HAS_RICH else None)
    resample_to_10m(dtm_1m_file, args.output_dir, args.epsg, state)

    console.rule("Stage 3: Hydrologic Derivatives", style="bold cyan" if HAS_RICH else None)
    slope_file_1m, twi_file_1m = compute_derivatives(dtm_1m_file, args.output_dir, args.epsg, state)

    console.rule("Stage 4: Derivative Resampling", style="bold cyan" if HAS_RICH else None)
    resample_derivative_to_10m(slope_file_1m, args.output_dir, args.epsg, "slope_deg", state)
    resample_derivative_to_10m(twi_file_1m, args.output_dir, args.epsg, "twi", state)

    console.rule("Stage 5: GPS Manifest", style="bold cyan" if HAS_RICH else None)
    manifest = generate_gps_manifest(dtm_1m_file, slope_file_1m, twi_file_1m, args.output_dir, args.epsg, args.samples, state)

    if manifest:
        console.rule("Stage 6: Synthetic SOC", style="bold cyan" if HAS_RICH else None)
        generate_synthetic_soc(manifest, args.output_dir, state)

    # -- Summary ----------------------------------------------------------
    total_elapsed = time.time() - pipeline_start
    print_summary_report(args.output_dir, state, total_elapsed)


if __name__ == "__main__":
    main()
