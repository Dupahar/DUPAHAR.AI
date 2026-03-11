<#
.SYNOPSIS
    TERRA.AI Master Orchestrator — World-Class Pipeline Controller
    
.DESCRIPTION
    Production-grade master script that orchestrates all 6 TERRA.AI pipeline phases:
    
      Phase 2: Terrain Extraction    → Phase2_Terrain/
      Phase 1: Cropland Extraction   → Phase1_Cropland/
      Phase 3: Bare Soil Index       → Phase3_BSI/
      Phase 4: QRF Model Training    → Phase4_QRF/
      Phase 5: SOC Prediction Map    → Phase5_SOC/
      Phase 6: VM0042 Export         → Phase6_VM0042/
    
    Features:
      • Per-phase isolated output subfolders
      • Shared data bus (_shared/) for cross-phase file exchange
      • Per-run timestamped log file + real-time CLI output
      • Master checkpoint JSON for inter-phase resume
      • Output validation after each phase (expected files check)
      • Intra-phase checkpoints (each Python script manages its own)
      • Phase timing + overall wall-clock timing
      • Rich CLI with color-coded banners and status

.PARAMETER Force
    Clear ALL checkpoints (master + per-phase) and re-run everything.
.PARAMETER SkipSetup
    Skip environment setup (miniforge, conda, PyTorch).
.PARAMETER DryRun
    Run all phases in dry-run mode (validate without processing).
.PARAMETER SkipDryRun
    Skip the automatic pre-flight dry-run for Phase 2.
.PARAMETER SkipPhase1
    Skip Phase 1 (Cropland Extraction).
.PARAMETER SkipPhase3
    Skip Phase 3 (Bare Soil Index).
.PARAMETER SkipPhase4
    Skip Phase 4 (QRF Training).
.PARAMETER SkipPhase5
    Skip Phase 5 (SOC Prediction).
.PARAMETER SkipPhase6
    Skip Phase 6 (VM0042 Export).
.PARAMETER Resume
    Resume from last successful phase (reads master checkpoint).

.EXAMPLE
    # Full pipeline — one click
    .\run_terra.ps1

    # Dry-run everything first
    .\run_terra.ps1 -DryRun

    # Resume after a crash
    .\run_terra.ps1 -Resume -SkipSetup

    # Force re-run phase 4+ only
    .\run_terra.ps1 -SkipSetup -SkipPhase1 -SkipPhase3 -Force
#>

param(
    [switch]$Force,
    [switch]$SkipSetup,
    [switch]$DryRun,
    [switch]$SkipDryRun,
    [switch]$SkipPhase1,
    [switch]$SkipPhase3,
    [switch]$SkipPhase4,
    [switch]$SkipPhase5,
    [switch]$SkipPhase6,
    [switch]$Resume
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION — Edit these for your workstation
# ═══════════════════════════════════════════════════════════════════════════

$INPUT_DIR = "E:\Dupahar_Consultancy\DSM\Point-Cloud"
$OUTPUT_ROOT = "E:\Dupahar_Consultancy\DSM\Output"
$EPSG = 32644           # UTM 44N (Uttar Pradesh)
$RESOLUTION = 1.0             # DTM resolution (meters)
$SAMPLES = 120             # GPS sampling points
$WORKERS = 3               # Parallel PDAL workers
$TREES = 300             # QRF tree count
$BULK_DENSITY = 1.3             # Soil bulk density g/cm³
$DEPTH_CM = 30              # Sampling depth cm
$PROJECT_NAME = "TERRA.AI Carbon Project"
$PROJECT_ID = "TERRA-001"
$ENV_NAME = "terra"

# ═══════════════════════════════════════════════════════════════════════════
# DERIVED PATHS — Do not edit
# ═══════════════════════════════════════════════════════════════════════════

$SCRIPT_DIR = "E:\Dupahar_Consultancy\DSM"
$PHASE2_SCRIPT = Join-Path $SCRIPT_DIR "svamitva_pdal_extraction.py"
$PHASE1_SCRIPT = Join-Path $SCRIPT_DIR "terra_phase1_gee_cropland.py"
$PHASE3_SCRIPT = Join-Path $SCRIPT_DIR "terra_phase3_bare_soil.py"
$PHASE4_SCRIPT = Join-Path $SCRIPT_DIR "terra_phase4_qrf_training.py"
$PHASE5_SCRIPT = Join-Path $SCRIPT_DIR "terra_phase5_soc_prediction.py"
$PHASE6_SCRIPT = Join-Path $SCRIPT_DIR "terra_phase6_vm0042_export.py"

# Phase output subfolders
$DIR_P2 = Join-Path $OUTPUT_ROOT "Phase2_Terrain"
$DIR_P1 = Join-Path $OUTPUT_ROOT "Phase1_Cropland"
$DIR_P3 = Join-Path $OUTPUT_ROOT "Phase3_BSI"
$DIR_P4 = Join-Path $OUTPUT_ROOT "Phase4_QRF"
$DIR_P5 = Join-Path $OUTPUT_ROOT "Phase5_SOC"
$DIR_P6 = Join-Path $OUTPUT_ROOT "Phase6_VM0042"
$DIR_SHARED = Join-Path $OUTPUT_ROOT "_shared"
$DIR_LOGS = Join-Path $OUTPUT_ROOT "_logs"
$MASTER_STATE = Join-Path $OUTPUT_ROOT "_master_state.json"

# Lab CSV and model paths (resolved after Phase 2 and Phase 4)
$LAB_CSV = Join-Path $DIR_SHARED "simulated_lab_results.csv"
$QRF_MODEL = Join-Path $DIR_SHARED "terra_qrf_model.joblib"

$ErrorActionPreference = "Stop"

# ═══════════════════════════════════════════════════════════════════════════
# LOGGING SYSTEM
# ═══════════════════════════════════════════════════════════════════════════

$TIMESTAMP = Get-Date -Format "yyyyMMdd_HHmmss"
$LOG_FILE = $null  # Initialized after dirs created

function Initialize-Logging {
    New-Item -ItemType Directory -Path $DIR_LOGS -Force | Out-Null
    $script:LOG_FILE = Join-Path $DIR_LOGS "run_${TIMESTAMP}.log"

    # Write log header
    $header = @"
═══════════════════════════════════════════════════════════════
TERRA.AI Pipeline Run Log
Started: $(Get-Date -Format "yyyy-MM-dd HH:mm:ss")
Machine: $env:COMPUTERNAME
User:    $env:USERNAME
═══════════════════════════════════════════════════════════════
Configuration:
  Input:       $INPUT_DIR
  Output Root: $OUTPUT_ROOT
  EPSG:        $EPSG
  Resolution:  ${RESOLUTION}m
  Workers:     $WORKERS
  Trees:       $TREES
  Force:       $Force
  DryRun:      $DryRun
  Resume:      $Resume
═══════════════════════════════════════════════════════════════

"@
    $header | Out-File -FilePath $script:LOG_FILE -Encoding UTF8
}

function Write-Log {
    param(
        [string]$Message,
        [string]$Level = "INFO",    # INFO, WARN, ERROR, OK, PHASE, SKIP
        [switch]$NoNewline
    )
    $ts = Get-Date -Format "HH:mm:ss"
    $logLine = "[$ts] [$Level] $Message"

    # CLI output with colors
    $color = switch ($Level) {
        "OK" { "Green" }
        "WARN" { "Yellow" }
        "ERROR" { "Red" }
        "PHASE" { "Cyan" }
        "SKIP" { "DarkGray" }
        default { "White" }
    }
    
    if ($NoNewline) {
        Write-Host "  $Message" -ForegroundColor $color -NoNewline
    }
    else {
        Write-Host "  $Message" -ForegroundColor $color
    }

    # File output (always)
    if ($script:LOG_FILE) {
        $logLine | Out-File -FilePath $script:LOG_FILE -Append -Encoding UTF8
    }
}

function Write-PhaseBanner {
    param([string]$PhaseNum, [string]$PhaseTitle, [string]$OutputDir)
    $banner = @"

  ╔═══════════════════════════════════════════════════════════╗
  ║  Phase ${PhaseNum}: $($PhaseTitle.PadRight(49))║
  ║  Output → $($OutputDir.PadRight(48))║
  ╚═══════════════════════════════════════════════════════════╝
"@
    Write-Host $banner -ForegroundColor Cyan
    if ($script:LOG_FILE) {
        $banner | Out-File -FilePath $script:LOG_FILE -Append -Encoding UTF8
    }
}


# ═══════════════════════════════════════════════════════════════════════════
# MASTER CHECKPOINT SYSTEM (inter-phase resume)
# ═══════════════════════════════════════════════════════════════════════════

function Get-MasterState {
    if (Test-Path $MASTER_STATE) {
        try {
            return Get-Content $MASTER_STATE -Raw | ConvertFrom-Json
        }
        catch {
            return @{ completed_phases = @(); timings = @{}; last_run = "" }
        }
    }
    return @{ completed_phases = @(); timings = @{}; last_run = "" }
}

function Save-MasterState {
    param($State)
    $State.last_run = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $State | ConvertTo-Json -Depth 5 | Out-File $MASTER_STATE -Encoding UTF8
}

function Test-PhaseCompleted {
    param([string]$PhaseName, $State)
    return ($State.completed_phases -contains $PhaseName)
}

function Set-PhaseCompleted {
    param([string]$PhaseName, [double]$ElapsedSec, $State)
    if ($State.completed_phases -notcontains $PhaseName) {
        $State.completed_phases += $PhaseName
    }
    # Use Add-Member to handle both PSObject and hashtable
    if ($State.timings -is [hashtable]) {
        $State.timings[$PhaseName] = [math]::Round($ElapsedSec, 1)
    }
    else {
        $State.timings | Add-Member -NotePropertyName $PhaseName -NotePropertyValue ([math]::Round($ElapsedSec, 1)) -Force
    }
}


# ═══════════════════════════════════════════════════════════════════════════
# OUTPUT VALIDATION
# ═══════════════════════════════════════════════════════════════════════════

function Test-PhaseOutputs {
    param(
        [string]$PhaseName,
        [string]$OutputDir,
        [string[]]$RequiredFiles,
        [string[]]$OptionalFiles = @()
    )

    Write-Log "Validating $PhaseName outputs..." "INFO"
    $allPresent = $true
    $found = 0
    $missing = 0

    foreach ($file in $RequiredFiles) {
        $path = Join-Path $OutputDir $file
        if (Test-Path $path) {
            $size = (Get-Item $path).Length
            $sizeStr = if ($size -gt 1MB) { "{0:N1} MB" -f ($size / 1MB) }
            elseif ($size -gt 1KB) { "{0:N1} KB" -f ($size / 1KB) }
            else { "$size B" }
            Write-Log "  ✓ $file ($sizeStr)" "OK"
            $found++
        }
        else {
            Write-Log "  ✗ $file — MISSING (required)" "ERROR"
            $allPresent = $false
            $missing++
        }
    }

    foreach ($file in $OptionalFiles) {
        $path = Join-Path $OutputDir $file
        if (Test-Path $path) {
            $size = (Get-Item $path).Length
            $sizeStr = if ($size -gt 1MB) { "{0:N1} MB" -f ($size / 1MB) }
            elseif ($size -gt 1KB) { "{0:N1} KB" -f ($size / 1KB) }
            else { "$size B" }
            Write-Log "  ✓ $file ($sizeStr) [optional]" "OK"
            $found++
        }
        else {
            Write-Log "  ○ $file — not found [optional]" "SKIP"
        }
    }

    Write-Log "Validation: $found found, $missing missing required" $(if ($allPresent) { "OK" } else { "ERROR" })
    return $allPresent
}

function Copy-ToShared {
    param(
        [string]$SourceDir,
        [string[]]$FileNames
    )
    foreach ($file in $FileNames) {
        $src = Join-Path $SourceDir $file
        if (Test-Path $src) {
            $dst = Join-Path $DIR_SHARED $file
            Copy-Item -Path $src -Destination $dst -Force
            Write-Log "  → _shared/$file" "INFO"
        }
    }
}


# ═══════════════════════════════════════════════════════════════════════════
# ENVIRONMENT SETUP
# ═══════════════════════════════════════════════════════════════════════════

function Get-CondaExe {
    if ($env:CONDA_EXE -and (Test-Path $env:CONDA_EXE)) { return $env:CONDA_EXE }
    foreach ($base in @(
            (Join-Path $env:USERPROFILE "miniforge3"),
            (Join-Path $env:USERPROFILE "miniconda3"),
            (Join-Path $env:USERPROFILE "anaconda3")
        )) {
        $exe = Join-Path $base "Scripts\conda.exe"
        if (Test-Path $exe) { return $exe }
    }
    return "conda.exe"
}

function Get-EnvPython {
    $condaExe = Get-CondaExe
    $base = Split-Path (Split-Path $condaExe)
    $pyExe = Join-Path $base "envs\$ENV_NAME\python.exe"
    if (Test-Path $pyExe) { return $pyExe }
    return $null
}

function Test-CondaInstalled {
    try { $null = Get-Command conda -ErrorAction Stop; return $true }
    catch { return $false }
}

function Install-Miniforge {
    Write-Log "Checking for conda..." "PHASE"
    if (Test-CondaInstalled) {
        Write-Log "conda found: $(conda --version)" "OK"
        return
    }

    Write-Log "conda not found. Installing Miniforge..." "WARN"
    $installerUrl = "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe"
    $installerPath = Join-Path $env:TEMP "Miniforge3-Windows-x86_64.exe"

    Write-Log "Downloading Miniforge..." "INFO"
    Invoke-WebRequest -Uri $installerUrl -OutFile $installerPath -UseBasicParsing

    Write-Log "Installing Miniforge (silent)..." "INFO"
    $installDir = Join-Path $env:USERPROFILE "miniforge3"
    Start-Process -FilePath $installerPath `
        -ArgumentList "/InstallationType=JustMe", "/RegisterPython=0", "/AddToPath=1", "/S", "/D=$installDir" `
        -Wait -NoNewWindow

    $condaBin = Join-Path $installDir "Scripts"
    $env:PATH = "$condaBin;$installDir;$env:PATH"
    $env:CONDA_EXE = Join-Path $condaBin "conda.exe"
    & (Join-Path $condaBin "conda.exe") init powershell

    if (Test-CondaInstalled) {
        Write-Log "Miniforge installed successfully!" "OK"
    }
    else {
        Write-Log "Miniforge install failed. Install manually from:" "ERROR"
        Write-Log "  https://github.com/conda-forge/miniforge/releases/latest" "ERROR"
        exit 1
    }
}

function New-TerraEnvironment {
    Write-Log "Setting up '$ENV_NAME' conda environment..." "PHASE"
    $condaExe = Get-CondaExe

    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $envList = & $condaExe env list 2>&1; $ErrorActionPreference = $prev

    if ($envList -match "\b$ENV_NAME\b") {
        $base = Split-Path (Split-Path $condaExe)
        $pyExe = Join-Path $base "envs\$ENV_NAME\python.exe"
        
        $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
        & $pyExe -c "import pdal; import rasterio" 2>&1 | Out-Null; $pkgsOk = ($LASTEXITCODE -eq 0)
        $ErrorActionPreference = $prev

        if ($pkgsOk) {
            Write-Log "PDAL and GDAL verified (via Python imports)" "OK"
            return
        }
        Write-Log "Environment incomplete. Rebuilding..." "WARN"
        $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
        & $condaExe env remove -n $ENV_NAME -y 2>&1 | Out-Null; $ErrorActionPreference = $prev
    }

    Write-Log "Creating environment (may take 5-10 min on first run)..." "INFO"
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $condaExe create -n $ENV_NAME `
        python=3.11 pdal python-pdal gdal rasterio pyproj richdem `
        numpy=1.26.4 pandas scipy psutil rich scikit-learn joblib matplotlib `
        -c conda-forge -y
    $createExit = $LASTEXITCODE; $ErrorActionPreference = $prev

    if ($createExit -ne 0) { Write-Log "Environment creation failed!" "ERROR"; exit 1 }
    Write-Log "Conda environment created" "OK"
}

function Install-PyTorch {
    Write-Log "Checking PyTorch..." "PHASE"
    $pyExe = Get-EnvPython
    if (-not $pyExe) { Write-Log "python.exe not found. Skipping PyTorch." "WARN"; return }

    $env:KMP_DUPLICATE_LIB_OK = "TRUE"
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $torchCheck = & $pyExe -c "import torch; print(torch.cuda.is_available())" 2>&1
    $torchExit = $LASTEXITCODE; $ErrorActionPreference = $prev

    if ($torchExit -eq 0) {
        $cudaState = if ($torchCheck -match "True") { "CUDA" } else { "CPU-only" }
        Write-Log "PyTorch already installed ($cudaState)" "OK"
        return
    }

    Write-Log "Installing PyTorch 2.3.1 (CUDA 11.8)..." "INFO"
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $pyExe -m pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu118
    $pipExit = $LASTEXITCODE; $ErrorActionPreference = $prev

    if ($pipExit -ne 0) { Write-Log "PyTorch CUDA failed. CPU fallback will be used." "WARN" }
    else { Write-Log "PyTorch with CUDA installed" "OK" }
}

function Install-EarthEngine {
    Write-Log "Checking Google Earth Engine API..." "PHASE"
    $pyExe = Get-EnvPython
    if (-not $pyExe) { Write-Log "python.exe not found. Skipping GEE." "WARN"; return }

    # Check if earthengine-api is installed
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $pyExe -c "import ee; print('installed')" 2>&1 | Out-Null
    $geeExit = $LASTEXITCODE; $ErrorActionPreference = $prev

    if ($geeExit -ne 0) {
        Write-Log "Installing earthengine-api..." "INFO"
        $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
        & $pyExe -m pip install earthengine-api
        $pipExit = $LASTEXITCODE; $ErrorActionPreference = $prev

        if ($pipExit -ne 0) {
            Write-Log "earthengine-api install failed." "WARN"
            Write-Log "Pipeline will use offline fallback (terrain-based proxies)." "WARN"
            return
        }
        Write-Log "earthengine-api installed" "OK"
    }
    else {
        Write-Log "earthengine-api already installed" "OK"
    }

    # Check if authenticated
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $pyExe -c "import ee; ee.Initialize(); print('authenticated')" 2>&1 | Out-Null
    $authExit = $LASTEXITCODE; $ErrorActionPreference = $prev

    if ($authExit -eq 0) {
        Write-Log "GEE authenticated -- Sentinel-2 data available" "OK"
    }
    else {
        Write-Log "GEE not authenticated. Run 'earthengine authenticate' for real Sentinel-2 data." "WARN"
        Write-Log "Pipeline will use offline terrain-based proxies until authenticated." "WARN"
    }
}


# ═══════════════════════════════════════════════════════════════════════════
# PHASE RUNNER
# ═══════════════════════════════════════════════════════════════════════════

function Invoke-Phase {
    <#
    .DESCRIPTION
        Runs a single pipeline phase with logging, timing, validation, and
        shared-file propagation. Returns $true on success, $false on failure.
    #>
    param(
        [string]$PhaseKey,           # e.g. "phase2"
        [string]$PhaseLabel,         # e.g. "Terrain Extraction"
        [string]$PhaseNum,           # e.g. "2"
        [string]$OutputDir,          # Phase's own output folder
        [string[]]$ScriptArgs,       # Full argument list for python
        [string[]]$RequiredOutputs,  # Files that MUST exist after this phase
        [string[]]$OptionalOutputs = @(),
        [string[]]$ShareFiles = @(), # Files to copy to _shared/ after success
        [switch]$Critical,           # If true, pipeline aborts on failure
        $MasterState
    )

    # Resume check
    if ($Resume -and (Test-PhaseCompleted $PhaseKey $MasterState) -and -not $Force) {
        Write-Log "Phase $PhaseNum [$PhaseLabel] — already completed (resume mode)" "SKIP"
        # Still ensure shared files exist
        Copy-ToShared -SourceDir $OutputDir -FileNames $ShareFiles
        return $true
    }

    Write-PhaseBanner $PhaseNum $PhaseLabel $OutputDir
    Write-Log "Starting Phase ${PhaseNum}: $PhaseLabel" "PHASE"

    New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null

    $pyExe = Get-EnvPython
    $phaseStart = Get-Date

    # Run the Python script, capturing output to both CLI and log
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    
    if ($script:LOG_FILE) {
        & $pyExe @ScriptArgs 2>&1 | ForEach-Object {
            $line = $_.ToString()
            Write-Host "    $line"
            $line | Out-File -FilePath $script:LOG_FILE -Append -Encoding UTF8
        }
    }
    else {
        & $pyExe @ScriptArgs 2>&1 | ForEach-Object { Write-Host "    $_" }
    }
    
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $prev

    $elapsed = ((Get-Date) - $phaseStart).TotalSeconds
    $elapsedStr = [timespan]::FromSeconds([int]$elapsed).ToString("hh\:mm\:ss")

    if ($exitCode -eq 0) {
        Write-Log "Phase $PhaseNum completed in $elapsedStr" "OK"

        # Validate outputs
        $valid = Test-PhaseOutputs -PhaseName "Phase $PhaseNum" -OutputDir $OutputDir `
            -RequiredFiles $RequiredOutputs -OptionalFiles $OptionalOutputs

        if ($valid -or $DryRun) {
            # Copy outputs to shared directory
            if ($ShareFiles.Count -gt 0) {
                Write-Log "Propagating outputs to _shared/..." "INFO"
                Copy-ToShared -SourceDir $OutputDir -FileNames $ShareFiles
            }

            Set-PhaseCompleted $PhaseKey $elapsed $MasterState
            Save-MasterState $MasterState
            Write-Log "Phase $PhaseNum checkpoint saved ✓" "OK"
            return $true
        }
        else {
            Write-Log "Phase $PhaseNum outputs INCOMPLETE — not marking as done" "WARN"
            return (-not $Critical)
        }
    }
    else {
        Write-Log "Phase $PhaseNum FAILED (exit code $exitCode) after $elapsedStr" "ERROR"
        Write-Log "Check log: $($script:LOG_FILE)" "ERROR"
        if ($Critical) {
            Write-Log "CRITICAL phase failed — pipeline cannot continue." "ERROR"
        }
        return $false
    }
}


# ═══════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

function Start-Pipeline {
    # ── Create directory structure ──
    foreach ($dir in @($OUTPUT_ROOT, $DIR_P2, $DIR_P1, $DIR_P3, $DIR_P4, $DIR_P5, $DIR_P6, $DIR_SHARED, $DIR_LOGS)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }

    Initialize-Logging

    # ── Banner ──
    $banner = @"

  ╔═══════════════════════════════════════════════════════════════╗
  ║                                                               ║
  ║          🌍  TERRA.AI — Master Pipeline Orchestrator           ║
  ║                                                               ║
  ║    Phase 2 → Phase 1 → Phase 3 → Phase 4 → Phase 5 → Phase 6 ║
  ║                                                               ║
  ╚═══════════════════════════════════════════════════════════════╝

"@
    Write-Host $banner -ForegroundColor Cyan
    $banner | Out-File -FilePath $script:LOG_FILE -Append -Encoding UTF8

    Write-Log "Input:       $INPUT_DIR" "INFO"
    Write-Log "Output Root: $OUTPUT_ROOT" "INFO"
    Write-Log "EPSG:        $EPSG" "INFO"
    Write-Log "Resolution:  ${RESOLUTION}m  |  Workers: $WORKERS  |  Trees: $TREES" "INFO"
    Write-Log "Force: $Force  |  DryRun: $DryRun  |  Resume: $Resume" "INFO"
    Write-Log "Log file:    $($script:LOG_FILE)" "INFO"
    Write-Log "" "INFO"

    # ── Setup Python environment ──
    $env:KMP_DUPLICATE_LIB_OK = "TRUE"
    $env:PYTHONIOENCODING = "utf-8"
    $env:PYTHONUTF8 = "1"
    $pyExe = Get-EnvPython
    if (-not $pyExe) {
        Write-Log "Cannot find python.exe in '$ENV_NAME' env. Aborting." "ERROR"
        exit 1
    }
    Write-Log "Python: $pyExe" "OK"

    # GPU/CUDA detection
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $gpuCheck = & $pyExe -c "import torch; print(f'{torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1073741824:.1f} GB') if torch.cuda.is_available() else print('No CUDA GPU')" 2>&1
    $gpuExit = $LASTEXITCODE; $ErrorActionPreference = $prev
    if ($gpuExit -eq 0) { Write-Log "GPU: $gpuCheck" "OK" }
    else { Write-Log "GPU: No CUDA GPU detected (CPU-only mode)" "INFO" }

    # ── Estimated Time of Completion ──
    Write-Log "" "INFO"
    Write-Log "Estimated Phase Durations (based on typical SVAMITVA datasets):" "PHASE"
    $estimates = @(
        @{ Phase = "Phase 2"; Name = "Terrain Extraction"; Est = "15-45 min"; Notes = "Depends on tile count" },
        @{ Phase = "Phase 1"; Name = "Cropland (offline)"; Est = "1-3 min"; Notes = "DTM-based heuristic" },
        @{ Phase = "Phase 3"; Name = "Bare Soil Index"; Est = "1-3 min"; Notes = "Terrain proxy" },
        @{ Phase = "Phase 4"; Name = "QRF Training"; Est = "2-10 min"; Notes = "$TREES trees, 16 cores" },
        @{ Phase = "Phase 5"; Name = "SOC Prediction"; Est = "3-15 min"; Notes = "Tiled, GPU if available" },
        @{ Phase = "Phase 6"; Name = "VM0042 Export"; Est = "< 1 min"; Notes = "Report + packaging" }
    )
    foreach ($e in $estimates) {
        $line = "  {0,-10} {1,-22} {2,-12} ({3})" -f $e.Phase, $e.Name, $e.Est, $e.Notes
        Write-Log $line "INFO"
    }
    Write-Log "  ────────────────────────────────────────────" "INFO"
    Write-Log "  Total estimated: 25-75 min (first run), <5 min (resume)" "INFO"
    Write-Log "" "INFO"

    # Ensure PDAL/GDAL are on PATH
    $envRoot = Split-Path $pyExe
    $envScripts = Join-Path $envRoot "Scripts"
    $envLibBin = Join-Path $envRoot "Library\bin"
    $env:PATH = "$envScripts;$envLibBin;$env:PATH"
    
    # Set GDAL/PROJ environment variables to prevent warning
    $env:GDAL_DATA = Join-Path $envRoot "Library\share\gdal"
    $env:PROJ_LIB = Join-Path $envRoot "Library\share\proj"

    # ── Load/create master state ──
    $state = Get-MasterState
    if ($Force) {
        Write-Log "Force mode: clearing ALL checkpoints" "WARN"
        $state = @{ completed_phases = @(); timings = @{}; last_run = "" }
        Save-MasterState $state
    }

    $forceFlag = if ($Force) { @("--force") } else { @() }
    $dryFlag = if ($DryRun) { @("--dry-run") } else { @() }

    $pipelineStart = Get-Date

    # ══════════════════════════════════════════════════════════════════
    # PHASE 2: Terrain Extraction (PDAL → DTM → Slope → TWI → GPS)
    # ══════════════════════════════════════════════════════════════════
    $p2ok = Invoke-Phase `
        -PhaseKey "phase2" `
        -PhaseLabel "Terrain Extraction (PDAL → DTM → Derivatives)" `
        -PhaseNum "2" `
        -OutputDir $DIR_P2 `
        -ScriptArgs (@($PHASE2_SCRIPT,
            "--input_dir", $INPUT_DIR,
            "--output_dir", $DIR_P2,
            "--epsg", $EPSG,
            "--resolution", $RESOLUTION,
            "--samples", $SAMPLES,
            "--workers", $WORKERS
        ) + $forceFlag + $dryFlag) `
        -RequiredOutputs @("dtm_1m.tif", "dtm_10m.tif", "slope_deg.tif", "twi.tif") `
        -OptionalOutputs @("slope_deg_10m.tif", "twi_10m.tif", "flow_accum_d8.tif",
        "terra_gps_manifest.csv", "simulated_lab_results.csv",
        "pipeline_report.txt") `
        -ShareFiles @("dtm_1m.tif", "dtm_10m.tif", "slope_deg.tif", "slope_deg_10m.tif",
        "twi.tif", "twi_10m.tif", "flow_accum_d8.tif",
        "terra_gps_manifest.csv", "simulated_lab_results.csv") `
        -Critical `
        -MasterState $state

    if (-not $p2ok -and -not $DryRun) {
        Write-Log "Phase 2 failed — downstream phases cannot run." "ERROR"
        Write-FinalSummary $state $pipelineStart
        exit 1
    }
    if ($DryRun -and -not $Resume) {
        Write-Log "" "INFO"
        Write-Log "Dry-run mode — pipeline validation complete." "OK"
        Write-FinalSummary $state $pipelineStart
        return
    }

    # ══════════════════════════════════════════════════════════════════
    # PHASE 1: Sentinel-2 Cropland Extraction
    # ══════════════════════════════════════════════════════════════════
    if (-not $SkipPhase1) {
        Invoke-Phase `
            -PhaseKey "phase1" `
            -PhaseLabel "Sentinel-2 Cropland Extraction" `
            -PhaseNum "1" `
            -OutputDir $DIR_P1 `
            -ScriptArgs (@($PHASE1_SCRIPT,
                "--phase2_dir", $DIR_SHARED,
                "--output_dir", $DIR_P1,
                "--epsg", $EPSG
            ) + $forceFlag + $dryFlag) `
            -RequiredOutputs @("cropland_mask_10m.tif") `
            -OptionalOutputs @("ndvi_10m.tif", "phase1_report.txt") `
            -ShareFiles @("cropland_mask_10m.tif", "ndvi_10m.tif") `
            -MasterState $state | Out-Null
    }
    else {
        Write-Log "Phase 1 (Cropland) — SKIPPED by user" "SKIP"
    }

    # ══════════════════════════════════════════════════════════════════
    # PHASE 3: Bare Soil Index
    # ══════════════════════════════════════════════════════════════════
    if (-not $SkipPhase3) {
        Invoke-Phase `
            -PhaseKey "phase3" `
            -PhaseLabel "Bare Soil Index" `
            -PhaseNum "3" `
            -OutputDir $DIR_P3 `
            -ScriptArgs (@($PHASE3_SCRIPT,
                "--phase2_dir", $DIR_SHARED,
                "--output_dir", $DIR_P3,
                "--epsg", $EPSG
            ) + $forceFlag + $dryFlag) `
            -RequiredOutputs @("bsi_10m.tif") `
            -OptionalOutputs @("bsi_cropland_10m.tif", "phase3_report.txt") `
            -ShareFiles @("bsi_10m.tif", "bsi_cropland_10m.tif") `
            -MasterState $state | Out-Null
    }
    else {
        Write-Log "Phase 3 (BSI) — SKIPPED by user" "SKIP"
    }

    # ══════════════════════════════════════════════════════════════════
    # PHASE 4: QRF Model Training
    # ══════════════════════════════════════════════════════════════════
    if (-not $SkipPhase4) {
        Invoke-Phase `
            -PhaseKey "phase4" `
            -PhaseLabel "Quantile Random Forest Training" `
            -PhaseNum "4" `
            -OutputDir $DIR_P4 `
            -ScriptArgs (@($PHASE4_SCRIPT,
                "--phase2_dir", $DIR_SHARED,
                "--output_dir", $DIR_P4,
                "--lab_csv", $LAB_CSV,
                "--epsg", $EPSG,
                "--trees", $TREES
            ) + $forceFlag + $dryFlag) `
            -RequiredOutputs @("terra_qrf_model.joblib") `
            -OptionalOutputs @("qrf_validation_report.json") `
            -ShareFiles @("terra_qrf_model.joblib", "qrf_validation_report.json") `
            -MasterState $state | Out-Null
    }
    else {
        Write-Log "Phase 4 (QRF) — SKIPPED by user" "SKIP"
    }

    # ══════════════════════════════════════════════════════════════════
    # PHASE 5: SOC Prediction Map
    # ══════════════════════════════════════════════════════════════════
    if (-not $SkipPhase5) {
        Invoke-Phase `
            -PhaseKey "phase5" `
            -PhaseLabel "SOC Prediction Map + Uncertainty" `
            -PhaseNum "5" `
            -OutputDir $DIR_P5 `
            -ScriptArgs (@($PHASE5_SCRIPT,
                "--phase2_dir", $DIR_SHARED,
                "--output_dir", $DIR_P5,
                "--model", $QRF_MODEL,
                "--epsg", $EPSG
            ) + $forceFlag + $dryFlag) `
            -RequiredOutputs @("soc_prediction_10m.tif") `
            -OptionalOutputs @("soc_uncertainty_10m.tif") `
            -ShareFiles @("soc_prediction_10m.tif", "soc_uncertainty_10m.tif") `
            -MasterState $state | Out-Null
    }
    else {
        Write-Log "Phase 5 (SOC Map) — SKIPPED by user" "SKIP"
    }

    # ══════════════════════════════════════════════════════════════════
    # PHASE 6: VM0042 Compliance Export
    # ══════════════════════════════════════════════════════════════════
    if (-not $SkipPhase6) {
        Invoke-Phase `
            -PhaseKey "phase6" `
            -PhaseLabel "VM0042 Compliance Export" `
            -PhaseNum "6" `
            -OutputDir $DIR_P6 `
            -ScriptArgs (@($PHASE6_SCRIPT,
                "--phase2_dir", $DIR_SHARED,
                "--output_dir", $DIR_P6,
                "--epsg", $EPSG,
                "--project-name", $PROJECT_NAME,
                "--project-id", $PROJECT_ID,
                "--bulk-density", $BULK_DENSITY,
                "--depth", $DEPTH_CM
            ) + $forceFlag + $dryFlag) `
            -RequiredOutputs @() `
            -OptionalOutputs @("vm0042_metadata.json", "vm0042_zonal_statistics.csv",
            "vm0042_summary_report.html", "soc_stock_tCha_10m.tif",
            "VM0042_Submission") `
            -ShareFiles @() `
            -MasterState $state | Out-Null
    }
    else {
        Write-Log "Phase 6 (VM0042) — SKIPPED by user" "SKIP"
    }

    # ══════════════════════════════════════════════════════════════════
    Write-FinalSummary $state $pipelineStart
}


# ═══════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

function Write-FinalSummary {
    param($State, $PipelineStart)

    $totalElapsed = ((Get-Date) - $PipelineStart).TotalSeconds
    $totalStr = [timespan]::FromSeconds([int]$totalElapsed).ToString("hh\:mm\:ss")

    $summary = @"

  ╔═══════════════════════════════════════════════════════════════╗
  ║               TERRA.AI — Pipeline Summary                     ║
  ╠═══════════════════════════════════════════════════════════════╣
"@

    Write-Host $summary -ForegroundColor Green

    # Phase status table
    $phases = @(
        @{ Key = "phase2"; Num = "2"; Name = "Terrain Extraction" },
        @{ Key = "phase1"; Num = "1"; Name = "Cropland Extraction" },
        @{ Key = "phase3"; Num = "3"; Name = "Bare Soil Index" },
        @{ Key = "phase4"; Num = "4"; Name = "QRF Training" },
        @{ Key = "phase5"; Num = "5"; Name = "SOC Prediction" },
        @{ Key = "phase6"; Num = "6"; Name = "VM0042 Export" }
    )

    foreach ($phase in $phases) {
        $done = $State.completed_phases -contains $phase.Key
        $timing = ""
        if ($State.timings -is [hashtable] -and $State.timings.ContainsKey($phase.Key)) {
            $timing = [timespan]::FromSeconds([int]$State.timings[$phase.Key]).ToString("hh\:mm\:ss")
        }
        elseif ($State.timings.PSObject.Properties.Name -contains $phase.Key) {
            $timing = [timespan]::FromSeconds([int]$State.timings.($phase.Key)).ToString("hh\:mm\:ss")
        }
        $status = if ($done) { "✓ Complete" } else { "○ Pending" }
        $color = if ($done) { "Green" } else { "DarkGray" }
        $line = "  ║  Phase {0}  {1,-25} {2,-12} {3,10} ║" -f $phase.Num, $phase.Name, $status, $timing
        Write-Host $line -ForegroundColor $color
    }

    $footerLine = "  ║                                  Total: $($totalStr.PadLeft(10))     ║"
    Write-Host $footerLine -ForegroundColor White
    Write-Host "  ╚═══════════════════════════════════════════════════════════════╝" -ForegroundColor Green

    Write-Host ""
    Write-Log "Total wall-clock time: $totalStr" "OK"
    Write-Log "Log file: $($script:LOG_FILE)" "INFO"
    Write-Log "Master state: $MASTER_STATE" "INFO"

    # Directory tree summary
    Write-Host ""
    Write-Host "  Output Structure:" -ForegroundColor Cyan
    $dirs = @(
        @{ Path = $DIR_P2; Label = "Phase2_Terrain/" },
        @{ Path = $DIR_P1; Label = "Phase1_Cropland/" },
        @{ Path = $DIR_P3; Label = "Phase3_BSI/" },
        @{ Path = $DIR_P4; Label = "Phase4_QRF/" },
        @{ Path = $DIR_P5; Label = "Phase5_SOC/" },
        @{ Path = $DIR_P6; Label = "Phase6_VM0042/" },
        @{ Path = $DIR_SHARED; Label = "_shared/ (cross-phase bus)" },
        @{ Path = $DIR_LOGS; Label = "_logs/ (run logs)" }
    )
    foreach ($d in $dirs) {
        $fileCount = 0
        if (Test-Path $d.Path) {
            $fileCount = @(Get-ChildItem -Path $d.Path -File -ErrorAction SilentlyContinue).Count
        }
        Write-Host "    $($d.Label.PadRight(35)) [$fileCount files]" -ForegroundColor White
    }

    Write-Host ""
    if ($State.completed_phases.Count -ge 6) {
        Write-Host "  🎉 ALL PHASES COMPLETE — VM0042 submission ready!" -ForegroundColor Green
        Write-Host "     Check: $DIR_P6\VM0042_Submission\" -ForegroundColor Green
    }
    Write-Host ""

    # Write summary to log too
    if ($script:LOG_FILE) {
        "" | Out-File -FilePath $script:LOG_FILE -Append -Encoding UTF8
        "=== PIPELINE SUMMARY ===" | Out-File -FilePath $script:LOG_FILE -Append -Encoding UTF8
        "Total: $totalStr" | Out-File -FilePath $script:LOG_FILE -Append -Encoding UTF8
        "Completed: $($State.completed_phases -join ', ')" | Out-File -FilePath $script:LOG_FILE -Append -Encoding UTF8
        "Finished: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -FilePath $script:LOG_FILE -Append -Encoding UTF8
    }
}


# ═══════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

# Create output root first for logging
New-Item -ItemType Directory -Path $OUTPUT_ROOT -Force | Out-Null

if (-not $SkipSetup) {
    Install-Miniforge
    New-TerraEnvironment
    Install-PyTorch
    Install-EarthEngine
}

Start-Pipeline
