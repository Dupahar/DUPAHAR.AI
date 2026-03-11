"""
TERRA.AI — Clear bad tile checkpoints.
Run this on the workstation BEFORE re-running run_terra.ps1.
It removes checkpoint entries for tiles that produced degenerate (1x1 pixel) DTMs,
and deletes the bad tile files so they will be reprocessed with the fixed pipeline.
"""
import json
import os

# ═══════════════════════════════════════════════════
# CONFIGURATION — match your run_terra.ps1 settings
# ═══════════════════════════════════════════════════
OUTPUT_DIR = r"E:\Dupahar_Consultancy\DSM\Output"
# ═══════════════════════════════════════════════════

state_file = os.path.join(OUTPUT_DIR, "pipeline_state.json")
tiles_dir = os.path.join(OUTPUT_DIR, "_tiles")

if not os.path.exists(state_file):
    print(f"✗ State file not found: {state_file}")
    exit(1)

with open(state_file, 'r') as f:
    state = json.load(f)

bad_tiles = []
kept_tiles = []

for step_name, step_info in list(state["completed_steps"].items()):
    if not step_name.startswith("tile_dtm_"):
        continue
    
    output_path = step_info.get("output")
    if not output_path or not os.path.exists(output_path):
        # File missing — remove checkpoint
        bad_tiles.append(step_name)
        continue
    
    file_size = os.path.getsize(output_path)
    if file_size < 1024:  # Less than 1KB = degenerate
        bad_tiles.append(step_name)
        print(f"  ✗ BAD:  {step_name} → {file_size} bytes")
        try:
            os.remove(output_path)
            print(f"         Deleted: {output_path}")
        except OSError as e:
            print(f"         Could not delete: {e}")
    else:
        kept_tiles.append(step_name)
        print(f"  ✓ OK:   {step_name} → {file_size:,} bytes")

# Remove bad entries from state
for step_name in bad_tiles:
    if step_name in state["completed_steps"]:
        del state["completed_steps"][step_name]
    if step_name in state["timings"]:
        del state["timings"][step_name]

# Save updated state
with open(state_file, 'w') as f:
    json.dump(state, f, indent=2)

print(f"\n{'='*50}")
print(f"Removed {len(bad_tiles)} bad checkpoint(s)")
print(f"Kept {len(kept_tiles)} valid checkpoint(s)")
print(f"State file updated: {state_file}")
print(f"\nRe-run 'powershell -ExecutionPolicy Bypass -File .\\run_terra.ps1' to reprocess failed tiles.")
