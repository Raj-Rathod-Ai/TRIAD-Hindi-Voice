"""Restore the tested speech backend and apply TRIAD's model-only save change."""
import os
import subprocess
import sys
from pathlib import Path

BACKEND_COMMIT = "687eaaeb89be5376a46d3ce0f0f53dad97087e54"
BACKEND_URL = "https://github.com/Raj-Rathod-Ai/TRIAD-Hindi-Voice.git"
BACKEND_BRANCH = "archive/parler-backend"
MARKER = "# TRIAD: full optimizer checkpoint intentionally disabled"
OLD = "accelerator.save_state(output_dir=intermediate_dir, safe_serialization=False)"

def patch_checkpoint(source):
    if MARKER in source:
        return source
    if source.count(OLD) != 1:
        raise RuntimeError("Unexpected backend checkpoint implementation")
    # The upstream script already exports final model weights after this line.
    # The launcher saves only at the final step, so no intermediate state is needed.
    changed = source.replace(OLD, "pass  " + MARKER, 1)
    compile(changed, "<triad-backend>", "exec")
    return changed

def setup(project, work):
    target = work / "backend"
    work.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none",
                        "--sparse", "--branch", BACKEND_BRANCH, BACKEND_URL,
                        str(target)], check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=target,
                                   text=True).strip()
    if head != BACKEND_COMMIT:
        raise RuntimeError("Backend revision mismatch: " + head)
    subprocess.run(["git", "sparse-checkout", "set", "parler_tts", "training"],
                   cwd=target, check=True)
    script = target / "training/run_parler_tts_training.py"
    data = target / "training/data.py"
    source = script.read_text()
    if "TRIAD_DAC_COMPATIBILITY_FIX" not in source or "metadata_dataset_names is not None" not in data.read_text():
        raise RuntimeError("Required tested compatibility fixes are missing")
    script.write_text(patch_checkpoint(source))
    subprocess.run([sys.executable, "-m", "pip", "install", "-e",
                    str(target) + "[train]", "-r", str(project / "requirements.txt")],
                   check=True)
    print("TRIAD backend installed:", head)
