"""Rebuild summaries and figures in a temporary copy and verify saved results."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unpack import restore

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "verify.py", "sim_audit.py", "expanded/summarize.py",
    "expanded/review_summary.py", "expanded/summarize_sensitivity.py",
    "simulation/make_figures.py", "expanded/eda_aligned.py",
    "expanded/results_plots.py", "verify.py",
]

def run():
    env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)
        for folder in ("expanded", "simulation", "audit"):
            shutil.copytree(ROOT / folder, dest / folder)
        restore(dest)
        for name in ("verify.py", "sim_audit.py"):
            shutil.copy2(ROOT / name, dest / name)
        for step in SCRIPTS:
            print("Checking", step, flush=True)
            result = subprocess.run([sys.executable, step], cwd=dest, env=env,
                                    capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
        figures = list((dest / "figures").glob("*.pdf"))
        if len(figures) != 8 or any(f.stat().st_size < 500 for f in figures):
            raise RuntimeError("Expected eight plots")
        print("Saved results and rebuilt summaries passed. Eight plots generated in a temporary directory.")

if __name__ == "__main__":
    run()
