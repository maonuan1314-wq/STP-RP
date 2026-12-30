"""Replay the paper figures locally. Requires the plotting environment only."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [f"draw_fig{i:02d}" for i in range(1, 8)]

if __name__ == "__main__":
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(build / ".mpl"))
    for index, name in enumerate(SCRIPTS, 1):
        print(f"Figure {index}  {name}", flush=True)
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "figures" / (name + ".py"))],
            check=True,
            env=env,
            cwd=ROOT,
        )
    print("Figure files are in build/.")
