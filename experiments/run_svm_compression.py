"""Entry point for the compression SVM sweep."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.runner import run

if __name__ == "__main__":
    run("compression")
