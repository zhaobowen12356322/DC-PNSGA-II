"""Run the full benchmark, ablations, shifts, and serial diagnostics."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="Processes for search experiments.")
    parser.add_argument("--output", type=Path, default=here.parent / "outputs")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    stages = (
        ("run_main_benchmark.py", "main"),
        ("run_mechanism_ablation.py", "mechanisms"),
        ("run_preference_shift.py", "shifts"),
        ("run_runtime_diag.py", "runtime"),
    )
    for script, folder in stages:
        command = [sys.executable, str(here / script), "--output", str(args.output.resolve() / folder)]
        if folder != "runtime":
            command.extend(("--workers", str(args.workers)))
        subprocess.run(command, cwd=here.parent, check=True)


if __name__ == "__main__":
    main()
