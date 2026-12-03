"""Run the data pipeline end to end, one script per step, stopping at the first failure.

    python run_pipeline.py                      # everything (download skips existing files)
    python run_pipeline.py --skip-download
    python run_pipeline.py --from f4_f5_neighbours
    python run_pipeline.py --only build_dataset
    python run_pipeline.py --list

Order: download -> f0_openings -> F1, F2, F3, F6, F7, F8 (need F0) -> F4/F5, F9/F10, F11
(need F0 and F7) -> build_dataset. Each step runs with this interpreter (sys.executable).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREP = ROOT / "data_prep"

STEPS = [
    ("download", "download.py"),
    ("f0_openings", "f0_openings.py"),
    ("f1_category", "f1_category.py"),
    ("f2_operator_history", "f2_operator_history.py"),
    ("f3_opening_time", "f3_opening_time.py"),
    ("f6_same_address", "f6_same_address.py"),
    ("f7_region", "f7_region.py"),
    ("f8_dinesafe", "f8_dinesafe.py"),
    ("f4_f5_neighbours", "f4_f5_neighbours.py"),
    ("f9_f10_census", "f9_f10_census.py"),
    ("f11_station", "f11_station.py"),
    ("build_dataset", "build_dataset.py"),
]
NAMES = [n for n, _ in STEPS]


def select(args) -> list[tuple[str, str]]:
    if args.only:
        steps = [s for s in STEPS if s[0] == args.only]
    else:
        start = NAMES.index(args.from_step) if args.from_step else 0
        steps = STEPS[start:]
    if args.skip_download:
        steps = [s for s in steps if s[0] != "download"]
    return steps


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the data pipeline.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--from", dest="from_step", choices=NAMES, help="start at this step")
    g.add_argument("--only", choices=NAMES, help="run just this step")
    ap.add_argument("--skip-download", action="store_true", help="do not run download.py")
    ap.add_argument("--list", action="store_true", help="print the steps and exit")
    args = ap.parse_args(argv)

    if args.list:
        for i, (n, f) in enumerate(STEPS, 1):
            print(f"{i:2d}. {n:20s} data_prep/{f}")
        return 0

    steps = select(args)
    t_all = time.time()
    for i, (name, script) in enumerate(steps, 1):
        path = PREP / script
        print(f"\n{'=' * 78}\n[{i}/{len(steps)}] {name}   (data_prep/{script})\n{'=' * 78}", flush=True)
        if not path.exists():
            print(f"FAILED: data_prep/{script} does not exist", flush=True)
            return 1
        t = time.time()
        rc = subprocess.run([sys.executable, str(path)], cwd=ROOT).returncode
        if rc != 0:
            print(f"\nFAILED: {name} exited with code {rc}; later steps not run.", flush=True)
            return rc
        print(f"--- {name} done in {time.time() - t:.0f} s", flush=True)
    print(f"\nPipeline finished: {len(steps)} step(s) in {time.time() - t_all:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
