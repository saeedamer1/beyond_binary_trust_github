"""Reproduce all experiments of the paper from the command line.

Usage
-----
    python run_all.py                      # all three datasets, all steps
    python run_all.py --datasets filmtrust # one dataset (quick check, a few minutes)
    python run_all.py --skip-experiments   # only rebuild tables and analyses from an earlier run

Results are written to results/my_run/. Compare them with results/reference/ using
notebooks/Reproduce_All.ipynb (section 4), or with --compare below.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results", "my_run")
REF = os.path.join(ROOT, "results", "reference")
ALL = ["filmtrust", "ciao", "epinions"]
sys.path.insert(0, SRC)


def step(name, script, *args):
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(SRC, script), *args], cwd=ROOT)
    print(f"== {name}: {'ok' if r.returncode == 0 else 'FAILED'} ({time.time() - t0:.0f} s)")
    if r.returncode != 0:
        sys.exit(r.returncode)


def compare():
    import numpy as np
    import pandas as pd
    ref = pd.read_csv(os.path.join(REF, "reference_per_fold.csv"))
    you = pd.read_csv(os.path.join(OUT, "reference_per_fold.csv"))
    m = ref.merge(you, on=["dataset", "fold", "model"], suffixes=("_ref", "_yours"))
    m["diff"] = (m.mae_ref - m.mae_yours).abs()
    print(f"Compared {len(m)} fold results. Largest MAE difference: {m['diff'].max():.6f}")
    bad = m[m["diff"] >= 0.001]
    print("All within 0.001 MAE." if bad.empty else bad.to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--skip-experiments", action="store_true",
                    help="reuse results/my_run/results and results_faithful")
    ap.add_argument("--compare", action="store_true", help="compare with results/reference at the end")
    a = ap.parse_args()

    for d in a.datasets:
        for f in (f"ratings_{d}.txt", f"trust_{d}.txt"):
            if not os.path.exists(os.path.join(DATA, d, f)):
                sys.exit(f"Missing data file: data/{d}/{f}")
    os.makedirs(OUT, exist_ok=True)
    res, faith, extra = (os.path.join(OUT, x) for x in ("results", "results_faithful", "results_extra"))

    if not a.skip_experiments:
        from bbt_pipeline import run_dataset
        from run_faithful import run as run_faithful
        for d in a.datasets:
            t0 = time.time()
            run_dataset(DATA, d, res)
            print(f"== main pipeline, {d}: {time.time() - t0:.0f} s")
            t0 = time.time()
            run_faithful(DATA, d, faith)
            print(f"== faithful SoReg, {d}: {time.time() - t0:.0f} s")

    if set(a.datasets) != set(ALL):
        print("Summary tables, tests and figures need all three datasets; stopping here.")
        return
    step("summary tables", "analyse.py", res)
    step("paired tests", "combine.py", OUT)
    step("validity, worked example, few-ratings check", "extra_analyses.py", DATA, res, extra)
    step("Chen weights and co-rated items", "chen_zero_check.py", DATA, extra)
    step("sensitivity sweeps and draft figures", "figures.py", DATA, res, extra, os.path.join(OUT, "figures"))
    if a.compare:
        compare()


if __name__ == "__main__":
    main()
