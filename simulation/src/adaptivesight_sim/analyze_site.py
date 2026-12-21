"""Final table and figures for the runs of adaptivesight_sim.simulate_site.

    python -m adaptivesight_sim.analyze_site --site sites/my_spot

This is adaptivesight_sim.analyze, unchanged, on the runs of one site. Quick tests (--days) are left
out, as in the release; runs with --resample are analysed apart, with --resample here too.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from adaptivesight_sim import analyze as A
from adaptivesight_sim import site as Site
from adaptivesight_sim.config import ADAPTIVE_OFF_RIG_W, COMPUTE_W, PRESENCE_DEVICE_W


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", type=Path, required=True)
    ap.add_argument("--generator", choices=["jupedsim", "physped"], default="jupedsim")
    ap.add_argument("--resample", action="store_true", help="analyse the runs made with --resample")
    ap.add_argument("--runs", type=Path, default=Path("results/sites/runs"))
    ap.add_argument("--out", type=Path, help="default: results/sites/<site>_<generator>[_resample]")
    a = ap.parse_args()
    name = Site.load(a.site).name
    label = f"{name}_{a.generator}"
    out = a.out or Path("results/sites") / (label + ("_resample" if a.resample else ""))
    A.SITES = {label: f"{name} ({a.generator})"}       # names and markers of the figures
    hw = {"presence_w": PRESENCE_DEVICE_W, "as_w": COMPUTE_W, "as_off_w": ADAPTIVE_OFF_RIG_W}
    with tempfile.TemporaryDirectory() as tmp:         # only this site's runs
        for f in a.runs.glob("*.json"):
            args = json.loads(f.read_text())["args"]
            if args["scenario"] == label and args.get("days") is None and args.get("resample", False) == a.resample:
                for g in (f, f.with_suffix(".csv"), f.with_name(f.stem + "_hourly.csv")):
                    shutil.copy(g, tmp)
        if not any(Path(tmp).iterdir()):
            raise SystemExit(f"no full runs of {label} in {a.runs}")
        print(A.to_md(A.analyze(Path(tmp), out, hw)))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
