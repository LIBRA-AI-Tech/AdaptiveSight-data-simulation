"""Run the released replay on a site without recorded trajectories: floor plan and footfall counts.

    python -m adaptivesight_sim.simulate_site --site sites/my_spot --place-only   # unless it has screens.csv
    python -m adaptivesight_sim.simulate_site --site sites/my_spot --seed 7

The site format is described in adaptivesight_sim.site. Its days are walked by a library of
simulated trajectories (adaptivesight_sim.trajectories). Everything after the trajectories is the
engine of adaptivesight_sim.simulate, unchanged: looks, sensor, policy and scoring. The output
files are the same too; read them with adaptivesight_sim.analyze_site.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from adaptivesight_sim import scenarios as S
from adaptivesight_sim import site as Site
from adaptivesight_sim import trajectories as T
from adaptivesight_sim.config import ADAPTIVE_POLICY, HZ, PRESENCE_POLICY, LookModel, SensorModel, ZoneConfig
from adaptivesight_sim.simulate import WATTS, _git_hash, demands, score, wrap_angle


def in_zone(x, y, screen, zone: ZoneConfig) -> np.ndarray:
    dx, dy = x - screen.x, y - screen.y
    return (np.hypot(dx, dy) <= zone.range_m) & (
        np.abs(wrap_angle(np.arctan2(dy, dx) - screen.facing_angle)) <= np.deg2rad(zone.half_angle_deg))


# --- screens -------------------------------------------------------------------------------------

def place_screens(site: Site.Site, generator: str, seed: int = 7, n_days: int | None = None,
                  zone: ZoneConfig = ZoneConfig()) -> pd.DataFrame:
    """Candidates along the floor-plan boundary (or the site's own screens file), labelled with the
    entrants and zone occupancy of the simulated days; writes the site's screens file."""
    f = site.screen_file()
    cand = pd.read_csv(f) if f.exists() else Site.place_screens(site)
    if "candidate_id" not in cand:
        cand["candidate_id"] = range(len(cand))
    cand = cand[["x", "y", "facing_angle", "candidate_id"]]
    lib = Site.Library(T.load_library(site, generator))
    lo, hi = site.window()
    ent, occ, n = np.zeros(len(cand)), np.zeros(len(cand)), 0
    for _, r in Site.days(site, lib, seed, n_days=n_days):
        sod = r.t % 86400
        r = r[(sod >= lo) & (sod < hi)]
        x, y, p, t = r.x.to_numpy(), r.y.to_numpy(), r.person_id.to_numpy(), r.t.to_numpy()
        for i, c in enumerate(cand.itertuples()):
            inz = in_zone(x, y, c, zone)
            ent[i] += len(np.unique(p[inz]))
            occ[i] += len(np.unique(t[inz]))
        n += 1
    cand = cand.assign(entrants_per_day=ent / max(n, 1), occupied_real=occ / max(n, 1) / (hi - lo))
    cand = cand.sort_values("entrants_per_day", ascending=False, ignore_index=True)
    cand.to_csv(f, index=False)
    print(f"[{site.name}] {len(cand)} candidate screens -> {f}")
    return cand


def load_screens(site: Site.Site) -> pd.DataFrame:
    f = site.screen_file()
    if not f.exists():
        raise SystemExit(f"{f} missing: run with --site {site.root} --place-only first")
    s = pd.read_csv(f)
    if "candidate_id" not in s:
        s["candidate_id"] = range(len(s))
    return s


# --- run -------------------------------------------------------------------------------------------

def run(site: Site.Site, generator: str = "jupedsim", seed: int = 7, sensor: SensorModel = SensorModel(),
        looks: LookModel = LookModel(), adaptive_policy=ADAPTIVE_POLICY, n_days: int | None = None,
        resample: bool = False, zone: ZoneConfig = ZoneConfig()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The day loop of simulate.run, on simulated instead of recorded days."""
    screens = load_screens(site)
    lib = Site.Library(T.load_library(site, generator))
    lo, hi = site.window()
    nf = int((hi - lo) * HZ)
    hour = ((lo + np.arange(nf) / HZ) // 3600).astype(int)
    n_days = len(site.dates()[:n_days])
    print(f"[{site.name}] {generator} trajectories, window {lo / 3600:.2f}-{hi / 3600:.2f} h, {len(screens)} screens, "
          f"{n_days} days, looks {looks}, sensor {sensor}", flush=True)
    srng, lrng = np.random.default_rng(seed + 1), np.random.default_rng(seed + 2)
    nobody = np.full(nf, -1, np.int8), np.zeros((0, 2), int), 0, 0
    out, hourly = [], []
    for i, (date, r) in enumerate(Site.days(site, lib, seed, resample, n_days)):
        fr = S.to_frames(r.assign(t=r.t % 86400))
        f = np.round((fr.local_s.to_numpy() - lo) * HZ).astype(int)
        ok = (f >= 0) & (f < nf)
        f, x, y, hd = f[ok], fr.x.to_numpy()[ok], fr.y.to_numpy()[ok], fr.heading.to_numpy()[ok]
        pers = pd.factorize(fr.person_id.to_numpy()[ok])[0]
        for s in screens.itertuples():
            k = {"scenario": f"{site.name}_{generator}", "kind": generator,
                 "day_type": pd.Timestamp(date).day_name(), "day": i, "date": str(date), "screen": s.candidate_id}
            att, eps, entrants, occ_frames = (
                demands(f, x, y, hd, pers, s, nf, zone, sensor, srng, looks, lrng)
                if in_zone(x, y, s, zone).any() else nobody)
            summary, per_hour = score(att, eps, hour, adaptive_policy)
            out.append({**k, "entrants": entrants, "occupied_true": occ_frames / nf, **summary})
            hourly.append(per_hour.assign(**k))
        print(f"  day {i + 1}/{n_days} {date}", flush=True)
    res = pd.DataFrame(out)
    res["looks_per_entrant"] = res.impressions / res.entrants.clip(lower=1)
    return res, pd.concat(hourly, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", type=Path, required=True, help="site directory (floor plan + footfall counts)")
    ap.add_argument("--generator", choices=["jupedsim", "physped"], default="jupedsim",
                    help="trajectory library to use")
    ap.add_argument("--out", type=Path, default=Path("results/sites/runs"))
    ap.add_argument("--place-only", action="store_true", help="place and label the screens, then exit")
    ap.add_argument("--days", type=int, help="only the first N days of the footfall file")
    ap.add_argument("--resample", action="store_true", help="draw Poisson around each count")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--p-look", type=float, default=LookModel.p_look, help="share of zone passes with a look")
    ap.add_argument("--look-mean", type=float, default=LookModel.look_mean_s, help="mean look length, s")
    ap.add_argument("--look-start-bias", type=float, default=LookModel.start_bias,
                    help="look start ~ Beta(1, b) within the pass; 1 = uniform")
    ap.add_argument("--recall", type=float, default=SensorModel.recall, help="detector recall")
    ap.add_argument("--gaze-fp", type=float, default=SensorModel.gaze_fp, help="gaze false-positive rate")
    ap.add_argument("--gaze-fn", type=float, default=SensorModel.gaze_fn, help="gaze false-negative rate")
    ap.add_argument("--delay", type=float, default=ADAPTIVE_POLICY.delay_s,
                    help="AdaptiveSight delay of the brightness increases (not the wake), s")
    ap.add_argument("--wake-delay", type=float, default=ADAPTIVE_POLICY.wake_delay_s,
                    help="AdaptiveSight delay of the wake from OFF, s")
    ap.add_argument("--tag", help="run name (default: built from the settings)")
    a = ap.parse_args()
    site = Site.load(a.site)
    if a.place_only:
        place_screens(site, a.generator, a.seed, a.days)
        return
    sensor = SensorModel(a.recall, a.gaze_fp, a.gaze_fn)
    looks = LookModel(a.p_look, a.look_mean, start_bias=a.look_start_bias)
    policy = replace(ADAPTIVE_POLICY, delay_s=a.delay, wake_delay_s=a.wake_delay)
    res, hourly = run(site, a.generator, a.seed, sensor, looks, policy, a.days, a.resample)

    inputs = ("p_look", "look_mean", "look_start_bias", "recall", "gaze_fp", "gaze_fn", "delay", "wake_delay", "days")
    defaults = vars(ap.parse_args(["--site", str(a.site)]))
    changed = [f"{k.replace('_', '')}{getattr(a, k):g}" for k in inputs if getattr(a, k) != defaults[k]]
    changed += ["resample"] if a.resample else []
    label = f"{site.name}_{a.generator}"
    tag = a.tag or "_".join([label, *changed, f"seed{a.seed}"])
    a.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out / f"{tag}.csv", index=False)
    hourly.to_csv(a.out / f"{tag}_hourly.csv", index=False)
    args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    manifest = {"tag": tag, "git": _git_hash(),
                "screens_sha1": hashlib.sha1(site.screen_file().read_bytes()).hexdigest()[:12],
                "args": {**args, "scenario": label},
                "sensor": asdict(sensor), "looks": asdict(looks), "adaptive_policy": asdict(policy),
                "presence_policy": asdict(PRESENCE_POLICY), "watts": {k: v.tolist() for k, v in WATTS.items()}}
    (a.out / f"{tag}.json").write_text(json.dumps(manifest, indent=1))
    print(res[["occupied_true", "looks_per_entrant", "adaptive_kept_05s", "adaptive_kept_1s"]].mean().round(4).to_string())
    print(f"wrote {a.out / tag}.csv (+ _hourly.csv, .json)")


if __name__ == "__main__":
    main()
