"""Replay recorded days through three screen strategies and score energy and impressions.

    python -m adaptivesight_sim.simulate --scenario czech_hb --place-only   # once per site
    python -m adaptivesight_sim.simulate --scenario czech_hb --seed 7

Strategies (same 8 m / 100 deg zone, 20 Hz policy clock):
    baseline   panel at 100 %, no device.
    presence   ideal presence sensor: 100 % when anyone is detected in the zone, else 20 %, OFF
               after SLEEP_S with nobody detected. It uses the same person detections as
               AdaptiveSight (recall per frame), sees people standing or walking, and needs no
               gaze inference.
    adaptive   AdaptiveSight (policy engine v1.1): LOW 20 % (person), MID 50 % (face visible),
               HIGH 90 % (gaze); OFF after SLEEP_S with nobody detected. Detection and gaze
               carry the sampled sensor errors.

Per screen-day the run records, for each strategy, the share of time at each level (so energy
for any hardware profile is computed afterwards, in adaptivesight_sim.analyze) and the share of
true looks kept under attention retention (look >= 1 s, panel on >= 0.5 s of it) and IAB 1 s (look >= 1 s,
panel on >= 1 s of it). Each run writes <tag>.csv, <tag>_hourly.csv and a <tag>.json manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from adaptivesight_sim import datasets
from adaptivesight_sim import scenarios as S
from adaptivesight_sim.config import (ADAPTIVE_OFF_RIG_W, ADAPTIVE_POLICY, COMPUTE_W, CTRL_HZ, HZ,
                                      IAB_MIN_S, RETAIN_MIN_LIT_S, RETAIN_MIN_LOOK_S, MIN_LOOK_S, OFF_W,
                                      PRESENCE_POLICY, SLEEP_S, UP, VISIT_GAP_S,
                                      LookModel, SensorModel, ZoneConfig, panel_watts)
from adaptivesight_sim.policy import run_policy

ROOT = Path(__file__).resolve().parents[2]

# watts per ordinal level (level 0 = OFF)
WATTS = {
    "baseline": np.array([panel_watts(100)]),
    "presence": np.array([OFF_W, panel_watts(20), panel_watts(100)]),
    "adaptive": np.array([ADAPTIVE_OFF_RIG_W, panel_watts(20) + COMPUTE_W,
                          panel_watts(50) + COMPUTE_W, panel_watts(90) + COMPUTE_W]),
}
STRATEGIES = ("presence", "adaptive")


def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _visit_looks(rows: pd.DataFrame, lm: LookModel, rng: np.random.Generator) -> np.ndarray:
    """Per row (a person-frame in the zone, sorted by person and frame): looking or not."""
    p, f = rows.p.to_numpy(), rows.f.to_numpy()
    new = np.ones(len(rows), bool)
    new[1:] = (p[1:] != p[:-1]) | (f[1:] - f[:-1] > VISIT_GAP_S * HZ)
    vid = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    v_first, v_last = f[starts], f[np.append(starts[1:], len(f)) - 1]
    n = len(starts)
    looks = rng.random(n) < lm.p_look
    dur = np.maximum(1, np.round(rng.normal(lm.look_mean_s, lm.look_sd_s, n) * HZ)).astype(int)
    span = v_last - v_first + 1
    looks &= dur <= span                       # a look must fit inside the pass
    l0 = v_first + np.floor(rng.beta(1.0, lm.start_bias, n) * np.maximum(span - dur + 1, 1)).astype(int)
    return looks[vid] & (f >= l0[vid]) & (f < l0[vid] + dur[vid])


def demands(frame, x, y, heading, person, screen, n_frames, zone: ZoneConfig, sensor: SensorModel,
            rng: np.random.Generator, looks_model: LookModel, look_rng: np.random.Generator):
    """At one screen: the attention level the controller sees per frame (-1 nobody detected,
    0 person, 1 face visible, 2 gaze; max over detections), the true look episodes
    (start, end frame), the number of people entering the zone, and the occupied frames."""
    dx, dy = x - screen.x, y - screen.y
    inz = (np.hypot(dx, dy) <= zone.range_m) & (
        np.abs(wrap_angle(np.arctan2(dy, dx) - screen.facing_angle)) <= np.deg2rad(zone.half_angle_deg))
    off = np.abs(wrap_angle(np.arctan2(-dy, -dx) - heading))
    facing = off < np.deg2rad(zone.facing_half_deg)
    rows = pd.DataFrame({"p": person[inz], "f": frame[inz].astype(int), "facing": facing[inz],
                         "off": off[inz]}).drop_duplicates(["p", "f"]).sort_values(["p", "f"], ignore_index=True)
    looking = _visit_looks(rows, looks_model, look_rng)
    true_lvl = np.where(looking, 2, rows.facing.to_numpy().astype(int)).astype(np.int8)

    det = rng.random(len(rows)) < sensor.recall
    facing_only = true_lvl == 1
    false_in = np.zeros(len(rows), bool)
    if facing_only.any():   # bias towards gaze: the most screen-facing non-lookers read as gaze
        edge = np.quantile(rows.off.to_numpy()[facing_only], sensor.gaze_fp)
        false_in = facing_only & (rows.off.to_numpy() <= edge)
    gaze_pred = np.where(true_lvl == 2, rng.random(len(rows)) >= sensor.gaze_fn, false_in)
    pred = np.where(gaze_pred, 2, true_lvl.clip(max=1)).astype(np.int8)
    att = np.full(n_frames, -1, np.int8)
    np.maximum.at(att, rows.f.to_numpy()[det], pred[det])

    lk = rows[looking]
    new = (lk.p.diff() != 0) | (lk.f.diff() != 1)
    ep = lk.groupby(new.cumsum().to_numpy()).f.agg(["min", "max"])
    ep = ep[(ep["max"] - ep["min"] + 1) / HZ > MIN_LOOK_S]
    return att, ep[["min", "max"]].to_numpy(), rows.p.nunique(), rows.f.nunique()


def score(att: np.ndarray, looks: np.ndarray, hour: np.ndarray,
          adaptive_policy=ADAPTIVE_POLICY) -> tuple[dict, pd.DataFrame]:
    """Level shares and kept looks for every strategy at one screen on one day, plus the
    time at each level per local hour."""
    att, hour = np.repeat(att, UP), np.repeat(hour, UP)
    looks = np.column_stack([looks[:, 0] * UP, looks[:, 1] * UP + UP - 1])
    detected = att >= 0

    def empty_for(occ):
        idx = np.arange(len(occ))
        return np.where(occ, 0, idx - np.maximum.accumulate(np.where(occ, idx, -1)))

    # anyone detected -> at least LOW (AdaptiveSight: LOW, MID with a face, HIGH with gaze;
    # presence sensor: 100 %); nobody -> LOW, then OFF after the sleep time
    off = empty_for(detected) >= SLEEP_S * CTRL_HZ
    demand = {"adaptive": np.where(detected, att + 1, np.where(off, 0, 1)).astype(np.int8),
              "presence": np.where(detected, 2, np.where(off, 0, 1)).astype(np.int8)}
    out = {"impressions": len(looks), "hours": len(att) / CTRL_HZ / 3600}
    hourly = {}
    dur = (looks[:, 1] - looks[:, 0] + 1) / CTRL_HZ
    for name in STRATEGIES:
        state = run_policy(demand[name], adaptive_policy if name == "adaptive" else PRESENCE_POLICY)
        for lv in range(len(WATTS[name])):
            at = state == lv
            out[f"{name}_share_{lv}"] = at.mean()
            hourly[f"{name}_h_{lv}"] = np.bincount(hour, weights=at / CTRL_HZ / 3600, minlength=24)
        # time with the panel on (any level but OFF) during each true look
        cum = np.concatenate([[0], np.cumsum(state >= 1)])
        lit = (cum[looks[:, 1] + 1] - cum[looks[:, 0]]) / CTRL_HZ
        ret, iab = dur >= RETAIN_MIN_LOOK_S, dur >= IAB_MIN_S
        out[f"{name}_kept_05s"] = (lit[ret] >= RETAIN_MIN_LIT_S).mean() if ret.any() else np.nan
        out[f"{name}_kept_1s"] = (lit[iab] >= IAB_MIN_S).mean() if iab.any() else np.nan
    hourly["occupied"] = np.bincount(hour, weights=detected / CTRL_HZ / 3600, minlength=24)
    hourly["hours"] = np.bincount(hour, minlength=24) / CTRL_HZ / 3600
    return out, pd.DataFrame(hourly).rename_axis("hour").reset_index()


# --- screens -------------------------------------------------------------------------------------

def place_screens(scenario: str, data: Path, zone: ZoneConfig = ZoneConfig()) -> pd.DataFrame:
    """Place candidate screens on all recorded days of a site and label each with its real-day
    entrants and zone occupancy; write <data>/screen_positions/<site>_candidates.csv."""
    sc = S.build(scenario, data)
    lo, hi = sc.window
    sod = sc.rows.t % 86400
    rows = sc.rows[(sod >= lo) & (sod < hi)]
    cand = S.place_screens(sc.rows.x.to_numpy(), sc.rows.y.to_numpy())
    days = rows.t // 86400
    secs = days.nunique() * (hi - lo)
    x, y, p, t = rows.x.to_numpy(), rows.y.to_numpy(), rows.person_id.to_numpy(), rows.t.to_numpy()
    ent, occ = [], []
    for c in cand.itertuples():
        dx, dy = x - c.x, y - c.y
        inz = (np.hypot(dx, dy) <= zone.range_m) & (
            np.abs(wrap_angle(np.arctan2(dy, dx) - c.facing_angle)) <= np.deg2rad(zone.half_angle_deg))
        ent.append(len(np.unique(p[inz])) / days.nunique())
        occ.append(len(np.unique(t[inz])) / secs)
    cand = cand.assign(entrants_per_day=ent, occupied_real=occ)
    cand = cand.sort_values("entrants_per_day", ascending=False, ignore_index=True)
    f = data / "screen_positions" / f"{scenario}_candidates.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    cand.to_csv(f, index=False)
    print(f"[{scenario}] placed {len(cand)} candidate screens on {days.nunique()} days -> {f}")
    return cand


def load_screens(scenario: str, data: Path) -> pd.DataFrame:
    f = data / "screen_positions" / f"{scenario}_candidates.csv"
    if not f.exists():
        raise SystemExit(f"{f} missing: run with --place-only first")
    return pd.read_csv(f)


# --- run -------------------------------------------------------------------------------------------

def run(scenario: str, data: Path, seed: int = 7, sensor: SensorModel = SensorModel(),
        looks: LookModel = LookModel(), adaptive_policy=ADAPTIVE_POLICY, days_per_type: int | None = None,
        zone: ZoneConfig = ZoneConfig()) -> tuple[pd.DataFrame, pd.DataFrame]:
    sc = S.build(scenario, data, days_per_type)
    lo, hi = sc.window
    nf = int((hi - lo) * HZ)
    hour = ((lo + np.arange(nf) / HZ) // 3600).astype(int)
    screens = load_screens(scenario, data)
    dates = sorted((sc.rows.t // 86400).unique())
    print(f"[{scenario}] window {lo / 3600:.2f}-{hi / 3600:.2f} h, {len(screens)} screens, {len(dates)} days, "
          f"looks {looks}, sensor {sensor}", flush=True)
    srng, lrng = np.random.default_rng(seed + 1), np.random.default_rng(seed + 2)
    out, hourly = [], []
    for i, d in enumerate(dates):
        r = sc.rows[sc.rows.t // 86400 == d]
        fr = S.to_frames(r.assign(t=r.t % 86400))
        f = np.round((fr.local_s.to_numpy() - lo) * HZ).astype(int)
        ok = (f >= 0) & (f < nf)
        f, x, y, hd = f[ok], fr.x.to_numpy()[ok], fr.y.to_numpy()[ok], fr.heading.to_numpy()[ok]
        pers = pd.factorize(fr.person_id.to_numpy()[ok])[0]
        date = str(pd.Timestamp(d, unit="D").date())
        for s in screens.itertuples():
            k = {"scenario": scenario, "kind": "real", "day_type": pd.Timestamp(date).day_name(), "day": i,
                 "date": date, "screen": s.candidate_id}
            att, eps, entrants, occ_frames = demands(f, x, y, hd, pers, s, nf, zone, sensor, srng, looks, lrng)
            summary, per_hour = score(att, eps, hour, adaptive_policy)
            out.append({**k, "entrants": entrants, "occupied_true": occ_frames / nf, **summary})
            hourly.append(per_hour.assign(**k))
        print(f"  day {i + 1}/{len(dates)} {date}", flush=True)
    res = pd.DataFrame(out)
    res["looks_per_entrant"] = res.impressions / res.entrants.clip(lower=1)
    return res, pd.concat(hourly, ignore_index=True)


def _git_hash() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", required=True, choices=list(S.SITES))
    ap.add_argument("--data", type=Path, default=datasets.DATA)
    ap.add_argument("--out", type=Path, default=Path("results/runs"))
    ap.add_argument("--place-only", action="store_true", help="place and label the screens, then exit")
    ap.add_argument("--days-per-type", type=int, help="only N recorded days per weekday (quick test)")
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
    if a.place_only:
        place_screens(a.scenario, a.data)
        return
    sensor = SensorModel(a.recall, a.gaze_fp, a.gaze_fn)
    looks = LookModel(a.p_look, a.look_mean, start_bias=a.look_start_bias)
    policy = replace(ADAPTIVE_POLICY, delay_s=a.delay, wake_delay_s=a.wake_delay)
    res, hourly = run(a.scenario, a.data, a.seed, sensor, looks, policy, a.days_per_type)

    inputs = ("p_look", "look_mean", "look_start_bias", "recall", "gaze_fp", "gaze_fn", "delay", "wake_delay",
              "days_per_type")
    defaults = vars(ap.parse_args(["--scenario", a.scenario]))
    changed = [f"{k.replace('_', '')}{getattr(a, k):g}" for k in inputs if getattr(a, k) != defaults[k]]
    tag = a.tag or "_".join([a.scenario, *changed, f"seed{a.seed}"])
    a.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out / f"{tag}.csv", index=False)
    hourly.to_csv(a.out / f"{tag}_hourly.csv", index=False)
    screens = a.data / "screen_positions" / f"{a.scenario}_candidates.csv"
    manifest = {"tag": tag, "git": _git_hash(),
                "screens_sha1": hashlib.sha1(screens.read_bytes()).hexdigest()[:12],
                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                "sensor": asdict(sensor), "looks": asdict(looks), "adaptive_policy": asdict(policy),
                "presence_policy": asdict(PRESENCE_POLICY), "watts": {k: v.tolist() for k, v in WATTS.items()}}
    (a.out / f"{tag}.json").write_text(json.dumps(manifest, indent=1))
    print(res[["occupied_true", "looks_per_entrant", "adaptive_kept_05s", "adaptive_kept_1s"]].mean().round(4).to_string())
    print(f"wrote {a.out / tag}.csv (+ _hourly.csv, .json)")


if __name__ == "__main__":
    main()
