"""The two sites on one common basis: ATC mall (retail) and Czech HB (railway station hall).

Both datasets go through the same steps:
  1. tracks shorter than MIN_TRACK_S are dropped (fragment filter);
  2. positions at 1 Hz; walking direction = direction of the displacement to the next
     sample (gap <= GAP_S); below STILL_M per second the last direction is held;
  3. positions interpolated to frames at HZ, direction held within each second.
The operating window is the recorded span of the day, cut to the hours whose mean arrivals
reach WINDOW_SHARE of the peak hour.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from adaptivesight_sim import datasets
from adaptivesight_sim.config import HZ

GAP_S = 3.0
MIN_TRACK_S = 5.0
STILL_M = 0.15
WINDOW_SHARE = 0.10
SITES = {"atc": "ATC mall (retail)", "czech_hb": "Czech HB (rail hall)"}


@dataclass
class Scenario:
    name: str
    rows: pd.DataFrame              # 1 Hz: person_id, t (local s since epoch), x, y, heading
    window: tuple[float, float]     # operating window, seconds of the local day


def _pick_days(dates: list[str], days_per_type: int | None) -> list[str]:
    """The first `days_per_type` dates of each weekday (all when None)."""
    if days_per_type is None:
        return sorted(dates)
    by: dict[str, list[str]] = {}
    for d in sorted(dates):
        by.setdefault(pd.Timestamp(d).day_name(), []).append(d)
    return sorted(d for v in by.values() for d in v[:days_per_type])


def prepare(samples: pd.DataFrame, utc_offset_s: float) -> pd.DataFrame:
    """Raw samples -> fragment-filtered 1 Hz rows with walking direction, in local seconds."""
    s = samples[["person_id", "time", "x", "y"]].copy()
    dur = s.groupby("person_id").time.agg(lambda t: t.max() - t.min())
    s = s[s.person_id.isin(dur.index[dur >= MIN_TRACK_S])]
    s["t"] = np.floor(s.time + utc_offset_s)
    s = s.sort_values(["person_id", "t"]).drop_duplicates(["person_id", "t"])
    g = s.groupby("person_id", sort=False)
    dt = g.t.shift(-1) - s.t
    dx, dy = g.x.shift(-1) - s.x, g.y.shift(-1) - s.y
    moving = (dt > 0) & (dt <= GAP_S) & (np.hypot(dx, dy) >= STILL_M * dt)
    s["heading"] = np.where(moving, np.arctan2(dy, dx), np.nan)
    s["heading"] = s.groupby("person_id", sort=False).heading.ffill()
    s["heading"] = s.groupby("person_id", sort=False).heading.bfill()
    return s[["person_id", "t", "x", "y", "heading"]].reset_index(drop=True)


def to_frames(s: pd.DataFrame) -> pd.DataFrame:
    """1 Hz rows -> HZ frames: positions interpolated inside gaps <= GAP_S, direction held.
    Adds local_s (seconds of the local day)."""
    s = s.sort_values(["person_id", "t"])
    g = s.groupby("person_id", sort=False)
    dt = (g.t.shift(-1) - s.t).to_numpy()
    dx = (g.x.shift(-1) - s.x).to_numpy(); dy = (g.y.shift(-1) - s.y).to_numpy()
    linked = (dt > 0) & (dt <= GAP_S)
    n_sub = np.where(linked, np.nan_to_num(dt) * HZ, 1).round().astype(int).clip(min=1)
    rep = np.repeat(np.arange(len(s)), n_sub)
    j = np.concatenate([np.arange(n) for n in n_sub]) / np.repeat(n_sub, n_sub)
    frac = np.where(np.repeat(linked, n_sub), j, 0.0)
    t = s.t.to_numpy()[rep] + frac * np.repeat(np.nan_to_num(dt), n_sub)
    return pd.DataFrame({
        "person_id": s.person_id.to_numpy()[rep],
        "local_s": t % 86400,
        "x": s.x.to_numpy()[rep] + frac * np.repeat(np.nan_to_num(dx), n_sub),
        "y": s.y.to_numpy()[rep] + frac * np.repeat(np.nan_to_num(dy), n_sub),
        "heading": s.heading.to_numpy()[rep],
    })


def hourly_arrivals(rows: pd.DataFrame) -> pd.Series:
    """Mean arrivals (first appearance of each track) per hour of the day, over the days."""
    span = rows.groupby("person_id").t.agg(["min", "max"])
    span = span[span["max"] - span["min"] >= MIN_TRACK_S]   # on the whole-second times
    first = pd.to_datetime(span["min"], unit="s")
    per_day = first.groupby([first.dt.date, first.dt.hour]).size()
    return per_day.groupby(level=1).mean().reindex(range(24), fill_value=0)


def operating_window(rows: pd.DataFrame) -> tuple[float, float]:
    """Recorded span of the day, cut to hours with >= WINDOW_SHARE of the peak mean arrivals."""
    hourly = hourly_arrivals(rows)
    busy = hourly.index[hourly >= WINDOW_SHARE * hourly.max()]
    sod = rows.t % 86400
    lo = max(sod.quantile(0.0005), busy.min() * 3600)
    hi = min(sod.quantile(0.9995), (busy.max() + 1) * 3600)
    return float(lo), float(hi)


def build(name: str, data: Path = datasets.DATA, days_per_type: int | None = None) -> Scenario:
    """days_per_type: only the first N recorded days of each weekday (quick tests)."""
    if name == "atc":
        raw, off = datasets.load_atc(data, _pick_days(list(datasets.ATC_DAYS), days_per_type))
    elif name == "czech_hb":
        dates = [str(d.date()) for d in pd.date_range(datasets.CZECH_START, periods=datasets.CZECH_DAYS)]
        raw, off = datasets.load_czech(data, _pick_days(dates, days_per_type))
    else:
        raise ValueError(name)
    rows = prepare(raw, off)
    return Scenario(name, rows, operating_window(rows))


def place_screens(x, y, cell=0.5, step_m=3.0, min_share=3e-5) -> pd.DataFrame:
    """Occupancy image -> walkable-area boundary -> a candidate every ~step_m, facing the free
    space (mean direction of the walkable cells within 2.5 m)."""
    x0, y0 = x.min(), y.min()
    ix = ((x - x0) / cell).astype(int); iy = ((y - y0) / cell).astype(int)
    occ = np.zeros((ix.max() + 3, iy.max() + 3), int)
    np.add.at(occ, (ix + 1, iy + 1), 1)
    free = occ >= max(5, min_share * len(x))
    nb = np.zeros_like(free)
    for sx, sy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        nb |= ~np.roll(np.roll(free, sx, 0), sy, 1)
    pts = np.argwhere(free & nb)
    pts = pts[np.random.default_rng(0).permutation(len(pts))]
    chosen = []
    for p in pts:
        if all(np.hypot(*(p - q)) * cell >= step_m for q in chosen):
            chosen.append(p)
    fi = np.argwhere(free)
    out = []
    for p in chosen:
        dv = fi - p
        v = dv[np.hypot(dv[:, 0], dv[:, 1]) * cell <= 2.5].mean(0)
        if np.hypot(*v) > 1e-6:
            out.append(dict(x=x0 + (p[0] - 0.5) * cell, y=y0 + (p[1] - 0.5) * cell,
                            facing_angle=float(np.arctan2(v[1], v[0]))))
    s = pd.DataFrame(out)
    s["candidate_id"] = range(len(s))
    return s
