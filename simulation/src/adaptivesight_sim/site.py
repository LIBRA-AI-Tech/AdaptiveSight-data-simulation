"""A spot to estimate without recorded trajectories: floor plan, doors, footfall counts.

A site is a directory with a site.json:

    {
      "name": "my_mall_atrium",
      "walkable": "walkable.wkt",           # walkable area in metres (polygon, holes = obstacles)
      "doors": [                            # where people enter and leave
        {"name": "north", "polygon": [[x, y], ...], "in_share": 0.6, "out_share": 0.5},
        {"name": "south", "polygon": [[x, y], ...], "in_share": 0.4, "out_share": 0.5}
      ],
      "stops": [                            # optional: places where some people stand a while
        {"name": "kiosk", "polygon": [[x, y], ...], "p": 0.15, "dwell_mean_s": 40, "dwell_sd_s": 30}
      ],
      "speed_mean": 1.25, "speed_sd": 0.25, # optional: free walking speed, m/s
      "hours": [9, 21],                     # optional: operating window; default from the counts
      "footfall": "footfall.csv",           # people entering per 15 min or per hour
      "screens": "screens.csv"              # optional: x, y, facing_angle[, candidate_id]
    }

footfall.csv has one row per bin: bin_start (local time, "2026-03-02 09:15"), count, and an
optional door column (counts per door; without it the in_share of the doors splits them). The
bin width is read from the bin starts, so 15-min and hourly counts both work. Every date in the
file is one simulated day.

    python -m adaptivesight_sim.site sites/my_spot     # draws sites/my_spot/site.png to check the spec

A day is built from a trajectory library (adaptivesight_sim.trajectories): each arrival takes a
random library trajectory that starts at its door, shifted to its arrival time. People are
assumed not to interact, which holds well below ~0.5 person/m2.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from adaptivesight_sim import scenarios as S


@dataclass
class Door:
    name: str
    polygon: list
    in_share: float = 1.0
    out_share: float = 1.0


@dataclass
class Stop:
    name: str
    polygon: list
    p: float
    dwell_mean_s: float
    dwell_sd_s: float = 0.0


@dataclass
class Site:
    root: Path
    name: str
    walkable_wkt: str
    doors: list[Door]
    stops: list[Stop] = field(default_factory=list)
    speed_mean: float = 1.25
    speed_sd: float = 0.25
    hours: tuple[float, float] | None = None
    footfall: str = "footfall.csv"
    screens: str | None = None

    # --- geometry ------------------------------------------------------------------------------
    @property
    def walkable(self):
        from shapely import wkt
        return wkt.loads(self.walkable_wkt)

    def door_shapes(self) -> dict:
        from shapely.geometry import Polygon
        return {d.name: Polygon(d.polygon) for d in self.doors}

    # --- inputs --------------------------------------------------------------------------------
    def counts(self) -> pd.DataFrame:
        c = pd.read_csv(self.root / self.footfall, parse_dates=["bin_start"])
        if "door" not in c:
            c["door"] = ""
        return c.sort_values("bin_start", ignore_index=True)

    def bin_seconds(self, c: pd.DataFrame | None = None) -> float:
        c = self.counts() if c is None else c
        d = c.drop_duplicates("bin_start").groupby(c.bin_start.dt.date).bin_start.diff().dt.total_seconds()
        return float(d[d > 0].min()) if (d > 0).any() else 3600.0

    def window(self) -> tuple[float, float]:
        """Operating window (seconds of the local day): `hours`, else the hours whose mean
        count reaches scenarios.WINDOW_SHARE of the peak hour."""
        if self.hours is not None:
            return float(self.hours[0]) * 3600, float(self.hours[1]) * 3600
        c = self.counts()
        h = c.groupby([c.bin_start.dt.date, c.bin_start.dt.hour])["count"].sum().groupby(level=1).mean()
        busy = h.index[h >= S.WINDOW_SHARE * h.max()]
        return float(busy.min()) * 3600, float(busy.max() + 1) * 3600

    def screen_file(self) -> Path:
        return self.root / (self.screens or "screens.csv")

    def dates(self) -> list:
        return sorted(self.counts().bin_start.dt.date.unique())

    # --- io --------------------------------------------------------------------------------------
    def save(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "walkable.wkt").write_text(self.walkable_wkt)
        spec = {"name": self.name, "walkable": "walkable.wkt",
                "doors": [d.__dict__ for d in self.doors], "stops": [s.__dict__ for s in self.stops],
                "speed_mean": self.speed_mean, "speed_sd": self.speed_sd, "hours": self.hours,
                "footfall": self.footfall, "screens": self.screens}
        f = self.root / "site.json"
        f.write_text(json.dumps(spec, indent=1))
        return f


def load(root: Path | str) -> Site:
    root = Path(root)
    spec = json.loads((root / "site.json").read_text())
    w = spec["walkable"]
    wkt = (root / w).read_text() if (root / w).exists() else w
    return Site(root=root, name=spec.get("name", root.name), walkable_wkt=wkt,
                doors=[Door(**d) for d in spec["doors"]], stops=[Stop(**s) for s in spec.get("stops", [])],
                speed_mean=spec.get("speed_mean", 1.25), speed_sd=spec.get("speed_sd", 0.25),
                hours=tuple(spec["hours"]) if spec.get("hours") else None,
                footfall=spec.get("footfall", "footfall.csv"), screens=spec.get("screens"))


# --- arrivals and days ------------------------------------------------------------------------------

def arrivals(site: Site, date, rng: np.random.Generator, resample: bool = False) -> pd.DataFrame:
    """Arrivals of one day: door and time (seconds of the local day), uniform inside each bin.
    resample: Poisson around each count instead of the count itself."""
    c = site.counts()
    c = c[c.bin_start.dt.date == date]
    width = site.bin_seconds()
    names = [d.name for d in site.doors]
    share = np.array([d.in_share for d in site.doors], float)
    share = share / share.sum()
    out = []
    for r in c.itertuples():
        n = rng.poisson(r.count) if resample else int(round(r.count))
        if n <= 0:
            continue
        t0 = r.bin_start.hour * 3600 + r.bin_start.minute * 60 + r.bin_start.second
        door = (np.full(n, r.door) if r.door else rng.choice(names, size=n, p=share))
        out.append(pd.DataFrame({"door": door, "t": t0 + rng.uniform(0, width, n)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame({"door": [], "t": []})


class Library:
    """Trajectories at 1 Hz from t = 0: traj, door, t, x, y."""

    def __init__(self, lib: pd.DataFrame):
        lib = lib.sort_values(["traj", "t"], ignore_index=True)
        self.t, self.x, self.y = (lib[c].to_numpy(float) for c in ("t", "x", "y"))
        ids = lib.traj.to_numpy()
        starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        self.start, self.len = starts, np.diff(np.r_[starts, len(lib)])
        self.door = lib.door.to_numpy()[starts]
        self.by_door = {d: np.flatnonzero(self.door == d) for d in np.unique(self.door)}

    def day(self, arr: pd.DataFrame, day_epoch_s: float, rng: np.random.Generator) -> pd.DataFrame:
        """Samples (person_id, time, x, y) for one day of arrivals."""
        pick = np.empty(len(arr), int)
        doors = arr.door.to_numpy()
        for d in np.unique(doors):
            pool = self.by_door.get(d)
            if pool is None or not len(pool):
                pool = np.arange(len(self.start))       # door without library trajectories
            m = doors == d
            pick[m] = rng.choice(pool, size=m.sum())
        lens = self.len[pick]
        idx = np.repeat(self.start[pick] - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(lens.sum())
        who = np.repeat(np.arange(len(arr)), lens)
        return pd.DataFrame({"person_id": who, "time": day_epoch_s + arr.t.to_numpy()[who] + self.t[idx],
                             "x": self.x[idx], "y": self.y[idx]})


def days(site: Site, lib: Library, seed: int, resample: bool = False, n_days: int | None = None):
    """Yield (date, 1 Hz rows with heading) per day of the footfall file."""
    rng = np.random.default_rng(seed)
    for date in site.dates()[:n_days]:
        epoch = (pd.Timestamp(date) - pd.Timestamp(0)) / pd.Timedelta(seconds=1)
        samples = lib.day(arrivals(site, date, rng, resample), epoch, rng)
        yield date, S.prepare(samples, 0.0)


# --- screens -------------------------------------------------------------------------------------------

def place_screens(site: Site, cell: float = 0.5, step_m: float = 3.0) -> pd.DataFrame:
    """Candidate screens every ~step_m along the walkable-area boundary (outline and obstacles),
    facing the open floor: the same rule as scenarios.place_screens, on the floor plan instead of
    the trajectory density."""
    from shapely import contains_xy
    w = site.walkable
    x0, y0, x1, y1 = w.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1 + cell, cell) + cell / 2, np.arange(y0, y1 + cell, cell) + cell / 2,
                         indexing="ij")
    free = contains_xy(w, gx, gy)
    # scenarios.place_screens reads the walkable cells from recorded positions: give it five
    # positions (its minimum) at the centre of every walkable cell, and one at the grid corner
    x, y = (np.r_[g[free].min() - cell / 2, np.repeat(g[free], 5)] for g in (gx, gy))
    return S.place_screens(x, y, cell, step_m, min_share=0).round({"x": 3, "y": 3})


def plot(site: Site, out: Path):
    import matplotlib.pyplot as plt
    from shapely.plotting import plot_polygon
    fig, ax = plt.subplots(figsize=(9, 7))
    plot_polygon(site.walkable, ax=ax, facecolor="#e6e5e0", edgecolor="#52514e", add_points=False)
    for name, p in site.door_shapes().items():
        plot_polygon(p, ax=ax, facecolor="#2a78d6", alpha=0.5, add_points=False)
        ax.annotate(name, (p.centroid.x, p.centroid.y), ha="center")
    from shapely.geometry import Polygon
    for s in site.stops:
        p = Polygon(s.polygon)
        plot_polygon(p, ax=ax, facecolor="#eb6834", alpha=0.5, add_points=False)
        ax.annotate(s.name, (p.centroid.x, p.centroid.y), ha="center")
    f = site.screen_file()
    if f.exists():
        sc = pd.read_csv(f)
        ax.quiver(sc.x, sc.y, np.cos(sc.facing_angle), np.sin(sc.facing_angle), color="#0b0b0b", scale=40, width=0.003)
    ax.set_aspect("equal")
    ax.set_title(f"{site.name}: walkable area, doors (blue), stops (orange), screens")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    s = load(sys.argv[1])
    plot(s, s.root / "site.png")
    print(f"wrote {s.root / 'site.png'}")
