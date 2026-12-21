"""Build a site (floor plan, doors, stops, footfall counts) from a recorded dataset.

    python -m adaptivesight_sim.make_site --scenario atc --out sites/atc --bin-min 15

Used to check the simulation path: the same spot replayed from its recorded trajectories and from
trajectories simulated from only its floor plan and counts. Everything is read off the tracks:

    walkable   cells (0.5 m) with enough recorded positions, as a polygon (the same occupancy rule
               as screen placement);
    doors      clusters (2 m cells) of track starts within EDGE_M of the outline that hold at least
               MIN_DOOR_SHARE of those starts; in_share from the starts, out_share from the track ends;
    stops      share of tracks standing (< STOP_MS) for at least STOP_MIN_S, their dwell, and the
               clusters where they stand;
    footfall   tracks starting in a door (--count doors) or all tracks (--count all), per day
               and bin (--bin-min, 15 or 60);
    screens    the dataset's candidate screens, copied, so results compare screen by screen.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from adaptivesight_sim import datasets
from adaptivesight_sim import scenarios as S
from adaptivesight_sim.site import Door, Site, Stop, plot

CELL = 0.5
DOOR_CELL = 2.0
EDGE_M = 3.0
MIN_DOOR_SHARE = 0.02
MAX_DOORS = 10
STOP_MS = 0.3
STOP_MIN_S = 10
MAX_STOPS = 6
DENSE_SHARE = 0.3     # a cluster cell holds at least this share of the 99th-percentile cell


def _components(mask: np.ndarray) -> list[np.ndarray]:
    """4-connected components of a boolean grid, as arrays of cell indices."""
    seen = np.zeros_like(mask)
    comps = []
    for start in np.argwhere(mask):
        if seen[tuple(start)]:
            continue
        stack, cells = [tuple(start)], []
        seen[tuple(start)] = True
        while stack:
            i, j = stack.pop()
            cells.append((i, j))
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= a < mask.shape[0] and 0 <= b < mask.shape[1] and mask[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
        comps.append(np.array(cells))
    return comps


def _cells_polygon(cells: np.ndarray, x0: float, y0: float, cell: float):
    import shapely
    boxes = shapely.box(x0 + cells[:, 0] * cell, y0 + cells[:, 1] * cell,
                        x0 + (cells[:, 0] + 1) * cell, y0 + (cells[:, 1] + 1) * cell)
    return shapely.union_all(boxes)


def walkable_polygon(x: np.ndarray, y: np.ndarray):
    from shapely.geometry import Polygon
    x0, y0 = x.min(), y.min()
    ix = ((x - x0) / CELL).astype(int); iy = ((y - y0) / CELL).astype(int)
    occ = np.zeros((ix.max() + 1, iy.max() + 1), int)
    np.add.at(occ, (ix, iy), 1)
    free = occ >= max(5, 3e-5 * len(x))
    comps = sorted(_components(free), key=len)
    poly = _cells_polygon(comps[-1], x0, y0, CELL)
    if poly.geom_type != "Polygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    holes = [h for h in poly.interiors if Polygon(h).area >= 1.0]
    return Polygon(poly.exterior, holes).simplify(0.25)


def clusters(px, py, x0, y0, cell, min_share, max_n):
    """Dense clusters of points: (polygon, share of the points) for the largest ones."""
    ix = ((px - x0) / cell).astype(int); iy = ((py - y0) / cell).astype(int)
    H = np.zeros((ix.max() + 1, iy.max() + 1), int)
    np.add.at(H, (ix, iy), 1)
    dense = H >= max(3, DENSE_SHARE * np.percentile(H[H > 0], 99))
    out = []
    for c in _components(dense):
        share = H[c[:, 0], c[:, 1]].sum() / len(px)
        if share >= min_share:
            out.append((_cells_polygon(c, x0, y0, cell).buffer(cell / 2, join_style="mitre").simplify(0.2), share))
    return sorted(out, key=lambda t: -t[1])[:max_n]


def build(scenario: str, data: Path, out: Path, bin_min: int = 15, days_per_type: int | None = None,
          count: str = "doors") -> Site:
    import shapely
    sc = S.build(scenario, data, days_per_type)
    r = sc.rows
    print(f"[{scenario}] {r.person_id.nunique()} tracks, {len(r)} rows")
    walk = walkable_polygon(r.x.to_numpy(), r.y.to_numpy())

    g = r.groupby("person_id", sort=False)
    first, last = g.first(), g.last()
    x0, y0 = r.x.min(), r.y.min()
    edge = walk.exterior
    near = shapely.distance(edge, shapely.points(first.x.to_numpy(), first.y.to_numpy())) <= EDGE_M
    door_cl = clusters(first.x.to_numpy()[near], first.y.to_numpy()[near], x0, y0, DOOR_CELL,
                       MIN_DOOR_SHARE, MAX_DOORS)
    door_polys = [p for p, _ in door_cl]
    fin = np.array([shapely.contains_xy(p, first.x.to_numpy(), first.y.to_numpy()) for p in door_polys])
    lin = np.array([shapely.contains_xy(p, last.x.to_numpy(), last.y.to_numpy()) for p in door_polys])
    doors = [Door(f"d{k}", [list(map(float, c)) for c in p.exterior.coords],
                  float(fin[k].sum() / fin.sum()), float(max(lin[k].sum(), 1) / max(lin.sum(), 1)))
             for k, p in enumerate(door_polys)]
    in_door = fin.any(axis=0)
    print(f"  {len(doors)} doors; {in_door.mean():.0%} of tracks start in one, {lin.any(axis=0).mean():.0%} end in one")

    # walking speed and stops (1 Hz rows)
    dt = g.t.shift(-1) - r.t
    v = np.hypot(g.x.shift(-1) - r.x, g.y.shift(-1) - r.y) / dt
    v = v.where(dt == 1)
    moving = v[v >= STOP_MS]
    per_track = moving.groupby(r.person_id).median().dropna()
    slow = (v < STOP_MS).to_numpy()
    run_id = (pd.Series(slow).ne(pd.Series(slow).shift()) | r.person_id.ne(r.person_id.shift())).cumsum()
    runs = pd.DataFrame({"p": r.person_id, "run": run_id.to_numpy(), "slow": slow, "x": r.x, "y": r.y})
    runs = runs[runs.slow].groupby("run").agg(p=("p", "first"), n=("x", "size"), x=("x", "mean"), y=("y", "mean"))
    stops_r = runs[runs.n >= STOP_MIN_S]
    p_stop = stops_r.p.nunique() / r.person_id.nunique()
    stops = []
    if len(stops_r):
        for k, (poly, share) in enumerate(clusters(stops_r.x.to_numpy(), stops_r.y.to_numpy(), x0, y0, DOOR_CELL,
                                                   0.03, MAX_STOPS)):
            inside = shapely.contains_xy(poly, stops_r.x.to_numpy(), stops_r.y.to_numpy())
            d = stops_r.n[inside]
            stops.append(Stop(f"s{k}", [list(map(float, c)) for c in poly.exterior.coords],
                              float(p_stop * share), float(d.mean()), float(d.std(ddof=0))))
    print(f"  speed {per_track.mean():.2f} +- {per_track.std():.2f} m/s; {p_stop:.0%} of tracks stop "
          f">= {STOP_MIN_S} s, {len(stops)} stop areas")

    # footfall: door entries per bin
    t0 = pd.to_datetime(first.t[in_door] if count == "doors" else first.t, unit="s")
    counts = t0.dt.floor(f"{bin_min}min").value_counts().sort_index()
    full = pd.concat([pd.Series(0, index=pd.date_range(d, periods=86400 // (60 * bin_min), freq=f"{bin_min}min"))
                      for d in sorted(set(counts.index.normalize()))])
    full.update(counts)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"bin_start": full.index.strftime("%Y-%m-%d %H:%M"), "count": full.to_numpy().astype(int)}) \
        .to_csv(out / "footfall.csv", index=False)
    cand = data / "screen_positions" / f"{scenario}_candidates.csv"
    screens = None
    if cand.exists():
        shutil.copy(cand, out / "screens.csv")
        screens = "screens.csv"
    site = Site(root=out, name=out.name, walkable_wkt=walk.wkt, doors=doors, stops=stops,
                speed_mean=float(per_track.mean()), speed_sd=float(per_track.std()),
                hours=(sc.window[0] / 3600, sc.window[1] / 3600), footfall="footfall.csv", screens=screens)
    f = site.save()
    print(f"wrote {f} (+ walkable.wkt, footfall.csv{', screens.csv' if screens else ''})")
    return site


def main():
    ap = argparse.ArgumentParser(description="Build a site from a recorded dataset.")
    ap.add_argument("--scenario", required=True, choices=list(S.SITES))
    ap.add_argument("--data", type=Path, default=datasets.DATA)
    ap.add_argument("--out", type=Path, required=True, help="site directory to write")
    ap.add_argument("--bin-min", type=int, default=15, choices=[15, 30, 60], help="footfall bin, minutes")
    ap.add_argument("--days-per-type", type=int, help="only N recorded days per weekday")
    ap.add_argument("--count", choices=["doors", "all"], default="doors",
                    help="footfall: tracks starting in a door, or every track (fragments included)")
    a = ap.parse_args()
    site = build(a.scenario, a.data, a.out, a.bin_min, a.days_per_type, a.count)
    plot(site, a.out / "site.png")


if __name__ == "__main__":
    main()
