"""Trajectory libraries for a site: simulated walks from the floor plan, without recorded tracks.

    python -m adaptivesight_sim.trajectories --site sites/my_spot --generator jupedsim --n 600
    python -m adaptivesight_sim.trajectories --site sites/my_spot --generator physped \\
        --physped-csv path/to/simulated_trajectories/*.csv

Both write <site>/library_<generator>.parquet (traj, door, exit, t, x, y; 1 Hz, t from 0), which
adaptivesight_sim.site turns into whole days by shifting one trajectory onto each arrival.

jupedsim  JuPedSim (collision-free speed model). Needs only the site: the walkable polygon, the
          doors and, optionally, stops. Each agent enters at a door (by in_share), may visit stops
          (each with its probability, standing for a sampled dwell time) and leaves at another
          door (by out_share). Agents are released one per spawn_s, so they barely interact; the
          library is a sample of independent walks. Install: pip install -e .[sim]
physped   Optional: the Langevin model of Pouw et al. (see README, "Citation"), installed in its
          own environment. Its potential is learned from recorded tracks, so it applies to a site
          that has them (or a fitted potential), in the same metre frame as the site. Run its
          simulation with sample_state 0 (entry states), export the trajectories as CSV
          (Pid, t, xf, yf) and convert them here. Each trajectory's door is the door nearest its
          first point.

A library is built once and reused. After a change to the floor plan, doors, stops or speed, run
this command again to rebuild it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from adaptivesight_sim.site import Site, load

AGENT_RADIUS = 0.2


def _random_point(poly, rng, tries: int = 1000):
    from shapely.geometry import Point
    x0, y0, x1, y1 = poly.bounds
    for _ in range(tries):
        p = Point(rng.uniform(x0, x1), rng.uniform(y0, y1))
        if poly.contains(p):
            return p.x, p.y
    c = poly.representative_point()
    return c.x, c.y


def _inside(poly, walk_in):
    """poly within the agent-safe walkable area; if it has none, a small disc at the closest
    safe point to it."""
    from shapely.ops import nearest_points
    a = poly.intersection(walk_in)
    if a.area > 0.05:
        return a
    return nearest_points(walk_in, poly.centroid)[0].buffer(0.3).intersection(walk_in)


def jupedsim_library(site: Site, n: int = 600, seed: int = 0, dt: float = 0.01, spawn_s: float = 1.0,
                     max_trip_s: float = 1800.0, verbose: bool = True) -> pd.DataFrame:
    import jupedsim as jps
    from shapely.geometry import Polygon

    rng = np.random.default_rng(seed)
    walk = site.walkable
    walk_in = walk.buffer(-(AGENT_RADIUS + 0.05))
    doors = site.door_shapes()
    names = list(doors)
    door_in = {k: _inside(v, walk_in) for k, v in doors.items()}
    door_exit = {k: v.intersection(walk).convex_hull for k, v in doors.items()}   # JuPedSim: convex exits
    stops = [(s, _inside(Polygon(s.polygon), walk_in)) for s in site.stops]
    p_in = np.array([d.in_share for d in site.doors], float); p_in /= p_in.sum()
    out_share = np.array([d.out_share for d in site.doors], float)

    sim = jps.Simulation(model=jps.CollisionFreeSpeedModel(), geometry=walk, dt=dt)
    exit_stage = {k: sim.add_exit_stage(door_exit[k]) for k in names}

    # the agents to release: entrance, stops (waypoint, dwell), exit, speed
    plan = []
    for i in range(n):
        d_in = rng.choice(len(names), p=p_in)
        w = out_share.copy()
        if len(names) > 1:
            w[d_in] = 0.0
        d_out = rng.choice(len(names), p=w / w.sum())
        visits = []
        for s, area in stops:
            if rng.random() < s.p:
                visits.append((_random_point(area, rng), max(0.0, rng.normal(s.dwell_mean_s, s.dwell_sd_s))))
        rng.shuffle(visits)
        if d_in == d_out and not visits:   # single door: walk to a random spot and come back
            visits.append((_random_point(walk_in, rng), 0.0))
        speed = float(np.clip(rng.normal(site.speed_mean, site.speed_sd), 0.5, 2.0))
        plan.append((names[d_in], names[d_out], visits, speed))

    per_s = round(1 / dt)
    pending = list(range(n))
    agent_of, meta, rec = {}, {}, []
    released = 0
    tick = 0
    while pending or sim.agent_count() > 0:
        now = tick                                   # whole seconds of simulated time
        if pending and now >= released * spawn_s:
            i = pending[0]
            d_in, d_out, visits, speed = plan[i]
            stages = [sim.add_waypoint_stage(p, 0.5) for p, _ in visits] + [exit_stage[d_out]]
            j = jps.JourneyDescription(stages)
            for a, b in zip(stages[:-1], stages[1:]):
                j.set_transition_for_stage(a, jps.Transition.create_fixed_transition(b))
            jid = sim.add_journey(j)
            try:
                aid = sim.add_agent(jps.CollisionFreeSpeedModelAgentParameters(
                    journey_id=jid, stage_id=stages[0], position=_random_point(door_in[d_in], rng),
                    desired_speed=speed, radius=AGENT_RADIUS))
            except Exception:
                aid = None                            # spawn spot occupied: try again next second
            if aid is not None:
                pending.pop(0)
                released += 1
                agent_of[aid] = i
                meta[aid] = {"stage_dwell": dict(zip(stages[:-1], (dw for _, dw in visits))),
                             "stage": stages[0], "resume": None, "speed": speed, "born": now}
        for ag in sim.agents():
            m = meta[ag.id]
            if ag.stage_id != m["stage"]:                     # reached a stop waypoint
                dwell = m["stage_dwell"].get(m["stage"], 0.0)
                m["stage"] = ag.stage_id
                if dwell > 0:
                    ag.model.desired_speed = 0.0
                    m["resume"] = now + dwell
            if m["resume"] is not None and now >= m["resume"]:
                ag.model.desired_speed = m["speed"]
                m["resume"] = None
            rec.append((agent_of[ag.id], now - m["born"], ag.position[0], ag.position[1]))
            if now - m["born"] > max_trip_s:                   # stuck: drop it
                sim.mark_agent_for_removal(ag.id)
                m["stuck"] = True
        sim.iterate(per_s)
        tick += 1
        if verbose and tick % 300 == 0:
            print(f"  t={tick} s, released {released}/{n}, walking {sim.agent_count()}", flush=True)
    stuck = {agent_of[a] for a, m in meta.items() if m.get("stuck")}
    lib = pd.DataFrame(rec, columns=["traj", "t", "x", "y"])
    lib = lib[~lib.traj.isin(stuck)]
    lib["door"] = [plan[i][0] for i in lib.traj]
    lib["exit"] = [plan[i][1] for i in lib.traj]
    if verbose:
        print(f"jupedsim: {lib.traj.nunique()} trajectories ({len(stuck)} stuck, dropped), "
              f"median trip {lib.groupby('traj').t.max().median():.0f} s")
    return lib[["traj", "door", "exit", "t", "x", "y"]]


def physped_library(site: Site, csvs: list[Path]) -> pd.DataFrame:
    """physped simulated trajectories (Pid, t in s, xf, yf) -> library at 1 Hz."""
    from shapely.geometry import Point
    frames = []
    for k, f in enumerate(csvs):
        d = pd.read_csv(f, usecols=["Pid", "t", "xf", "yf"]).dropna()
        d = d[np.isfinite(d[["t", "xf", "yf"]]).all(axis=1)]
        d["traj"] = k * 10**6 + d.Pid.astype(int)
        frames.append(d)
    d = pd.concat(frames)
    d["t"] = d.t - d.groupby("traj").t.transform("min")
    d["s"] = np.floor(d.t)
    d = d.sort_values(["traj", "t"]).drop_duplicates(["traj", "s"])
    doors = site.door_shapes()
    first = d.groupby("traj").first()
    last = d.groupby("traj").last()

    def nearest(r):
        p = Point(r.xf, r.yf)
        return min(doors, key=lambda k: doors[k].distance(p)) if doors else ""
    lib = pd.DataFrame({"traj": d.traj, "t": d.s, "x": d.xf, "y": d.yf})
    lib["door"] = lib.traj.map(first.apply(nearest, axis=1))
    lib["exit"] = lib.traj.map(last.apply(nearest, axis=1))
    print(f"physped: {lib.traj.nunique()} trajectories from {len(csvs)} files")
    return lib[["traj", "door", "exit", "t", "x", "y"]]


def library_path(site: Site, generator: str) -> Path:
    return site.root / f"library_{generator}.parquet"


def load_library(site: Site, generator: str, n: int = 600, seed: int = 0) -> pd.DataFrame:
    """The site's library for a generator; JuPedSim builds it when missing."""
    f = library_path(site, generator)
    if not f.exists():
        if generator != "jupedsim":
            raise SystemExit(f"{f} missing: build it with python -m adaptivesight_sim.trajectories "
                             f"--site {site.root} --generator {generator} ...")
        jupedsim_library(site, n, seed).to_parquet(f, index=False)
    return pd.read_parquet(f)


def main():
    ap = argparse.ArgumentParser(description="Build a site's trajectory library.")
    ap.add_argument("--site", type=Path, required=True)
    ap.add_argument("--generator", choices=["jupedsim", "physped"], default="jupedsim")
    ap.add_argument("--n", type=int, default=600, help="jupedsim: trajectories to simulate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dt", type=float, default=0.01, help="jupedsim time step, s")
    ap.add_argument("--physped-csv", type=Path, nargs="+", help="physped simulated-trajectory CSVs")
    a = ap.parse_args()
    site = load(a.site)
    if a.generator == "jupedsim":
        lib = jupedsim_library(site, a.n, a.seed, a.dt)
    else:
        if not a.physped_csv:
            ap.error("--physped-csv is required for --generator physped")
        lib = physped_library(site, a.physped_csv)
    f = library_path(site, a.generator)
    lib.to_parquet(f, index=False)
    print(f"wrote {f}")


if __name__ == "__main__":
    main()
