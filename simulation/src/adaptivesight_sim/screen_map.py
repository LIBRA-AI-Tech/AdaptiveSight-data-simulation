"""Screen map: each candidate screen as an arrow in its facing direction, coloured by the
AdaptiveSight energy saving, next to a heatmap of its zone occupancy over the day.

    python -m adaptivesight_sim.screen_map --runs results/runs --out results/figures

Saving classes: 0-20 % (red), 21-35 % (yellow), 36 % or more (green), on the saving rounded to
a whole percent. Occupancy is the mean share of each hour with someone detected in the zone,
over the recorded days (base run, first seed). The grey background is the density of the
recorded positions (needs the data cache; it is left out without it).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from adaptivesight_sim import analyze as A
from adaptivesight_sim import datasets, scenarios

CLASSES = [(0, 20, "#d03b3b", "0–20 %"), (21, 35, "#e8b100", "21–35 %"), (36, 100, "#2e9e5b", "≥ 36 %")]


def saving_class(e: float) -> tuple[str, str]:
    r = int(round(e))
    for lo, hi, color, label in CLASSES:
        if r <= hi:
            return color, label
    return CLASSES[-1][2], CLASSES[-1][3]


def screen_table(runs: Path, hw: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per screen: mean AdaptiveSight saving over days and seeds; per screen and hour: occupancy."""
    meta = A.load_runs(runs)
    base = meta[meta.role == "base"]
    rows = pd.concat([A.screen_days(c, hw) for c in base.csv])
    per = rows.groupby(["scenario", "screen"], as_index=False)[["adaptive_E", "occupied_true"]].mean()
    hourly = pd.concat([pd.read_csv(str(c).replace(".csv", "_hourly.csv"))
                        for c in base.sort_values("seed").groupby("site").head(1).csv])
    h = hourly[hourly.hours > 0].groupby(["scenario", "screen", "hour"])[["occupied", "hours"]].sum()
    occ = (100 * h.occupied / h.hours).rename("occ").reset_index()
    return per, occ


def floor_density(site: str, data: Path, cell: float = 0.5):
    try:
        raw, _ = datasets.load_atc(data) if site == "atc" else datasets.load_czech(data)
    except SystemExit:
        return None
    x, y = raw.x.to_numpy(), raw.y.to_numpy()
    xe = np.arange(np.nanmin(x), np.nanmax(x) + cell, cell)
    ye = np.arange(np.nanmin(y), np.nanmax(y) + cell, cell)
    H, _, _ = np.histogram2d(x, y, bins=[xe, ye])
    return np.log1p(H).T, (xe[0], xe[-1], ye[0], ye[-1])


def fig_screen_map(per: pd.DataFrame, occ: pd.DataFrame, data: Path, out: Path, sites: list[str] | None = None,
                   occupancy: bool = True):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    A._style()
    sites = [s for s in (sites or scenarios.SITES) if s in set(per.scenario)]
    cols = 2 if occupancy else 1
    fig, axes = plt.subplots(len(sites), cols, figsize=(11 if occupancy else 7, 5.2 * len(sites)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.35, 1] if occupancy else [1]})
    vmax = float(min(100, 10 * np.ceil(occ.occ.max() / 10)))
    for i, site in enumerate(sites):
        pos = pd.read_csv(data / "screen_positions" / f"{site}_candidates.csv")
        p = per[per.scenario == site].merge(pos, left_on="screen", right_on="candidate_id")
        p = p.sort_values("adaptive_E", ascending=False, ignore_index=True)
        p["color"] = [saving_class(e)[0] for e in p.adaptive_E]

        ax = axes[i][0]
        bg = floor_density(site, data)
        if bg is not None:
            ax.imshow(bg[0], origin="lower", extent=bg[1], cmap="Greys", alpha=0.45, interpolation="nearest")
        L = 1.6
        ax.quiver(p.x, p.y, L * np.cos(p.facing_angle), L * np.sin(p.facing_angle), color=p.color,
                  angles="xy", scale_units="xy", scale=1, width=0.006, headwidth=4, headlength=4.5,
                  edgecolor="white", linewidth=0.4, zorder=3)
        for r in p.itertuples():
            ax.text(r.x - 0.9 * np.cos(r.facing_angle), r.y - 0.9 * np.sin(r.facing_angle), str(r.candidate_id),
                    fontsize=4.5, color=A.INK2, ha="center", va="center", zorder=4)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"{scenarios.SITES[site]}: screens coloured by AdaptiveSight energy saving", loc="left")
        handles = [Line2D([0], [0], marker=">", ls="", color=c, markersize=7, label=lab) for _, _, c, lab in CLASSES]
        ax.legend(handles=handles, title="Energy saving", loc="best", fontsize=6, title_fontsize=7,
                  frameon=True, facecolor="white", edgecolor=A.GRID)

        if not occupancy:
            continue
        ax = axes[i][1]
        hours = sorted(occ[occ.scenario == site].hour.unique())
        grid = (occ[occ.scenario == site].pivot(index="screen", columns="hour", values="occ")
                .reindex(index=p.candidate_id, columns=hours))
        im = ax.imshow(grid.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest",
                       extent=(hours[0] - 0.5, hours[-1] + 0.5, len(p) - 0.5, -0.5))
        # saving class of each row, as a strip left of the heatmap
        for k, c in enumerate(p.color):
            ax.add_patch(plt.Rectangle((hours[0] - 1.3, k - 0.5), 0.7, 1, color=c, clip_on=False))
        ax.set_xlim(hours[0] - 0.5, hours[-1] + 0.5)
        ax.set_yticks(range(len(p)), [f"{c} ({e:.0f} %)" for c, e in zip(p.candidate_id, p.adaptive_E)], fontsize=4.5)
        ax.tick_params(axis="y", pad=20, length=0)
        ax.set_xticks(hours[::2])
        ax.set_xlabel("Hour of day (local)")
        ax.set_ylabel("Screen (saving), highest saving first")
        ax.set_title("Zone occupancy over the day", loc="left")
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("Zone occupied (% of the hour)")
    fig.tight_layout()
    name = "screen_map" if len(sites) > 1 else f"screen_map_{sites[0]}"
    A._save(fig, out, name if occupancy else name + "_saving")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=Path("results/runs"))
    ap.add_argument("--data", type=Path, default=datasets.DATA)
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    ap.add_argument("--presence-device-w", type=float, default=A.PRESENCE_DEVICE_W)
    ap.add_argument("--as-compute-w", type=float, default=A.COMPUTE_W)
    ap.add_argument("--as-off-w", type=float, default=A.ADAPTIVE_OFF_RIG_W)
    ap.add_argument("--no-occupancy", action="store_true", help="map only, without the hourly occupancy heatmap")
    ap.add_argument("--sites", nargs="+", choices=list(scenarios.SITES), help="default: both sites")
    a = ap.parse_args()
    hw = {"presence_w": a.presence_device_w, "as_w": a.as_compute_w, "as_off_w": a.as_off_w}
    per, occ = screen_table(a.runs, hw)
    fig_screen_map(per, occ, a.data, a.out, a.sites, occupancy=not a.no_occupancy)
    counts = per.assign(cls=[saving_class(e)[1] for e in per.adaptive_E]).groupby(["scenario", "cls"]).size()
    print(counts.to_string())


if __name__ == "__main__":
    main()
