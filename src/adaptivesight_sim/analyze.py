"""Analysis of the simulation runs: final table, sensitivity (tornado),
break-even device power, per-screen differences and hourly profiles.

    python -m adaptivesight_sim.analyze --runs results/runs --out results/figures

Energy is recomputed from each strategy's time share at each level, so device power is set
here, not in the runs:
    baseline        panel at 100 %, no device;
    presence        ideal presence sensor, plus --presence-device-w always on (default 1 W);
    AdaptiveSight   plus its compute while the panel is on (--as-compute-w, 24 W), and the
                    measured rig total with the panel OFF (--as-off-w, 31.9 W).
Energy % = saving against the baseline. KPI-4 % = share of true looks of at least 1 s with the
panel on (any level but OFF) for at least 0.5 s of it. IAB 1 s % = the panel on for at least 1 s
of a look of at least 1 s. Intervals are 95 %, from a two-way bootstrap over days and screens.
A screen is busy when its zone is occupied at or above the break-even occupancy: the lowest
10-point occupancy bin from which AdaptiveSight and the presence sensor tie (within TIE_PTS)
or AdaptiveSight leads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from adaptivesight_sim.config import (ADAPTIVE_DELAY_S, ADAPTIVE_OFF_RIG_W, BASE_W, COMPUTE_W, OFF_W,
                                      PRESENCE_DEVICE_W, LookModel, SensorModel, panel_watts)
from adaptivesight_sim.scenarios import SITES

PANEL = {"presence": [OFF_W, panel_watts(20), panel_watts(100)],
         "adaptive": [OFF_W, panel_watts(20), panel_watts(50), panel_watts(90)]}
PAIR = ("presence", "adaptive")
LABEL = {"presence": "Ideal presence sensor (20 % then OFF after 20 s)",
         "adaptive": "AdaptiveSight (v1.1, LOW then OFF after 20 s)"}
# sensitivity inputs: manifest argument -> (label, base value)
INPUTS = {"p_look": ("Share of passers who look", LookModel.p_look),
          "look_mean": ("Look length (s)", LookModel.look_mean_s),
          "gaze_fp": ("Gaze false positives", SensorModel.gaze_fp),
          "gaze_fn": ("Gaze false negatives", SensorModel.gaze_fn),
          "recall": ("Detector recall", SensorModel.recall),
          "delay": ("AdaptiveSight delay (s)", ADAPTIVE_DELAY_S),
          "look_start_bias": ("Look start bias towards entry (β)", LookModel.start_bias)}
TIE_PTS = 1.0

# categorical palette, fixed order
C_AS, C_PRES, C_SITE1, C_SITE2 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


# --- loading ------------------------------------------------------------------------------------

def load_runs(runs: Path) -> pd.DataFrame:
    """One row per run: tag, site, seed, role (base / tornado / other), input, value, csv."""
    rows = []
    for j in sorted(runs.glob("*.json")):
        m = json.loads(j.read_text())
        a = m["args"]
        diff = {k: a[k] for k, (_, v) in INPUTS.items() if a[k] != v}
        if a.get("days_per_type") is not None:
            role, inp, val = "other", None, None
        elif not diff:
            role, inp, val = "base", None, None
        elif len(diff) == 1:
            role, (inp, val) = "tornado", next(iter(diff.items()))
        else:
            role, inp, val = "other", None, None
        rows.append({"tag": m["tag"], "site": a["scenario"], "seed": a["seed"], "role": role,
                     "input": inp, "value": val, "csv": j.with_suffix(".csv")})
    return pd.DataFrame(rows)


def strategy_watts(base: str, hw: dict) -> np.ndarray:
    w = np.array(PANEL[base], dtype=float)
    if base == "adaptive":
        w = w + hw["as_w"]
        w[0] = hw["as_off_w"]               # whole rig with the panel OFF
    else:
        w = w + hw["presence_w"]
    return w


def screen_days(csv: Path, hw: dict) -> pd.DataFrame:
    """Rows of one run with energy saving (_E), KPI-4 (_R) and IAB 1 s (_R1) in % per strategy."""
    r = pd.read_csv(csv)
    for s in [c[:-len("_share_0")] for c in r.columns if c.endswith("_share_0")]:
        w = strategy_watts(s, hw)
        shares = r[[f"{s}_share_{k}" for k in range(len(w))]].to_numpy()
        r[f"{s}_E"] = 100 * (1 - (shares * w).sum(axis=1) / BASE_W)
        r[f"{s}_R"] = 100 * r[f"{s}_kept_kpi4"]
        r[f"{s}_R1"] = 100 * r[f"{s}_kept_1s"]
    return r


# --- statistics ----------------------------------------------------------------------------------

def boot_mean(d: pd.DataFrame, col: str, B: int, rng) -> tuple[float, float, float]:
    """Mean over screen-days with a two-way (day x screen) bootstrap 95 % interval.
    Sites are resampled separately and pooled by screen-day count."""
    est = d[col].mean()
    if B == 0 or d.empty:
        return est, np.nan, np.nan
    sites = [g.pivot_table(index="date", columns="screen", values=col) for _, g in d.groupby("scenario")]
    draws = np.empty(B)
    for b in range(B):
        tot = n = 0.0
        for p in sites:
            v = p.to_numpy()
            sub = v[np.ix_(rng.integers(0, v.shape[0], v.shape[0]), rng.integers(0, v.shape[1], v.shape[1]))]
            tot += np.nansum(sub); n += np.isfinite(sub).sum()
        draws[b] = tot / n
    return est, *np.percentile(draws, [2.5, 97.5])


def breakeven_occupancy(occ: pd.Series, diff: pd.Series, width: float = 0.10) -> float:
    """Lowest occupancy bin edge from which every bin's mean difference is >= -TIE_PTS."""
    bins = np.floor(occ / width) * width
    m = diff.groupby(bins).mean().sort_index()
    ok = (m >= -TIE_PTS)[::-1].cummin()[::-1]
    return float(m.index[ok.to_numpy()].min()) if ok.any() else 1.0


def fmt(t) -> str:
    est, lo, hi = t
    return f"{est:.1f}" if np.isnan(lo) else f"{est:.1f} [{lo:.1f}, {hi:.1f}]"


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)])


# --- figures -------------------------------------------------------------------------------------

def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.5, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "font.family": "sans-serif"})


def _save(fig, out: Path, name: str):
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def fig_tornado(tor: pd.DataFrame, out: Path):
    """Both sites pooled: energy saving (left) and KPI-4 retention (right)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 1.2 + 0.38 * tor.input.nunique()), squeeze=False)
    order = None
    for ax, metric, kpi in zip(axes[0], ("E", "R"), (30.0, 100.0)):
        t = tor[tor.metric == metric].copy()
        base = t.base_value.iloc[0]
        t["span"] = (t.high_value - t.low_value).abs()
        if order is None:                 # order by energy span, kept for the KPI-4 panel
            order = list(t.sort_values("span").input)
        t = t.set_index("input").loc[order].reset_index()
        y = np.arange(len(t))
        xs = np.r_[t.low_value, t.high_value, base, kpi]
        x0, x1 = (28.0, 38.0) if metric == "E" else (96.0, 100.0)   # fixed ranges, KPI line in view
        off = 0.012 * (x1 - x0)
        for yi, row in zip(y, t.itertuples()):
            (lo, lo_lab), (hi, hi_lab) = sorted([(row.low_value, row.low_label), (row.high_value, row.high_label)])
            ax.barh(yi, max(hi - lo, 1e-9), left=lo, height=0.55, color=C_AS, alpha=0.85, edgecolor="none")
            box = dict(facecolor="white", edgecolor="none", pad=0.6)
            ax.text(lo - off, yi, lo_lab, ha="right", va="center", fontsize=6, color=INK2, bbox=box, zorder=4)
            ax.text(hi + off, yi, hi_lab, ha="left", va="center", fontsize=6, color=INK2, bbox=box, zorder=4)
        ax.axvline(base, color=INK, lw=1)
        ax.axvline(kpi, color=INK2, lw=1, ls="--")
        ax.set_yticks(y, t.label if metric == "E" else [""] * len(t))
        ax.set_xlabel("Energy saving, both sites (%)" if metric == "E" else "Attention retention, KPI-4, both sites (%)")
        ax.set_title("Energy (KPI-3)" if metric == "E" else "Attention retention (KPI-4)", loc="left", pad=14)
        ax.set_xlim(x0, x1)
        ax.set_ylim(-1.1, len(t) - 0.4)
        ax.grid(axis="y", visible=False)
        tr = ax.get_xaxis_transform()
        ax.text(base, 1.01, f"base {base:.{1 if metric == 'E' else 2}f}", transform=tr, fontsize=6, color=INK,
                ha="center", va="bottom")
        ax.text(kpi, 0.01, " KPI-3 30 %" if metric == "E" else "KPI-4 100 % ", transform=tr, fontsize=6,
                color=INK2, ha="left" if metric == "E" else "right", va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
    fig.tight_layout()
    _save(fig, out, "tornado")


def fig_breakeven(sc: pd.DataFrame, out: Path, rig_w: float):
    """Per screen: AdaptiveSight device power at which it ties the presence sensor."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for site, color, marker in zip(SITES, (C_SITE1, C_SITE2), ("o", "s")):
        g = sc[sc.scenario == site]
        if not g.empty:
            ax.scatter(100 * g.occupied_true, g.breakeven_w, s=22, color=color, marker=marker,
                       edgecolor="white", linewidth=0.6, label=SITES[site], zorder=3)
    ax.axhline(rig_w, color=INK, lw=1)
    ax.text(ax.get_xlim()[0], rig_w, f" lab rig {rig_w:g} W", ha="left", va="bottom", fontsize=6)
    ax.set_xlabel("Zone occupied, real days (% of operating hours)")
    ax.set_ylabel("AdaptiveSight device power at break-even (W)")
    ax.set_title("Device power at which AdaptiveSight ties the ideal presence sensor", loc="left")
    ax.set_ylim(0, max(rig_w, sc.breakeven_w.max()) * 1.12)
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save(fig, out, "breakeven_power")


def fig_difference(sc: pd.DataFrame, out: Path):
    """Per screen: AdaptiveSight minus presence-sensor saving against occupancy, with a linear fit."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    x, y = 100 * sc.occupied_true.to_numpy(), sc["diff"].to_numpy()
    for site, color, marker in zip(SITES, (C_SITE1, C_SITE2), ("o", "s")):
        g = (sc.scenario == site).to_numpy()
        if g.any():
            ax.scatter(x[g], y[g], s=22, color=color, marker=marker, edgecolor="white", linewidth=0.6,
                       label=SITES[site], zorder=3)
    if len(x) > 2:
        xx = np.linspace(x.min(), x.max(), 100)
        rng = np.random.default_rng(1)
        fits = np.array([np.polyval(np.polyfit(x[i], y[i], 1), xx)
                         for i in (rng.integers(0, len(x), len(x)) for _ in range(500))])
        ax.fill_between(xx, *np.percentile(fits, [2.5, 97.5], axis=0), color=INK2, alpha=0.15, lw=0)
        ax.plot(xx, np.polyval(np.polyfit(x, y, 1), xx), color=INK2, lw=1.2)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("Zone occupied, real days (% of operating hours)")
    ax.set_ylabel("AdaptiveSight − presence sensor saving (points)")
    ax.set_title("AdaptiveSight minus ideal presence sensor, per screen", loc="left")
    ax.legend(loc="best")
    fig.tight_layout()
    _save(fig, out, "screen_difference")


def fig_tradeoff(points: pd.DataFrame, out: Path):
    """Energy saving against KPI-4 retention, per strategy and site."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, points.site.nunique(), figsize=(3.4 * points.site.nunique(), 2.6), squeeze=False)
    for ax, (site, g) in zip(axes[0], points.groupby("site")):
        for p in g.itertuples():
            ax.errorbar(p.E, p.R, xerr=[[p.E - p.E_lo], [p.E_hi - p.E]], yerr=[[p.R - p.R_lo], [p.R_hi - p.R]],
                        fmt="D", color=C_PRES if p.strategy == "presence" else C_AS, ms=5, mec="white",
                        mew=0.6, elinewidth=1, capsize=0, label=LABEL[p.strategy])
        ax.axvline(30, color=INK2, lw=1, ls="--")
        ax.set_xlabel("Energy saving vs 100 % panel (%)")
        ax.set_ylabel("Attention retention, KPI-4 (%)")
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_title(SITES.get(site, site), loc="left")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    _save(fig, out, "energy_retention_tradeoff")


def fig_hourly(hourly: pd.DataFrame, out: Path, hw: dict):
    """Per site: occupancy and saving by hour of day (mean over screens and days)."""
    import matplotlib.pyplot as plt
    sites = list(hourly.scenario.unique())
    fig, axes = plt.subplots(2, len(sites), figsize=(3.4 * len(sites), 3.8), sharex="col", squeeze=False)
    for j, site in enumerate(sites):
        h = hourly[(hourly.scenario == site) & (hourly.hours > 0)].copy()
        for s in PAIR:
            w = strategy_watts(s, hw)
            h[f"{s}_E"] = 100 * (1 - sum(h[f"{s}_h_{k}"] * w[k] for k in range(len(w))) / (BASE_W * h.hours))
        h["occ"] = 100 * h.occupied / h.hours
        by_day = h.groupby(["hour", "day"])[["occ"] + [f"{s}_E" for s in PAIR]].mean()
        m, q = by_day.groupby("hour").mean(), by_day.groupby("hour").quantile([0.1, 0.9]).unstack()
        ax = axes[0][j]
        ax.plot(m.index, m.occ, color=INK2)
        ax.fill_between(m.index, q[("occ", 0.1)], q[("occ", 0.9)], color=INK2, alpha=0.15, lw=0)
        ax.set_ylabel("Zone occupied (%)")
        ax.set_title(SITES.get(site, site), loc="left")
        ax = axes[1][j]
        for s, c in zip(PAIR, (C_PRES, C_AS)):
            ax.plot(m.index, m[f"{s}_E"], color=c, label=LABEL[s])
            ax.fill_between(m.index, q[(f"{s}_E", 0.1)], q[(f"{s}_E", 0.9)], color=c, alpha=0.15, lw=0)
        ax.axhline(30, color=INK2, lw=1, ls="--")
        ax.set_ylabel("Energy saving (%)")
        ax.set_xlabel("Hour of day (local)")
        ax.set_xticks(range(int(m.index.min()), int(m.index.max()) + 1, 3))
    h, l = axes[1][0].get_legend_handles_labels()
    axes[1][0].legend(h, l, loc="upper center", fontsize=6, ncol=1, bbox_to_anchor=(0.5, -0.32))
    fig.text(0.01, -0.06, "Lines: mean over days; bands: 10th–90th percentile of days.", fontsize=6, color=INK2)
    fig.tight_layout()
    _save(fig, out, "hourly_profiles")


# --- main ------------------------------------------------------------------------------------------

def tornado_rows(site, metric, base_value, vals, inp) -> dict:
    if len(vals) == 1:
        vals.append((INPUTS[inp][1], base_value))
    vals.sort(key=lambda t: t[0])
    (lo_x, lo_v), (hi_x, hi_v) = vals[0], vals[-1]
    return {"site": site, "metric": metric, "input": inp, "label": INPUTS[inp][0], "base_value": base_value,
            "low_x": lo_x, "low_value": lo_v, "high_x": hi_x, "high_value": hi_v,
            "low_label": f"{lo_x:g}", "high_label": f"{hi_x:g}"}


def analyze(runs: Path, out: Path, hw: dict, B: int = 1000, busy_occ: float | None = None):
    meta = load_runs(runs)
    base = meta[meta.role == "base"]
    if base.empty:
        raise SystemExit(f"no base run in {runs}")
    rng = np.random.default_rng(0)
    pres, adap = PAIR
    base_rows = pd.concat([screen_days(c, hw) for c in base.csv])

    # busy screens: per-screen occupancy against the AdaptiveSight - presence difference
    per = base_rows.groupby(["scenario", "screen"])[["occupied_true", f"{pres}_E", f"{adap}_E"]].mean()
    busy_occ = busy_occ if busy_occ is not None else breakeven_occupancy(per.occupied_true, per[f"{adap}_E"] - per[f"{pres}_E"])
    print(f"busy threshold: zone occupied >= {100 * busy_occ:.0f} % of operating hours")
    labels = {site: g.droplevel(0) >= busy_occ for site, g in per.occupied_true.groupby(level=0)}
    base_rows["busy"] = [bool(labels[s].get(k, False)) for s, k in zip(base_rows.scenario, base_rows.screen)]
    # seeds: average the replicates of each screen-day before resampling
    cols = [c for c in base_rows.columns if c.endswith(("_E", "_R", "_R1"))] + ["occupied_true"]
    base_sd = base_rows.groupby(["scenario", "date", "screen", "busy"], as_index=False)[cols].mean()

    table, points = [], []
    for site in list(base_sd.scenario.unique()) + ["all"]:
        d = base_sd if site == "all" else base_sd[base_sd.scenario == site]
        for name, g in [("Busy", d[d.busy]), ("Not busy", d[~d.busy]), ("Aggregate (KPI)", d)]:
            n = g.screen.nunique() if site != "all" else len(g.groupby(["scenario", "screen"]))
            row = {"Site": SITES.get(site, "All sites"), "Screens": n, "Row": name}
            for s, title in zip(PAIR, ("Presence sensor", "AdaptiveSight")):
                row[f"{title} Energy %"] = fmt(boot_mean(g, f"{s}_E", B, rng)) if len(g) else "–"
                row[f"{title} KPI-4 %"] = fmt(boot_mean(g, f"{s}_R", B, rng)) if len(g) else "–"
                row[f"{title} IAB 1 s %"] = fmt(boot_mean(g, f"{s}_R1", B, rng)) if len(g) else "–"
            table.append(row)
        if site != "all":
            for s in PAIR:
                e, r_ = boot_mean(d, f"{s}_E", B, rng), boot_mean(d, f"{s}_R", B, rng)
                points.append({"site": site, "strategy": s, "E": e[0], "E_lo": e[1], "E_hi": e[2],
                               "R": r_[0], "R_lo": r_[1], "R_hi": r_[2]})
    table = pd.DataFrame(table)

    # tornado: AdaptiveSight saving and KPI-4 per one-at-a-time run, per site and pooled
    tor, tg = [], meta[meta.role == "tornado"]
    for site, g in tg.groupby("site"):
        for metric in ("E", "R"):
            b = base_sd[base_sd.scenario == site][f"{adap}_{metric}"].mean()
            for inp, gi in g.groupby("input"):
                vals = [(r.value, screen_days(r.csv, hw)[f"{adap}_{metric}"].mean()) for r in gi.itertuples()]
                tor.append(tornado_rows(site, metric, b, vals, inp))
    for metric in ("E", "R"):
        b = base_sd[f"{adap}_{metric}"].mean()
        for inp, gi in tg.groupby("input"):
            if gi.site.nunique() < base_sd.scenario.nunique():
                continue
            vals = [(v, pd.concat([screen_days(c, hw) for c in gv.csv])[f"{adap}_{metric}"].mean())
                    for v, gv in gi.groupby("value")]
            tor.append(tornado_rows("all", metric, b, vals, inp))
    tor = pd.DataFrame(tor)

    # per screen: difference and the AdaptiveSight device power at which the two tie
    sc = base_sd.groupby(["scenario", "screen"], as_index=False)[[f"{pres}_E", f"{adap}_E", "occupied_true"]].mean()
    sc["diff"] = sc[f"{adap}_E"] - sc[f"{pres}_E"]
    sc["breakeven_w"] = hw["as_w"] + sc["diff"] * BASE_W / 100   # 1 W always on = 100 / BASE_W points

    _style()
    out.mkdir(parents=True, exist_ok=True)
    if not tor.empty and (tor.site == "all").any():
        fig_tornado(tor[tor.site == "all"], out)
    fig_breakeven(sc, out, hw["as_w"])
    fig_difference(sc, out)
    fig_tradeoff(pd.DataFrame(points), out)
    hourly = pd.concat([pd.read_csv(str(c).replace(".csv", "_hourly.csv"))
                        for c in base.sort_values("seed").groupby("site").head(1).csv])
    fig_hourly(hourly, out, hw)
    table.to_csv(out / "final_table.csv", index=False)
    (out / "final_table.md").write_text(to_md(table) + "\n")
    tor.to_csv(out / "tornado.csv", index=False)
    sc.to_csv(out / "screens.csv", index=False)
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=Path("results/runs"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    ap.add_argument("--presence-device-w", type=float, default=PRESENCE_DEVICE_W)
    ap.add_argument("--as-compute-w", type=float, default=COMPUTE_W, help="AdaptiveSight compute while the panel is on")
    ap.add_argument("--as-off-w", type=float, default=ADAPTIVE_OFF_RIG_W, help="AdaptiveSight rig total with the panel OFF")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap replicates")
    ap.add_argument("--busy-occ", type=float, help="fixed busy threshold (share of hours); default: break-even")
    a = ap.parse_args()
    hw = {"presence_w": a.presence_device_w, "as_w": a.as_compute_w, "as_off_w": a.as_off_w}
    print(to_md(analyze(a.runs, a.out, hw, a.boot, a.busy_occ)))


if __name__ == "__main__":
    main()
