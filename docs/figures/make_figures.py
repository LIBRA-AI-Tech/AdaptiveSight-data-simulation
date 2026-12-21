"""Draws saving.png and protocol.png:  python docs/figures/make_figures.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).parent
INK, INK2, BLUE, LIGHT, ORANGE = "#0b0b0b", "#52514e", "#2a78d6", "#9cc3f0", "#eb6834"

# --- energy saving: mean and 95 % interval, from the reference results ------------------------------
SITES = ["Shopping mall\n(73 screens)", "Station hall\n(32 screens)", "Both\n(105 screens)"]
PRESENCE = [(27.1, 21.9, 32.3), (63.9, 61.1, 66.7), (41.1, 37.5, 44.7)]
ADAPTIVE = [(25.5, 21.0, 30.6), (53.8, 51.8, 55.7), (36.2, 33.2, 39.2)]
fig, ax = plt.subplots(figsize=(8, 3.8))
for k, (vals, color, label) in enumerate([(PRESENCE, ORANGE, "Ideal presence sensor"),
                                          (ADAPTIVE, BLUE, "AdaptiveSight, 24 W prototype")]):
    m, lo, hi = np.array(vals).T
    x = np.arange(3) + (k - 0.5) * 0.32
    ax.bar(x, m, 0.3, color=color, label=label, yerr=[m - lo, hi - m], ecolor=INK2, capsize=3, error_kw={"lw": 1})
    for xi, mi, h in zip(x, m, hi):
        ax.text(xi, h + 1.2, f"{mi:.0f} %", ha="center", fontsize=9, color=INK)
m, lo, hi = 47.2, 44.2, 50.2
ax.bar(2.48, m, 0.3, color=LIGHT, label="AdaptiveSight, 10 W device (projected)", yerr=[[m - lo], [hi - m]],
       ecolor=INK2, capsize=3, error_kw={"lw": 1})
ax.text(2.48, hi + 1.2, "47 %", ha="center", fontsize=9, color=INK)
ax.set_xticks([0, 1, 2.16], SITES); ax.set_ylim(0, 80); ax.set_ylabel("Energy saving (%)")
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=0)
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
fig.savefig(HERE / "saving.png", dpi=170, bbox_inches="tight", facecolor="white")
plt.close(fig)

# --- mapping benchmark protocol ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 3.7))
ax.set_xlim(0, 110); ax.set_ylim(0, 37); ax.set_aspect("equal"); ax.axis("off")


def head(x, n, title):
    ax.text(x, 34, f"{n}  {title}", fontsize=10.5, weight="bold", color=INK, ha="center")


def arrow(x0, x1, y=19):
    ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", color="#8a8983", lw=1.6))


head(13, 1, "Stand")
ax.add_patch(Rectangle((3, 28), 20, 1.6, fc=INK2))
ax.text(13, 30.6, "screen", ha="center", fontsize=8.5, color=INK2)
for d, y in ((2, 22), (3, 16), (4, 10)):
    for x in (13, 20):
        xx = 13 + (x - 13) * (28 - y) / 18
        ax.plot(xx, y, "o", ms=9, color=BLUE)
    ax.text(5, y, f"{d} m", fontsize=9, color=INK2, va="center")
ax.text(13, 4, "3 distances × 2 angles\n= 6 sessions", ha="center", fontsize=9, color=INK2)
arrow(26, 31)

head(46, 2, "Look at 16 targets")
ax.add_patch(Rectangle((33, 13), 26, 14.6, fc="#eef4fc", ec=INK2, lw=1.5))
for i in range(4):
    for j in range(4):
        ax.plot(35.5 + i * 7, 15 + j * 3.55, "o", ms=6, color=ORANGE if (i, j) == (2, 2) else LIGHT)
ax.text(46, 4, "each target: 3.5 s to settle,\n5 s recorded", ha="center", fontsize=9, color=INK2)
arrow(61, 66)

head(76, 3, "Fit the mapping")
ax.add_patch(FancyBboxPatch((68, 13), 16, 14.6, boxstyle="round,pad=0,rounding_size=1", fc="#eef4fc", ec=BLUE, lw=1.4))
ax.text(76, 20.3, "gaze vector\n→ affine map →\nscreen point", ha="center", va="center", fontsize=9, color=INK2)
ax.text(76, 4, "keep the session only if it\npasses the admission checks", ha="center", fontsize=9, color=INK2)
arrow(86, 91)

head(100, 4, "Score")
ax.add_patch(FancyBboxPatch((92, 13), 16, 14.6, boxstyle="round,pad=0,rounding_size=1", fc="#fdeee8", ec=ORANGE, lw=1.4))
ax.text(100, 20.3, "mapping error\n÷\nscreen diagonal", ha="center", va="center", fontsize=9, color=INK2)
ax.text(100, 4, "mean over the sessions\ntarget: below 5 %", ha="center", fontsize=9, color=INK2)
fig.savefig(HERE / "protocol.png", dpi=170, bbox_inches="tight", facecolor="white")
