"""Draws flow.png:  python docs/figures/make_flow.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, INK2, BLUE, ORANGE, GREY = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#8a8983"
fig, ax = plt.subplots(figsize=(11, 4.3))
ax.set_xlim(0, 110); ax.set_ylim(0, 43); ax.axis("off")


def box(x, y, w, h, title, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=matplotlib.colors.to_rgba(color, 0.10), ec=color, lw=1.4))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=10, weight="bold", color=INK)
    ax.text(x + w / 2, y + (h - 4) / 2, text, ha="center", va="center", fontsize=8.5, color=INK2, linespacing=1.35)


def arrow(x0, y0, x1, y1, color=GREY):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, shrinkA=0, shrinkB=0))


ax.text(1, 40.5, "Replay path: recorded trajectories", fontsize=10, weight="bold", color=BLUE)
box(1, 26, 20, 12, "Public datasets", "ATC shopping mall\nHB station hall", BLUE)
box(27, 26, 22, 12, "Recorded days", "download, clean,\n1 Hz positions", BLUE)

ax.text(1, 17.5, "Simulation path: no trajectories needed", fontsize=10, weight="bold", color=ORANGE)
box(1, 3, 20, 12, "Your site", "floor plan, doors,\nfootfall counts", ORANGE)
box(27, 3, 22, 12, "Simulated days", "arrivals from the counts,\nwalks from JuPedSim", ORANGE)

box(57, 11, 26, 20, "Replay engine", "candidate screens\nlook and sensor models\npanel policy (3 strategies)\nmeasured power curve", INK2)
box(90, 11, 19, 20, "Results", "energy saving\nattention retention\nIAB 1 s retention\nper screen and day", INK2)

arrow(21, 32, 27, 32, BLUE); arrow(21, 9, 27, 9, ORANGE)
arrow(49, 32, 57, 25, BLUE); arrow(49, 9, 57, 17, ORANGE)
arrow(83, 21, 90, 21)
fig.savefig(Path(__file__).with_name("flow.png"), dpi=170, bbox_inches="tight", facecolor="white")
