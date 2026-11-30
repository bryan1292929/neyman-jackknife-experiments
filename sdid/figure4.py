"""Figure 4 (Section 6.3): the panel setting. Left: the first randomization of the Table 3 run
(30 granted requests). Right: pre-treatment Y_it(0) of three pairs of neighboring units, marked
a, b, c on the map.

Usage: python figure4.py  ->  figure4.pdf, figure4.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection

from sdid import SEED, KEY_DRAW, T0, n, get_panel, draw_granted

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
GRANTED, NEIGHBOR, SPOKE, DONOR, EXCLUDED = "#1a4f99", "#a8c8ee", "#7aa9e0", "#8c8a83", "#d6d4cc"
PAIR_COLORS = ("#eb6834", "#1baf7a", "#8a4fd1")

panel = get_panel(0)
world = panel.world
pos, Y_pre = world["pos"], world["Y_pre"]
granted = draw_granted(np.random.default_rng([SEED, KEY_DRAW, 0, 0]))     # randomization 0 of the Table 3 run
_, _, donors = panel.sample(granted)
i, j = np.nonzero(np.triu(world["adj"], 1))
edges = np.column_stack([i, j])
status = np.full(n, 3)                                        # 0 granted, 1 treated neighbor, 2 donor, 3 excluded
status[world["B1"][:, granted].any(1)] = 1
status[granted] = 0
status[donors] = 2

fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), layout="constrained", width_ratios=(1, 1.05))
fig.get_layout_engine().set(w_pad=0.02, wspace=0.0)

# left: the assignment
ax = axes[0]
spoke = (status[edges[:, 0]] == 0) | (status[edges[:, 1]] == 0)    # edges from a granted unit
ax.add_collection(LineCollection(pos[edges[~spoke]], colors="#e4e3dd", linewidths=0.35, zorder=0))
ax.add_collection(LineCollection(pos[edges[spoke]], colors=SPOKE, linewidths=0.9, zorder=1))
points = {}
for code, color, size in ((3, EXCLUDED, 6), (2, DONOR, 8), (1, NEIGHBOR, 12), (0, GRANTED, 30)):
    k = status == code
    points[code] = ax.scatter(pos[k, 0], pos[k, 1], s=size, c=color, lw=0, zorder=2 + (code == 0))
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
ax.margins(0.01)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_title(f"One assignment ({len(granted)} granted requests)", color=INK)
ax.legend([points[0], points[2]],
          [f"granted ($T_i = 1$) ({(status == 0).sum()})", f"donor ($C_i = 1$) ({(status == 2).sum()})"],
          frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, handletextpad=0.2,
          columnspacing=1.2, borderaxespad=0.0, markerscale=1.3)

# right: three far-apart pairs of close neighbors
ax = axes[1]
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(MUTED)
ax.tick_params(colors=MUTED, length=3)
ax.grid(True, axis="y", color=GRID, lw=0.6)
t = np.arange(1, T0 + 1)
length = np.linalg.norm(pos[edges[:, 0]] - pos[edges[:, 1]], axis=1)
short = edges[length < np.quantile(length, 0.25)]             # candidate pairs: the shortest quarter of edges
mid = pos[short].mean(1)
chosen = [int(np.random.default_rng(6).integers(len(short)))]
for _ in range(2):                                            # greedy farthest-point choice
    chosen.append(int(np.argmax(np.min(np.linalg.norm(mid[:, None] - mid[chosen][None], axis=2), axis=1))))
center, span = pos.mean(0), np.ptp(pos, 0).max()
for k, color, letter in zip(chosen, PAIR_COLORS, "abc"):
    for unit, style in zip(short[k], ("-", "--")):
        ax.plot(t, Y_pre[unit], marker="o", ls=style, color=color, ms=2.0, lw=1.12)
    axes[0].plot(*pos[short[k]].T, color=color, lw=2.0, marker="o", ms=4.5, mec="white", mew=0.6,
                 solid_capstyle="round", zorder=4)
    toward = (center - mid[k]) / (np.linalg.norm(center - mid[k]) + 1e-12)   # labels sit toward the center
    axes[0].text(*(mid[k] + 0.045 * span * toward), letter, color=color, fontsize=9, fontweight="bold",
                 ha="center", va="center", zorder=5,
                 path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    ax.text(T0 + 0.3, Y_pre[short[k], -1].mean(), letter, color=color, fontsize=9, fontweight="bold",
            ha="left", va="center")
ax.set_xlim(0.6, T0 + 0.7)
ax.set_xticks(t)
ax.set_xlabel(f"pre-treatment $t$ ($T_0 = {T0}$)", color=MUTED)
ax.set_title(r"pre-treatment $Y_{it}(\mathbf{0})$: three pairs of neighbors", color=INK)
fig.savefig("figure4.pdf", bbox_inches="tight", metadata={"CreationDate": None})   # no timestamp
fig.savefig("figure4.png", dpi=200, bbox_inches="tight")
