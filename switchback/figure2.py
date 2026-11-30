"""Figure 2 (Section 6.1): potential outcomes of the switchback experiment.

Top: one assignment of the first 10 blocks at c = 0, with the observed Y_t over Y_t(1) and Y_t(0).
Below: Y_t(1) and Y_t(0) at c = -1, 0, 1, with the sd of Y_t(1) - Y_t(0) over all T steps.

Usage: python figure2.py  ->  figure2.pdf, figure2.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from switchback import T, m, b, L, outcomes, arm_baselines

plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.titlesize": 9, "axes.titleweight": "normal"})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
BLUE, ORANGE = "#2a78d6", "#eb6834"                              # control arm, treated arm
N_SHOWN = 10                                                     # blocks shown
W_SHOWN = np.array([0, 1, 1, 0, 1, 0, 0, 1, 0, 1])               # the assignment in the top panel


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=3)


n_shown = N_SHOWN * L
t = np.arange(1, n_shown + 1)
Y1, Y0, sd_tau = {}, {}, {}
for c in (-1.0, 0.0, 1.0):
    eps0, eps1 = arm_baselines(c)
    Y1[c], Y0[c] = outcomes(np.ones(T), eps0, eps1), outcomes(np.zeros(T), eps0, eps1)
    sd_tau[c] = np.std(Y1[c] - Y0[c])
eps0, eps1 = arm_baselines(0.0)
Y_obs = outcomes(np.repeat(W_SHOWN, L).astype(float), eps0[:n_shown], eps1[:n_shown])

fig = plt.figure(figsize=(7.2, 4.5))
grid = fig.add_gridspec(4, 1, height_ratios=[1.3, 1, 1, 1], hspace=0.42)

ax = fig.add_subplot(grid[0])
style(ax)
for j, w in enumerate(W_SHOWN):
    if w:
        ax.axvspan(j * L + 0.5, (j + 1) * L + 0.5, color=ORANGE, alpha=0.08, lw=0)
    if j > 0:
        ax.axvspan(j * L + 0.5, j * L + b + 0.5, facecolor="none", edgecolor=MUTED, hatch="////", lw=0,
                   alpha=0.35)
ax.plot(t, Y0[0.0][:n_shown], color=BLUE, lw=0.8, alpha=0.35, label=r"$Y_t(\mathbf{0})$")
ax.plot(t, Y1[0.0][:n_shown], color=ORANGE, lw=0.8, alpha=0.35, label=r"$Y_t(\mathbf{1})$")
ax.plot(t, Y_obs, color=INK, lw=1.0, label=r"observed $Y_t$")
ax.set_xlim(1, n_shown)
ax.set_ylim(-4.2, 9.0)
ax.set_yticks([0, 5])
ax.tick_params(labelbottom=False)
ax.set_ylabel("outcome", color=MUTED)
handles, labels = ax.get_legend_handles_labels()
handles += [Patch(facecolor=ORANGE, alpha=0.15, lw=0), Patch(facecolor="none", edgecolor=MUTED, hatch="////", lw=0)]
labels += ["treated block", rf"burn-in ($b = {b}$)"]
ax.legend(handles, labels, frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2,
          fontsize=7.5, handlelength=1.6, columnspacing=1.2)
ax.set_title(rf"One assignment of blocks 1–{N_SHOWN}, $c = 0$", loc="left", color=INK, pad=17)

for row, c in enumerate((-1.0, 0.0, 1.0)):
    ax = fig.add_subplot(grid[row + 1])
    style(ax)
    ax.plot(t, Y0[c][:n_shown], color=BLUE, lw=1.0, label=r"$Y_t(\mathbf{0})$")
    ax.plot(t, Y1[c][:n_shown], color=ORANGE, lw=1.0, label=r"$Y_t(\mathbf{1})$")
    ax.set_xlim(1, n_shown)
    ax.set_ylim(-4.2, 8.2)
    ax.tick_params(labelbottom=(row == 2))
    ax.set_title(rf"$c = {c:g}$:  sd of $Y_t(\mathbf{{1}}) - Y_t(\mathbf{{0}})$ = {sd_tau[c]:.2f}",
                 loc="left", color=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    if row == 0:
        ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 0.98), fontsize=7.5,
                  borderaxespad=0)
    if row == 2:
        ax.set_xlabel(f"time step t (first {N_SHOWN} of {m} blocks)", color=MUTED)

fig.savefig("figure2.pdf", bbox_inches="tight", metadata={"CreationDate": None})   # no timestamp
fig.savefig("figure2.png", dpi=200, bbox_inches="tight")
