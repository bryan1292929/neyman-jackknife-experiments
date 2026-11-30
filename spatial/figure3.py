"""Figure 3 (Section 6.2): tau_i = Y_i(1) - Y_i(0) at c = -1 and the K = 32 parts of the Neyman Jackknife.
Left: tau_i of each unit. Right: each part filled with its mean of tau_i.

Also prints the graph summaries quoted in Section 6.2: mean degree, mean |V_k| and mean |D_k|.

Usage: python figure3.py  ->  figure3.pdf, figure3.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.spatial import cKDTree

from spatial import K, B1, pos, partition, kept_nj, potential_outcomes

MUTED, GRID, INK = "#52514e", "#e1e0d9", "#0b0b0b"
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#2a78d6", "#f0efec", "#e34948"])
F = 0.5                                                          # figure drawn at 9.6 x 4.5 in, scaled by F
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 6, "axes.titlesize": 6, "axes.linewidth": 0.8 * F,
                     "ytick.major.width": 0.8 * F, "ytick.major.size": 3.5 * F})

Y1, Y0, _ = potential_outcomes(-1.0)
tau_i = Y1 - Y0
part = partition()
tau_part = np.bincount(part, tau_i) / np.bincount(part)          # mean of tau_i over each part
coo = B1.tocoo()
edges = np.column_stack([coo.row, coo.col])[coo.row < coo.col]

# k-means parts are exactly the nearest-centroid cells, so each pixel is labeled by its nearest centroid
lo, hi = pos.min(0), pos.max(0)
gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 1000), np.linspace(lo[1], hi[1], 1000))
centroids = np.array([pos[part == k].mean(0) for k in range(K)])
label = cKDTree(centroids).query(np.column_stack([gx.ravel(), gy.ravel()]))[1].reshape(gx.shape)
norm = TwoSlopeNorm(2.0, -2, 6)

fig, axes = plt.subplots(1, 2, figsize=(9.6 * F, 4.5 * F), layout="constrained")
for ax in axes:
    ax.add_collection(LineCollection(pos[edges], colors=GRID, linewidths=0.4 * F, zorder=0))
points = axes[0].scatter(pos[:, 0], pos[:, 1], c=tau_i, cmap=DIVERGING, norm=norm, s=9 * F ** 2, lw=0, zorder=1)
axes[0].set_title(rf"$\tau_i$ per unit (sd {tau_i.std():.2f})", color=INK)
axes[1].imshow(tau_part[label], cmap=DIVERGING, norm=norm, origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]),
               interpolation="nearest", zorder=1)
axes[1].scatter(pos[:, 0], pos[:, 1], color=MUTED, s=1.5 * F ** 2, lw=0, zorder=2)
axes[1].set_title(rf"mean of $\tau_i$ over each part ($K = {K}$) (sd {tau_part.std():.2f})", color=INK)
pad = 0.005
for ax in axes:
    for k in range(K):
        ax.contour(gx, gy, (label == k).astype(float), levels=[0.5], colors=MUTED, linewidths=0.8 * F, zorder=3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(MUTED)
        spine.set_linewidth(0.8 * F)
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
fig.colorbar(points, ax=axes, shrink=0.8, pad=0.01, label=r"$\tau_i = Y_i(\mathbf{1}) - Y_i(\mathbf{0})$")
fig.savefig("figure3.pdf", bbox_inches="tight", metadata={"CreationDate": None})   # no timestamp
fig.savefig("figure3.png", dpi=200, bbox_inches="tight")

print(f"mean degree {np.diff(B1.indptr).mean() - 1:.2f}, mean |V_k| {np.bincount(part).mean():.1f}, "
      f"mean |D_k| {(1 - kept_nj()).sum(1).mean():.1f}")
