import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, FancyBboxPatch

fig, ax = plt.subplots(figsize=(10, 5.2))
ax.set_xlim(0, 10); ax.set_ylim(0, 5.6); ax.axis("off")
feats = [r"$x_1$  ΔCFS", r"$x_2$  max shear", r"$x_3$  von Mises",
         r"$x_4$  Σ|Δσ$_{ij}$|", r"$x_5$  distance to rupture"]
ys = [4.6, 3.7, 2.8, 1.9, 1.0]
for i, (f, y) in enumerate(zip(feats, ys)):
    ax.add_patch(FancyBboxPatch((0.2, y - 0.28), 2.6, 0.56, boxstyle="round,pad=0.02",
                                fc="#eef3fb", ec="#4a6fa5", lw=1.2))
    ax.text(1.5, y, f, ha="center", va="center", fontsize=11)
    ax.add_patch(FancyArrowPatch((2.85, y), (4.55, 2.8), arrowstyle="-|>", mutation_scale=12,
                                 color="#555", lw=1))
    ax.text(3.55, y + (2.8 - y) * 0.42 + 0.12, rf"$w_{i+1}$", fontsize=10, color="#a33")
ax.add_patch(Circle((5.3, 2.8), 0.75, fc="#fff4e5", ec="#c77d1a", lw=1.6))
ax.text(5.3, 3.0, r"$z = w^T x + b$", ha="center", va="center", fontsize=10)
ax.text(5.3, 2.55, r"$a = \sigma(z)$", ha="center", va="center", fontsize=10)
ax.text(5.3, 1.75, "one neuron", ha="center", fontsize=9, color="#7a5a20")
ax.text(5.3, 4.05, r"$+\,b$", ha="center", fontsize=11, color="#a33")
ax.add_patch(FancyArrowPatch((5.3, 3.9), (5.3, 3.58), arrowstyle="-|>", mutation_scale=10, color="#a33"))
ax.add_patch(FancyArrowPatch((6.08, 2.8), (7.15, 2.8), arrowstyle="-|>", mutation_scale=14, color="#555", lw=1.2))
ax.add_patch(FancyBboxPatch((7.2, 2.25), 2.6, 1.1, boxstyle="round,pad=0.02", fc="#eaf6ec", ec="#3c8d4f", lw=1.2))
ax.text(8.5, 3.0, r"$\hat{y} = a$", ha="center", va="center", fontsize=12)
ax.text(8.5, 2.55, "P(cell hosts aftershocks)", ha="center", va="center", fontsize=9.5)
ax.text(5.0, 0.25, "Input: one 0.5 km grid cell (column of $n_x$ = 5 features)  →  "
        "output: probability of ≥ 1 aftershock;  compare with label $y$ ∈ {0, 1}",
        ha="center", fontsize=9.5, color="#333")
ax.text(1.5, 5.25, "Features of cell $i$", ha="center", fontsize=11, weight="bold")
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "one_neuron_aftershock.png"), dpi=200)
