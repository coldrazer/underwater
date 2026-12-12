"""Draw the README banner (docs/images/banner.png) with matplotlib.

Procedural art only: no competition data and no image model.
Usage: python docs/make_banner.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1600, 400
rng = np.random.default_rng(7)

fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

# sea: surface light fading to deep navy
sea = LinearSegmentedColormap.from_list("sea", ["#020814", "#04162e", "#0a3358", "#14608a"])
y = np.linspace(0, 1, 400)[:, None] ** 1.6
ax.imshow(np.repeat(y, 10, axis=1), cmap=sea, extent=[0, W, 0, H], aspect="auto", origin="lower", zorder=0)

# light shafts from the surface
for x0 in rng.uniform(0, W, 9):
    w = rng.uniform(30, 90)
    ax.fill([x0, x0 + w, x0 + w * 3 - 120, x0 - 160], [H, H, 0, 0], color="#9fd8ff",
            alpha=rng.uniform(0.02, 0.05), lw=0, zorder=1)

# hull silhouette at the surface, right side
hx, hy = 1180, H - 6
hull = np.array([[hx - 210, hy], [hx + 210, hy], [hx + 170, hy - 34], [hx - 190, hy - 34]])
ax.fill(hull[:, 0], hull[:, 1], color="#01040b", zorder=4)
ax.fill([hx + 120, hx + 150, hx + 150, hx + 120], [hy - 34, hy - 34, hy - 50, hy - 50], color="#01040b", zorder=4)
prop = (hx - 175, hy - 40)

# sound spreading from the propeller
for r in np.arange(40, 1300, 46):
    t = np.linspace(np.pi * 1.02, np.pi * 1.98, 300)
    a = max(0.0, 0.30 * (1 - r / 1300))
    ax.plot(prop[0] + r * np.cos(t), prop[1] + 0.62 * r * np.sin(t), color="#5ee7ff", lw=1.3, alpha=a, zorder=2)

# a band-energy strip along the bottom (25 bands, synthetic), with a passage bump
nb, nt = 25, 160
t = np.linspace(-3, 3, nt)
grid = rng.normal(0, 0.35, (nb, nt)) + np.linspace(1.2, 0, nb)[:, None]
grid += 2.2 * np.exp(-t ** 2 / 0.9)[None, :] * np.exp(-np.arange(nb) / 14)[:, None]
strip = LinearSegmentedColormap.from_list("strip", ["#020814", "#0b3b66", "#1aa3c7", "#7ff3ff", "#f6ffb0"])
ax.imshow(grid, cmap=strip, extent=[0, W, 0, 70], aspect="auto", origin="lower", alpha=0.85, zorder=3)
ax.fill_between([0, W], 70, 78, color="#020814", alpha=0.6, zorder=3)

# particles
n = 260
ax.scatter(rng.uniform(0, W, n), rng.uniform(80, H - 40, n), s=rng.uniform(0.5, 4, n),
           color="#cdefff", alpha=0.35, lw=0, zorder=2)

# title
ax.text(70, 250, "Underwater Vessel Noise", color="white", fontsize=48, fontweight="bold",
        family="DejaVu Sans", zorder=6)
ax.text(72, 196, "How much of the sound in the sea is ships?  Synthetic mixes + LightGBM",
        color="#bfeaff", fontsize=19, family="DejaVu Sans", zorder=6)
ax.text(72, 150, "Ten South African stations  ·  25 one-third-octave bands  ·  1 − RMSE",
        color="#7fc4e6", fontsize=15, family="DejaVu Sans", zorder=6)

out = os.path.join(HERE, "images", "banner.png")
fig.savefig(out, dpi=100)
print(out)
