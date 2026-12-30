import geopandas as gpd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import BoundaryNorm, LightSource, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi
import config as C

NAMES = ["Very low (lowest 50% of area)", "Low (next 25%)", "Moderate (next 15%)",
         "High (next 7%)", "Very high (top 3%)"]
COLORS = ["#2b83ba", "#abdda4", "#ffffbf", "#fdae61", "#d7191c"]
CMAP = ListedColormap(COLORS)
NORM = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], 5)
HALO = [pe.withStroke(linewidth=3, foreground="white")]

with rasterio.open(C.OUT / "susceptibility_score.tif") as src:
    P, TR = src.read(1), src.transform
with rasterio.open(C.PROC / "predictors.tif") as src:
    Z = src.read(list(src.descriptions).index("elevation") + 1)
CUTS = np.percentile(P, [50, 75, 90, 97])
stretch = gpd.read_file(C.PROC / "stretch.gpkg")
roads = gpd.read_file(C.PROC / "roads.gpkg")
slides = pd.read_csv(C.PROC / "samples.csv").query("label == 1")
line = stretch.geometry.iloc[0]

def window(x0, x1, y0, y1):
    c0, c1 = max(int((x0 - TR.c) // C.RES), 0), min(int((x1 - TR.c) // C.RES) + 1, P.shape[1])
    r0, r1 = max(int((TR.f - y1) // C.RES), 0), min(int((TR.f - y0) // C.RES) + 1, P.shape[0])
    ext = [TR.c + c0*C.RES, TR.c + c1*C.RES, TR.f - r1*C.RES, TR.f - r0*C.RES]
    return (slice(r0, r1), slice(c0, c1)), ext

def base(ax, win, ext, zoom):
    up = lambda a: ndi.zoom(a, zoom, order=1, mode="nearest", grid_mode=True) if zoom > 1 else a
    z, p = up(Z[win]), up(P[win])
    hill = LightSource(315, 45).hillshade(z, vert_exag=2, dx=C.RES/zoom, dy=C.RES/zoom)
    ax.imshow(hill, cmap="gray", extent=ext, interpolation="nearest")
    ax.imshow(np.digitize(p, CUTS) + 1, cmap=CMAP, norm=NORM, alpha=0.6,
              extent=ext, interpolation="nearest")
    return z

def decorate(ax, ext, bar_m):
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    w, h = ext[1]-ext[0], ext[3]-ext[2]
    x, y = ext[1] - 0.04*w - bar_m, ext[2] + 0.04*h
    ax.plot([x, x+bar_m], [y, y], color="black", lw=4, path_effects=HALO, zorder=10)
    ax.text(x + bar_m/2, y + 0.012*h, f"{bar_m/1000:g} km", ha="center", path_effects=HALO, zorder=10)
    ax.annotate("N", xy=(0.97, 0.97), xytext=(0.97, 0.90), xycoords="axes fraction", ha="center",
                arrowprops=dict(arrowstyle="-|>", color="black"), path_effects=HALO)
    handles = [Patch(color=c, label=n) for c, n in zip(COLORS, NAMES)]
    handles += [Line2D([], [], marker="o", ls="", mfc="black", mec="white", label="Mapped Ditwah landslide"),
                Line2D([], [], color="black", lw=3, label=f"A1 km {C.STRETCH_KM[0]:g}-{C.STRETCH_KM[1]:g}")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)

def save(fig, name):
    fig.savefig(C.OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(C.OUT / f"{name}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)

x0, y0, x1, y1 = line.bounds
zx0, zx1, zy0, zy1 = x0-500, x1+500, y0-700, y1+700

ext = [TR.c, TR.c + P.shape[1]*C.RES, TR.f - P.shape[0]*C.RES, TR.f]
fig, ax = plt.subplots(figsize=(14, 14 * P.shape[0] / P.shape[1]))
base(ax, (slice(None), slice(None)), ext, 1)
roads.plot(ax=ax, color="#444444", linewidth=0.4)
ax.scatter(slides.x, slides.y, s=10, c="black", edgecolors="white", linewidths=0.4, zorder=5)
stretch.plot(ax=ax, color="black", linewidth=2.5, zorder=6)
ax.add_patch(Rectangle((zx0, zy0), zx1-zx0, zy1-zy0, fill=False, lw=1.5, zorder=7))
decorate(ax, ext, 5000)
ax.set_title("Landslide susceptibility, Kadugannawa study area")
save(fig, "map_study_area_hd")

win, ext = window(zx0, zx1, zy0, zy1)
fig, ax = plt.subplots(figsize=(13, max(13 * (ext[3]-ext[2]) / (ext[1]-ext[0]), 6)))
z = base(ax, win, ext, 8)
xs = np.linspace(ext[0], ext[1], z.shape[1]); ys = np.linspace(ext[3], ext[2], z.shape[0])
cs = ax.contour(xs, ys, z, levels=np.arange(np.floor(z.min()/20)*20, z.max(), 20),
                colors="#333333", linewidths=0.35, alpha=0.7)
ax.clabel(cs, cs.levels[::5], fmt="%d m", fontsize=7)
roads.plot(ax=ax, color="#444444", linewidth=0.8)
ax.plot(*line.xy, color="white", lw=6, zorder=5); ax.plot(*line.xy, color="black", lw=3, zorder=6)
ax.scatter(slides.x, slides.y, s=45, c="black", edgecolors="white", linewidths=1, zorder=7)
k0 = float(stretch.km_start.iloc[0])
for km in np.arange(np.ceil(k0), k0 + line.length/1000 + 0.001):
    pt = line.interpolate((km - k0) * 1000)
    ax.plot(pt.x, pt.y, "s", ms=8, mfc="white", mec="black", zorder=8)
    ax.annotate(f"km {km:g}", (pt.x, pt.y), xytext=(4, -14), textcoords="offset points",
                weight="bold", path_effects=HALO, zorder=9)
decorate(ax, ext, 500)
ax.set_title(f"A1 km {C.STRETCH_KM[0]:g}-{C.STRETCH_KM[1]:g} (30 m data, smoothed for display)")
save(fig, "map_stretch_hd")
