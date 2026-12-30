import geopandas as gpd
import joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import rasterio
import config as C

NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]
COLORS = ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]
AREA_BREAKS = [50, 75, 90, 97]

def main():
    with rasterio.open(C.PROC / "predictors.tif") as src:
        X, tr, names, profile = src.read(), src.transform, list(src.descriptions), src.profile
    bundle = joblib.load(C.OUT / "best_model.joblib")
    shape = X.shape[1:]
    flat = pd.DataFrame(X.reshape(len(names), -1).T, columns=names)[bundle["features"]]
    p = np.concatenate([bundle["model"].predict_proba(flat.iloc[i:i+100_000])[:, 1]
                        for i in range(0, len(flat), 100_000)]).reshape(shape).astype("float32")
    cuts = np.percentile(p, AREA_BREAKS)
    cls = (np.digitize(p, cuts) + 1).astype("uint8")
    profile.update(count=1, dtype="float32")
    with rasterio.open(C.OUT / "susceptibility_score.tif", "w", **profile) as dst: dst.write(p, 1)
    profile.update(dtype="uint8", nodata=0)
    with rasterio.open(C.OUT / "susceptibility_class.tif", "w", **profile) as dst: dst.write(cls, 1)

    z = X[names.index("elevation")]
    stretch = gpd.read_file(C.PROC / "stretch.gpkg")
    line = stretch.geometry.iloc[0]
    k0 = float(stretch.km_start.iloc[0])

    rad = int(150 // C.RES)
    rr, cc = np.mgrid[-rad:rad+1, -rad:rad+1]
    disk = (rr**2 + cc**2) <= rad**2
    rows = []
    for d in np.arange(0, line.length, 20.0):
        pt = line.interpolate(d)
        r, c = int((tr.f - pt.y) // C.RES), int((pt.x - tr.c) // C.RES)
        if not (rad <= r < shape[0]-rad and rad <= c < shape[1]-rad): continue
        win = (slice(r-rad, r+rad+1), slice(c-rad, c+rad+1))
        up = disk & (z[win] > z[r, c] + 5); down = disk & (z[win] < z[r, c] - 5)
        ll = gpd.GeoSeries([pt], crs=C.CRS_M).to_crs("EPSG:4326").iloc[0]
        rows.append(dict(km=k0 + d/1000, lat=ll.y, lon=ll.x,
                         upslope=np.percentile(p[win][up], 90) if up.any() else 0.0,
                         downslope=np.percentile(p[win][down], 90) if down.any() else 0.0))
    prof = pd.DataFrame(rows)
    prof.to_csv(C.OUT / "stretch_profile_20m.csv", index=False)
    seg = prof.groupby((prof.km * 10).astype(int) / 10)[["lat", "lon", "upslope", "downslope"]].mean()
    seg["upslope_class"] = [NAMES[i] for i in np.digitize(seg.upslope, cuts)]
    seg.index.name = "km_from"
    seg.to_csv(C.OUT / "stretch_segments_100m.csv")
    print("Top 10 100-m segments by upslope score:\n",
          seg.sort_values("upslope", ascending=False).head(10).round(4).to_string())

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(prof.km, prof.upslope, label="Upslope of road", color="#d7191c")
    ax.plot(prof.km, prof.downslope, label="Downslope of road", color="#2c7bb6")
    ax.axhline(cuts[2], ls="--", c="grey", label="High class threshold")
    ax.set(xlabel="km from Colombo (estimated)", ylabel="Susceptibility score (not a probability)")
    ax.legend(); fig.tight_layout(); fig.savefig(C.OUT / "stretch_profile.png", dpi=200)

    hill = LightSource(315, 45).hillshade(z, vert_exag=2, dx=C.RES, dy=C.RES)
    ext = [tr.c, tr.c + shape[1]*C.RES, tr.f - shape[0]*C.RES, tr.f]
    roads = gpd.read_file(C.PROC / "roads.gpkg")
    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    for a in ax:
        a.imshow(hill, cmap="gray", extent=ext)
        a.imshow(cls, cmap=ListedColormap(COLORS), vmin=1, vmax=5, alpha=0.6, extent=ext)
        roads.plot(ax=a, color="#555555", linewidth=0.5)
        stretch.plot(ax=a, color="black", linewidth=3)
        a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3]); a.set_axis_off()
    x0, y0, x1, y1 = line.bounds
    ax[1].set_xlim(x0-700, x1+700); ax[1].set_ylim(y0-700, y1+700)
    ax[0].set_title("Study area"); ax[1].set_title(f"A1 km {C.STRETCH_KM[0]:g}-{C.STRETCH_KM[1]:g}")
    ax[0].legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, NAMES)], loc="lower left")
    fig.tight_layout(); fig.savefig(C.OUT / "susceptibility_map.png", dpi=200)

if __name__ == "__main__":
    main()
