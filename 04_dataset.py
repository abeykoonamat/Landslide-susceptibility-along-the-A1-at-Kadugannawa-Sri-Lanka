import zipfile
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from scipy import ndimage as ndi
import config as C

def read_inventory():
    for k in C.SLIDES.rglob("*.kmz"):
        with zipfile.ZipFile(k) as z:
            (k.with_suffix(".kml")).write_bytes(
                z.read(next(n for n in z.namelist() if n.endswith(".kml"))))
    frames = []
    for f in sorted(C.SLIDES.rglob("*")):
        ext = f.suffix.lower()
        if ext in (".shp", ".geojson", ".gpkg", ".kml"):
            g = gpd.read_file(f)
            if g.crs is None: g = g.set_crs("EPSG:4326")
        elif ext == ".csv":
            d = pd.read_csv(f); d.columns = d.columns.str.lower()
            lat = next(c for c in d.columns if c.startswith("lat"))
            lon = next(c for c in d.columns if c.startswith(("lon", "lng")))
            d = d.dropna(subset=[lat, lon])
            g = gpd.GeoDataFrame(geometry=gpd.points_from_xy(d[lon], d[lat]), crs="EPSG:4326")
        else:
            continue
        print(f"inventory file {f.name}: {len(g)} features")
        frames.append(g[["geometry"]].to_crs(C.CRS_M))
    ev = pd.read_csv(C.LABELS / "events.csv").dropna(subset=["latitude", "longitude"])
    if len(ev):
        frames.append(gpd.GeoDataFrame(geometry=gpd.points_from_xy(ev.longitude, ev.latitude),
                                       crs="EPSG:4326").to_crs(C.CRS_M))
    if not frames:
        raise SystemExit(f"No landslide inventory in {C.SLIDES}. See README, step 3.")
    g = pd.concat(frames, ignore_index=True)
    return g[g.geometry.notna() & ~g.geometry.is_empty]

def main():
    with rasterio.open(C.PROC / "predictors.tif") as src:
        X, tr, names = src.read(), src.transform, list(src.descriptions)
    shape = X.shape[1:]
    z, slope = X[names.index("elevation")], X[names.index("slope")]
    water = np.load(C.PROC / "water_mask.npy")

    inv = read_inventory()
    left, top = tr.c, tr.f
    inv = inv.cx[left:left + shape[1]*C.RES, top - shape[0]*C.RES:top].reset_index(drop=True)
    if len(inv) == 0:
        raise SystemExit("No landslides inside BBOX. Check the file's coordinate system / widen BBOX.")
    ids = rasterize(((g, i+1) for i, g in enumerate(inv.geometry)), out_shape=shape,
                    transform=tr, fill=0, all_touched=True, dtype="int32")
    present = np.unique(ids[ids > 0])
    pos = np.unique([np.ravel_multi_index(p, shape)
                     for p in ndi.maximum_position(z, ids, present)])

    dist = ndi.distance_transform_edt(ids == 0) * C.RES
    inner = np.zeros(shape, bool); inner[10:-10, 10:-10] = True
    ok = inner & ~water & (slope >= C.NEG_MIN_SLOPE)
    rng = np.random.default_rng(C.SEED)
    cand = np.flatnonzero((ok & (dist > C.NEG_MIN_DIST_M)).ravel())
    neg = rng.choice(cand, min(len(pos) * C.NEG_PER_POS, cand.size), replace=False)
    all_ok = np.flatnonzero(ok.ravel())
    background = rng.choice(all_ok, min(20000, all_ok.size), replace=False)

    def table(cells, label):
        r, c = np.unravel_index(cells, shape)
        d = pd.DataFrame(X[:, r, c].T, columns=names)
        d["x"], d["y"] = left + (c+0.5)*C.RES, top - (r+0.5)*C.RES
        d["block"] = (d.x // C.BLOCK_M).astype(int).astype(str) + "_" + (d.y // C.BLOCK_M).astype(int).astype(str)
        d["label"] = label
        return d
    data = pd.concat([table(pos, 1), table(neg, 0)], ignore_index=True)
    data.to_csv(C.PROC / "samples.csv", index=False)
    table(background, 0).to_csv(C.PROC / "background.csv", index=False)
    print(f"{len(pos)} landslide cells, {len(neg)} non-landslide cells, {data.block.nunique()} blocks")
    if len(pos) < 100:
        print("WARNING: fewer than 100 landslides. Scores will be unstable; widen BBOX.")

if __name__ == "__main__":
    main()
