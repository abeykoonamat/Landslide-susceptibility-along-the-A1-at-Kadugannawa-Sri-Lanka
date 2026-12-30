import heapq
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from scipy import ndimage as ndi
import config as C

def load_dem():
    files = sorted(C.RAW.glob("Copernicus_DSM*.tif"))
    if not files:
        raise SystemExit("No DEM. Run 01_download_dem_rain.py")
    srcs = [rasterio.open(f) for f in files]
    s, w, n, e = C.BBOX
    mosaic, tr = merge(srcs, bounds=(w-0.02, s-0.02, e+0.02, n+0.02))
    left, bottom, right, top = transform_bounds("EPSG:4326", C.CRS_M, w, s, e, n)
    width, height = int((right-left)//C.RES), int((top-bottom)//C.RES)
    transform = from_origin(left, top, C.RES, C.RES)
    z = np.full((height, width), np.nan, "float32")
    reproject(mosaic[0].astype("float32"), z, src_transform=tr, src_crs=srcs[0].crs,
              dst_transform=transform, dst_crs=C.CRS_M, resampling=Resampling.bilinear,
              dst_nodata=np.nan)
    if np.isnan(z).any():
        idx = ndi.distance_transform_edt(np.isnan(z), return_distances=False, return_indices=True)
        z = z[tuple(idx)]
    return z, transform

def hydrology(z):
    h, w = z.shape
    n = h * w
    zf = z.astype("float64").ravel().tolist()
    parent, order, seen, heap = [-1]*n, [], bytearray(n), []
    for i in range(n):
        r, c = divmod(i, w)
        if r in (0, h-1) or c in (0, w-1):
            seen[i] = 1
            heapq.heappush(heap, (zf[i], i))
    nbrs = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    while heap:
        _, i = heapq.heappop(heap)
        order.append(i)
        r, c = divmod(i, w)
        for dr, dc in nbrs:
            rr, cc = r+dr, c+dc
            if 0 <= rr < h and 0 <= cc < w:
                j = rr*w + cc
                if not seen[j]:
                    seen[j] = 1
                    parent[j] = i
                    if zf[j] < zf[i]: zf[j] = zf[i]
                    heapq.heappush(heap, (zf[j], j))
    filled = np.array(zf).reshape(h, w)
    pad = np.pad(filled, 1, mode="edge")
    best = np.zeros((h, w))
    rec = np.array(parent).reshape(h, w)
    idx = np.arange(n).reshape(h, w)
    for dr, dc in nbrs:
        nb = pad[1+dr:1+dr+h, 1+dc:1+dc+w]
        drop = (filled - nb) / np.hypot(dr, dc)
        better = drop > best
        best[better] = drop[better]
        rec[better] = idx[better] + dr*w + dc
    rec = rec.ravel().tolist()
    acc = [1]*n
    for i in reversed(order):
        if rec[i] >= 0: acc[rec[i]] += acc[i]
    return filled, rec, order, np.array(acc, "float64").reshape(h, w)

def hand(filled, rec, order, stream):
    zf, st = filled.ravel().tolist(), stream.ravel().tolist()
    base = list(zf)
    for i in order:
        if not st[i] and rec[i] >= 0: base[i] = base[rec[i]]
    return (np.array(zf) - np.array(base)).reshape(filled.shape)

def main():
    z, tr = load_dem()
    print("grid", z.shape)
    def burn(name):
        g = gpd.read_file(C.PROC / f"{name}.gpkg")
        return rasterize(((geom, 1) for geom in g.geometry), out_shape=z.shape,
                         transform=tr, fill=0, all_touched=True, dtype="uint8").astype(bool)
    roads, water = burn("roads"), burn("water")

    dzdy, dzdx = np.gradient(z.astype("float64"), C.RES)
    dzdy = -dzdy
    g = np.hypot(dzdx, dzdy)
    slope = np.degrees(np.arctan(g))
    aspect = np.arctan2(-dzdx, -dzdy)
    zs = ndi.gaussian_filter(z.astype("float64"), 1)
    fy, fx = np.gradient(zs, C.RES); fy = -fy
    fxx = np.gradient(fx, C.RES, axis=1); fyy = -np.gradient(fy, C.RES, axis=0)
    fxy = -np.gradient(fx, C.RES, axis=0)
    p = fx**2 + fy**2 + 1e-12
    profile = -(fxx*fx**2 + 2*fxy*fx*fy + fyy*fy**2) / (p * (1+p)**1.5)
    plan = -(fxx*fy**2 - 2*fxy*fx*fy + fyy*fx**2) / (p * np.sqrt(1+p))

    print("flow routing ...")
    filled, rec, order, acc = hydrology(z)
    sca = acc * C.RES
    tanb = np.maximum(np.tan(np.radians(slope)), 0.001)
    stream = (acc * C.RES**2 >= 100_000) | water

    dens = ndi.uniform_filter(np.zeros(z.shape, "float32"), 11)
    b = gpd.read_file(C.PROC / "buildings.gpkg")
    cols = ((b.geometry.x.values - tr.c) // C.RES).astype(int)
    rows = ((tr.f - b.geometry.y.values) // C.RES).astype(int)
    ok = (rows >= 0) & (rows < z.shape[0]) & (cols >= 0) & (cols < z.shape[1])
    np.add.at(dens, (rows[ok], cols[ok]), 1)
    dens = ndi.uniform_filter(dens, 11) * 121

    layers = {
        "elevation": z, "slope": slope,
        "aspect_sin": np.sin(aspect), "aspect_cos": np.cos(aspect),
        "plan_curv": plan, "profile_curv": profile,
        "tpi_300m": z - ndi.uniform_filter(z, 11),
        "relief_300m": ndi.maximum_filter(z, 11) - ndi.minimum_filter(z, 11),
        "roughness": np.sqrt(np.maximum(
            ndi.uniform_filter(z.astype("float64")**2, 3) - ndi.uniform_filter(z.astype("float64"), 3)**2, 0)),
        "twi": np.log(sca / tanb), "spi": np.log1p(sca * tanb),
        "hand": hand(filled, rec, order, stream),
        "dist_road": ndi.distance_transform_edt(~roads) * C.RES,
        "dist_water": ndi.distance_transform_edt(~water) * C.RES,
        "building_density": dens,
    }
    names = list(layers)
    with rasterio.open(C.PROC / "predictors.tif", "w", driver="GTiff", height=z.shape[0],
                       width=z.shape[1], count=len(names), dtype="float32", crs=C.CRS_M,
                       transform=tr, compress="deflate") as dst:
        for i, nm in enumerate(names, 1):
            dst.write(layers[nm].astype("float32"), i)
            dst.set_band_description(i, nm)
    np.save(C.PROC / "water_mask.npy", water)
    print("saved", len(names), "predictors")

if __name__ == "__main__":
    main()
