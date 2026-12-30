import json
import geopandas as gpd
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring
import config as C

def load(name):
    f = C.RAW / f"{name}.json"
    if not f.exists():
        raise SystemExit(f"Missing {f}. Run run_overpass.ps1 first.")
    data = json.loads(f.read_text(encoding="utf-8"))
    if "remark" in data:
        raise SystemExit(f"{name}.json is incomplete: {data['remark']}")
    return data["elements"]

def coords(geom):
    return [(p["lon"], p["lat"]) for p in geom if p]

def to_gdf(geoms):
    return gpd.GeoDataFrame(geometry=geoms, crs="EPSG:4326").to_crs(C.CRS_M)

def save(name, geoms):
    if not geoms:
        raise SystemExit(f"No features for {name}: check the query/bbox.")
    to_gdf(geoms).to_file(C.PROC / f"{name}.gpkg", driver="GPKG")
    print(f"{name}: {len(geoms)} features")

def water():
    geoms = []
    for el in load("water"):
        if el["type"] == "way" and "geometry" in el:
            c = coords(el["geometry"])
            if len(c) < 2: continue
            closed = c[0] == c[-1] and len(c) >= 4
            geoms.append(Polygon(c).buffer(0) if closed else LineString(c))
        elif el["type"] == "relation":
            for m in el.get("members", []):
                c = coords(m.get("geometry", []))
                if len(c) >= 2: geoms.append(LineString(c))
    save("water", geoms)

def add_ways(G, elements, penalty, kind):
    for el in elements:
        if el["type"] != "way": continue
        ll = coords(el.get("geometry", []))
        if len(ll) < 2: continue
        xy = [(round(p.x, 1), round(p.y, 1)) for p in to_gdf([Point(c) for c in ll]).geometry]
        for a, b in zip(xy[:-1], xy[1:]):
            if a != b and not G.has_edge(a, b):
                d = float(np.hypot(a[0]-b[0], a[1]-b[1]))
                G.add_edge(a, b, w=d*penalty, length=d, kind=kind)

def bridge_gaps(G, radius):
    nodes = list(G.nodes)
    part = {n: i for i, c in enumerate(nx.connected_components(G)) for n in c}
    for i, j in cKDTree(nodes).query_pairs(radius):
        a, b = nodes[i], nodes[j]
        if part[a] != part[b]:
            d = float(np.hypot(a[0]-b[0], a[1]-b[1]))
            G.add_edge(a, b, w=d*10, length=d, kind="gap")

def a1_stretch():
    G = nx.Graph()
    add_ways(G, load("a1_route"), 1, "a1")
    if G.number_of_nodes() == 0:
        raise SystemExit("No A1 ways returned. Check the 'ref' tag of the Kandy road in OSM.")
    a1_nodes = np.array(G.nodes)
    ends = to_gdf([Point(C.COLOMBO_FORT[::-1]), Point(C.KANDY[::-1])]).geometry
    a, b = (tuple(a1_nodes[np.argmin(np.hypot(*(a1_nodes - [p.x, p.y]).T))]) for p in ends)
    add_ways(G, load("roads"), 3, "other road")
    for radius in (0, 30, 150, 500, 1500, 4000):
        if radius: bridge_gaps(G, radius)
        if nx.has_path(G, a, b): break
    else:
        raise SystemExit("A1 pieces are more than 4 km apart. Re-download a1_route.json.")
    path = nx.shortest_path(G, a, b, weight="w")
    route = LineString(path)
    print(f"A1 route length {route.length/1000:.1f} km (published figure is about 115.9 km)")
    pieces = [(G[u][v]["kind"], G[u][v]["length"], LineString([u, v])) for u, v in zip(path[:-1], path[1:])]
    for kind in ("other road", "gap"):
        total = sum(d for k, d, _ in pieces if k == kind)
        print(f"  filled using {kind}: {total:.0f} m")
    offset = 0.0
    if C.KNOWN_KM_POST:
        lat, lon, km = C.KNOWN_KM_POST
        offset = km * 1000 - route.project(to_gdf([Point(lon, lat)]).geometry[0])
        print(f"calibrated with your km post, offset {offset:+.0f} m")
    k0, k1 = C.STRETCH_KM
    seg = substring(route, k0*1000 - offset, k1*1000 - offset)
    for kind in ("other road", "gap"):
        inside = sum(d for k, d, ln in pieces
                     if k == kind and k0*1000 - offset <= route.project(ln.centroid) <= k1*1000 - offset)
        if inside > 0:
            print(f"  NOTE: {inside:.0f} m of km {k0:g}-{k1:g} is filled using {kind}; check it on a map")
    gpd.GeoDataFrame({"km_start": [k0], "km_end": [k1], "offset_m": [offset]},
                     geometry=[seg], crs=C.CRS_M).to_file(C.PROC / "stretch.gpkg", driver="GPKG")
    ends_ll = gpd.GeoSeries([Point(seg.coords[0]), Point(seg.coords[-1])], crs=C.CRS_M).to_crs("EPSG:4326")
    for km, p in zip((k0, k1), ends_ll):
        print(f"estimated km {km:g}: {p.y:.5f}, {p.x:.5f}  <- check this on a map")

if __name__ == "__main__":
    save("roads", [LineString(coords(e["geometry"])) for e in load("roads")
                   if e["type"] == "way" and len(e.get("geometry", [])) > 1])
    water()
    save("buildings", [Point(e["center"]["lon"], e["center"]["lat"])
                       for e in load("buildings") if "center" in e])
    a1_stretch()
