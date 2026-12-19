"""Export the car and bike routing graphs (built by graph_build_car.py / graph_bike_gem15.py) to a GeoPackage
for point-to-point routing in QGIS (Network Analysis / QNEAT3).

One row per directed edge (from junction to junction). Geometry is the straight line between the two junctions
(EPSG:25832), so its length is shorter than the road. The true road length is in `laenge_m`, the travel time in
`zeit_*_s`. For QGIS "fastest path" use the `v_*_qgis_kmh` fields: speed = straight length / travel time,
so that QGIS (length of geometry / speed) reproduces the travel time exactly.
"""
import numpy as np, pandas as pd, geopandas as gpd, shapely, os
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

W = '/tmp/claude-0/s/283244161767/scratchpad/work/'
OUT = '/home/user/frankfurt/export/frankfurt_region_graph.gpkg'
tr = Transformer.from_crs(4326, 25832, always_xy=True)
if os.path.exists(OUT): os.remove(OUT)

def layer(mode, cols, name):
    g = np.load(W + f'graph_{mode}.npz')
    x, y = tr.transform(g['lon'], g['lat'])
    keep = g['u'] != g['v']   # drop self-loops (closed ways), useless for routing
    u, v = g['u'][keep], g['v'][keep]; n = len(x)
    A = csr_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
    _, lab = connected_components(A, directed=True, connection='strong')
    main = np.bincount(lab).argmax()
    ok = (lab[u] == main) & (lab[v] == main)
    geom = shapely.linestrings(np.stack([np.c_[x[u], y[u]], np.c_[x[v], y[v]]], axis=1))
    chord = np.hypot(x[v] - x[u], y[v] - y[u])
    d = dict(von_knoten=u, nach_knoten=v, laenge_m=g['length'][keep].round(1), hauptnetz=ok.astype(np.int8))
    for src, tag in cols:
        t = g[src][keep].astype(float)
        d[f'zeit_{tag}_s'] = t.round(1)
        d[f'v_{tag}_qgis_kmh'] = np.where(t > 0, chord / np.maximum(t, 1e-6) * 3.6, 0).round(3)
    gdf = gpd.GeoDataFrame(pd.DataFrame(d), geometry=geom, crs=25832)
    gdf.to_file(OUT, layer=name, driver='GPKG', engine='pyogrio')
    print(name, len(gdf), 'main network share', round(ok.mean(), 3), 'zero speed', int((d[f'v_{cols[0][1]}_qgis_kmh'] == 0).sum()))

layer('car', [('t', 'frei'), ('t2', 'frueh')], 'graph_auto')
layer('bike', [('t', 'rad')], 'graph_rad')
print(round(os.path.getsize(OUT) / 1e6, 1), 'MB')
