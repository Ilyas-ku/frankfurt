"""Bike and car accessibility on the transit grid; aggregates to region units."""
import json, base64, sys, numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree
from multiprocessing import Pool
from pyproj import Transformer

W = '/tmp/claude-0/s/283244161767/scratchpad/work/'
OUT = '/home/user/frankfurt/data/region/'
REPO = '/home/user/ilyas-ku/rhein-main-transit-reach/'
KX = np.cos(np.radians(50.1)) * 111320; KY = 110574.
HW = (50.1141, 8.6788)

M = json.load(open(REPO + 'meta.json'))
S, Wb, N, E = M['box']; DLAT, DLON, ROWS, COLS = M['dlat'], M['dlon'], M['rows'], M['cols']
pop = np.frombuffer(base64.b64decode(M['pop']), np.uint16).astype(float)
cells = np.where(pop > 0)[0]
plat = S + (cells // COLS + .5) * DLAT; plon = Wb + (cells % COLS + .5) * DLON; ppop = pop[cells]
R = pd.read_csv(OUT + 'oepnv_raster_puffer.csv.gz', usecols=['grid', 'lat', 'lon'])

G = {}
def load(mode, col):
    g = np.load(W + f'graph_{mode}.npz')
    n = len(g['lon'])
    A = csr_matrix((g[col].astype(np.float64), (g['u'], g['v'])), shape=(n, n))
    A.sum_duplicates()
    # strongly connected main component
    nc, lab = connected_components(A, directed=True, connection='strong')
    main = np.bincount(lab).argmax()
    ok = lab == main
    if mode == 'car':   # do not snap onto fast roads
        sp = g['length'] / np.maximum(g['t'], 1e-6) * 3.6
        slow = np.zeros(n, bool); slow[g['u'][sp < 75]] = True; slow[g['v'][sp < 75]] = True
        ok &= slow
    x, y = g['lon'] * KX, g['lat'] * KY
    idx = np.where(ok)[0]; tree = cKDTree(np.c_[x[idx], y[idx]])
    return A, x, y, idx, tree

def snap(tree, idx, lat, lon, speed_kmh):
    d, i = tree.query(np.c_[lon * KX, lat * KY])
    return idx[i], d * 1.3 / (speed_kmh / 3.6)

def work(args):
    batch, limit = args
    A, onode, ooff, dnode, doff, thr = G['A'], G['onode'], G['ooff'], G['dnode'], G['doff'], G['thr']
    D = dijkstra(A, directed=True, indices=onode[batch], limit=limit)
    res = []
    for k, o in enumerate(batch):
        t = D[k, dnode] + doff + ooff[o]
        res.append([ppop[t <= th].sum() for th in thr])
    return batch, res

def run(mode, col, speed_access, thr, tag):
    A, x, y, idx, tree = load(mode, col)
    onode, ooff = snap(tree, idx, R.lat.values, R.lon.values, speed_access)
    dnode, doff = snap(tree, idx, plat, plon, speed_access)
    G.update(A=A, onode=onode, ooff=ooff, dnode=dnode, doff=doff, thr=thr)
    batches = [(np.arange(i, min(i + 16, len(R))), max(thr)) for i in range(0, len(R), 16)]
    out = np.zeros((len(R), len(thr)))
    with Pool(4) as p:
        for b, res in p.imap_unordered(work, batches):
            out[b] = res
    for j, th in enumerate(thr):
        R[f'ew_{int(th // 60)}min_{tag}'] = out[:, j].round()
    # to Hauptwache: reverse graph
    hn, hoff = snap(tree, idx, np.array([HW[0]]), np.array([HW[1]]), speed_access)
    d = dijkstra(A.T.tocsr(), directed=True, indices=hn[0])
    R[f'min_hauptwache_{tag}'] = ((d[onode] + ooff + hoff[0]) / 60).round(1)
    print(tag, 'done', flush=True)

run('bike', 't', 15, [15 * 60., 30 * 60.], 'rad')
run('car', 't', 20, [15 * 60., 30 * 60.], 'auto_frei')
run('car', 't2', 20, [15 * 60., 30 * 60.], 'auto_frueh')
R.to_csv(OUT + 'rad_auto_raster_puffer.csv.gz', index=False, compression='gzip')

# aggregate to units with Zensus 100 m population
z = pd.read_csv(OUT + 'zensus2022_100m_puffer.csv.gz', usecols=['x', 'y', 'einwohner', 'einheit_id', 'name', 'typ'])
lon, lat = Transformer.from_crs(3035, 4326, always_xy=True).transform(z.x.values, z.y.values)
r = np.floor((lat - S) / DLAT).astype(int); c = np.floor((lon - Wb) / DLON).astype(int)
inbox = (r >= 0) & (r < ROWS) & (c >= 0) & (c < COLS)
z['grid'] = np.where(inbox, r * COLS + c, -1)
zz = z[inbox & z.einheit_id.notna()].merge(R.drop(columns=['lat', 'lon']), on='grid', how='left')
cols = [c for c in R.columns if c not in ('grid', 'lat', 'lon')]
rows = []
for (uid, name, typ), g in zz.groupby(['einheit_id', 'name', 'typ']):
    w = g.einwohner.fillna(0); d = dict(einheit_id=uid, name=name, typ=typ, einwohner_im_raster=int(w.sum()))
    for col in cols:
        x = g[col].replace(np.inf, np.nan); ok = x.notna() & (w > 0)
        d[col] = round(float((x[ok] * w[ok]).sum() / w[ok].sum()), 1) if w[ok].sum() > 0 else np.nan
    rows.append(d)
U = pd.DataFrame(rows)
U['stau_zuschlag_hauptwache_pct'] = (100 * (U.min_hauptwache_auto_frueh / U.min_hauptwache_auto_frei - 1)).round(1)
U.to_csv(OUT + 'rad_auto_einheiten.csv', index=False)
pd.set_option('display.width', 250)
print(U.sort_values('min_hauptwache_auto_frueh').to_string())
