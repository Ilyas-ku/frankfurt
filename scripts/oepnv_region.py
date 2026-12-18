"""Transit accessibility on the rhein-main-transit-reach grid, aggregated to region units.

Port of the browser Connection Scan (index.html): walk 4.8 km/h on a 1.3x detour,
access/egress up to 1 km, transfers up to 400 m + 120 s, delay buffer per leg.
"""
import base64, json, sys
import numpy as np, pandas as pd, geopandas as gpd
from numba import njit, prange
from pyproj import Transformer

R = sys.argv[1]            # repo checkout
OUT = '/home/user/frankfurt/data/region/'
M = json.load(open(R + '/meta.json'))
S, W, N, E = M['box']; DLAT, DLON, ROWS, COLS = M['dlat'], M['dlon'], M['rows'], M['cols']
b = lambda s, t: np.frombuffer(base64.b64decode(s), t)
WALK = 80 / 60 / 1.3; ACCESS_M, TRANSFER_M, BUFFER_S = 1000., 400., 120.
LAT0 = 50.1; KX = np.cos(np.radians(LAT0)) * 111320; KY = 110574.
slat = b(M['stop_lat'], np.float32).astype(float); slon = b(M['stop_lon'], np.float32).astype(float)
NS = len(slat); sx = slon * KX; sy = slat * KY
NCELL = ROWS * COLS
pop = b(M['pop'], np.uint16).astype(np.float64)
cr = np.arange(NCELL) // COLS; cc = np.arange(NCELL) % COLS
clat = S + (cr + .5) * DLAT; clon = W + (cc + .5) * DLON
cx = clon * KX; cy = clat * KY

def chunk(h):
    J = json.load(open(f'{R}/c/{h:02d}.json'))
    return {k: b(J[k], np.uint16 if k in ('u', 'v', 'dep', 'arr', 'trip') else np.uint8) for k in J}

def conns(hours, q=None):
    P = [chunk(h) for h in hours]
    cat = lambda k: np.concatenate([p[k] for p in P])
    u, v, t = cat('u').astype(np.int32), cat('v').astype(np.int32), cat('trip').astype(np.int32)
    dep, arr = cat('dep').astype(np.float64) * 10, cat('arr').astype(np.float64) * 10
    buf = cat(q).astype(np.float64) * 10 if q else np.zeros(len(u))
    o = np.argsort(dep, kind='stable')
    return u[o], v[o], dep[o], arr[o], t[o], buf[o]

# stop -> cells within 1 km (CSR) and cell -> stops within 1 km (CSR)
from scipy.spatial import cKDTree
ct = cKDTree(np.c_[cx, cy]); st = cKDTree(np.c_[sx, sy])
sc = ct.query_ball_point(np.c_[sx, sy], ACCESS_M)
sc_start = np.zeros(NS + 1, np.int64); sc_start[1:] = np.cumsum([len(x) for x in sc])
sc_cell = np.concatenate([np.array(x, np.int64) for x in sc])
sc_walk = np.hypot(cx[sc_cell] - np.repeat(sx, np.diff(sc_start)), cy[sc_cell] - np.repeat(sy, np.diff(sc_start))) / WALK
fp = st.query_ball_point(np.c_[sx, sy], TRANSFER_M)
fp_start = np.zeros(NS + 1, np.int64); fp_start[1:] = np.cumsum([len(x) for x in fp])
fp_to = np.concatenate([np.array(x, np.int64) for x in fp])
fp_w = np.hypot(sx[fp_to] - np.repeat(sx, np.diff(fp_start)), sy[fp_to] - np.repeat(sy, np.diff(fp_start))) / WALK

@njit(parallel=True, cache=True)
def forward_many(origins, T, horizon, u, v, dep, arr, trip, buf, sx, sy, cx, cy, pop,
                 sc_start, sc_cell, sc_walk, fp_start, fp_to, fp_w, thresholds, ntrip):
    NS = len(sx); NC = len(cx); out = np.zeros((len(origins), len(thresholds)))
    for oi in prange(len(origins)):
        o = origins[oi]; ox = cx[o]; oy = cy[o]
        ready = np.full(NS, np.inf); alight = np.full(NS, np.inf); on = np.zeros(ntrip, np.uint8)
        for i in range(NS):
            d = np.hypot(sx[i] - ox, sy[i] - oy)
            if d <= 1000.0: ready[i] = T + d / (80 / 60 / 1.3)
        end = T + horizon
        for k in range(len(u)):
            dp = dep[k]
            if dp < T: continue
            if dp > end: break
            t = trip[k]
            if on[t] == 0:
                if dp < ready[u[k]]: continue
                on[t] = 1
            a = arr[k] + buf[k]; w = v[k]
            if a >= end or a >= alight[w]: continue
            alight[w] = a
            for j in range(fp_start[w], fp_start[w + 1]):
                r = a + fp_w[j] + 120.0
                if r < ready[fp_to[j]]: ready[fp_to[j]] = r
        tt = np.full(NC, np.inf)
        for i in range(NS):
            if alight[i] >= end: continue
            for k in range(sc_start[i], sc_start[i + 1]):
                x = alight[i] - T + sc_walk[k]
                if x < tt[sc_cell[k]]: tt[sc_cell[k]] = x
        # walking all the way: cells within horizon walk (bounded box loop over all is fine)
        for c in range(NC):
            if pop[c] == 0: continue
            x = np.hypot(cx[c] - ox, cy[c] - oy) / (80 / 60 / 1.3)
            if x < tt[c]: tt[c] = x
        for c in range(NC):
            if pop[c] == 0: continue
            for h in range(len(thresholds)):
                if tt[c] <= thresholds[h]: out[oi, h] += pop[c]
    return out

def reverse_to(dest_lat, dest_lon, A, horizon, u, v, dep, arr, trip, buf):
    """Door-to-door minutes from every cell to dest, arriving by A (latest departure)."""
    dx, dy = dest_lon * KX, dest_lat * KY
    Aat = np.full(NS, -np.inf); Ldep = np.full(NS, -np.inf); on = np.zeros(trip.max() + 1, bool)
    d = np.hypot(sx - dx, sy - dy); m = d <= ACCESS_M; Aat[m] = A - d[m] / WALK
    sel = np.where((dep >= A - horizon) & (arr <= A))[0]
    sel = sel[np.argsort(-arr[sel], kind='stable')]
    return _rev(sel, A, u, v, dep, arr, trip, buf, Aat, Ldep, on.astype(np.uint8), dx, dy, horizon)

@njit(cache=True)
def _rev_core(sel, u, v, dep, arr, trip, buf, Aat, Ldep, on, fp_start, fp_to, fp_w):
    for x in sel:
        t = trip[x]; a = arr[x] + buf[x]
        if on[t] == 0:
            if a > Aat[v[x]]: continue
            on[t] = 1
        s = u[x]; td = dep[x]
        if td <= Ldep[s]: continue
        Ldep[s] = td
        for j in range(fp_start[s], fp_start[s + 1]):
            r = td - fp_w[j] - 120.0
            if r > Aat[fp_to[j]]: Aat[fp_to[j]] = r
    return Ldep

def _rev(sel, A, u, v, dep, arr, trip, buf, Aat, Ldep, on, dx, dy, horizon):
    Ldep = _rev_core(sel, u, v, dep, arr, trip, buf, Aat, Ldep, on, fp_start, fp_to, fp_w)
    latest = np.full(NCELL, -np.inf)
    ok = np.isfinite(Ldep)
    idx = np.repeat(np.arange(NS), np.diff(sc_start))
    val = Ldep[idx] - sc_walk
    good = ok[idx]
    np.maximum.at(latest, sc_cell[good], val[good])
    walk = A - np.hypot(cx - dx, cy - dy) / WALK
    latest = np.maximum(latest, np.where(A - walk <= horizon, walk, -np.inf))
    return np.where(np.isfinite(latest), (A - latest) / 60, np.inf)

# ---------------- origins: grid cells holding Zensus population inside the buffer
z = pd.read_csv(OUT + 'zensus2022_100m_puffer.csv.gz', usecols=['gitter_id', 'x', 'y', 'einwohner', 'einheit_id', 'name', 'typ'])
lon, lat = Transformer.from_crs(3035, 4326, always_xy=True).transform(z.x.values, z.y.values)
r = np.floor((lat - S) / DLAT).astype(int); c = np.floor((lon - W) / DLON).astype(int)
inbox = (r >= 0) & (r < ROWS) & (c >= 0) & (c < COLS)
z['grid'] = np.where(inbox, r * COLS + c, -1)
origins = np.unique(z.loc[inbox & (z.einwohner > 0), 'grid'].to_numpy()).astype(np.int64)
print('origins', len(origins), 'pop outside box', z.loc[~inbox, 'einwohner'].sum())

res = pd.DataFrame({'grid': origins, 'lat': clat[origins].round(5), 'lon': clon[origins].round(5)})
thr = np.array([30 * 60., 45 * 60.])
ntrip = 65536
for lvl, q in (('fahrplan', None), ('q90', 'q90')):
    acc = np.zeros((len(origins), 2))
    times = (7.5, 8.0, 8.5)
    for T in times:
        h = int(T)
        cu = conns([h, h + 1], q)
        acc += forward_many(origins, T * 3600, 45 * 60., *cu, sx, sy, cx, cy, pop,
                            sc_start, sc_cell, sc_walk, fp_start, fp_to, fp_w, thr, ntrip)
    acc /= len(times)
    res[f'ew_30min_{lvl}'] = acc[:, 0].round(); res[f'ew_45min_{lvl}'] = acc[:, 1].round()
    print(lvl, 'done')

# ---------------- time to Frankfurt Hauptwache, arriving 08:00..09:00 every 10 min
HW = (50.1141, 8.6788)
for lvl, q in (('fahrplan', None), ('q90', 'q90')):
    cu = conns([5, 6, 7, 8], q)
    tts = [reverse_to(*HW, A * 60, 150 * 60., *cu) for A in range(8 * 60, 9 * 60 + 1, 10)]
    tt = np.mean(np.stack(tts), axis=0)   # inf if any arrival time unreachable
    res[f'min_hauptwache_{lvl}'] = np.round(tt[origins], 1)
    print(lvl, 'hauptwache done')

# ---------------- departures nearby: distinct trips per hour 07-19 within 500 m
uu, vv, dd, aa, tr, _ = conns(list(range(7, 19)))
st_trips = pd.DataFrame({'s': uu, 't': tr}).drop_duplicates()
st_trips = st_trips.sort_values('s')
ts_start = np.zeros(NS + 1, np.int64); ts_start[1:] = np.cumsum(np.bincount(st_trips.s, minlength=NS))
ts_trip = st_trips.t.to_numpy(np.int64)
near = st.query_ball_point(np.c_[cx[origins], cy[origins]], 500.)

@njit(cache=True)
def count_trips(n_start, n_stop, ts_start, ts_trip, ntrip):
    out = np.zeros(len(n_start) - 1); stamp = np.full(ntrip, -1)
    for o in range(len(n_start) - 1):
        n = 0
        for k in range(n_start[o], n_start[o + 1]):
            s = n_stop[k]
            for j in range(ts_start[s], ts_start[s + 1]):
                t = ts_trip[j]
                if stamp[t] != o: stamp[t] = o; n += 1
        out[o] = n
    return out
n_start = np.zeros(len(near) + 1, np.int64); n_start[1:] = np.cumsum([len(x) for x in near])
n_stop = np.concatenate([np.array(x, np.int64) for x in near]) if n_start[-1] else np.zeros(0, np.int64)
res['abfahrten_500m_pro_h'] = (count_trips(n_start, n_stop, ts_start, ts_trip, ntrip) / 12).round(1)
d0 = st.query(np.c_[cx[origins], cy[origins]])[0]
res['naechste_hst_m'] = d0.round()

res.to_csv(OUT + 'oepnv_raster_puffer.csv.gz', index=False, compression='gzip')

# ---------------- aggregate to units, weighting by Zensus 100 m population
zz = z[inbox & z.einheit_id.notna()].merge(res, on='grid', how='left')
cols = [c for c in res.columns if c not in ('grid', 'lat', 'lon')]
rows = []
for (uid, name, typ), g in zz.groupby(['einheit_id', 'name', 'typ']):
    w = g.einwohner.fillna(0)
    d = dict(einheit_id=uid, name=name, typ=typ, einwohner_im_raster=int(w.sum()))
    for col in cols:
        x = g[col].replace(np.inf, np.nan); ok = x.notna() & (w > 0)
        d[col] = round(float((x[ok] * w[ok]).sum() / w[ok].sum()), 1) if w[ok].sum() > 0 else np.nan
    for col in ('min_hauptwache_fahrplan',):
        d['ew_anteil_hauptwache_ueber_60min_pct'] = round(100 * w[(g[col] > 60)].sum() / w.sum(), 1) if w.sum() else np.nan
    d['ew_anteil_ueber_500m_zur_hst_pct'] = round(100 * w[g.naechste_hst_m > 500].sum() / w.sum(), 1) if w.sum() else np.nan
    rows.append(d)
U = pd.DataFrame(rows)
outside = z[~inbox].groupby('einheit_id').einwohner.sum()
U['einwohner_ausserhalb_fahrplanbox'] = U.einheit_id.map(outside).fillna(0).astype(int)
U.to_csv(OUT + 'oepnv_einheiten.csv', index=False)
print(U.sort_values('min_hauptwache_fahrplan').to_string())
