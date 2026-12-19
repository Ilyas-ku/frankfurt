"""Bike graph from OSM (region.osm.pbf), contracted at junctions.

Base speed by infrastructure, adjusted by grade from Google GEM-15 DTM (15 m), Copernicus DEM 30 m where GEM-15 is missing.
"""
import json, re, sys, numpy as np, osmium, rasterio
from rasterio.merge import merge

PBF = '/tmp/claude-0/s/283244161767/scratchpad/dl/osm_he/region.osm.pbf'
OUT = '/tmp/claude-0/s/283244161767/scratchpad/work/'
CAR_DEF = dict(motorway=120, motorway_link=60, trunk=90, trunk_link=50, primary=60, primary_link=40,
               secondary=55, secondary_link=40, tertiary=50, tertiary_link=35, unclassified=45,
               residential=30, living_street=10, service=15, road=30)
BIKE_HW = set(CAR_DEF) - {'motorway', 'motorway_link', 'trunk', 'trunk_link'} | {'cycleway', 'path', 'track', 'footway', 'pedestrian', 'bridleway'}
NOACCESS = {'no', 'private', 'agricultural', 'forestry', 'delivery', 'customers', 'destination_only'}

def maxspeed(s, hw):
    if not s: return CAR_DEF[hw]
    s = s.strip().lower()
    if s in ('de:urban',): return 50
    if s in ('de:rural',): return 100
    if s in ('none', 'de:motorway'): return 130
    if s in ('walk', 'de:walk', 'de:living_street'): return 7
    m = re.match(r'(\d+)\s*(mph)?', s)
    if m: return float(m.group(1)) * (1.609 if m.group(2) else 1)
    return CAR_DEF[hw]

class H(osmium.SimpleHandler):
    def __init__(s):
        super().__init__(); s.car = []; s.bike = []
    def way(s, w):
        t = w.tags; hw = t.get('highway')
        if not hw: return
        try:
            coords = [(n.ref, n.lon, n.lat) for n in w.nodes]
        except osmium.InvalidLocationError:
            return
        if len(coords) < 2: return
        acc = t.get('access', ''); ow = t.get('oneway', '')
        # car
        mv = t.get('motor_vehicle', t.get('motorcar', ''))
        if hw in CAR_DEF and t.get('area') != 'yes' and t.get('service') not in ('parking_aisle', 'driveway', 'emergency_access') \
                and not ((acc in NOACCESS and mv not in ('yes', 'designated')) or mv in NOACCESS):
            fwd = ow in ('yes', '1', 'true') or hw in ('motorway', 'motorway_link') or t.get('junction') in ('roundabout', 'circular')
            back = ow == '-1'
            v = maxspeed(t.get('maxspeed'), hw)
            v = min(v, 130.)
            if v <= 50: v *= 0.85
            s.car.append((coords, v, 'f' if fwd and not back else ('b' if back else 'both')))
        # bike
        bc = t.get('bicycle', '')
        ok = hw in BIKE_HW and bc != 'no' and not (acc in NOACCESS and bc not in ('yes', 'designated', 'permissive'))
        if hw in ('footway', 'pedestrian', 'bridleway') and bc not in ('yes', 'designated', 'permissive'): ok = False
        if hw in ('trunk', 'trunk_link', 'motorway') and bc in ('yes', 'designated'): ok = True
        if ok and t.get('area') != 'yes':
            infra = hw == 'cycleway' or bc == 'designated' or any(t.get(k, 'no') not in ('no', 'separate', '') for k in
                    ('cycleway', 'cycleway:both', 'cycleway:right', 'cycleway:left'))
            surf = t.get('surface', '')
            unpaved = surf in ('unpaved', 'gravel', 'fine_gravel', 'dirt', 'ground', 'grass', 'sand', 'compacted', 'pebblestone', 'mud', 'earth')
            if hw == 'cycleway' or infra: base = 17
            elif hw in ('primary', 'primary_link', 'secondary', 'secondary_link', 'trunk', 'trunk_link'): base = 14
            elif hw == 'track': base = 15 if t.get('tracktype') == 'grade1' or surf in ('asphalt', 'paved', 'concrete') else 11
            elif hw == 'path': base = 12
            elif hw in ('footway', 'pedestrian', 'bridleway'): base = 10
            elif hw == 'living_street': base = 12
            else: base = 15
            if unpaved: base = min(base, 11)
            bow = t.get('oneway:bicycle', '')
            fwd = (ow in ('yes', '1', 'true') or t.get('junction') == 'roundabout') and bow != 'no' and t.get('cycleway') not in ('opposite', 'opposite_lane', 'opposite_track')
            back = ow == '-1' and bow != 'no'
            s.bike.append((coords, base, 'f' if fwd and not back else ('b' if back else 'both')))

h = H(); h.apply_file(PBF, locations=True, idx='flex_mem')
print('ways car', len(h.car), 'bike', len(h.bike))

# DEM
src = [rasterio.open(f) for f in sorted(__import__('glob').glob('/tmp/claude-0/s/283244161767/scratchpad/dl/dem/*.tif'))]
dem, tr = merge(src, bounds=(8.15, 49.8, 9.1, 50.45))
dem = dem[0].astype(np.float32)
def elev_cop(lon, lat):
    c, r = ~tr * (np.asarray(lon), np.asarray(lat))
    r = np.clip(r.astype(int), 0, dem.shape[0] - 1); c = np.clip(c.astype(int), 0, dem.shape[1] - 1)
    return dem[r, c]
from pyproj import Transformer
_g = rasterio.open('/tmp/claude-0/s/283244161767/scratchpad/dl/gem15/gem15_dtm_region.tif')
gem = _g.read(1); gtr = _g.transform; TOU = Transformer.from_crs(4326, 32632, always_xy=True)
GEMHIT = [0, 0]
def elev(lon, lat):
    x, y = TOU.transform(np.asarray(lon), np.asarray(lat))
    c, r = ~gtr * (x, y)
    r = r.astype(int); c = c.astype(int)
    ok = (r >= 0) & (r < gem.shape[0]) & (c >= 0) & (c < gem.shape[1])
    z = np.full(len(r), np.nan, np.float32); z[ok] = gem[r[ok], c[ok]]
    bad = np.isnan(z); GEMHIT[0] += (~bad).sum(); GEMHIT[1] += bad.sum()
    if bad.any(): z[bad] = elev_cop(np.asarray(lon)[bad], np.asarray(lat)[bad])
    return z

def build(ways, mode):
    use = {}
    for coords, _, _ in ways:
        for i, (ref, _, _) in enumerate(coords):
            use[ref] = use.get(ref, 0) + (2 if i in (0, len(coords) - 1) else 1)
    nid = {}; nlon = []; nlat = []
    def node(ref, lon, lat):
        if ref not in nid: nid[ref] = len(nlon); nlon.append(lon); nlat.append(lat)
        return nid[ref]
    U, V, L, T, T2 = [], [], [], [], []
    for coords, v, ow in ways:
        arr = np.array([(c[1], c[2]) for c in coords])
        dx = np.diff(arr[:, 0]) * np.cos(np.radians(arr[:-1, 1])) * 111320; dy = np.diff(arr[:, 1]) * 110574
        seg = np.hypot(dx, dy)
        z = elev(arr[:, 0], arr[:, 1])
        start = 0
        for i in range(1, len(coords)):
            if i == len(coords) - 1 or use[coords[i][0]] > 1:
                a = node(*coords[start]); b = node(*coords[i])
                ln = seg[start:i].sum()
                if ln > 0:
                    if True:
                        g = float(np.clip((z[i] - z[start]) / max(ln, 1), -0.12, 0.12))
                        def t_of(gr):
                            f = 1 / (1 + 8 * gr) if gr > 0 else min(1.3, 1 + 4 * -gr)
                            return ln / (v * f / 3.6)
                        tf, tb = t_of(g), t_of(-g); tf2, tb2 = tf, tb
                    if ow in ('f', 'both'): U.append(a); V.append(b); L.append(ln); T.append(tf); T2.append(tf2)
                    if ow in ('b', 'both'): U.append(b); V.append(a); L.append(ln); T.append(tb); T2.append(tb2)
                start = i
    np.savez_compressed(OUT + f'graph_{mode}.npz', u=np.array(U, np.int32), v=np.array(V, np.int32), length=np.array(L, np.float32),
                        t=np.array(T, np.float32), t2=np.array(T2, np.float32), lon=np.array(nlon), lat=np.array(nlat))
    print(mode, 'nodes', len(nlon), 'edges', len(U))

build(h.bike, 'bike'); print('gem nodes / copernicus fallback', GEMHIT)
