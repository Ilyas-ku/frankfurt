"""BORIS Hessen Bodenrichtwertzonen (Stichtag 2024-01-01) for the 15 km buffer, via WFS in 5 km tiles."""
import os, time, urllib.request
from lxml import etree
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon

D = '/tmp/claude-0/s/283244161767/scratchpad/dl/brw/tiles/'
os.makedirs(D, exist_ok=True)
URL = ('https://www.gds.hessen.de/wfs2/boris/cgi-bin/brw/2024/wfs?SERVICE=WFS&REQUEST=GetFeature&VERSION=2.0.0'
       '&TYPENAMES=boris:BR_BodenrichtwertZonal&COUNT=5000&STARTINDEX={s}&BBOX={x0},{y0},{x1},{y1},urn:ogc:def:crs:EPSG::25832')
buf = gpd.read_file('/tmp/claude-0/s/283244161767/scratchpad/work/buffer15.geojson').to_crs(25832).geometry.iloc[0]
X0, Y0, X1, Y1 = [int(v) for v in buf.bounds]
NS = {'boris': 'http://www.adv-online.de/namespaces/adv/brm/2.1', 'gml': 'http://www.opengis.net/gml/3.2',
      'adv': 'http://www.adv-online.de/namespaces/adv/gid/7.1', 'wfs': 'http://www.opengis.net/wfs/2.0'}
rows = {}
def ring(e):
    v = [float(x) for x in e.text.split()]
    return list(zip(v[0::2], v[1::2]))
def geom(f):
    polys = []
    for p in f.iter('{http://www.opengis.net/gml/3.2}Polygon', '{http://www.opengis.net/gml/3.2}PolygonPatch'):
        ext = p.find('.//gml:exterior//gml:posList', NS)
        if ext is None: continue
        holes = [ring(h) for h in p.findall('.//gml:interior//gml:posList', NS)]
        polys.append(Polygon(ring(ext), holes))
    return MultiPolygon(polys) if len(polys) > 1 else (polys[0] if polys else None)
def txt(f, path):
    e = f.find(path, NS); return e.text if e is not None else None
for x in range(X0, X1, 5000):
    for y in range(Y0, Y1, 5000):
        box = Polygon([(x, y), (x + 5000, y), (x + 5000, y + 5000), (x, y + 5000)])
        if not box.intersects(buf): continue
        s = 0
        while True:
            fn = f'{D}{x}_{y}_{s}.xml'
            if not os.path.exists(fn):
                for k in range(4):
                    try:
                        urllib.request.urlretrieve(URL.format(s=s, x0=x, y0=y, x1=x + 5000, y1=y + 5000), fn); break
                    except Exception as ex:
                        print('retry', fn, ex); time.sleep(5 * (k + 1))
            t = etree.parse(fn)
            mem = t.findall('.//boris:BR_BodenrichtwertZonal', NS)
            for f in mem:
                gid = f.get('{http://www.opengis.net/gml/3.2}id')
                if gid in rows: continue
                kz = f.find('.//boris:BR_Gemeindekennzeichen', NS)
                ags = ''.join(kz.findtext(f'boris:{k}', '', NS) for k in ('land', 'regierungsbezirk', 'kreis', 'gemeinde')) if kz is not None else None
                rows[gid] = dict(id=gid, brw_eur_m2=float(txt(f, 'boris:bodenrichtwert') or 'nan'), stichtag=txt(f, 'boris:stichtag'),
                                 brw_art=txt(f, 'boris:bodenrichtwertArt'), entwicklungszustand=txt(f, 'boris:entwicklungszustand'),
                                 nutzung=txt(f, 'boris:nutzung/boris:BR_Nutzung/boris:art'),
                                 nutzung_ergaenzung=txt(f, 'boris:nutzung/boris:BR_Nutzung/boris:ergaenzung'),
                                 gfz=txt(f, 'boris:wertrelevanteGeschossflaechenzahl//boris:wert'),
                                 zone=txt(f, 'boris:bodenrichtwertzoneName'), gemeinde_ags=ags,
                                 gemeinde=txt(f, 'boris:gemeinde/boris:BR_Gemeinde/boris:name'),
                                 geometry=geom(f))
            if len(mem) < 5000: break
            s += 5000
        print(x, y, len(rows), flush=True)
g = gpd.GeoDataFrame(list(rows.values()), crs=25832)
g = g[g.geometry.notna() & g.intersects(buf)]
g.to_file('/tmp/claude-0/s/283244161767/scratchpad/work/brw2024_puffer.gpkg', driver='GPKG')
print('zones', len(g), g.entwicklungszustand.value_counts().to_dict(), g.nutzung.value_counts().head(10).to_dict())
