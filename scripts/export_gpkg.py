"""Pack all datasets of this repository into GeoPackages under export/.

export/frankfurt_region_vektor.gpkg  vector layers + attribute tables (EPSG:4326, except grids: EPSG:3035)
export/frankfurt_region_raster.gpkg  rasters (LST, Starkregen depth classes)
"""
import glob, json, os
import numpy as np, pandas as pd, geopandas as gpd, pyogrio, rasterio
from shapely.geometry import box, Point

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, 'data'); OUT = os.path.join(R, 'export'); os.makedirs(OUT, exist_ok=True)
V = os.path.join(OUT, 'frankfurt_region_vektor.gpkg'); RA = os.path.join(OUT, 'frankfurt_region_raster.gpkg')
for f in (V, RA):
    if os.path.exists(f): os.remove(f)
p = lambda *a: os.path.join(D, *a)
layers = []
def write(df, name, desc):
    seen = set(); keep = []
    for c in df.columns:   # GeoPackage field names are case-insensitive
        if c.lower() in seen: continue
        seen.add(c.lower()); keep.append(c)
    df = df[keep]
    if isinstance(df, gpd.GeoDataFrame):
        df.to_file(V, layer=name, driver='GPKG')
    else:
        pyogrio.write_dataframe(df, V, layer=name, driver='GPKG')
    layers.append((name, len(df), desc)); print(name, len(df), flush=True)
def pts(df, lon='lon', lat='lat'):
    xs, ys = pd.to_numeric(df[lon], errors='coerce'), pd.to_numeric(df[lat], errors='coerce')
    g = [Point(x, y) if pd.notna(x) and pd.notna(y) else None for x, y in zip(xs, ys)]
    return gpd.GeoDataFrame(df, geometry=g, crs=4326)

# ---------------- region (Frankfurt + 15 km)
U = gpd.read_file(p('region', 'einheiten.geojson'))
for f in ['zensus2022_einheiten', 'rad_einheiten', 'gruen_erreichbarkeit_einheiten', 'hitze_einheiten', 'hochwasser_einheiten',
          'starkregen_hinweis_einheiten', 'oepnv_einheiten', 'rad_auto_einheiten', 'bodenrichtwerte_einheiten']:
    t = pd.read_csv(p('region', f + '.csv'))
    t = t[[c for c in t.columns if c == 'einheit_id' or c not in U.columns]]
    U = U.merge(t, on='einheit_id', how='left')
write(U, 'region_einheiten', '127 Einheiten (46 Stadtteile Frankfurt + 81 Gemeinden im 15-km-Puffer) mit allen Kennzahlen je Einheit')

s2 = pd.read_csv(p('region', 'sgb2_kreise_2026.csv'), dtype={'kreis_ags': str})
VG = '/tmp/claude-0/s/283244161767/scratchpad/dl/vg250/vg250_ebenen_0101/DE_VG250.gpkg'   # BKG VG250, optional
if os.path.exists(VG):
    kg = gpd.read_file(VG, layer='vg250_krs')[['AGS', 'geometry']].to_crs(4326)
    s2 = gpd.GeoDataFrame(s2.merge(kg, left_on='kreis_ags', right_on='AGS').drop(columns='AGS'), crs=4326)
write(s2, 'region_sgb2_kreise_2026', 'SGB II je Kreis (BA, Nov 2026), Quote = eigene Berechnung')

z = pd.read_csv(p('region', 'zensus2022_100m_puffer.csv.gz'))
zg = gpd.GeoDataFrame(z, geometry=[box(x - 50, y - 50, x + 50, y + 50) for x, y in zip(z.x, z.y)], crs=3035)
write(zg, 'region_zensus2022_100m', 'Zensus 2022, 100-m-Gitter im Puffer (EPSG:3035)')

M = json.load(open('/home/user/ilyas-ku/rhein-main-transit-reach/meta.json')) if os.path.exists('/home/user/ilyas-ku/rhein-main-transit-reach/meta.json') else {'dlat': 0.0018, 'dlon': 0.0028}
o = pd.read_csv(p('region', 'oepnv_raster_puffer.csv.gz'))
ra = pd.read_csv(p('region', 'rad_auto_raster_puffer.csv.gz'))
mob = o.merge(ra.drop(columns=['lat', 'lon']), on='grid', how='outer')
mob['min_hauptwache_fahrplan'] = mob.min_hauptwache_fahrplan.replace(np.inf, np.nan)
mob['min_hauptwache_q90'] = mob.min_hauptwache_q90.replace(np.inf, np.nan)
dl, dn = M['dlat'] / 2, M['dlon'] / 2
mg = gpd.GeoDataFrame(mob, geometry=[box(x - dn, y - dl, x + dn, y + dl) for x, y in zip(mob.lon, mob.lat)], crs=4326)
write(mg, 'region_mobilitaet_raster', 'ÖPNV-, Rad- und Auto-Erreichbarkeit auf dem ~200-m-Raster (Zellen mit Einwohnern)')

e = pd.read_csv(p('region', 'einrichtungen_osm_puffer.csv.gz'))
write(pts(e), 'region_einrichtungen_osm', 'Einrichtungen aus OSM, 30 Kategorien, Puffer')
write(gpd.read_file(p('region', 'gruenflaechen_osm_puffer.geojson')), 'region_gruenflaechen_osm', 'Grünflächen >= 0,5 ha (OSM), Puffer')
write(gpd.read_file(p('region', 'hochwasser_hwrm_puffer.geojson')), 'region_hochwasser_hwrm', 'Überschwemmungsflächen HQ10/HQ100/HQextrem (HLNUG), Puffer')
write(gpd.read_file(p('region', 'bodenrichtwerte_2024_puffer.geojson')), 'region_bodenrichtwerte_2024', 'Bodenrichtwertzonen BORIS Hessen, Stichtag 01.01.2024, Puffer')
write(pts(pd.read_csv(p('region', 'luft_stationen_2025_puffer.csv'))), 'region_luft_stationen_2025', 'Luftmessstationen 2025 (NO2, PM), Puffer')
write(pts(pd.read_csv(p('region', 'pm_citizen_sensors_2025_puffer.csv'))), 'region_pm_sensoren_2025', 'Sensor.Community PM-Sensoren, Jahresmittel 2025, Puffer')

# ---------------- Frankfurt only
st = gpd.read_file(p('boundaries', 'stadtteile.geojson'))
st['stt_id'] = st.STT_ID.astype(str).str.zfill(2); st = st.drop(columns='STT_ID')
def ffm(f, key='stt_id', drop=('stt',)):
    t = pd.read_csv(f, dtype={key: str}); t[key] = t[key].str.zfill(2)
    return t.drop(columns=[c for c in drop if c in t.columns])
S = st
for f in ['mobility_bike_stadtteile.csv', 'environment/gruen_stadtteile.csv', 'environment/hitze_stadtteile.csv',
          'environment/starkregen_stadtteile.csv', 'environment/hochwasser_stadtteile.csv', 'rent/rent_mietspiegel_stadtteile.csv']:
    t = ffm(p(f)); t = t[[c for c in t.columns if c == 'stt_id' or c not in S.columns]]
    S = S.merge(t, on='stt_id', how='left')
k = pd.read_csv(p('population', 'kennzahlen_stadtteile.csv'), dtype={'STADTTEIL': str})
k = k[k.columns].rename(columns=str.lower)
k['stadtteil'] = k.stadtteil.str.zfill(2)
write(k, 'ffm_kennzahlen_stadtteile', 'Statistikportal Frankfurt: Bevölkerung/Kennzahlen je Stadtteil (alle Jahre, Rohtabelle)')
sg = pd.read_csv(p('social', 'sgb2_stadtteile_2025.csv'), dtype={'code': str})
sg['stt_id'] = sg.code.str.zfill(2)
S = S.merge(sg[['stt_id', 'recipients', 'population', 'per_1000', 'ref_period']].rename(columns={
    'recipients': 'sgb2_empfaenger', 'population': 'sgb2_bezugsbevoelkerung', 'per_1000': 'sgb2_je_1000', 'ref_period': 'sgb2_stand'}), on='stt_id', how='left')
write(S, 'ffm_stadtteile', '46 Stadtteile Frankfurt mit Frankfurt-Kennzahlen (Rad, Grün, Hitze, Starkregen, Hochwasser, Mietspiegel, SGB II)')

sb = gpd.read_file(p('boundaries', 'stadtbezirke.geojson'))
sb['stbz'] = sb.STBZ_ID.astype(str).str.zfill(3)
s2b = pd.read_csv(p('social', 'sgb2_stadtbezirke_2025.csv'), dtype={'code': str}); s2b['stbz'] = s2b.code.str.zfill(3)
sb = sb.merge(s2b[['stbz', 'recipients', 'population', 'per_1000', 'ref_period']].rename(columns={
    'recipients': 'sgb2_empfaenger', 'population': 'sgb2_bezugsbevoelkerung', 'per_1000': 'sgb2_je_1000', 'ref_period': 'sgb2_stand'}), on='stbz', how='left')
write(sb, 'ffm_stadtbezirke', 'Stadtbezirke Frankfurt mit SGB II 2025')
kb = pd.read_csv(p('population', 'kennzahlen_stadtbezirke.csv'), dtype={'STADTBEZIRKE': str}).rename(columns=str.lower)
write(kb, 'ffm_kennzahlen_stadtbezirke', 'Statistikportal Frankfurt: Kennzahlen je Stadtbezirk (Rohtabelle)')

for y in (2024, 2025):
    a = pd.DataFrame(json.load(open(p('population', f'bevoelkerung_altersgruppen_stadtteile_{y}.json'))))
    write(a, f'ffm_altersgruppen_{y}', f'Bevölkerung nach Altersgruppen und Geschlecht je Stadtteil {y} (Rohtabelle, Spalten JAHRE..UNDAELTER)')
    r = pd.DataFrame(json.load(open(p('social', f'rlb_stadtteile_{y}.json'))))
    write(r, f'ffm_rlb_{y}', f'Regelleistungsberechtigte SGB II je Stadtteil {y} (Rohtabelle)')

write(pts(pd.read_csv(p('environment', 'air_quality_stations_2025.csv'))), 'ffm_luft_stationen_2025', 'Luftmessstationen Frankfurt 2025')
write(pts(pd.read_csv(p('environment', 'pm_citizen_sensors_2025.csv'))), 'ffm_pm_sensoren_2025', 'Sensor.Community, Frankfurt, 2025')
write(gpd.read_file(p('environment', 'gruenflaechen_osm.geojson')), 'ffm_gruenflaechen_osm', 'Grünflächen >= 0,5 ha, Frankfurt')
write(gpd.read_file(p('environment', 'hochwasser_hwrm.geojson')), 'ffm_hochwasser_hwrm', 'HWRM Überschwemmungsflächen, Frankfurt')
write(pts(pd.read_csv(p('rent', 'mietspiegel_lageklasse_sample.csv'))), 'ffm_mietspiegel_adressen', 'Mietspiegel 2026: Wohnlagenklasse je Adresse (Stichprobe)')
write(pd.read_csv(p('safety', 'crime_pks_2025.csv')), 'ffm_kriminalitaet_pks_2025', 'PKS 2025 Frankfurt (Stadt, Bahnhofsgebiet)')
write(gpd.read_file(p('planning', 'bplan_iv.geojson')), 'ffm_bebauungsplaene_verfahren', 'B-Pläne im Verfahren')
for f in ('sem-iv', 'sem-rv'):
    write(gpd.read_file(p('planning', f + '.geojson')), 'ffm_' + f.replace('-', '_'), 'Städtebauliche Entwicklungsmaßnahme ' + f)
write(gpd.read_file(p('boundaries', 'main_river.geojson')), 'ffm_main', 'Main')
fac = pd.DataFrame(json.load(open(os.path.join(R, 'frankfurt_facilities.json'))))
write(pts(fac), 'ffm_einrichtungen_osm', 'Datensatz 1: 5 676 Einrichtungen Frankfurt (OSM, mit Adresse und Öffnungszeiten)')

# layer descriptions as a table
write(pd.DataFrame(layers, columns=['layer', 'objekte', 'beschreibung']), '_layer_uebersicht', 'Übersicht der Layer')

# ---------------- rasters
first = True
for f, name in [('region/lst_sommer2026_anomalie_K_puffer.tif', 'lst_anomalie_sommer2026_K'),
                ('region/lst_sommer2026_mittel_C_puffer.tif', 'lst_mittel_sommer2026_C'),
                ('region/lst_20260625_C_puffer.tif', 'lst_20260625_C'),
                ('environment/starkregen_szII_tiefenklasse_2m.tif', 'ffm_starkregen_szII_tiefenklasse_2m')]:
    with rasterio.open(p(f)) as s:
        a = s.read(1); nod = s.nodata
        # GeoPackage rasters: floats as gridded coverage (TIFF tiles) with numeric nodata,
        # class rasters as UInt16 gridded coverage so they stay single-band
        if a.dtype.kind == 'f':
            a = np.where(np.isnan(a), -9999, a).astype('float32'); nod = -9999.0; tf = 'TIFF'
        else:
            a = a.astype('uint16'); tf = 'PNG'
        opts = dict(driver='GPKG', RASTER_TABLE=name, TILE_FORMAT=tf)
        if not first: opts['APPEND_SUBDATASET'] = 'YES'
        with rasterio.open(RA, 'w', height=s.height, width=s.width, count=1, dtype=a.dtype, crs=s.crs,
                           transform=s.transform, nodata=nod, **opts) as o:
            o.write(a, 1)
        first = False; print('raster', name, a.dtype, a.shape, flush=True)
print({f: round(os.path.getsize(f) / 1e6, 1) for f in (V, RA)})
# rasterio does not pass nodata to the GeoPackage gridded-coverage table: set data_null there,
# so readers mask -9999 (LST) and 255 (Starkregen) and fill empty tiles with nodata
import sqlite3
con = sqlite3.connect(RA)
con.execute("update gpkg_2d_gridded_coverage_ancillary set data_null = -9999 where tile_matrix_set_name like 'lst%'")
con.execute("update gpkg_2d_gridded_coverage_ancillary set data_null = 255 where tile_matrix_set_name like 'ffm_starkregen%'")
con.execute("update gpkg_2d_gridded_coverage_ancillary set field_name = 'value', quantity_definition = 'value'")
con.commit(); con.close()
